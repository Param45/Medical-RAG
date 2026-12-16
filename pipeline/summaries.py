"""
Patient summaries, every line cited and checked by code (QUALITY_PLAN 3.2, ENGINE_API_PLAN §6.3).

One model call per report writes that report's diagnosis, treatment and timeline lines. Each
line cites the one page it came from; code (5.4's number check) rejects a line whose page does
not exist or does not hold its numbers and dates. Code then merges the reports' lines (repeats
dropped, date order) and states the gaps. Each report's lines are kept in the summary
file, so a new document only costs calls for its own reports. Local model at runtime; the dev
machine's A/B build may use the cloud. Saved to {DATA_DIR}/graph/{patient_id}_summary.json; at
question time the matching sections go to the local model beside the retrieved evidence.

Lab series are not summarised here: the graph and the PageIndex structured facts
already hold them, and the lab templates (5.3) state them by code.
"""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

from core.storage import atomic_write_json, data_dir as storage_data_dir
from core.answer_check import split_sentences, unsupported_numbers


SECTIONS = {
    "diagnosis": "Diagnoses, cancer type, stage, grade, receptor and biomarker results, spread (metastases), "
                 "each with the date it was documented.",
    "treatments": "Treatments actually given: surgeries, chemotherapy regimens with cycle numbers and dates, "
                  "radiotherapy, hormone and targeted therapy. A drug that is only planned, recommended or "
                  "listed in a protocol is written as planned or recommended, never as given.",
    "timeline": "The clinical course in date order: diagnosis, tests, scans, treatments and changes, one event per line.",
}
MAX_LINES = {"diagnosis": 12, "treatments": 15, "timeline": 25}
_NOUN = {"diagnosis": "diagnosis", "treatments": "treatment", "timeline": "timeline"}

# Which sections a question reads. Lab-value questions read none: the templates answer them.
_ASKS = {
    "diagnosis": re.compile(
        r"diagnos|disease|condition|suffer|cancer|carcinoma|tumou?r|stag(e|ing)|grade|receptor|\bher2|\ber\b|\bpr\b|"
        r"biomarker|spread|metasta|recur|come back|came back|relapse", re.I),
    "treatments": re.compile(
        r"treat|chemo|medic|drug|regimen|cycle|surg|operat|mastectomy|herceptin|trastuzumab|therapy|"
        r"radiat|given|received|plan\b", re.I),
    "timeline": re.compile(
        r"summar|course|history|timeline|overview|progress|so far|journey|happened|recovery", re.I),
}

SUMMARY_SYSTEM_PROMPT = """You write a patient's record summary from the pages of their medical record.
Every line states ONE fact from ONE page and names that page's label ("P3") in "source".
Rules:
- Each line is a short plain-English clinical statement: what was found, done or decided. Never copy a form
  label, a report header, a registration or reporting date, or a fragment you cannot read clearly.
- The timeline lists clinical events only (diagnosis, biopsy and scan results, surgery, chemotherapy, radiotherapy,
  hormone therapy, recurrence, spread), one per line, oldest first, covering the whole record.
- Use only what the cited page says. Copy every number, unit, value and date exactly as that page writes them.
- A finding the page negates ("no ascites", "negative for metastasis") is never written as present.
- Suspected, equivocal, advised or planned items are written as such, never as done or confirmed.
- A drug listed in a protocol, plan or recommendation is "planned" or "recommended", not "given".
- "date" is the date the page gives for the fact, as written; leave it empty if the page gives none.
- Leave a section empty rather than guess. Reply with JSON only."""


def summary_path(patient_id: str, data_dir: Optional[Path] = None) -> Path:
    return Path(data_dir or storage_data_dir()) / "graph" / f"{patient_id}_summary.json"


def _schema() -> Dict[str, Any]:
    line = {"type": "object", "required": ["date", "text", "source"],
            "properties": {"date": {"type": "string"}, "text": {"type": "string"}, "source": {"type": "string"}}}
    return {"type": "object", "required": list(SECTIONS),
            "properties": {s: {"type": "array", "maxItems": MAX_LINES[s], "items": line} for s in SECTIONS}}


def _line_text(line: Dict[str, Any]) -> str:
    date = str(line.get("date") or "").strip()
    return f"{date}: {line['text'].strip()}" if date else line["text"].strip()


def checked_lines(lines: List[Dict[str, Any]], evidence: Dict[str, str]) -> Tuple[List[Dict], List[Dict]]:
    """Keep lines whose evidence exists and holds every number and date the line states."""
    kept, rejected = [], []
    for line in lines:
        ev, text = line.get("evidence_id"), _line_text(line)
        if ev not in evidence:
            rejected.append({**line, "why": "unknown source"})
        elif unsupported_numbers(text, {ev: evidence[ev]}):
            rejected.append({**line, "why": "numbers not on the page"})
        else:
            kept.append(line)
    return kept, rejected


def checked_summary(summary: str, source_text: str) -> str:
    """A model-written summary without the sentences whose numbers the source lacks (5.4)."""
    bad = {p["sentence"] for p in unsupported_numbers(summary, {"src": source_text})}
    return " ".join(s.strip() for s in split_sentences(summary) if s not in bad).strip()


def _evidence(chunks: List[Dict[str, Any]]) -> Dict[str, str]:
    """Page evidence id -> what a line may draw on: the record's date and the page text."""
    out = {}
    for c in chunks:
        ev = c.get("evidence_record") or {}
        if c.get("chunk_type") != "lab_row" and ev.get("evidence_id"):
            out[ev["evidence_id"]] = f"{ev.get('report_date') or ''}\n{ev.get('raw_text') or ''}"
    return out


_REPORT_CHARS = 12000  # ~4k tokens: a report's pages fit the local model's 8k context beside the prompt and reply


def summarise_report(chunks: List[Dict[str, Any]]) -> Dict[str, Any]:
    """One model call for one report's pages: {report_date, sections, rejected}. Local unless the
    dev machine's A/B build allows the cloud; a document job's local_only() keeps it local."""
    from core.external import external_apis_allowed
    from core.llm_client import chat, parse_json_object

    evidence = _evidence(chunks)
    meta = {c["evidence_record"]["evidence_id"]: c["evidence_record"] for c in chunks if c.get("evidence_record")}
    label_to_id, pages, size = {}, [], 0
    for i, ev in enumerate(evidence, 1):
        page = (f"[P{i}] {meta[ev].get('report_type') or 'REPORT'}, record date {meta[ev].get('report_date') or 'unknown'}\n"
                f"{meta[ev].get('raw_text') or ''}")
        if pages and size + len(page) > _REPORT_CHARS:
            break  # ponytail: a report past ~12k characters loses its last pages; none of A/B's comes near (6.6k at most)
        label_to_id[f"P{i}"], size = ev, size + len(page)
        pages.append(page)
    report_date = next((m.get("report_date") for m in meta.values() if m.get("report_date")), None)
    out: Dict[str, Any] = {"report_date": report_date, "sections": {s: [] for s in SECTIONS}, "rejected": []}
    if not any((meta[ev].get("raw_text") or "").strip() for ev in label_to_id.values()):
        return out

    task = "\n".join(f"- {s}: {d}" for s, d in SECTIONS.items())
    pages_text = "\n\n".join(pages)
    reply = chat(messages=[{"role": "user", "content": f"PAGES:\n{pages_text}\n\nWrite these sections:\n{task}"}],
                 system=SUMMARY_SYSTEM_PROMPT, task="build", use_external=external_apis_allowed(),
                 json_schema=_schema(), max_retries=2, retry_delay_seconds=4.0)
    parsed = parse_json_object(reply) or {}
    for section in SECTIONS:
        lines = [{"date": str(l.get("date") or ""), "text": str(l.get("text") or ""),
                  "evidence_id": label_to_id.get(str(l.get("source") or "").strip("[] "))}
                 for l in parsed.get(section) or [] if isinstance(l, dict) and l.get("text")]
        kept, rejected = checked_lines(lines, {ev: evidence[ev] for ev in label_to_id.values()})
        out["sections"][section] = kept
        out["rejected"] += [{**r, "section": section} for r in rejected]
    return out


def _sort_date(line: Dict[str, Any], report_date: Optional[str]) -> str:
    from pipeline.normalize import normalize_date
    return normalize_date(line.get("date") or "") or report_date or "9999"


def merge_reports(reports: Dict[str, Dict[str, Any]]) -> Dict[str, List[Dict]]:
    """The patient's sections from its reports' lines, by code: repeated lines dropped, each section
    in date order. "when" is the ISO date a line is sorted by: its own if readable, else its report's.
    Not capped: the API returns the whole history; chat reads the latest MAX_LINES (summary_facts)."""
    sections = {}
    for section in SECTIONS:
        seen, lines = set(), []
        for report in reports.values():
            for line in report.get("sections", {}).get(section) or []:
                key = re.sub(r"[^a-z0-9]+", " ", f"{line.get('date', '')} {line['text']}".lower()).strip()
                if key not in seen:  # ponytail: exact repeats only; the same fact worded twice stays twice
                    seen.add(key)
                    when = _sort_date(line, report.get("report_date"))
                    lines.append({**line, "when": "" if when == "9999" else when})
        lines.sort(key=lambda l: l["when"] or "9999")  # stable: same-day lines keep their page order
        sections[section] = lines
    return sections


def build_patient_summary(patient_id: str, chunks: List[Dict[str, Any]],
                          previous: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
    """ENGINE_API_PLAN §6.3: one model call per report, merged by code. A report already in
    `previous` keeps its lines (report ids never change), so a new document costs only its own
    reports. A report whose call fails is left out and retried at the next build."""
    from core.storage import utc_now

    by_report: Dict[str, List[Dict[str, Any]]] = {}
    for c in chunks:
        if c.get("evidence_record"):
            by_report.setdefault(c["evidence_record"].get("report_id") or "", []).append(c)
    cached = (previous or {}).get("reports") or {}
    reports, failed = {}, []
    for report_id, report_chunks in by_report.items():
        if report_id in cached:
            reports[report_id] = cached[report_id]
            continue
        try:
            reports[report_id] = summarise_report(report_chunks)
        except Exception as e:  # one unreadable reply must not lose the whole summary
            print(f"[summary] {patient_id} {report_id}: {type(e).__name__}: {e}")
            failed.append(report_id)
    return {"patient_id": patient_id, "generated_at": utc_now(), "sections": merge_reports(reports),
            "failed_reports": failed, "reports": reports,
            "rejected": [{**r, "report_id": rid} for rid, rep in reports.items() for r in rep.get("rejected") or []]}


def load_patient_summary(patient_id: str, data_dir: Optional[Path] = None) -> Optional[Dict[str, Any]]:
    path = summary_path(patient_id, data_dir)
    return json.loads(path.read_text(encoding="utf-8")) if path.exists() else None


def summary_gaps(summary: Dict[str, Any], low_legibility_pages: int, undated_reports: int,
                 failed_documents: List[str]) -> List[str]:
    """What the summary may be missing, stated by code (§5.5), never by the model."""
    gaps = []
    if low_legibility_pages:
        one = low_legibility_pages == 1
        gaps.append(f"{_n(low_legibility_pages, 'page')} {'was' if one else 'were'} "
                    f"hard to read; values on {'it' if one else 'them'} may be misread.")
    if undated_reports:
        gaps.append(f"{_n(undated_reports, 'report')} {'has' if undated_reports == 1 else 'have'} no date.")
    if failed_documents:
        gaps.append(f"{_n(len(failed_documents), 'document')} could not be processed and "
                    f"{'is' if len(failed_documents) == 1 else 'are'} not included: {', '.join(failed_documents)}.")
    if summary.get("failed_reports"):
        gaps.append(f"{_n(len(summary['failed_reports']), 'report')} could not be summarised.")
    for section in SECTIONS:
        if not (summary.get("sections") or {}).get(section):
            gaps.append(f"No {_NOUN[section]} information was found in the processed documents.")
    return gaps


def _n(count: int, noun: str) -> str:
    return f"{count} {noun}{'' if count == 1 else 's'}"


def save_patient_summary(summary: Dict[str, Any], data_dir: Optional[Path] = None) -> Path:
    return atomic_write_json(summary_path(summary["patient_id"], data_dir), summary)


def summary_facts(patient_id: str, question: str, data_dir: Optional[Path] = None) -> List[Dict[str, Any]]:
    """The summary lines a question reads, as facts. Uploads have no summary file: []."""
    path = summary_path(patient_id, data_dir)
    if not path.exists():
        return []
    sections = json.loads(path.read_text(encoding="utf-8")).get("sections") or {}
    return [{"text": _line_text(line), "patient_id": patient_id,
             "evidence_id": line["evidence_id"], "confidence": 1.0, "retrieval": "summary"}
            for name, pattern in _ASKS.items() if pattern.search(question)
            for line in (sections.get(name) or [])[-MAX_LINES[name]:]]  # the prompt's budget: the latest lines
