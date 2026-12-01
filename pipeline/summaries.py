"""
QUALITY_PLAN 3.2: build-time patient summaries, every line cited and checked by code.

Once per persistent patient, `gpt-5.4-mini` reads every page and writes a dated
timeline, a treatment history and a diagnosis/staging/receptor snapshot. Each line
cites the one page it came from; code (5.4's number check) rejects a line whose page
does not exist or does not hold its numbers and dates. The result is saved to
data/graph/{patient_id}_summary.json, which both images ship, and at question time
the matching sections go to the local model beside the retrieved evidence.

Lab series are not summarised here: the graph and the PageIndex structured facts
already hold them, and the lab templates (5.3) state them by code.
"""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

from core.answer_check import split_sentences, unsupported_numbers

_ROOT = Path(__file__).resolve().parent.parent

SECTIONS = {
    "diagnosis": "Diagnoses, cancer type, stage, grade, receptor and biomarker results, spread (metastases), "
                 "each with the date it was documented.",
    "treatments": "Treatments actually given: surgeries, chemotherapy regimens with cycle numbers and dates, "
                  "radiotherapy, hormone and targeted therapy. A drug that is only planned, recommended or "
                  "listed in a protocol is written as planned or recommended, never as given.",
    "timeline": "The clinical course in date order: diagnosis, tests, scans, treatments and changes, one event per line.",
}
MAX_LINES = {"diagnosis": 12, "treatments": 15, "timeline": 25}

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
    return Path(data_dir or _ROOT / "data") / "graph" / f"{patient_id}_summary.json"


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


def build_patient_summary(patient_id: str, chunks: List[Dict[str, Any]]) -> Dict[str, Any]:
    """One external-model call per patient [build]; persistent patients only."""
    from core.external import require_build_access
    from core.llm_client import chat, parse_json_object

    require_build_access(patient_id)
    evidence = _evidence(chunks)
    label_to_id = {f"P{i}": ev for i, ev in enumerate(evidence, 1)}
    meta = {c["evidence_record"]["evidence_id"]: c["evidence_record"] for c in chunks if c.get("evidence_record")}
    pages = "\n\n".join(
        f"[{lab}] {meta[ev].get('report_type') or 'REPORT'}, record date {meta[ev].get('report_date') or 'unknown'}\n"
        f"{meta[ev].get('raw_text') or ''}" for lab, ev in label_to_id.items())
    task = "\n".join(f"- {s}: {d}" for s, d in SECTIONS.items())
    reply = chat(messages=[{"role": "user", "content": f"PAGES:\n{pages}\n\nWrite these sections:\n{task}"}],
                 system=SUMMARY_SYSTEM_PROMPT, task="build", use_external=True, json_schema=_schema(),
                 max_retries=2, retry_delay_seconds=4.0)
    parsed = parse_json_object(reply) or {}

    out: Dict[str, Any] = {"patient_id": patient_id, "sections": {}, "rejected": []}
    for section in SECTIONS:
        lines = [{"date": str(l.get("date") or ""), "text": str(l.get("text") or ""),
                  "evidence_id": label_to_id.get(str(l.get("source") or "").strip("[] "))}
                 for l in parsed.get(section) or [] if isinstance(l, dict) and l.get("text")]
        kept, rejected = checked_lines(lines, evidence)
        out["sections"][section] = kept
        out["rejected"] += [{**r, "section": section} for r in rejected]
    return out


def save_patient_summary(summary: Dict[str, Any], data_dir: Optional[Path] = None) -> Path:
    path = summary_path(summary["patient_id"], data_dir)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(summary, ensure_ascii=False, indent=1), encoding="utf-8")
    return path


def summary_facts(patient_id: str, question: str, data_dir: Optional[Path] = None) -> List[Dict[str, Any]]:
    """The summary lines a question reads, as facts. Uploads have no summary file: []."""
    path = summary_path(patient_id, data_dir)
    if not path.exists():
        return []
    sections = json.loads(path.read_text(encoding="utf-8")).get("sections") or {}
    return [{"text": f"Record summary ({name}): {_line_text(line)}", "patient_id": patient_id,
             "evidence_id": line["evidence_id"], "confidence": 1.0, "retrieval": "summary"}
            for name, pattern in _ASKS.items() if pattern.search(question)
            for line in sections.get(name) or []]
