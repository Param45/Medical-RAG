"""
QUALITY_PLAN 0.2: an independent second reading of the fact sheets.

    python eval/crosscheck_facts.py            # build machine: ALLOW_EXTERNAL_APIS=true

`gpt-5.4-mini` reads each page's Azure OCR text into the fact-sheet shape; code compares
the hard facts with eval/facts/ (transcribed from the page images). Each disagreement is
then settled by looking at the page image. Readings and disagreements quote record text,
so they go to the gitignored data/eval_runs/; a reading is cached per page, so a re-run
only compares.
"""

from __future__ import annotations

import json
import os
import re
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
os.chdir(ROOT)

from dotenv import load_dotenv  # noqa: E402

load_dotenv()

from core.llm_client import chat, parse_json_object  # noqa: E402

OUT = ROOT / "data" / "eval_runs"
READINGS = OUT / "crosscheck_readings.json"
REPORT = OUT / "crosscheck_disagreements.json"

_ITEM = lambda props: {"type": "array", "items": {"type": "object", "properties": props}}  # noqa: E731
_S = {"type": "string"}
SCHEMA = {
    "type": "object",
    "properties": {
        "doc_type": _S,
        "doc_date": _S,
        "diagnoses": _ITEM({"name": _S, "status": {"type": "string", "enum": ["present", "negated", "uncertain"]}}),
        "procedures": _ITEM({"name": _S, "date": _S}),
        "medications": _ITEM({"name": _S, "dose": _S, "date": _S, "given": {"type": "boolean"}}),
        "biomarkers": _ITEM({"marker": _S, "value": _S, "detail": _S, "date": _S}),
        "staging": _ITEM({"system": _S, "value": _S, "date": _S}),
        "labs": _ITEM({"test": _S, "value": _S, "unit": _S, "date": _S}),
    },
}

SYSTEM = """You transcribe one page of a medical record into structured facts. Record what the page says, not a clinical interpretation.
- doc_date: the date the document is about (examination, report, administration), not a registration or print date. ISO YYYY-MM-DD; "" if none.
- diagnoses: every condition or finding named, with status present, negated ("No ascites" -> negated) or uncertain ("?", "suspicious", "likely").
- medications: given=true only when the page records it as administered; false when planned, advised or stopped.
- labs: one entry per test per date column, the value exactly as printed.
- biomarkers: ER, PR, HER2, Ki-67 and similar, with the printed score in detail.
- Dates ISO. Leave out names, phone numbers, addresses and hospital ids."""


def _tokens(name: str) -> set:
    t = re.sub(r"her[\s\-/]*2", "her2", (name or "").lower())
    return {w[:6] for w in re.findall(r"[a-z0-9]+", t) if len(w) > 1} - {"of", "the", "and", "with", "in"}


def _match(name: str, others: List[Dict[str, Any]], key: str) -> Optional[Dict[str, Any]]:
    """The other reading's item with the most name overlap, if at least half."""
    a = _tokens(name)
    best, score = None, 0.0
    for o in others:
        b = _tokens(o.get(key, ""))
        if a and b:
            s = len(a & b) / min(len(a), len(b))
            if s > score:
                best, score = o, s
    return best if score >= 0.5 else None


def _num(v: Any) -> Optional[str]:
    m = re.search(r"\d+(?:\.\d+)?", str(v or "").replace(",", ""))
    return m.group(0).lstrip("0").rstrip("0").rstrip(".") if m else None


def _sheet_labs(page: Dict[str, Any]) -> List[Dict[str, str]]:
    rows = []
    for lab in page.get("labs") or []:
        if isinstance(lab.get("values"), dict):
            rows += [{"test": lab["test"], "date": d, "value": v} for d, v in lab["values"].items()]
        else:
            rows.append({"test": lab.get("test", ""), "date": lab.get("date", page.get("doc_date", "")),
                         "value": lab.get("value", "")})
    return rows


def compare(page: Dict[str, Any], gpt: Dict[str, Any]) -> List[Dict[str, Any]]:
    out: List[Dict[str, Any]] = []

    def add(kind: str, priority: str, sheet: Any, reading: Any) -> None:
        out.append({"kind": kind, "priority": priority, "sheet": sheet, "gpt": reading})

    sd, gd = page.get("doc_date") or "", gpt.get("doc_date") or ""
    if sd and gd and sd[:10] != gd[:10]:
        add("doc_date", "high", sd, gd)

    for d in page.get("diagnoses") or []:
        m = _match(d.get("name", ""), gpt.get("diagnoses") or [], "name")
        if m and m.get("status") != d.get("status"):
            add("diagnosis_status", "high", d, m)
    for d in gpt.get("diagnoses") or []:
        if d.get("status") in ("present", "negated") and not _match(d.get("name", ""), page.get("diagnoses") or [], "name"):
            add("diagnosis_only_in_gpt", "medium", None, d)

    glabs = [x for x in gpt.get("labs") or []]
    for row in _sheet_labs(page):
        same_date = [g for g in glabs if (g.get("date") or "")[:10] == str(row["date"])[:10]]
        if not same_date and not re.match(r"\d{4}-\d{2}-\d{2}", str(row["date"])):
            same_date = glabs  # an undated column ("col2"): compare by test name alone
        m = _match(row["test"], same_date, "test")
        if m and _num(m.get("value")) and _num(row["value"]) and _num(m.get("value")) != _num(row["value"]):
            add("lab_value", "high", row, m)

    for b in page.get("biomarkers") or []:
        m = _match(b.get("marker", ""), gpt.get("biomarkers") or [], "marker")
        if not m:
            continue
        sv, gv = (b.get("value") or "").lower(), (m.get("value") or "").lower()
        pos = lambda v: "pos" in v or "+" in v  # noqa: E731
        if ("neg" in sv) != ("neg" in gv) or pos(sv) != pos(gv):
            add("biomarker_value", "high", b, m)

    for s in page.get("staging") or []:
        m = _match(s.get("system", "") + " " + s.get("value", ""), gpt.get("staging") or [], "value")
        if m and re.sub(r"\W", "", (m.get("value") or "").lower()) != re.sub(r"\W", "", (s.get("value") or "").lower()):
            add("staging", "medium", s, m)

    for med in page.get("medications") or []:
        m = _match(med.get("name", ""), gpt.get("medications") or [], "name")
        if m and isinstance(med.get("given"), bool) and isinstance(m.get("given"), bool) and m["given"] != med["given"]:
            add("medication_given", "high", med, m)
    return out


def read_page(text: str) -> Dict[str, Any]:
    reply = chat(messages=[{"role": "user", "content": f"Page text (OCR):\n{text}"}], system=SYSTEM,
                 task="build", use_external=True, json_schema=SCHEMA, max_retries=2, retry_delay_seconds=5.0)
    return parse_json_object(reply) or {}


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    readings: Dict[str, Any] = json.loads(READINGS.read_text(encoding="utf-8")) if READINGS.exists() else {}
    report: List[Dict[str, Any]] = []
    for pid in ("patient_a", "patient_b"):
        sheet = json.loads((ROOT / "eval" / "facts" / f"{pid}.json").read_text(encoding="utf-8"))
        for page in sheet["pages"]:
            key = f"{pid}/{page['page']}"
            if key not in readings:
                ocr = json.loads((ROOT / "data" / "ocr" / pid / f"page_{page['page']}.json").read_text(encoding="utf-8"))
                if ocr.get("engine") != "azure-layout":
                    raise SystemExit(f"{key} is not Azure text; run the Azure OCR first")
                readings[key] = read_page(ocr.get("raw_text", ""))
                READINGS.write_text(json.dumps(readings, indent=1, ensure_ascii=False), encoding="utf-8")
            for d in compare(page, readings[key]):
                report.append({"patient": pid, "page": page["page"], **d})
    REPORT.write_text(json.dumps(report, indent=1, ensure_ascii=False), encoding="utf-8")

    counts: Dict[Tuple[str, str], int] = {}
    for d in report:
        counts[(d["priority"], d["kind"])] = counts.get((d["priority"], d["kind"]), 0) + 1
    print(f"pages read: {len(readings)}; disagreements: {len(report)}")
    for (prio, kind), n in sorted(counts.items()):
        print(f"  {prio:6} {kind:24} {n}")


if __name__ == "__main__":
    main()
