"""
QUALITY_PLAN 2.4: score report types and dates against the fact sheets, page by page.

    python eval/run_report_eval.py            # scores data/reports/
    python eval/run_report_eval.py --resplit  # re-splits data/ocr/ with the current rules first

A page gets the type and date of the report span that holds it. Date accuracy counts pages
whose sheet has a single document date (multi-date flowsheets are left out). Pipeline type
names that only differ in spelling from the sheet's are mapped by ALIASES.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path
from typing import Dict, List, Optional

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
os.chdir(ROOT)

PATIENTS = ("patient_a", "patient_b")
ALIASES = {
    "LAB_REPORT_GENERAL": "LAB_REPORT",
    "RADIOLOGY_USG": "RADIOLOGY_ULTRASOUND",
    "RADIOLOGY_BONE_SCAN": "NUCLEAR_BONE_SCAN",
    "CLINICIAN_PROGRESS_NOTE": "CLINICAL_NOTES",
    "CONSULTATION_NOTE": "CLINICAL_NOTES",
    "OPD_NOTE": "CLINICAL_NOTES",
}


def canon(t: Optional[str]) -> str:
    return ALIASES.get(t or "", t or "")


def page_view(spans: List[Dict]) -> Dict[int, Dict]:
    return {p: s for s in spans for p in range(s["page_start"], s["page_end"] + 1)}


def score(sheet_pages: List[Dict], spans: List[Dict]) -> Dict:
    view = page_view(spans)
    rows = []
    for pg in sheet_pages:
        span = view.get(pg["page"], {})
        rows.append({"page": pg["page"], "sheet_type": pg.get("doc_type"), "type": span.get("report_type"),
                     "sheet_date": pg.get("doc_date"), "date": span.get("report_date"),
                     "type_ok": canon(span.get("report_type")) == canon(pg.get("doc_type")),
                     # a month-only sheet date ("2018-05") accepts any day of that month
                     "date_ok": (span.get("report_date") or "").startswith(pg["doc_date"]) if pg.get("doc_date") else None})
    dated = [r for r in rows if r["date_ok"] is not None]
    return {"pages": len(rows), "type_ok": sum(r["type_ok"] for r in rows),
            "dated_pages": len(dated), "date_ok": sum(r["date_ok"] for r in dated),
            "date_missing": sum(1 for r in dated if not r["date"]), "rows": rows}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--resplit", action="store_true")
    ap.add_argument("--show", action="store_true", help="list the wrong pages")
    ap.add_argument("--as", dest="as_temp", default="",
                    help="score temp sessions' spans (8.6 shadow upload): patient_a=temp_...,patient_b=temp_...")
    args = ap.parse_args()
    temp = dict(pair.split("=", 1) for pair in args.as_temp.split(",") if "=" in pair)
    total = {"pages": 0, "type_ok": 0, "dated_pages": 0, "date_ok": 0, "date_missing": 0}
    for pid in PATIENTS:
        sheet = json.loads((ROOT / "eval" / "facts" / f"{pid}.json").read_text(encoding="utf-8"))["pages"]
        if args.resplit:
            from pipeline.split_reports import split_patient_reports
            spans = [r.to_dict() for r in split_patient_reports(temp.get(pid, pid))]
        else:
            spans = json.loads((ROOT / "data" / "reports" / f"{temp.get(pid, pid)}.json").read_text(encoding="utf-8"))
        s = score(sheet, spans)
        for k in total:
            total[k] += s[k]
        print(f"{pid}: {len(spans)} reports | type {s['type_ok']}/{s['pages']} | "
              f"date {s['date_ok']}/{s['dated_pages']} (missing {s['date_missing']})")
        if args.show:
            for r in s["rows"]:
                if not r["type_ok"] or r["date_ok"] is False:
                    print(f"   p{r['page']:<3} type {r['type']!s:24} sheet {r['sheet_type']!s:24} "
                          f"date {r['date']!s:10} sheet {r['sheet_date']}")
    print(f"all: type {total['type_ok']}/{total['pages']} = {total['type_ok'] / total['pages']:.2f} | "
          f"date {total['date_ok']}/{total['dated_pages']} = {total['date_ok'] / total['dated_pages']:.2f}")


if __name__ == "__main__":
    main()
