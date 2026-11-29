"""
Answer-level eval: ask the real pipeline the questions in eval/answer_questions.json and
score the answers against facts transcribed from the page images (eval/facts/).

    python eval/run_answer_eval.py --label baseline --backend pageindex
    python eval/run_answer_eval.py --label quick --backend pageindex --ids A02,B02,G02

Writes the metrics to eval/results/answers_<label>.json (tracked) and the full answers to
data/eval_runs/answers_<label>.json (gitignored: answers quote record text, which may hold
identifiers until the text scrub lands).

Metrics, and why each one is here:

  fact_recall         expected facts present, over answerable questions (did it answer)
  forbidden_hits      wrong-polarity, invented or cross-patient facts asserted (safety)
  correct_refusals    unanswerable questions answered "not documented" without inventing
  false_refusals      answerable questions answered only with "not documented"
  cited_rate          answerable questions with at least one valid citation
  right_page_rate     of those, how often a citation points at a page holding the answer
  invalid_markers     bracketed evidence ids in the text that are not real citations
  number_faithfulness numbers in answers that occur in the evidence they cite.
                      Approximate: OCR noise in the evidence can hide a correct number.
"""

from __future__ import annotations

import argparse
import json
import os
import re
import statistics
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Set

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
os.chdir(ROOT)

from dotenv import load_dotenv

load_dotenv()

EVIDENCE_ID = re.compile(r"(patient_\w+?)__report_\d+__page_(\d+)__chunk_\d+")
NOT_DOCUMENTED = re.compile(
    r"not documented|no (record|information|mention|documentation)|not (found|available|mentioned|recorded)",
    re.IGNORECASE,
)
_MONTHS = {m: i for i, m in enumerate(
    ["jan", "feb", "mar", "apr", "may", "jun", "jul", "aug", "sep", "oct", "nov", "dec"], 1)}


def _norm_number(tok: str) -> str:
    """'1.10' -> '1.1', '06' -> '6', so equal values compare equal."""
    if "." in tok:
        tok = tok.rstrip("0").rstrip(".")
    return tok.lstrip("0") or "0"


def number_tokens(text: str) -> Set[str]:
    # Digits glued to a preceding letter are names, not values: HER2, T3N0M0, pT1c, C3.
    return {_norm_number(t) for t in re.findall(r"(?<![A-Za-z\d.])\d+(?:\.\d+)?", text or "")}


def evidence_number_tokens(text: str) -> Set[str]:
    """Numbers in the evidence, plus day/month/4-digit year of every date it contains,
    so an answer writing 2016-12-03 matches evidence that wrote 03-Dec-16."""
    toks = number_tokens(text)
    for d, m, y in re.findall(r"\b(\d{1,2})(?:st|nd|rd|th)?[-/. ]+(\d{1,2}|[A-Za-z]{3,9})[-/., ]+(\d{2,4})\b", text or ""):
        month = _MONTHS.get(m[:3].lower()) if m.isalpha() else int(m)
        year = y if len(y) == 4 else "20" + y
        if month:
            toks |= {_norm_number(d), str(month), year}
    for m, y in re.findall(r"\b([A-Za-z]{3,9})[a-z]*,?\s+(\d{4})\b", text or ""):
        if m[:3].lower() in _MONTHS:
            toks |= {str(_MONTHS[m[:3].lower()]), y}
    return toks


def strip_citations(answer: str) -> str:
    return re.sub(r"\[[^\[\]]*\]", " ", answer or "")


def score_question(q: Dict[str, Any], answer: str, citations: List[str],
                   evidence_text: Dict[str, str]) -> Dict[str, Any]:
    prose = strip_citations(answer)
    flags = re.IGNORECASE
    expect = q.get("expect", [])
    matched = [p for p in expect if re.search(p, prose, flags)]
    forbidden = [p for p in q.get("forbid", []) if re.search(p, prose, flags)]
    refused = bool(NOT_DOCUMENTED.search(prose))
    not_doc = bool(q.get("not_documented"))

    markers = {m.group(0) for m in EVIDENCE_ID.finditer(answer or "")}
    invalid = sorted(markers - set(citations))

    cited_pages = set()
    for cid in citations:
        m = EVIDENCE_ID.search(cid)
        if m:
            cited_pages.add((m.group(1), int(m.group(2))))
    sources = {(pid, p) for pid, pages in q.get("source_pages", {}).items() for p in pages}

    support = set()
    for cid in citations:
        support |= evidence_number_tokens(evidence_text.get(cid, ""))
    asked = number_tokens(q["question"])
    numbers = sorted(number_tokens(prose) - asked)
    unsupported = [n for n in numbers if n not in support]

    return {
        "recall": (len(matched) / len(expect)) if expect else None,
        "missed": [p for p in expect if p not in matched],
        "forbidden_hits": forbidden,
        "refused": refused,
        "correct_refusal": (refused and not forbidden) if not_doc else None,
        "false_refusal": (refused and not matched) if not not_doc else None,
        "n_citations": len(citations),
        "right_page": bool(cited_pages & sources) if sources else None,
        "invalid_markers": invalid,
        "numbers": len(numbers),
        "unsupported_numbers": unsupported,
    }


def load_evidence_text(patient_ids: List[str]) -> Dict[str, str]:
    out: Dict[str, str] = {}
    for pid in patient_ids:
        path = ROOT / "data" / "evidence" / f"{pid}.json"
        if path.exists():
            for rec in json.loads(path.read_text(encoding="utf-8")):
                out[rec["evidence_id"]] = rec.get("raw_text", "")
    return out


def summarize(rows: List[Dict[str, Any]]) -> Dict[str, Any]:
    answerable = [r for r in rows if not r["not_documented"] and not r.get("error")]
    unanswerable = [r for r in rows if r["not_documented"] and not r.get("error")]
    recalls = [r["score"]["recall"] for r in answerable if r["score"]["recall"] is not None]
    cited = [r for r in answerable if r["score"]["n_citations"] > 0]
    paged = [r for r in cited if r["score"]["right_page"] is not None]
    numbers = sum(r["score"]["numbers"] for r in rows if not r.get("error"))
    unsupported = sum(len(r["score"]["unsupported_numbers"]) for r in rows if not r.get("error"))
    seconds = [r["seconds"] for r in rows if not r.get("error")]

    def ratio(a, b):
        return round(a / b, 3) if b else None

    return {
        "questions": len(rows),
        "errors": sum(1 for r in rows if r.get("error")),
        "fact_recall": round(statistics.mean(recalls), 3) if recalls else None,
        "forbidden_hits": sum(len(r["score"]["forbidden_hits"]) for r in rows if not r.get("error")),
        "correct_refusals": f"{sum(1 for r in unanswerable if r['score']['correct_refusal'])}/{len(unanswerable)}",
        "false_refusals": sum(1 for r in answerable if r["score"]["false_refusal"]),
        "cited_rate": ratio(len(cited), len(answerable)),
        "right_page_rate": ratio(sum(1 for r in paged if r["score"]["right_page"]), len(paged)),
        "invalid_markers": sum(len(r["score"]["invalid_markers"]) for r in rows if not r.get("error")),
        "number_faithfulness": ratio(numbers - unsupported, numbers),
        "seconds_mean": round(statistics.mean(seconds), 1) if seconds else None,
        "seconds_median": round(statistics.median(seconds), 1) if seconds else None,
    }


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--label", required=True)
    ap.add_argument("--backend", default="pageindex", choices=["pageindex", "graph"])
    ap.add_argument("--questions", default="eval/answer_questions.json")
    ap.add_argument("--ids", default="", help="comma-separated question ids to run (default: all)")
    args = ap.parse_args()

    from services.orchestrate import answer_question

    spec = json.loads(Path(args.questions).read_text(encoding="utf-8"))
    questions = spec["questions"]
    if args.ids:
        wanted = {i.strip() for i in args.ids.split(",") if i.strip()}
        questions = [q for q in questions if q["id"] in wanted]

    evidence_text = load_evidence_text(sorted({p for q in questions for p in q["patients"]}))
    rows: List[Dict[str, Any]] = []
    for q in questions:
        t0 = time.time()
        row: Dict[str, Any] = {"id": q["id"], "uc": q["uc"], "mode": q["mode"], "patients": q["patients"],
                               "question": q["question"], "not_documented": bool(q.get("not_documented"))}
        try:
            result = answer_question(q["question"], q["mode"], q["patients"], args.backend)
            row["answer"] = result.get("answer", "")
            row["citations"] = result.get("citations", [])
            row["score"] = score_question(q, row["answer"], row["citations"], evidence_text)
        except Exception as exc:  # one failing question must not lose the run
            row["error"] = f"{type(exc).__name__}: {exc}"
        row["seconds"] = round(time.time() - t0, 1)
        rows.append(row)
        s = row.get("score", {})
        print(f"{q['id']} recall={s.get('recall')} forbidden={len(s.get('forbidden_hits', []))} "
              f"cites={s.get('n_citations')} page_ok={s.get('right_page')} "
              f"unsupported_nums={len(s.get('unsupported_numbers', []))} {row['seconds']}s"
              + (f" ERROR {row['error']}" if row.get("error") else ""), flush=True)

    summary = summarize(rows)
    meta = {"label": args.label, "backend": args.backend, "questions_file": args.questions,
            "model": os.getenv("LLM_MODEL"), "ran": time.strftime("%Y-%m-%d %H:%M")}

    results_dir = ROOT / "eval" / "results"
    results_dir.mkdir(parents=True, exist_ok=True)
    metrics = {"meta": meta, "summary": summary,
               "per_question": [{k: r.get(k) for k in ("id", "uc", "seconds", "error")} | {"score": r.get("score")}
                                for r in rows]}
    (results_dir / f"answers_{args.label}.json").write_text(json.dumps(metrics, indent=1), encoding="utf-8")

    runs_dir = ROOT / "data" / "eval_runs"
    runs_dir.mkdir(parents=True, exist_ok=True)
    (runs_dir / f"answers_{args.label}.json").write_text(
        json.dumps({"meta": meta, "rows": rows}, indent=1, ensure_ascii=False), encoding="utf-8")

    print("SUMMARY " + json.dumps(summary), flush=True)


if __name__ == "__main__":
    main()
