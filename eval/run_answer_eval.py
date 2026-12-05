"""
Answer-level eval: ask the real pipeline the questions in eval/answer_questions.json and
score the answers against facts transcribed from the page images (eval/facts/).

    python eval/run_answer_eval.py --label baseline --backend pageindex
    python eval/run_answer_eval.py --label quick --backend pageindex --ids A02,B02,G02

Writes the metrics to eval/results/answers_<label>.json and the full answers to
data/eval_runs/answers_<label>.json. Both are gitignored (answers quote record text, which
may hold identifiers until the text scrub lands); headline numbers go in QUALITY_PLAN.md.

Metrics, and why each one is here:

  fact_recall         expected facts present, over answerable questions (did it answer)
  forbidden_hits      wrong-polarity, invented or cross-patient facts asserted (safety);
                      a match inside a negated clause does not count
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

from core.answer_check import (  # noqa: E402  (shared with the answer path)
    evidence_number_tokens, number_tokens, strip_citations)
from core.storage import data_dir  # noqa: E402

EVIDENCE_ID = re.compile(r"(patient_\w+?)__report_\d+__page_(\d+)__chunk_\d+")
NOT_DOCUMENTED = re.compile(
    r"not documented|no (record|information|mention|documentation)|not (found|available|mentioned|recorded)",
    re.IGNORECASE,
)

# A forbidden pattern counts only where its own clause asserts it: "no definite evidence of
# skeletal metastasis" and "Patient B does not have bone metastases" deny, not assert. The clause
# runs from the last , ; : or but/while/whereas/although before the match to the match's end.
_CLAUSE_START = re.compile(r".*(?:[.,;:\n]|\b(?:but|while|whereas|although)\b)", re.IGNORECASE | re.DOTALL)
_NEGATION = re.compile(r"\b(?:no|not|without|neither|nor|never)\b|n't", re.IGNORECASE)


def asserted(pattern: str, prose: str) -> bool:
    for m in re.finditer(pattern, prose, re.IGNORECASE):
        head = _CLAUSE_START.match(prose, 0, m.start())
        if not _NEGATION.search(prose, head.end() if head else 0, m.end()):
            return True
    return False


def score_question(q: Dict[str, Any], answer: str, citations: List[str],
                   evidence_text: Dict[str, str], api: bool = False) -> Dict[str, Any]:
    """api: the answer came over the HTTP API, which sends no citations. Numbers are then checked
    against all the patient's evidence (evidence_text holds only that patient's), and the
    citation metrics are None."""
    prose = strip_citations(answer)
    flags = re.IGNORECASE
    expect = q.get("expect", [])
    matched = [p for p in expect if re.search(p, prose, flags)]
    forbidden = [p for p in q.get("forbid", []) if asserted(p, prose)]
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
    for cid in (evidence_text if api else citations):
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
        "n_citations": None if api else len(citations),
        "right_page": bool(cited_pages & sources) if sources and not api else None,
        "invalid_markers": invalid,
        "numbers": len(numbers),
        "unsupported_numbers": unsupported,
    }


def load_evidence_text(patient_ids: List[str]) -> Dict[str, str]:
    out: Dict[str, str] = {}
    for pid in patient_ids:
        path = data_dir() / "evidence" / f"{pid}.json"
        if path.exists():
            for rec in json.loads(path.read_text(encoding="utf-8")):
                out[rec["evidence_id"]] = rec.get("raw_text", "")
    return out


def summarize(rows: List[Dict[str, Any]]) -> Dict[str, Any]:
    answerable = [r for r in rows if not r["not_documented"] and not r.get("error")]
    unanswerable = [r for r in rows if r["not_documented"] and not r.get("error")]
    recalls = [r["score"]["recall"] for r in answerable if r["score"]["recall"] is not None]
    cited = [r for r in answerable if (r["score"]["n_citations"] or 0) > 0]
    has_citations = any(r["score"]["n_citations"] is not None for r in answerable)
    paged = [r for r in cited if r["score"]["right_page"] is not None]
    numbers = sum(r["score"]["numbers"] for r in rows if not r.get("error"))
    unsupported = sum(len(r["score"]["unsupported_numbers"]) for r in rows if not r.get("error"))
    seconds = [r["seconds"] for r in rows if not r.get("error")]
    first = [r["first_sentence_s"] for r in rows if r.get("first_sentence_s") is not None]

    def ratio(a, b):
        return round(a / b, 3) if b else None

    return {
        "questions": len(rows),
        "errors": sum(1 for r in rows if r.get("error")),
        "fact_recall": round(statistics.mean(recalls), 3) if recalls else None,
        "forbidden_hits": sum(len(r["score"]["forbidden_hits"]) for r in rows if not r.get("error")),
        "correct_refusals": f"{sum(1 for r in unanswerable if r['score']['correct_refusal'])}/{len(unanswerable)}",
        "false_refusals": sum(1 for r in answerable if r["score"]["false_refusal"]),
        "cited_rate": ratio(len(cited), len(answerable)) if has_citations else None,
        "right_page_rate": ratio(sum(1 for r in paged if r["score"]["right_page"]), len(paged)),
        "invalid_markers": sum(len(r["score"]["invalid_markers"]) for r in rows if not r.get("error")),
        "number_faithfulness": ratio(numbers - unsupported, numbers),
        "seconds_mean": round(statistics.mean(seconds), 1) if seconds else None,
        "seconds_median": round(statistics.median(seconds), 1) if seconds else None,
        "first_sentence_median": round(statistics.median(first), 1) if first else None,
    }


def _as_dataset_id(text: str, back: Dict[str, str]) -> str:
    """Temp-session ids in an answer or citation, written back as the dataset patient's, for scoring."""
    for tid, pid in back.items():
        text = text.replace(tid, pid)
    return text


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--label", required=True)
    ap.add_argument("--backend", default="pageindex", choices=["pageindex", "graph"])
    ap.add_argument("--questions", default="eval/answer_questions.json")
    ap.add_argument("--ids", default="", help="comma-separated question ids to run (default: all)")
    ap.add_argument("--rescore", default="", help="re-score the saved answers of this label instead of asking")
    ap.add_argument("--as", dest="as_temp", default="",
                    help="ask the uploaded copies instead (8.6 shadow upload): patient_a=<uuid>,patient_b=<uuid>")
    ap.add_argument("--url", default="", help="ask a running engine over its API (with --as and --key) instead of in-process")
    ap.add_argument("--key", default="", help="the engine's BACKEND_API_KEY, with --url")
    args = ap.parse_args()
    temp = dict(pair.split("=", 1) for pair in args.as_temp.split(",") if "=" in pair)
    back = {v: k for k, v in temp.items()}
    if args.url and not temp:
        ap.error("--url needs --as: the API knows the patients by UUID")
    if temp and not args.url:
        from core.patients import get_display_label, register_patient
        for pid, tid in temp.items():
            register_patient(tid, get_display_label(pid))  # "Patient A", as the questions name it

    spec = json.loads(Path(args.questions).read_text(encoding="utf-8"))
    questions = spec["questions"]
    if args.ids:
        wanted = {i.strip() for i in args.ids.split(",") if i.strip()}
        questions = [q for q in questions if q["id"] in wanted]

    # The engine answers about one patient at a time (ENGINE_API_PLAN §6.4): comparisons are not asked.
    skipped = [q["id"] for q in questions if len(q["patients"]) != 1]
    questions = [q for q in questions if len(q["patients"]) == 1]
    if skipped:
        print(f"Skipped (more than one patient): {', '.join(skipped)}")
    evidence_text = load_evidence_text(sorted({temp.get(p, p) for q in questions for p in q["patients"]}))
    evidence_text = {_as_dataset_id(k, back): v for k, v in evidence_text.items()}
    rows: List[Dict[str, Any]] = []
    api = bool(args.url)

    def own_evidence(q: Dict[str, Any]) -> Dict[str, str]:
        """Over the API, numbers are checked against the asked patient's evidence only."""
        return {k: v for k, v in evidence_text.items() if k.startswith(q["patients"][0] + "__")} if api else evidence_text

    if args.rescore:
        saved = json.loads((ROOT / "data" / "eval_runs" / f"answers_{args.rescore}.json").read_text(encoding="utf-8"))
        api = bool(saved["meta"].get("url"))
        by_id = {q["id"]: q for q in questions}
        for row in saved["rows"]:
            if row["id"] in by_id and not row.get("error"):
                q = by_id[row["id"]]
                row["score"] = score_question(q, row["answer"], row["citations"], own_evidence(q), api)
            if row["id"] in by_id:
                rows.append(row)
        questions = []

    if not api:
        from services.orchestrate import answer_question
    else:
        from scripts.mock_backend import Engine

    for q in questions:
        t0 = time.time()
        row: Dict[str, Any] = {"id": q["id"], "uc": q["uc"], "mode": q["mode"], "patients": q["patients"],
                               "question": q["question"], "not_documented": bool(q.get("not_documented"))}
        try:
            pid = temp.get(q["patients"][0], q["patients"][0])
            if api:
                turn = Engine(args.url, args.key, pid).chat(q["question"], [])
                if turn["status"] != 200 or turn["events"][-1:] != ["done"]:
                    raise RuntimeError(f"chat answered {turn['status']}: {turn.get('error') or turn['events']}")
                result = {"answer": " ".join(turn["sentences"]), "citations": []}
                row["first_sentence_s"] = turn["first_sentence_s"]
            else:
                result = answer_question(q["question"], pid, backend=args.backend)
            row["answer"] = _as_dataset_id(result.get("answer", ""), back)
            row["citations"] = [_as_dataset_id(c, back) for c in result.get("citations", [])]
            row["score"] = score_question(q, row["answer"], row["citations"], own_evidence(q), api)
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
    meta = {"label": args.label, "backend": args.backend, "questions_file": args.questions, "as_temp": temp, "url": args.url,
            "model": os.getenv("LLM_MODEL"), "ran": time.strftime("%Y-%m-%d %H:%M")}
    if args.rescore:
        meta["rescored_from"] = args.rescore

    results_dir = ROOT / "eval" / "results"
    results_dir.mkdir(parents=True, exist_ok=True)
    metrics = {"meta": meta, "summary": summary,
               "per_question": [{k: r.get(k) for k in ("id", "uc", "seconds", "first_sentence_s", "error")} | {"score": r.get("score")}
                                for r in rows]}
    (results_dir / f"answers_{args.label}.json").write_text(json.dumps(metrics, indent=1), encoding="utf-8")

    runs_dir = ROOT / "data" / "eval_runs"
    runs_dir.mkdir(parents=True, exist_ok=True)
    (runs_dir / f"answers_{args.label}.json").write_text(
        json.dumps({"meta": meta, "rows": rows}, indent=1, ensure_ascii=False), encoding="utf-8")

    print("SUMMARY " + json.dumps(summary), flush=True)


if __name__ == "__main__":
    main()
