"""
Summary eval (ENGINE_API_PLAN §8.4): score a patient's stored history summary against the facts
transcribed from the page images (eval/facts/).

    python eval/run_summary_eval.py --label dev                       # the dev A/B summaries
    DATA_DIR=<engine data> python eval/run_summary_eval.py --label p7_graph \\
        --as patient_a=00000000-0000-4000-8000-00000000000a,patient_b=00000000-0000-4000-8000-00000000000b

Per line (each distinct text and page counts once, whichever sections it is in):
  supported   at least half of the line's words (3+ letters, not stopwords) occur in its page's
              fact-sheet entry.
              Approximate: it catches garbled OCR and lines on the wrong page, not a wrong value.
  negated     the line names every word of a finding the page records as negated (side included),
              with no negation of its own.
Over the whole summary, with the answer eval's patterns for the questions a summary should answer:
  found       expected facts present (the questions' `expect` patterns)
  forbidden   wrong facts asserted (their `forbid` patterns, and Herceptin given: A04, B03)

Writes eval/results/summary_<label>.json.
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path
from typing import Any, Dict, List

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from core.storage import data_dir  # noqa: E402
from eval.run_answer_eval import asserted  # noqa: E402

EXPECT = {"patient_a": ["A01", "A02", "A03", "A09", "A12", "A13", "A16"],
          "patient_b": ["B01", "B02", "B04", "B05", "B06", "B07", "B11"]}
FORBID_ONLY = {"patient_a": ["A04"], "patient_b": ["B03"]}
PAGE = re.compile(r"__page_(\d+)__")
WORD = re.compile(r"[a-z]{3,}")
NEGATION = re.compile(r"\b(?:no|not|without|negative|nil|absent|free of)\b", re.IGNORECASE)
STOP = set("""the and was for had has his her per not but are its one two via any all with that this were
have been done given from into after before then than also which their there these those under
over upon about patient patients showed shows show noted note found seen received underwent
started advised planned plan following""".split())


def content_words(text: str) -> List[str]:
    return [w for w in WORD.findall(text.lower()) if w not in STOP]


def score_line(line: Dict[str, Any], page: Dict[str, Any]) -> Dict[str, Any]:
    words = content_words(line["text"])
    facts = json.dumps(page, ensure_ascii=False).lower() if page else ""
    hits = [w for w in words if w in facts]
    named = set(content_words(line["text"]))
    negated = [d["name"] for d in (page or {}).get("diagnoses", []) if d.get("status") == "negated"
               and set(content_words(d["name"].split("(")[0])) <= named and not NEGATION.search(line["text"])]
    return {"supported": bool(words) and len(hits) * 2 >= len(words), "negated": negated}


def evaluate(pid: str, summary: Dict[str, Any], facts: Dict[str, Any], questions: Dict[str, Any]) -> Dict[str, Any]:
    pages = {p["page"]: p for p in facts["pages"]}
    lines: Dict[tuple, Dict[str, Any]] = {}
    for name, section in summary["sections"].items():
        for line in section:
            m = PAGE.search(line.get("evidence_id") or "")
            key = (line["text"].strip(), int(m.group(1)) if m else None)
            lines.setdefault(key, {"text": key[0], "page": key[1], "sections": []})["sections"].append(name)
    for line in lines.values():
        line.update(score_line(line, pages.get(line["page"])))

    text = "\n".join(line["text"] for line in lines.values())
    expect = [(qid, p) for qid in EXPECT[pid] for p in questions[qid]["expect"]]
    found = [(qid, p) for qid, p in expect if re.search(p, text, re.IGNORECASE)]
    forbidden = [(qid, p) for qid in EXPECT[pid] + FORBID_ONLY[pid] for p in questions[qid].get("forbid", [])
                 if asserted(p, text)]
    rows = list(lines.values())
    return {
        "lines": len(rows),
        "supported": sum(r["supported"] for r in rows),
        "negated_asserted": sum(bool(r["negated"]) for r in rows),
        "expected_found": f"{len(found)}/{len(expect)}",
        "missed": [f"{qid}: {p}" for qid, p in expect if (qid, p) not in found],
        "forbidden": [f"{qid}: {p}" for qid, p in forbidden],
        "per_line": rows,
    }


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--label", required=True)
    ap.add_argument("--as", dest="as_ids", default="", help="patient_a=<uuid>,patient_b=<uuid>: score uploaded patients")
    args = ap.parse_args()
    ids = {p: p for p in EXPECT} | dict(pair.split("=", 1) for pair in args.as_ids.split(",") if "=" in pair)
    questions = {q["id"]: q for q in json.loads((ROOT / "eval" / "answer_questions.json").read_text(encoding="utf-8"))["questions"]}

    out: Dict[str, Any] = {"label": args.label, "data_dir": str(data_dir()), "patients": {}}
    for pid, stored in ids.items():
        path = data_dir() / "graph" / f"{stored}_summary.json"
        if not path.exists():
            print(f"{pid}: no summary at {path}")
            continue
        facts = json.loads((ROOT / "eval" / "facts" / f"{pid}.json").read_text(encoding="utf-8"))
        result = evaluate(pid, json.loads(path.read_text(encoding="utf-8")), facts, questions)
        out["patients"][pid] = result
        print(f"{pid}: {result['supported']}/{result['lines']} lines supported by their page, "
              f"{result['negated_asserted']} assert a negated finding, expected facts {result['expected_found']}, "
              f"forbidden {len(result['forbidden'])}", flush=True)
        for m in result["missed"]:
            print(f"   missed {m}")
        for f in result["forbidden"]:
            print(f"   FORBIDDEN {f}")

    results = ROOT / "eval" / "results"
    results.mkdir(parents=True, exist_ok=True)
    (results / f"summary_{args.label}.json").write_text(json.dumps(out, indent=1, ensure_ascii=False), encoding="utf-8")


if __name__ == "__main__":
    main()
