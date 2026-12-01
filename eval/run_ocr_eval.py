"""
QUALITY_PLAN 0.3: score local OCR against Azure's text of the same 76 pages.

    python eval/run_ocr_eval.py                      # the saved MinerU text (pre-Azure snapshot)
    python eval/run_ocr_eval.py --run --tag det1280  # OCR the pages afresh with local MinerU

Azure text (data/ocr/, engine azure-layout) is the reference. Scores are bag-of-tokens, so
reading order does not count: word recall/precision, and number recall (lab values and dates,
the tokens that matter most). A character error rate was left out: the two engines order a
page's lines differently, and that alone would dominate it. Fresh OCR goes to the gitignored
data/eval_runs/ocr_local/<tag>/, one file per page, so a re-run only scores.
"""

from __future__ import annotations

import argparse
import json
import os
import re
import sys
import time
from collections import Counter
from pathlib import Path
from typing import Dict, Optional

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
os.chdir(ROOT)

from pipeline.labs import parse_lab_rows  # noqa: E402
from pipeline.scrub import scrub_pages  # noqa: E402

REF = ROOT / "data" / "ocr"
SNAPSHOT = ROOT / "data" / "eval_snapshot" / "pre_azure" / "ocr"
RUNS = ROOT / "data" / "eval_runs"
PATIENTS = ("patient_a", "patient_b")

_TOKEN = re.compile(r"\d+(?:\.\d+)?|[a-z]{2,}|[ऀ-ॿ]+")


def tokens(text: str) -> Counter:
    return Counter(_TOKEN.findall((text or "").lower().replace(",", "")))


def score(ref: str, cand: str) -> Dict[str, int]:
    r, c = tokens(ref), tokens(cand)
    hit = r & c
    num = lambda bag: sum(n for t, n in bag.items() if t[0].isdigit())  # noqa: E731
    # 1.2: printed lab results the row parser reads from the candidate, as it reads them from Azure
    lab = lambda text: Counter((x["test"], x["value"]) for x in parse_lab_rows(text))  # noqa: E731
    lr, lc = lab(ref), lab(cand)
    return {"ref": sum(r.values()), "cand": sum(c.values()), "hit": sum(hit.values()),
            "ref_num": num(r), "hit_num": num(hit), "ref_lab": sum(lr.values()), "hit_lab": sum((lr & lc).values())}


def rates(s: Dict[str, int]) -> Dict[str, Optional[float]]:
    div = lambda a, b: round(a / b, 3) if b else None  # noqa: E731
    return {"word_recall": div(s["hit"], s["ref"]), "word_precision": div(s["hit"], s["cand"]),
            "number_recall": div(s["hit_num"], s["ref_num"]), "lab_rows": f"{s['hit_lab']}/{s['ref_lab']}"}


def local_text(pid: str, page: int, out_dir: Path, provider) -> str:
    path = out_dir / pid / f"page_{page}.json"
    if not path.exists():
        start = time.time()
        res = provider.ocr_page(ROOT / "data" / "pages" / pid / f"page_{page}.png", page)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps({**res.to_dict(), "seconds": round(time.time() - start, 1)},
                                   ensure_ascii=False), encoding="utf-8")
    return json.loads(path.read_text(encoding="utf-8")).get("raw_text", "")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--candidate", type=Path, default=SNAPSHOT, help="dir of <patient>/page_N.json")
    ap.add_argument("--run", action="store_true", help="OCR the pages afresh with local MinerU")
    ap.add_argument("--tag", default="current", help="name of the --run output dir")
    ap.add_argument("--det", type=int, help="detector side length for --run (1.1)")
    args = ap.parse_args()

    provider, cand_dir = None, args.candidate
    if args.run:
        from pipeline.ocr import MinerUProvider
        provider = MinerUProvider(args.det) if args.det else MinerUProvider()
        cand_dir = RUNS / "ocr_local" / args.tag

    groups: Dict[str, Counter] = {}
    pages = []
    for pid in PATIENTS:
        refs = {}
        for ref_path in REF.joinpath(pid).glob("page_*.json"):
            ref = json.loads(ref_path.read_text(encoding="utf-8"))
            if ref.get("engine") != "azure-layout":
                raise SystemExit(f"{ref_path} is not Azure text; run the Azure OCR first")
            refs[ref["page_number"]] = ref
        cands = {page: (local_text(pid, page, cand_dir, provider) if provider else json.loads(
            (cand_dir / pid / f"page_{page}.json").read_text(encoding="utf-8")).get("raw_text", ""))
            for page in refs}
        cands = scrub_pages(cands)  # the reference is scrubbed (7.2); redactions are not OCR misses
        for page in sorted(refs):
            ref = refs[page]
            s = score(ref.get("raw_text", ""), cands[page])
            kind = "handwritten" if ref.get("is_handwritten") else "printed"
            for g in ("all", pid, kind):
                groups.setdefault(g, Counter()).update(s)
            pages.append({"patient": pid, "page": page, "kind": kind, **rates(s)})

    summary = {g: rates(s) for g, s in groups.items()}
    RUNS.mkdir(parents=True, exist_ok=True)
    out = RUNS / f"ocr_eval_{args.tag if args.run else 'snapshot'}.json"
    out.write_text(json.dumps({"candidate": str(cand_dir), "summary": summary, "pages": pages}, indent=1),
                   encoding="utf-8")
    print(f"{'group':12} {'word_recall':>11} {'word_prec':>9} {'num_recall':>10} {'lab_rows':>8}")
    for g, r in summary.items():
        print(f"{g:12} {r['word_recall']!s:>11} {r['word_precision']!s:>9} {r['number_recall']!s:>10} {r['lab_rows']:>8}")
    worst = sorted((p for p in pages if p["word_recall"] is not None), key=lambda p: p["word_recall"])[:8]
    print("worst pages:", ", ".join(f"{p['patient'][-1].upper()}{p['page']} {p['word_recall']}" for p in worst))
    secs = [json.loads(f.read_text(encoding="utf-8")).get("seconds") for f in cand_dir.glob("*/page_*.json")]
    secs = [x for x in secs if x is not None]
    if secs:
        print(f"seconds per page: mean {sum(secs) / len(secs):.1f}, max {max(secs):.1f}")
    print(f"written: {out.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
