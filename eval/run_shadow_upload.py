"""
QUALITY_PLAN 8.6 (0.4): the shadow upload. Each dataset PDF goes through the engine's own
document path (services.documents.process_document) as one document of a fixed patient UUID,
local models only, and the time of every step is recorded. Then score it as the upload it is:

    python eval/run_shadow_upload.py                      # PageIndex half; graph half: --engine graph
    python eval/run_report_eval.py --as patient_a=00000000-0000-4000-8000-00000000000a,patient_b=00000000-0000-4000-8000-00000000000b
    python eval/run_answer_eval.py --label upload_pageindex --as patient_a=00000000-0000-4000-8000-00000000000a,...

A patient that already holds the document is not processed again: delete its manifest
(data/manifests/<uuid>.json) and files to re-run it.

The timings go to the gitignored data/eval_runs/shadow_upload_<engine>.json.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
os.chdir(ROOT)

TEMP_IDS = {"patient_a": "00000000-0000-4000-8000-00000000000a", "patient_b": "00000000-0000-4000-8000-00000000000b"}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--engine", default="pageindex", choices=["pageindex", "graph"])
    ap.add_argument("--patients", default="patient_a,patient_b")
    args = ap.parse_args()
    os.environ["RAG_ENGINE"] = args.engine
    os.environ["ALLOW_EXTERNAL_APIS"] = "false"  # an upload never leaves the host (WS8)

    from services.documents import process_document

    out_path = ROOT / "data" / "eval_runs" / f"shadow_upload_{args.engine}.json"
    out = json.loads(out_path.read_text(encoding="utf-8")) if out_path.exists() else {}
    for pid in [p.strip() for p in args.patients.split(",") if p.strip()]:
        steps = []
        start = time.time()

        def stamp(step: str, pages_done=None, pages_total=None) -> None:
            if not steps or steps[-1]["msg"] != step:
                steps.append({"t": round(time.time() - start, 1), "msg": step})

        pdf = (ROOT / "data" / "raw" / f"{pid}.pdf").read_bytes()
        summary = process_document(TEMP_IDS[pid], pid.replace("_", "-"), pdf, f"{pid}.pdf", progress=stamp)
        summary["elapsed_seconds"] = round(time.time() - start, 1)
        out[pid] = {"temp_id": TEMP_IDS[pid], "summary": summary, "steps": steps,
                    "ran": time.strftime("%Y-%m-%d %H:%M")}
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(json.dumps(out, indent=1), encoding="utf-8")
        print(f"{pid} -> {TEMP_IDS[pid]}: {summary['elapsed_seconds']}s, {summary['pages']} pages, "
              f"{len(summary['reports'])} reports, {summary.get('evidence_count')} evidence records", flush=True)
        for s in steps:
            print(f"   {s['t']:>8}s  {s['msg']}", flush=True)


if __name__ == "__main__":
    main()
