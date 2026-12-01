"""
QUALITY_PLAN 8.6 (0.4): the shadow upload. Each dataset PDF goes through the real upload
path (services.temp_session.ingest_user_report) as a temp session, local models only, and
the time of every step is recorded. Then score it as the upload it is:

    python eval/run_shadow_upload.py                      # PageIndex half; graph half: --engine graph
    python eval/run_report_eval.py --as patient_a=temp_00000000000a,patient_b=temp_00000000000b
    python eval/run_answer_eval.py --label upload_pageindex --as patient_a=temp_00000000000a,...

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

TEMP_IDS = {"patient_a": "temp_00000000000a", "patient_b": "temp_00000000000b"}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--engine", default="pageindex", choices=["pageindex", "graph"])
    ap.add_argument("--patients", default="patient_a,patient_b")
    args = ap.parse_args()
    os.environ["RAG_ENGINE"] = args.engine
    os.environ["ALLOW_EXTERNAL_APIS"] = "false"  # an upload never leaves the host (WS8)

    import atexit
    from services import temp_session
    from services.temp_session import ingest_user_report

    # The app purges every temp session at exit; the shadow sessions must outlive this run.
    atexit.unregister(temp_session.purge_all_temporary_data)

    out_path = ROOT / "data" / "eval_runs" / f"shadow_upload_{args.engine}.json"
    out = json.loads(out_path.read_text(encoding="utf-8")) if out_path.exists() else {}
    for pid in [p.strip() for p in args.patients.split(",") if p.strip()]:
        steps = []
        start = time.time()

        def stamp(msg: str) -> None:
            steps.append({"t": round(time.time() - start, 1), "msg": msg})

        pdf = (ROOT / "data" / "raw" / f"{pid}.pdf").read_bytes()
        summary = ingest_user_report(pdf, f"{pid}.pdf", patient_id=TEMP_IDS[pid], progress_callback=stamp)
        out[pid] = {"temp_id": TEMP_IDS[pid], "summary": summary, "steps": steps,
                    "ran": time.strftime("%Y-%m-%d %H:%M")}
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(json.dumps(out, indent=1), encoding="utf-8")
        print(f"{pid} -> {TEMP_IDS[pid]}: {summary['elapsed_seconds']}s, {summary['pages_count']} pages, "
              f"{summary['reports_count']} reports, {summary['evidence_count']} evidence records", flush=True)
        for s in steps:
            print(f"   {s['t']:>8}s  {s['msg']}", flush=True)


if __name__ == "__main__":
    main()
