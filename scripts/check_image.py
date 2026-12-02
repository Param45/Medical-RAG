"""
QUALITY_PLAN item 35 (Phase 2): the image's own build fails unless it is shippable.

Run by the Dockerfile as its last step, inside the image, after .dockerignore has applied:
- the persistent patients' evidence, record summaries and the engine's index exist and are non-empty
  (an image is never built with an empty graph or tree);
- WS8: external APIs are off, the `openai` client is not installed, exactly one GGUF ships,
  and no ground truth (eval/), source PDF, persistent raw OCR or .env is inside.
"""

from __future__ import annotations

import importlib.util
import json
import os
import sys
from pathlib import Path
from typing import List

PATIENTS = ("patient_a", "patient_b")


def _non_empty_json(path: Path) -> bool:
    try:
        return bool(json.loads(path.read_text(encoding="utf-8")))
    except (OSError, ValueError):
        return False


def missing_data(root: Path, engine: str) -> List[str]:
    """The persistent patients' files the engine needs that are missing or empty."""
    needed = []
    for p in PATIENTS:
        needed += [root / "data" / "evidence" / f"{p}.json", root / "data" / "graph" / f"{p}_summary.json"]
        needed.append(root / "data" / "graph" / f"{p}_triples.json" if engine == "graph"
                      else root / "data" / "pageindex" / f"{p}.json")
    return [f"missing or empty: {f.relative_to(root)}" for f in needed if not _non_empty_json(f)]


def problems(root: Path, engine: str) -> List[str]:
    out = missing_data(root, engine)

    if os.getenv("ALLOW_EXTERNAL_APIS", "").strip().lower() not in ("", "0", "false", "no"):
        out.append("ALLOW_EXTERNAL_APIS is on")
    if importlib.util.find_spec("openai") is not None:
        out.append("the openai client is installed")
    ggufs = sorted(f.name for f in (root / "models").glob("*.gguf"))
    if len(ggufs) != 1:
        out.append(f"expected one GGUF, found {ggufs}")
    shipped = [root / "eval", root / ".env", *(root / "data" / "raw").glob("*.pdf"),
               *(root / "data" / "ocr").glob("patient_*")]
    out += [f"must not ship: {f.relative_to(root)}" for f in shipped if f.exists()]
    return out


if __name__ == "__main__":
    engine = os.getenv("RAG_ENGINE", "")
    found = problems(Path(__file__).resolve().parent.parent, engine)
    for line in found:
        print(f"[check_image] {line}", file=sys.stderr)
    if found:
        sys.exit(1)
    print(f"[check_image] {engine} image OK")
