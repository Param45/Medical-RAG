"""
ENGINE_API_PLAN §6.6: the image's own build fails unless it is shippable.

Run by the Dockerfile as its last step, inside the image, after .dockerignore has applied:
- no patient data: data/ holds only the normalization dictionaries (the image starts empty);
- WS8: external APIs are off, the `openai` client is not installed, exactly one GGUF ships,
  and no ground truth (eval/) or .env is inside.
"""

from __future__ import annotations

import importlib.util
import os
import sys
from pathlib import Path
from typing import List


def patient_data(root: Path) -> List[Path]:
    """Every file under data/ other than the normalization dictionaries."""
    data = root / "data"
    return sorted(f for f in data.rglob("*") if f.is_file() and "normalization" not in f.relative_to(data).parts[:1]) \
        if data.exists() else []


def problems(root: Path) -> List[str]:
    out = [f"patient data must not ship: {f.relative_to(root).as_posix()}" for f in patient_data(root)]

    if os.getenv("ALLOW_EXTERNAL_APIS", "").strip().lower() not in ("", "0", "false", "no"):
        out.append("ALLOW_EXTERNAL_APIS is on")
    if importlib.util.find_spec("openai") is not None:
        out.append("the openai client is installed")
    ggufs = sorted(f.name for f in (root / "models").glob("*.gguf"))
    if len(ggufs) != 1:
        out.append(f"expected one GGUF, found {ggufs}")
    out += [f"must not ship: {f.relative_to(root).as_posix()}" for f in (root / "eval", root / ".env") if f.exists()]
    return out


def api_answers() -> List[str]:
    """One request through the installed web stack (a FastAPI/OpenTelemetry mismatch once 500'd every call)."""
    from fastapi.testclient import TestClient  # without `with`, the lifespan (key check, model load) does not run
    from api.main import app
    status = TestClient(app).get("/health").status_code
    return [] if status == 200 else [f"GET /health answered {status}"]


if __name__ == "__main__":
    root = Path(__file__).resolve().parent.parent
    sys.path.insert(0, str(root))
    found = problems(root) + api_answers()
    for line in found:
        print(f"[check_image] {line}", file=sys.stderr)
    if found:
        sys.exit(1)
    print(f"[check_image] {os.getenv('RAG_ENGINE', '')} image OK: no patient data, local models only")
