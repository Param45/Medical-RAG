"""Fails the image build unless the image is shippable (no patient data, right models, API answers)."""

from __future__ import annotations

import os
import sys
from pathlib import Path
from typing import List


def patient_data(root: Path) -> List[Path]:
    """Every file under data/ other than the normalization dictionaries."""
    data = root / "data"
    return sorted(f for f in data.rglob("*") if f.is_file() and "normalization" not in f.relative_to(data).parts[:1]) \
        if data.exists() else []


def problems(root: Path, role: str = "engine") -> List[str]:
    out = [f"patient data must not ship: {f.relative_to(root).as_posix()}" for f in patient_data(root)]

    ggufs = sorted(f.name for f in (root / "models").glob("*.gguf"))
    if role == "models" and len(ggufs) != 1:
        out.append(f"expected one GGUF, found {ggufs}")
    if role != "models" and (root / "models").exists():
        out.append("models must not ship in an engine image: they run in the models container")
    out += [f"must not ship: {f.relative_to(root).as_posix()}" for f in (root / "eval", root / ".env") if f.exists()]
    return out


def api_answers(role: str = "engine") -> List[str]:
    """One request through the installed web stack (a FastAPI/OpenTelemetry mismatch once 500'd every call)."""
    from fastapi.testclient import TestClient  # without `with`, the lifespan (key check, model load) does not run
    if role == "models":
        from model_server.main import app
        from pipeline.ocr import PytorchPaddleOCR
        if PytorchPaddleOCR is None:  # a missing OCR dependency once surfaced only at the first upload
            return ["MinerU's OCR does not import"]
    else:
        from api.main import app
    status = TestClient(app).get("/health").status_code
    return [] if status == 200 else [f"GET /health answered {status}"]


if __name__ == "__main__":
    root = Path(__file__).resolve().parent.parent
    sys.path.insert(0, str(root))
    role = os.getenv("IMAGE_ROLE", "engine")
    found = problems(root, role) + api_answers(role)
    for line in found:
        print(f"[check_image] {line}", file=sys.stderr)
    if found:
        sys.exit(1)
    print(f"[check_image] {os.getenv('RAG_ENGINE') or role} image OK: no patient data, local models only")
