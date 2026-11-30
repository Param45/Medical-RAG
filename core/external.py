"""
Whether this process may call paid external APIs (QUALITY_PLAN WS8).

The deployed images run on local models only. `gpt-5.4-mini` and Azure Document
Intelligence build the ground truth and the two persistent patients' data on a dev
machine, which sets ALLOW_EXTERNAL_APIS=true. Uploads are local even there: their
build runs inside `local_only()`.
"""

from __future__ import annotations

import os
from contextlib import contextmanager
from contextvars import ContextVar
from typing import Iterator

_LOCAL_ONLY: ContextVar[bool] = ContextVar("local_only", default=False)


def in_local_only() -> bool:
    return _LOCAL_ONLY.get()


def external_apis_allowed() -> bool:
    return not _LOCAL_ONLY.get() and os.getenv("ALLOW_EXTERNAL_APIS", "").strip().lower() in ("1", "true", "yes")


@contextmanager
def local_only() -> Iterator[None]:
    """Everything inside runs on local models, whatever the switch or the call site says."""
    token = _LOCAL_ONLY.set(True)
    try:
        yield
    finally:
        _LOCAL_ONLY.reset(token)


def require_build_access(patient_id: str) -> None:
    """A persistent patient is built with the external models only. Fail before the first
    model call, not partway through or by quietly building it locally."""
    from core.patients import is_temp_patient
    if not is_temp_patient(patient_id) and not external_apis_allowed():
        raise RuntimeError(
            f"Building persistent patient {patient_id!r} needs the external models: set "
            "ALLOW_EXTERNAL_APIS=true on the build machine. Deployed images only load the stored data."
        )
