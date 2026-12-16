"""
Where the engine keeps its data, which ids may name files in it, and how files are written.

ENGINE_API_PLAN §6.1: one DATA_DIR setting (default ./data), so a mounted share can be
pointed at later with no code change; ids validated before they become folder names;
atomic writes, because chat reads these files while a job writes them; and one manifest
per patient mapping each document to its pages and reports.
"""

import json
import os
import re
import tempfile
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, Optional

_ROOT_DIR = Path(__file__).resolve().parent.parent

# The mentor's internal patient UUID (D7), lowercase.
_PATIENT_ID_RE = re.compile(r"^[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}$")
# No underscore at all, so never the "__" that separates the parts of an evidence id.
_DOCUMENT_ID_RE = re.compile(r"^[A-Za-z0-9-]{1,64}$")


def data_dir() -> Path:
    """DATA_DIR, or the project's data/ folder. Read on every call, so a test or a mount can move it."""
    return Path(os.environ.get("DATA_DIR") or _ROOT_DIR / "data")


def validate_patient_id(patient_id: str) -> str:
    """The id, or ValueError: it becomes a folder name, so anything else could escape DATA_DIR."""
    if not isinstance(patient_id, str) or not _PATIENT_ID_RE.match(patient_id):
        raise ValueError(f"Invalid patient_id {patient_id!r}: expected a lowercase UUID")
    return patient_id


def validate_document_id(document_id: str) -> str:
    """The id, or ValueError: 1-64 characters of letters, digits and hyphens."""
    if not isinstance(document_id, str) or not _DOCUMENT_ID_RE.match(document_id):
        raise ValueError(f"Invalid document_id {document_id!r}: expected 1-64 characters of [A-Za-z0-9-]")
    return document_id


def atomic_write_text(path: Path, text: str) -> Path:
    """Write to a temporary file beside `path`, then rename over it: a reader sees the old or the new file, never half."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp = tempfile.mkstemp(dir=path.parent, prefix=f".{path.name}.", suffix=".tmp")
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as f:
            f.write(text)
        os.replace(tmp, path)
    except BaseException:
        Path(tmp).unlink(missing_ok=True)
        raise
    return path


def atomic_write_json(path: Path, data: Any) -> Path:
    return atomic_write_text(path, json.dumps(data, indent=2, ensure_ascii=False))


def utc_now() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def manifest_path(patient_id: str) -> Path:
    return data_dir() / "manifests" / f"{validate_patient_id(patient_id)}.json"


def load_manifest(patient_id: str) -> Dict[str, Any]:
    """{patient_id, documents: {document_id: {filename, page_start, page_end, pages, reports, status, processed_at, error}}}."""
    path = manifest_path(patient_id)
    if not path.exists():
        return {"patient_id": patient_id, "documents": {}}
    return json.loads(path.read_text(encoding="utf-8"))


def save_manifest(manifest: Dict[str, Any]) -> Path:
    return atomic_write_json(manifest_path(manifest["patient_id"]), manifest)


def next_page_number(manifest: Dict[str, Any]) -> int:
    """The first page number a new document gets: pages continue the patient's numbering."""
    return max((d["page_end"] for d in manifest["documents"].values()), default=0) + 1


def document_for_page(patient_id: str, page_number: int) -> Optional[Dict[str, Any]]:
    """The manifest entry whose page range holds this page, with its document_id; None outside any document."""
    try:
        documents = load_manifest(patient_id)["documents"]
    except ValueError:  # not a document patient (patient_a, temp_…): one PDF, no manifest
        return None
    for document_id, doc in documents.items():
        if doc["page_start"] <= page_number <= doc["page_end"]:
            return {"document_id": document_id, **doc}
    return None
