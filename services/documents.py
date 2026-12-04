"""
A patient's documents (ENGINE_API_PLAN §6.1-6.2).

Several PDFs per patient, kept rather than purged: each new document's pages continue the
patient's page numbering, so everything keyed by patient_id (evidence, graph, tree,
retrieval, answering) keeps working unchanged. Reports are split per document and their ids
come from their first page, so an earlier document's report ids never change.

Phase 1: one PDF becomes the patient's next pages, OCR, reports and evidence, recorded in the
manifest. Phase 2 adds the job runner, the graph/tree update, the summary and the clean-up.
"""

import json
from typing import Any, Callable, Dict

from core.external import local_only
from core.storage import (
    data_dir,
    load_manifest,
    next_page_number,
    save_manifest,
    utc_now,
    validate_document_id,
    validate_patient_id,
)
from pipeline.chunk import chunk_patient
from pipeline.ingest import render_pdf_to_pages
from pipeline.ocr import ocr_all_pages
from pipeline.split_reports import ReportSpan, save_patient_reports, split_patient_reports


def process_document(
    patient_id: str,
    document_id: str,
    pdf_bytes: bytes,
    filename: str = "document.pdf",
    log: Callable[[str], None] = print,
) -> Dict[str, Any]:
    """Add one PDF to a patient, on local models only (WS8). Re-sending a processed document_id
    does nothing and says so; a failed one is retried on the pages it was given."""
    validate_patient_id(patient_id)
    validate_document_id(document_id)
    if not pdf_bytes.startswith(b"%PDF"):
        raise ValueError("The file is not a PDF")
    with local_only():
        return _process_document(patient_id, document_id, pdf_bytes, filename, log)


def _process_document(patient_id, document_id, pdf_bytes, filename, log) -> Dict[str, Any]:
    manifest = load_manifest(patient_id)
    doc = manifest["documents"].get(document_id)
    if doc is not None and doc["status"] == "done":
        return {**doc, "status": "already_processed", "patient_id": patient_id, "document_id": document_id}

    raw_pdf = data_dir() / "raw" / patient_id / f"{document_id}.pdf"
    raw_pdf.parent.mkdir(parents=True, exist_ok=True)
    raw_pdf.write_bytes(pdf_bytes)
    import fitz
    with fitz.open(str(raw_pdf)) as pdf:
        pages = pdf.page_count

    if doc is None:
        first = next_page_number(manifest)
        doc = {"filename": filename, "page_start": first, "page_end": first + pages - 1, "pages": pages,
               "reports": [], "status": "processing", "processed_at": None, "error": None}
    elif doc["pages"] != pages:  # its page range is taken; later documents follow it
        raise ValueError(f"document_id {document_id!r} was sent before as a {doc['pages']}-page PDF, now {pages}")
    else:
        doc.update(status="processing", error=None)
    manifest["documents"][document_id] = doc
    save_manifest(manifest)
    first, last = doc["page_start"], doc["page_end"]

    try:
        log(f"Rendering {pages} pages as pages {first}-{last}")
        render_pdf_to_pages(raw_pdf, patient_id, page_offset=first - 1)
        log("OCR")
        ocr_all_pages(patient_id, pages=range(first, last + 1))
        log("Splitting reports")
        reports = split_patient_reports(patient_id, pages=(first, last))
        reports_file = data_dir() / "reports" / f"{patient_id}.json"
        others = [ReportSpan.from_dict(r) for r in json.loads(reports_file.read_text(encoding="utf-8"))
                  if not first <= r["page_start"] <= last] if reports_file.exists() else []
        save_patient_reports(patient_id, sorted(others + reports, key=lambda r: r.page_start))
        log("Building evidence")
        evidence_count = sum(1 for c in chunk_patient(patient_id) if first <= c.evidence_record.page_number <= last)
    except Exception as e:
        doc.update(status="failed", error=f"{type(e).__name__}: {e}")
        save_manifest(manifest)
        raise

    doc.update(status="done", reports=[r.report_id for r in reports], processed_at=utc_now())
    save_manifest(manifest)
    return {**doc, "patient_id": patient_id, "document_id": document_id, "evidence_count": evidence_count}
