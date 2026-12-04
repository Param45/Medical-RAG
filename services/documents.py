"""
A patient's documents and the jobs that process them (ENGINE_API_PLAN §6.1-6.2).

Several PDFs per patient, kept rather than purged: each new document's pages continue the
patient's page numbering, so everything keyed by patient_id (evidence, graph, tree,
retrieval, answering) keeps working unchanged. Reports are split per document and their ids
come from their first page, so an earlier document's report ids never change.

Jobs: one worker thread takes queued documents one at a time, in order, so two jobs never
write the same patient's files. Chat runs alongside; the model lock is held per model call
(core.llm_client), so a question waits for at most one in-flight call, not a whole job.
Every job runs in local_only(): an uploaded record never leaves the host (WS8).

The job registry is in memory and the files are on the container's disk (D19): after a
restart, old job ids are unknown and the backend re-sends its PDFs.
"""

import json
import queue
import threading
import uuid
from typing import Any, Callable, Dict, Optional

from core.engine import get_engine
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

STEPS = ("Rendering pages", "OCR", "Splitting reports", "Building evidence", "Updating the index", "Cleaning up")

Progress = Callable[..., None]  # progress(step, pages_done=None, pages_total=None)


def _step(n: int) -> str:
    return f"{n}/{len(STEPS)} {STEPS[n - 1]}"


def _raw_pdf(patient_id: str, document_id: str):
    return data_dir() / "raw" / patient_id / f"{document_id}.pdf"


def _accept(patient_id: str, document_id: str, pdf_bytes: bytes, filename: str) -> Optional[Dict[str, Any]]:
    """Check the input, save the PDF and reserve its pages in the manifest (status queued).
    Returns the manifest entry if this document is already processed, else None."""
    validate_patient_id(patient_id)
    validate_document_id(document_id)
    if not pdf_bytes.startswith(b"%PDF"):
        raise ValueError("The file is not a PDF")
    manifest = load_manifest(patient_id)
    doc = manifest["documents"].get(document_id)
    if doc is not None and doc["status"] == "done":
        return {**doc, "status": "already_processed", "patient_id": patient_id, "document_id": document_id}

    import fitz
    try:
        with fitz.open(stream=pdf_bytes, filetype="pdf") as pdf:
            pages = pdf.page_count
    except Exception as e:
        raise ValueError(f"The PDF cannot be read: {e}") from e
    if not pages:
        raise ValueError("The PDF has no pages")
    if doc is not None and doc["pages"] != pages:  # its page range is taken; later documents follow it
        raise ValueError(f"document_id {document_id!r} was sent before as a {doc['pages']}-page PDF, now {pages}")

    raw_pdf = _raw_pdf(patient_id, document_id)
    raw_pdf.parent.mkdir(parents=True, exist_ok=True)
    raw_pdf.write_bytes(pdf_bytes)
    if doc is None:
        first = next_page_number(manifest)
        doc = {"filename": filename, "page_start": first, "page_end": first + pages - 1, "pages": pages,
               "reports": [], "status": "queued", "processed_at": None, "error": None}
        manifest["documents"][document_id] = doc
    else:  # a failed or interrupted document, retried on the pages it was given
        doc.update(status="queued", error=None)
    save_manifest(manifest)
    return None


def _update_index(patient_id: str) -> Dict[str, Any]:
    """Step 5: the graph or tree learns the new document only. Imported here because an engine's
    deploy folder ships only its own backend (scripts/split_engines.py)."""
    if get_engine() == "graph":
        from graph_backend.build import build_graph_for_patient, get_driver, run_schema_init
        driver = get_driver()
        try:
            run_schema_init(driver)
            return build_graph_for_patient(patient_id, driver=driver, incremental=True)
        finally:
            driver.close()
    from pageindex_backend.build import build_pageindex_for_patient
    tree = build_pageindex_for_patient(patient_id, incremental=True)
    return {"reports": len(tree["root"]["children"])}


def _run(patient_id: str, document_id: str, progress: Progress) -> Dict[str, Any]:
    """Process an accepted document, on local models only."""
    with local_only():
        manifest = load_manifest(patient_id)
        doc = manifest["documents"][document_id]
        doc.update(status="processing", error=None)
        save_manifest(manifest)
        first, last = doc["page_start"], doc["page_end"]
        raw_pdf = _raw_pdf(patient_id, document_id)
        try:
            progress(_step(1), 0, doc["pages"])
            render_pdf_to_pages(raw_pdf, patient_id, page_offset=first - 1)
            progress(_step(2), 0, doc["pages"])
            ocr_all_pages(patient_id, pages=range(first, last + 1),
                          on_page=lambda done, total: progress(_step(2), done, total))
            progress(_step(3))
            reports = split_patient_reports(patient_id, pages=(first, last))
            reports_file = data_dir() / "reports" / f"{patient_id}.json"
            others = [ReportSpan.from_dict(r) for r in json.loads(reports_file.read_text(encoding="utf-8"))
                      if not first <= r["page_start"] <= last] if reports_file.exists() else []
            save_patient_reports(patient_id, sorted(others + reports, key=lambda r: r.page_start))
            progress(_step(4))
            evidence = sum(1 for c in chunk_patient(patient_id) if first <= c.evidence_record.page_number <= last)
            progress(_step(5))
            index = _update_index(patient_id)
            progress(_step(6))
        except Exception as e:
            doc.update(status="failed", error=f"{type(e).__name__}: {e}")
            save_manifest(manifest)
            raise
        finally:
            # D17: page images and the PDF are not kept, whatever happened; a retry is re-sent.
            raw_pdf.unlink(missing_ok=True)
            for n in range(first, last + 1):
                (data_dir() / "pages" / patient_id / f"page_{n}.png").unlink(missing_ok=True)

        doc.update(status="done", reports=[r.report_id for r in reports], processed_at=utc_now())
        save_manifest(manifest)
        return {**doc, "patient_id": patient_id, "document_id": document_id, "evidence_count": evidence, "index": index}


def process_document(patient_id: str, document_id: str, pdf_bytes: bytes, filename: str = "document.pdf",
                     progress: Optional[Progress] = None) -> Dict[str, Any]:
    """Add one PDF to a patient and wait for it (scripts and tests; the API queues a job).
    Re-sending a processed document_id does nothing and says so."""
    held = _accept(patient_id, document_id, pdf_bytes, filename)
    if held is not None:
        return held
    return _run(patient_id, document_id, progress or (lambda *a, **k: None))


# --- the job runner -----------------------------------------------------------------------

_JOBS: Dict[str, Dict[str, Any]] = {}
_QUEUE: "queue.Queue[str]" = queue.Queue()
_LOCK = threading.Lock()
_WORKER: Optional[threading.Thread] = None


def submit_document(patient_id: str, document_id: str, pdf_bytes: bytes, filename: str = "document.pdf") -> Dict[str, Any]:
    """Queue one PDF and return its job. A processed document_id returns its manifest entry with
    status "already_processed" and no job; one already queued or running returns that job.
    Raises ValueError for a bad id or a file that is not a readable PDF."""
    global _WORKER
    with _LOCK:
        for job in _JOBS.values():
            if (job["patient_id"], job["document_id"]) == (patient_id, document_id) and job["status"] in ("queued", "running"):
                return dict(job)
        held = _accept(patient_id, document_id, pdf_bytes, filename)
        if held is not None:
            return held
        job = {"job_id": uuid.uuid4().hex, "patient_id": patient_id, "document_id": document_id,
               "status": "queued", "step": None, "pages_done": 0, "pages_total": None,
               "started_at": None, "finished_at": None, "error": None}
        _JOBS[job["job_id"]] = job
        _QUEUE.put(job["job_id"])
        if _WORKER is None or not _WORKER.is_alive():
            _WORKER = threading.Thread(target=_work, name="document-jobs", daemon=True)
            _WORKER.start()
        return dict(job)


def get_job(job_id: str) -> Optional[Dict[str, Any]]:
    job = _JOBS.get(job_id)
    return dict(job) if job is not None else None


def queue_length() -> int:
    """Jobs waiting or running."""
    return sum(j["status"] in ("queued", "running") for j in list(_JOBS.values()))


def _work() -> None:
    while True:
        job = _JOBS[_QUEUE.get()]
        job.update(status="running", started_at=utc_now())

        def progress(step: str, pages_done: Optional[int] = None, pages_total: Optional[int] = None) -> None:
            job["step"] = step
            if pages_total is not None:
                job["pages_total"] = pages_total
            if pages_done is not None:
                job["pages_done"] = pages_done

        try:
            _run(job["patient_id"], job["document_id"], progress)
            job["status"] = "done"
        except Exception as e:
            print(f"[documents] job {job['job_id']} failed: {type(e).__name__}: {e}")
            job.update(status="failed", error=f"{type(e).__name__}: {e}")
        finally:
            job["finished_at"] = utc_now()
            _QUEUE.task_done()
