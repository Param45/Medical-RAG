"""
A patient's documents and the jobs that process them (ENGINE_API_PLAN §6.1-6.2).

Several PDFs per patient, kept rather than purged: each new document's pages continue the
patient's page numbering, so everything keyed by patient_id (evidence, graph, tree,
retrieval, answering) keeps working unchanged. Reports are split per document and their ids
come from their first page, so an earlier document's report ids never change.

Jobs: one worker thread takes queued documents one at a time, in order, so two jobs never
write the same patient's files. Chat runs alongside; the model lock is held per model call
(core.llm_client), so a question waits for at most one in-flight call, not a whole job.
Every job runs in local_only(): an uploaded record never leaves the host (WS8). Its last
model step writes the patient's summary (§6.3), one local call per new report.

The job registry is in memory and the files are on the container's disk (D19): after a
restart, old job ids are unknown and the backend re-sends its PDFs.
"""

import io
import json
import queue
import threading
import uuid
from typing import Any, Callable, Dict, List, Optional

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
from pipeline.summaries import SECTIONS, build_patient_summary, load_patient_summary, save_patient_summary, summary_gaps

STEPS = ("Rendering pages", "OCR", "Splitting reports", "Building evidence", "Updating the index",
         "Writing the summary", "Cleaning up")

Progress = Callable[..., None]  # progress(step, pages_done=None, pages_total=None)


def _step(n: int) -> str:
    return f"{n}/{len(STEPS)} {STEPS[n - 1]}"


def _raw_pdf(patient_id: str, document_id: str):
    return data_dir() / "raw" / patient_id / f"{document_id}.pdf"


_RENDER_DPI = 250  # render_pdf_to_pages' default


def _upright(image: bytes) -> bytes:
    """A phone photo stored sideways with an EXIF orientation tag, turned the way it was taken:
    PyMuPDF ignores the tag. Re-encoded losslessly, and only when the tag asks for a turn."""
    from PIL import Image, ImageOps
    with Image.open(io.BytesIO(image)) as img:
        if img.getexif().get(0x0112, 1) == 1:
            return image
        out = io.BytesIO()
        ImageOps.exif_transpose(img).save(out, "PNG")
        return out.getvalue()


def _as_pdf(data: bytes) -> bytes:
    """A PDF as is; a JPEG or PNG as a one-page PDF, sized so the render gives back its own pixels
    (PyMuPDF's own conversion assumes 96 dpi, which the render would blow up 2.6 times)."""
    if data.startswith(b"%PDF"):
        return data
    if not data.startswith((b"\xff\xd8\xff", b"\x89PNG\r\n\x1a\n")):
        raise ValueError("The file is not a PDF, JPEG or PNG")
    import fitz
    try:
        data = _upright(data)
        pix = fitz.Pixmap(data)
        with fitz.open() as doc:
            page = doc.new_page(width=pix.width * 72 / _RENDER_DPI, height=pix.height * 72 / _RENDER_DPI)
            page.insert_image(page.rect, stream=data)
            return doc.tobytes()
    except Exception as e:
        raise ValueError(f"The image cannot be read: {e}") from e


def combine_files(parts: List[bytes]) -> bytes:
    """Several files sent as one document (say, photos of a multi-page report): their pages, in
    the order sent, as one PDF. A single file is returned as is."""
    if len(parts) == 1:
        return parts[0]
    import fitz
    with fitz.open() as out:
        for n, part in enumerate(parts, start=1):
            try:
                with fitz.open(stream=_as_pdf(part), filetype="pdf") as doc:
                    out.insert_pdf(doc)
            except Exception as e:
                raise ValueError(f"File {n}: {e}") from e
        return out.tobytes()


def _accept(patient_id: str, document_id: str, pdf_bytes: bytes, filename: str) -> Optional[Dict[str, Any]]:
    """Check the input, save the PDF and reserve its pages in the manifest (status queued).
    Returns the manifest entry if this document is already processed, else None."""
    validate_patient_id(patient_id)
    validate_document_id(document_id)
    pdf_bytes = _as_pdf(pdf_bytes)
    with _MANIFEST_LOCK:
        return _reserve(patient_id, document_id, pdf_bytes, filename)


# A manifest is read, changed and written whole, by uploads (request threads) and by the job
# worker: one writer at a time, each re-reading it, or a running job's old copy would overwrite
# the documents reserved while it ran.
_MANIFEST_LOCK = threading.Lock()


def _set_doc(patient_id: str, document_id: str, **fields: Any) -> Dict[str, Any]:
    """Change one document's manifest entry; returns a copy of the entry."""
    with _MANIFEST_LOCK:
        manifest = load_manifest(patient_id)
        doc = manifest["documents"][document_id]
        doc.update(fields)
        save_manifest(manifest)
        return dict(doc)


def _reserve(patient_id: str, document_id: str, pdf_bytes: bytes, filename: str) -> Optional[Dict[str, Any]]:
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
        doc = _set_doc(patient_id, document_id, status="processing", error=None)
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
            chunks = [c.to_dict() for c in chunk_patient(patient_id)]
            evidence = sum(1 for c in chunks if first <= c["evidence_record"]["page_number"] <= last)
            progress(_step(5))
            index = _update_index(patient_id)
            progress(_step(6))
            save_patient_summary(build_patient_summary(patient_id, chunks, previous=load_patient_summary(patient_id)))
            progress(_step(7))
        except Exception as e:
            _set_doc(patient_id, document_id, status="failed", error=f"{type(e).__name__}: {e}")
            raise
        finally:
            # D17: page images and the PDF are not kept, whatever happened; a retry is re-sent.
            raw_pdf.unlink(missing_ok=True)
            for n in range(first, last + 1):
                (data_dir() / "pages" / patient_id / f"page_{n}.png").unlink(missing_ok=True)

        doc = _set_doc(patient_id, document_id, status="done", reports=[r.report_id for r in reports],
                       processed_at=utc_now())
        return {**doc, "patient_id": patient_id, "document_id": document_id, "evidence_count": evidence, "index": index}


def process_document(patient_id: str, document_id: str, pdf_bytes: bytes, filename: str = "document.pdf",
                     progress: Optional[Progress] = None) -> Dict[str, Any]:
    """Add one PDF to a patient and wait for it (scripts and tests; the API queues a job).
    Re-sending a processed document_id does nothing and says so."""
    held = _accept(patient_id, document_id, pdf_bytes, filename)
    if held is not None:
        return held
    return _run(patient_id, document_id, progress or (lambda *a, **k: None))


def patient_summary(patient_id: str) -> Optional[Dict[str, Any]]:
    """The summary as the API returns it (§5.5), over the documents processed so far; None if the
    engine holds no document for this patient. Gaps are counted over the included documents only."""
    documents = load_manifest(validate_patient_id(patient_id))["documents"]
    if not documents:
        return None
    summary = load_patient_summary(patient_id) or {}
    done = {d: doc for d, doc in documents.items() if doc["status"] == "done"}
    pending = [d for d, doc in documents.items() if doc["status"] in ("queued", "processing")]
    in_done = lambda page: any(doc["page_start"] <= page <= doc["page_end"] for doc in done.values())

    ocr_dir = data_dir() / "ocr" / patient_id
    pages = [json.loads(p.read_text(encoding="utf-8")) for p in ocr_dir.glob("page_*.json")] if ocr_dir.exists() else []
    low = sum(1 for p in pages if p.get("low_legibility") and "duplicate_of" not in p and in_done(p["page_number"]))
    reports_file = data_dir() / "reports" / f"{patient_id}.json"
    reports = json.loads(reports_file.read_text(encoding="utf-8")) if reports_file.exists() else []
    held = {r for doc in done.values() for r in doc.get("reports") or []}
    undated = sum(1 for r in reports if r["report_id"] in held and not r.get("report_date"))
    failed = [d for d, doc in documents.items() if doc["status"] == "failed"]

    return {
        "patient_id": patient_id,
        "engine": get_engine(),
        "generated_at": summary.get("generated_at"),
        "status": "processing" if pending else "ready",
        "documents_included": list(done),
        "documents_pending": pending,
        "sections": {s: [{"text": line["text"], "date": line.get("when", "")}
                         for line in (summary.get("sections") or {}).get(s) or []] for s in SECTIONS},
        "gaps": summary_gaps(summary, low, undated, failed),
    }


# --- the job runner -----------------------------------------------------------------------

_JOBS: Dict[str, Dict[str, Any]] = {}
_QUEUE: "queue.Queue[str]" = queue.Queue()
_LOCK = threading.Lock()
_WORKER: Optional[threading.Thread] = None


def submit_document(patient_id: str, document_id: str, pdf_bytes: bytes, filename: str = "document.pdf") -> Dict[str, Any]:
    """Queue one PDF and return its job. A processed document_id returns its manifest entry with
    status "already_processed" and no job; one already queued or running returns that job.
    A JPEG or PNG is taken as a one-page PDF.
    Raises ValueError for a bad id or a file that is not a readable PDF, JPEG or PNG."""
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
