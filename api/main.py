"""
The engine's HTTP API (ENGINE_API_PLAN §5): documents in, a patient summary and chat out.

One deployment serves one engine (RAG_ENGINE: GraphRAG or PageIndex) behind the same contract.
Only the backend calls it, with the shared X-API-Key; the Swagger UI is at /docs.
"""

from contextlib import asynccontextmanager
import json
import os
from pathlib import Path
import secrets
import sys
import threading
import time
from typing import Any, Dict, List, Literal, Optional

from dotenv import load_dotenv
from fastapi import APIRouter, FastAPI, File, Form, HTTPException, Security, UploadFile, status
from fastapi.responses import JSONResponse, StreamingResponse
from fastapi.security.api_key import APIKeyHeader
from pydantic import BaseModel, ConfigDict, Field

_ROOT_DIR = Path(__file__).resolve().parent.parent
if str(_ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(_ROOT_DIR))
if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")

load_dotenv()

from core.engine import ENGINE_LABELS, get_engine
from core.llm_client import local_model_loaded, warm_up_local_model
from core.storage import load_manifest, validate_patient_id
from services.documents import combine_files, get_job, patient_summary, queue_length, submit_document
from services.orchestrate import stream_patient_answer

_MAX_UPLOAD_BYTES = 50 * 1024 * 1024
_PID = "7f3c9a2e-1b4d-4c8e-9a0f-123456789abc"  # the examples' patient

# -----------------------------------------------------------------------------
# Security: one shared key, required (§6.5)
# -----------------------------------------------------------------------------
api_key_header = APIKeyHeader(name="X-API-Key", auto_error=False,
                              description="The shared key set in the engine's BACKEND_API_KEY.")


def verify_api_key(api_key: Optional[str] = Security(api_key_header)) -> None:
    expected = os.getenv("BACKEND_API_KEY") or ""
    if not expected or not secrets.compare_digest((api_key or "").encode(), expected.encode()):
        raise HTTPException(status_code=status.HTTP_401_UNAUTHORIZED, detail="Invalid or missing X-API-Key header")


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Refuse to start misconfigured; then load the model in the background (§6.4 item 5).
    Documents are kept (D2): nothing is purged at startup or shutdown."""
    engine = get_engine()
    if not os.getenv("BACKEND_API_KEY"):
        raise RuntimeError("BACKEND_API_KEY must be set: every endpoint but /health requires it. Any value works locally.")

    def warm_up() -> None:
        t = time.time()
        try:
            warm_up_local_model()
            print(f"[API] Local model loaded in {time.time() - t:.0f}s.")
        except Exception as exc:  # the first question will try again and report the error
            print(f"[API] Model warm-up failed: {type(exc).__name__}: {exc}")

    threading.Thread(target=warm_up, name="model-warm-up", daemon=True).start()
    print(f"[API] Medical Records RAG engine started ({ENGINE_LABELS[engine]}).")
    yield


DESCRIPTION = """
The pre-visit history engine. The backend sends a patient's PDFs; the engine reads them on
local models (OCR, then a 7B language model on CPU), keeps what it extracted, and answers with
the patient's history summary and a chat about the records.

**How to use it**
1. `POST /patients/{patient_id}/documents` for each PDF. It answers at once with a job.
2. Poll `GET /jobs/{job_id}` until `done` (or `failed`).
3. `GET /patients/{patient_id}/summary` for the history summary.
4. `POST /patients/{patient_id}/chat` to ask questions; the answer streams sentence by sentence.

**Authentication:** every endpoint except `/health` needs the `X-API-Key` header. Click
**Authorize** and enter the key to use "Try it out".

**Identifiers:** `patient_id` is a lowercase UUID, `document_id` is 1-64 characters of
`[A-Za-z0-9-]`. Anything else is a 400.

**Storage:** the engine's disk is not permanent. After a restart it holds nothing:
`GET /patients/{patient_id}/documents` is empty, chat answers 409, and the backend sends the PDFs again.
PDFs and page images are deleted once a document is processed; the extracted text, index and summary are kept.
"""

TAGS = [
    {"name": "Documents", "description": "Send a patient's PDFs and list what the engine holds."},
    {"name": "Jobs", "description": "Follow the processing of one document."},
    {"name": "Summary", "description": "The patient's history summary over every processed document."},
    {"name": "Chat", "description": "Questions about one patient, answered from the records."},
    {"name": "System", "description": "Liveness and readiness."},
]

app = FastAPI(title="Medical Records Engine API", description=DESCRIPTION, version="2.0.0",
              openapi_tags=TAGS, lifespan=lifespan)
api = APIRouter(dependencies=[Security(verify_api_key)])

# -----------------------------------------------------------------------------
# Schemas (with the examples Swagger shows)
# -----------------------------------------------------------------------------
_JOB_EXAMPLE = {"job_id": "3f9d0c1e8b2a4d6f9e7c5a3b1d0f2e4c", "patient_id": _PID, "document_id": "doc-17",
                "status": "running", "step": "2/7 OCR", "pages_done": 12, "pages_total": 40,
                "started_at": "2026-12-04T10:02:11Z", "finished_at": None, "error": None}


class Health(BaseModel):
    status: Literal["healthy"]
    service: str
    engine: Literal["graph", "pageindex"]
    model_loaded: bool = Field(description="False until the background warm-up has loaded the model (about 1-5 minutes after start).")
    jobs_queued: int = Field(description="Documents queued or being processed.")
    timestamp: float
    model_config = ConfigDict(json_schema_extra={"examples": [
        {"status": "healthy", "service": "medical-records-engine", "engine": "graph", "model_loaded": True,
         "jobs_queued": 1, "timestamp": 1796378400.0}]})


class Job(BaseModel):
    job_id: str
    patient_id: str
    document_id: str
    status: Literal["queued", "running", "done", "failed"]
    step: Optional[str] = Field(None, description='The current step, "n/7 name": 1 Rendering pages, 2 OCR, 3 Splitting reports, '
                                                  "4 Building evidence, 5 Updating the index, 6 Writing the summary, 7 Cleaning up.")
    pages_done: int = Field(0, description="Pages read so far by OCR (step 2).")
    pages_total: Optional[int] = None
    started_at: Optional[str] = None
    finished_at: Optional[str] = None
    error: Optional[str] = None
    model_config = ConfigDict(json_schema_extra={"examples": [_JOB_EXAMPLE]})


class AlreadyProcessed(BaseModel):
    patient_id: str
    document_id: str
    status: Literal["already_processed"]
    filename: str
    pages: int
    page_start: int
    page_end: int
    reports: List[str]
    processed_at: Optional[str]
    model_config = ConfigDict(extra="allow", json_schema_extra={"examples": [
        {"patient_id": _PID, "document_id": "doc-17", "status": "already_processed", "filename": "discharge.pdf",
         "pages": 40, "page_start": 1, "page_end": 40, "reports": ["report_0001", "report_0004"],
         "processed_at": "2026-12-04T10:41:52Z"}]})


class DocumentInfo(BaseModel):
    document_id: str
    filename: str
    pages: int
    status: Literal["queued", "processing", "done", "failed"]
    processed_at: Optional[str]


class Documents(BaseModel):
    patient_id: str
    documents: List[DocumentInfo]
    model_config = ConfigDict(json_schema_extra={"examples": [
        {"patient_id": _PID, "documents": [
            {"document_id": "doc-17", "filename": "discharge.pdf", "pages": 40, "status": "done",
             "processed_at": "2026-12-04T10:41:52Z"},
            {"document_id": "doc-18", "filename": "ct-report.pdf", "pages": 3, "status": "processing",
             "processed_at": None}]}]})


class SummaryLine(BaseModel):
    text: str
    date: str = Field(description="ISO date of the line: its own if readable, else its report's; empty if neither.")


class Summary(BaseModel):
    patient_id: str
    engine: Literal["graph", "pageindex"]
    generated_at: Optional[str]
    status: Literal["ready", "processing"] = Field(description='"processing": a document is still queued or running; '
                                                               "the summary covers documents_included.")
    documents_included: List[str]
    documents_pending: List[str]
    sections: Dict[str, List[SummaryLine]] = Field(description="diagnosis, treatments and timeline, each in date order.")
    gaps: List[str] = Field(description="What the summary may be missing, stated by code.")
    model_config = ConfigDict(json_schema_extra={"examples": [{
        "patient_id": _PID, "engine": "graph", "generated_at": "2026-12-04T10:41:50Z", "status": "ready",
        "documents_included": ["doc-17", "doc-18"], "documents_pending": [],
        "sections": {
            "diagnosis": [{"text": "Infiltrating ductal carcinoma, left breast, ER/PR negative, HER2 3+", "date": "2017-09-25"}],
            "treatments": [{"text": "Paclitaxel 250 mg, cycle 2 given", "date": "2018-03-20"}],
            "timeline": [{"text": "FNAC of left breast lump: carcinoma", "date": "2017-09-25"}]},
        "gaps": ["4 pages were hard to read; values on them may be misread.", "3 reports have no date."]}]})


class ChatTurn(BaseModel):
    role: Literal["user", "assistant"]
    content: str


class ChatRequest(BaseModel):
    question: str = Field(..., min_length=1, max_length=2000, description="The clinician's question.")
    history: List[ChatTurn] = Field(default_factory=list,
                                    description="Earlier turns, oldest first. The last two exchanges are used.")
    model_config = ConfigDict(json_schema_extra={"examples": [
        {"question": "And the dose?", "history": [
            {"role": "user", "content": "What chemotherapy was given?"},
            {"role": "assistant", "content": "Paclitaxel was given weekly from 20 Mar 2018."}]}]})


class Error(BaseModel):
    detail: Any


def _errors(*codes: int) -> Dict[int, Dict[str, Any]]:
    text = {400: "Invalid patient_id or document_id, or the file is not a readable PDF.",
            401: "Missing or wrong X-API-Key.",
            404: "Not found.",
            409: 'No processed document for this patient: {"detail": {"code": "no_documents", ...}}.',
            413: "The PDF is larger than 50 MB."}
    return {c: {"model": Error, "description": text[c]} for c in codes}


# -----------------------------------------------------------------------------
# Routes
# -----------------------------------------------------------------------------
@app.get("/health", tags=["System"], response_model=Health, summary="Liveness, engine, model and queue")
def health_check() -> Dict[str, Any]:
    """No key needed. `model_loaded` turns true once the background warm-up has loaded the
    language model; a question asked before then waits for the load."""
    return {"status": "healthy", "service": "medical-records-engine", "engine": get_engine(),
            "model_loaded": local_model_loaded(), "jobs_queued": queue_length(), "timestamp": time.time()}


@api.post("/patients/{patient_id}/documents", tags=["Documents"], status_code=status.HTTP_202_ACCEPTED,
          response_model=Job, summary="Send one document (a PDF, or one or more JPEG/PNG pages) for a patient",
          responses={200: {"model": AlreadyProcessed, "description": "This document_id is already processed: nothing to do."},
                     **_errors(400, 401, 413)})
async def upload_document(
    patient_id: str,
    file: List[UploadFile] = File(..., description="A PDF, JPEG or PNG. Send the field several times for one "
                                  "document made of several files (photos of a multi-page report): their pages "
                                  "join in the order sent. At most 50 MB in all."),
    document_id: str = Form(..., description="The backend's id for this document, 1-64 characters of [A-Za-z0-9-].",
                            examples=["doc-17"]),
) -> Any:
    """Saves the PDF, queues it and answers at once with the job (**202**); follow it with
    `GET /jobs/{job_id}`. Re-sending a document_id the engine already processed is harmless:
    **200** `already_processed`, and no job. A document that failed can be sent again.

    **What the job does**, one document at a time, in order: render the pages, read them with
    local OCR, scrub identifiers, split them into reports and dates, build the evidence, update
    the index (graph or tree) with the new pages only, write the patient's summary, then delete
    the PDF and page images. A new document's pages follow the patient's earlier ones.

    **Time on CPU** (dev machine, measured): a 36-40 page record sent as 4 documents took 39-44
    minutes on PageIndex and 56-65 minutes on GraphRAG, of which the summary is about 20 minutes
    (about 50 seconds per report). A 3-page document took 1.5-2 minutes."""
    parts: List[bytes] = []
    for f in file:
        parts.append(await f.read(_MAX_UPLOAD_BYTES - sum(map(len, parts)) + 1))
        if sum(map(len, parts)) > _MAX_UPLOAD_BYTES:
            raise HTTPException(status_code=status.HTTP_413_REQUEST_ENTITY_TOO_LARGE,
                                detail=f"Uploaded files exceed the {_MAX_UPLOAD_BYTES // (1024 * 1024)} MB limit.")
    try:
        result = submit_document(patient_id, document_id, combine_files(parts),
                                 ", ".join(f.filename or "document.pdf" for f in file))
    except ValueError as exc:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=str(exc)) from exc
    if result["status"] == "already_processed":
        return JSONResponse(status_code=status.HTTP_200_OK, content=result)
    return result


@api.get("/patients/{patient_id}/documents", tags=["Documents"], response_model=Documents,
         summary="The documents the engine holds for a patient", responses=_errors(400, 401))
def list_documents(patient_id: str) -> Dict[str, Any]:
    """Every document sent for this patient and its status. An **empty list** means the engine
    holds nothing for the patient, for example after a restart: send the PDFs again."""
    try:
        documents = load_manifest(validate_patient_id(patient_id))["documents"]
    except ValueError as exc:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=str(exc)) from exc
    return {"patient_id": patient_id, "documents": [
        {"document_id": d, "filename": doc["filename"], "pages": doc["pages"], "status": doc["status"],
         "processed_at": doc.get("processed_at")} for d, doc in documents.items()]}


@api.get("/jobs/{job_id}", tags=["Jobs"], response_model=Job, summary="Processing status of one document",
         responses=_errors(401, 404))
def job_status(job_id: str) -> Dict[str, Any]:
    """`step` names the current step ("2/7 OCR"); during OCR, `pages_done` of `pages_total`
    counts the pages read. `failed` carries the `error`; send the document again to retry.

    **404** if the job is unknown: jobs live in memory, so after a restart check
    `GET /patients/{patient_id}/documents` instead."""
    job = get_job(job_id)
    if job is None:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail=f"Unknown job '{job_id}'.")
    return job


@api.get("/patients/{patient_id}/summary", tags=["Summary"], response_model=Summary,
         summary="The patient's history summary", responses=_errors(400, 401, 404))
def get_summary(patient_id: str) -> Dict[str, Any]:
    """Diagnosis, treatments and timeline over every document processed so far, each in date
    order. Each report is summarised by the local model when its document is processed; a line
    is kept only if its page holds every number and date it states. Code merges the reports and
    lists the `gaps`: pages hard to read, undated reports, documents that failed, empty sections.

    Already built, so it answers at once. `status` is `processing` while a document is still
    queued or running. **404** if the engine holds no document for the patient."""
    try:
        summary = patient_summary(patient_id)
    except ValueError as exc:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=str(exc)) from exc
    if summary is None:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail=f"No documents held for '{patient_id}'.")
    return summary


_SSE_EXAMPLE = (
    'event: sentence\ndata: {"text": "Paclitaxel 250 mg was given on 20 Mar 2018."}\n\n'
    'event: sentence\ndata: {"text": "Cycle 2 followed on 27 Mar 2018."}\n\n'
    'event: notice\ndata: {"text": "1 document is still being processed and not included."}\n\n'
    'event: done\ndata: {"seconds": 82.4}\n\n')


def _sse(event: str, data: Dict[str, Any]) -> str:
    return f"event: {event}\ndata: {json.dumps(data, ensure_ascii=False)}\n\n"


@api.post("/patients/{patient_id}/chat", tags=["Chat"], response_class=StreamingResponse,
          summary="Ask a question about the patient (streamed)",
          responses={200: {"description": "`text/event-stream`, one event per sentence.",
                           "content": {"text/event-stream": {"example": _SSE_EXAMPLE}}},
                     **_errors(400, 401, 409)})
def chat_about_patient(patient_id: str, req: ChatRequest) -> StreamingResponse:
    """Answers from the patient's processed documents. The engine retrieves the evidence (a
    follow-up is searched together with the previous question), the local model writes the
    answer, and each sentence is checked as soon as it is finished: every number and date in it
    must be on the pages it came from. A sentence that passes is sent; one that fails is dropped.
    Lab values, receptor results, staging and cycle counts are stated by code, exactly as recorded.

    **Events:** `sentence` `{"text"}` as each sentence passes; `notice` `{"text"}` if a document is
    still being processed (the answer covers the processed ones); `done` `{"seconds"}`; or `error`
    `{"code", "message"}` if the answer fails part-way.

    **Time on CPU** (dev machine, model loaded): a median of about 2 minutes (GraphRAG) to 3
    minutes (PageIndex) to the first sentence; a lab-value question answered by code is instant.
    Swagger shows the stream only once it has finished; `curl -N` shows it live.

    **409** `no_documents` if no document of the patient is processed yet."""
    try:
        documents = load_manifest(validate_patient_id(patient_id))["documents"]
    except ValueError as exc:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=str(exc)) from exc
    if not any(d["status"] == "done" for d in documents.values()):
        raise HTTPException(status_code=status.HTTP_409_CONFLICT,
                            detail={"code": "no_documents", "message": f"No processed documents for '{patient_id}'."})
    pending = sum(d["status"] in ("queued", "processing") for d in documents.values())
    history = [t.model_dump() for t in req.history]

    def events():
        start = time.time()
        try:
            for sentence in stream_patient_answer(req.question, patient_id, history):
                yield _sse("sentence", {"text": sentence["text"]})
            if pending:
                yield _sse("notice", {"text": f"{pending} document{' is' if pending == 1 else 's are'} still being "
                                              "processed and not included."})
            yield _sse("done", {"seconds": round(time.time() - start, 1)})
        except Exception as exc:  # the status line is already sent: the error goes in the stream
            print(f"[chat] {patient_id}: {type(exc).__name__}: {exc}")
            yield _sse("error", {"code": "answer_failed", "message": f"{type(exc).__name__}: {exc}"})

    return StreamingResponse(events(), media_type="text/event-stream")


app.include_router(api)


if __name__ == "__main__":
    import uvicorn
    uvicorn.run("api.main:app", host="0.0.0.0", port=int(os.getenv("PORT", "8000")), reload=False)
