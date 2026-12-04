"""
Medical Records RAG — FastAPI Cloud Backend Service

Exposes RESTful endpoints for:
- Health check & readiness inspection
- Patient registry lookup
- RAG question answering on the one engine this deployment serves (RAG_ENGINE:
  GraphRAG or PageIndex)
- Evidence snippet & citation lookups
- A patient's documents: upload one PDF as a queued job, then poll the job
  (ENGINE_API_PLAN §5; phase 5 completes the contract and its Swagger descriptions)
"""

import base64
from contextlib import asynccontextmanager
import os
from pathlib import Path
import sys
import time
from typing import Any, Dict, List, Optional

from dotenv import load_dotenv
from fastapi import FastAPI, File, Form, HTTPException, Security, UploadFile, status
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from fastapi.security.api_key import APIKeyHeader
from pydantic import BaseModel, Field

# Ensure project root is in sys.path
_ROOT_DIR = Path(__file__).resolve().parent.parent
if str(_ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(_ROOT_DIR))

# Ensure UTF-8 stdout
if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")

load_dotenv()

from core.engine import ENGINE_LABELS, get_engine
from pipeline.evidence_store import EvidenceRecord, get_evidence_by_id, load_evidence
from services.orchestrate import answer_question
from core.patients import all_patient_ids, get_display_label
from services.documents import get_job, patient_summary, queue_length, submit_document

# -----------------------------------------------------------------------------
# Security
# -----------------------------------------------------------------------------
_MAX_UPLOAD_BYTES = 50 * 1024 * 1024
_API_KEY: Optional[str] = os.getenv("BACKEND_API_KEY")

api_key_header = APIKeyHeader(name="X-API-Key", auto_error=False)


def verify_api_key(api_key: Optional[str] = Security(api_key_header)):
    """Verifies optional shared API key if configured on Azure."""
    if _API_KEY and api_key != _API_KEY:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Invalid or missing X-API-Key header",
        )
    return api_key


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Startup checks. Documents are kept (D2): nothing is purged at startup or shutdown."""
    engine = get_engine()  # fail fast on a misconfigured image
    if not _API_KEY:
        print("[FastAPI Backend] WARNING: BACKEND_API_KEY is not set; patient records and uploads are open to anyone who can reach this server.")
    print(f"[FastAPI Backend] Medical Records RAG API started successfully ({ENGINE_LABELS[engine]}).")
    yield


# -----------------------------------------------------------------------------
# FastAPI App Initialization
# -----------------------------------------------------------------------------
app = FastAPI(
    title="Medical Records RAG API",
    description="Backend clinical RAG engine (GraphRAG or PageIndex, set by RAG_ENGINE) running on Azure Docker.",
    version="1.0.0",
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],  # Allows Streamlit Community Cloud and local clients
    allow_credentials=False,  # auth is the X-API-Key header, never cookies
    allow_methods=["*"],
    allow_headers=["*"],
)


# -----------------------------------------------------------------------------
# Request & Response Schemas
# -----------------------------------------------------------------------------
class QueryRequest(BaseModel):
    question: str = Field(..., min_length=1, description="Clinical query string")
    mode: str = Field("individual", description="'individual' or 'group'")
    selected_patients: List[str] = Field(..., description="List of patient IDs")
    backend: Optional[str] = Field(None, description="Must match this deployment's engine; defaults to it")


# -----------------------------------------------------------------------------
# API Routes
# -----------------------------------------------------------------------------
@app.get("/health", tags=["System"])
def health_check():
    """System health check & engine readiness probe."""
    return {
        "status": "healthy",
        "service": "medical-records-rag-backend",
        "engine": get_engine(),
        "timestamp": time.time(),
        "llm_provider": os.getenv("LLM_PROVIDER", "local"),
        "ocr_engine": os.getenv("OCR_ENGINE", "mineru"),
        "registered_patients_count": len(all_patient_ids()),
        "jobs_queued": queue_length(),
    }


@app.get("/patients", tags=["Patients"])
def get_patients(api_key: Optional[str] = Security(verify_api_key)):
    """Returns the registered patients and their display labels."""
    return {"patients": [{"id": pid, "label": get_display_label(pid)} for pid in all_patient_ids()]}


@app.post("/query", tags=["Inference"])
def query_rag(req: QueryRequest, api_key: Optional[str] = Security(verify_api_key)):
    """Executes RAG retrieval and answer generation on this deployment's engine."""
    engine = get_engine()
    backend = (req.backend or engine).strip().lower()
    if backend != engine:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=f"This deployment serves only the '{engine}' engine, not '{req.backend}'.",
        )

    start_time = time.time()
    try:
        result = answer_question(
            question=req.question,
            mode=req.mode,
            selected_patients=req.selected_patients,
            backend=engine,
        )
        elapsed = round(time.time() - start_time, 2)
        result["latency_seconds"] = elapsed
        return result
    except Exception as exc:
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Inference error during answer generation: {str(exc)}",
        ) from exc


@app.get("/evidence/{evidence_id}", tags=["Evidence"])
def get_evidence(evidence_id: str, api_key: Optional[str] = Security(verify_api_key)):
    """Retrieves an evidence record by ID with base64 image preview if available."""
    patient_id = evidence_id.split("__")[0] if evidence_id else ""
    record = get_evidence_by_id(patient_id=patient_id, evidence_id=evidence_id) if patient_id else None

    # Fallback search across all known patients if not found
    if not record:
        for pid in all_patient_ids():
            rec = get_evidence_by_id(patient_id=pid, evidence_id=evidence_id)
            if rec:
                record = rec
                break

    if not record:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Evidence record '{evidence_id}' not found.",
        )

    res = record.to_dict()
    res["image_base64"] = None

    # If page image exists on disk, encode as base64 for remote Streamlit display
    if record.page_image_path:
        img_p = _ROOT_DIR / record.page_image_path
        if img_p.exists():
            try:
                raw_bytes = img_p.read_bytes()
                res["image_base64"] = base64.b64encode(raw_bytes).decode("utf-8")
            except Exception:
                pass

    return res


@app.post("/patients/{patient_id}/documents", tags=["Documents"], status_code=status.HTTP_202_ACCEPTED)
async def upload_document(
    patient_id: str,
    file: UploadFile = File(...),
    document_id: str = Form(...),
    api_key: Optional[str] = Security(verify_api_key),
):
    """Accept one PDF for a patient and queue it; poll GET /jobs/{job_id}. A document_id the
    engine already holds answers 200 with status already_processed."""
    pdf_bytes = await file.read(_MAX_UPLOAD_BYTES + 1)
    if len(pdf_bytes) > _MAX_UPLOAD_BYTES:
        raise HTTPException(
            status_code=status.HTTP_413_REQUEST_ENTITY_TOO_LARGE,
            detail=f"Uploaded PDF exceeds the {_MAX_UPLOAD_BYTES // (1024 * 1024)} MB limit.",
        )
    try:
        result = submit_document(patient_id, document_id, pdf_bytes, file.filename or "document.pdf")
    except ValueError as exc:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=str(exc)) from exc
    if result["status"] == "already_processed":
        return JSONResponse(status_code=status.HTTP_200_OK, content=result)
    return result


@app.get("/jobs/{job_id}", tags=["Jobs"])
def job_status(job_id: str, api_key: Optional[str] = Security(verify_api_key)):
    """Processing status of one document. 404 after a restart: check the patient's documents."""
    job = get_job(job_id)
    if job is None:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail=f"Unknown job '{job_id}'.")
    return job


@app.get("/patients/{patient_id}/summary", tags=["Summary"])
def get_summary(patient_id: str, api_key: Optional[str] = Security(verify_api_key)):
    """The patient's history summary over every document processed so far: diagnosis, treatments
    and timeline, written per report by the local model and merged by code, with the gaps stated
    by code. status "processing" while a document is still queued or running. 404: no documents."""
    try:
        summary = patient_summary(patient_id)
    except ValueError as exc:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=str(exc)) from exc
    if summary is None:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail=f"No documents held for '{patient_id}'.")
    return summary


if __name__ == "__main__":
    import uvicorn
    port = int(os.getenv("PORT", "8000"))
    uvicorn.run("api.main:app", host="0.0.0.0", port=port, reload=False)
