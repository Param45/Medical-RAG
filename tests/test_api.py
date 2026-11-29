"""
Unit tests for the FastAPI Medical Records RAG Cloud Backend.
"""

from unittest.mock import patch

from fastapi.testclient import TestClient
import pytest

from api.main import app
from core.patients import register_patient, unregister_patient
from services.temp_session import is_valid_temp_patient_id, new_temp_patient_id

client = TestClient(app)


@pytest.fixture(params=["graph", "pageindex"])
def engine(request, monkeypatch):
    """Runs each test once per single-engine build."""
    monkeypatch.setenv("RAG_ENGINE", request.param)
    return request.param


def test_health_endpoint(engine):
    response = client.get("/health")
    assert response.status_code == 200
    data = response.json()
    assert data["status"] == "healthy"
    assert data["service"] == "medical-records-rag-backend"
    assert data["engine"] == engine
    assert "registered_patients_count" in data


def test_patients_endpoint():
    response = client.get("/patients")
    assert response.status_code == 200
    data = response.json()
    assert "patients" in data
    assert len(data["patients"]) >= 2
    patient_ids = [p["id"] for p in data["patients"]]
    assert "patient_a" in patient_ids


def test_evidence_endpoint_invalid():
    response = client.get("/evidence/non_existent_evidence_id")
    assert response.status_code == 404


@patch("api.main.cleanup_temp_patient")
def test_cleanup_session_endpoint(mock_cleanup):
    pid = new_temp_patient_id()
    mock_cleanup.return_value = {"patient_id": pid, "deleted_files_count": 3, "neo4j_nodes_deleted": 0}
    response = client.post("/cleanup_session", json={"patient_id": pid})
    assert response.status_code == 200
    data = response.json()
    assert data["status"] == "success"
    assert data["patient_id"] == pid
    mock_cleanup.assert_called_once_with(pid)


@pytest.mark.parametrize("bad_id", ["../../data/raw/patient_a", "patient_a", "temp_user_report"])
@patch("api.main.cleanup_temp_patient")
def test_cleanup_session_refuses_ids_not_issued_by_upload(mock_cleanup, bad_id):
    response = client.post("/cleanup_session", json={"patient_id": bad_id})
    assert response.status_code == 400
    mock_cleanup.assert_not_called()


def test_cleanup_session_requires_patient_id():
    assert client.post("/cleanup_session").status_code == 422


def test_patients_endpoint_hides_uploaded_reports():
    pid = new_temp_patient_id()
    register_patient(pid, "My Report (Someone Else)", is_temp=True)
    try:
        ids = [p["id"] for p in client.get("/patients").json()["patients"]]
        assert pid not in ids and "patient_a" in ids
    finally:
        unregister_patient(pid)


@patch("api.main.cleanup_temp_patient")
@patch("api.main.ingest_user_report")
def test_each_upload_is_its_own_session(mock_ingest, mock_cleanup, engine):
    mock_ingest.side_effect = lambda **kw: {"patient_id": kw["patient_id"], "elapsed_seconds": 1}
    pdf = ("report.pdf", b"%PDF-1.4 content", "application/pdf")
    first = client.post("/upload_report", files={"file": pdf}).json()["summary"]["patient_id"]
    second = client.post("/upload_report", files={"file": pdf}).json()["summary"]["patient_id"]
    assert first != second
    assert is_valid_temp_patient_id(first) and is_valid_temp_patient_id(second)
    assert client.get("/health").json()["temp_sessions_count"] >= 2
    mock_cleanup.assert_not_called()  # a new upload never wipes another session
    for pid in (first, second):
        client.post("/cleanup_session", json={"patient_id": pid})


@patch("api.main.ingest_user_report")
def test_upload_rejects_non_pdf_content(mock_ingest):
    response = client.post("/upload_report", files={"file": ("report.pdf", b"MZ not a pdf", "application/pdf")})
    assert response.status_code == 400
    response = client.post("/upload_report", files={"file": ("report.txt", b"%PDF-1.4", "text/plain")})
    assert response.status_code == 400
    mock_ingest.assert_not_called()


@patch("api.main._MAX_UPLOAD_BYTES", 10)
@patch("api.main.ingest_user_report")
def test_upload_rejects_oversized_files(mock_ingest):
    response = client.post("/upload_report", files={"file": ("report.pdf", b"%PDF-1.4" + b"0" * 20, "application/pdf")})
    assert response.status_code == 413
    mock_ingest.assert_not_called()


@patch("api.main.cleanup_temp_patient")
@patch("api.main.ingest_user_report", side_effect=RuntimeError("OCR failed"))
def test_failed_upload_cleans_up_only_its_own_session(mock_ingest, mock_cleanup, engine):
    response = client.post("/upload_report", files={"file": ("report.pdf", b"%PDF-1.4", "application/pdf")})
    assert response.status_code == 500
    failed_pid = mock_ingest.call_args.kwargs["patient_id"]
    mock_cleanup.assert_called_once_with(failed_pid)


@patch("api.main.answer_question")
def test_query_runs_on_the_deployment_engine(mock_answer, engine):
    mock_answer.return_value = {"answer": "ok", "citations": [], "backend_used": engine}
    for body in (
        {"question": "Diagnosis?", "selected_patients": ["patient_a"]},
        {"question": "Diagnosis?", "selected_patients": ["patient_a"], "backend": engine},
    ):
        response = client.post("/query", json=body)
        assert response.status_code == 200
        assert mock_answer.call_args.kwargs["backend"] == engine


@patch("api.main.answer_question")
def test_query_for_the_other_engine_is_rejected(mock_answer, engine):
    other = "pageindex" if engine == "graph" else "graph"
    response = client.post(
        "/query",
        json={"question": "Diagnosis?", "selected_patients": ["patient_a"], "backend": other},
    )
    assert response.status_code == 400
    assert engine in response.json()["detail"]
    mock_answer.assert_not_called()


def test_startup_refuses_without_engine(monkeypatch):
    monkeypatch.delenv("RAG_ENGINE", raising=False)
    with pytest.raises(RuntimeError, match="RAG_ENGINE"):
        with TestClient(app):
            pass
