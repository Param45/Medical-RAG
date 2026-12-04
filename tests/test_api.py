"""
Unit tests for the FastAPI Medical Records RAG Cloud Backend.
"""

from unittest.mock import patch

from fastapi.testclient import TestClient
import pytest

from api.main import app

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


PID = "7f3c9a2e-1b4d-4c8e-9a0f-123456789abc"
PDF = ("report.pdf", b"%PDF-1.4 content", "application/pdf")


@patch("api.main.submit_document")
def test_upload_queues_a_job(mock_submit, engine):
    mock_submit.return_value = {"job_id": "j1", "patient_id": PID, "document_id": "doc-1", "status": "queued"}
    response = client.post(f"/patients/{PID}/documents", files={"file": PDF}, data={"document_id": "doc-1"})
    assert response.status_code == 202
    assert response.json()["job_id"] == "j1"
    assert mock_submit.call_args.args[:3] == (PID, "doc-1", b"%PDF-1.4 content")


@patch("api.main.submit_document")
def test_resending_a_held_document_is_200(mock_submit):
    mock_submit.return_value = {"patient_id": PID, "document_id": "doc-1", "status": "already_processed"}
    response = client.post(f"/patients/{PID}/documents", files={"file": PDF}, data={"document_id": "doc-1"})
    assert response.status_code == 200 and response.json()["status"] == "already_processed"


@pytest.mark.parametrize("patient_id, document_id, content", [
    ("patient_a", "doc-1", b"%PDF-1.4"), (PID, "doc__1", b"%PDF-1.4"), (PID, "doc-1", b"MZ not a pdf")])
def test_upload_rejects_bad_ids_and_non_pdfs(patient_id, document_id, content, tmp_path, monkeypatch):
    monkeypatch.setenv("DATA_DIR", str(tmp_path))
    response = client.post(f"/patients/{patient_id}/documents",
                           files={"file": ("r.pdf", content, "application/pdf")}, data={"document_id": document_id})
    assert response.status_code == 400
    assert not (tmp_path / "raw").exists()


@patch("api.main._MAX_UPLOAD_BYTES", 10)
@patch("api.main.submit_document")
def test_upload_rejects_oversized_files(mock_submit):
    response = client.post(f"/patients/{PID}/documents", files={"file": ("report.pdf", b"%PDF-1.4" + b"0" * 20)},
                           data={"document_id": "doc-1"})
    assert response.status_code == 413
    mock_submit.assert_not_called()


def test_unknown_job_is_404():
    assert client.get("/jobs/nope").status_code == 404


def test_summary_needs_a_held_document(tmp_path, monkeypatch):
    monkeypatch.setenv("DATA_DIR", str(tmp_path))
    assert client.get(f"/patients/{PID}/summary").status_code == 404
    assert client.get("/patients/patient_a/summary").status_code == 400


@patch("api.main.patient_summary")
def test_summary_is_returned(mock_summary):
    mock_summary.return_value = {"patient_id": PID, "status": "ready", "sections": {}, "gaps": []}
    response = client.get(f"/patients/{PID}/summary")
    assert response.status_code == 200 and response.json()["status"] == "ready"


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
