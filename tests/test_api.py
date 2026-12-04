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


def _hold(tmp_path, monkeypatch, **statuses):
    from core.storage import save_manifest
    monkeypatch.setenv("DATA_DIR", str(tmp_path))
    save_manifest({"patient_id": PID, "documents": {
        d: {"page_start": i, "page_end": i, "pages": 1, "status": s} for i, (d, s) in enumerate(statuses.items(), 1)}})


def _events(response):
    import json
    blocks = [b.splitlines() for b in response.text.split("\n\n") if b.strip()]
    return [(b[0].removeprefix("event: "), json.loads(b[1].removeprefix("data: "))) for b in blocks]


@patch("api.main.stream_patient_answer")
def test_chat_streams_checked_sentences(mock_stream, tmp_path, monkeypatch):
    _hold(tmp_path, monkeypatch, **{"doc-1": "done"})
    mock_stream.return_value = iter([{"text": "Paclitaxel 80 mg was given.", "citations": ["x__y"]},
                                     {"text": "Cycle 2 followed.", "citations": []}])
    history = [{"role": "user", "content": "What chemo?"}, {"role": "assistant", "content": "Paclitaxel."}]
    response = client.post(f"/patients/{PID}/chat", json={"question": "And the dose?", "history": history})
    assert response.status_code == 200 and response.headers["content-type"].startswith("text/event-stream")
    events = _events(response)
    assert events[:2] == [("sentence", {"text": "Paclitaxel 80 mg was given."}), ("sentence", {"text": "Cycle 2 followed."})]
    assert events[2][0] == "done" and "seconds" in events[2][1]
    assert mock_stream.call_args.args == ("And the dose?", PID, history)


@patch("api.main.stream_patient_answer")
def test_chat_notices_documents_still_processing(mock_stream, tmp_path, monkeypatch):
    _hold(tmp_path, monkeypatch, **{"doc-1": "done", "doc-2": "processing"})
    mock_stream.return_value = iter([{"text": "Ca breast.", "citations": []}])
    events = _events(client.post(f"/patients/{PID}/chat", json={"question": "Diagnosis?"}))
    assert [e for e, _ in events] == ["sentence", "notice", "done"]
    assert events[1][1]["text"] == "1 document is still being processed and not included."


@patch("api.main.stream_patient_answer")
def test_chat_failing_mid_answer_sends_an_error_event(mock_stream, tmp_path, monkeypatch):
    _hold(tmp_path, monkeypatch, **{"doc-1": "done"})

    def boom(*a):
        yield {"text": "Ca breast.", "citations": []}
        raise RuntimeError("model crashed")
    mock_stream.side_effect = boom
    events = _events(client.post(f"/patients/{PID}/chat", json={"question": "Diagnosis?"}))
    assert [e for e, _ in events] == ["sentence", "error"] and "model crashed" in events[1][1]["message"]


@patch("api.main.stream_patient_answer")
def test_chat_without_processed_documents_is_409(mock_stream, tmp_path, monkeypatch):
    _hold(tmp_path, monkeypatch, **{"doc-1": "queued"})
    response = client.post(f"/patients/{PID}/chat", json={"question": "Diagnosis?"})
    assert response.status_code == 409 and response.json()["detail"]["code"] == "no_documents"
    monkeypatch.setenv("DATA_DIR", str(tmp_path / "empty"))
    assert client.post(f"/patients/{PID}/chat", json={"question": "Diagnosis?"}).status_code == 409
    assert client.post("/patients/patient_a/chat", json={"question": "Diagnosis?"}).status_code == 400
    assert client.post(f"/patients/{PID}/chat", json={"question": ""}).status_code == 422
    mock_stream.assert_not_called()


def test_startup_refuses_without_engine(monkeypatch):
    monkeypatch.delenv("RAG_ENGINE", raising=False)
    with pytest.raises(RuntimeError, match="RAG_ENGINE"):
        with TestClient(app):
            pass
