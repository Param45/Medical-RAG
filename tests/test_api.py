"""
The engine's HTTP API (ENGINE_API_PLAN §5), with the pipeline and the model mocked.
"""

import os
from unittest.mock import patch

from fastapi.testclient import TestClient
import pytest

from api.main import app

KEY = "test-key"
client = TestClient(app, headers={"X-API-Key": KEY})


@pytest.fixture(autouse=True)
def api_key(monkeypatch):
    monkeypatch.setenv("BACKEND_API_KEY", KEY)


@pytest.fixture(params=["graph", "pageindex"])
def engine(request, monkeypatch):
    """Runs each test once per single-engine build."""
    monkeypatch.setenv("RAG_ENGINE", request.param)
    return request.param


def test_health_needs_no_key(engine):
    response = TestClient(app).get("/health")
    assert response.status_code == 200
    data = response.json()
    assert (data["status"], data["service"], data["engine"]) == ("healthy", "medical-records-engine", engine)
    assert data["model_loaded"] in (True, False) and data["jobs_queued"] >= 0


@pytest.mark.parametrize("method, path", [
    ("post", "/patients/{pid}/documents"), ("get", "/patients/{pid}/documents"), ("get", "/jobs/x"),
    ("get", "/patients/{pid}/summary"), ("post", "/patients/{pid}/chat")])
@pytest.mark.parametrize("headers", [{}, {"X-API-Key": "wrong"}])
def test_every_other_endpoint_needs_the_key(method, path, headers):
    response = getattr(TestClient(app, headers=headers), method)(path.format(pid=PID))
    assert response.status_code == 401


def test_removed_endpoints_are_gone():
    for method, path in (("get", "/patients"), ("post", "/query"), ("get", "/evidence/x"),
                         ("post", "/upload_report"), ("post", "/cleanup_session")):
        assert getattr(client, method)(path).status_code in (404, 405)


def test_no_cors_headers(engine):
    response = client.get("/health", headers={"Origin": "https://example.com"})
    assert "access-control-allow-origin" not in response.headers


def test_swagger_shows_the_contract():
    spec = client.get("/openapi.json").json()
    paths = spec["paths"]
    assert set(paths) == {"/health", "/patients/{patient_id}/documents", "/jobs/{job_id}",
                          "/patients/{patient_id}/summary", "/patients/{patient_id}/chat"}
    assert {t["name"] for t in spec["tags"]} == {"Documents", "Jobs", "Summary", "Chat", "System"}
    assert spec["components"]["securitySchemes"]["APIKeyHeader"] == {
        "type": "apiKey", "in": "header", "name": "X-API-Key",
        "description": "The shared key set in the engine's BACKEND_API_KEY."}
    assert "security" not in paths["/health"]["get"]
    upload = paths["/patients/{patient_id}/documents"]["post"]
    assert {"200", "202", "400", "401", "413"} <= set(upload["responses"]) and upload["security"]
    chat = paths["/patients/{patient_id}/chat"]["post"]
    assert "event: sentence" in chat["responses"]["200"]["content"]["text/event-stream"]["example"]
    assert "409" in chat["responses"]
    for name in ("Job", "Summary", "Documents", "ChatRequest", "Health", "AlreadyProcessed"):
        assert spec["components"]["schemas"][name]["examples"], name
    for op in (upload, chat, paths["/patients/{patient_id}/summary"]["get"], paths["/jobs/{job_id}"]["get"]):
        assert len(op["description"]) > 200  # what it does and how, time, errors
    assert client.get("/docs").status_code == 200


def test_documents_lists_what_the_engine_holds(tmp_path, monkeypatch):
    monkeypatch.setenv("DATA_DIR", str(tmp_path))
    assert client.get(f"/patients/{PID}/documents").json() == {"patient_id": PID, "documents": []}
    _hold(tmp_path, monkeypatch, **{"doc-1": "done", "doc-2": "processing"})
    docs = client.get(f"/patients/{PID}/documents").json()["documents"]
    assert [(d["document_id"], d["status"], d["pages"]) for d in docs] == [("doc-1", "done", 1), ("doc-2", "processing", 1)]
    assert client.get("/patients/patient_a/documents").status_code == 400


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
def test_several_photos_make_one_document(mock_submit, engine):
    import fitz
    mock_submit.return_value = {"job_id": "j1", "patient_id": PID, "document_id": "doc-1", "status": "queued"}
    photo = fitz.Pixmap(fitz.csRGB, fitz.IRect(0, 0, 300, 500), False).tobytes("png")
    response = client.post(f"/patients/{PID}/documents", data={"document_id": "doc-1"},
                           files=[("file", ("p1.png", photo, "image/png")), ("file", ("p2.png", photo, "image/png"))])
    assert response.status_code == 202
    _, _, pdf, filename = mock_submit.call_args.args
    with fitz.open(stream=pdf, filetype="pdf") as doc:
        assert doc.page_count == 2
    assert filename == "p1.png, p2.png"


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
    two = [("file", ("a.pdf", b"%PDF-1.4", "application/pdf"))] * 2  # 8 + 8 bytes: each fits, together they do not
    response = client.post(f"/patients/{PID}/documents", files=two, data={"document_id": "doc-1"})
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
    mock_summary.return_value = {"patient_id": PID, "engine": "graph", "generated_at": None, "status": "ready",
                                 "documents_included": ["doc-1"], "documents_pending": [],
                                 "sections": {"diagnosis": [{"text": "Ca breast", "date": "2018-01-25"}]}, "gaps": []}
    response = client.get(f"/patients/{PID}/summary")
    assert response.status_code == 200 and response.json()["status"] == "ready"


def _hold(tmp_path, monkeypatch, **statuses):
    from core.storage import save_manifest
    monkeypatch.setenv("DATA_DIR", str(tmp_path))
    save_manifest({"patient_id": PID, "documents": {
        d: {"filename": f"{d}.pdf", "page_start": i, "page_end": i, "pages": 1, "status": s, "processed_at": None}
        for i, (d, s) in enumerate(statuses.items(), 1)}})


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


def test_startup_refuses_without_an_api_key(engine, monkeypatch):
    monkeypatch.delenv("BACKEND_API_KEY")
    with pytest.raises(RuntimeError, match="BACKEND_API_KEY"):
        with TestClient(app):
            pass


def test_startup_loads_the_model_in_the_background(engine):
    with patch("api.main.warm_up_local_model") as warm_up, TestClient(app) as started:
        assert started.get("/health").status_code == 200
    warm_up.assert_called_once()
