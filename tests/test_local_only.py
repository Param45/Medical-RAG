"""QUALITY_PLAN WS8: deployed images and upload sessions never call a paid API."""

from unittest.mock import patch

import pytest

from core import llm_client
from core.external import external_apis_allowed, local_only, require_external_apis
from pipeline.ocr import ocr_engine_for

MSG = [{"role": "user", "content": "q"}]


@pytest.fixture
def keys(monkeypatch):
    """Every external key present, as if a container were misconfigured."""
    for k, v in {"LLM_API_KEY": "k", "EXTERNAL_LLM_PROVIDER": "openai", "EXTERNAL_LLM_MODEL": "gpt-5.4-mini",
                 "AZURE_OCR_BASE_URL": "https://x.cognitiveservices.azure.com", "AZURE_OCR_API_KEY": "k",
                 "LLM_PROVIDER": "local"}.items():
        monkeypatch.setenv(k, v)


def test_switch_off_refuses_every_external_call(keys, monkeypatch):
    monkeypatch.setenv("ALLOW_EXTERNAL_APIS", "false")
    with patch.object(llm_client, "_call_openai", side_effect=AssertionError("paid API called")):
        with pytest.raises(RuntimeError, match="ALLOW_EXTERNAL_APIS"):
            llm_client.chat(MSG, use_external=True)
    assert ocr_engine_for("patient_a") != "azure-layout"
    with pytest.raises(RuntimeError, match="ALLOW_EXTERNAL_APIS"):
        require_external_apis("Rebuilding the Patient A/B data")


def test_upload_scope_stays_local_with_the_switch_on(keys, monkeypatch):
    monkeypatch.setenv("ALLOW_EXTERNAL_APIS", "true")
    assert external_apis_allowed()
    with patch.object(llm_client, "_call_openai", side_effect=AssertionError("paid API called")), \
         patch.object(llm_client, "_call_local", return_value="local reply") as local:
        with local_only():
            assert not external_apis_allowed()
            # A call site that wrongly asks for the cloud is held to the local model.
            assert llm_client.chat(MSG, use_external=True, task="build") == "local reply"
            assert ocr_engine_for("patient_a") != "azure-layout"
        assert local.call_count == 1
    assert ocr_engine_for("patient_a") == "azure-layout"  # the build machine, outside an upload


def test_document_jobs_run_in_the_local_scope(keys, monkeypatch, tmp_path):
    """Every step of a document job, on the build machine too, stays on local models."""
    from services import documents
    monkeypatch.setenv("DATA_DIR", str(tmp_path))
    monkeypatch.setenv("ALLOW_EXTERNAL_APIS", "true")
    monkeypatch.setenv("RAG_ENGINE", "pageindex")
    seen = []
    for step in ("render_pdf_to_pages", "ocr_all_pages", "split_patient_reports", "chunk_patient", "_update_index",
                 "build_patient_summary"):
        monkeypatch.setattr(documents, step, lambda *a, _s=step, **k: seen.append((_s, external_apis_allowed())) or [])
    import fitz
    pdf = fitz.open(); pdf.new_page(); data = pdf.tobytes()
    monkeypatch.setattr(documents, "save_patient_summary", lambda summary: None)
    documents.process_document("7f3c9a2e-1b4d-4c8e-9a0f-123456789abc", "doc-1", data)
    assert [s for s, _ in seen] == ["render_pdf_to_pages", "ocr_all_pages", "split_patient_reports",
                                    "chunk_patient", "_update_index", "build_patient_summary"]
    assert not any(allowed for _, allowed in seen)
