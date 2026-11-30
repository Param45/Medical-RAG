"""QUALITY_PLAN WS8: deployed images and upload sessions never call a paid API."""

from unittest.mock import patch

import pytest

from core import llm_client
from core.external import external_apis_allowed, local_only, require_build_access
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
        require_build_access("patient_a")
    require_build_access("temp_0123456789ab")  # uploads build locally, no switch needed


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


def test_upload_ingestion_runs_in_the_local_scope(monkeypatch):
    from services import temp_session
    seen = {}
    monkeypatch.setattr(temp_session, "_ingest_user_report",
                        lambda *a, **k: seen.setdefault("allowed", external_apis_allowed()) or {})
    monkeypatch.setenv("ALLOW_EXTERNAL_APIS", "true")
    temp_session.ingest_user_report(pdf_bytes=b"%PDF", original_filename="r.pdf")
    assert seen["allowed"] is False
