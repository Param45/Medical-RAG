"""core/llm_client.py, with the model mocked."""

from unittest.mock import MagicMock, patch
import pytest

from core import llm_client
from pipeline.normalize import llm_normalize, NormalizedEntity


class TestLLMClientLocal:
    """Tests for Local LLM (MedGemma / Llama-cpp) provider dispatch."""

    @patch("core.llm_client._call_local")
    def test_local_dispatch_basic(self, mock_local, monkeypatch):
        monkeypatch.setenv("LLM_MODEL", "medgemma-1.5-4b-it-Q4_K_M.gguf")

        mock_local.return_value = "Hello from Local MedGemma"

        messages = [{"role": "user", "content": "Hello!"}]
        response = llm_client.chat(messages, system="You are a medical assistant.")

        assert response == "Hello from Local MedGemma"
        mock_local.assert_called_once_with(
            model="medgemma-1.5-4b-it-Q4_K_M.gguf",
            messages=messages,
            system="You are a medical assistant.",
            json_schema=None,
            repeat_penalty=1.1,
        )

    def test_local_call_sdk_mock(self):
        mock_llama_instance = MagicMock()
        mock_llama_instance.create_chat_completion.return_value = {
            "choices": [{"message": {"content": "Local inference reply"}}]
        }

        with patch("core.llm_client._get_local_llama_client", return_value=mock_llama_instance):
            messages = [{"role": "user", "content": "Test prompt"}]
            result = llm_client._call_local(
                model="medgemma-1.5-4b-it-Q4_K_M.gguf",
                messages=messages,
                system="System prompt",
            )
            assert result == "Local inference reply"
            mock_llama_instance.create_chat_completion.assert_called_once()
            call_args = mock_llama_instance.create_chat_completion.call_args[1]
            assert call_args["messages"][0] == {"role": "system", "content": "System prompt"}
            assert call_args["messages"][1] == {"role": "user", "content": "Test prompt"}


class TestRetry:
    @patch("core.llm_client._call_local")
    def test_a_transient_failure_is_retried(self, mock_local):
        mock_local.side_effect = [ConnectionResetError("glitch"), "Recovered!"]
        assert llm_client.chat([{"role": "user", "content": "x"}], retry_delay_seconds=0.01) == "Recovered!"
        assert mock_local.call_count == 2

    @patch("core.llm_client._call_local")
    def test_retries_run_out(self, mock_local):
        mock_local.side_effect = [ConnectionResetError("1"), ConnectionResetError("2")]
        with pytest.raises(RuntimeError, match="failed after 2 attempt"):
            llm_client.chat([{"role": "user", "content": "x"}], max_retries=1, retry_delay_seconds=0.01)


class TestLLMNormalizeIntegration:
    """Tests for normalize.llm_normalize integration with llm_client."""

    @patch("core.llm_client.chat")
    def test_llm_normalize_success(self, mock_chat):
        mock_chat.return_value = '{"canonical": "Modified Radical Mastectomy", "type": "Procedure"}'

        result = llm_normalize("mod rad mast", context="Patient underwent mod rad mast on left breast", base_confidence=0.90)

        assert result is not None
        assert isinstance(result, NormalizedEntity)
        assert result.raw_text == "mod rad mast"
        assert result.normalized_term == "Modified Radical Mastectomy"
        assert result.entity_type == "Procedure"
        assert result.method == "llm"
        # 0.90 - 0.1 penalty = 0.80
        assert result.confidence == 0.80

    @patch("core.llm_client.chat")
    def test_llm_normalize_with_code_fences(self, mock_chat):
        mock_chat.return_value = '```json\n{"canonical": "Paclitaxel", "type": "Medication"}\n```'

        result = llm_normalize("pacli", context="Administer pacli 80mg", base_confidence=1.0)

        assert result is not None
        assert result.normalized_term == "Paclitaxel"
        assert result.entity_type == "Medication"
        assert result.method == "llm"
        assert result.confidence == 0.90

    @patch("core.llm_client.chat")
    def test_llm_normalize_null_response(self, mock_chat):
        mock_chat.return_value = "null"

        result = llm_normalize("unknown random gibberish", context="some text")
        assert result is None

    @patch("core.llm_client.chat")
    def test_llm_normalize_error_graceful_fallback(self, mock_chat):
        mock_chat.side_effect = RuntimeError("API unavailable")

        result = llm_normalize("some term", context="some context")
        assert result is None

    @patch("core.llm_client.chat")
    def test_llm_normalize_with_thought_tags_and_preamble(self, mock_chat):
        mock_chat.return_value = (
            "<thought>Analyzing clinical context...</thought>\n"
            "Here is the normalized result:\n"
            '{"canonical": "Paclitaxel", "type": "Medication"}'
        )

        result = llm_normalize("pacli", context="Administer pacli 80mg", base_confidence=1.0)

        assert result is not None
        assert result.normalized_term == "Paclitaxel"
        assert result.entity_type == "Medication"


def test_repeat_penalty_is_off_for_answers_and_on_for_extraction(monkeypatch):
    monkeypatch.delenv("LOCAL_LLM_REPEAT_PENALTY", raising=False)
    seen = []
    monkeypatch.setattr(llm_client, "_call_local", lambda **kw: seen.append(kw["repeat_penalty"]) or "ok")
    msg = [{"role": "user", "content": "x"}]
    llm_client.chat(msg, task="inference")
    llm_client.chat(msg, task="build")
    assert seen == [1.0, 1.1]


def test_thread_count_follows_the_container_cpu_limit(monkeypatch):
    monkeypatch.setattr(llm_client, "_cgroup_cpu_limit", lambda: 2.0)
    assert llm_client.default_thread_count() == 2
    monkeypatch.setattr(llm_client, "_cgroup_cpu_limit", lambda: None)
    monkeypatch.setattr(llm_client.os, "cpu_count", lambda: 16)
    assert llm_client.default_thread_count() == 7


def test_qwen3_gets_thinking_switched_off():
    llama = MagicMock()
    llama.create_chat_completion.return_value = {"choices": [{"message": {"content": "ok"}}]}
    llama.tokenize.return_value = [0]
    with patch("core.llm_client._get_local_llama_client", return_value=llama):
        for model, suffix in (("models/Qwen3-8B-Q4_K_M.gguf", " /no_think"), ("Qwen2.5-7B-Instruct-Q4_K_M.gguf", "")):
            llm_client._call_local(model=model, messages=[{"role": "user", "content": "Q"}])
            assert llama.create_chat_completion.call_args[1]["messages"][-1]["content"] == "Q" + suffix


def test_reasoning_tags_are_removed_from_local_replies():
    llama = MagicMock()
    llama.create_chat_completion.return_value = {"choices": [{"message": {"content": "<think>\n</think>\n\nHb 11.5 [E1]."}}]}
    llama.tokenize.return_value = [0]
    with patch("core.llm_client._get_local_llama_client", return_value=llama):
        assert llm_client._call_local(model="Qwen3-8B-Q4_K_M.gguf", messages=[{"role": "user", "content": "Q"}]) == "Hb 11.5 [E1]."
