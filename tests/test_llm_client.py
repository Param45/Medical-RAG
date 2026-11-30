"""
Tests for LLM Client Wrapper (SRS §5.6, BUILD_GUIDE Task 2.1).

All tests use mocks to avoid spending live API credits or loading large models.
"""

import json
from unittest.mock import MagicMock, patch
import pytest

from core import llm_client
from pipeline.normalize import llm_normalize, NormalizedEntity


@pytest.fixture(autouse=True)
def _build_machine(external_allowed):
    """These tests cover routing to the external providers, which a build machine allows."""


class TestLLMClientLocal:
    """Tests for Local LLM (MedGemma / Llama-cpp) provider dispatch."""

    @patch("core.llm_client._call_local")
    def test_local_dispatch_basic(self, mock_local, monkeypatch):
        monkeypatch.setenv("LLM_PROVIDER", "local")
        monkeypatch.setenv("LLM_MODEL", "medgemma-1.5-4b-it-Q4_K_M.gguf")
        monkeypatch.delenv("LLM_API_KEY", raising=False)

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


class TestLLMClientGemini:
    """Tests for Gemini provider dispatch."""

    @patch("core.llm_client._call_gemini")
    def test_gemini_dispatch_basic(self, mock_gemini, monkeypatch):
        monkeypatch.setenv("LLM_PROVIDER", "gemini")
        monkeypatch.setenv("LLM_API_KEY", "test_key_123")
        monkeypatch.setenv("LLM_MODEL", "gemini-2.5-flash")

        mock_gemini.return_value = "Hello from Gemini"

        messages = [{"role": "user", "content": "Hello!"}]
        response = llm_client.chat(messages, system="You are a helpful assistant.")

        assert response == "Hello from Gemini"
        mock_gemini.assert_called_once_with(
            api_key="test_key_123",
            model="gemini-2.5-flash",
            messages=messages,
            system="You are a helpful assistant.",
        )

    def test_gemini_call_sdk_integration(self):
        mock_genai = MagicMock()
        mock_types = MagicMock()
        mock_client = MagicMock()
        mock_genai.Client.return_value = mock_client

        mock_response = MagicMock()
        mock_response.text = "Mocked Gemini SDK response"
        mock_client.models.generate_content.return_value = mock_response

        class DummyContent:
            def __init__(self, role, parts):
                self.role = role
                self.parts = parts

        mock_types.Content = DummyContent
        mock_types.Part.from_text = lambda text: text

        mock_google = MagicMock()
        mock_google.genai = mock_genai
        mock_genai.types = mock_types

        with patch.dict("sys.modules", {
            "google": mock_google,
            "google.genai": mock_genai,
            "google.genai.types": mock_types,
        }):
            messages = [
                {"role": "user", "content": "First prompt"},
                {"role": "assistant", "content": "Assistant reply"},
                {"role": "user", "content": "Second prompt"},
            ]
            result = llm_client._call_gemini(
                api_key="fake_key",
                model="gemini-2.5-flash",
                messages=messages,
                system="Test system",
            )

            assert result == "Mocked Gemini SDK response"
            mock_client.models.generate_content.assert_called_once()
            call_kwargs = mock_client.models.generate_content.call_args[1]
            assert call_kwargs["model"] == "gemini-2.5-flash"
            assert len(call_kwargs["contents"]) == 3
            assert call_kwargs["contents"][0].role == "user"
            assert call_kwargs["contents"][1].role == "model"
            assert call_kwargs["contents"][2].role == "user"


class TestLLMClientAnthropic:
    """Tests for Anthropic provider dispatch."""

    @patch("core.llm_client._call_anthropic")
    def test_anthropic_dispatch(self, mock_anthropic, monkeypatch):
        monkeypatch.setenv("LLM_PROVIDER", "anthropic")
        monkeypatch.setenv("LLM_API_KEY", "sk-ant-test")
        monkeypatch.setenv("LLM_MODEL", "claude-3-5-sonnet-20241022")

        mock_anthropic.return_value = "Hello from Claude"

        messages = [{"role": "user", "content": "Hi!"}]
        response = llm_client.chat(messages, system="System prompt")

        assert response == "Hello from Claude"
        mock_anthropic.assert_called_once_with(
            api_key="sk-ant-test",
            model="claude-3-5-sonnet-20241022",
            messages=messages,
            system="System prompt",
        )


class TestLLMClientOpenAI:
    """Tests for OpenAI provider dispatch."""

    @patch("core.llm_client._call_openai")
    def test_openai_dispatch(self, mock_openai, monkeypatch):
        monkeypatch.setenv("LLM_PROVIDER", "openai")
        monkeypatch.setenv("LLM_API_KEY", "sk-test")
        monkeypatch.setenv("LLM_MODEL", "gpt-4o")

        mock_openai.return_value = "Hello from GPT-4o"

        messages = [{"role": "user", "content": "Hi!"}]
        response = llm_client.chat(messages, system="System prompt")

        assert response == "Hello from GPT-4o"
        mock_openai.assert_called_once_with(
            api_key="sk-test",
            model="gpt-4o",
            messages=messages,
            system="System prompt",
            json_schema=None,
        )


class TestCallOpenAIWire:
    """What _call_openai actually sends, captured offline by a mock HTTP transport."""

    def _capture(self, monkeypatch, base_url, model="gpt-5.4-mini", json_schema=None):
        import httpx
        import openai

        seen = {}

        def handler(request):
            seen["url"] = str(request.url)
            seen["headers"] = request.headers
            seen["body"] = json.loads(request.content)
            return httpx.Response(200, json={
                "id": "resp_1", "object": "response", "created_at": 0, "model": model,
                "status": "completed",
                "output": [{"type": "message", "id": "msg_1", "status": "completed", "role": "assistant",
                            "content": [{"type": "output_text", "text": "[]", "annotations": []}]}],
            })

        transport = httpx.Client(transport=httpx.MockTransport(handler))
        for cls in ("AzureOpenAI", "OpenAI"):
            real = getattr(openai, cls)
            monkeypatch.setattr(openai, cls, lambda real=real, **kw: real(**kw, http_client=transport))
        monkeypatch.setenv("EXTERNAL_LLM_BASE_URL", base_url)

        reply = llm_client._call_openai(
            api_key="azure-key", model=model,
            messages=[{"role": "user", "content": "chunk"}], system="rules", json_schema=json_schema,
        )
        return reply, seen

    def test_azure_responses_endpoint(self, monkeypatch):
        monkeypatch.delenv("EXTERNAL_LLM_REASONING_EFFORT", raising=False)
        reply, seen = self._capture(
            monkeypatch,
            "https://res.cognitiveservices.azure.com/openai/responses?api-version=2025-04-01-preview",
        )
        assert reply == "[]"
        assert seen["url"] == "https://res.cognitiveservices.azure.com/openai/responses?api-version=2025-04-01-preview"
        assert seen["headers"]["api-key"] == "azure-key"
        assert seen["body"]["model"] == "gpt-5.4-mini"
        assert seen["body"]["instructions"] == "rules"
        assert seen["body"]["input"] == [{"role": "user", "content": "chunk"}]
        assert seen["body"]["reasoning"] == {"effort": "none"}

    def test_schema_and_reasoning_effort_reach_azure(self, monkeypatch):
        monkeypatch.setenv("EXTERNAL_LLM_REASONING_EFFORT", "low")
        schema = {"type": "object", "properties": {"triples": {"type": "array"}}}
        _, seen = self._capture(
            monkeypatch, "https://res.cognitiveservices.azure.com/openai/responses?api-version=2025-04-01-preview",
            json_schema=schema)
        assert seen["body"]["text"]["format"] == {"type": "json_schema", "name": "reply", "schema": schema, "strict": False}
        assert seen["body"]["reasoning"] == {"effort": "low"}

    def test_plain_openai_without_reasoning_for_older_models(self, monkeypatch):
        _, seen = self._capture(monkeypatch, "", model="gpt-4o")
        assert seen["url"] == "https://api.openai.com/v1/responses"
        assert "reasoning" not in seen["body"]

    def test_azure_url_without_api_version_is_rejected(self, monkeypatch):
        monkeypatch.setenv("EXTERNAL_LLM_BASE_URL", "https://res.cognitiveservices.azure.com/openai/responses")
        with pytest.raises(ValueError, match="api-version"):
            llm_client._call_openai(api_key="k", model="gpt-5.4-mini", messages=[])


class TestLLMClientErrorsAndRetry:
    """Tests for retry logic and error reporting."""

    def test_missing_api_key_raises_value_error_for_cloud(self, monkeypatch):
        monkeypatch.setenv("LLM_PROVIDER", "gemini")
        monkeypatch.setenv("LLM_API_KEY", "")
        with pytest.raises(ValueError, match="LLM_API_KEY environment variable is not set"):
            llm_client.chat([{"role": "user", "content": "test"}])

    def test_unsupported_provider_raises_runtime_error(self, monkeypatch):
        monkeypatch.setenv("LLM_PROVIDER", "unsupported_provider_xyz")
        monkeypatch.setenv("LLM_API_KEY", "test_key")
        with pytest.raises(RuntimeError, match="Unsupported LLM_PROVIDER"):
            llm_client.chat([{"role": "user", "content": "test"}])

    @patch("core.llm_client._call_gemini")
    def test_retry_on_transient_failure_succeeds(self, mock_gemini, monkeypatch):
        monkeypatch.setenv("LLM_PROVIDER", "gemini")
        monkeypatch.setenv("LLM_API_KEY", "test_key")
        monkeypatch.setenv("LLM_MODEL", "gemini-2.5-flash")

        # First call fails, second call succeeds
        mock_gemini.side_effect = [ConnectionResetError("Transient network glitch"), "Recovered!"]

        result = llm_client.chat([{"role": "user", "content": "test"}], retry_delay_seconds=0.01)
        assert result == "Recovered!"
        assert mock_gemini.call_count == 2

    @patch("core.llm_client._call_gemini")
    def test_retry_exhaustion_raises_runtime_error(self, mock_gemini, monkeypatch):
        monkeypatch.setenv("LLM_PROVIDER", "gemini")
        monkeypatch.setenv("LLM_API_KEY", "test_key")
        monkeypatch.setenv("LLM_MODEL", "gemini-2.5-flash")

        mock_gemini.side_effect = [ConnectionResetError("Error 1"), ConnectionResetError("Error 2")]

        with pytest.raises(RuntimeError, match="failed after 2 attempt"):
            llm_client.chat([{"role": "user", "content": "test"}], max_retries=1, retry_delay_seconds=0.01)

        assert mock_gemini.call_count == 2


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


class TestTaskRouting:
    """Tests for task-specific routing: Local LLM everywhere by default, minimal-change external fallback."""

    @patch("core.llm_client._call_gemini")
    @patch("core.llm_client._call_local")
    def test_default_local_everywhere_routes_build_to_local(self, mock_local, mock_gemini, monkeypatch):
        monkeypatch.setenv("LLM_PROVIDER", "local")
        monkeypatch.setenv("LLM_MODEL", "medgemma-1.5-4b-it-Q4_K_M.gguf")

        mock_local.return_value = "Local build output"

        messages = [{"role": "user", "content": "Extract triples"}]
        res = llm_client.chat(messages, task="build")

        assert res == "Local build output"
        mock_local.assert_called_once_with(
            model="medgemma-1.5-4b-it-Q4_K_M.gguf",
            messages=messages,
            system=None,
            json_schema=None,
            repeat_penalty=1.1,
        )
        mock_gemini.assert_not_called()

    @patch("core.llm_client._call_gemini")
    @patch("core.llm_client._call_local")
    def test_default_local_everywhere_routes_inference_to_local(self, mock_local, mock_gemini, monkeypatch):
        monkeypatch.setenv("LLM_PROVIDER", "local")
        monkeypatch.setenv("LLM_MODEL", "medgemma-1.5-4b-it-Q4_K_M.gguf")

        mock_local.return_value = "Local inference output"

        messages = [{"role": "user", "content": "Generate Cypher"}]
        res = llm_client.chat(messages, task="inference")

        assert res == "Local inference output"
        mock_local.assert_called_once_with(
            model="medgemma-1.5-4b-it-Q4_K_M.gguf",
            messages=messages,
            system=None,
            json_schema=None,
            repeat_penalty=1.0,
        )
        mock_gemini.assert_not_called()

    @patch("core.llm_client._call_openai")
    @patch("core.llm_client._call_local")
    def test_use_external_flag_routes_to_openai(self, mock_local, mock_openai, monkeypatch):
        monkeypatch.setenv("EXTERNAL_LLM_PROVIDER", "openai")
        monkeypatch.setenv("EXTERNAL_LLM_MODEL", "gpt-5.4-mini")
        monkeypatch.setenv("LLM_API_KEY", "test_openai_key")

        mock_openai.return_value = "External OpenAI output"

        messages = [{"role": "user", "content": "Extract triples"}]
        res = llm_client.chat(messages, task="build", use_external=True)

        assert res == "External OpenAI output"
        mock_openai.assert_called_once_with(
            api_key="test_openai_key",
            model="gpt-5.4-mini",
            messages=messages,
            system=None,
            json_schema=None,
        )
        mock_local.assert_not_called()

    @patch("core.llm_client._call_openai")
    def test_external_defaults_to_openai_gpt_5_4_mini(self, mock_openai, monkeypatch):
        monkeypatch.delenv("EXTERNAL_LLM_PROVIDER", raising=False)
        monkeypatch.delenv("EXTERNAL_LLM_MODEL", raising=False)
        monkeypatch.setenv("LLM_API_KEY", "k")
        mock_openai.return_value = "ok"

        llm_client.chat([{"role": "user", "content": "x"}], use_external=True)

        assert mock_openai.call_args.kwargs["model"] == "gpt-5.4-mini"

    @patch("core.llm_client._call_gemini")
    @patch("core.llm_client._call_local")
    def test_toggle_off_routes_build_to_gemini(self, mock_local, mock_gemini, monkeypatch):
        monkeypatch.setattr(llm_client, "USE_LOCAL_LLM_EVERYWHERE", False)
        monkeypatch.setenv("EXTERNAL_LLM_PROVIDER", "gemini")
        monkeypatch.setenv("EXTERNAL_LLM_MODEL", "gemini-3.5-flash-lite")
        monkeypatch.setenv("LLM_API_KEY", "test_gemini_key")

        mock_gemini.return_value = "Gemini build output"

        messages = [{"role": "user", "content": "Extract triples"}]
        res = llm_client.chat(messages, task="build")

        assert res == "Gemini build output"
        mock_gemini.assert_called_once_with(
            api_key="test_gemini_key",
            model="gemini-3.5-flash-lite",
            messages=messages,
            system=None,
        )
        mock_local.assert_not_called()

    @patch("core.llm_client._call_local")
    def test_chat_build_convenience_helper_defaults_to_local(self, mock_local, monkeypatch):
        monkeypatch.setenv("LLM_PROVIDER", "local")
        monkeypatch.setenv("LLM_MODEL", "medgemma-1.5-4b-it-Q4_K_M.gguf")

        mock_local.return_value = "Build summary"
        messages = [{"role": "user", "content": "Summarize"}]
        res = llm_client.chat_build(messages)

        assert res == "Build summary"
        mock_local.assert_called_once()

    @patch("core.llm_client._call_local")
    def test_chat_inference_convenience_helper(self, mock_local, monkeypatch):
        monkeypatch.setenv("LLM_PROVIDER", "local")
        monkeypatch.setenv("LLM_MODEL", "medgemma-1.5-4b-it-Q4_K_M.gguf")

        mock_local.return_value = "Inference answer"
        messages = [{"role": "user", "content": "Answer question"}]
        res = llm_client.chat_inference(messages)

        assert res == "Inference answer"
        mock_local.assert_called_once()



class TestCloudRateLimiting:
    """Free-tier quotas must be respected so a long rebuild is not killed by 429s."""

    @pytest.fixture(autouse=True)
    def _reset_windows(self, monkeypatch):
        llm_client._CLOUD_MINUTE_LOG.clear()
        llm_client._CLOUD_DAY_LOG.clear()
        monkeypatch.setenv("LLM_CLOUD_RPM", "15")
        monkeypatch.setenv("LLM_CLOUD_TPM", "250000")
        monkeypatch.setenv("LLM_CLOUD_RPD", "500")
        yield
        llm_client._CLOUD_MINUTE_LOG.clear()
        llm_client._CLOUD_DAY_LOG.clear()

    def test_requests_within_the_limit_are_not_delayed(self):
        import time
        t0 = time.time()
        for _ in range(15):
            llm_client.throttle_cloud_call(1000)
        assert time.time() - t0 < 1.0
        assert len(llm_client._CLOUD_MINUTE_LOG) == 15

    @staticmethod
    def _sleep_that_advances_time(sleeps):
        """Record the wait and age the window by it, so the limiter can make progress."""
        def fake_sleep(seconds):
            sleeps.append(seconds)
            llm_client._CLOUD_MINUTE_LOG[:] = [
                (t - seconds, n) for t, n in llm_client._CLOUD_MINUTE_LOG
            ]
        return fake_sleep

    def test_request_over_the_minute_limit_waits(self, monkeypatch):
        sleeps = []
        monkeypatch.setattr(llm_client.time, "sleep", self._sleep_that_advances_time(sleeps))

        for _ in range(15):
            llm_client.throttle_cloud_call(1000)
        assert sleeps == [], "the first 15 requests are within quota"

        llm_client.throttle_cloud_call(1000)
        assert len(sleeps) == 1, f"16th request should wait exactly once, got {sleeps}"
        assert 55.0 <= sleeps[0] <= 61.0, f"should wait out the minute window, got {sleeps[0]}"

    def test_token_limit_also_gates(self, monkeypatch):
        monkeypatch.setenv("LLM_CLOUD_TPM", "1000")
        sleeps = []
        monkeypatch.setattr(llm_client.time, "sleep", self._sleep_that_advances_time(sleeps))

        llm_client.throttle_cloud_call(900)
        assert sleeps == []
        llm_client.throttle_cloud_call(900)  # 1800 > 1000 TPM
        assert len(sleeps) == 1, f"second call exceeding TPM should wait, got {sleeps}"

    def test_daily_quota_aborts_instead_of_spinning(self, monkeypatch):
        monkeypatch.setenv("LLM_CLOUD_RPD", "3")
        for _ in range(3):
            llm_client.throttle_cloud_call(10)
        with pytest.raises(RuntimeError, match="Daily cloud request quota"):
            llm_client.throttle_cloud_call(10)

    def test_local_calls_are_never_throttled(self, monkeypatch):
        monkeypatch.setattr(llm_client, "_call_local", lambda **kw: "ok")
        monkeypatch.setattr(
            llm_client, "throttle_cloud_call",
            lambda n: pytest.fail("local call must not be throttled"),
        )
        assert llm_client.chat([{"role": "user", "content": "x"}], provider="local") == "ok"

    def test_quota_error_backs_off_longer_than_the_normal_retry(self, monkeypatch):
        sleeps = []
        monkeypatch.setattr(llm_client.time, "sleep", lambda s: sleeps.append(s))
        monkeypatch.setattr(llm_client, "throttle_cloud_call", lambda n: None)

        def boom(**kw):
            raise RuntimeError("429 RESOURCE_EXHAUSTED: quota exceeded")

        monkeypatch.setattr(llm_client, "_call_gemini", boom)
        with pytest.raises(RuntimeError):
            llm_client.chat(
                [{"role": "user", "content": "x"}],
                provider="gemini", api_key="k", model="m",
                max_retries=1, retry_delay_seconds=1.0,
            )
        assert max(sleeps) >= 60.0, f"expected a 60s+ quota backoff, got {sleeps}"

    def test_token_estimate_counts_system_and_messages(self):
        n = llm_client._estimate_tokens([{"role": "user", "content": "a" * 400}], "b" * 400)
        assert 150 <= n <= 250  # ~800 chars / 4


def test_repeat_penalty_is_off_for_answers_and_on_for_extraction(monkeypatch):
    monkeypatch.delenv("LOCAL_LLM_REPEAT_PENALTY", raising=False)
    seen = []
    monkeypatch.setattr(llm_client, "_call_local", lambda **kw: seen.append(kw["repeat_penalty"]) or "ok")
    msg = [{"role": "user", "content": "x"}]
    llm_client.chat(msg, provider="local", task="inference")
    llm_client.chat(msg, provider="local", task="build")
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
