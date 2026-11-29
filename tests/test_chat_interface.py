"""
Tests for Streamlit Chat Interface & Orchestration Wiring (SRS §9.1.2, BUILD_GUIDE Task 5.2).
"""

from unittest.mock import MagicMock, patch
import pytest

from frontend.app import (
    execute_query,
    init_session_state,
    clear_chat_history,
)


class MockSessionState(dict):
    def __getattr__(self, key):
        return self.get(key)
    def __setattr__(self, key, value):
        self[key] = value


@pytest.fixture(params=["graph", "pageindex"])
def engine(request, monkeypatch):
    """Runs each test once per single-engine build."""
    monkeypatch.setenv("RAG_ENGINE", request.param)
    return request.param


@pytest.fixture
def mock_streamlit():
    """Mocks Streamlit session state and chat components."""
    with patch("frontend.app.st") as mock_st:
        session_state = MockSessionState()
        mock_st.session_state = session_state
        mock_st.chat_message.return_value.__enter__ = MagicMock(return_value=mock_st)
        mock_st.chat_message.return_value.__exit__ = MagicMock(return_value=None)
        mock_st.spinner.return_value.__enter__ = MagicMock(return_value=mock_st)
        mock_st.spinner.return_value.__exit__ = MagicMock(return_value=None)
        yield mock_st


class TestChatInterfaceWiring:
    """Tests for chat execution, session state mutation, and backend routing."""

    def test_init_and_clear_session_state(self, mock_streamlit):
        init_session_state()
        assert mock_streamlit.session_state.messages == []

        mock_streamlit.session_state.messages.append({"role": "user", "content": "Hi"})
        assert len(mock_streamlit.session_state.messages) == 1

        clear_chat_history()
        assert mock_streamlit.session_state.messages == []

    def test_execute_query_no_patients_shows_warning(self, engine, mock_streamlit):
        init_session_state()
        execute_query(
            question="What is my diagnosis?",
            mode="Individual",
            selected_patients=[],
        )
        mock_streamlit.warning.assert_called_once()
        assert len(mock_streamlit.session_state.messages) == 0

    @patch("frontend.app.answer_question")
    def test_execute_query_uses_only_the_deployment_engine(self, mock_answer, engine, mock_streamlit):
        init_session_state()
        mock_answer.return_value = {
            "answer": "Diagnosed with IDC Grade 3 [ev_1].",
            "citations": ["ev_1"],
            "backend_used": engine,
        }

        execute_query(
            question="What is my diagnosis?",
            mode="Individual",
            selected_patients=["patient_a"],
        )

        mock_answer.assert_called_once_with(
            question="What is my diagnosis?",
            mode="individual",
            selected_patients=["patient_a"],
            backend=engine,
        )

        messages = mock_streamlit.session_state.messages
        assert len(messages) == 2
        assert messages[0]["role"] == "user"
        assert messages[0]["content"] == "What is my diagnosis?"
        assert messages[1]["role"] == "assistant"
        assert messages[1]["backend_used"] == engine
        assert messages[1]["content"] == "Diagnosed with IDC Grade 3 [ev_1]."
        assert messages[1]["citations"] == ["ev_1"]

    @patch("frontend.app.answer_question")
    def test_temp_report_query_records_in_temp_history(self, mock_answer, engine, mock_streamlit):
        init_session_state()
        mock_answer.return_value = {"answer": "Report answer", "citations": [], "backend_used": engine}

        execute_query(
            question="What is my primary diagnosis?",
            mode="Individual",
            selected_patients=["temp_user_report"],
            messages_key="temp_messages",
        )

        mock_answer.assert_called_once_with(
            question="What is my primary diagnosis?",
            mode="individual",
            selected_patients=["temp_user_report"],
            backend=engine,
        )
        assert mock_streamlit.session_state.messages == []
        assert [m["role"] for m in mock_streamlit.session_state.temp_messages] == ["user", "assistant"]

    @patch("frontend.app.answer_question")
    def test_execute_query_error_handling(self, mock_answer, engine, mock_streamlit):
        init_session_state()
        mock_answer.side_effect = RuntimeError("Database connection timeout")

        execute_query(
            question="What is my diagnosis?",
            mode="Individual",
            selected_patients=["patient_a"],
        )

        mock_streamlit.error.assert_called_once()
        assert "Database connection timeout" in str(mock_streamlit.error.call_args)

    def test_execute_query_without_engine_refuses(self, monkeypatch, mock_streamlit):
        monkeypatch.delenv("RAG_ENGINE", raising=False)
        init_session_state()
        with pytest.raises(RuntimeError, match="RAG_ENGINE"):
            execute_query(
                question="What is my diagnosis?",
                mode="Individual",
                selected_patients=["patient_a"],
            )


class TestUploadSessionIsolation:
    """Each browser session sees persistent patients plus only its own uploaded report."""

    def test_other_sessions_uploads_are_hidden(self, mock_streamlit):
        from frontend.app import get_label_to_id_mapping, resolve_selected_patients, visible_patient_ids
        from core.patients import register_patient, unregister_patient

        register_patient("temp_aaaaaaaaaaaa", "My Report (Mine)", is_temp=True)
        register_patient("temp_bbbbbbbbbbbb", "My Report (Someone Else)", is_temp=True)
        try:
            init_session_state()
            mock_streamlit.session_state.temp_patient_id = "temp_aaaaaaaaaaaa"
            visible = visible_patient_ids()
            assert "temp_aaaaaaaaaaaa" in visible and "patient_a" in visible
            assert "temp_bbbbbbbbbbbb" not in visible
            assert "My Report (Someone Else)" not in get_label_to_id_mapping()
            assert "temp_bbbbbbbbbbbb" not in resolve_selected_patients("Group", [], all_patients_checked=True)
        finally:
            unregister_patient("temp_aaaaaaaaaaaa")
            unregister_patient("temp_bbbbbbbbbbbb")

    @patch("frontend.app.api_client")
    def test_remote_upload_appears_in_this_frontend_and_cleanup_removes_it(self, mock_client, mock_streamlit):
        from frontend.app import end_temp_session, execute_ingest_user_report, visible_patient_ids
        from core.patients import PATIENTS

        mock_client.is_remote_mode.return_value = True
        mock_client.upload_temp_report.return_value = {
            "status": "success",
            "summary": {"patient_id": "temp_cccccccccccc", "display_label": "My Report (Remote)", "elapsed_seconds": 1},
        }
        init_session_state()
        summary = execute_ingest_user_report(pdf_bytes=b"%PDF-1.4", original_filename="remote.pdf")
        mock_streamlit.session_state.temp_patient_id = summary["patient_id"]
        assert PATIENTS["temp_cccccccccccc"] == "My Report (Remote)"
        assert "temp_cccccccccccc" in visible_patient_ids()

        end_temp_session()
        mock_client.cleanup_temp_session.assert_called_once_with("temp_cccccccccccc")
        assert "temp_cccccccccccc" not in PATIENTS
        assert mock_streamlit.session_state.temp_patient_id is None
