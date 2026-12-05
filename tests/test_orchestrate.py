"""
Tests for Orchestration Layer & Answer Generation (SRS §8, ENGINE_API_PLAN §6.4).
All retrieval and LLM calls are mocked. A mocked chat() returns a string; streamed, it arrives
one character at a time, which exercises the sentence buffer harder than real tokens do.
"""

from unittest.mock import patch
import pytest

from services.orchestrate import (
    MEDICAL_DISCLAIMER,
    _complete_sentences,
    answer_question,
    extract_and_filter_citations,
    generate_answer,
    stream_answer,
)

EV = "patient_a__report_0001__page_21__chunk_0"
FACTS = [{"patient_id": "patient_a", "evidence_id": EV, "text": "Sample date 03-Dec-16. HEMOGLOBIN 11.5 gm/dl 12.0-15.0"}]


class TestDispatch:
    def test_invalid_backend_raises_value_error(self):
        with pytest.raises(ValueError, match="Invalid backend"):
            answer_question("What is my diagnosis?", "patient_a", backend="sql_db")

    @pytest.mark.parametrize("backend, target", [("graph", "graph_retriever"), ("pageindex", "pageindex_retriever")])
    def test_the_engine_retrieves_for_one_patient(self, backend, target):
        with patch(f"services.orchestrate.{target}.retrieve", return_value=[]) as retrieve:
            res = answer_question("What is my diagnosis?", "patient_a", backend=backend)
        retrieve.assert_called_once_with("What is my diagnosis?", ["patient_a"])
        assert res == {"answer": "Not documented in the available records.", "citations": [], "backend_used": backend}

    def test_the_deployment_engine_is_the_default(self, monkeypatch):
        monkeypatch.setenv("RAG_ENGINE", "pageindex")
        with patch("services.orchestrate.pageindex_retriever.retrieve", return_value=[]) as retrieve:
            assert answer_question("Diagnosis?", "patient_a")["backend_used"] == "pageindex"
        retrieve.assert_called_once()

    @patch("services.orchestrate.chat", return_value="It was paclitaxel 80 mg [E1].")
    def test_a_follow_up_is_retrieved_with_the_previous_question(self, mock_chat):
        history = [{"role": "user", "content": "What chemotherapy was given?"},
                   {"role": "assistant", "content": "Paclitaxel was given."},
                   {"role": "user", "content": "x" * 5000}, {"role": "assistant", "content": "ok"},
                   {"role": "user", "content": "What chemotherapy was given?"}, {"role": "assistant", "content": "Paclitaxel."}]
        facts = [{"patient_id": "patient_a", "evidence_id": EV, "text": "Paclitaxel 80 mg given."}]
        with patch("services.orchestrate.pageindex_retriever.retrieve", return_value=facts) as retrieve:
            res = answer_question("And the dose?", "patient_a", history=history, backend="pageindex")
        assert retrieve.call_args.args[0] == "What chemotherapy was given? And the dose?"
        assert res["answer"] == "It was paclitaxel 80 mg." and res["citations"] == [EV]
        # The prompt carries the last two exchanges, each cut to a length, then the question.
        messages = mock_chat.call_args.kwargs["messages"]
        assert [m["role"] for m in messages] == ["user", "assistant", "user", "assistant", "user"]
        assert len(messages[0]["content"]) == 600 and "And the dose?" in messages[-1]["content"]
        assert "8. Earlier turns" in mock_chat.call_args.kwargs["system"]  # the history rule, only with history


class TestCitations:
    def test_extract_and_filter_citations_strips_hallucinations(self):
        valid = {"patient_a__report_0001__page_1__chunk_0", "patient_a__report_0002__page_2__chunk_0"}
        raw = ("The patient was diagnosed with metastatic breast cancer [patient_a__report_0001__page_1__chunk_0]. "
               "She also had high blood pressure [hallucinated__citation_9999]. "
               "Her hemoglobin was 9.9 [patient_a__report_0002__page_2__chunk_0].")
        cleaned, cites = extract_and_filter_citations(raw, valid)
        assert cites == ["patient_a__report_0001__page_1__chunk_0", "patient_a__report_0002__page_2__chunk_0"]
        assert "hallucinated" not in cleaned

    def test_empty_facts_returns_not_documented(self):
        assert generate_answer("What is my diagnosis?", facts=[]) == ("Not documented in the available records.", [])

    @patch("services.orchestrate.chat")
    def test_one_view_and_no_citations_in_the_text(self, mock_chat):
        mock_chat.return_value = "Invasive ductal carcinoma, grade 3 [E1]. Hb 11.5 [E1] [low]."
        facts = FACTS + [{"patient_id": "patient_a", "evidence_id": "patient_a__report_0002__page_2__chunk_0",
                          "text": "Histopathology: IDC grade 3."}]
        sentences = list(stream_answer("What is the diagnosis?", facts))
        assert [s["text"] for s in sentences] == ["Invasive ductal carcinoma, grade 3.", "Hb 11.5 [low]."]
        assert sentences[0]["citations"] == [EV]
        system = mock_chat.call_args.kwargs["system"]
        # Phase 7: the plain-language style; "clinical staff, be concise" made the 7B refuse (ENGINE_API_PLAN §7.7)
        assert "The reader is the patient" in system and "clinical staff" not in system and "PER PATIENT" not in system
        assert "Earlier turns" not in system  # no history, no history rule
        assert mock_chat.call_args.kwargs["stream"] is True


class TestSentenceChecks:
    """QUALITY_PLAN 5.4 per sentence: a sentence whose numbers are not in its evidence is dropped."""

    def test_a_sentence_ends_only_once_the_next_one_starts(self):
        assert _complete_sentences("Hb was 11.5. [E1] It fell [E2]. Then") == (["Hb was 11.5. [E1]", "It fell [E2]."], "Then")
        assert _complete_sentences("Hb was 11.5. ") == ([], "Hb was 11.5. ")  # a citation may follow
        assert _complete_sentences("- Hb 11.5 [E1]\n- ") == (["- Hb 11.5 [E1]"], "- ")

    @patch("services.orchestrate.chat")
    def test_wrong_number_is_dropped_and_the_rest_is_sent(self, mock_chat):
        mock_chat.return_value = "Hb was 12.5 on 2016-12-03 [E1]. It was below the normal range [E1]. Hb was 11.5 [E1]."
        assert [s["text"] for s in stream_answer("What was my hemoglobin?", FACTS)] == [
            "It was below the normal range.", "Hb was 11.5."]
        assert mock_chat.call_count == 1  # no retry: text already sent cannot be taken back

    @patch("services.orchestrate.chat")
    def test_when_every_sentence_fails_the_evidence_is_quoted(self, mock_chat):
        mock_chat.return_value = "Hb was 12.5 [E1]."
        ans, cites = generate_answer("What was my hemoglobin?", FACTS)
        assert ans.startswith("The records state:") and "11.5" in ans and cites == [EV]
        assert EV not in ans

        # A page that does not mention what was asked is not quoted as an answer.
        mock_chat.return_value = "BRCA was 12.5 [E1]."
        assert generate_answer("What is my BRCA status?", FACTS) == ("Not documented in the available records.", [])

    @patch("services.orchestrate.chat")
    def test_long_citation_list_is_not_read_as_numbers(self, mock_chat):
        facts = [{"patient_id": "patient_b", "evidence_id": f"patient_b__report_00{i:02d}__page_{i}__chunk_0",
                  "text": f"page {i} text"} for i in range(1, 16)]
        labels = ", ".join(f"E{i}" for i in range(1, 16))
        mock_chat.return_value = f"Not documented in the available records [{labels}]."
        ans, cites = generate_answer("What is my BRCA status?", facts)
        assert ans == "Not documented in the available records." and len(cites) == 15

    @patch("services.orchestrate.chat")
    def test_invented_ids_are_removed_and_advice_gets_the_disclaimer(self, mock_chat):
        mock_chat.return_value = "Hb is 11.5 [E1] [patient_a__report_0009__page_9__chunk_0]."
        sentences = list(stream_answer("Should I worry about my hemoglobin?", FACTS))
        assert sentences[0] == {"text": "Hb is 11.5.", "citations": [EV]}
        assert sentences[-1] == {"text": MEDICAL_DISCLAIMER, "citations": []}


class TestTemplateAnswers:
    """QUALITY_PLAN 5.3: biomarker/staging/cycle facts are stated by code, sent at once, no model call."""
    FACTS = [
        {"patient_id": "patient_a", "evidence_id": "patient_a__report_0008__page_8__chunk_0",
         "text": "HER2/neu: recorded as Negative (1+) (2017-01-12). Value(s) quoted exactly as documented.",
         "template": True},
        {"patient_id": "patient_a", "evidence_id": "patient_a__report_0003__page_3__chunk_0",
         "text": "page text", "retrieval": "bm25"},
    ]

    @patch("services.orchestrate.chat")
    def test_template_facts_are_code_only(self, mock_chat):
        ans, cites = generate_answer("HER2 status?", self.FACTS)
        mock_chat.assert_not_called()
        assert ans == "- HER2/neu: recorded as Negative (1+) (2017-01-12)."
        assert cites == ["patient_a__report_0008__page_8__chunk_0"]

    @patch("services.orchestrate.chat")
    def test_a_non_template_fact_uses_the_normal_path(self, mock_chat):
        mock_chat.return_value = "Not documented in the available records."
        generate_answer("HER2 status?", self.FACTS + [{"patient_id": "patient_a", "evidence_id": "x__y", "text": "y"}])
        assert "RETRIEVED EVIDENCE" in mock_chat.call_args.kwargs["messages"][-1]["content"]
