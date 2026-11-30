"""
Tests for Orchestration Layer & Answer Generation (SRS §8, BUILD_GUIDE Task 4.1).
All retrieval and LLM calls are mocked.
"""

from unittest.mock import MagicMock, patch
import pytest

from services.orchestrate import (
    MEDICAL_DISCLAIMER,
    answer_question,
    extract_and_filter_citations,
    generate_answer,
)


class TestValidationAndDispatch:
    """Tests for parameter validation and backend routing (SRS §8.1)."""

    def test_invalid_mode_raises_value_error(self):
        with pytest.raises(ValueError, match="Invalid mode"):
            answer_question(
                question="What is my diagnosis?",
                mode="super_admin",
                selected_patients=["patient_a"],
                backend="graph",
            )

    def test_invalid_backend_raises_value_error(self):
        with pytest.raises(ValueError, match="Invalid backend"):
            answer_question(
                question="What is my diagnosis?",
                mode="individual",
                selected_patients=["patient_a"],
                backend="sql_db",
            )

    @patch("services.orchestrate.graph_retriever.retrieve")
    @patch("services.orchestrate.generate_answer")
    def test_dispatch_to_graph_backend(self, mock_generate, mock_retrieve):
        mock_retrieve.return_value = [{"text": "Fact 1", "patient_id": "patient_a", "evidence_id": "ev_1"}]
        mock_generate.return_value = ("Answer from graph [ev_1]", ["ev_1"])

        res = answer_question(
            question="What is my diagnosis?",
            mode="individual",
            selected_patients=["patient_a"],
            backend="graph",
        )

        mock_retrieve.assert_called_once_with("What is my diagnosis?", ["patient_a"])
        assert res["backend_used"] == "graph"
        assert res["answer"] == "Answer from graph [ev_1]"
        assert res["citations"] == ["ev_1"]

    @patch("services.orchestrate.pageindex_retriever.retrieve")
    @patch("services.orchestrate.generate_answer")
    def test_dispatch_to_pageindex_backend(self, mock_generate, mock_retrieve):
        mock_retrieve.return_value = [{"text": "Fact 2", "patient_id": "patient_b", "evidence_id": "ev_2"}]
        mock_generate.return_value = ("Answer from pageindex [ev_2]", ["ev_2"])

        res = answer_question(
            question="What medications were given?",
            mode="individual",
            selected_patients=["patient_b"],
            backend="pageindex",
        )

        mock_retrieve.assert_called_once_with("What medications were given?", ["patient_b"])
        assert res["backend_used"] == "pageindex"
        assert res["answer"] == "Answer from pageindex [ev_2]"
        assert res["citations"] == ["ev_2"]

    def test_empty_selected_patients_returns_clean_response(self):
        res = answer_question(
            question="Any questions?",
            mode="individual",
            selected_patients=[],
            backend="graph",
        )
        assert res["citations"] == []
        assert "No patient selected" in res["answer"]


class TestGroundingAndAnswerGeneration:
    """Tests for citation filtering and prompt construction (SRS §8.2)."""

    def test_empty_facts_returns_not_documented(self):
        ans, cites = generate_answer("What is my diagnosis?", facts=[], mode="individual")
        assert "Not documented" in ans
        assert cites == []

    def test_extract_and_filter_citations_strips_hallucinations(self):
        valid_evidence = {
            "patient_a__report_0001__page_1__chunk_0",
            "patient_a__report_0002__page_2__chunk_0",
        }
        raw_llm_text = (
            "The patient was diagnosed with metastatic breast cancer [patient_a__report_0001__page_1__chunk_0]. "
            "She also had high blood pressure [hallucinated_citation_9999]. "
            "Her hemoglobin was 9.9 [patient_a__report_0002__page_2__chunk_0]."
        )

        cleaned, valid_cites = extract_and_filter_citations(raw_llm_text, valid_evidence)
        assert len(valid_cites) == 2
        assert "patient_a__report_0001__page_1__chunk_0" in valid_cites
        assert "patient_a__report_0002__page_2__chunk_0" in valid_cites
        assert "hallucinated_citation_9999" not in valid_cites

    @patch("services.orchestrate.chat")
    def test_generate_answer_individual_mode(self, mock_chat):
        mock_chat.return_value = (
            "Patient was diagnosed with invasive ductal carcinoma [patient_a__report_0001__page_1__chunk_0]."
        )
        facts = [
            {
                "text": "Histopathology confirms IDC Grade 3.",
                "patient_id": "patient_a",
                "evidence_id": "patient_a__report_0001__page_1__chunk_0",
            }
        ]

        ans, cites = generate_answer("What is my cancer diagnosis?", facts, mode="individual")
        assert "invasive ductal carcinoma" in ans
        assert cites == ["patient_a__report_0001__page_1__chunk_0"]

    @patch("services.orchestrate.chat")
    def test_generate_answer_group_mode_multi_patient_prompt(self, mock_chat):
        mock_chat.return_value = (
            "Patient A had ER+ disease [ev_a]. Patient B had HER2+ disease [ev_b]."
        )
        facts = [
            {"text": "Patient A findings", "patient_id": "patient_a", "evidence_id": "ev_a"},
            {"text": "Patient B findings", "patient_id": "patient_b", "evidence_id": "ev_b"},
        ]

        ans, cites = generate_answer("Compare patients", facts, mode="group")
        # Ensure system prompt instructed per-patient structuring
        args, kwargs = mock_chat.call_args
        system_arg = kwargs.get("system", "")
        assert "PER PATIENT" in system_arg
        assert cites == ["ev_a", "ev_b"]


class TestAnswerChecks:
    """QUALITY_PLAN 5.4: numbers are checked against the evidence each sentence cites."""
    FACTS = [{"patient_id": "patient_a", "evidence_id": "patient_a__report_0001__page_21__chunk_0",
              "text": "Sample date 03-Dec-16. HEMOGLOBIN 11.5 gm/dl 12.0-15.0"}]
    EV = FACTS[0]["evidence_id"]

    @patch("services.orchestrate.chat")
    def test_wrong_number_is_retried_with_the_error_pointed_out(self, mock_chat):
        mock_chat.side_effect = ["Hb was 12.5 on 2016-12-03 [E1].", "Hb was 11.5 on 2016-12-03 [E1]."]
        ans, cites = generate_answer("What was my hemoglobin?", self.FACTS)
        assert ans == f"Hb was 11.5 on 2016-12-03 [{self.EV}]." and cites == [self.EV]
        feedback = mock_chat.call_args.kwargs["messages"][-1]["content"]
        assert "12.5" in feedback and "[E1]" in feedback

    @patch("services.orchestrate.chat")
    def test_number_still_wrong_after_retry_is_dropped_or_quoted(self, mock_chat):
        mock_chat.side_effect = ["Hb was 12.5 [E1]. It is below the normal range [E1].", "Hb was 12.5 [E1]. It is below the normal range [E1]."]
        ans, _ = generate_answer("What was my hemoglobin?", self.FACTS)
        assert "12.5" not in ans and "below the normal range" in ans

        mock_chat.side_effect = ["Hb was 12.5 [E1].", "Hb was 13 [E1]."]
        ans, cites = generate_answer("What was my hemoglobin?", self.FACTS)
        assert ans.startswith("The records state:") and "11.5" in ans and cites == [self.EV]

        # A page that does not mention what was asked is not quoted as an answer.
        mock_chat.side_effect = ["BRCA was 12.5 [E1].", "BRCA was 13 [E1]."]
        ans, cites = generate_answer("What is my BRCA status?", self.FACTS)
        assert ans == "Not documented in the available records." and cites == []

        # Dropping the cited sentence must not leave an uncited claim standing alone.
        mock_chat.side_effect = ["Your hemoglobin is low. It was 12.5 [E1].", "Your hemoglobin is low. It was 13 [E1]."]
        ans, cites = generate_answer("What was my hemoglobin?", self.FACTS)
        assert ans.startswith("The records state:") and cites == [self.EV]

    @patch("services.orchestrate.chat")
    def test_long_citation_list_is_not_read_as_numbers(self, mock_chat):
        # 15 full ids in one bracket run past 600 chars; their digits are not claims.
        facts = [{"patient_id": "patient_b", "evidence_id": f"patient_b__report_00{i:02d}__page_{i}__chunk_0",
                  "text": f"page {i} text"} for i in range(1, 16)]
        labels = ", ".join(f"E{i}" for i in range(1, 16))
        mock_chat.return_value = f"Not documented in the available records [{labels}]."
        ans, cites = generate_answer("What is my BRCA status?", facts)
        assert ans.startswith("Not documented in the available records") and len(cites) == 15
        assert mock_chat.call_count == 1

    @patch("services.orchestrate.chat")
    def test_invented_ids_are_removed_and_advice_gets_the_disclaimer(self, mock_chat):
        mock_chat.return_value = "Hb is 11.5 [E1] [patient_a__report_0009__page_9__chunk_0]."
        ans, cites = generate_answer("Should I worry about my hemoglobin?", self.FACTS)
        assert "report_0009" not in ans and cites == [self.EV]
        assert ans.endswith(MEDICAL_DISCLAIMER) and mock_chat.call_count == 1


class TestTemplateAnswers:
    """QUALITY_PLAN 5.3: biomarker/staging/cycle facts are stated by code, not paraphrased."""
    FACTS = [
        {"patient_id": "patient_a", "evidence_id": "patient_a__report_0008__page_8__chunk_0",
         "text": "HER2/neu: recorded as Negative (1+) (2017-01-12). Value(s) quoted exactly as documented.",
         "template": True},
        {"patient_id": "patient_a", "evidence_id": "patient_a__report_0003__page_3__chunk_0",
         "text": "page text", "retrieval": "bm25"},
    ]

    @patch("services.orchestrate.chat")
    def test_staff_view_is_code_only(self, mock_chat):
        ans, cites = generate_answer("HER2 status?", self.FACTS, mode="group")
        mock_chat.assert_not_called()
        assert "Negative (1+) (2017-01-12)" in ans and "quoted exactly" not in ans
        assert cites == ["patient_a__report_0008__page_8__chunk_0"]

    @patch("services.orchestrate.chat")
    def test_patient_explanation_is_kept_only_without_new_numbers(self, mock_chat):
        mock_chat.return_value = "HER2 negative means a protein is not over-produced."
        ans, _ = generate_answer("What is my HER2 status?", self.FACTS)
        assert ans.endswith("not over-produced.")
        mock_chat.return_value = "Your HER2 score is 3, which is high."
        ans, _ = generate_answer("What is my HER2 status?", self.FACTS)
        assert "score is 3" not in ans and "Negative (1+)" in ans

    @patch("services.orchestrate.chat")
    def test_a_non_template_fact_uses_the_normal_path(self, mock_chat):
        mock_chat.return_value = "Not documented in the available records."
        generate_answer("HER2 status?", self.FACTS + [{"patient_id": "patient_a", "evidence_id": "x", "text": "y"}])
        assert "RETRIEVED EVIDENCE" in mock_chat.call_args.kwargs["messages"][0]["content"]
