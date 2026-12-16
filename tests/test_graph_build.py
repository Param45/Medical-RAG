"""
Tests for Knowledge Graph Construction & Extraction (SRS §6.1, BUILD_GUIDE Task 2.3).
All tests mock the LLM and Neo4j driver.
"""

import json
from pathlib import Path
from unittest.mock import MagicMock, patch
import pytest

from graph_backend.build import (
    extract_triples,
    write_triples_to_neo4j,
    build_graph_for_patient,
)


class TestExtractTriples:
    """Tests for extract_triples LLM response parsing and schema validation."""

    @patch("graph_backend.build.chat")
    def test_extract_triples_valid_json(self, mock_chat):
        mock_chat.return_value = json.dumps([
            {
                "subject_label": "Report",
                "subject_name": "report_0001",
                "relation": "STATES_DIAGNOSIS",
                "object_label": "Diagnosis",
                "object_name": "Invasive Ductal Carcinoma",
                "properties": {},
            },
            {
                "subject_label": "Patient",
                "subject_name": "patient_a",
                "relation": "UNDERWENT",
                "object_label": "Procedure",
                "object_name": "Modified Radical Mastectomy",
                "properties": {"date": "2018-03-20"},
            },
        ])

        report_meta = {
            "patient_id": "patient_a",
            "report_id": "report_0001",
            "report_type": "SURGICAL_NOTE",
            "report_date": "2018-03-20",
        }
        triples = extract_triples("raw chunk text", [], report_meta)

        assert len(triples) == 2
        assert triples[0]["relation"] == "STATES_DIAGNOSIS"
        assert triples[0]["object_name"] == "Invasive Ductal Carcinoma"
        assert triples[1]["relation"] == "UNDERWENT"
        assert triples[1]["object_name"] == "Modified Radical Mastectomy"

    @patch("graph_backend.build.chat")
    def test_extract_triples_code_fences(self, mock_chat):
        mock_chat.return_value = """```json
[
  {
    "subject_label": "Report",
    "subject_name": "report_0002",
    "relation": "ADMINISTERED",
    "object_label": "Medication",
    "object_name": "Paclitaxel",
    "properties": {"dose": "80mg/m2", "cycle": "1"}
  }
]
```"""
        report_meta = {"patient_id": "patient_a", "report_id": "report_0002"}
        triples = extract_triples("raw text", [], report_meta)

        assert len(triples) == 1
        assert triples[0]["relation"] == "ADMINISTERED"
        assert triples[0]["object_name"] == "Paclitaxel"
        assert triples[0]["properties"]["dose"] == "80mg/m2"

    @patch("graph_backend.build.chat")
    def test_extract_triples_empty_or_null(self, mock_chat):
        mock_chat.return_value = "[]"
        triples = extract_triples("random non-medical text", [], {})
        assert triples == []

        mock_chat.return_value = ""
        triples2 = extract_triples("empty response", [], {})
        assert triples2 == []

    @patch("graph_backend.build.chat")
    def test_extract_triples_malformed_json_graceful_recovery(self, mock_chat):
        mock_chat.return_value = "This is not JSON at all: {broken"
        triples = extract_triples("raw text", [], {})
        assert triples == []

    @patch("graph_backend.build.chat")
    def test_extract_triples_filters_invalid_relations(self, mock_chat):
        mock_chat.return_value = json.dumps([
            {
                "subject_label": "Report",
                "relation": "NON_EXISTENT_RELATION",
                "object_name": "Invalid",
            },
            {
                "subject_label": "Report",
                "relation": "STATES_DIAGNOSIS",
                "object_name": "Valid Diagnosis",
            },
        ])
        triples = extract_triples("raw text", [], {})
        assert len(triples) == 1
        assert triples[0]["relation"] == "STATES_DIAGNOSIS"

    @patch("graph_backend.build.chat")
    def test_extract_triples_thought_tags_and_preamble(self, mock_chat):
        mock_chat.return_value = """<thought>Extracting clinical relationships...</thought>
Here are the extracted triples:
[
  {
    "subject_label": "Report",
    "subject_name": "report_0001",
    "relation": "STATES_DIAGNOSIS",
    "object_label": "Diagnosis",
    "object_name": "Invasive Ductal Carcinoma",
    "properties": {}
  }
]"""
        triples = extract_triples("raw chunk text", [], {})
        assert len(triples) == 1
        assert triples[0]["relation"] == "STATES_DIAGNOSIS"
        assert triples[0]["object_name"] == "Invasive Ductal Carcinoma"


class TestWriteTriplesToNeo4j:
    """Tests for write_triples_to_neo4j Cypher generation and execution."""

    def test_write_triples_all_relation_types(self):
        mock_driver = MagicMock()
        mock_session = MagicMock()
        mock_driver.session.return_value.__enter__.return_value = mock_session

        report_meta = {
            "report_id": "report_0001",
            "report_type": "HISTOPATHOLOGY",
            "report_date": "2018-03-20",
        }

        sample_triples = [
            {
                "relation": "STATES_DIAGNOSIS",
                "object_name": "Breast Cancer",
            },
            {
                "relation": "UNDERWENT",
                "object_name": "MRM",
                "properties": {"date": "2018-03-20"},
            },
            {
                "relation": "ADMINISTERED",
                "object_label": "Medication",
                "object_name": "Trastuzumab",
                "properties": {"dose": "6mg/kg", "cycle": "2"},
            },
            {
                "relation": "ADMINISTERED",
                "object_label": "Regimen",
                "object_name": "AC Regimen",
            },
            {
                "relation": "CONTAINS",
                "subject_name": "AC Regimen",
                "object_name": "Doxorubicin",
            },
            {
                "relation": "HAS_RESULT",
                "object_name": "Hemoglobin",
                "properties": {"value": "12.5", "unit": "g/dL", "date": "2018-03-20"},
            },
            {
                "relation": "HAS_STAGING",
                "properties": {"t": "T2", "n": "N1", "m": "M0", "date": "2018-03-20"},
            },
            {
                "relation": "HAS_BIOMARKER",
                "properties": {"marker": "HER2", "value": "3+", "date": "2018-03-20"},
            },
        ]

        written = write_triples_to_neo4j(
            driver=mock_driver,
            patient_id="patient_a",
            report_meta=report_meta,
            triples=sample_triples,
            evidence_id="patient_a__report_0001__page_1__chunk_0",
            confidence=0.95,
        )

        assert written == len(sample_triples)
        # 1 base query (Patient+Report+HAS_REPORT) + 8 triple queries = 9 queries
        assert mock_session.run.call_count == 9

    def test_report_id_is_never_stored_as_an_entity_name(self):
        """A small model copying the subject id into the entity slot must not create 'diagnosis: report_0001'."""
        mock_driver = MagicMock()
        mock_session = MagicMock()
        mock_driver.session.return_value.__enter__.return_value = mock_session

        write_triples_to_neo4j(
            driver=mock_driver,
            patient_id="temp_0123456789ab",
            report_meta={"report_id": "report_0001", "report_type": "LAB", "report_date": ""},
            triples=[
                {"subject_name": "report_0001", "relation": "STATES_DIAGNOSIS", "object_name": "report_0001"},
                {"subject_name": "report_0001", "relation": "STATES_DIAGNOSIS", "object_name": "temp_0123456789ab__report_0001"},
                {"subject_name": "report_0001", "relation": "HAS_BIOMARKER", "properties": {"value": "8/8"}},
            ],
            evidence_id="temp_0123456789ab__report_0001__page_1__chunk_0",
            confidence=0.9,
        )

        # Only the base Patient+Report query runs
        assert mock_session.run.call_count == 1


class TestBuildGraphForPatient:
    """Tests for build_graph_for_patient pipeline execution."""

    @pytest.fixture(autouse=True)
    def _build_machine(self, external_allowed):
        """A persistent patient is built only where the external switch is on (WS8).
        The 3.1 fact check is a paid call: passed through here, tested in test_summaries."""
        with patch("graph_backend.build.verify_triples", side_effect=lambda text, t, meta: (t, [])):
            yield

    @patch("graph_backend.build.extract_triples")
    @patch("graph_backend.build.write_triples_to_neo4j")
    def test_build_graph_for_patient_with_mock_data(self, mock_write, mock_extract, tmp_path):
        reports_dir = tmp_path / "reports"
        reports_dir.mkdir(parents=True, exist_ok=True)
        chunks_file = reports_dir / "patient_a_chunks.json"

        sample_chunks = [
            {
                "evidence_record": {
                    "evidence_id": "patient_a__r1__p1__c0",
                    "patient_id": "patient_a",
                    "report_id": "report_0001",
                    "report_type": "RADIOLOGY",
                    "report_date": "2018-01-01",
                    "raw_text": "sample text",
                    "confidence": 0.99,
                },
                "normalized_entities": [],
            }
        ]
        chunks_file.write_text(json.dumps(sample_chunks), encoding="utf-8")

        mock_extract.return_value = [{"relation": "STATES_DIAGNOSIS", "object_name": "Cancer"}]
        mock_write.return_value = 1

        mock_driver = MagicMock()
        stats = build_graph_for_patient(patient_id="patient_a", driver=mock_driver, data_dir=tmp_path)

        assert stats["patient_id"] == "patient_a"
        assert stats["total_chunks"] == 1
        assert stats["triples_extracted"] == 1
        assert stats["triples_written"] == 1

    @patch("graph_backend.build.extract_triples")
    @patch("graph_backend.build.write_triples_to_neo4j", return_value=1)
    def test_printed_lab_rows_skip_the_llm_and_are_not_doubled(self, mock_write, mock_extract, tmp_path):
        """QUALITY_PLAN 2.2: a parsed lab row is written by code; the page's LLM copy of it is dropped."""
        (tmp_path / "reports").mkdir(parents=True, exist_ok=True)
        ev = {"report_id": "report_0001", "report_date": "2016-12-03", "raw_text": "t", "confidence": 0.9}
        chunks = [
            {"evidence_record": {**ev, "evidence_id": "p__c0"}, "normalized_entities": [], "chunk_type": "page",
             "metadata": {"parsed_lab_tests": ["Hemoglobin"]}},
            {"evidence_record": {**ev, "evidence_id": "p__c1", "result_date": "2016-12-03"}, "normalized_entities": [],
             "chunk_type": "lab_row", "metadata": {"lab": {"test": "Hemoglobin", "value": "11.5", "unit": "g/dl",
                                                          "ref_range": "12.0-15.0"}}},
        ]
        (tmp_path / "reports" / "patient_a_chunks.json").write_text(json.dumps(chunks), encoding="utf-8")
        mock_extract.return_value = [
            {"relation": "HAS_RESULT", "object_name": "Hemoglobin", "properties": {"value": "11.5"}},
            {"relation": "HAS_RESULT", "object_name": "Blood Urea", "properties": {"value": "26"}},
        ]
        build_graph_for_patient("patient_a", driver=MagicMock(), data_dir=tmp_path)

        assert mock_extract.call_count == 1  # the page only
        written = {c.kwargs["evidence_id"]: c.kwargs["triples"] for c in mock_write.call_args_list}
        assert [t["object_name"] for t in written["p__c0"]] == ["Blood Urea"]  # unparsed rows still come from the LLM
        [row] = written["p__c1"]
        assert row["properties"] == {"value": "11.5", "unit": "g/dl", "date": "2016-12-03", "ref_range": "12.0-15.0"}

    @patch("graph_backend.build.extract_triples")
    @patch("graph_backend.build.write_triples_to_neo4j", return_value=1)
    def test_receptors_and_stage_come_from_code(self, mock_write, mock_extract, tmp_path):
        """QUALITY_PLAN 2.3: the LLM's HER2 1+ written as positive is replaced by the coded fact."""
        (tmp_path / "reports").mkdir(parents=True, exist_ok=True)
        text = "Estrogen receptor-positive(8/8)\nProgesterone receptor-negative(0)\nHer 2 neu-negative(1+)\nT2 N1 M0"
        chunks = [{"evidence_record": {"report_id": "report_0001", "report_date": "2016-11-30", "raw_text": text,
                                       "confidence": 0.9, "evidence_id": "p__c0"},
                   "normalized_entities": [], "chunk_type": "page"}]
        (tmp_path / "reports" / "patient_a_chunks.json").write_text(json.dumps(chunks), encoding="utf-8")
        mock_extract.return_value = [
            {"relation": "HAS_BIOMARKER", "object_name": "HER2/neu", "properties": {"marker": "HER2/neu", "value": "positive"}},
            {"relation": "HAS_BIOMARKER", "object_name": "LVEF", "properties": {"marker": "LVEF", "value": "60%"}},
            {"relation": "HAS_STAGING", "object_name": "T2", "properties": {"t": "T2"}},
            {"relation": "STATES_DIAGNOSIS", "object_name": "Carcinoma breast"},
        ]
        build_graph_for_patient("patient_a", driver=MagicMock(), data_dir=tmp_path)

        [triples] = [c.kwargs["triples"] for c in mock_write.call_args_list]
        bio = {t["properties"]["marker"]: t["properties"]["value"] for t in triples if t["relation"] == "HAS_BIOMARKER"}
        assert bio == {"ER": "positive (8/8)", "PR": "negative (0)", "HER2": "negative (1+)", "LVEF": "60%"}
        [stage] = [t["properties"] for t in triples if t["relation"] == "HAS_STAGING"]
        assert stage == {"t": "T2", "n": "N1", "m": "M0", "date": "2016-11-30"}
        assert any(t["relation"] == "STATES_DIAGNOSIS" for t in triples)

    @staticmethod
    def _write_chunks(tmp_path, patient_id):
        (tmp_path / "reports").mkdir(parents=True, exist_ok=True)
        chunks = [{"evidence_record": {"evidence_id": f"{patient_id}__c0", "report_id": "report_0001",
                                       "raw_text": "text", "confidence": 0.9}, "normalized_entities": []}]
        (tmp_path / "reports" / f"{patient_id}_chunks.json").write_text(json.dumps(chunks), encoding="utf-8")

    @patch("graph_backend.build.extract_triples")
    @patch("graph_backend.build.write_triples_to_neo4j", return_value=1)
    def test_cached_triples_replay_without_the_llm(self, mock_write, mock_extract, tmp_path):
        from graph_backend.build import triples_cache_path

        self._write_chunks(tmp_path, "patient_a")
        triples = [{"relation": "STATES_DIAGNOSIS", "object_name": "Cancer"}]
        mock_extract.return_value = triples

        build_graph_for_patient("patient_a", driver=MagicMock(), data_dir=tmp_path)
        assert json.loads(triples_cache_path("patient_a", tmp_path).read_text(encoding="utf-8")) == {
            "patient_a__c0": triples
        }

        mock_extract.reset_mock()
        mock_write.reset_mock()
        stats = build_graph_for_patient("patient_a", driver=MagicMock(), data_dir=tmp_path, from_cache=True)

        mock_extract.assert_not_called()
        assert mock_write.call_args.kwargs["triples"] == triples
        assert stats["triples_written"] == 1

    @patch("graph_backend.build.extract_triples")
    @patch("graph_backend.build.write_triples_to_neo4j", return_value=1)
    def test_a_new_document_extracts_only_its_own_chunks(self, mock_write, mock_extract, tmp_path):
        """ENGINE_API_PLAN phase 2: chunks already in the cache are already in Neo4j; they are
        neither extracted nor written again (LabResult and Staging nodes would duplicate)."""
        from graph_backend.build import triples_cache_path

        pid = "7f3c9a2e-1b4d-4c8e-9a0f-123456789abc"
        mock_extract.return_value = [{"relation": "STATES_DIAGNOSIS", "object_name": "Cancer"}]
        lab = {"test": "HEMOGLOBIN", "value": "11.5", "unit": "gm/dl", "ref_range": "12.0-15.0"}

        def chunks(*ids):
            (tmp_path / "reports").mkdir(parents=True, exist_ok=True)
            rows = [{"evidence_record": {"evidence_id": f"{pid}__{i}", "report_id": "report_0001", "raw_text": "text",
                                         "confidence": 0.9, "report_date": "2016-12-03"},
                     "normalized_entities": [], "chunk_type": "lab_row" if i.endswith("lab") else "page",
                     "metadata": {"lab": lab} if i.endswith("lab") else None} for i in ids]
            (tmp_path / "reports" / f"{pid}_chunks.json").write_text(json.dumps(rows), encoding="utf-8")

        chunks("doc1", "doc1lab")
        build_graph_for_patient(pid, driver=MagicMock(), data_dir=tmp_path, incremental=True)
        assert mock_extract.call_count == 1 and mock_write.call_count == 2

        chunks("doc1", "doc1lab", "doc2")
        mock_extract.reset_mock()
        mock_write.reset_mock()
        stats = build_graph_for_patient(pid, driver=MagicMock(), data_dir=tmp_path, incremental=True)

        assert mock_extract.call_count == 1  # doc2 only
        assert [c.kwargs["evidence_id"] for c in mock_write.call_args_list] == [f"{pid}__doc2"]
        assert stats["chunks_skipped"] == 2
        assert set(json.loads(triples_cache_path(pid, tmp_path).read_text(encoding="utf-8"))) == {
            f"{pid}__doc1", f"{pid}__doc1lab", f"{pid}__doc2"}
