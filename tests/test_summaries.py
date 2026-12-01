"""QUALITY_PLAN 3.1 (fact check) and 3.2 (patient summaries), with the model mocked."""

import json
from unittest.mock import patch

from pipeline import summaries
from pipeline.summaries import build_patient_summary, checked_lines, checked_summary, save_patient_summary, summary_facts

PAGE = "HISTOPATHOLOGY 12/03/2018\nER: Positive (8/8). HER2: Negative (1+). No ascites."


def _chunk(ev, text, date="2018-03-12"):
    return {"chunk_type": "page", "evidence_record": {"evidence_id": ev, "raw_text": text, "report_date": date,
                                                      "report_type": "PATHOLOGY"}}


def test_lines_are_kept_only_when_their_page_holds_their_numbers():
    evidence = {"a__p1": PAGE}
    kept, rejected = checked_lines([
        {"date": "12/03/2018", "text": "ER positive (8/8)", "evidence_id": "a__p1"},
        {"date": "", "text": "ER positive (7/8)", "evidence_id": "a__p1"},
        {"date": "", "text": "HER2 negative", "evidence_id": None},
    ], evidence)
    assert [k["text"] for k in kept] == ["ER positive (8/8)"]
    assert [r["why"] for r in rejected] == ["numbers not on the page", "unknown source"]


def test_local_summary_loses_the_sentence_with_an_invented_number():
    s = checked_summary("ER is positive (8/8). Hemoglobin was 9.1 g/dl. No ascites.", PAGE)
    assert s == "ER is positive (8/8). No ascites."


def test_patient_summary_maps_page_labels_and_checks_each_line(tmp_path):
    chunks = [_chunk("a__p1", PAGE), {"chunk_type": "lab_row", "evidence_record": {"evidence_id": "a__p1__row"}}]
    reply = json.dumps({"diagnosis": [{"date": "12/03/2018", "text": "HER2 negative (1+)", "source": "P1"},
                                      {"date": "", "text": "Ascites", "source": "P2"}],
                        "treatments": [], "timeline": []})
    with patch("core.external.external_apis_allowed", return_value=True), \
         patch("core.llm_client.chat", return_value=reply) as chat:
        out = build_patient_summary("patient_a", chunks)
    assert "[P1] PATHOLOGY, record date 2018-03-12" in chat.call_args.kwargs["messages"][0]["content"]
    assert out["sections"]["diagnosis"] == [{"date": "12/03/2018", "text": "HER2 negative (1+)", "evidence_id": "a__p1"}]
    assert out["rejected"][0]["why"] == "unknown source"

    save_patient_summary(out, tmp_path)
    [fact] = summary_facts("patient_a", "What are my receptor results?", tmp_path)
    assert fact == {"text": "Record summary (diagnosis): 12/03/2018: HER2 negative (1+)", "patient_id": "patient_a",
                    "evidence_id": "a__p1", "confidence": 1.0, "retrieval": "summary"}
    assert summary_facts("patient_a", "What was my hemoglobin on 3 December 2016?", tmp_path) == []
    assert summary_facts("temp_00000000000a", "What is my diagnosis?", tmp_path) == []


def test_summary_lines_do_not_stop_a_template_answer():
    from services.orchestrate import generate_answer
    facts = [{"text": "Hemoglobin: 11.5 gm/dl on 2016-12-03", "evidence_id": "a__p21", "patient_id": "patient_a",
              "template": True},
             {"text": "Record summary (timeline): anaemia", "evidence_id": "a__p2", "patient_id": "patient_a",
              "retrieval": "summary"}]
    with patch("services.orchestrate._ask", return_value="Slightly low."):
        answer, cited = generate_answer("How has my hemoglobin changed over time?", facts)
    assert answer.startswith("- Hemoglobin: 11.5 gm/dl on 2016-12-03 [a__p21]") and cited == ["a__p21"]


def test_fact_check_drops_corrects_and_keeps():
    from graph_backend.build import verify_triples
    triples = [
        {"relation": "STATES_DIAGNOSIS", "object_label": "Diagnosis", "object_name": "Ascites", "properties": {}},
        {"relation": "HAS_BIOMARKER", "object_label": "Biomarker", "object_name": "ER", "properties": {"value": "1+"}},
        {"relation": "HAS_BIOMARKER", "object_label": "Biomarker", "object_name": "HER2", "properties": {"value": "2+"}},
        {"relation": "HAS_BIOMARKER", "object_label": "Biomarker", "object_name": "ER", "properties": {"value": "8/8"}},
        {"relation": "HAS_BIOMARKER", "object_label": "Biomarker", "object_name": "PR", "properties": {"value": "8/8"}},
    ]
    # HER2 "2+" is not on the page: code drops it before the call, so the call sees 4 facts.
    reply = json.dumps({"checks": [{"fact": 1, "verdict": "drop", "reason": "negated"},
                                   {"fact": 2, "verdict": "fix", "value": "8/8"},
                                   {"fact": 4, "verdict": "fix", "value": "5/8"}]})
    with patch("graph_backend.build.chat", return_value=reply) as chat:
        kept, audit = verify_triples(PAGE, triples, {"report_date": "2018-03-12", "report_id": "r1"})
    assert "2+" not in chat.call_args.kwargs["messages"][0]["content"]
    assert [(t["object_name"], t["properties"]["value"]) for t in kept] == [("ER", "8/8"), ("ER", "8/8")]
    assert [(a["triple"]["object_name"], a["verdict"]) for a in audit] == [
        ("HER2", "drop"), ("Ascites", "drop"), ("ER", "fix"), ("PR", "drop")]  # PR's "5/8" is not on the page


def test_failed_fact_check_keeps_the_extraction():
    from graph_backend.build import verify_triples
    t = [{"relation": "STATES_DIAGNOSIS", "object_label": "Diagnosis", "object_name": "Breast Cancer", "properties": {}}]
    with patch("graph_backend.build.chat", side_effect=RuntimeError("timeout")):
        assert verify_triples(PAGE, t, {}) == (t, [])


def test_summary_file_lives_beside_the_triples():
    assert summaries.summary_path("patient_a").parts[-2:] == ("graph", "patient_a_summary.json")
