"""QUALITY_PLAN 5.3, second part: lab-value and trend answers stated by code, cited per result."""

from unittest.mock import patch

from pipeline.labs import lab_answer_facts, question_date
from services.orchestrate import generate_answer


def _pt(test, value, date, ev, flag="", ref="", unit="mg/dl"):
    return {"test": test, "value": value, "unit": unit, "ref_range": ref, "flag": flag,
            "date": date, "evidence_id": ev, "confidence": 0.95}


POINTS = [
    _pt("Blood Urea", "26.22", "2016-12-03", "a__p20__chunk_2", "normal", "13-40"),
    _pt("Serum Creatinine", "1.10", "2016-12-03", "a__p20__chunk_1", "normal", "0.6-1.20"),
    _pt("Serum Creatinine", "0.9", "2017-03-01", "a__p30__chunk_0"),
    _pt("Platelet Count", "522", "2016-12-03", "a__p21__chunk_9", "high", "150-450", "X 1000 / micL"),
    _pt("Hemoglobin", "8.6", "2016-11-30", "a__p2__chunk_0", "low"),
    _pt("Hemoglobin", "11.5", "2016-12-03", "a__p21__chunk_1", "low", "12.0-15.0", "gm/dl"),
    _pt("Hemoglobin", "12.7", "2017-01-10", "a__p7__chunk_0", "normal"),
]


def test_question_dates():
    assert question_date("What was my hemoglobin on 3 December 2016?") == "2016-12-03"
    assert question_date("Was my platelet count normal in the December 2016 blood test?") == "2016-12"
    assert question_date("How has my hemoglobin changed over time?") is None


def test_two_tests_on_one_day_each_cited_to_its_own_result():
    facts = lab_answer_facts("patient_a", "What were my blood urea and creatinine levels on 3 December 2016?",
                             POINTS, trend=True)  # a dated question is never a trend
    assert [(f["text"], f["evidence_id"]) for f in facts] == [
        ("Blood Urea: 26.22 mg/dl (reference 13-40) [normal] on 2016-12-03", "a__p20__chunk_2"),
        ("Serum Creatinine: 1.10 mg/dl (reference 0.6-1.20) [normal] on 2016-12-03", "a__p20__chunk_1"),
    ]
    assert all(f["template"] for f in facts)


def test_flag_comes_with_its_printed_range():
    [fact] = lab_answer_facts("patient_a", "Was my platelet count normal in the December 2016 blood test?",
                              POINTS, trend=True)
    assert fact["text"] == "Platelet Count: 522 X 1000 / micL (reference 150-450) [high] on 2016-12-03"


def test_trend_lists_every_dated_result_and_a_number_free_direction():
    facts = lab_answer_facts("patient_a", "How has my hemoglobin changed?", POINTS, trend=True)
    assert [f["evidence_id"] for f in facts] == ["a__p2__chunk_0", "a__p21__chunk_1", "a__p7__chunk_0", "a__p7__chunk_0"]
    assert facts[-1]["text"].startswith("Hemoglobin over time: improving")
    assert not any(c.isdigit() for c in facts[-1]["text"])


def test_left_to_normal_retrieval_when_the_template_cannot_answer():
    assert lab_answer_facts("patient_a", "Are there any improvements in my health?", POINTS, True) is None
    assert lab_answer_facts("patient_a", "What was my creatinine on 5 May 2018?", POINTS, False) is None
    # Printed rows only (no graph): the flowsheet values are page text, so only a dated question is templated.
    assert lab_answer_facts("patient_a", "How has my hemoglobin changed?", POINTS, True, complete=False) is None
    assert lab_answer_facts("patient_a", "My hemoglobin on 3 December 2016?", POINTS, False, complete=False)


def test_answer_states_the_values_by_code():
    facts = lab_answer_facts("patient_a", "What was my hemoglobin on 3 December 2016?", POINTS, False)
    with patch("services.orchestrate._ask", return_value="Your hemoglobin was a little below the usual range."):
        answer, cited = generate_answer("What was my hemoglobin on 3 December 2016?", facts)
    assert answer.startswith("- Hemoglobin: 11.5 gm/dl (reference 12.0-15.0) [low] on 2016-12-03 [a__p21__chunk_1]")
    assert cited == ["a__p21__chunk_1"]


def test_pageindex_without_a_graph_reads_the_parsed_lab_rows():
    from pageindex_backend.build import build_structured_facts
    from pageindex_backend.retrieve import resolve_structured_query

    lab = {"test": "Platelet Count", "raw_test": "PLATELET COUNT", "value": "522", "unit": "X 1000 / micL",
           "ref_range": "150-450", "flag": "high"}
    chunks = [{"chunk_type": "lab_row", "metadata": {"lab": lab},
               "evidence_record": {"evidence_id": "a__p21__chunk_9", "report_date": "2016-12-03",
                                   "result_date": "2016-12-03", "raw_text": "PLATELET COUNT: 522"}}]
    with patch("pageindex_backend.build.neo4j_enabled", return_value=False):
        sf = build_structured_facts("patient_a", chunks)
    [fact] = resolve_structured_query("Was my platelet count normal in December 2016?", "patient_a", sf)
    assert fact["template"] and fact["evidence_id"] == "a__p21__chunk_9" and "[high]" in fact["text"]
    # A trend from printed rows alone would miss the flowsheets: left to page retrieval.
    assert resolve_structured_query("What is my platelet trend?", "patient_a", sf) is None


def test_graph_answers_a_dated_question_once_from_that_day():
    from unittest.mock import MagicMock

    from graph_backend import retrieve as graph

    rows = [{"test_name": "Hemoglobin", "value": "8.6", "unit": "", "ref_range": None, "abnormal_flag": "low",
             "date": "2016-11-30", "evidence_id": "a__p2__chunk_0", "confidence": 0.9},
            {"test_name": "HB", "value": "11.5", "unit": "gm/dl", "ref_range": "12.0-15.0", "abnormal_flag": "low",
             "date": "2016-12-03", "evidence_id": "a__p21__chunk_13", "confidence": 0.9}]
    driver = MagicMock()
    driver.session.return_value.__enter__.return_value.run.return_value = rows
    q = "What was my hemoglobin on 3 December 2016?"
    assert set(graph.classify_intents(q)) >= {"specific_lab_value", "lab_trend"}
    facts = graph.retrieve(q, ["patient_a"], driver=driver)
    core = [f["text"] for f in facts if f.get("retrieval") != "bm25"]  # 4.2 adds source passages beside it
    assert core == ["Hemoglobin: 11.5 gm/dl (reference 12.0-15.0) [low] on 2016-12-03"]
