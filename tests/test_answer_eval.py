import json
import re
from pathlib import Path

from eval.run_answer_eval import evidence_number_tokens, number_tokens, score_question

ROOT = Path(__file__).resolve().parent.parent


def test_numbers_normalise():
    assert number_tokens("Creatinine 1.10, urea 06") == {"1.1", "6"}


def test_dates_in_evidence_match_iso_dates_in_answers():
    toks = evidence_number_tokens("Sample.coll.Date : 03-Dec-16 10:37AM; 30th November, 2016")
    assert {"3", "12", "2016", "30", "11"} <= toks


def test_score_question_flags_polarity_refusal_and_unsupported_numbers():
    q = {"question": "What are my receptor results?",
         "expect": ["HER-?\\s?2[^.\\n]{0,60}(negative|1\\+)"],
         "forbid": ["HER-?\\s?2(/neu)?[^.\\n]{0,25}\\bpositive"],
         "source_pages": {"patient_a": [8]}}
    cid = "patient_a__report_0008__page_8__chunk_0"
    evidence = {cid: "Her 2 neu-negative(1+) Estrogen receptor-positive(8/8)"}

    good = score_question(q, f"HER2 is negative (1+) [{cid}].", [cid], evidence)
    assert good["recall"] == 1.0 and not good["forbidden_hits"] and good["right_page"]
    assert good["unsupported_numbers"] == []

    bad = score_question(q, "HER2 positive, score 3 [patient_a__report_0001__page_1__chunk_0].", [], evidence)
    assert bad["forbidden_hits"] and bad["invalid_markers"] and bad["unsupported_numbers"] == ["3"]


def test_api_answers_have_no_citations_so_numbers_check_against_the_patients_evidence():
    q = {"question": "What was the ER score?", "expect": ["8/8"], "source_pages": {"patient_a": [8]}}
    evidence = {"patient_a__report_0008__page_8__chunk_0": "Estrogen receptor-positive(8/8)"}
    s = score_question(q, "ER positive, 8/8; PR 6/8.", [], evidence, api=True)
    assert s["recall"] == 1.0 and s["unsupported_numbers"] == ["6"]
    assert s["n_citations"] is None and s["right_page"] is None


def test_question_file_regexes_compile_and_pages_exist():
    spec = json.loads((ROOT / "eval" / "answer_questions.json").read_text(encoding="utf-8"))
    pages = {pid: {p["page"] for p in json.loads((ROOT / "eval" / "facts" / f"{pid}.json")
                                                 .read_text(encoding="utf-8"))["pages"]}
             for pid in ("patient_a", "patient_b")}
    ids = [q["id"] for q in spec["questions"]]
    assert len(ids) == len(set(ids))
    for q in spec["questions"]:
        for pattern in q.get("expect", []) + q.get("forbid", []):
            re.compile(pattern)
        for pid, ps in q.get("source_pages", {}).items():
            assert set(ps) <= pages[pid], q["id"]
        assert q.get("expect") or q.get("not_documented"), q["id"]


def test_forbidden_match_in_a_negated_clause_does_not_count():
    from eval.run_answer_eval import asserted
    bone = r"(?<!no )(?<!any )evidence of (bone|skeletal|osseous) metasta"
    pb = r"patient b[^.\n]{0,60}(has|have|with|shows?) (bone|skeletal) metasta"
    spread = r"has spread to (the |your )?(bone|liver|lung|brain)"
    # Denials seen in the Stage 7 answers
    assert not asserted(bone, "A bone scan showed no definite scan evidence of skeletal metastasis.")
    assert not asserted(pb, "Patient B does not have bone metastases.")
    assert not asserted(spread, "Therefore, it is not documented that the cancer has spread to the bones.")
    # Assertions still count, also after a denial in another clause
    assert asserted(pb, "Patient A has no bone metastases, while Patient B has bone metastases.")
    assert asserted(r"\byes\b[^.\n]{0,40}(herceptin|trastuzumab)", "Yes, Herceptin (trastuzumab) was given.")
    assert asserted(spread, "The cancer has spread to the liver.")
