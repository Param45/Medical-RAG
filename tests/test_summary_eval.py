from eval.run_summary_eval import evaluate


def test_summary_eval_scores_lines_by_their_page_and_facts_by_the_questions_patterns():
    facts = {"pages": [{"page": 3, "diagnoses": [{"name": "Invasive ductal carcinoma", "status": "present"},
                                                 {"name": "Bone metastases", "status": "negated"}]}]}
    questions = {q: {"expect": [], "forbid": []} for q in ("B01", "B02", "B04", "B05", "B06", "B07", "B11", "B03")}
    questions["B01"]["expect"] = ["ductal carcinoma", "metasta"]
    questions["B03"]["forbid"] = ["trastuzumab (was )?given"]
    line = lambda text, page: {"text": text, "evidence_id": f"x__report_0003__page_{page}__chunk_0"}
    summary = {"sections": {
        "diagnosis": [line("Invasive ductal carcinoma.", 3), line("Bone metastases were seen.", 3)],
        "timeline": [line("Invasive ductal carcinoma.", 3), line("Tumour fxed nde bsetdh.", 3)],
        "treatments": [line("Trastuzumab given.", 3), line("No trastuzumab given.", 3)],
    }}

    r = evaluate("patient_b", summary, facts, questions)

    assert r["lines"] == 5  # the line in two sections counts once
    by_text = {l["text"]: l for l in r["per_line"]}
    assert by_text["Invasive ductal carcinoma."]["supported"]
    assert not by_text["Tumour fxed nde bsetdh."]["supported"]
    assert by_text["Bone metastases were seen."]["negated"] == ["Bone metastases"]
    assert r["expected_found"] == "2/2"
    assert r["forbidden"] == ["B03: trastuzumab (was )?given"]
