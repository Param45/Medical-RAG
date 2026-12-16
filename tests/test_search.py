from core.search import BM25, question_tokens, tokenize


def test_tokens_meet_across_word_forms_and_ocr_spacing():
    assert tokenize("Metastases metastatic") == ["metast", "metast"]
    assert "her2" in tokenize("Her\n2 neu negative")


def test_bm25_ranks_the_page_holding_the_answer_first():
    pages = ["CBC: Haemoglobin 11.5 platelets 522", "Bone scan: metastases in spine", "Discharge summary"]
    scores = BM25(pages).scores(question_tokens("Has my cancer spread?"))
    assert scores.index(max(scores)) == 1 and scores[2] == 0


def test_long_page_keeps_the_lines_that_answer_the_question():
    from core.search import select_passage
    page = "\n".join(["HAEMATOLOGY REPORT", "Date: 03-Dec-16"] + [f"filler line {i}" for i in range(200)]
                     + ["PLATELET", "COUNT", "522", "X 1000"])
    out = select_passage(page, "What was my platelet count?", 300)
    assert "522" in out and "HAEMATOLOGY" in out and len(out) <= 300


def test_evidence_is_ranked_unless_the_question_is_about_change_over_time():
    from services.orchestrate import render_facts
    facts = [{"patient_id": "patient_a", "evidence_id": f"e{i}", "text": t}
             for i, t in enumerate(["Discharge summary", "Bone scan: metastases in spine"])]
    block, labels = render_facts(facts, question="Has my cancer spread?")
    assert labels["E1"] == "e1"
    _, labels = render_facts(facts, question="How has my disease progressed over time?")
    assert labels["E1"] == "e0"


def test_graph_facts_carry_their_source_lines(monkeypatch):
    import core.search as search
    from types import SimpleNamespace
    rec = SimpleNamespace(evidence_id="ev1", raw_text="IHC REPORT\nEstrogen receptor positive (8/8)\nHER2 negative (1+)")
    monkeypatch.setattr(search, "_patient_index", lambda pid, d: ([rec], None))
    facts = [{"patient_id": "patient_a", "evidence_id": "ev1", "text": "Biomarker ER: positive"},
             {"patient_id": "patient_a", "evidence_id": "ev1", "text": "page text", "retrieval": "bm25"}]
    out = search.attach_source_text(facts)
    assert "8/8" in out[0]["text"] and out[1]["text"] == "page text"
