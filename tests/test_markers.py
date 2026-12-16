"""QUALITY_PLAN 2.3: receptor status and TNM stage parsed by code, polarity by rule."""

from pipeline.markers import canonical_marker, parse_biomarkers, parse_tnm


def _bio(text):
    return {b["marker"]: b["value"] for b in parse_biomarkers(text)}


def test_written_forms_in_these_records():
    assert _bio("Estrogen receptor-positive(8/8)\nProgesterone receptor-negative(0)\nHer 2 neu-negative(1+)") == \
        {"ER": "positive (8/8)", "PR": "negative (0)", "HER2": "negative (1+)"}
    assert _bio("Estrogen Receptor - Positive (3 ,90%) = 8/8") == {"ER": "positive (3 ,90%)"}  # "- " is not a sign
    assert _bio("IDC/ER+/PR+/Her2+") == {"ER": "positive", "PR": "positive", "HER2": "positive"}
    assert _bio("ER+ (8/8)\nPR-\nHe-2-neu +") == {"ER": "positive", "PR": "negative", "HER2": "positive"}
    assert _bio("ER 8/8 PR 8/8 Herzneu 3+ ki67-12-15%") == \
        {"ER": "positive (8/8)", "PR": "positive (8/8)", "HER2": "positive (3+)", "Ki-67": "12-15%"}
    assert _bio("The ki67 proliferative index is 12-15%") == {"Ki-67": "12-15%"}


def test_scores_decide_polarity():
    assert _bio("ER 2/8 PR 5/8") == {"ER": "negative (2/8)", "PR": "positive (5/8)"}  # Allred 0-2 negative
    assert _bio("PR -8/8") == {"PR": "positive (8/8)"}  # a dash before a score is a separator
    assert _bio("HER2 2+") == {"HER2": "equivocal (2+)"}


def test_no_result_no_fact():
    assert _bio("pleural biopsy for ER, PR , Har 2") == {}  # tests asked for, not results
    assert _bio("PR-78 min, BP 120/80") == {}  # pulse rate
    assert _bio("PR -818") == {}  # an unreadable score is not read as "-"


def test_tnm_with_ocr_slips_and_history_year():
    assert [s["code"] for s in parse_tnm("TNM staging - P ( Tlc NO Mx) within")] == ["pT1cN0Mx"]
    assert [s["code"] for s in parse_tnm("Stage | rT2NIM0")] == ["rT2N1M0"]
    [old] = parse_tnm("Treated as R Breast T3 No Mo. 2004")
    assert (old["code"], old["year"]) == ("T3N0M0", "2004")


def test_canonical_marker_names():
    assert [canonical_marker(n) for n in ("Estrogen receptor (ER)", "PR", "HER2/neu", "Ki-67", "LVEF")] == \
        ["ER", "PR", "HER2", "Ki-67", None]
