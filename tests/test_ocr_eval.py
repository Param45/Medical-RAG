from eval.run_ocr_eval import rates, score


def test_order_free_token_scores():
    ref = "Hb : 11.0 gms/dl | TLC 6,800 /cumm\nDate 12/5/2017"
    cand = "TLC 6800 /cumm\nHb 11.0 gms\nDate 12/5/2O17"  # reordered, 'dl' lost, O for 0 in the year
    s = score(ref, cand)
    r = rates(s)
    # ref tokens: hb 11.0 gms dl tlc 6800 cumm date 12 5 2017 -> 11; candidate misses dl and 2017
    assert (s["ref"], s["hit"]) == (11, 9)
    assert r["number_recall"] == round(4 / 5, 3)
    assert r["word_precision"] == round(9 / s["cand"], 3)
