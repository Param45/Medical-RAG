"""QUALITY_PLAN 1.4 (Hindi pass only when needed) and 1.5 (low-legibility pages)."""

import json
from unittest.mock import patch

from PIL import Image

from pipeline.chunk import chunk_report
from pipeline.ocr import MinerUProvider, needs_hindi_pass
from pipeline.split_reports import ReportSpan
from services.orchestrate import render_facts


def _lines(n, score, weak=0):
    return [("w", score)] * n + [("w", 0.55)] * weak


def test_hindi_pass_gate():
    assert not needs_hindi_pass(0.99, _lines(150, 0.99, weak=3))  # clean printed page
    assert needs_hindi_pass(0.936, _lines(160, 0.95, weak=10))  # A4: English with Hindi lines
    assert needs_hindi_pass(0.97, _lines(150, 0.99, weak=8))  # confident overall, a patch of weak boxes
    assert needs_hindi_pass(0.65, _lines(80, 0.65))  # a Hindi page


def _run(tmp_path, score):
    calls = []

    class FakeEngine:
        def __init__(self, lang, det_limit_side_len):
            self.lang = lang

        def ocr(self, img):
            calls.append(self.lang)
            return [[[[[0, 0], [90, 0], [90, 9], [0, 9]], ("Hemoglobin", score)],
                     [[[96, 1], [120, 1], [120, 9], [96, 9]], ("11.2", score)]]]

    img = tmp_path / "page_1.png"
    Image.new("RGB", (40, 20), "white").save(img)
    with patch("pipeline.ocr.PytorchPaddleOCR", FakeEngine):
        return MinerUProvider().ocr_page(img), calls


def test_confident_english_page_skips_the_hindi_pass(tmp_path):
    res, calls = _run(tmp_path, 0.99)
    assert calls == ["en"] and res.script == "latin" and not res.low_legibility


def test_poorly_read_page_is_flagged_and_its_evidence_marked(tmp_path):
    res, calls = _run(tmp_path, 0.7)
    assert calls == ["en", "hi"] and res.low_legibility and res.to_dict()["low_legibility"] is True

    d = tmp_path / "temp_0123456789ab"
    d.mkdir()
    (d / "page_1.json").write_text(json.dumps(res.to_dict()), encoding="utf-8")
    [page] = chunk_report("temp_0123456789ab", ReportSpan("report_0001", "CLINICIAN_PROGRESS_NOTE", 1, 1, None),
                          ocr_dir=tmp_path)
    assert page.evidence_record.confidence < 0.5  # the red "Low confidence" badge

    facts = [{"text": "Hemoglobin 11.2", "patient_id": "temp_0123456789ab", "evidence_id": "x__chunk_0",
              "confidence": page.evidence_record.confidence},
             {"text": "Platelets 250", "patient_id": "temp_0123456789ab", "evidence_id": "y__chunk_0",
              "confidence": 0.98}]
    block, _ = render_facts(facts)
    first, second = block.split("\n\n")[:2]
    assert "low legibility" in first and "low legibility" not in second
