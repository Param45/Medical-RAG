"""QUALITY_PLAN 1.2: local OCR word boxes rebuilt into lines and `a | b` table rows."""

from pipeline.labs import parse_lab_rows
from pipeline.ocr import rows_from_boxes


def _box(x0, x1, y0, y1, text):
    return [[[x0, y0], [x1, y0], [x1, y1], [x0, y1]], (text, 0.99)]


# Boxes from A20 at 2,048 px, shuffled as the detector may return them.
ITEMS = [
    _box(803, 873, 865, 889, "1.10"),
    _box(107, 204, 911, 937, "Serum"),
    _box(40, 171, 858, 892, "SERUM"),
    _box(1452, 1587, 862, 888, "0.6-1.20"),
    _box(181, 399, 859, 889, "CREATININE"),
    _box(1183, 1289, 862, 893, "mg/dl"),
    _box(212, 251, 909, 941, "by"),
    _box(259, 412, 911, 941, "enzymatic"),
]


def test_boxes_become_rows_and_lines():
    assert rows_from_boxes(ITEMS) == "SERUM CREATININE | 1.10 | mg/dl | 0.6-1.20\nSerum by enzymatic"


def test_rebuilt_row_feeds_the_lab_parser():
    [row] = parse_lab_rows(rows_from_boxes(ITEMS))
    assert (row["test"], row["value"], row["unit"], row["ref_range"]) == ("Serum Creatinine", "1.10", "mg/dl", "0.6-1.20")


def test_unit_and_range_left_in_one_cell():
    [row] = parse_lab_rows("PLATELET COUNT | 522 | X 1000 micL 150-450")
    assert (row["unit"], row["ref_range"], row["flag"]) == ("X 1000 micL", "150-450", "high")


def test_no_boxes():
    assert rows_from_boxes(None) == "" and rows_from_boxes([]) == ""


# --- 1.3: a digital page's own text, rebuilt into the same rows, without OCR ---------------

import pytest  # noqa: E402
from PIL import Image  # noqa: E402
from unittest.mock import patch  # noqa: E402

from pipeline.ocr import PDF_TEXT_ENGINE, MinerUProvider, digital_page_text  # noqa: E402

LAB_ROWS = [("Test Name", "Observed Value", "Unit", "Biological Ref Interval"),
            ("HEMOGLOBIN", "11.5", "gm/dl", "12.0-15.0"),
            ("PLATELET COUNT", "522", "X 1000 / micL", "150-450")]


def _digital_lab_pdf(path, scanned=False):
    import fitz
    doc = fitz.open()
    page = doc.new_page()
    if scanned:  # a full-page image with an invisible OCR layer, like the dataset PDFs
        pix = fitz.Pixmap(fitz.csRGB, fitz.IRect(0, 0, 60, 80), False)
        pix.clear_with(255)
        page.insert_image(page.rect, pixmap=pix)
    for i, row in enumerate(LAB_ROWS):
        for x, cell in zip((40, 220, 330, 440), row):
            page.insert_text((x, 100 + 20 * i), cell, fontsize=10, render_mode=3 if scanned else 0)
    doc.save(str(path))
    doc.close()


def _upload(tmp_path, scanned=False):
    (tmp_path / "raw").mkdir()
    (tmp_path / "pages" / "temp_0123456789ab").mkdir(parents=True)
    _digital_lab_pdf(tmp_path / "raw" / "temp_0123456789ab.pdf", scanned)
    img = tmp_path / "pages" / "temp_0123456789ab" / "page_1.png"
    Image.new("RGB", (60, 80), "white").save(img)
    return img


def test_digital_page_is_read_from_the_pdf_without_ocr(tmp_path):
    img = _upload(tmp_path)

    class NoOCR:
        def __init__(self, *a, **k):
            raise AssertionError("OCR must not run on a digital page")

    with patch("pipeline.ocr.PytorchPaddleOCR", NoOCR):
        res = MinerUProvider().ocr_page(img)
    assert res.engine == PDF_TEXT_ENGINE and res.confidence == 1.0
    assert "HEMOGLOBIN | 11.5 | gm/dl | 12.0-15.0" in res.raw_text.split("\n")
    rows = {r["test"]: r for r in parse_lab_rows(res.raw_text)}
    assert rows["Platelet Count"]["flag"] == "high" and rows["Hemoglobin"]["flag"] == "low"


def test_scan_with_invisible_text_layer_goes_to_ocr(tmp_path):
    img = _upload(tmp_path, scanned=True)
    assert digital_page_text(tmp_path / "raw" / "temp_0123456789ab.pdf", 1) is None
    with patch("pipeline.ocr.PytorchPaddleOCR", object), pytest.raises(Exception):
        MinerUProvider().ocr_page(img)  # reached the OCR engine (a stub here), not the PDF text
