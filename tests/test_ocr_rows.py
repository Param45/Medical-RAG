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
