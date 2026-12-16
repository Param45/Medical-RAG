"""QUALITY_PLAN 2.1, 2.2, 2.5: printed lab results parsed by code, flagged by their printed range."""

import json

from pipeline.chunk import chunk_report
from pipeline.labs import parse_lab_rows, printed_range_flag
from pipeline.split_reports import ReportSpan

TABLE = """Test Name | Observed Value | Unit | Biological Ref Interval
 | HAEMATOLOGY |  |
HEMOGLOBIN | ☒ 11.5 | gm/dl | 12.0-15.0
PLATELET COUNT | 522 | X 1000 / micL | 150-450
NEUTROPHILS | 70 | % | 40-80
Aorta | 20 | LA es | 28"""

STACKED = """Test Name

Observed Value

# BIOCHEMISTRY

SERUM CREATININE
Serum by enzymatic

1.10

mg/dl

0.6-1.20
"""


def test_table_rows_with_printed_ranges():
    rows = {r["test"]: r for r in parse_lab_rows(TABLE)}
    assert set(rows) == {"Hemoglobin", "Platelet Count", "NEUTROPHILS"}  # no header, no echo grid row
    assert (rows["Hemoglobin"]["value"], rows["Hemoglobin"]["flag"]) == ("11.5", "low")
    assert rows["Platelet Count"]["flag"] == "high"  # 522 against the printed 150-450, not the dictionary


def test_stacked_single_test_report():
    [row] = parse_lab_rows(STACKED)
    assert (row["test"], row["value"], row["unit"], row["ref_range"], row["flag"]) == \
        ("Serum Creatinine", "1.10", "mg/dl", "0.6-1.20", "normal")


def test_printed_range_flag():
    assert printed_range_flag("1.4", "0.6-1.20") == "high"
    assert printed_range_flag("4", "< 5") == "normal" and printed_range_flag("6", "<5") == "high"
    assert printed_range_flag("12", "") is None


def test_each_result_is_its_own_dated_evidence(tmp_path):
    d = tmp_path / "temp_0123456789ab"
    d.mkdir()
    (d / "page_1.json").write_text(json.dumps({"page_number": 1, "raw_text": TABLE}), encoding="utf-8")
    span = ReportSpan("report_0001", "LAB_REPORT_GENERAL", 1, 1, "2016-12-03")
    chunks = chunk_report("temp_0123456789ab", span, ocr_dir=tmp_path)
    assert [c.chunk_type for c in chunks] == ["page", "lab_row", "lab_row", "lab_row"]
    hb = chunks[1].evidence_record
    assert hb.evidence_id.endswith("__page_1__chunk_1") and hb.result_date == "2016-12-03"
    assert hb.raw_text == "HEMOGLOBIN: 11.5 gm/dl (reference 12.0-15.0) [low] on 2016-12-03"
    assert chunks[0].metadata == {"parsed_lab_tests": ["Hemoglobin", "NEUTROPHILS", "Platelet Count"]}
