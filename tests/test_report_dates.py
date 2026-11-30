"""QUALITY_PLAN 2.4: report dates, handwritten-note boundaries and cover pages."""

import json

from pipeline.split_reports import extract_report_date, opening_date, split_patient_reports


def test_labelled_dates_beat_registration_and_history():
    assert extract_report_date("Reg Date:\n\n02-01-2017\nAcc. No: 1\nReporting Date:\n\n12-01-2017") == "2017-01-12"
    assert extract_report_date("Received on :2014-05-28 Age 60 Reporting Date :2014-06-10") == "2014-06-10"
    assert extract_report_date("DOA | 19-May-2014 DOS | 28-May-2014 | DOD | 31-May-2014") == "2014-05-31"
    assert extract_report_date("55 YEARS / F 30TH NOVEMBER, 2016 # ULTRASOUND") == "2016-11-30"
    # earliest unlabelled date wins: a history date further down cannot
    assert extract_report_date("29/12/16 55/F ca breast 2004, EBRT 2/1/2004") == "2016-12-29"
    assert extract_report_date("NOTE DATED: 04/16/2018 10:54") == "2018-04-16"  # MM/DD when unambiguous
    assert extract_report_date("Hb 11.5-13.1 g/dl") is None  # a lab range is no date


def test_opening_date_is_the_notes_own():
    assert opening_date("Date: 8. 12 . 2016 55/female") == "2016-12-08"
    assert opening_date("USG- abdomen (30.11.2016): LN in pancreas") is None
    assert opening_date("Plan: continue chemo. Review on 12/5/18") is None


def _write(tmp_path, pages):
    d = tmp_path / "temp_0123456789ab"
    d.mkdir()
    for n, (text, hw) in enumerate(pages, 1):
        (d / f"page_{n}.json").write_text(json.dumps({"page_number": n, "raw_text": text, "is_handwritten": hw}),
                                          encoding="utf-8")


def test_handwritten_visits_split_and_covers_stand_alone(tmp_path):
    _write(tmp_path, [
        ("Department of Nuclear Medicine and PET-CT Report Date 03-Dec-2016 PET-CT whole body", False),
        ("Dr. B.R.A. Institute Rotary Cancer Hospital, AIIMS, New Delhi MEDICAL ONCOLOGY", False),
        ("29/12/16 55/F ca breast. PET-CT shows nodes. Plan paclitaxel", True),
        ("Ht 150 wt 61 BSA 1.6 continue", True),
        ("16-01-2017 Excision biopsy: met carcinoma", True),
        ("DIRC 12/12/12 scan reviewed", True),  # a misread year: continues, never dated 2012
    ])
    spans = split_patient_reports("temp_0123456789ab", ocr_dir=tmp_path)
    got = [(s.report_type, s.page_start, s.page_end, s.report_date) for s in spans]
    assert got == [("RADIOLOGY_PET_CT", 1, 1, "2016-12-03"), ("CASE_FILE_COVER", 2, 2, None),
                   ("CLINICIAN_PROGRESS_NOTE", 3, 4, "2016-12-29"),
                   ("CLINICIAN_PROGRESS_NOTE", 5, 6, "2017-01-16")]

