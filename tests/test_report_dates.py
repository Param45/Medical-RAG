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



def _split_pages(tmp_path, pages):
    import json

    from pipeline.split_reports import split_patient_reports
    d = tmp_path / "temp_0123456789ab"
    d.mkdir()
    for n, page in enumerate(pages, 1):
        (d / f"page_{n}.json").write_text(json.dumps({"page_number": n, **page}), encoding="utf-8")
    return [(s.report_type, s.page_start, s.page_end, s.report_date)
            for s in split_patient_reports("temp_0123456789ab", ocr_dir=tmp_path)]


NOTE = "12/12/16\nc/o pain in back. Advised PET-CT whole body scan. Review after report."


def test_low_confidence_local_page_splits_as_a_handwritten_note(tmp_path):
    """QUALITY_PLAN 8.6: an upload's handwritten note must not take a printed PET-CT anchor."""
    spans = _split_pages(tmp_path, [
        {"raw_text": "Visit Date: 08/12/2016\nOPD TICKET\nc/o lump", "confidence": 0.97, "engine": "mineru"},
        {"raw_text": NOTE, "confidence": 0.84, "engine": "mineru"},
        {"raw_text": "Bone scan reviewed with patient.", "confidence": 0.86, "engine": "mineru"},
    ])
    assert spans[1:] == [("CLINICIAN_PROGRESS_NOTE", 2, 3, "2016-12-12")]


def test_confidence_is_not_a_handwriting_signal_for_azure_text(tmp_path):
    spans = _split_pages(tmp_path, [{"raw_text": NOTE, "confidence": 0.84, "engine": "azure-layout"}])
    assert spans[0][0] != "CLINICIAN_PROGRESS_NOTE"


def test_poorly_read_flowsheet_sheet_continues_its_flowsheet(tmp_path):
    """A7: a flowsheet's second sheet read at low confidence is not a new handwritten note."""
    sheet = "FLOWSHEET\nDATE | HB/PCV | WBC | PLATELATES\n3/12/16 | 11.5 | 8.4 | 522"
    spans = _split_pages(tmp_path, [
        {"raw_text": sheet, "confidence": 0.95, "engine": "mineru", "is_table": True},
        {"raw_text": "DATE | HB/PCV | WBC\n10/1/17 | 12.7 | 6.1", "confidence": 0.88, "engine": "mineru", "is_table": True},
    ])
    assert [(t, a, b) for t, a, b, _ in spans] == [("ONCOLOGY_FLOWSHEET", 1, 2)]
