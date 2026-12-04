"""ENGINE_API_PLAN phase 1: several documents per patient, one continuous patient, stable report ids."""

import json

import fitz
import pytest

from core.storage import atomic_write_text, load_manifest, validate_document_id, validate_patient_id
from pipeline.evidence_store import load_evidence
from pipeline.ocr import OCRProvider, PageOCRResult, ocr_all_pages
from services.documents import process_document

PID = "7f3c9a2e-1b4d-4c8e-9a0f-123456789abc"

DOC1 = [
    "HISTOPATHOLOGY REPORT\nReporting Date: 25/09/2017\nSpecimen: left breast lump. Infiltrating ductal carcinoma, grade 2.",
    "Microscopy continues: tumour cells in sheets and nests, margins free of tumour, nodes 0 of 12 involved.",
    "CT SCAN THORAX\nDate of Examination: 03/12/2016\nNo pleural effusion. No mediastinal lymphadenopathy seen here.",
]
DOC2 = [
    "Continuation sheet without a heading: the patient tolerated the infusion well and was sent home stable.",
    "BLOOD UREA | 26.22 | mg/dl | 15-40\nSERUM CREATININE | 1.10 | mg/dl | 0.6-1.20\nLaboratory report dated 03/12/2016.",
]


def make_pdf(texts):
    """A digital PDF: its visible text is read directly, so the test needs no OCR model."""
    doc = fitz.open()
    for text in texts:
        page = doc.new_page()
        page.insert_text((50, 72), text, fontsize=9)
    data = doc.tobytes()
    doc.close()
    return data


@pytest.fixture
def data(tmp_path, monkeypatch):
    monkeypatch.setenv("DATA_DIR", str(tmp_path))
    return tmp_path


@pytest.mark.parametrize("bad", ["patient_a", "7F3C9A2E-1B4D-4C8E-9A0F-123456789ABC", "../etc", "", "7f3c9a2e"])
def test_bad_patient_ids_are_refused(bad):
    with pytest.raises(ValueError):
        validate_patient_id(bad)


@pytest.mark.parametrize("bad", ["doc__1", "a/b", "..", "", "x" * 65, "doc 1"])
def test_bad_document_ids_are_refused(bad):
    with pytest.raises(ValueError):
        validate_document_id(bad)


def test_good_ids_pass():
    assert validate_patient_id(PID) == PID
    assert validate_document_id("doc-17") == "doc-17"


def test_atomic_write_leaves_only_the_file(tmp_path):
    target = tmp_path / "x" / "a.json"
    atomic_write_text(target, "one")
    atomic_write_text(target, "two")
    assert target.read_text(encoding="utf-8") == "two"
    assert [p.name for p in target.parent.iterdir()] == ["a.json"]


def test_two_documents_make_one_continuous_patient(data):
    first = process_document(PID, "doc-1", make_pdf(DOC1), "a.pdf", log=lambda m: None)
    reports_after_one = json.loads((data / "reports" / f"{PID}.json").read_text(encoding="utf-8"))

    second = process_document(PID, "doc-2", make_pdf(DOC2), "b.pdf", log=lambda m: None)
    reports = json.loads((data / "reports" / f"{PID}.json").read_text(encoding="utf-8"))

    # Pages continue the patient's numbering.
    assert (first["page_start"], first["page_end"]) == (1, 3)
    assert (second["page_start"], second["page_end"]) == (4, 5)
    # The first document's reports are unchanged, and no report spans the two PDFs.
    assert reports[:len(reports_after_one)] == reports_after_one
    assert all(r["page_end"] <= 3 or r["page_start"] >= 4 for r in reports)
    assert second["reports"] and all(int(r.split("_")[1]) >= 4 for r in second["reports"])
    # Page 4 was read from the second PDF's first page.
    page4 = json.loads((data / "ocr" / PID / "page_4.json").read_text(encoding="utf-8"))
    assert "infusion" in page4["raw_text"]
    # One patient's evidence over both documents.
    assert {r.page_number for r in load_evidence(PID)} == {1, 2, 3, 4, 5}

    manifest = load_manifest(PID)
    assert list(manifest["documents"]) == ["doc-1", "doc-2"]
    assert manifest["documents"]["doc-2"]["status"] == "done"
    assert manifest["documents"]["doc-2"]["filename"] == "b.pdf"
    assert (data / "raw" / PID / "doc-2.pdf").exists()


def test_resending_a_processed_document_does_nothing(data):
    process_document(PID, "doc-1", make_pdf(DOC1), log=lambda m: None)
    again = process_document(PID, "doc-1", make_pdf(DOC1), log=lambda m: None)
    assert again["status"] == "already_processed"
    assert list(load_manifest(PID)["documents"]) == ["doc-1"]


def test_not_a_pdf_is_refused(data):
    with pytest.raises(ValueError):
        process_document(PID, "doc-1", b"hello", log=lambda m: None)


def test_a_failed_document_is_recorded(data, monkeypatch):
    def boom(*a, **k):
        raise RuntimeError("render failed")
    monkeypatch.setattr("services.documents.render_pdf_to_pages", boom)
    with pytest.raises(RuntimeError):
        process_document(PID, "doc-1", make_pdf(DOC1), log=lambda m: None)
    doc = load_manifest(PID)["documents"]["doc-1"]
    assert doc["status"] == "failed" and "render failed" in doc["error"]


class _SameTextProvider(OCRProvider):
    def ocr_page(self, image_path, page_number=None):
        return PageOCRResult(page_number, DOC1[0], False, False, 0.9, "latin")


def test_an_earlier_document_page_is_never_marked_duplicate(data):
    """A new page repeating an earlier document's page is the duplicate, even when read better,
    so the earlier document keeps its reports."""
    (data / "ocr" / PID).mkdir(parents=True)
    old = PageOCRResult(1, DOC1[0], False, False, 0.5, "latin").to_dict()
    (data / "ocr" / PID / "page_1.json").write_text(json.dumps(old), encoding="utf-8")
    (data / "pages" / PID).mkdir(parents=True)
    (data / "pages" / PID / "page_2.png").write_bytes(b"png")

    ocr_all_pages(PID, provider=_SameTextProvider(), pages=[2])

    assert json.loads((data / "ocr" / PID / "page_2.json").read_text(encoding="utf-8"))["duplicate_of"] == 1
    assert "duplicate_of" not in json.loads((data / "ocr" / PID / "page_1.json").read_text(encoding="utf-8"))
