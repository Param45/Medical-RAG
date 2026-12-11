"""ENGINE_API_PLAN phase 1: several documents per patient, one continuous patient, stable report ids."""

import io
import json
import threading

import fitz
import pytest

from core.storage import atomic_write_text, load_manifest, validate_document_id, validate_patient_id
from pipeline.evidence_store import load_evidence
from pipeline.ocr import OCRProvider, PageOCRResult, ocr_all_pages
from services import documents
from services.documents import get_job, patient_summary, process_document, queue_length, submit_document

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


SUMMARISED = []


def _fake_report_summary(chunks):
    """One line per report, citing its first page: the model call is tested in test_summaries."""
    ev = chunks[0]["evidence_record"]
    SUMMARISED.append(ev["report_id"])
    line = {"date": ev.get("report_date") or "", "text": f"{ev['report_type']} seen", "evidence_id": ev["evidence_id"]}
    return {"report_date": ev.get("report_date"), "sections": {"diagnosis": [], "treatments": [], "timeline": [line]},
            "rejected": []}


@pytest.fixture
def data(tmp_path, monkeypatch):
    monkeypatch.setenv("DATA_DIR", str(tmp_path))
    # The graph/tree step is tested on its own (test_graph_build, test_pageindex_build).
    monkeypatch.setattr("services.documents._update_index", lambda pid: {})
    monkeypatch.setattr("pipeline.summaries.summarise_report", _fake_report_summary)
    SUMMARISED.clear()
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
    first = process_document(PID, "doc-1", make_pdf(DOC1), "a.pdf")
    reports_after_one = json.loads((data / "reports" / f"{PID}.json").read_text(encoding="utf-8"))

    second = process_document(PID, "doc-2", make_pdf(DOC2), "b.pdf")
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
    # D17: the PDFs and page images are not kept.
    assert not (data / "raw" / PID / "doc-2.pdf").exists()
    assert not list((data / "pages" / PID).glob("*.png"))


def test_resending_a_processed_document_does_nothing(data):
    process_document(PID, "doc-1", make_pdf(DOC1))
    again = process_document(PID, "doc-1", make_pdf(DOC1))
    assert again["status"] == "already_processed"
    assert list(load_manifest(PID)["documents"]) == ["doc-1"]


def test_not_a_pdf_is_refused(data):
    with pytest.raises(ValueError):
        process_document(PID, "doc-1", b"hello")


@pytest.mark.parametrize("fmt", ["png", "jpg"])
def test_an_image_becomes_a_one_page_pdf_at_its_own_size(fmt):
    image = fitz.Pixmap(fitz.csRGB, fitz.IRect(0, 0, 1200, 1600), False).tobytes(fmt)
    with fitz.open(stream=documents._as_pdf(image), filetype="pdf") as pdf:
        assert pdf.page_count == 1
        pix = pdf[0].get_pixmap(dpi=documents._RENDER_DPI)
        assert (pix.width, pix.height) == (1200, 1600)
    with pytest.raises(ValueError, match="image cannot be read"):
        documents._as_pdf(image[:8] + b"junk")


def test_several_files_join_in_the_order_sent():
    photo = fitz.Pixmap(fitz.csRGB, fitz.IRect(0, 0, 300, 500), False).tobytes("jpg")
    pdf = documents.combine_files([photo, make_pdf(["page two", "page three"]), photo])
    with fitz.open(stream=pdf, filetype="pdf") as doc:
        assert [doc[i].get_text().strip() for i in range(4)] == ["", "page two", "page three", ""]
    single = make_pdf(["only"])
    assert documents.combine_files([single]) is single
    with pytest.raises(ValueError, match="File 2: The file is not a PDF, JPEG or PNG"):
        documents.combine_files([photo, b"hello"])


@pytest.mark.parametrize("orientation, size, red_corner", [
    (1, (400, 200), (5, 5)),      # as stored: red strip on the left
    (6, (200, 400), (5, 5)),      # turned 90 degrees clockwise: the strip on top
    (3, (400, 200), (394, 194)),  # turned 180 degrees: the strip on the right
    (8, (200, 400), (194, 394)),  # turned 90 degrees anticlockwise: the strip at the bottom
])
def test_a_phone_photo_is_turned_upright(orientation, size, red_corner):
    from PIL import Image
    img = Image.new("RGB", (400, 200), "white")
    img.paste((255, 0, 0), (0, 0, 100, 200))
    exif = Image.Exif()
    exif[0x0112] = orientation
    out = io.BytesIO()
    img.save(out, "JPEG", exif=exif)
    with fitz.open(stream=documents._as_pdf(out.getvalue()), filetype="pdf") as pdf:
        pix = pdf[0].get_pixmap(dpi=documents._RENDER_DPI)
    assert (pix.width, pix.height) == size
    r, g, _ = pix.pixel(*red_corner)
    assert r > 200 and g < 80


def test_a_failed_document_is_recorded(data, monkeypatch):
    def boom(*a, **k):
        raise RuntimeError("render failed")
    monkeypatch.setattr("services.documents.render_pdf_to_pages", boom)
    with pytest.raises(RuntimeError):
        process_document(PID, "doc-1", make_pdf(DOC1))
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


def test_jobs_run_one_at_a_time_in_order(data, monkeypatch):
    order, release = [], threading.Event()

    def fake_run(patient_id, document_id, progress):
        progress("2/6 OCR", 1, 3)
        if document_id == "doc-1":
            release.wait(5)
        order.append(document_id)
        if document_id == "doc-3":
            raise RuntimeError("boom")

    monkeypatch.setattr(documents, "_run", fake_run)
    j1 = submit_document(PID, "doc-1", make_pdf(DOC1))
    j2 = submit_document(PID, "doc-2", make_pdf(DOC2))
    j3 = submit_document(PID, "doc-3", make_pdf(DOC2))
    assert j2["status"] == "queued" and get_job(j2["job_id"])["status"] == "queued"
    assert submit_document(PID, "doc-2", make_pdf(DOC2))["job_id"] == j2["job_id"]  # re-sent while queued
    assert queue_length() >= 3
    # Pages are reserved at submission, in order.
    assert [d["page_start"] for d in load_manifest(PID)["documents"].values()] == [1, 4, 6]

    release.set()
    documents._QUEUE.join()

    assert order == ["doc-1", "doc-2", "doc-3"]
    first = get_job(j1["job_id"])
    assert first["status"] == "done" and (first["step"], first["pages_done"], first["pages_total"]) == ("2/6 OCR", 1, 3)
    assert first["started_at"] and first["finished_at"]
    failed = get_job(j3["job_id"])
    assert failed["status"] == "failed" and "boom" in failed["error"]
    assert get_job("unknown") is None


def test_a_document_sent_while_another_is_processing_is_kept(data, monkeypatch):
    """A backend sends a patient's documents together: the running job must not write back an old
    copy of the manifest over the pages reserved meanwhile (found by scripts/backend_sim.py)."""
    sent = []

    def summarise_and_receive_another(chunks):
        if not sent:  # doc-2 arrives while doc-1 is in its summary step
            sent.append(documents._accept(PID, "doc-2", make_pdf(DOC2), "b.pdf"))
        return _fake_report_summary(chunks)

    monkeypatch.setattr("pipeline.summaries.summarise_report", summarise_and_receive_another)
    process_document(PID, "doc-1", make_pdf(DOC1), "a.pdf")

    docs = load_manifest(PID)["documents"]
    assert docs["doc-1"]["status"] == "done"
    assert docs["doc-2"]["status"] == "queued" and docs["doc-2"]["page_start"] == 4


def test_submitting_a_processed_document_makes_no_job(data):
    process_document(PID, "doc-1", make_pdf(DOC1))
    assert submit_document(PID, "doc-1", make_pdf(DOC1))["status"] == "already_processed"


def test_a_resent_document_with_other_pages_is_refused(data):
    submit = documents._accept  # no worker: the check happens before anything is queued
    assert submit(PID, "doc-1", make_pdf(DOC1), "a.pdf") is None
    with pytest.raises(ValueError, match="3-page"):
        submit(PID, "doc-1", make_pdf(DOC2), "a.pdf")


def test_the_summary_covers_every_document_and_a_new_one_costs_only_its_reports(data, monkeypatch):
    monkeypatch.setenv("RAG_ENGINE", "pageindex")
    assert patient_summary(PID) is None  # no documents held: the API answers 404
    first = process_document(PID, "doc-1", make_pdf(DOC1))
    assert SUMMARISED == first["reports"]
    second = process_document(PID, "doc-2", make_pdf(DOC2))
    assert SUMMARISED == first["reports"] + second["reports"]  # doc-1's reports were not summarised again

    submit_reserved = documents._accept(PID, "doc-3", make_pdf(DOC2), "c.pdf")  # queued, not run
    assert submit_reserved is None
    manifest = load_manifest(PID)
    manifest["documents"]["doc-0"] = {**manifest["documents"]["doc-3"], "status": "failed", "page_start": 99, "page_end": 99}
    from core.storage import save_manifest
    save_manifest(manifest)

    out = patient_summary(PID)
    assert out["patient_id"] == PID and out["status"] == "processing"
    assert out["documents_included"] == ["doc-1", "doc-2"] and out["documents_pending"] == ["doc-3"]
    timeline = out["sections"]["timeline"]
    assert len(timeline) == len(first["reports"]) + len(second["reports"])
    assert [l["date"] for l in timeline if l["date"]] == sorted(l["date"] for l in timeline if l["date"])
    assert set(timeline[0]) == {"text", "date"}  # no citations out (D16)
    assert "1 document could not be processed and is not included: doc-0." in out["gaps"]
    assert "No diagnosis information was found in the processed documents." in out["gaps"]
    assert out["engine"] == "pageindex" and out["generated_at"]
