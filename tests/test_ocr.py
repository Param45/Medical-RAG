import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch
from PIL import Image

from pipeline.ocr import PageOCRResult, OCRProvider, detect_table_heuristic, get_ocr_provider, MinerUProvider, ocr_all_pages


class DummyMockOCRProvider(OCRProvider):
    """Mock OCR provider returning predetermined results."""

    def __init__(self, responses=None):
        self.responses = responses or {}
        self.call_count = 0

    def ocr_page(self, image_path: Path | str, page_number: int = None) -> PageOCRResult:
        self.call_count += 1
        img_p = Path(image_path)
        if page_number is None:
            page_number = int(img_p.stem.replace("page_", ""))
        
        if page_number in self.responses:
            res = self.responses[page_number]
            res.page_number = page_number
            return res

        return PageOCRResult(
            page_number=page_number,
            raw_text=f"Default text for page {page_number}",
            is_table=False,
            is_handwritten=False,
            confidence=0.95,
            script="latin",
        )


class TestOCR(unittest.TestCase):
    def test_page_ocr_result_dict_roundtrip(self):
        res = PageOCRResult(
            page_number=3,
            raw_text="Test raw text",
            is_table=True,
            is_handwritten=False,
            confidence=0.88,
            script="latin",
            duplicate_of=1,
        )
        d = res.to_dict()
        self.assertEqual(d["page_number"], 3)
        self.assertEqual(d["duplicate_of"], 1)

        res_loaded = PageOCRResult.from_dict(d)
        self.assertEqual(res_loaded.page_number, 3)
        self.assertEqual(res_loaded.raw_text, "Test raw text")
        self.assertEqual(res_loaded.is_table, True)
        self.assertEqual(res_loaded.duplicate_of, 1)

    def test_detect_table_heuristic(self):
        # Flowsheet keyword detection
        flowsheet_text = "DEPARTMENT OF ONCOLOGY\nFlowsheet Medical Oncology\nHB/PCV Platelates WBC ANC"
        self.assertTrue(detect_table_heuristic([], flowsheet_text))

        # Plain prose report
        prose_text = "CECT CHEST AND ABDOMEN\nIMPRESSION: No evidence of distant metastatic disease observed."
        self.assertFalse(detect_table_heuristic([], prose_text))

    def test_get_ocr_provider_factory(self):
        with patch("pipeline.ocr.PytorchPaddleOCR", object):
            with patch.dict("os.environ", {"OCR_ENGINE": "mineru"}):
                provider = get_ocr_provider()
                self.assertIsInstance(provider, MinerUProvider)


    def test_ocr_all_pages_orchestration_and_dedup(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            temp_path = Path(temp_dir)
            pages_dir = temp_path / "pages"
            ocr_dir = temp_path / "ocr"
            patient_pages = pages_dir / "patient_test"
            patient_pages.mkdir(parents=True, exist_ok=True)

            # Create 3 dummy page images
            for p_num in (1, 2, 3):
                img = Image.new("RGB", (100, 100), color=(255, 255, 255))
                img.save(patient_pages / f"page_{p_num}.png")

            # Setup responses: Page 1 and Page 3 are near-duplicates
            discharge_summary_text = (
                "DISCHARGE SUMMARY HOSPITAL FOR CANCER TREATMENT "
                "PATIENT WAS ADMITTED FOR CHEMOTHERAPY COURSE 5 "
                "VITALS STABLE AT DISCHARGE FOLLOW UP IN 3 WEEKS"
            )
            mock_provider = DummyMockOCRProvider(
                responses={
                    1: PageOCRResult(
                        page_number=1,
                        raw_text=discharge_summary_text,
                        is_table=False,
                        is_handwritten=False,
                        confidence=0.98,
                        script="latin",
                    ),
                    2: PageOCRResult(
                        page_number=2,
                        raw_text="LAB REPORT HAEMATOLOGY HB 12.4 WBC 5600 PLATELETS 250000",
                        is_table=True,
                        is_handwritten=False,
                        confidence=0.92,
                        script="latin",
                    ),
                    3: PageOCRResult(
                        page_number=3,
                        raw_text=discharge_summary_text + " EXTRA NOISE",
                        is_table=False,
                        is_handwritten=False,
                        confidence=0.85,
                        script="latin",
                    ),
                }
            )

            # Run OCR
            results = ocr_all_pages(
                patient_id="patient_test",
                pages_dir=pages_dir,
                ocr_dir=ocr_dir,
                provider=mock_provider,
            )

            self.assertEqual(len(results), 3)
            self.assertEqual(mock_provider.call_count, 3)

            # Verify JSON files exist
            json_1 = ocr_dir / "patient_test" / "page_1.json"
            json_2 = ocr_dir / "patient_test" / "page_2.json"
            json_3 = ocr_dir / "patient_test" / "page_3.json"
            self.assertTrue(json_1.exists())
            self.assertTrue(json_2.exists())
            self.assertTrue(json_3.exists())

            # Verify Page 3 is marked as duplicate_of Page 1
            with open(json_3, "r", encoding="utf-8") as f:
                p3_data = json.load(f)
            self.assertEqual(p3_data.get("duplicate_of"), 1)

            # Verify idempotency: running again should not call provider
            mock_provider.call_count = 0
            cached_results = ocr_all_pages(
                patient_id="patient_test",
                pages_dir=pages_dir,
                ocr_dir=ocr_dir,
                provider=mock_provider,
            )
            self.assertEqual(len(cached_results), 3)
            self.assertEqual(mock_provider.call_count, 0)


class TestMinerUProviderPage(unittest.TestCase):
    """ocr_page itself, with the OCR engines faked (the real ones need model weights)."""

    def test_ocr_page_passes_the_loaded_image_to_both_engines(self):
        seen = []

        class FakeEngine:
            def __init__(self, lang, det_limit_side_len):
                self.lang, self.det = lang, det_limit_side_len

            def ocr(self, img):
                seen.append((self.lang, self.det, img.shape))
                return [[[[[0, 0], [90, 0], [90, 9], [0, 9]], ("Hemoglobin", 0.9)],
                         [[[96, 1], [120, 1], [120, 9], [96, 9]], ("11.2", 0.9)]]]

        with tempfile.TemporaryDirectory() as tmp:
            img_path = Path(tmp) / "page_3.png"
            Image.new("RGB", (40, 20), "white").save(img_path)
            with patch("pipeline.ocr.PytorchPaddleOCR", FakeEngine):
                res = MinerUProvider().ocr_page(img_path)

        self.assertEqual(res.page_number, 3)
        self.assertEqual(res.raw_text, "Hemoglobin 11.2")
        self.assertEqual(seen, [("en", 1600, (20, 40, 3)), ("hi", 1600, (20, 40, 3))])

    def test_ocr_page_missing_image_raises(self):
        with patch("pipeline.ocr.PytorchPaddleOCR", object):
            with self.assertRaises(FileNotFoundError):
                MinerUProvider().ocr_page(Path(tempfile.gettempdir()) / "no_such_dir" / "page_1.png")

    def test_fallback_reads_text_from_the_patients_raw_pdf(self):
        import fitz

        with tempfile.TemporaryDirectory() as tmp:
            data = Path(tmp) / "data"
            (data / "raw").mkdir(parents=True)
            (data / "pages" / "temp_0123456789ab").mkdir(parents=True)
            doc = fitz.open()
            doc.new_page().insert_text((72, 72), "Serum creatinine 1.1 mg/dL")
            doc.save(str(data / "raw" / "temp_0123456789ab.pdf"))
            doc.close()
            img_path = data / "pages" / "temp_0123456789ab" / "page_1.png"
            Image.new("RGB", (10, 10)).save(img_path)

            with patch("pipeline.ocr.PytorchPaddleOCR", None):
                res = MinerUProvider().ocr_page(img_path)

        self.assertIn("Serum creatinine 1.1", res.raw_text)


from unittest.mock import MagicMock


def test_a_page_already_read_is_not_read_again(tmp_path):
    pages = tmp_path / "pages" / "patient_a"
    pages.mkdir(parents=True)
    Image.new("RGB", (10, 10)).save(pages / "page_1.png")
    ocr_dir = tmp_path / "ocr" / "patient_a"
    ocr_dir.mkdir(parents=True)
    (ocr_dir / "page_1.json").write_text(
        json.dumps(PageOCRResult(1, "cached text", False, False, 0.9, "latin").to_dict()), encoding="utf-8")
    provider = MagicMock()
    res = ocr_all_pages("patient_a", tmp_path / "pages", tmp_path / "ocr", provider=provider)
    provider.ocr_page.assert_not_called()
    assert res[0].raw_text == "cached text"


if __name__ == "__main__":
    unittest.main()
