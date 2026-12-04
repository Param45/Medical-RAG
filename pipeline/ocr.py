"""
Medical Records RAG Demo — OCR Provider Interface & MinerU Implementation (SRS §5.2)

Provides an OCRProvider interface and MinerU implementation.
Handles bilingual (English + Hindi) OCR with confidence scoring and near-duplicate detection.
"""

from abc import ABC, abstractmethod
from dataclasses import asdict, dataclass
import difflib
import json
import os
from pathlib import Path
import re
import sys
from typing import Any, Callable, Dict, Iterable, List, Optional, Tuple

from core.storage import atomic_write_json, data_dir, document_for_page
from pipeline.scrub import scrub_pages

try:
    from dotenv import load_dotenv
except ImportError:
    load_dotenv = lambda *args, **kwargs: None

# Ensure UTF-8 stdout on Windows
if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")

# Ensure magic-pdf config is synchronized with detected hardware (CUDA or CPU)
try:
    from core.device_utils import sync_mineru_config
    sync_mineru_config()
except Exception:
    os.environ.setdefault("MINERU_TOOLS_CONFIG_JSON", str(Path(__file__).parent.parent / "config" / "magic-pdf.json"))

try:
    from magic_pdf.model.sub_modules.ocr.paddleocr2pytorch.pytorch_paddle import PytorchPaddleOCR
except ImportError:
    PytorchPaddleOCR = None


@dataclass
class PageOCRResult:
    """
    Structured result of OCR for a single page (SRS §5.2.2).
    """
    page_number: int
    raw_text: str
    is_table: bool
    is_handwritten: bool
    confidence: float
    script: str  # "latin" | "devanagari" | "mixed"
    duplicate_of: Optional[int] = None
    engine: str = "mineru"  # which OCR produced it: "mineru" | "azure-layout" | "pdf-text"
    low_legibility: bool = False  # 1.5: local OCR read this page poorly; evidence and answers say so

    def to_dict(self) -> Dict[str, Any]:
        data = asdict(self)
        if self.duplicate_of is None:
            data.pop("duplicate_of", None)
        if not self.low_legibility:
            data.pop("low_legibility", None)
        return data

    @classmethod
    def from_dict(cls, d: Dict[str, Any]) -> "PageOCRResult":
        return cls(
            page_number=int(d.get("page_number", 0)),
            raw_text=str(d.get("raw_text", "")),
            is_table=bool(d.get("is_table", False)),
            is_handwritten=bool(d.get("is_handwritten", False)),
            confidence=float(d.get("confidence", 0.0)),
            script=str(d.get("script", "latin")),
            duplicate_of=d.get("duplicate_of"),
            engine=str(d.get("engine", "mineru")),
            low_legibility=bool(d.get("low_legibility", False)),
        )


class OCRProvider(ABC):
    """Abstract interface for OCR providers (SRS §5.2.1)."""

    engine: str = "mineru"

    @abstractmethod
    def ocr_page(self, image_path: Path | str, page_number: Optional[int] = None) -> PageOCRResult:
        """Process a single page image and return PageOCRResult."""
        pass


def is_devanagari(char: str) -> bool:
    """Check if a Unicode character is in the Devanagari block."""
    return "\u0900" <= char <= "\u097F"


def score_paddle_ocr_result(ocr_res) -> Tuple[float, int, int, List[Tuple[str, float]]]:
    """
    Calculate average confidence, total characters, Devanagari characters, and text lines.
    """
    if not ocr_res or not ocr_res[0]:
        return 0.0, 0, 0, []

    scores: List[float] = []
    total_chars = 0
    devanagari_chars = 0
    lines: List[Tuple[str, float]] = []

    for item in ocr_res[0]:
        # item format: [box, (text, score)]
        if len(item) >= 2 and isinstance(item[1], (list, tuple)):
            text, score = item[1]
            score_val = float(score)
            scores.append(score_val)
            total_chars += len(text)
            devanagari_chars += sum(1 for c in text if is_devanagari(c))
            lines.append((text, score_val))

    avg_score = sum(scores) / len(scores) if scores else 0.0
    return avg_score, total_chars, devanagari_chars, lines


def detect_table_heuristic(lines: List[Tuple[str, float]], raw_text: str) -> bool:
    """
    Simple visual/token density heuristic for tabular flowsheets (SRS FR-5.2.3).
    Flowsheets contain high count of short numeric tokens, dates, and column headers.
    """
    flowsheet_keywords = ["FLOWSHEET", "HB/PCV", "PLATELATES", "WBC", "ANC", "ESR", "BILIRUBIN", "SGOT", "SGPT", "CREATININE"]
    text_upper = raw_text.upper()
    if any(kw in text_upper for kw in flowsheet_keywords):
        return True

    # Check for dense short numeric tokens / grid lines
    tokens = raw_text.split()
    if len(tokens) >= 20:
        numeric_count = sum(1 for t in tokens if re.match(r"^\d+(\.\d+)?%?$", t))
        if numeric_count / len(tokens) > 0.35:
            return True

    return False


def rows_from_boxes(items) -> str:
    """
    QUALITY_PLAN 1.2: rebuild lines and table rows from the detector's word boxes, which
    arrive as one fragment per box. Boxes whose vertical ranges overlap by half the smaller
    height form one line, read left to right. A gap wider than 1.5 line heights is a column
    break and joins with " | ", so a lab row reads "SERUM CREATININE | 1.10 | mg/dl | 0.6-1.20",
    the shape of Azure's table rows. Plain geometry; a skewed photo will mix lines (see 1.6).
    """
    boxes = []
    for box, (text, _score) in items or []:
        ys, xs = [p[1] for p in box], [p[0] for p in box]
        boxes.append((min(ys), max(ys), min(xs), max(xs), text))
    boxes.sort(key=lambda b: (b[0] + b[1]) / 2)

    lines: List[List[tuple]] = []
    for b in boxes:
        if lines:
            top, bottom = min(x[0] for x in lines[-1]), max(x[1] for x in lines[-1])
            overlap = min(bottom, b[1]) - max(top, b[0])
            if overlap >= 0.5 * min(bottom - top, b[1] - b[0]):
                lines[-1].append(b)
                continue
        lines.append([b])

    out = []
    for line in lines:
        line.sort(key=lambda b: b[2])
        height = sorted(b[1] - b[0] for b in line)[len(line) // 2]
        text = line[0][4]
        for prev, b in zip(line, line[1:]):
            text += (" | " if b[2] - prev[3] > 1.5 * height else " ") + b[4]
        out.append(text)
    return "\n".join(out)


PDF_TEXT_ENGINE = "pdf-text"

# Thresholds set on the 76 dataset pages at 1,600 px (QUALITY_PLAN items 26, 1.4 and 1.5).
# The English pass scores >= 0.95 with < 8 weak boxes on 33 clean printed pages; all four
# pages with Hindi fall below (A4, mixed: 0.936 and 10 weak boxes).
HINDI_PASS_BELOW_SCORE, HINDI_PASS_WEAK_BOXES = 0.95, 8
# Below 0.85 kept-pass confidence: 24 of 31 handwritten pages, no printed one.
LOW_LEGIBILITY_OCR = 0.85


def needs_hindi_pass(score_en: float, lines_en: List[Tuple[str, float]]) -> bool:
    """1.4: run the Devanagari pass only when the English pass is weak or patchy."""
    weak = sum(1 for _, s in lines_en if s < 0.6)
    return score_en < HINDI_PASS_BELOW_SCORE or weak >= HINDI_PASS_WEAK_BOXES


def script_of(text: str) -> str:
    """latin / mixed / devanagari, the labels splitting and normalization read."""
    dev = sum(1 for c in text if is_devanagari(c))
    return "devanagari" if dev / max(len(text), 1) > 0.60 else ("mixed" if dev > 5 else "latin")


def _source_pdf(img_path: Path, page_number: int) -> Tuple[Path, int]:
    """data/pages/{pid}/page_N.png -> the PDF it was rendered from, and N's page in that PDF:
    a patient document (raw/{pid}/{document_id}.pdf, its pages from the manifest), or raw/{pid}.pdf."""
    pid, raw_dir = img_path.parent.name, img_path.parent.parent.parent / "raw"
    doc = document_for_page(pid, page_number)
    if doc is not None:
        return raw_dir / pid / f"{doc['document_id']}.pdf", page_number - doc["page_start"] + 1
    pdf = raw_dir / f"{pid}.pdf"
    return (pdf if pdf.exists() else data_dir() / "raw" / f"{pid}.pdf"), page_number


def digital_page_text(pdf_path: Path, page_number: int) -> Optional[str]:
    """
    QUALITY_PLAN 1.3: a digital page's own text (visible text, no full-page scan image),
    rebuilt into lines and rows like the OCR, so it is exact and skips OCR. None means OCR
    it: a scan with an invisible OCR layer (render mode 3), like both dataset PDFs, is OCR'd.
    ponytail: Hindi set in legacy (non-Unicode) fonts extracts as gibberish; detect it if such uploads appear.
    """
    if not pdf_path.exists():
        return None
    try:
        import fitz
        with fitz.open(str(pdf_path)) as doc:
            if not 0 < page_number <= len(doc):
                return None
            page = doc[page_number - 1]
            visible = sum(len(s["chars"]) for s in page.get_texttrace() if s["type"] != 3)
            area = page.rect.width * page.rect.height
            scanned = any(r.width * r.height >= 0.5 * area
                          for img in page.get_images() for r in page.get_image_rects(img[0]))
            if visible < 20 or scanned:
                return None
            words = page.get_text("words")
    except Exception as e:
        print(f"PyMuPDF text check failed for {pdf_path}: {e}")
        return None
    return rows_from_boxes([[[[x0, y0], [x1, y0], [x1, y1], [x0, y1]], (w, 1.0)] for x0, y0, x1, y1, w, *_ in words])


class MinerUProvider(OCRProvider):
    """
    Local MinerU OCR provider supporting bilingual English + Hindi (Devanagari) on CPU.
    """

    # 1.1: the default 960 px shrinks a 250-dpi page to a third; 1,600 beat 960 and 2,048 (eval 0.3).
    DET_LIMIT_SIDE_LEN = 1600

    def __init__(self, det_limit_side_len: int = DET_LIMIT_SIDE_LEN):
        self._engines: Dict[str, Any] = {}
        self.det_limit_side_len = det_limit_side_len

    def _get_engine(self, lang: str = "en"):
        if PytorchPaddleOCR is None:
            return None
        lang_key = "hi" if lang in ("hi", "devanagari", "hindi") else "en"
        if lang_key not in self._engines:
            self._engines[lang_key] = PytorchPaddleOCR(lang=lang_key, det_limit_side_len=self.det_limit_side_len)
        return self._engines[lang_key]

    def ocr_page(self, image_path: Path | str, page_number: Optional[int] = None) -> PageOCRResult:
        img_path = Path(image_path)
        if page_number is None:
            match = re.search(r"page_(\d+)", img_path.name)
            page_number = int(match.group(1)) if match else 1

        raw_pdf, pdf_page = _source_pdf(img_path, page_number)
        digital = digital_page_text(raw_pdf, pdf_page)
        if digital is not None:
            return PageOCRResult(page_number=page_number, raw_text=digital,
                                 is_table=detect_table_heuristic([], digital), is_handwritten=False,
                                 confidence=1.0, script=script_of(digital), engine=PDF_TEXT_ENGINE)

        # Fallback to PyMuPDF text extraction if PytorchPaddleOCR is not available
        if PytorchPaddleOCR is None:
            raw_text = ""
            if raw_pdf.exists():
                try:
                    import fitz
                    doc = fitz.open(str(raw_pdf))
                    if 0 <= (pdf_page - 1) < len(doc):
                        raw_text = doc[pdf_page - 1].get_text().strip()
                    doc.close()
                except Exception as e:
                    print(f"PyMuPDF fallback failed for {raw_pdf}: {e}")

            # Analyze script and table structure
            script = "latin"
            for ch in raw_text:
                if is_devanagari(ch):
                    script = "mixed" if script == "latin" else "devanagari"
                    break

            is_table = detect_table_heuristic([], raw_text)

            return PageOCRResult(
                page_number=page_number,
                raw_text=raw_text,
                is_table=is_table,
                is_handwritten=False,
                confidence=0.95 if raw_text else 0.5,
                script=script,
            )

        import cv2

        img_bgr = cv2.imread(str(img_path))
        if img_bgr is None:
            raise FileNotFoundError(f"Cannot load image at {img_path}")

        # English first; the Hindi pass only when the English one is not confident (1.4)
        eng_engine = self._get_engine("en")
        res_en = eng_engine.ocr(img_bgr)
        score_en, chars_en, dev_en, lines_en = score_paddle_ocr_result(res_en)

        score_hi, chars_hi, dev_hi, lines_hi, res_hi = 0.0, 0, 0, [], None
        if needs_hindi_pass(score_en, lines_en):
            res_hi = self._get_engine("hi").ocr(img_bgr)
            score_hi, chars_hi, dev_hi, lines_hi = score_paddle_ocr_result(res_hi)

        # Decide which pass to keep
        is_hindi = (dev_hi >= 10 and dev_hi / max(chars_hi, 1) > 0.15) or (score_hi > score_en and dev_hi > 5)

        if is_hindi:
            chosen_lines, chosen = lines_hi, res_hi
            confidence = score_hi
            script = "devanagari" if (dev_hi / max(chars_hi, 1) > 0.60) else "mixed"
        else:
            chosen_lines, chosen = lines_en, res_en
            confidence = score_en
            script = "mixed" if dev_en > 5 else "latin"

        raw_text = rows_from_boxes(chosen[0] if chosen else None)
        is_table = detect_table_heuristic(chosen_lines, raw_text)
        
        # is_handwritten defaults to False per SRS FR-5.2.2 / FR-5.5.4
        # MinerU paddleocr does not provide a separate cursive handwriting classifier flag.
        is_handwritten = False

        return PageOCRResult(
            page_number=page_number,
            raw_text=raw_text,
            is_table=is_table,
            is_handwritten=is_handwritten,
            confidence=round(confidence, 4),
            script=script,
            low_legibility=bool(chosen_lines) and confidence < LOW_LEGIBILITY_OCR,
        )


AZURE_LAYOUT_ENGINE = "azure-layout"
_AZURE_API_VERSION = "2024-11-30"


def azure_markdown_to_text(markdown: str) -> str:
    """
    Flattens Document Intelligence markdown for downstream use. Its tables arrive as HTML,
    whose tags would eat the 3500-character chunk window graph extraction reads, so each
    row becomes one compact "cell | cell | cell" line that keeps the row/column pairing.
    """
    def table_to_rows(match: "re.Match[str]") -> str:
        rows = re.findall(r"<tr[^>]*>(.*?)</tr>", match.group(0), re.S)
        lines = []
        for row in rows:
            cells = re.findall(r"<t[hd][^>]*>(.*?)</t[hd]>", row, re.S)
            lines.append(" | ".join(" ".join(c.split()) for c in cells))
        return "\n".join(lines)

    text = re.sub(r"<table[^>]*>.*?</table>", table_to_rows, markdown, flags=re.S)
    text = re.sub(r'<!--\s*\w+="(.*?)"\s*-->', r"\1", text)  # PageHeader/PageFooter/PageNumber
    text = re.sub(r"<!--.*?-->", "", text, flags=re.S)
    text = re.sub(r"</?(?:figure|figcaption)[^>]*>", "", text)
    return re.sub(r"\n{3,}", "\n\n", text).strip()


class AzureLayoutProvider(OCRProvider):
    """
    Azure AI Document Intelligence 'prebuilt-layout' (billed per page analysed). Used only
    for persistent patients; upload-sandbox reports stay on the local MinerU engine.
    """

    engine = AZURE_LAYOUT_ENGINE

    def __init__(self, endpoint: str, api_key: str, poll_seconds: float = 2.0, timeout_seconds: float = 180.0):
        self.endpoint = endpoint.rstrip("/")
        self.api_key = api_key
        self.poll_seconds = poll_seconds
        self.timeout_seconds = timeout_seconds

    def _analyze(self, image_bytes: bytes) -> Dict[str, Any]:
        import time
        import requests

        url = (f"{self.endpoint}/documentintelligence/documentModels/prebuilt-layout:analyze"
               f"?api-version={_AZURE_API_VERSION}&outputContentFormat=markdown")
        headers = {"Ocp-Apim-Subscription-Key": self.api_key}

        for attempt in range(4):
            resp = requests.post(url, data=image_bytes,
                                 headers={**headers, "Content-Type": "application/octet-stream"}, timeout=60)
            if resp.status_code != 429:
                break
            time.sleep(float(resp.headers.get("Retry-After", 2 ** attempt)))
        if resp.status_code != 202:
            raise RuntimeError(f"Azure OCR analyze failed: HTTP {resp.status_code} {resp.text[:300]}")

        op_url = resp.headers["Operation-Location"]
        deadline = time.time() + self.timeout_seconds
        while True:
            poll = requests.get(op_url, headers=headers, timeout=60)
            body = poll.json() if poll.status_code == 200 else {}
            status = body.get("status")
            if status == "succeeded":
                return body.get("analyzeResult") or {}
            if status == "failed" or poll.status_code not in (200, 429):
                raise RuntimeError(f"Azure OCR analysis failed: HTTP {poll.status_code} {str(body.get('error') or poll.text)[:300]}")
            if time.time() > deadline:
                raise RuntimeError(f"Azure OCR analysis did not finish within {self.timeout_seconds:.0f}s")
            time.sleep(float(poll.headers.get("Retry-After", self.poll_seconds)))

    def ocr_page(self, image_path: Path | str, page_number: Optional[int] = None) -> PageOCRResult:
        img_path = Path(image_path)
        if page_number is None:
            m = re.search(r"page_(\d+)", img_path.name)
            page_number = int(m.group(1)) if m else 0

        result = self._analyze(img_path.read_bytes())
        content = result.get("content") or ""
        raw_text = azure_markdown_to_text(content)

        words = [w for p in result.get("pages") or [] for w in p.get("words") or []]
        confidence = sum(float(w.get("confidence", 0.0)) for w in words) / len(words) if words else 0.0

        # A page counts as handwritten when handwriting covers >= 30% of its text, so a typed
        # form with a signature stays "typed" but a hand-filled flowsheet does not.
        hand_chars = sum(
            span.get("length", 0)
            for style in result.get("styles") or []
            if style.get("isHandwritten") and float(style.get("confidence", 0.0)) >= 0.5
            for span in style.get("spans") or []
        )
        is_handwritten = bool(content) and hand_chars / len(content) >= 0.30

        script = script_of(raw_text)

        return PageOCRResult(
            page_number=page_number,
            raw_text=raw_text,
            is_table=bool(result.get("tables")) or detect_table_heuristic([], raw_text),
            is_handwritten=is_handwritten,
            confidence=round(confidence, 4),
            script=script,
            engine=AZURE_LAYOUT_ENGINE,
        )


def ocr_engine_for(patient_id: Optional[str] = None) -> str:
    """
    The OCR engine a patient's pages go through. The dev machine's A/B build uses Azure Document
    Intelligence when AZURE_OCR_BASE_URL and AZURE_OCR_API_KEY are set and ALLOW_EXTERNAL_APIS
    is on; the engine's document jobs run in local_only() and stay on OCR_ENGINE (local), so an
    uploaded record never leaves the host.
    """
    load_dotenv()
    from core.external import external_apis_allowed

    azure_configured = os.getenv("AZURE_OCR_BASE_URL", "").strip() and os.getenv("AZURE_OCR_API_KEY", "").strip()
    if patient_id and azure_configured and external_apis_allowed():
        return AZURE_LAYOUT_ENGINE
    return os.getenv("OCR_ENGINE", "mineru").lower().strip()


def get_ocr_provider(patient_id: Optional[str] = None) -> OCRProvider:
    """
    Factory function to get the OCRProvider for a patient (SRS §5.2.1, §11); see ocr_engine_for.
    """
    engine = ocr_engine_for(patient_id)
    if engine == AZURE_LAYOUT_ENGINE:
        return AzureLayoutProvider(os.environ["AZURE_OCR_BASE_URL"].strip(), os.environ["AZURE_OCR_API_KEY"].strip())
    if engine == "mineru":
        return MinerUProvider()
    raise ValueError(f"Unsupported OCR_ENGINE: '{engine}'. Supported engines: ['mineru']")


def normalize_text_for_dedup(text: str) -> str:
    """Normalize text for near-duplicate comparison."""
    return " ".join(text.lower().split())


def ocr_all_pages(
    patient_id: str,
    pages_dir: str | Path | None = None,
    ocr_dir: str | Path | None = None,
    provider: Optional[OCRProvider] = None,
    pages: Optional[Iterable[int]] = None,
    on_page: Optional[Callable[[int, int], None]] = None,
) -> List[PageOCRResult]:
    """
    OCR all page images for a patient sequentially (SRS FR-5.1.4, FR-5.2.4, FR-5.2.5).
    Saves JSON results to data/ocr/{patient_id}/page_{n}.json.
    Skips processing if OCR JSON is newer than page PNG (idempotency).
    Identifies and tags near-duplicate pages (>90% similarity).

    `pages` limits the run to those page numbers (one document of the patient). The patient's
    other pages are read from their OCR JSON: new pages are checked against them for duplicates
    and scrubbed with them, but they are never marked duplicate, so earlier documents keep their reports.
    `on_page(done, total)` is called after each page, for job progress.
    """
    pages_path = Path(pages_dir if pages_dir is not None else data_dir() / "pages") / patient_id
    out_dir = Path(ocr_dir if ocr_dir is not None else data_dir() / "ocr") / patient_id
    out_dir.mkdir(parents=True, exist_ok=True)

    if not pages_path.exists():
        print(f"[*] No pages directory found at {pages_path}")
        return []

    # Collect page files in page_number order
    page_files: List[Tuple[int, Path]] = []
    for file_p in pages_path.glob("page_*.png"):
        m = re.search(r"page_(\d+)\.png$", file_p.name)
        if m:
            page_files.append((int(m.group(1)), file_p))
    wanted = None if pages is None else set(pages)
    page_files = sorted(f for f in page_files if wanted is None or f[0] in wanted)

    results: List[PageOCRResult] = []
    seen_pages: List[Tuple[int, str, float]] = []  # (page_number, normalized_text, confidence)
    frozen: Dict[int, PageOCRResult] = {}  # the patient's pages outside `pages`
    if wanted is not None:
        for json_p in out_dir.glob("page_*.json"):
            m = re.search(r"page_(\d+)\.json$", json_p.name)
            if m and int(m.group(1)) not in wanted:
                frozen[int(m.group(1))] = PageOCRResult.from_dict(json.loads(json_p.read_text(encoding="utf-8")))
        seen_pages = [(n, normalize_text_for_dedup(r.raw_text), r.confidence)
                      for n, r in sorted(frozen.items()) if r.duplicate_of is None]

    def _get_provider():
        nonlocal provider
        if provider is None:
            provider = get_ocr_provider(patient_id)
        return provider

    wanted_engine = provider.engine if provider is not None else ocr_engine_for(patient_id)

    for page_num, img_path in page_files:
        json_path = out_dir / f"page_{page_num}.json"

        # Idempotency check: load existing if newer than image. A local-OCR page is redone
        # once Azure is configured for this patient, but Azure output is never replaced by
        # local OCR (e.g. a run without the key), so paid results are not thrown away.
        cached = None
        if json_path.exists() and json_path.stat().st_mtime >= img_path.stat().st_mtime:
            try:
                with open(json_path, "r", encoding="utf-8") as f:
                    cached = PageOCRResult.from_dict(json.load(f))
            except Exception:
                cached = None
        if cached is not None and (wanted_engine != AZURE_LAYOUT_ENGINE or cached.engine == AZURE_LAYOUT_ENGINE):
            page_res = cached
            print(f"[{patient_id}] page {page_num} loaded from cache")
        elif cached is not None:
            print(f"[{patient_id}] page {page_num}: re-OCR with Azure (cached {cached.engine} result)")
            page_res = _get_provider().ocr_page(img_path, page_number=page_num)
        else:
            print(f"[{patient_id}] OCR processing page {page_num}/{len(page_files)}...")
            page_res = _get_provider().ocr_page(img_path, page_number=page_num)

        norm_text = normalize_text_for_dedup(page_res.raw_text)

        # Near-duplicate detection (SRS FR-5.2.5)
        if len(norm_text) > 50:
            for prev_page_num, prev_norm_text, prev_conf in seen_pages:
                ratio = difflib.SequenceMatcher(None, norm_text, prev_norm_text).ratio()
                if ratio > 0.90:
                    if page_res.confidence <= prev_conf or prev_page_num in frozen:
                        page_res.duplicate_of = prev_page_num
                        print(f"[{patient_id}] page {page_num} is duplicate of page {prev_page_num} (similarity: {ratio:.1%}, conf: {page_res.confidence:.2f} <= {prev_conf:.2f})")
                    else:
                        # Previous page is lower confidence duplicate
                        for r in results:
                            if r.page_number == prev_page_num:
                                r.duplicate_of = page_num
                                atomic_write_json(out_dir / f"page_{prev_page_num}.json", r.to_dict())
                                print(f"[{patient_id}] page {prev_page_num} marked duplicate of higher-conf page {page_num} (similarity: {ratio:.1%})")
                    break

        atomic_write_json(json_path, page_res.to_dict())

        results.append(page_res)
        seen_pages.append((page_num, norm_text, page_res.confidence))
        if on_page:
            on_page(len(results), len(page_files))

    # QUALITY_PLAN 7.2: identity fields leave the text before anything downstream reads it.
    # A name found on one document's page is redacted on the patient's other documents too.
    everything = {**frozen, **{r.page_number: r for r in results}}
    scrubbed = scrub_pages({n: r.raw_text for n, r in everything.items()})
    for n, r in everything.items():
        if scrubbed[n] != r.raw_text:
            r.raw_text = scrubbed[n]
            atomic_write_json(out_dir / f"page_{n}.json", r.to_dict())

    return results


if __name__ == "__main__":
    from core.patients import all_patient_ids

    for pid in all_patient_ids():
        print(f"\n{'='*50}\nStarting OCR for patient: {pid}\n{'='*50}")
        ocr_all_pages(pid)
