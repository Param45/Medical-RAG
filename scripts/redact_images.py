"""
QUALITY_PLAN 7.3 [build]: black out the identifiers the source redaction missed on the page images.

The evidence viewer shows data/pages/*.png. On the pages listed in PAGES the source PDF still
shows a name, an address or hospital numbers. Azure layout (one paid call per page, ~$0.01)
gives each word's position; 7.2's text-scrub rules decide which words are identifiers; those
words are filled black. MANUAL adds the boxes the rules miss, found by checking each page by eye.

    python scripts/redact_images.py            # needs ALLOW_EXTERNAL_APIS=true and the Azure key

Originals are copied once to data/eval_runs/pages_original/ (gitignored, not in the image), and
every run starts from them, so the script can be re-run after MANUAL changes.
"""

from __future__ import annotations

import difflib
import json
import os
import shutil
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from dotenv import load_dotenv  # noqa: E402

load_dotenv(ROOT / ".env")

PAGES = {"patient_a": [9, 11, 12, 36], "patient_b": [1, 35, 37]}
# (x0, y0, x1, y1) in image pixels, per (patient, page): identifiers the rules do not catch.
MANUAL: dict = {
    ("patient_a", 9): [(419, 749, 1121, 826), (427, 944, 723, 1011), (251, 1360, 693, 1434)],  # relative, town, name
    ("patient_a", 12): [(428, 582, 690, 648), (1485, 590, 1695, 648)],  # name and Acc. No edges past the source marks
    ("patient_a", 36): [(1640, 170, 1990, 268), (1190, 280, 1570, 355)],  # handwritten name; barcode
    ("patient_b", 1): [(180, 2381, 536, 2415)],  # printout footer: name
}
PAD = 4
WORK = ROOT / "data" / "eval_runs"


def analyze(pid: str, page: int, image: Path) -> dict:
    """Azure's result for one page, cached so re-runs cost nothing."""
    cache = WORK / "redact_cache" / f"{pid}_page_{page}.json"
    if cache.exists():
        return json.loads(cache.read_text(encoding="utf-8"))
    from core.external import external_apis_allowed
    from pipeline.ocr import AzureLayoutProvider
    if not external_apis_allowed():
        raise SystemExit("Set ALLOW_EXTERNAL_APIS=true: the word positions come from Azure layout.")
    result = AzureLayoutProvider(os.environ["AZURE_OCR_BASE_URL"], os.environ["AZURE_OCR_API_KEY"])._analyze(
        image.read_bytes())
    cache.parent.mkdir(parents=True, exist_ok=True)
    cache.write_text(json.dumps(result), encoding="utf-8")
    return result


def identifier_boxes(result: dict) -> list:
    """Boxes of the words 7.2's scrub would replace, line by line."""
    from pipeline.scrub import scrub_pages

    page = (result.get("pages") or [{}])[0]
    lines = page.get("lines") or []
    texts = [ln.get("content", "") for ln in lines]
    scrubbed = scrub_pages({1: "\n".join(texts)})[1].split("\n")
    assert len(scrubbed) == len(texts), "the scrub changed the line count"
    words = page.get("words") or []
    boxes = []
    for line, before, after in zip(lines, texts, scrubbed):
        if before == after:
            continue
        gone = set()
        for op, i1, i2, _, _ in difflib.SequenceMatcher(None, before, after, autojunk=False).get_opcodes():
            if op in ("replace", "delete"):
                gone.update(range(i1, i2))
        start = line["spans"][0]["offset"]
        for w in words:
            off = w["span"]["offset"] - start
            if 0 <= off < len(before) and gone & set(range(off, off + w["span"]["length"])):
                xs, ys = w["polygon"][0::2], w["polygon"][1::2]
                boxes.append((min(xs), min(ys), max(xs), max(ys)))
    return boxes


def main() -> None:
    from PIL import Image, ImageDraw

    for pid, pages in PAGES.items():
        for page in pages:
            image = ROOT / "data" / "pages" / pid / f"page_{page}.png"
            original = WORK / "pages_original" / pid / image.name
            if not original.exists():
                original.parent.mkdir(parents=True, exist_ok=True)
                shutil.copy2(image, original)
            result = analyze(pid, page, original)
            boxes = identifier_boxes(result) + list(MANUAL.get((pid, page), []))
            img = Image.open(original).convert("RGB")
            draw = ImageDraw.Draw(img)
            for x0, y0, x1, y1 in boxes:
                draw.rectangle((x0 - PAD, y0 - PAD, x1 + PAD, y1 + PAD), fill="black")
            img.save(image)
            # The OCR cache is valid only while newer than its image. A redacted image must not be
            # read again: without the blacked-out name labels, 7.2's scrub no longer finds the names.
            ocr_json = ROOT / "data" / "ocr" / pid / f"page_{page}.json"
            if ocr_json.exists():
                os.utime(ocr_json)
            print(f"{pid} page {page}: {len(boxes)} box(es) blacked out")


if __name__ == "__main__":
    main()
