"""
Install the OCR model config and character dictionaries that match models/OCR/.

download_models.py fetches PP-OCRv5 recognition weights, but magic-pdf 1.3.12 ships
configs and dictionaries for the older v3/v4 models, so a fresh install fails to load
the weights ("size mismatch for head.ctc_head.fc.weight"). This copies the matching
files from config/ocr_resources/ over the installed package's resources. Run it once after
`pip install`; the Dockerfile runs it during the image build.
"""

from pathlib import Path
import shutil

import magic_pdf

SOURCE = Path(__file__).resolve().parent.parent / "config" / "ocr_resources"
TARGET = (
    Path(magic_pdf.__file__).parent
    / "model" / "sub_modules" / "ocr" / "paddleocr2pytorch" / "pytorchocr" / "utils" / "resources"
)


def main() -> None:
    if not TARGET.is_dir():
        raise SystemExit(f"magic-pdf OCR resources not found at {TARGET}; is magic-pdf==1.3.12 installed?")
    for src in sorted(SOURCE.rglob("*")):
        if src.is_file():
            dest = TARGET / src.relative_to(SOURCE)
            shutil.copyfile(src, dest)
            print(f"Installed {dest}")


if __name__ == "__main__":
    main()
