"""Copies the OCR config and dictionaries matching models/OCR/ over magic-pdf's own (run after pip install)."""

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
