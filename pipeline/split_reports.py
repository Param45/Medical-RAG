"""
Medical Records RAG Demo — Report Boundary Splitting (SRS §5.3)

Splits OCR'd page sequences into individual report sections using
text-anchor heuristics tuned to the known sample PDFs.
Maps to BUILD_GUIDE Task 1.5.
"""

from dataclasses import asdict, dataclass
import json
import os
from pathlib import Path
import re
import sys
from typing import Any, Callable, Dict, List, Optional, Tuple

# Ensure UTF-8 stdout on Windows
if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")

from core.storage import atomic_write_json, data_dir
from core.patients import all_patient_ids, get_display_label


@dataclass
class ReportSpan:
    """
    Metadata for a detected report section (SRS §5.3.2).
    """
    report_id: str
    report_type: str
    page_start: int
    page_end: int
    report_date: Optional[str] = None  # ISO format YYYY-MM-DD or None

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, d: Dict[str, Any]) -> "ReportSpan":
        return cls(
            report_id=str(d.get("report_id", "")),
            report_type=str(d.get("report_type", "")),
            page_start=int(d.get("page_start", 0)),
            page_end=int(d.get("page_end", 0)),
            report_date=d.get("report_date"),
        )


# Month name mapping for date extraction
MONTH_ABBREVIATIONS: Dict[str, str] = {
    "JAN": "01", "FEB": "02", "MAR": "03", "APR": "04",
    "MAY": "05", "JUN": "06", "JUL": "07", "AUG": "08",
    "SEP": "09", "OCT": "10", "NOV": "11", "DEC": "12",
}


_MON = r"(jan|feb|mar|apr|may|jun|jul|aug|sep|oct|nov|dec)[a-z]*\.?"
_DATE_PATTERNS = [
    # ISO: 2014-06-10
    (re.compile(r"(?<!\d)(?P<y>\d{4})-(?P<m>\d{1,2})-(?P<d>\d{1,2})(?!\d)"), False),
    # 30TH NOVEMBER, 2016 / 03-Dec-2016 / 20-MAR-18
    (re.compile(rf"(?<!\d)(?P<d>\d{{1,2}})(?:st|nd|rd|th)?[\s\-/.]*(?P<m>{_MON})[\s\-/.,]*(?P<y>\d{{4}}|\d{{2}})(?!\d)", re.I), False),
    # 29/12/16, 16-01-2017, "8. 12 . 2016": both separators the same, so a lab range like 11.5-13.1 is no date.
    (re.compile(r"(?<![\d/.\-])(?P<d>\d{1,2})\s*(?P<s>[-/.])\s*(?P<m>\d{1,2})\s*(?P=s)\s*(?P<y>\d{4}|\d{2})(?![\d/])"), True),
]
# Labels in the ~30 characters before a date: lower rank wins; AVOID dates are never the document's date.
_DATE_RANK = [
    (1, re.compile(r"report(?:ing|ed)?\s*(?:generated\s*)?(?:date|on)|date\s*of\s*report|reported|generated", re.I)),
    (2, re.compile(r"date\s*of\s*(?:exam(?:ination)?|discharge)|\bdod\b|discharged?\s*on", re.I)),
    (3, re.compile(r"\bdos\b|date\s*of\s*(?:surgery|procedure)|\bdor\b|dated|collect|\bdate\b", re.I)),
]
_DATE_AVOID = re.compile(r"(?:\breg(?:n|d|istration|istered)?\.?\s*(?:date|on)?|received(?:\s*(?:on|time|date))?|drawn"
                         r"|print(?:ed)?(?:\s*(?:on|date))?|admi(?:ssion|tted)(?:\s*(?:on|date))?|\bdoa|birth|\bdob)$", re.I)


def _date_candidates(text: str) -> List[Tuple[int, str, Optional[int]]]:
    """(position, ISO date, label rank or None) for every plausible date, in page order."""
    found = []
    for pattern, numeric in _DATE_PATTERNS:
        for m in pattern.finditer(text):
            try:
                day, year = int(m.group("d")), int(m.group("y"))
                mon = m.group("m")
                month = int(MONTH_ABBREVIATIONS[mon[:3].upper()]) if mon[:1].isalpha() else int(mon)
            except (ValueError, KeyError):
                continue
            if numeric and month > 12 and day <= 12:
                day, month = month, day  # MM/DD/YYYY, as some printed notes use
            if year < 100:
                year += 2000 if year <= 79 else 1900
            if not (1 <= day <= 31 and 1 <= month <= 12 and 1990 <= year <= 2035):
                continue
            before = text[max(0, m.start() - 30):m.start()]
            if _DATE_AVOID.search(re.sub(r"[\s:|\-]*$", "", before)):
                rank: Optional[int] = -1
            else:
                rank = next((r for r, rx in _DATE_RANK if rx.search(before)), None)
            found.append((m.start(), f"{year:04d}-{month:02d}-{day:02d}", rank))
    return sorted(found)


def extract_report_date(text: str) -> Optional[str]:
    """
    The document date of a page (QUALITY_PLAN 2.4): the best-labelled date anywhere on the
    page ("Reporting Date" over "Date of Examination" over "Date"), never a registration,
    receipt or admission date; otherwise the first unlabelled date in the opening 600
    characters. Earlier dates win ties, so a history year further down cannot.

    Two-digit years are 20xx up to 79 and 19xx after (SRS §5.3.4). Returns ISO or None.
    """
    if not text:
        return None
    cands = [c for c in _date_candidates(text) if c[2] != -1]
    labelled = [c for c in cands if c[2] is not None]
    if labelled:
        return min(labelled, key=lambda c: (c[2], c[0]))[1]
    return next((iso for pos, iso, _ in cands if pos < 600), None)


def opening_date(text: str) -> Optional[str]:
    """A handwritten note's own date: a date in the first 30 characters, not in brackets."""
    flat = " ".join((text or "").split())[:40]
    for pos, iso, rank in _date_candidates(flat):
        if pos < 30 and rank != -1 and "(" not in flat[max(0, pos - 3):pos]:
            return iso
    return None


def is_cover_page(text: str) -> bool:
    """A file cover: little more than the hospital and department name, and no date."""
    flat = " ".join((text or "").split())
    return (len(flat) < 200 and not _date_candidates(flat)
            and re.search(r"hospital|institute|aiims|department", flat, re.I) is not None)


# Anchor rules: (report_type, matcher_func(header_text_upper, full_text_upper))
# Header is the first ~500 characters where document letterheads/titles appear.
REPORT_ANCHORS: List[Tuple[str, Callable[[str, str], bool]]] = [
    # 1. Discharge Summary
    (
        "DISCHARGE_SUMMARY",
        lambda h, f: ("DISCHARGE SUMMARY" in h or "DISCHARGE STANDARD TITLE" in h or ("DISCHARGE" in h and "SUMMARY" in h)),
    ),
    # 2. Anesthesia Record
    (
        "ANESTHESIA_RECORD",
        lambda h, f: any(k in h for k in ["ANAESTHESIA RECORD", "ANESTHESIA RECORD", "DEPARTMENT OF ANAESTHESIOLOGY", "PRE ANAESTHETIC", "PAC RECORD", "PAC FORM"]),
    ),
    # 3. Surgical Operative Note
    (
        "SURGICAL_OPERATIVE_NOTE",
        lambda h, f: ("OPERATIVE PROCEDURE" in h or "OPERATIVE NOTE" in h or ("SURGICAL ONCOLOGY" in h and any(k in h for k in ["OPERATIVE", "PROCEDURE", "TREATMENT PLAN"]))),
    ),
    # 4. Echocardiography
    (
        "ECHOCARDIOGRAPHY",
        lambda h, f: "ECHOCARDIOGRAPHY" in h,
    ),
    # 5. Bone Scan, before PET-CT: both come from the "Nuclear Medicine and PET-CT" department
    (
        "RADIOLOGY_BONE_SCAN",
        lambda h, f: any(k in h for k in ["MDP WHOLE BODY", "BONE SCAN REPORT", "WHOLE BODY BONE SCAN", "MDP BONE SCAN", "SKELETAL SCINTIGRAPHY"]),
    ),
    # 6. PET-CT (Department of Nuclear Medicine / PET-CT study / Positron Emission)
    (
        "RADIOLOGY_PET_CT",
        lambda h, f: any(k in h for k in ["PET-CT", "PET CT", "POSITRON EMISSION", "NUCLEAR MEDICINE AND PET", "OLECONY EMISSION", "WHOLE BODY EN-FANGEH"]),
    ),
    # 7. Mammography
    (
        "RADIOLOGY_MAMMOGRAM",
        lambda h, f: any(k in h for k in ["MAMMOGRAPHY", "MAMMOGRAM", "MAMMTEPDY"]) and any(k in h for k in ["RADIOLOGY", "DEPARTMENT", "BILATERAL"]),
    ),
    # 8. CECT (Computed Tomography / Contrast enhanced)
    (
        "RADIOLOGY_CECT",
        lambda h, f: (
            ("RADIOLOGY" in h or "SETH DIAGNOSTICS" in h)
            and any(k in h for k in ["CECT", "CONTRAST", "COMPUTED TOMOGRAPHY", "WHOLE BODY CT", "CT SCAN"])
        ),
    ),
    # 9. USG (Ultrasound)
    (
        "RADIOLOGY_USG",
        lambda h, f: (
            any(k in h for k in ["ULTRASOUND", "USG", "SONOGRAPHY"])
            and not any(k in h for k in ["PET", "HISTO", "CYTO", "MAMMOG", "ECHOCARDIO"])
        ),
    ),
    # 10. Histopathology (Department of Pathology / Histopathology Report, or the title further down)
    (
        "HISTOPATHOLOGY",
        lambda h, f: (
            any(k in h for k in ["HISTOPATHOLOGY REPORT", "HISTOLOGY REPORT", "HISTO REPORT", "HISTO_REPORT", "HPE REPORT"])
            or ("DEPARTMENT OF PATHOLOGY" in h and "HISTO" in f and "CYTO_REPORT" not in h)
            or "HISTOPATHOLOGY" in f[:1500]
        ) and "REPORT AWAITED" not in h and "CYTO_REPORT" not in h,
    ),
    # 11. Cytopathology (also an FNAC report on a general lab form)
    (
        "CYTOPATHOLOGY",
        lambda h, f: any(k in h for k in ["CYTOPATHOLOGY REPORT", "CYTOLOGY REPORT", "CYTO REPORT", "CYTO_REPORT", "CYTOLOGY CARD PRINT", "CYTOLOGY ENT OF ALL INDIA"])
        or "CYTO-FNAC" in f or "FNAC NO" in f,
    ),
    # 12. Chemo Drug Administration Record
    (
        "CHEMO_DRUG_ADMIN_RECORD",
        lambda h, f: any(k in h for k in ["DAYCARE DRUGS ADMINISTERED", "DRUGS ADMINISTERED"]),
    ),
    # 13. Consent Form (Bilingual English / Hindi)
    (
        "CONSENT_FORM",
        lambda h, f: ("सहमति पत्र" in h or "सहमति" in h or "CONSENT FORM" in h or "CONSENT" in h),
    ),
    # 14. Clinical Flowsheet / Vitals Chart (General Medicine)
    (
        "CLINICAL_FLOWSHEET",
        lambda h, f: any(k in h for k in ["VITALS CHART", "CLINICAL FLOWSHEET", "ICU FLOWSHEET", "NURSING FLOWSHEET", "DAILY OBSERVATION CHART"]),
    ),
    # 15. Oncology Flowsheet
    (
        "ONCOLOGY_FLOWSHEET",
        lambda h, f: (
            any(k in h for k in ["FLOWSHEET", "FLOW SHEET", "ADULT MEDICAL ONCOLOGY", "CLINIC ADULT MEDICAL ONCOLOGY"])
            or ("MEDICAL" in h and "ONCOLOGY" in h)
            or ("ROTARY CANCER HOSPITAL" in h and ("CLINIC" in h or "ONCOLOGY" in h))
        ),
    ),
    # 16. Cardiology ECG / EKG
    (
        "CARDIOLOGY_ECG",
        lambda h, f: any(k in h for k in ["ELECTROCARDIOGRAM", "ELECTROCARDIOGRAPHY", "12-LEAD ECG", "12 LEAD ECG", "STANDARD 12 LEAD", "ECG REPORT", "EKG REPORT"]),
    ),
    # 17. Pulmonary Function Test (PFT / Spirometry)
    (
        "PULMONARY_FUNCTION_TEST",
        lambda h, f: any(k in h for k in ["PULMONARY FUNCTION TEST", "SPIROMETRY REPORT", "PFT REPORT", "DIFFUSION CAPACITY"]),
    ),
    # 18. Radiology MRI
    (
        "RADIOLOGY_MRI",
        lambda h, f: any(k in h for k in ["MAGNETIC RESONANCE", "MRI", "MR BRAIN", "MR SPINE", "MRI SCAN", "MRI CHEST", "MRI PELVIS", "MRI ABDOMEN"]) and not any(k in h for k in ["PET-CT", "CECT", "MAMMOG"]),
    ),
    # 19. Radiology Plain X-Ray
    (
        "RADIOLOGY_XRAY",
        lambda h, f: any(k in h for k in ["CHEST X-RAY", "CHEST XRAY", "SKIAGRAM", "PLAIN RADIOGRAPHY", "X-RAY REPORT", "XRAY REPORT"]) and not any(k in h for k in ["CT SCAN", "CECT", "PET"]),
    ),
    # 20. Endoscopy / Colonoscopy / Bronchoscopy
    (
        "ENDOSCOPY_REPORT",
        lambda h, f: any(k in h for k in ["ENDOSCOPY REPORT", "UPPER GI ENDOSCOPY", "COLONOSCOPY REPORT", "BRONCHOSCOPY REPORT", "GASTROSCOPY REPORT"]),
    ),
    # 21. Medication Administration Record (General)
    (
        "MEDICATION_ADMIN_RECORD",
        lambda h, f: any(k in h for k in ["MEDICATION ADMINISTRATION RECORD", "MAR REPORT", "DRUG ADMINISTRATION RECORD", "TREATMENT SHEET"]) and "CHEMO" not in h and "DAYCARE" not in h,
    ),
    # 22. Outpatient / Inpatient Consultation Note
    (
        "CONSULTATION_NOTE",
        lambda h, f: any(k in h for k in ["CONSULTATION NOTE", "OPD SLIP", "OPD TICKET", "OUTPATIENT RECORD", "CLINICAL PROGRESS NOTE", "EMERGENCY NOTE", "TRIAGE ASSESSMENT"]),
    ),
    # 23. General Lab Report (Hematology, Biochemistry, Diagnostics, etc.)
    (
        "LAB_REPORT_GENERAL",
        lambda h, f: (
            any(k in h for k in ["HAEMATOLOGY", "HEMATOLOGY", "BIOCHEMISTRY", "SETH DIAGNOSTICS", "SRL IC REPORT", "DEPARTMENT OF PATHOLOGY", "MODULES/LABORATORY"])
            and not any(k in h for k in ["HISTOPATHOLOGY", "CYTOPATHOLOGY", "HISTOLOGY", "CYTOLOGY"])
        ),
    ),
]


NOTE_TYPE = "CLINICIAN_PROGRESS_NOTE"
# Reports a handwritten page may continue: notes, and the handwritten parts of forms.
_NOTE_TYPES = {NOTE_TYPE, "ANESTHESIA_RECORD", "CONSENT_FORM"}


def match_report_anchor(text: str) -> Optional[str]:
    """
    Match OCR text against defined report anchors (case-insensitive).
    Normalizes whitespace and checks header section (first ~500 chars) as well as full text.
    Returns report_type string or None.
    """
    if not text:
        return None
    # Normalize whitespace to ensure multi-word anchors match across line breaks
    header_upper = " ".join(text[:500].split()).upper()
    full_upper = " ".join(text.split()).upper()
    for report_type, matcher in REPORT_ANCHORS:
        if matcher(header_upper, full_upper):
            return report_type
    return None


# Local OCR has no handwriting detector, so uploads never carry is_handwritten. Its
# confidence stands in for splitting only (QUALITY_PLAN 8.6): below 0.90 marked 30 of the 31
# handwritten pages and one printed flowsheet (A7); report types on the uploads went from
# 0.54 to 0.89, against 0.92 with Azure's own handwriting labels.
LOCAL_HANDWRITING_CONFIDENCE = 0.90


def looks_handwritten(page: Dict) -> bool:
    """Handwritten as OCR labelled it, or a local-OCR page read with low confidence."""
    if page.get("is_handwritten"):
        return True
    return page.get("engine", "mineru") == "mineru" and float(page.get("confidence", 1.0)) < LOCAL_HANDWRITING_CONFIDENCE


def split_patient_reports(patient_id: str, ocr_dir: Optional[Path] = None,
                          pages: Optional[Tuple[int, int]] = None) -> List[ReportSpan]:
    """
    Split a patient's OCR pages into ReportSpan sections (SRS §5.3.2).
    `pages` (first, last) splits one document only: a report never spans two PDFs, and an
    earlier document's reports, and their page-numbered ids, never change.
    
    1. Reads all OCR JSONs under data/ocr/{patient_id}/ in page order.
    2. Skips near-duplicate pages marked with 'duplicate_of'.
    3. Identifies report boundaries using text anchors; unmatched pages extend the current report.
    4. Extracts report dates from opening pages.
    """
    if ocr_dir is None:
        ocr_dir = data_dir() / "ocr" / patient_id
    else:
        ocr_dir = Path(ocr_dir) / patient_id

    if not ocr_dir.exists():
        print(f"Warning: OCR directory not found: {ocr_dir}")
        return []

    # Load all page JSONs sorted by page number
    page_files = sorted(
        ocr_dir.glob("page_*.json"),
        key=lambda p: int(p.stem.split("_")[1]) if "_" in p.stem and p.stem.split("_")[1].isdigit() else 0
    )

    if pages is not None:
        page_files = [p for p in page_files if p.stem.split("_")[1].isdigit()
                      and pages[0] <= int(p.stem.split("_")[1]) <= pages[1]]

    reports: List[ReportSpan] = []
    current_report: Optional[ReportSpan] = None

    for page_file in page_files:
        try:
            data = json.loads(page_file.read_text(encoding="utf-8"))
        except Exception as e:
            print(f"Error reading {page_file}: {e}")
            continue

        # Skip near-duplicate pages
        if data.get("duplicate_of") is not None:
            continue

        page_num = int(data.get("page_number", 0))
        raw_text = str(data.get("raw_text", ""))

        def start(report_type: str, date: Optional[str]) -> ReportSpan:
            if current_report is not None:
                reports.append(current_report)
            return ReportSpan(f"report_{page_num:04d}", report_type, page_num, page_num, date)

        # A handwritten page is a clinic note: printed-report anchors would only match the
        # tests it mentions. A note opening with its own new date is a new visit; one without
        # a date continues the note (or form) before it.
        # A table page right after a flowsheet is that flowsheet's next sheet, however poorly read.
        flowsheet_next = (bool(data.get("is_table")) and current_report is not None
                          and current_report.report_type == "ONCOLOGY_FLOWSHEET")
        if looks_handwritten(data) and not flowsheet_next:
            own_date = opening_date(raw_text)
            cur = current_report
            # A file runs forward in time: a date over a year before the note it follows is a misread.
            if own_date and cur is not None and cur.report_date and own_date < f"{int(cur.report_date[:4]) - 1}{cur.report_date[4:]}":
                own_date = None
            if cur is not None and cur.report_type in _NOTE_TYPES and own_date in (None, cur.report_date):
                cur.page_end = page_num
            else:
                current_report = start(NOTE_TYPE, own_date or extract_report_date(raw_text))
            continue
        if is_cover_page(raw_text):
            current_report = start("CASE_FILE_COVER", None)
            continue

        matched_type = match_report_anchor(raw_text)
        page_date = extract_report_date(raw_text)

        if matched_type is not None:
            # Anchor matched -> close previous report (if any) and start a new one
            if current_report is not None:
                reports.append(current_report)
            
            current_report = ReportSpan(
                report_id=f"report_{page_num:04d}",
                report_type=matched_type,
                page_start=page_num,
                page_end=page_num,
                report_date=page_date,
            )
        else:
            # No anchor matched -> extend current report or start fallback
            if current_report is not None:
                current_report.page_end = page_num
                # If current report has no date yet, attempt extraction from continuation page
                if current_report.report_date is None and page_date is not None:
                    current_report.report_date = page_date
            else:
                current_report = ReportSpan(
                    report_id=f"report_{page_num:04d}",
                    report_type=NOTE_TYPE,
                    page_start=page_num,
                    page_end=page_num,
                    report_date=page_date,
                )

    if current_report is not None:
        reports.append(current_report)

    return reports


def save_patient_reports(patient_id: str, reports: List[ReportSpan], output_dir: Optional[Path] = None) -> Path:
    """
    Persist detected reports to data/reports/{patient_id}.json.
    """
    if output_dir is None:
        output_dir = data_dir() / "reports"
    else:
        output_dir = Path(output_dir)

    output_dir.mkdir(parents=True, exist_ok=True)
    out_file = output_dir / f"{patient_id}.json"

    return atomic_write_json(out_file, [r.to_dict() for r in reports])


def split_all_reports() -> Dict[str, List[ReportSpan]]:
    """
    Process all registered patients, detect report boundaries, and save reports JSON.
    Prints a summary table to the console.
    """
    all_reports: Dict[str, List[ReportSpan]] = {}

    print("\n" + "=" * 80)
    print("Medical Records RAG Demo — Report Splitting Pipeline (Task 1.5)")
    print("=" * 80)

    for pid in all_patient_ids():
        display_label = get_display_label(pid)
        print(f"\nProcessing {pid} ({display_label})...")
        reports = split_patient_reports(pid)
        out_path = save_patient_reports(pid, reports)
        all_reports[pid] = reports

        print(f"Saved {len(reports)} detected reports to {out_path}")
        print("-" * 80)
        print(f"{'Report ID':<15} | {'Report Type':<26} | {'Pages':<10} | {'Date':<12}")
        print("-" * 80)
        for r in reports:
            date_str = r.report_date or "N/A"
            pages_str = f"{r.page_start} - {r.page_end}" if r.page_start != r.page_end else str(r.page_start)
            print(f"{r.report_id:<15} | {r.report_type:<26} | {pages_str:<10} | {date_str:<12}")
        print("-" * 80)

    return all_reports


if __name__ == "__main__":
    split_all_reports()

