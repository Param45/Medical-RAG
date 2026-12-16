"""Chunks report pages into EvidenceRecords carrying normalized entities."""

from dataclasses import dataclass
import json
from pathlib import Path
import sys
from typing import Any, Dict, List, Optional, Union

# Ensure UTF-8 stdout on Windows
if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")

from core.storage import atomic_write_json, data_dir
from pipeline.evidence_store import LOW_CONFIDENCE, EvidenceRecord, save_evidence_list
from pipeline.labs import lab_row_text, parse_lab_rows
from pipeline.normalize import NormalizedEntity, normalize_chunk_text
from pipeline.split_reports import ReportSpan


@dataclass
class Chunk:
    """
    In-memory chunk containing its EvidenceRecord and extracted NormalizedEntity list.
    """
    evidence_record: EvidenceRecord
    normalized_entities: List[NormalizedEntity]
    chunk_type: str = "page"  # "page" | "row" | "table_summary" | "lab_row"
    metadata: Optional[Dict[str, Any]] = None

    def to_dict(self) -> Dict[str, Any]:
        data = {
            "evidence_record": self.evidence_record.to_dict(),
            "normalized_entities": [e.to_dict() for e in self.normalized_entities],
            "chunk_type": self.chunk_type,
        }
        if self.metadata is not None:
            data["metadata"] = self.metadata
        return data

    @classmethod
    def from_dict(cls, d: Dict[str, Any]) -> "Chunk":
        return cls(
            evidence_record=EvidenceRecord.from_dict(d.get("evidence_record", {})),
            normalized_entities=[
                NormalizedEntity.from_dict(e) for e in d.get("normalized_entities", [])
            ],
            chunk_type=str(d.get("chunk_type", "page")),
            metadata=d.get("metadata"),
        )


def _extract_row_date(row: Any, fallback_date: Optional[str] = None) -> Optional[str]:
    """
    Extract a per-row date from a flowsheet table row.

    Flowsheet rows (as dicts) often have a 'date', 'Date', 'CYCLE/DAY', or similar
    field with the actual date of that specific lab/chemo entry. This is distinct
    from the report header date and critical for "sugar level at a specific time" queries.

    Returns ISO-format date string if found, else fallback_date.
    """
    if not isinstance(row, dict):
        return fallback_date

    # Common date field names in flowsheet tables
    date_keys = ["date", "Date", "DATE", "CYCLE/DAY", "cycle/day", "Cycle/Day",
                 "day", "Day", "DAY", "visit_date", "Visit Date"]
    for key in date_keys:
        if key in row and row[key]:
            raw_date = str(row[key]).strip()
            if raw_date:
                # Try to normalize via split_reports date extractor
                try:
                    from pipeline.split_reports import extract_report_date
                    normalized = extract_report_date(raw_date)
                    if normalized:
                        return normalized
                except Exception:
                    pass
                # Return raw if normalization fails but value exists
                return raw_date

    return fallback_date


def source_type_for_page(ocr_result: Dict[str, Any]) -> str:
    """
    Map OCR metadata flags (is_table, is_handwritten) to source_type.
    
    - "tabular_handwritten" if table and handwritten
    - "cursive_handwritten" if handwritten
    - "typed" otherwise (default)
    """
    is_table = bool(ocr_result.get("is_table", False))
    is_handwritten = bool(ocr_result.get("is_handwritten", False))

    if is_table and is_handwritten:
        return "tabular_handwritten"
    elif is_handwritten:
        return "cursive_handwritten"
    else:
        return "typed"


def chunk_report(
    patient_id: str,
    report_span: Union[ReportSpan, Dict[str, Any]],
    ocr_dir: Optional[Path] = None,
    pages_dir: Optional[Path] = None,
    dict_dir: Optional[Path] = None,
) -> List[Chunk]:
    """
    Chunk a single report span into one or more Chunk / EvidenceRecord units.
    
    - For standard/prose reports: 1 chunk per non-duplicate page.
    - For ONCOLOGY_FLOWSHEET reports: if structured rows exist in OCR output, emits 1 chunk per
      dated row plus 1 chunk for the whole table summary; otherwise emits 1 chunk per page.
    """
    if isinstance(report_span, dict):
        span = ReportSpan.from_dict(report_span)
    else:
        span = report_span

    if ocr_dir is None:
        patient_ocr_dir = data_dir() / "ocr" / patient_id
    else:
        patient_ocr_dir = Path(ocr_dir) / patient_id

    chunks: List[Chunk] = []

    for page_num in range(span.page_start, span.page_end + 1):
        ocr_file = patient_ocr_dir / f"page_{page_num}.json"
        if not ocr_file.exists():
            continue

        try:
            page_data = json.loads(ocr_file.read_text(encoding="utf-8"))
        except Exception as e:
            print(f"Warning: Failed to read {ocr_file}: {e}")
            continue

        # Skip near-duplicate pages
        if page_data.get("duplicate_of") is not None:
            continue

        raw_text = str(page_data.get("raw_text", ""))
        confidence = float(page_data.get("confidence", 1.0))
        if page_data.get("low_legibility"):  # 1.5: local OCR read it poorly; badge and answer say so
            confidence = min(confidence, LOW_CONFIDENCE - 0.01)
        script = str(page_data.get("script", "latin"))
        source_type = source_type_for_page(page_data)
        page_img_rel = ""  # page images are deleted after OCR

        # Check if this page is a flowsheet table with structured rows (oncology or general clinical)
        is_flowsheet = span.report_type in ("ONCOLOGY_FLOWSHEET", "CLINICAL_FLOWSHEET", "VITALS_FLOWSHEET", "ICU_FLOWSHEET", "FLOWSHEET") or "FLOWSHEET" in span.report_type
        table_rows = page_data.get("table_rows", [])

        if is_flowsheet and table_rows and isinstance(table_rows, list):
            # 1. Emit one chunk per row (per date/record)
            for row_idx, row in enumerate(table_rows):
                row_text = str(row) if not isinstance(row, dict) else " | ".join(f"{k}: {v}" for k, v in row.items())
                row_evidence_id = f"{patient_id}__{span.report_id}__page_{page_num}__chunk_{row_idx + 1}"

                # Extract per-row date (distinct from report header date)
                row_result_date = _extract_row_date(row, fallback_date=span.report_date)

                row_entities = normalize_chunk_text(
                    row_text, script=script, base_confidence=confidence, dict_dir=dict_dir
                )
                row_record = EvidenceRecord(
                    evidence_id=row_evidence_id,
                    patient_id=patient_id,
                    report_id=span.report_id,
                    report_type=span.report_type,
                    report_date=span.report_date,
                    result_date=row_result_date,
                    page_number=page_num,
                    raw_text=row_text,
                    source_type=source_type,
                    confidence=confidence,
                    page_image_path=page_img_rel,
                )
                chunks.append(
                    Chunk(
                        evidence_record=row_record,
                        normalized_entities=row_entities,
                        chunk_type="row",
                        metadata={"row_index": row_idx, "result_date": row_result_date},
                    )
                )

            # 2. Plus one chunk for the whole table summary
            summary_evidence_id = f"{patient_id}__{span.report_id}__page_{page_num}__chunk_0"
            summary_entities = normalize_chunk_text(
                raw_text, script=script, base_confidence=confidence, dict_dir=dict_dir
            )
            summary_record = EvidenceRecord(
                evidence_id=summary_evidence_id,
                patient_id=patient_id,
                report_id=span.report_id,
                report_type=span.report_type,
                report_date=span.report_date,
                result_date=span.report_date,  # Summary uses report-level date
                page_number=page_num,
                raw_text=raw_text,
                source_type=source_type,
                confidence=confidence,
                page_image_path=page_img_rel,
            )
            chunks.append(
                Chunk(
                    evidence_record=summary_record,
                    normalized_entities=summary_entities,
                    chunk_type="table_summary",
                )
            )
        else:
            # Default / Prose report case: exactly 1 chunk per page
            evidence_id = f"{patient_id}__{span.report_id}__page_{page_num}__chunk_0"
            entities = normalize_chunk_text(
                raw_text, script=script, base_confidence=confidence, dict_dir=dict_dir
            )
            record = EvidenceRecord(
                evidence_id=evidence_id,
                patient_id=patient_id,
                report_id=span.report_id,
                report_type=span.report_type,
                report_date=span.report_date,
                result_date=span.report_date,  # For prose reports, result_date == report_date
                page_number=page_num,
                raw_text=raw_text,
                source_type=source_type,
                confidence=confidence,
                page_image_path=page_img_rel,
            )
            # each printed lab result is also its own dated evidence record, so a
            # question about one value retrieves and cites that row, and the graph gets it without an LLM.
            lab_rows = parse_lab_rows(raw_text)
            chunks.append(
                Chunk(
                    evidence_record=record,
                    normalized_entities=entities,
                    chunk_type="page",
                    metadata={"parsed_lab_tests": sorted({r["test"] for r in lab_rows})} if lab_rows else None,
                )
            )
            for i, row in enumerate(lab_rows, 1):
                row_text = lab_row_text(row, span.report_date)
                chunks.append(
                    Chunk(
                        evidence_record=EvidenceRecord(
                            evidence_id=f"{patient_id}__{span.report_id}__page_{page_num}__chunk_{i}",
                            patient_id=patient_id,
                            report_id=span.report_id,
                            report_type=span.report_type,
                            report_date=span.report_date,
                            result_date=span.report_date,
                            page_number=page_num,
                            raw_text=row_text,
                            source_type=source_type,
                            confidence=confidence,
                            page_image_path=page_img_rel,
                        ),
                        normalized_entities=[],
                        chunk_type="lab_row",
                        metadata={"lab": row},
                    )
                )

    return chunks


def chunk_patient(
    patient_id: str,
    reports_dir: Optional[Path] = None,
    ocr_dir: Optional[Path] = None,
    evidence_dir: Optional[Path] = None,
    pages_dir: Optional[Path] = None,
    dict_dir: Optional[Path] = None,
) -> List[Chunk]:
    """
    Process all report spans for a patient, generating EvidenceRecords and Chunk records.
    Persists:
    - data/evidence/{patient_id}.json (flat list of EvidenceRecord dicts)
    - data/reports/{patient_id}_chunks.json (list of Chunk dicts with normalized entities)
    """
    if reports_dir is None:
        reports_dir = data_dir() / "reports"
    else:
        reports_dir = Path(reports_dir)

    reports_file = reports_dir / f"{patient_id}.json"
    if not reports_file.exists():
        print(f"Warning: Reports file not found: {reports_file}")
        return []

    try:
        report_spans_data = json.loads(reports_file.read_text(encoding="utf-8"))
    except Exception as e:
        print(f"Error reading reports file {reports_file}: {e}")
        return []

    all_chunks: List[Chunk] = []
    for span_dict in report_spans_data:
        report_chunks = chunk_report(
            patient_id=patient_id,
            report_span=span_dict,
            ocr_dir=ocr_dir,
            pages_dir=pages_dir,
            dict_dir=dict_dir,
        )
        all_chunks.extend(report_chunks)

    # 1. Save evidence records to data/evidence/{patient_id}.json
    evidence_records = [c.evidence_record for c in all_chunks]
    save_evidence_list(patient_id, evidence_records, evidence_dir=evidence_dir)

    # 2. Save full chunk records to data/reports/{patient_id}_chunks.json
    atomic_write_json(reports_dir / f"{patient_id}_chunks.json", [c.to_dict() for c in all_chunks])

    return all_chunks
