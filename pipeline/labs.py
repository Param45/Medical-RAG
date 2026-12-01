"""
QUALITY_PLAN 2.1, 2.2, 2.5: printed lab results parsed by code, no LLM.

Two printed layouts are read:
- a table row, "HEMOGLOBIN | 11.5 | gm/dl | 12.0-15.0" (Azure's tables; 1.2 gives local OCR
  the same shape);
- a stacked block, the test name, an optional method line, then value, unit and range
  each on its own line (single-test reports).

Each result carries the printed reference range when there is one, and the abnormal flag
comes from that range first, the dictionary second (2.5). Handwritten flowsheets are left to
the LLM: their cells come out of OCR shifted between rows, and a rule would read them wrong.
"""

from __future__ import annotations

import re
from typing import Dict, List, Optional, Tuple

from pipeline.normalize import compute_abnormal_flag, load_lab_reference_ranges, resolve_lab_test_name

_NUM = r"\d+(?:\.\d+)?"
_VALUE = re.compile(rf"^[^\w.]*\s*(?P<v>{_NUM})\s*(?P<f>[HL]|\*)?\s*$", re.I)
_RANGE = re.compile(rf"^(?:(?P<lo>{_NUM})\s*-\s*(?P<hi>{_NUM})|(?P<op><|>|<=|>=|up\s*to)\s*(?P<lim>{_NUM}))$", re.I)
_UNIT = re.compile(r"^(?=.*[a-zµ%])[\w%/µ.\s^×*]{1,20}$", re.I)
_METHOD = re.compile(r"^(?:serum|plasma|blood|urine|edta|whole blood)\b.*\bby\b|^method", re.I)
_TAIL_RANGE = re.compile(rf"^(.*?)\s*({_NUM}\s*-\s*{_NUM})?$")
_HEADER = re.compile(r"test\s*name|observed\s*value|result|parameter|investigation", re.I)


def _range(text: str) -> Optional[Tuple[Optional[float], Optional[float]]]:
    m = _RANGE.match(text.strip())
    if not m:
        return None
    if m.group("lo"):
        return float(m.group("lo")), float(m.group("hi"))
    lim = float(m.group("lim"))
    return (None, lim) if m.group("op").lower() in ("<", "<=", "up to", "upto") else (lim, None)


def printed_range_flag(value: str, ref_range: str) -> Optional[str]:
    """high/low/normal against the range printed on the report, or None if it cannot tell."""
    rng, m = _range(ref_range or ""), re.search(_NUM, str(value or ""))
    if not rng or not m:
        return None
    v, (lo, hi) = float(m.group(0)), rng
    return "low" if lo is not None and v < lo else "high" if hi is not None and v > hi else "normal"


def _row(name: str, value: str, unit: str, ref: str) -> Optional[Dict[str, str]]:
    test = resolve_lab_test_name(name)
    vm = _VALUE.match(value)
    if not test or not vm or _HEADER.search(name):
        return None
    # Without a printed range only a known test counts: echo and chart grids look like rows too.
    if not ref.strip() and test not in load_lab_reference_ranges():
        return None
    v = vm.group("v")
    flag = printed_range_flag(v, ref) or compute_abnormal_flag(test, v) or ""
    return {"test": test, "raw_test": name.strip(), "value": v, "unit": unit.strip(),
            "ref_range": ref.strip(), "flag": flag}


def parse_lab_rows(text: str) -> List[Dict[str, str]]:
    """Printed lab results on a page: test, raw_test, value, unit, ref_range, flag."""
    rows: List[Dict[str, str]] = []
    lines = [line.strip() for line in (text or "").split("\n") if line.strip()]
    for line in lines:  # table rows
        cells = [c.strip() for c in line.split("|")]
        if len(cells) < 3 or not re.search(r"[A-Za-z]{2}", cells[0]):
            continue
        # Local OCR can leave a narrow unit/range gap unsplit: "X 1000 micL 150-450".
        rest = [p for c in cells[2:] for p in _TAIL_RANGE.match(c).groups() if p]
        unit = next((c for c in rest if _UNIT.match(c) and not _range(c)), "")
        ref = next((c for c in rest if _range(c)), "")
        if unit or ref:
            row = _row(cells[0], cells[1], unit, ref)
            if row:
                rows.append(row)
    for i in range(1, len(lines) - 2):  # stacked blocks: name [method] / value / unit / range
        if "|" in lines[i] or not _VALUE.match(lines[i]) or not _UNIT.match(lines[i + 1]) or not _range(lines[i + 2]):
            continue
        back = [b for b in lines[max(0, i - 3):i] if not _METHOD.match(b) and re.search(r"[A-Za-z]{3}", b)]
        if back:
            row = _row(back[-1], lines[i], lines[i + 1], lines[i + 2])
            if row:
                rows.append(row)
    return rows


def lab_row_text(row: Dict[str, str], date: Optional[str]) -> str:
    """The evidence text of one result, as the answer will quote it."""
    ref = f" (reference {row['ref_range']})" if row.get("ref_range") else ""
    flag = f" [{row['flag']}]" if row.get("flag") and row["flag"] != "normal" else ""
    when = f" on {date}" if date else ""
    return f"{row['raw_test']}: {row['value']} {row['unit']}{ref}{flag}{when}".replace("  ", " ")


def lab_row_triples(row: Dict[str, str], date: Optional[str]) -> List[Dict]:
    """The graph facts of one parsed result, in the extractor's triple shape."""
    return [{"subject_label": "Report", "subject_name": "", "relation": "HAS_RESULT",
             "object_label": "LabResult", "object_name": row["test"],
             "properties": {"value": row["value"], "unit": row["unit"], "date": date or "",
                            "ref_range": row.get("ref_range", "")}}]
