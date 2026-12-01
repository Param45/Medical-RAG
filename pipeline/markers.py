"""
QUALITY_PLAN 2.3: receptor status (ER, PR, HER2, Ki-67) and TNM stage read by code, no LLM.

Polarity comes from what is written, by rule:
- a word or sign ("positive", "-ve", "ER+") as written;
- an Allred score for ER/PR: 3/8 to 8/8 positive, 0/8 to 2/8 negative;
- a HER2 IHC score: 0 and 1+ negative, 2+ equivocal, 3+ positive.

The score is kept beside the polarity ("negative (1+)"), so the HER2-polarity bug class
(1+ written up as positive) cannot recur where the parser reads the page. Names are matched
the way these records write them, OCR slips included ("Her 2 neu", "He-2-neu", "Tlc NO Mx").
A marker named without a result ("ER, PR, Her 2 on biopsy") gives nothing.
"""

from __future__ import annotations

import re
from typing import Dict, List, Optional

_WORD = r"[\s:=\-–]*(?P<word>(?i:positive|negative|\+\s*ve|-\s*ve))\b(?:\s*\((?P<detail>[^)\n]{1,25})\))?"
# A sign followed by a digit or a word is a separator ("PR -8/8", "Receptor - Positive").
_SIGN = r"[ \t]*(?P<sign>[+-])(?![ \t]*[\dA-Za-z])"

_MARKERS = {
    # ER/PR in capitals only: "er"/"pr" occur inside words; "PR-78 min" (pulse) has no valid score.
    "ER": (r"\bER\b|(?i:\bo?estrogen\s+receptors?)", r"\d\s*/\s*8"),
    "PR": (r"\bPR\b|(?i:\bprogesterone\s+receptors?)", r"\d\s*/\s*8"),
    "HER2": (r"(?i:\bH[ae]r?[\s-]*[2z](?:[\s-]*/?[\s-]*neu)?(?:\s+receptors?)?)", r"[0-3]\s*\+|\b0\b"),
}
_KI67 = re.compile(r"(?i:\bKi[\s-]*67)[^\d\n]{0,30}?(\d+(?:\s*-\s*\d+)?\s*%)")

_TNM = re.compile(
    r"(?<![A-Za-z])(?P<pre>[pcyrPCYR])?\s*\(?\s*T\s*(?P<t>is|[0-4lI])(?P<ts>[a-d])?\s*,?\s*"
    r"N\s*(?P<n>[0-3oOlI]|[xX])(?P<ns>[a-c])?\s*,?\s*M\s*(?P<m>[01oOxX])(?![A-Za-z0-9])"
)
_YEAR_AFTER = re.compile(r"\W{0,4}((?:19|20)\d{2})\b")


def _score_polarity(marker: str, score: str) -> str:
    digits = re.sub(r"\s", "", score)
    if marker == "HER2":
        return {"0": "negative", "1+": "negative", "2+": "equivocal", "3+": "positive"}.get(digits, "")
    return "positive" if int(digits.split("/")[0]) >= 3 else "negative"


def parse_biomarkers(text: str) -> List[Dict[str, str]]:
    """Receptor results on a page: [{"marker", "value", "polarity"}], value like 'negative (1+)'."""
    found: Dict[tuple, Dict[str, str]] = {}
    for marker, (name, score_re) in _MARKERS.items():
        value_re = re.compile(rf"(?:{name})(?:{_WORD}|{_SIGN}|[\s:=\-–]*(?P<score>{score_re}))")
        for m in value_re.finditer(text or ""):
            score = (m.group("score") or "").replace(" ", "")
            detail = (m.group("detail") or "").strip()
            if m.group("word"):
                polarity = "positive" if m.group("word").lower().startswith(("pos", "+")) else "negative"
            elif m.group("sign"):
                polarity = "positive" if m.group("sign") == "+" else "negative"
            else:
                polarity = _score_polarity(marker, score)
            if not polarity:
                continue
            shown = score or detail
            found[(marker, polarity)] = {"marker": marker, "polarity": polarity,
                                         "value": f"{polarity} ({shown})" if shown else polarity}
    for m in _KI67.finditer(text or ""):
        value = re.sub(r"\s", "", m.group(1))
        found[("Ki-67", value)] = {"marker": "Ki-67", "polarity": "", "value": value}
    return list(found.values())


def parse_tnm(text: str) -> List[Dict[str, str]]:
    """TNM stages on a page: [{"t", "n", "m", "code", "year"}]; year when one is written right after."""
    fix = str.maketrans({"o": "0", "O": "0", "l": "1", "I": "1"})
    out: Dict[str, Dict[str, str]] = {}
    for m in _TNM.finditer(text or ""):
        t = (m.group("pre") or "").lower() + "T" + m.group("t").translate(fix) + (m.group("ts") or "").lower()
        n = "N" + m.group("n").translate(fix).replace("X", "x") + (m.group("ns") or "").lower()
        mm = "M" + m.group("m").translate(fix).replace("X", "x")
        year = _YEAR_AFTER.match(text, m.end())
        out[t + n + mm] = {"t": t, "n": n, "m": mm, "code": t + n + mm, "year": year.group(1) if year else ""}
    return list(out.values())


def canonical_marker(name: str) -> Optional[str]:
    """ER / PR / HER2 / Ki-67 for a marker name as the LLM writes it ("Estrogen receptor (ER)")."""
    name = (name or "").strip()
    if re.match(r"(?i:ki[\s-]*67)", name):
        return "Ki-67"
    for marker, (pattern, _) in _MARKERS.items():
        if re.match(pattern, name) or re.match(pattern, name.upper()):
            return marker
    return None


def marker_triples(text: str, date: Optional[str]) -> List[Dict]:
    """The page's biomarker and TNM facts, in the extractor's triple shape."""
    triples = [{"subject_label": "Report", "subject_name": "", "relation": "HAS_BIOMARKER",
                "object_label": "Biomarker", "object_name": b["marker"],
                "properties": {"marker": b["marker"], "value": b["value"], "date": date or ""}}
               for b in parse_biomarkers(text)]
    triples += [{"subject_label": "Report", "subject_name": "", "relation": "HAS_STAGING",
                 "object_label": "Staging", "object_name": s["code"],
                 "properties": {"t": s["t"], "n": s["n"], "m": s["m"], "date": s["year"] or date or ""}}
                for s in parse_tnm(text)]
    return triples
