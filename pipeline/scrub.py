"""
QUALITY_PLAN 7.2: scrub identity fields from OCR text before anything downstream reads it.

1. A labelled identity field ("Patient Name", "W/O", "F/H Name", "UHID", "IRCH No",
   "Hosp. Reg. No.", "Phone", "Address", ...) has the rest of its cell on the same line
   replaced with [REDACTED]. An age/sex that shares the name cell is kept.
2. A titled name ("Mrs. X Y", "Smt X") is redacted wherever it is written.
3. The words of every name found by 1 or 2 are redacted on all of the patient's pages, which
   catches forms that print the labels in one block and the values in another.
4. Indian mobile numbers are redacted anywhere.

Left alone on purpose: "c/o" and "s/o" (here mostly "complains of" and "suggestive of"),
"Test Name"/"Drug Name", and a value on the line after a bare label (on these forms that
line is usually the next label or "Age/Sex").

ponytail: label rules, not NER. A name never written next to a label or a title on any page
of the patient survives; upgrade to a local NER pass if the upload eval shows leaks.
"""

from __future__ import annotations

import re
from typing import Dict, Iterable, Set

REDACTED = "[REDACTED]"

# A bare "Name" counts only at the start of a line or cell: "Test Name" and "Drug Name" are not people.
_NAME_LABEL = (r"(?:patient'?s?|\bpt\.?|client'?s?|f/h|husband'?s?|father'?s?|guardian'?s?)\s*name"
               r"|^\s*name\b(?!\s+of\b)|(?<=\|)\s*name\b(?!\s+of\b)|\b[wd]/o\b|\bf/h\b|\bhusband\b")
_ID_LABEL = (r"\buhid(?:\s*no)?|\birch\s*no|\bhosp\.?\s*reg\.?\s*no|\breg\.?\s*no|\bcr\.?\s*no|\bmrd\s*no"
             r"|\b[io]pd\s*no|\bphone(?:\s*no)?|\bmobile(?:\s*no)?|\bmob\.?\s*no|\bcontact\s*no|\baddress")
_LABEL = re.compile(rf"(?P<name>{_NAME_LABEL})|(?P<id>{_ID_LABEL})", re.I)
_SEP = re.compile(r"[\s:|.\-]*")
# A value cell ends at a cell border, a gap, or the next field's label.
_STOP = re.compile(rf"\||\s{{2,}}|\b(?:age|sex|date|ward|unit|bed|dept|department|consultant|diagnosis|doctor|dr\.)\b"
                   rf"|{_NAME_LABEL}|{_ID_LABEL}", re.I)
_AGE_SEX = re.compile(r"\s*(\d{1,3}\s*(?:y(?:rs?|ears?)?\.?)?\s*/?\s*[MF]?\b)\s*", re.I)
# "Mr"/"Ms" are left out: MR and MS are also mitral regurgitation and stenosis.
_TITLED = re.compile(r"\b(?:mrs|smt|shri|sri|kumari)\b\.?\s*((?:[A-Z][A-Za-z]+\.?\s?){1,3})", re.I)
_MOBILE = re.compile(r"(?<!\d)(?:\+?91[\s\-]?)?[6-9]\d{4}[\s\-]?\d{5}(?!\d)")
_TITLES = {"mrs", "smt", "shri", "sri", "late", "kumari", "miss", "master", "baby", "the", "and", "mr", "ms"}
# Words a form prints near a name label that are not a name.
_FORM_WORDS = {"age", "sex", "date", "ward", "unit", "bed", "dept", "department", "consultant", "diagnosis",
               "doctor", "patient", "name", "male", "female", "years", "yrs", "hospital", "registration",
               "reg", "no", "address", "phone", "mobile", "relation", "signature", "religion", "occupation"}


def _name_words(value: str) -> Set[str]:
    words = re.findall(r"[A-Za-z]{3,}", value.replace(REDACTED, ""))
    return {w.lower() for w in words} - _TITLES - _FORM_WORDS


def _redact_line(line: str, names: Set[str]) -> str:
    out, pos = [], 0
    for m in _LABEL.finditer(line):
        if m.start() < pos:
            continue
        start = _SEP.match(line, m.end()).end()
        stop = _STOP.search(line, start)
        end = stop.start() if stop else len(line)
        if m.group("name"):
            keep = _AGE_SEX.match(line, start)
            if keep and keep.group(1).strip():
                start = keep.end()
            words = _name_words(line[start:end])
            if not words:
                continue
            names |= words
        elif not re.search(r"\w", line[start:end].replace(REDACTED, "")):
            continue
        out.append(line[pos:start] + REDACTED + (" " if end < len(line) and not line[end].isspace() else ""))
        pos = end
    line = "".join(out) + line[pos:]
    for m in _TITLED.finditer(line):
        names |= _name_words(m.group(1))
    return line


def scrub_pages(pages: Dict[int, str]) -> Dict[int, str]:
    """Scrub one patient's pages (page number -> text); names found on any page are redacted on all."""
    names: Set[str] = set()
    first = {num: "\n".join(_redact_line(line, names) for line in (text or "").split("\n"))
             for num, text in pages.items()}
    return {num: scrub_text(text, names) for num, text in first.items()}


def scrub_text(text: str, names: Iterable[str]) -> str:
    """Redact known name words and mobile numbers."""
    text = _MOBILE.sub(REDACTED, text or "")
    words = sorted(set(names), key=len, reverse=True)
    if words:
        text = re.sub(r"\b(?:" + "|".join(map(re.escape, words)) + r")\b", REDACTED, text, flags=re.I)
    return text
