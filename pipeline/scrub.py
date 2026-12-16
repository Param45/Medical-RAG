"""
QUALITY_PLAN 7.2: scrub identity fields from OCR text before anything downstream reads it.

1. A labelled identity field ("Patient Name", "W/O", "F/H Name", "UHID", "IRCH No",
   "Hosp. Reg. No.", "Phone", "Address", ...) has the rest of its cell on the same line
   replaced with [REDACTED]. An age/sex that shares the name cell is kept.
2. A titled name ("Mrs. X Y", "Smt X") is redacted wherever it is written, and so is a
   name-shaped line at the top of a page when the next line carries an id (handwritten
   notes often open with name, then hospital numbers).
3. The words of every name found by 1 or 2 are redacted on all of the patient's pages, which
   catches forms that print the labels in one block and the values in another.
4. Mobile numbers, id codes ("RT-DI-100360", "HPR-1417588") and digit runs of 8 or more are
   redacted anywhere. Six-digit runs stay: platelet counts look like that.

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
               r"|^\s*name\b(?!\s+of\b)|(?<=\|)\s*name\b(?!\s+of\b)|\b[wd]/o\b|\bf/h\b|\bhusband\b"
               r"|नाम(?=[\s:|]|$)")  # Hindi forms: नाम = name
# Hindi पता = address, दूरभाष = phone; "Vill.", "Teh.", "Distt." open an address ("P.O." is left: per oral).
_ID_LABEL = (r"\buhid(?:\s*no)?|\birch\s*no|\bhosp\.?\s*reg\.?\s*no|\breg\.?\s*no|\bcr\.?\s*no|\bmrd\s*no"
             r"|\b[io]pd\s*no|\bphone(?:\s*no)?|\bmobile(?:\s*no)?|\bmob\.?\s*no|\bcontact\s*no|\baddress"
             r"|पता(?=[\s:|])|दूरभाष|\bvill(?:age)?\b\.?|\bteh(?:sil)?\.|\bdistt\.|\bdistrict\b"
             r"|\bd\.?o\.?b\b\.?|\bdate\s+of\s+birth")  # not "Dist.": RED CELL DIST. WIDTH
_LABEL = re.compile(rf"(?P<name>{_NAME_LABEL})|(?P<id>{_ID_LABEL})", re.I)
_SEP = re.compile(r"[\s:|.\-]*")
# A value cell ends at a cell border, a gap, or the next field's label.
_STOP = re.compile(rf"\||\s{{2,}}|\b(?:age|sex|date|ward|unit|bed|dept|department|consultant|diagnosis|doctor|dr\.)\b"
                   rf"|लिंग|आयु|पुत्र|{_NAME_LABEL}|{_ID_LABEL}", re.I)
_AGE_SEX = re.compile(r"\s*(\d{1,3}\s*(?:y(?:rs?|ears?)?\.?)?\s*/?\s*[MF]?\b)\s*", re.I)
# "Mr"/"Ms" are left out: MR and MS are also mitral regurgitation and stenosis.
_TITLED = re.compile(r"\b(?:mrs|smt|shri|sri|kumari)\b\.?\s*((?:[A-Z][A-Za-z]+\.?\s?){1,3})", re.I)
_MOBILE = re.compile(r"(?<!\d)(?:\+?91[\s\-]?)?[6-9]\d{4}[\s\-]?\d{5}(?!\d)")
# An id code keeps its prefix ("HPR-[REDACTED]"): the prefix says what kind of record it was.
# "100-28-1097": the record number a printout footer carries (not a date or a range).
_ID = re.compile(r"(?P<prefix>\b[A-Z]{1,4}(?:\s?-\s?[A-Z]{1,4})*\s?-\s?)\d{5,}\b|(?<![\d.])\d{8,}(?![\d.])"
                 r"|(?<![\d\-/])\d{3}-\d{2}-\d{4}(?![\d\-/])")
_HEAD_NAME = re.compile(r"^[A-Za-z]{3,}(?:\s+[A-Za-z]{2,}){0,2}$")
_ID_LINE = re.compile(rf"{_ID.pattern}|/\s?\d{{2}}\s?/\s?[MF1]\b")
_HEAD_NUMBER = re.compile(r"(?<![\d./])\d{5,}(?![\d./])")
_AGE_SEX_LABEL = re.compile(r"(?:age|sex|लिंग|आयु)\b|\d{1,3}\s*y", re.I)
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
    first = {}
    for num, text in pages.items():
        all_lines = (text or "").split("\n")
        filled = [i for i, line in enumerate(all_lines) if line.strip()]
        head = filled[:4]
        for i, j in zip(head, head[1:]):
            if _HEAD_NAME.match(all_lines[i].strip()) and _ID_LINE.search(all_lines[j]):
                names |= _name_words(all_lines[i])
                for k in head:  # the header block's hospital numbers go too
                    all_lines[k] = _HEAD_NUMBER.sub(REDACTED, all_lines[k])
        # A name label alone on its line, a name-shaped line, then the age/sex field (Hindi forms).
        for i, j, k in zip(filled, filled[1:], filled[2:]):
            m = _LABEL.match(all_lines[i].strip())
            if (m and m.group("name") and _SEP.fullmatch(all_lines[i].strip(), m.end())
                    and _HEAD_NAME.match(all_lines[j].strip().rstrip(".")) and _AGE_SEX_LABEL.match(all_lines[k].strip())):
                names |= _name_words(all_lines[j])
        first[num] = "\n".join(_redact_line(line, names) for line in all_lines)
    return {num: scrub_text(text, names) for num, text in first.items()}


def scrub_text(text: str, names: Iterable[str]) -> str:
    """Redact known name words, mobile numbers and id codes."""
    text = _ID.sub(lambda m: (m.group("prefix") or "") + REDACTED, _MOBILE.sub(REDACTED, text or ""))
    words = sorted(set(names), key=len, reverse=True)
    if words:
        text = re.sub(r"\b(?:" + "|".join(map(re.escape, words)) + r")\b", REDACTED, text, flags=re.I)
    return text
