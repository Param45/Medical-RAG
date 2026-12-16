"""
Checks on a generated answer, in code (QUALITY_PLAN 5.4).

A 7B paraphrases numbers and dates: it rounds, swaps a value for its reference
range, or invents a date. Every number in a sentence must therefore occur in the
evidence that sentence cites (an uncited sentence: in any retrieved evidence).
The answer eval scores answers with the same functions.
"""

from __future__ import annotations

import re
from typing import Dict, List, Set

_MONTHS = {m: i for i, m in enumerate(
    ["jan", "feb", "mar", "apr", "may", "jun", "jul", "aug", "sep", "oct", "nov", "dec"], 1)}

# "x10^3/uL" and list markers ("1. ") are not values.
_NOT_VALUES = re.compile(r"[x×*]\s*10\s*(?:\^|\*\*)?\s*[0-9³⁶]|^\s*\d+[.)]\s", re.MULTILINE)
_BRACKET = re.compile(r"\[([^\[\]]*)\]")


def _norm_number(tok: str) -> str:
    """'1.10' -> '1.1', '06' -> '6', so equal values compare equal."""
    if "." in tok:
        tok = tok.rstrip("0").rstrip(".")
    return tok.lstrip("0") or "0"


def number_tokens(text: str) -> Set[str]:
    # Digits glued to a preceding letter are names, not values: HER2, T3N0M0, pT1c, C3.
    text = _NOT_VALUES.sub(" ", text or "")
    return {_norm_number(t) for t in re.findall(r"(?<![A-Za-z\d.])\d+(?:\.\d+)?", text)}


def evidence_number_tokens(text: str) -> Set[str]:
    """Numbers in the evidence, plus day/month/4-digit year of every date it contains,
    so an answer writing 2016-12-03 matches evidence that wrote 03-Dec-16."""
    toks = number_tokens(text)
    for d, m, y in re.findall(r"\b(\d{1,2})(?:st|nd|rd|th)?[-/. ]+(\d{1,2}|[A-Za-z]{3,9})[-/., ]+(\d{2,4})\b", text or ""):
        month = _MONTHS.get(m[:3].lower()) if m.isalpha() else int(m)
        year = y if len(y) == 4 else "20" + y
        if month:
            toks |= {_norm_number(d), str(month), year}
    for m, y in re.findall(r"\b([A-Za-z]{3,9})[a-z]*,?\s+(\d{4})\b", text or ""):
        if m[:3].lower() in _MONTHS:
            toks |= {str(_MONTHS[m[:3].lower()]), y}
    return toks


def strip_citations(answer: str) -> str:
    return _BRACKET.sub(" ", answer or "")


def split_sentences(answer: str) -> List[str]:
    """Sentences, each keeping a citation that follows its full stop ("... 11.5. [id]")."""
    parts = re.split(r"(?<=[.!?])\s+(?!\[)|\n+", answer or "")
    return [p for p in parts if p.strip()]


def unsupported_numbers(
    answer: str,
    evidence_text: Dict[str, str],
    question: str = "",
) -> List[Dict[str, object]]:
    """Sentences stating a number or date their evidence does not contain.

    evidence_text maps evidence id -> the text the model was shown for it.
    """
    asked = number_tokens(question)
    every = set().union(*(evidence_number_tokens(t) for t in evidence_text.values())) if evidence_text else set()
    problems = []
    for sentence in split_sentences(answer):
        cited = [c for b in _BRACKET.findall(sentence) for c in re.split(r"[\s,;]+", b) if c in evidence_text]
        support = set().union(*(evidence_number_tokens(evidence_text[c]) for c in cited)) if cited else every
        bad = sorted(number_tokens(strip_citations(sentence)) - asked - support)
        if bad:
            problems.append({"sentence": sentence, "numbers": bad, "cited": cited})
    return problems
