"""
Keyword search over a patient's evidence records (QUALITY_PLAN 4.2).

Okapi BM25 in pure Python: no embeddings, no model, a few milliseconds per question
for a patient's few dozen pages. Used where the answer must come from the record
text itself: the graph engine's fallback in place of model-written Cypher, source
passages next to graph facts, and passage choice inside long pages.
"""

from __future__ import annotations

import math
import re
from collections import Counter
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Tuple

# Words too common in clinical prose to identify a document.
_STOPWORDS = {
    "the", "and", "for", "are", "was", "were", "has", "have", "had", "did", "does",
    "what", "which", "when", "where", "any", "all", "other", "my", "me", "i", "is",
    "in", "on", "of", "to", "a", "an", "it", "its", "been", "being", "from", "that",
    "this", "these", "those", "there", "about", "documented", "record", "records",
    "report", "reports", "patient", "please", "tell", "show", "list", "give",
    "apart", "besides", "also", "after", "before", "with", "status", "found",
}

# Patients ask in lay words; reports are written in clinical ones. Without this,
# "has my cancer come back" shares no vocabulary with "Recurrent carcinoma" and the
# report holding the answer is never shortlisted.
LAY_TO_CLINICAL = {
    "come back": ("recurrent", "recurrence", "relapse"),
    "came back": ("recurrent", "recurrence", "relapse"),
    "return": ("recurrent", "recurrence"),
    "returned": ("recurrent", "recurrence"),
    "spread": ("metastasis", "metastatic", "metastases"),
    "spreading": ("metastasis", "metastatic"),
    "lump": ("mass", "nodule", "lesion"),
    "other conditions": ("comorbid", "history", "known case"),
    "other medical conditions": ("comorbid", "history", "known case"),
    "conditions": ("comorbid", "diagnosis", "known case"),
    "surgery": ("mastectomy", "lumpectomy", "excision", "operative"),
    "operation": ("mastectomy", "lumpectomy", "excision"),
    "sugar": ("glucose",),
    "kidney": ("renal", "creatinine"),
    "liver": ("hepatic", "sgot", "sgpt"),
}


def query_terms(question: str, min_len: int = 3) -> set:
    """Distinctive words from the question, expanded with clinical equivalents."""
    q = (question or "").lower()
    words = re.findall(r"[a-z0-9][a-z0-9\-/]{%d,}" % (min_len - 1), q)
    terms = {w for w in words if w not in _STOPWORDS}

    for lay, clinical in LAY_TO_CLINICAL.items():
        if lay in q or lay in terms:
            terms.update(clinical)

    return terms


def tokenize(text: str) -> List[str]:
    """Lowercase word tokens, cut to 6 letters so metastasis/metastases/metastatic
    and recurrent/recurrence meet. Numbers are kept whole."""
    text = re.sub(r"\bher[\s\-/]*2\b", "her2", (text or "").lower())  # OCR writes "Her 2 neu"
    return [t if t.isdigit() else t[:6] for t in re.findall(r"[a-z0-9]+", text)]


class BM25:
    def __init__(self, docs: Iterable[str], k1: float = 1.5, b: float = 0.75):
        self.tfs = [Counter(tokenize(d)) for d in docs]
        self.lens = [sum(tf.values()) for tf in self.tfs]
        self.avg = (sum(self.lens) / len(self.lens)) if self.lens else 0.0
        df = Counter(t for tf in self.tfs for t in tf)
        n = len(self.tfs)
        self.idf = {t: math.log(1 + (n - c + 0.5) / (c + 0.5)) for t, c in df.items()}
        self.k1, self.b = k1, b

    def scores(self, query_tokens: Iterable[str]) -> List[float]:
        q = set(query_tokens)
        out = []
        for tf, length in zip(self.tfs, self.lens):
            s = 0.0
            for t in q:
                f = tf.get(t)
                if f:
                    norm = self.k1 * (1 - self.b + self.b * length / (self.avg or 1))
                    s += self.idf[t] * f * (self.k1 + 1) / (f + norm)
            out.append(s)
        return out


def question_tokens(question: str) -> List[str]:
    # Two letters is enough here: ER, PR, Hb and CT are the words that matter.
    return tokenize(" ".join(query_terms(question, min_len=2)))


_DATE_LINE = re.compile(r"\b\d{1,2}[-/.][0-9A-Za-z]{1,9}[-/.]\d{2,4}\b|\b\d{4}-\d{2}-\d{2}\b")


def select_passage(text: str, question: str, limit: int = 1000) -> str:
    """The parts of a long page that bear on the question, within `limit` chars.

    Keeps the page's first lines (report title, date), lines holding a date, and a
    window around every line that matches the question. The window runs further
    down than up because local OCR splits table rows into fragments and a value
    lands a few lines after its label. Gaps are marked with an ellipsis. Pages
    within the limit, and pages with no match, come back as before (head cut).
    """
    flat = " ".join((text or "").split())
    if len(flat) <= limit:
        return flat
    lines = [ln.strip() for ln in (text or "").splitlines() if ln.strip()]
    q = set(question_tokens(question))
    strength = {i: len(q & set(tokenize(ln))) for i, ln in enumerate(lines)}
    hits = sorted((i for i, s in strength.items() if s), key=lambda i: -strength[i])
    if not hits:
        return flat[:limit]

    # Add groups in priority order while they fit; print in page order.
    groups = [range(min(3, len(lines)))]
    groups += [range(max(0, i - 2), min(len(lines), i + 7)) for i in hits]
    groups += [[i] for i, ln in enumerate(lines) if _DATE_LINE.search(ln)]
    keep: set = set()
    used = 0
    for g in groups:
        new = [i for i in g if i not in keep]
        cost = sum(len(lines[i]) + 1 for i in new)
        if used + cost <= limit:
            keep.update(new)
            used += cost

    out, prev = [], -1
    for i in sorted(keep):
        if prev >= 0 and i != prev + 1:
            out.append("…")
        out.append(lines[i])
        prev = i
    return " ".join(out)


_INDEX_CACHE: Dict[Tuple[str, float], Tuple[List[Any], BM25]] = {}


def _patient_index(patient_id: str, evidence_dir: Optional[Path]) -> Tuple[List[Any], BM25]:
    from pipeline.evidence_store import get_default_evidence_dir, load_evidence

    path = Path(evidence_dir or get_default_evidence_dir()) / f"{patient_id}.json"
    key = (str(path), path.stat().st_mtime if path.exists() else 0.0)
    if key not in _INDEX_CACHE:
        records = load_evidence(patient_id, evidence_dir)
        _INDEX_CACHE[key] = (records, BM25(r.raw_text for r in records))
    return _INDEX_CACHE[key]


def attach_source_text(facts: List[Dict[str, Any]], limit: int = 300) -> List[Dict[str, Any]]:
    """Append to each bare graph fact the lines of its evidence record that match it
    (QUALITY_PLAN 4.3), so the answer can explain it and its numbers can be checked
    against the record. Facts that already are record text are left alone."""
    for f in facts:
        pid, ev = f.get("patient_id"), f.get("evidence_id")
        # Summary lines (3.2) were checked against their page at build time.
        if not pid or not ev or f.get("retrieval") in ("bm25", "summary") or "source_text" in f:
            continue
        try:
            records, _ = _patient_index(pid, None)
        except OSError:
            continue
        raw = next((r.raw_text for r in records if r.evidence_id == ev), "")
        if raw:
            f["source_text"] = select_passage(raw, f.get("text") or "", limit)
            f["fact_text"] = f.get("text") or ""
            f["text"] = f"{f.get('text') or ''}\nSource text: {f['source_text']}"
    return facts


def search_evidence(
    question: str,
    patient_id: str,
    k: int = 3,
    evidence_dir: Optional[Path] = None,
) -> List[Dict[str, Any]]:
    """Top-k evidence records for the question, as facts in the common contract."""
    records, index = _patient_index(patient_id, evidence_dir)
    scores = index.scores(question_tokens(question))
    ranked = sorted((i for i, s in enumerate(scores) if s > 0), key=lambda i: -scores[i])[:k]
    return [{
        "text": records[i].raw_text,
        "patient_id": patient_id,
        "evidence_id": records[i].evidence_id,
        "confidence": records[i].confidence,
        "report_type": records[i].report_type,
        "report_date": records[i].report_date,
        "result_date": records[i].result_date,
        "source_type": records[i].source_type,
        "retrieval": "bm25",
        "score": round(scores[i], 3),
    } for i in ranked]
