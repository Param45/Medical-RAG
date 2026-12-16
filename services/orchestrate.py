"""
Medical Records RAG Demo — Retrieval Orchestration & Answer Generation (SRS §8)

One patient, one clinical view: `stream_patient_answer(question, patient_id, history)` retrieves
with the deployment's engine (GraphRAG or PageIndex) and streams the answer sentence by sentence,
each checked against the evidence it cites before it is sent (SRS FR-8.1.1–FR-8.2.3,
ENGINE_API_PLAN §6.4). `answer_question` collects the same stream for the eval.

Maps to BUILD_GUIDE Task 4.1.
"""

import os
from pathlib import Path
import re
import sys
import time
from typing import Any, Dict, Iterator, List, Optional, Set, Tuple
from dotenv import load_dotenv

# Ensure project root is in sys.path
_ROOT_DIR = Path(__file__).resolve().parent.parent
if str(_ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(_ROOT_DIR))

# Ensure UTF-8 stdout on Windows
if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")

load_dotenv()

from core.llm_client import chat
from core.patients import get_display_label
from core.answer_check import unsupported_numbers
from core.engine import get_engine
from core.search import BM25, question_tokens, select_passage, tokenize
from pipeline.evidence_store import LOW_CONFIDENCE
# An engine's deploy folder (scripts/split_engines.py) ships only its own backend.
try:
    import graph_backend.retrieve as graph_retriever
except ModuleNotFoundError as e:
    if e.name != "graph_backend":
        raise
try:
    import pageindex_backend.retrieve as pageindex_retriever
except ModuleNotFoundError as e:
    if e.name != "pageindex_backend":
        raise

MEDICAL_DISCLAIMER = (
    "Disclaimer: This information is retrieved directly from documented medical records "
    "and does not constitute medical advice or clinical diagnosis."
)


def extract_and_filter_citations(
    answer_text: str,
    valid_evidence_ids: Set[str],
) -> Tuple[str, List[str]]:
    """
    Grounding check (SRS FR-8.2.2):
    Extracts citation markers like `[patient_a__report_0001__page_1__chunk_0]` from answer text,
    verifies them against the set of evidence IDs present in retrieved facts,
    and returns the cleaned answer text and list of valid cited evidence IDs in appearance order.
    """
    if not answer_text:
        return "", []

    # Bracketed evidence ids, e.g. [patient_a__report_0001__page_1__chunk_0].
    # The evidence block labels each fact "[Citation ID: <id>]", and the model often
    # copies that wording, so a bare-id-only pattern silently discarded valid
    # citations: two answers reported 0 citations while quoting real ids. Optional
    # label and multiple ids per bracket are both accepted.
    # Scan each bracketed span and keep every token that is a known evidence id.
    # This accepts a bare id, a labelled one, and several ids listed in one bracket.
    bracket_pattern = re.compile(r"\[([^\[\]]*)\]")

    found_citations: List[str] = []
    seen_valid: Set[str] = set()

    # No length rule: membership in valid_evidence_ids is the filter, so label words
    # like "Citation" fall out on their own and short ids still match.
    id_token = re.compile(r"[a-zA-Z0-9_\-]+")

    def keep_valid(bracket: "re.Match[str]") -> str:
        tokens = id_token.findall(bracket.group(1))
        valid = [c for c in tokens if c in valid_evidence_ids]
        for cid in valid:
            if cid not in seen_valid:
                seen_valid.add(cid)
                found_citations.append(cid)
        if not any("__" in c for c in tokens):
            return bracket.group(0)  # not a citation, e.g. "[sic]"
        # An invented id is removed rather than shown as a source (QUALITY_PLAN 5.4a).
        return f"[{', '.join(dict.fromkeys(valid))}]" if valid else ""

    cleaned = bracket_pattern.sub(keep_valid, answer_text)
    return re.sub(r"[ \t]+([.,;:])", r"\1", cleaned), found_citations


# Character budget for the evidence block (~1.6k tokens). On CPU, reading the prompt
# is most of an answer's time, and a 7B misses facts in the middle of a long one;
# ranking (below) puts the best evidence inside this budget instead.
FACTS_BLOCK_BUDGET = 6000
# Per-fact cap; long pages are cut to the lines that match the question.
FACT_CHARS = 1000

# Questions about change over time read evidence in date order, not by relevance.
_CHRONOLOGICAL = re.compile(
    r"trend|over time|improv|progress|timeline|history|chang|sequence|so far|when", re.IGNORECASE)


def build_facts_block(
    facts: List[Dict[str, Any]],
    budget: int = FACTS_BLOCK_BUDGET,
    question: str = "",
) -> str:
    return render_facts(facts, budget, question)[0]


_LABEL = re.compile(r"\bE(\d+)\b")


def resolve_labels(answer_text: str, label_to_id: Dict[str, str]) -> str:
    """Rewrite the model's [E1] / [E1, E3] citations to real evidence ids.

    A 7B copies "E3" reliably and a 40-character id often not. Unknown labels are
    dropped, and a bracket left with no valid label is removed. Brackets with no
    E-label (a full id the model copied anyway) are left for the id filter.
    """
    def sub(m: "re.Match[str]") -> str:
        labels = _LABEL.findall(m.group(1))
        if not labels:
            return m.group(0)
        ids = list(dict.fromkeys(label_to_id[f"E{n}"] for n in labels if f"E{n}" in label_to_id))
        return f"[{', '.join(ids)}]" if ids else ""

    text = re.sub(r"\[([^\[\]]*)\]", sub, answer_text or "")
    return re.sub(r"[ \t]+([.,;:])", r"\1", text)  # tidy "claim ." left by a dropped label


def _low_confidence(fact: Dict[str, Any]) -> bool:
    try:
        return float(fact.get("confidence", 1.0)) < LOW_CONFIDENCE
    except (TypeError, ValueError):
        return False


def render_facts(
    facts: List[Dict[str, Any]],
    budget: int = FACTS_BLOCK_BUDGET,
    question: str = "",
) -> Tuple[str, Dict[str, str]]:
    """
    Render retrieved facts for the answer prompt within a character budget, labelled
    [E1]..[En]. Returns the block and the label -> evidence id map.

    The budget is shared equally between the patients present, because truncating
    the joined block from the tail used to drop the last patient's evidence almost
    entirely in cohort mode — a two-patient comparison answered from one patient.
    With a question, each patient's facts are ranked by BM25 (date order is kept
    for questions about change over time) and long pages are cut to the matching
    lines; a fact that does not fit is skipped so a shorter one can still go in.
    """
    order: List[str] = []
    by_patient: Dict[str, List[Dict[str, Any]]] = {}
    for f in facts:
        p_id = f.get("patient_id") or "unknown"
        if p_id not in by_patient:
            by_patient[p_id] = []
            order.append(p_id)
        by_patient[p_id].append(f)

    if not order:
        return "", {}

    per_patient = max(1, budget // len(order))
    blocks: List[str] = []
    labels: Dict[str, str] = {}  # evidence id -> label; a repeated id keeps its label

    rank = bool(question) and not _CHRONOLOGICAL.search(question)

    for p_id in order:
        used = 0
        p_label = get_display_label(p_id)
        p_facts = by_patient[p_id]
        if rank:
            scores = BM25(f.get("text") or "" for f in p_facts).scores(question_tokens(question))
            p_facts = [f for _, f in sorted(zip(scores, p_facts), key=lambda pair: -pair[0])]
        for f in p_facts:
            ev_id = f.get("evidence_id") or "N/A"
            label = labels.get(ev_id) or f"E{len(labels) + 1}"
            snippet = select_passage(f.get("text") or "", question, FACT_CHARS)
            caution = " (low legibility: values may be misread)" if _low_confidence(f) else ""
            line = f"[{label}] Patient: {p_label} ({p_id}){caution}\n\"{snippet}\"\n"
            if used + len(line) > per_patient and used > 0:
                continue
            labels[ev_id] = label
            blocks.append(line)
            used += len(line)

    return "\n".join(blocks), {lab: ev for ev, lab in labels.items() if ev != "N/A"}


NOT_DOCUMENTED = "Not documented in the available records."

SYSTEM_PROMPT = (
    "You are an expert clinical documentation assistant. "
    "Your task is to answer the user's question about one patient using ONLY the provided facts.\n\n"
    "STRICT REQUIREMENTS:\n"
    "1. Answer ONLY based on the facts provided below. Do not invent, extrapolate, or assume facts not explicitly stated. "
    "A drug or treatment named only in a protocol, plan or recommendation was planned, not given: say it was "
    "planned or recommended, and say it was given only where the evidence records it as given or administered.\n"
    "2. Answer every part of the question the evidence covers. For a part it does not cover, say "
    "'Not documented in the available records' for that part. Only if nothing in the evidence answers "
    "the question, reply just 'Not documented in the available records.' If the question names a "
    "test, scan, drug or procedure, answer only from evidence that names that same one; never give "
    "the result of a different test in its place.\n"
    "3. Ground every factual claim with an inline citation: the label of the evidence it comes from, "
    "in square brackets, e.g. [E2] or [E1, E4]. Place it directly after the claim.\n"
    "4. If the question appears to ask for clinical advice, disease prognosis, or treatment recommendations, "
    "answer strictly with what is documented in the records; do not give advice.\n"
    "5. PRE-COMPUTED DETERMINISTIC FACTS: When a retrieved fact contains a pre-computed numerical result, "
    "cycle count, trend direction, or suggested/performed test list (e.g., 'Completed 4 of 8 cycles, 4 remaining' "
    "or 'Trend: improving'), state that number, count, and trend EXACTLY as provided. "
    "Do NOT recount, recompute, or verify the arithmetic — the computation has already been done deterministically.\n"
    "6. NUMBERS: Copy every number, unit and date exactly as written in the evidence. "
    "Do not round, convert or recompute them. If you use a fact marked 'low legibility', "
    "say that its values may be misread.\n"
    # Phase 7 (ENGINE_API_PLAN §7.7): "The reader is clinical staff. Be concise" made the local 7B reply
    # "Not documented" over evidence that answered (recall 0.38); this wording measured 0.59-0.62.
    "7. STYLE: The reader is the patient. Use plain language and explain each medical term, "
    "staging code or abbreviation in a few simple words, without changing any fact.\n"
)
# Only with history: present on every question, it too pushed the 7B to refuse (§7.7).
HISTORY_RULE = ("8. Earlier turns of the conversation are context for what the latest question refers to; "
                "every claim still comes from the evidence below.\n")

# The answer prompt carries the last two exchanges of the conversation (ENGINE_API_PLAN §6.4);
# more would slow every answer on CPU.
HISTORY_MESSAGES = 4
HISTORY_CHARS = 600

Sentence = Dict[str, Any]  # {"text": str without citations, "citations": [evidence ids]}
_CITATION = re.compile(r"\s*\[[^\[\]]*__[^\[\]]*\]")  # a bracket holding an evidence id ("__" separates its parts)


def _sentence(text: str, valid_evidence_ids: Set[str]) -> Optional[Sentence]:
    """A checked sentence as it is sent: citations kept apart, not in the text (D16)."""
    cleaned, cited = extract_and_filter_citations(text, valid_evidence_ids)
    cleaned = _CITATION.sub("", cleaned)  # evidence ids only: a "[low]" lab flag stays
    prose = re.sub(r"[ \t]+([.,;:])", r"\1", " ".join(cleaned.split()))
    return {"text": prose, "citations": cited} if prose.strip(" -") else None


# Where a sentence ends: after . ! ? unless a citation follows ("... 11.5. [E1]"), after a
# citation when a capital starts the next sentence, or at a line break. A boundary counts only
# once a character follows it, so a citation still being written stays with its sentence.
_BOUNDARY = re.compile(r"(?<=[.!?])\s+(?!\[)|(?<=\])\s+(?=[A-Z])|\n+")


def _split(text: str) -> List[str]:
    return [p for p in _BOUNDARY.split(text) if p.strip()]


def _complete_sentences(buffer: str) -> Tuple[List[str], str]:
    """The finished sentences at the start of the buffer, and what is still being written."""
    last = None
    for m in _BOUNDARY.finditer(buffer):
        if m.end() < len(buffer):
            last = m
    if last is None:
        return [], buffer
    return _split(buffer[:last.start()]), buffer[last.end():]


def _history_messages(history: Optional[List[Dict[str, str]]]) -> List[Dict[str, str]]:
    turns = [h for h in history or [] if h.get("role") in ("user", "assistant") and (h.get("content") or "").strip()]
    return [{"role": h["role"], "content": h["content"].strip()[:HISTORY_CHARS]} for h in turns[-HISTORY_MESSAGES:]]


def stream_answer(
    question: str,
    facts: List[Dict[str, Any]],
    history: Optional[List[Dict[str, str]]] = None,
) -> Iterator[Sentence]:
    """
    The answer, one checked sentence at a time (SRS §8.2, ENGINE_API_PLAN §6.4).

    The local model's reply is read as it is written and cut into sentences. Each finished
    sentence is checked: every number in it must be in the evidence it cites (QUALITY_PLAN 5.4).
    A sentence that passes is sent with its citations taken out of the text; one that fails is
    dropped, because text already sent cannot be taken back. If every sentence was dropped, the
    best-matching evidence is quoted instead. Template facts (labs, receptors, staging, cycle
    counts) and the advice disclaimer are written by code.
    """
    if not facts:
        yield {"text": NOT_DOCUMENTED, "citations": []}
        return
    valid_evidence_ids: Set[str] = {f["evidence_id"] for f in facts if f.get("evidence_id")}

    core_facts = [f for f in facts if f.get("retrieval") not in ("bm25", "summary")]
    if core_facts and all(f.get("template") for f in core_facts):
        lines = dict.fromkeys(
            "- " + _PROMPT_WORDING.sub("", f.get("fact_text") or f.get("text") or "").strip()
            + (f" [{f['evidence_id']}]" if f.get("evidence_id") else "") for f in core_facts)
        for line in lines:
            sentence = _sentence(line, valid_evidence_ids)
            if sentence:
                yield sentence
    else:
        yield from _model_sentences(question, facts, history, valid_evidence_ids)

    if _ADVICE.search(question):
        yield {"text": MEDICAL_DISCLAIMER, "citations": []}


def _model_sentences(question, facts, history, valid_evidence_ids) -> Iterator[Sentence]:
    facts_block, label_to_id = render_facts(facts, question=question)
    evidence_text: Dict[str, str] = {}
    for f in facts:
        if f.get("evidence_id"):
            evidence_text[f["evidence_id"]] = evidence_text.get(f["evidence_id"], "") + "\n" + (f.get("text") or "")
    user_prompt = (
        f"Clinical Question: \"{question}\"\n\n"
        f"--- RETRIEVED EVIDENCE FACTS ---\n"
        f"{facts_block}\n"
        f"--------------------------------\n\n"
        "Provide a concise, cited clinical answer:"
    )
    earlier = _history_messages(history)
    messages = earlier + [{"role": "user", "content": user_prompt}]
    system_prompt = SYSTEM_PROMPT + (HISTORY_RULE if earlier else "")

    sent, dropped = 0, []

    def check(raw: str) -> Optional[Sentence]:
        resolved = resolve_labels(raw, label_to_id)
        if unsupported_numbers(resolved, evidence_text, question):
            dropped.append(resolved)
            return None
        return _sentence(resolved, valid_evidence_ids)

    buffer = ""
    for piece in _ask_stream(messages, system_prompt):
        buffer += piece
        finished, buffer = _complete_sentences(buffer)
        for raw in finished:
            sentence = check(raw)
            if sentence:
                sent += 1
                yield sentence
    for raw in _split(buffer):
        sentence = check(raw)
        if sentence:
            sent += 1
            yield sentence

    if dropped:
        print(f"[answer] dropped {len(dropped)} sentence(s) whose numbers are not in their evidence: {dropped}")
    if dropped and not sent:
        for line in _quoted_evidence(facts, label_to_id, question).splitlines():
            sentence = _sentence(line, valid_evidence_ids)
            if sentence:
                yield sentence


def _ask_stream(messages: List[Dict[str, str]], system_prompt: str) -> Iterator[str]:
    return chat(messages=messages, system=system_prompt, task="inference", stream=True)


def join_sentences(sentences: List[Sentence]) -> str:
    """The sentences as one text: a list item starts its own line."""
    out = ""
    for s in sentences:
        sep = "" if not out else ("\n" if s["text"].startswith("- ") or out.endswith(":") else " ")
        out += sep + s["text"]
    return out


def generate_answer(
    question: str,
    facts: List[Dict[str, Any]],
    history: Optional[List[Dict[str, str]]] = None,
) -> Tuple[str, List[str]]:
    """The whole answer and its citations, for the eval and scripts: the stream, collected."""
    sentences = list(stream_answer(question, facts, history))
    return join_sentences(sentences), list(dict.fromkeys(c for s in sentences for c in s["citations"]))


# Questions asking for advice or prognosis get the disclaimer, added in code so it
# never depends on the model remembering it.
_ADVICE = re.compile(
    r"\bshould i\b|prognos|recommend|what (treatment|should)|\bwill i\b|surviv|\bcure|chances?\b|"
    r"safe to|serious|dangerous|life expectancy|outlook|what can i do", re.IGNORECASE)


_PROMPT_WORDING = re.compile(r"\[PRE-COMPUTED\]\s*|\s*Value\(s\) quoted exactly as documented\.")


def _quoted_evidence(facts: List[Dict[str, Any]], label_to_id: Dict[str, str], question: str) -> str:
    """Last resort when the model cannot state the numbers faithfully: quote the
    top-ranked evidence instead of paraphrasing it. Only passages that share a word
    with the question are quoted; a page header is no answer."""
    by_id = {f.get("evidence_id"): f for f in facts}
    asked = set(question_tokens(question))
    quotes = []
    for label in sorted(label_to_id, key=lambda lab: int(lab[1:])):
        f = by_id.get(label_to_id[label]) or {}
        passage = select_passage(f.get("text") or "", question, 300)
        if asked & set(tokenize(passage)):
            quotes.append(f"- \"{passage}\" [{label_to_id[label]}]")
        if len(quotes) == 2:
            break
    if not quotes:
        return "Not documented in the available records."
    return "The records state:\n" + "\n".join(quotes)


def retrieve_facts(
    question: str,
    patient_id: str,
    history: Optional[List[Dict[str, str]]] = None,
    backend: Optional[str] = None,
) -> List[Dict[str, Any]]:
    """The deployment's engine retrieves for one patient (SRS FR-8.1.2). A follow-up is searched
    with the previous question in front of it, so "and the dose?" still finds the drug."""
    backend = (backend or get_engine()).strip().lower()
    if backend not in ("graph", "pageindex"):
        raise ValueError(f"Invalid backend '{backend}'. Backend must be either 'graph' or 'pageindex'.")
    previous = next((h.get("content") or "" for h in reversed(history or []) if h.get("role") == "user"), "")
    query = f"{previous.strip()[:HISTORY_CHARS]} {question}".strip()
    retriever = graph_retriever if backend == "graph" else pageindex_retriever
    return retriever.retrieve(query, [patient_id])


def stream_patient_answer(
    question: str,
    patient_id: str,
    history: Optional[List[Dict[str, str]]] = None,
    backend: Optional[str] = None,
) -> Iterator[Sentence]:
    """Retrieve, then stream the checked answer (the chat endpoint)."""
    yield from stream_answer(question, retrieve_facts(question, patient_id, history, backend), history)


def answer_question(
    question: str,
    patient_id: str,
    history: Optional[List[Dict[str, str]]] = None,
    backend: Optional[str] = None,
) -> Dict[str, Any]:
    """The whole answer for one patient: {"answer", "citations", "backend_used"} (eval, scripts)."""
    backend = backend or get_engine()
    answer, citations = generate_answer(question, retrieve_facts(question, patient_id, history, backend), history)
    return {"answer": answer, "citations": citations, "backend_used": backend}


if __name__ == "__main__":
    for s in stream_patient_answer(sys.argv[1] if len(sys.argv) > 1 else "What is the diagnosis and treatment history?",
                                   sys.argv[2] if len(sys.argv) > 2 else "patient_a", backend="pageindex"):
        print(s["text"], s["citations"])
