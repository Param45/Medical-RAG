"""
Medical Records RAG Demo — Retrieval Orchestration & Answer Generation (SRS §8)

Single entry-point function `answer_question(question, mode, selected_patients, backend)`
that dispatches to GraphRAG or PageIndex retrieval, generates a cited answer via LLM,
and performs a grounding check on citations (SRS FR-8.1.1–FR-8.2.3).

Maps to BUILD_GUIDE Task 4.1.
"""

import os
from pathlib import Path
import re
import sys
import time
from typing import Any, Dict, List, Optional, Set, Tuple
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
from core.answer_check import strip_citations, unsupported_numbers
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


def generate_answer(
    question: str,
    facts: List[Dict[str, Any]],
    mode: str = "individual",
    selected_patients: Optional[List[str]] = None,
) -> Tuple[str, List[str]]:
    """
    Generates a cited clinical answer from retrieved facts (SRS §8.2, FR-8.2.1–FR-8.2.3).

    Args:
        question: User clinical question.
        facts: List of retrieved fact dicts (`[{"text": ..., "patient_id": ..., "evidence_id": ...}]`).
        mode: "individual" or "group".
        selected_patients: Optional list of patient IDs.

    Returns:
        Tuple of `(answer_text, citations_list)`.
    """
    if not facts:
        return "Not documented in the available records.", []

    # Collect valid evidence IDs for grounding check
    valid_evidence_ids: Set[str] = {
        f.get("evidence_id") for f in facts if f.get("evidence_id")
    }

    core_facts = [f for f in facts if f.get("retrieval") not in ("bm25", "summary")]
    if core_facts and all(f.get("template") for f in core_facts):
        return _template_answer(question, core_facts, mode, valid_evidence_ids)

    facts_block, label_to_id = render_facts(facts, question=question)

    # Distinct patient IDs in retrieved facts
    patient_ids_in_facts = list({f.get("patient_id") for f in facts if f.get("patient_id")})
    is_multi_patient = mode.lower() == "group" and len(patient_ids_in_facts) > 1

    group_structure_instruction = ""
    if is_multi_patient:
        group_structure_instruction = (
            "IMPORTANT: Because multiple patients are selected, structure your response clearly PER PATIENT "
            "(e.g., separate sections or bullet points for Patient A and Patient B). "
            "Never blend statements from different patients into one uncited sentence (SRS FR-8.2.3).\n"
        )

    precomputed_instruction = (
        "5. PRE-COMPUTED DETERMINISTIC FACTS: When a retrieved fact contains a pre-computed numerical result, "
        "cycle count, trend direction, or suggested/performed test list (e.g., 'Completed 4 of 8 cycles, 4 remaining' "
        "or 'Trend: improving'), state that number, count, and trend EXACTLY as provided. "
        "Do NOT recount, recompute, or verify the arithmetic — the computation has already been done deterministically.\n"
    )

    # Style by view (QUALITY_PLAN 5.5): individual mode is the patient reading their
    # own records, group mode is hospital staff. Numbers are exact in both.
    numbers_instruction = (
        "6. NUMBERS: Copy every number, unit and date exactly as written in the evidence. "
        "Do not round, convert or recompute them. If you use a fact marked 'low legibility', "
        "say that its values may be misread.\n"
    )
    if mode.lower() == "group":
        style_instruction = numbers_instruction + (
            "7. STYLE: The reader is clinical staff. Be concise and clinical; do not explain terms.\n"
        )
    else:
        style_instruction = numbers_instruction + (
            "7. STYLE: The reader is the patient. Use plain language and explain each medical term, "
            "staging code or abbreviation in a few simple words, without changing any fact.\n"
        )

    system_prompt = (
        "You are an expert clinical documentation assistant. "
        "Your task is to answer the user's clinical question using ONLY the provided facts.\n\n"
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
        f"{precomputed_instruction}"
        f"{style_instruction}"
        f"{group_structure_instruction}"
    )

    user_prompt = (
        f"Clinical Question: \"{question}\"\n\n"
        f"--- RETRIEVED EVIDENCE FACTS ---\n"
        f"{facts_block}\n"
        f"--------------------------------\n\n"
        "Provide a concise, cited clinical answer:"
    )

    messages = [{"role": "user", "content": user_prompt}]
    try:
        raw_answer = _ask(messages, system_prompt)
    except Exception as exc:
        print(f"Warning: generate_answer LLM call failed: {exc}")
        return (
            f"An error occurred during answer generation ({exc}). Retrieved facts are available in evidence store.",
            list(valid_evidence_ids),
        )

    # Check every number against the evidence its sentence cites (QUALITY_PLAN 5.4);
    # one retry with the errors pointed out, then drop what still fails.
    evidence_text: Dict[str, str] = {}
    for f in facts:
        if f.get("evidence_id"):
            evidence_text[f["evidence_id"]] = evidence_text.get(f["evidence_id"], "") + "\n" + (f.get("text") or "")
    answer = resolve_labels(raw_answer, label_to_id)
    problems = unsupported_numbers(answer, evidence_text, question)
    if problems:
        id_to_label = {v: k for k, v in label_to_id.items()}
        listed = "\n".join(
            f"- \"{_relabel(' '.join(p['sentence'].split()), id_to_label)}\" (not in its evidence: {', '.join(p['numbers'])})"
            for p in problems)
        retry = messages + [
            {"role": "assistant", "content": raw_answer},
            {"role": "user", "content": (
                "These sentences state numbers or dates that do not appear in the evidence they cite:\n"
                f"{listed}\n\nRewrite the whole answer. Copy every number and date exactly from the evidence, "
                "and cite each claim with its [E] label.")},
        ]
        try:
            answer = resolve_labels(_ask(retry, system_prompt), label_to_id)
            problems = unsupported_numbers(answer, evidence_text, question)
        except Exception as exc:
            print(f"Warning: answer retry failed: {exc}")
        for p in problems:
            answer = answer.replace(p["sentence"], "")
        # Dropping the sentences that held the evidence can leave a bare, uncited claim.
        if problems and (len(strip_citations(answer).strip()) < 20 or not _cites_any(answer, valid_evidence_ids)):
            answer = _quoted_evidence(facts, label_to_id, question)

    if _ADVICE.search(question) and MEDICAL_DISCLAIMER not in answer:
        answer = f"{answer.rstrip()}\n\n{MEDICAL_DISCLAIMER}"

    # Perform grounding check on citations (SRS FR-8.2.2)
    cleaned_answer, valid_citations = extract_and_filter_citations(answer.strip(), valid_evidence_ids)

    return cleaned_answer, valid_citations


# Questions asking for advice or prognosis get the disclaimer, added in code so it
# never depends on the model remembering it.
_ADVICE = re.compile(
    r"\bshould i\b|prognos|recommend|what (treatment|should)|\bwill i\b|surviv|\bcure|chances?\b|"
    r"safe to|serious|dangerous|life expectancy|outlook|what can i do", re.IGNORECASE)


_PROMPT_WORDING = re.compile(r"\[PRE-COMPUTED\]\s*|\s*Value\(s\) quoted exactly as documented\.")


def _template_answer(
    question: str,
    facts: List[Dict[str, Any]],
    mode: str,
    valid_evidence_ids: Set[str],
) -> Tuple[str, List[str]]:
    """Biomarkers, staging and cycle counts (QUALITY_PLAN 5.3): the facts are stated
    by code, exactly as stored, with citations attached by code. The model only adds
    a short plain-language explanation for the patient view, and that explanation
    may not state a number the facts do not hold."""
    group = mode.lower() == "group"
    lines: List[str] = []
    last_patient = None
    for f in facts:
        pid = f.get("patient_id") or ""
        if group and pid != last_patient:
            lines.append(f"{get_display_label(pid)}:")
            last_patient = pid
        text = _PROMPT_WORDING.sub("", f.get("fact_text") or f.get("text") or "").strip()
        lines.append(f"- {text}" + (f" [{f['evidence_id']}]" if f.get("evidence_id") else ""))
    answer = "\n".join(dict.fromkeys(lines))

    if not group:
        listed = strip_citations(answer)
        try:
            note = _ask([{"role": "user", "content": (
                f"Question: \"{question}\"\nRecorded facts:\n{listed}\n\n"
                "In one or two short sentences of plain language, explain what these recorded facts mean. "
                "Do not repeat or add any number or date, and give no advice.")}],
                "You explain medical records to patients in simple words.")
            ev = {"facts": listed}
            if note and not unsupported_numbers(note, ev, question):
                answer = f"{answer}\n\n{' '.join(note.split())}"
        except Exception as exc:
            print(f"Warning: template explanation failed: {exc}")

    if _ADVICE.search(question):
        answer = f"{answer}\n\n{MEDICAL_DISCLAIMER}"
    return extract_and_filter_citations(answer, valid_evidence_ids)


def _ask(messages: List[Dict[str, str]], system_prompt: str) -> str:
    return chat(messages=messages, system=system_prompt, task="inference",
                max_retries=2, retry_delay_seconds=4.0).strip()


def _cites_any(answer: str, valid_evidence_ids: Set[str]) -> bool:
    return bool(extract_and_filter_citations(answer, valid_evidence_ids)[1])


def _relabel(text: str, id_to_label: Dict[str, str]) -> str:
    for ev_id, label in id_to_label.items():
        text = text.replace(ev_id, label)
    return text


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


def answer_question(
    question: str,
    mode: str,
    selected_patients: List[str],
    backend: str,
) -> Dict[str, Any]:
    """
    Main orchestration entry point (SRS §8.1, FR-8.1.1).

    Args:
        question: User's clinical query.
        mode: 'individual' or 'group'.
        selected_patients: List of patient IDs (e.g. ['patient_a'] or ['patient_a', 'patient_b']).
        backend: 'graph' or 'pageindex'.

    Returns:
        Dict matching SRS FR-8.1.1 return contract:
        `{"answer": str, "citations": list[str], "backend_used": str}`

    Raises:
        ValueError: If mode or backend is invalid, or selected_patients is empty.
    """
    norm_mode = (mode or "").strip().lower()
    norm_backend = (backend or "").strip().lower()

    if norm_mode not in ("individual", "group"):
        raise ValueError(
            f"Invalid mode '{mode}'. Mode must be either 'individual' or 'group'."
        )

    if norm_backend not in ("graph", "pageindex"):
        raise ValueError(
            f"Invalid backend '{backend}'. Backend must be either 'graph' or 'pageindex'."
        )

    if not selected_patients:
        return {
            "answer": "No patient selected.",
            "citations": [],
            "backend_used": backend,
        }

    # Dispatch to appropriate backend (SRS FR-8.1.2)
    if norm_backend == "graph":
        facts = graph_retriever.retrieve(question, selected_patients)
    else:  # pageindex
        facts = pageindex_retriever.retrieve(question, selected_patients)

    # Generate grounded, cited answer (SRS FR-8.2.1–FR-8.2.3)
    answer_text, citations = generate_answer(
        question=question,
        facts=facts,
        mode=norm_mode,
        selected_patients=selected_patients,
    )

    return {
        "answer": answer_text,
        "citations": citations,
        "backend_used": backend,
    }


if __name__ == "__main__":
    if len(sys.argv) > 1:
        test_q = sys.argv[1]
    else:
        test_q = "What is my diagnosis and treatment history?"

    result = answer_question(
        question=test_q,
        mode="individual",
        selected_patients=["patient_a"],
        backend="pageindex",
    )
    print(f"Backend Used: {result['backend_used']}")
    print(f"Answer:\n{result['answer']}")
    print(f"Citations: {result['citations']}")
