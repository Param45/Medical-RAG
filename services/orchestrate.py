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
import graph_backend.retrieve as graph_retriever
import pageindex_backend.retrieve as pageindex_retriever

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
    bracket_pattern = re.compile(r"\[([^\[\]]{0,400})\]")

    found_citations: List[str] = []
    seen_valid: Set[str] = set()

    # No length rule: membership in valid_evidence_ids is the filter, so label words
    # like "Citation" fall out on their own and short ids still match.
    id_token = re.compile(r"[a-zA-Z0-9_\-]+")
    for bracket in bracket_pattern.finditer(answer_text):
        for cid in id_token.findall(bracket.group(1)):
            if cid in valid_evidence_ids and cid not in seen_valid:
                seen_valid.add(cid)
                found_citations.append(cid)

    return answer_text, found_citations


def is_numeric_or_count_query(question: str) -> bool:
    """
    Checks if the question targets numerical quantities, counts, cycles, lab values, or specific measurements.
    """
    q_lower = question.lower()
    numeric_patterns = [
        r"(?:how many|count|number of|remaining|cycle|round)",
        r"(?:sugar|glucose|creatinine|hemoglobin|hb|platelet|wbc|bilirubin).*?(?:level|value|reading)",
        r"(?:what was|what were).*?(?:level|value|reading|score)",
        r"(?:trend|improvement|improving|better|worse)",
        r"(?:suggested|performed|done|pending).*?(?:test)",
    ]
    for pat in numeric_patterns:
        if re.search(pat, q_lower):
            return True
    return False


# Character budget for the evidence block in the answer prompt. Sized to leave room
# for the system prompt and the model's reply inside an 8K-token local context.
FACTS_BLOCK_BUDGET = 15000


def build_facts_block(
    facts: List[Dict[str, Any]],
    budget: int = FACTS_BLOCK_BUDGET,
) -> str:
    """
    Render retrieved facts for the answer prompt within a character budget.

    The budget is shared equally between the patients present, because truncating
    the joined block from the tail used to drop the last patient's evidence almost
    entirely in cohort mode — a two-patient comparison answered from one patient.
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
        return ""

    per_patient = max(1, budget // len(order))
    blocks: List[str] = []
    idx = 0

    for p_id in order:
        used = 0
        p_label = get_display_label(p_id)
        for f in by_patient[p_id]:
            idx += 1
            ev_id = f.get("evidence_id") or "N/A"
            # Collapse inner whitespace for prompt readability.
            snippet = " ".join((f.get("text") or "").split())[:1000]
            line = f"Fact {idx} [Patient: {p_label} ({p_id})] [Citation ID: {ev_id}]:\n\"{snippet}\"\n"
            if used + len(line) > per_patient and used > 0:
                break
            blocks.append(line)
            used += len(line)

    return "\n".join(blocks)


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

    facts_block = build_facts_block(facts)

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

    is_numeric = is_numeric_or_count_query(question)

    precomputed_instruction = (
        "5. PRE-COMPUTED DETERMINISTIC FACTS: When a retrieved fact contains a pre-computed numerical result, "
        "cycle count, trend direction, or suggested/performed test list (e.g., 'Completed 4 of 8 cycles, 4 remaining' "
        "or 'Trend: improving'), state that number, count, and trend EXACTLY as provided. "
        "Do NOT recount, recompute, or verify the arithmetic — the computation has already been done deterministically.\n"
    )

    if is_numeric:
        style_instruction = (
            "6. NUMERIC/COUNT ACCURACY: This question seeks specific numbers, dates, or counts. "
            "State the exact numbers and dates directly from the facts. Do not hedge, round, or paraphrase specific numbers into vague terms.\n"
        )
    else:
        style_instruction = (
            "6. PATIENT-FRIENDLY EXPLANATIONS: This tool helps patients understand their medical reports. "
            "Whenever advanced medical jargon, staging codes, or clinical acronyms appear, explain them in simple, reassuring, "
            "and easy-to-understand terms for non-experts, while preserving all factual information.\n"
        )

    system_prompt = (
        "You are an expert clinical documentation assistant. "
        "Your task is to answer the user's clinical question using ONLY the provided facts.\n\n"
        "STRICT REQUIREMENTS:\n"
        "1. Answer ONLY based on the facts provided below. Do not invent, extrapolate, or assume facts not explicitly stated.\n"
        "2. If the facts are insufficient to fully answer the question, state clearly: 'Not documented in the available records.'\n"
        "3. Ground every factual claim with an inline citation using the exact Citation ID in square brackets, e.g., "
        "[patient_a__report_0001__page_1__chunk_0]. Place citation markers directly after the claim.\n"
        "4. If the question appears to ask for clinical advice, disease prognosis, or treatment recommendations, "
        "answer strictly with what is documented in the records and append this standard disclaimer sentence: "
        f"'{MEDICAL_DISCLAIMER}'.\n"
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

    try:
        raw_answer = chat(
            messages=[{"role": "user", "content": user_prompt}],
            system=system_prompt,
            task="inference",
            max_retries=2,
            retry_delay_seconds=4.0,
        ).strip()
    except Exception as exc:
        print(f"Warning: generate_answer LLM call failed: {exc}")
        return (
            f"An error occurred during answer generation ({exc}). Retrieved facts are available in evidence store.",
            list(valid_evidence_ids),
        )

    # Perform grounding check on citations (SRS FR-8.2.2)
    cleaned_answer, valid_citations = extract_and_filter_citations(raw_answer, valid_evidence_ids)

    return cleaned_answer, valid_citations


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
