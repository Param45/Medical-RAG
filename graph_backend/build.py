"""Builds the Neo4j knowledge graph: schema, triple extraction by the LLM, and MERGE writes."""

import json
import os
from pathlib import Path
import re
import sys
import time
from typing import Any, Dict, List, Optional
from dotenv import load_dotenv

# Ensure project root is in sys.path
_ROOT_DIR = Path(__file__).resolve().parent.parent
if str(_ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(_ROOT_DIR))

# Ensure UTF-8 stdout on Windows
if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")

# Ensure .env is loaded
load_dotenv()

from core.storage import atomic_write_json, data_dir as storage_data_dir
from core.patients import get_display_label
from core.llm_client import chat, parse_json_list
from pipeline.labs import lab_row_triples, printed_range_flag
from pipeline.markers import canonical_marker, marker_triples
from pipeline.normalize import canonicalize_lab_name, compute_abnormal_flag, resolve_lab_test_name


_REPORT_ID_RE = re.compile(r"^(?:[\w-]+__)?report_\d+$", re.IGNORECASE)

def get_driver(
    uri: Optional[str] = None,
    username: Optional[str] = None,
    password: Optional[str] = None,
):
    """
    Creates and returns an authenticated Neo4j driver using provided or .env credentials.
    One local Neo4j instance (bolt://localhost:7687) holds every patient, kept apart by
    patient-keyed ids and patient-filtered queries: bundled in the GraphRAG Docker image, or
    run with docker/neo4j-dev.yml for local development.
    """
    try:
        from neo4j import GraphDatabase
    except ImportError as e:
        raise ImportError(
            "neo4j package is required. Run `pip install neo4j`."
        ) from e

    uri = uri or os.getenv("NEO4J_URI") or "bolt://localhost:7687"
    username = username or os.getenv("NEO4J_USERNAME") or "neo4j"
    password = password or os.getenv("NEO4J_PASSWORD")

    if not password:
        raise ValueError("NEO4J_PASSWORD is not set in environment / .env file.")

    driver = GraphDatabase.driver(uri, auth=(username, password))
    try:
        driver.verify_connectivity()
    except Exception as exc:
        driver.close()
        raise RuntimeError(f"Failed to connect to Neo4j instance at {uri}: {exc}") from exc
    return driver


def parse_cypher_statements(cypher_text: str) -> List[str]:
    """
    Parses raw Cypher file content into individual executable statements,
    stripping single-line (// and --) and block comments.
    """
    # Remove block comments /* ... */
    cleaned = re.sub(r"/\*.*?\*/", "", cypher_text, flags=re.DOTALL)

    # Process line by line to strip single-line comments
    lines = []
    for line in cleaned.splitlines():
        stripped = line.strip()
        if stripped.startswith("//") or stripped.startswith("--"):
            continue
        # Strip inline comments
        line_no_comment = re.sub(r"(//|--).*$", "", line)
        lines.append(line_no_comment)

    full_text = "\n".join(lines)
    # Split by semicolon and filter empty statements
    statements = [stmt.strip() for stmt in full_text.split(";") if stmt.strip()]
    return statements


def run_schema_init(driver=None, schema_path: Optional[Path | str] = None) -> List[str]:
    """
    Executes schema constraints from schema.cypher against the Neo4j instance.
    """
    if schema_path is None:
        schema_path = Path(__file__).parent / "schema.cypher"
    else:
        schema_path = Path(schema_path)

    if not schema_path.exists():
        raise FileNotFoundError(f"Schema file not found at: {schema_path}")

    with open(schema_path, "r", encoding="utf-8") as f:
        content = f.read()

    statements = parse_cypher_statements(content)
    if not statements:
        print("[WARN] No executable Cypher statements found in schema file.")
        return []

    should_close_driver = False
    if driver is None:
        driver = get_driver()
        should_close_driver = True

    executed_statements: List[str] = []
    try:
        with driver.session() as session:
            print("=== Executing Neo4j Schema Initialization ===")
            for idx, stmt in enumerate(statements, 1):
                compact_stmt = " ".join(stmt.split())
                print(f"[{idx}/{len(statements)}] Executing: {compact_stmt}")
                session.run(stmt)
                executed_statements.append(stmt)
            print(f"=== Schema Initialization Succeeded ({len(executed_statements)} statements) ===")
    finally:
        if should_close_driver and driver is not None:
            driver.close()

    return executed_statements


# ---------- Fixed schema validation sets ----------
# Any LLM-extracted triple whose node/relation type isn't here gets rejected and logged.
VALID_NODE_LABELS = {
    "Patient", "Report", "Diagnosis", "Procedure", "Medication", "Regimen",
    "LabTest", "LabResult", "Staging", "Biomarker",
    "ChemoAdministration", "MedicationAdministration", "TreatmentPlan",
}
VALID_RELATION_TYPES = {
    "STATES_DIAGNOSIS", "UNDERWENT", "ADMINISTERED", "CONTAINS",
    "HAS_RESULT", "OF_TEST", "HAS_STAGING", "HAS_BIOMARKER",
    "SUGGESTS_TEST", "HAS_CHEMO_ADMIN", "HAS_MED_ADMIN", "HAS_TREATMENT_PLAN", "COMPARED_TO",
}


def build_extraction_schema(max_triples: int) -> Dict[str, Any]:
    """Extraction schema with the array bounded to `max_triples` items."""
    schema = json.loads(json.dumps(EXTRACTION_JSON_SCHEMA))
    schema["properties"]["triples"]["maxItems"] = max(1, int(max_triples))
    return schema


def triple_budget_for(ocr_confidence: Optional[float], text_length: int = 0) -> int:
    """
    How many facts a chunk is allowed to yield.

    A flat cap is filled regardless of how much the text supports: on a page scoring
    0.936 OCR confidence, containing one legible fact, the model produced twelve.
    Unreadable text cannot support many facts, so the budget scales with OCR
    confidence and with how much text there is to draw on. This bounds invention in
    proportion to evidence instead of trusting the model to abstain.
    """
    ceiling = int(os.getenv("EXTRACTION_MAX_TRIPLES") or 12)
    conf = ocr_confidence if isinstance(ocr_confidence, (int, float)) else None

    if conf is None:
        budget = ceiling
    elif conf >= 0.99:
        budget = ceiling
    elif conf >= 0.975:
        budget = max(1, int(ceiling * 0.75))
    elif conf >= 0.95:
        budget = max(1, int(ceiling * 0.4))
    else:
        budget = max(1, int(ceiling * 0.25))

    # No length-based cap: short flowsheet lines are dense with facts.
    return budget


EXTRACTION_JSON_SCHEMA = {
    "type": "object",
    "properties": {
        "triples": {
            "type": "array",
            # Bounded: unbounded, greedy sampling repeated invented items until max_tokens.
            "minItems": 0,
            "maxItems": int(os.getenv("EXTRACTION_MAX_TRIPLES") or 12),
            "items": {
                "type": "object",
                "properties": {
                    "subject_label": {"type": "string", "enum": sorted(VALID_NODE_LABELS)},
                    "subject_name": {"type": "string"},
                    "relation": {"type": "string", "enum": sorted(VALID_RELATION_TYPES)},
                    "object_label": {"type": "string", "enum": sorted(VALID_NODE_LABELS)},
                    "object_name": {"type": "string", "minLength": 1},
                    "properties": {"type": "object"},
                },
                "required": [
                    "subject_label", "subject_name", "relation",
                    "object_label", "object_name",
                ],
            },
        }
    },
    "required": ["triples"],
}


# Measured prompt: re-run the extraction eval after any edit (small wording changes moved recall a lot).
EXTRACTION_SYSTEM_PROMPT = """You are an expert clinical knowledge graph extraction assistant for general and specialized medical records.
Your task is to extract structured medical entities and relationships from clinical report text into a strict knowledge graph schema.

ALLOWED NODE LABELS:
- Patient: {patient_id}
- Report: {report_id}
- Diagnosis: {canonical_name} (e.g., 'Metastatic Breast Cancer', 'Essential Hypertension', 'Type 2 Diabetes Mellitus', 'Coronary Artery Disease', 'Pneumonia')
- Procedure: {canonical_name} (e.g., 'Modified Radical Mastectomy', 'Coronary Angiography', 'Echocardiography', 'Hemodialysis', 'CECT Chest Abdomen Pelvis')
- Medication: {canonical_name} (e.g., 'Paclitaxel', 'Metformin', 'Atorvastatin', 'Aspirin', 'Doxorubicin', 'Ceftriaxone')
- Regimen: {canonical_name} (e.g., 'AC Regimen', 'Dual Antiplatelet Therapy', 'Anti-Tubercular Therapy')
- LabTest: {canonical_name} (e.g., 'Hemoglobin', 'Serum Creatinine', 'Glycated Hemoglobin (HbA1c)', 'Cardiac Troponin I', 'Platelet Count', 'SGOT')
- LabResult: {value, unit, date, result_date}
- Staging: {t, n, m, date, stage}
- Biomarker: {marker, value, date} (e.g., marker='ER', value='8/8' or marker='LVEF', value='55%' or marker='HER2', value='3+')
- ChemoAdministration: {cycle_number, date, regimen, medications}
- MedicationAdministration: {cycle_number, date, regimen, medications}
- TreatmentPlan: {regimen, planned_cycles, confidence_note}

ALLOWED RELATIONSHIPS:
- (Report)-[:STATES_DIAGNOSIS]->(Diagnosis)
- (Patient)-[:UNDERWENT {date}]->(Procedure)
- (Report)-[:ADMINISTERED {dose, cycle}]->(Medication)
- (Report)-[:ADMINISTERED]->(Regimen)
- (Regimen)-[:CONTAINS]->(Medication)
- (Report)-[:HAS_RESULT]->(LabResult)  [and (LabResult)-[:OF_TEST]->(LabTest)]
- (Report)-[:HAS_STAGING]->(Staging)
- (Report)-[:HAS_BIOMARKER]->(Biomarker)
- (Report)-[:SUGGESTS_TEST {date}]->(LabTest or Procedure)  — for tests that were SUGGESTED/ADVISED but not necessarily performed. Look for language like "advised", "to be done", "kept for", "plan for", "suggested", "recommended".
- (Report)-[:HAS_CHEMO_ADMIN]->(ChemoAdministration)  — for explicit chemotherapy cycle administrations with cycle numbers. Extract cycle_number from CYCLE/DAY fields or mentions like "Cycle 3", "C3D1", "#3".
- (Report)-[:HAS_MED_ADMIN]->(MedicationAdministration)  — for scheduled drug courses, dialysis sessions, or radiation fractions with sequence/cycle numbers.
- (Report)-[:HAS_TREATMENT_PLAN]->(TreatmentPlan)  — for treatment plans mentioning total planned cycles or courses, e.g., "4EC → 4T", "plan: EC #4", "6 cycles of AC", "12 hemodialysis sessions". Extract planned_cycles as a number.
- (Report)-[:COMPARED_TO {comparison_text}]->(Report)  — for radiology reports that state comparison with a previous scan, e.g., "as compared to previous scan dated...", "no significant change compared to prior study". Capture the comparison statement verbatim.

SPECIAL INSTRUCTIONS FOR SUGGESTED TESTS:
When text says a test was "advised", "to be done", "suggested", "recommended", "planned", or "kept for", extract it as SUGGESTS_TEST (not HAS_RESULT). Only extract HAS_RESULT when the test was actually PERFORMED and a result value exists.

SPECIAL INSTRUCTIONS FOR CYCLES & SESSIONS:
When text contains cycle or session information ("Cycle 3", "C3D1", "CYCLE/DAY: 3/1", "#3", "Session 4"), extract an administration node with an explicit cycle_number integer. Do NOT make the LLM count or infer cycle numbers — only extract what is explicitly stated.

SPECIAL INSTRUCTIONS FOR LAB RESULTS:
Include result_date in properties if a specific date for the result is available (distinct from the report date). This is especially important for flowsheet tables where each column has its own date.

INSTRUCTIONS:
1. Extract ONLY facts explicitly stated in the chunk text and pre-normalized entities.
2. Use canonical names where pre-normalized entities are supplied.
3. If no relevant clinical entities or relations exist in the chunk, return an empty list [].
3a. OMIT any relation you did not find. Never emit a placeholder triple with a null,
    empty or "None" object_name — emit only triples carrying a real documented fact.
3b. Reply with JSON ONLY. No reasoning, commentary, explanation or markdown before
    or after it.
4a. Return an object of the form {"triples": [ ... ]}.

NEGATION AND UNCERTAINTY — READ BEFORE EXTRACTING
A clinical report records what was looked for as much as what was found. Reporting a
ruled-out finding as a diagnosis is worse than missing it: it puts a condition the
patient does not have into their record.
5a. NEVER extract a finding that the text negates. "No ascites", "no pericardial
    effusion", "no evidence of metastasis", "ruled out", "within normal limits",
    "unremarkable", "shows no abnormality" all mean the finding is ABSENT. Omit it.
5b. NEVER turn an inconclusive or equivocal result into a positive one. "Inconclusive",
    "indeterminate", "?significance", "suspicious", "cannot be excluded",
    "awaited" are not diagnoses. Omit them.
5c. Extract ONE clinical entity per triple. "Metastatic breast cancer with pleural
    effusion" is TWO facts: a diagnosis of metastatic breast cancer and a diagnosis of
    pleural effusion. Never join two findings with "and" or "with" in one object_name.
5d. object_name must be the NAME of a thing, never a measurement. "11.0", "26/1.1",
    "522000" and "9.3/4" are values. For a lab result, object_name is the test name
    ("Platelet Count") and the number belongs in properties.value.
5e. Choose the relation that matches the fact, not the first plausible one. A condition
    the report states is STATES_DIAGNOSIS. A procedure the patient had is UNDERWENT. A
    drug given is ADMINISTERED. A test advised but not yet done is SUGGESTS_TEST.
    HAS_TREATMENT_PLAN is only for an explicitly documented future plan."""


def _unwrap_triples(items: List[Any]) -> List[Dict[str, Any]]:
    """
    Accept either shape a model replies with: the {"triples": [...]} object that
    constrained decoding produces, or a bare array from an unconstrained reply.
    """
    if len(items) == 1 and isinstance(items[0], dict) and "triples" in items[0]:
        inner = items[0].get("triples")
        return [t for t in inner if isinstance(t, dict)] if isinstance(inner, list) else []
    return [t for t in items if isinstance(t, dict)]


def _validate_triples(
    candidates: List[Dict[str, Any]],
    report_id: str,
    budget: int,
) -> List[Dict[str, Any]]:
    """
    Drop off-schema, empty and duplicate triples, then apply the evidence budget.
    """
    valid_triples: List[Dict[str, Any]] = []
    seen = set()

    for item in candidates:
        if not isinstance(item, dict):
            continue
        relation = item.get("relation", "")
        subject_label = item.get("subject_label", "")
        object_label = item.get("object_label", "")
        object_name = str(item.get("object_name") or "").strip()

        # Placeholder triples for relations the model did not find carry no fact.
        if not object_name and not item.get("properties"):
            continue

        if relation not in VALID_RELATION_TYPES:
            print(f"  [SCHEMA] Rejected off-schema relation {relation!r} in {report_id}")
            continue
        if subject_label and subject_label not in VALID_NODE_LABELS:
            print(f"  [SCHEMA] Rejected off-schema subject label {subject_label!r} in {report_id}")
            continue
        if object_label and object_label not in VALID_NODE_LABELS:
            print(f"  [SCHEMA] Rejected off-schema object label {object_label!r} in {report_id}")
            continue

        # The local model repeats itself: one chunk yielded "Blood" four times.
        key = (relation.upper(), object_name.lower())
        if key in seen:
            continue
        seen.add(key)

        valid_triples.append(item)

    if len(valid_triples) > budget:
        print(
            f"  [BUDGET] {report_id}: {len(valid_triples)} facts exceed the evidence "
            f"budget of {budget}; keeping the first {budget}."
        )
        valid_triples = valid_triples[:budget]

    return valid_triples


def extract_triples(
    chunk_text: str,
    normalized_entities: List[Dict[str, Any]],
    report_meta: Dict[str, Any],
) -> List[Dict[str, Any]]:
    """
    Extracts structured knowledge graph triples from a chunk using the LLM.
    Constrained strictly to the fixed schema. Rejects any triple with off-schema labels/relations.
    """
    patient_id = report_meta.get("patient_id", "patient")
    report_id = report_meta.get("report_id", "report")
    report_type = report_meta.get("report_type", "CLINICAL_REPORT")
    report_date = report_meta.get("report_date", "")

    budget = triple_budget_for(report_meta.get("confidence"), len(chunk_text or ""))

    # Format normalized entities for context
    norm_summary = []
    for ent in normalized_entities:
        norm_summary.append(
            f"- '{ent.get('raw_text')}': canonical='{ent.get('normalized_term')}', type={ent.get('entity_type')}"
        )
    norm_context_str = "\n".join(norm_summary) if norm_summary else "(None)"

    def _prompt_for(task_line: str) -> str:
        return (
            f"REPORT METADATA:\n"
            f"- Patient ID: {patient_id}\n"
            f"- Report ID: {report_id}\n"
            f"- Report Type: {report_type}\n"
            f"- Report Date: {report_date}\n\n"
            f"PRE-NORMALIZED ENTITIES IN CHUNK:\n"
            f"{norm_context_str}\n\n"
            f"RAW CHUNK TEXT:\n"
            f"\"\"\"\n{chunk_text[:3500]}\n\"\"\"\n\n"
            f"{task_line}"
        )

    prompt = _prompt_for(
        "Extract all clinical triples matching the schema. Return ONLY valid JSON list of triples."
    )

    try:
        response_text = chat(
            messages=[{"role": "user", "content": prompt}],
            system=EXTRACTION_SYSTEM_PROMPT,
            task="build",
            json_schema=build_extraction_schema(budget),
        )
        if not response_text or not response_text.strip():
            return []

        parsed = _unwrap_triples(parse_json_list(response_text))

        # Not retried on an empty reply: an unconstrained retry recovered nothing.
        if not parsed:
            print(f"  [WARN] No parseable triples in reply for {report_id}")
            return []

        return _validate_triples(parsed, report_id, budget)

    except Exception as exc:
        print(f"  [WARN] Triple extraction failed for {report_id}: {exc}")
        return []


def write_triples_to_neo4j(
    driver,
    patient_id: str,
    report_meta: Dict[str, Any],
    triples: List[Dict[str, Any]],
    evidence_id: str,
    confidence: float,
) -> int:
    """
    Writes extracted triples to Neo4j using idempotent Cypher MERGE statements.
    Attaches evidence_id and confidence to every relationship.
    Canonicalizes lab/medication names before MERGE to prevent duplicate nodes.
    Computes abnormal_flag on LabResult nodes against static reference ranges.
    """
    raw_report_id = report_meta.get("report_id", "")
    # Scope report_id per patient to guarantee partition isolation
    report_id = f"{patient_id}__{raw_report_id}" if not raw_report_id.startswith(f"{patient_id}__") else raw_report_id
    report_type = report_meta.get("report_type", "")
    report_date = report_meta.get("report_date") or ""
    display_label = get_display_label(patient_id)

    written_count = 0

    with driver.session() as session:
        # 1. Base Patient, Report, and HAS_REPORT relationship
        session.run(
            """
            MERGE (p:Patient {patient_id: $patient_id})
            ON CREATE SET p.display_label = $display_label
            MERGE (r:Report {report_id: $report_id})
            ON CREATE SET r.patient_id = $patient_id,
                          r.raw_report_id = $raw_report_id,
                          r.report_type = $report_type,
                          r.report_date = $report_date
            MERGE (p)-[rel:HAS_REPORT]->(r)
            SET rel.evidence_id = $evidence_id, rel.confidence = $confidence
            """,
            patient_id=patient_id,
            display_label=display_label,
            report_id=report_id,
            raw_report_id=raw_report_id,
            report_type=report_type,
            report_date=report_date,
            evidence_id=evidence_id,
            confidence=confidence,
        )

        for triple in triples:
            relation = triple.get("relation")
            obj_label = triple.get("object_label", "")
            obj_name = triple.get("object_name", "")
            props = triple.get("properties") or {}

            # Small models copy the subject (the report id) into the entity slot, which
            # then surfaces as "diagnosis: report_0001"; such a name carries no entity.
            if _REPORT_ID_RE.match(str(obj_name).strip()):
                obj_name = ""

            if not obj_name and not props:
                continue

            if relation == "STATES_DIAGNOSIS":
                canonical = str(obj_name).strip()
                if canonical:
                    session.run(
                        """
                        MERGE (r:Report {report_id: $report_id})
                        MERGE (d:Diagnosis {canonical_name: $canonical_name})
                        MERGE (r)-[rel:STATES_DIAGNOSIS]->(d)
                        SET rel.evidence_id = $evidence_id, rel.confidence = $confidence
                        """,
                        report_id=report_id,
                        canonical_name=canonical,
                        evidence_id=evidence_id,
                        confidence=confidence,
                    )
                    written_count += 1

            elif relation == "UNDERWENT":
                # Canonicalize procedure name
                canonical = canonicalize_lab_name(str(obj_name).strip())
                proc_date = props.get("date") or report_date or ""
                if canonical:
                    session.run(
                        """
                        MERGE (p:Patient {patient_id: $patient_id})
                        MERGE (pr:Procedure {canonical_name: $canonical_name})
                        MERGE (p)-[rel:UNDERWENT]->(pr)
                        SET rel.date = $proc_date,
                            rel.evidence_id = $evidence_id,
                            rel.confidence = $confidence
                        """,
                        patient_id=patient_id,
                        canonical_name=canonical,
                        proc_date=proc_date,
                        evidence_id=evidence_id,
                        confidence=confidence,
                    )
                    written_count += 1

            elif relation == "ADMINISTERED":
                # Canonicalize medication/regimen name
                canonical = canonicalize_lab_name(str(obj_name).strip())
                dose = props.get("dose", "")
                cycle = props.get("cycle", "")
                if obj_label == "Regimen" or "regimen" in canonical.lower():
                    session.run(
                        """
                        MERGE (r:Report {report_id: $report_id})
                        MERGE (reg:Regimen {canonical_name: $canonical_name})
                        MERGE (r)-[rel:ADMINISTERED]->(reg)
                        SET rel.evidence_id = $evidence_id, rel.confidence = $confidence
                        """,
                        report_id=report_id,
                        canonical_name=canonical,
                        evidence_id=evidence_id,
                        confidence=confidence,
                    )
                    written_count += 1
                else:
                    session.run(
                        """
                        MERGE (r:Report {report_id: $report_id})
                        MERGE (m:Medication {canonical_name: $canonical_name})
                        MERGE (r)-[rel:ADMINISTERED]->(m)
                        SET rel.dose = $dose,
                            rel.cycle = $cycle,
                            rel.evidence_id = $evidence_id,
                            rel.confidence = $confidence
                        """,
                        report_id=report_id,
                        canonical_name=canonical,
                        dose=dose,
                        cycle=cycle,
                        evidence_id=evidence_id,
                        confidence=confidence,
                    )
                    written_count += 1

            elif relation == "CONTAINS":
                # Canonicalize both regimen and medication names
                reg_name = canonicalize_lab_name(str(triple.get("subject_name", "")).strip())
                med_name = canonicalize_lab_name(str(obj_name).strip())
                if reg_name and med_name:
                    session.run(
                        """
                        MERGE (reg:Regimen {canonical_name: $reg_name})
                        MERGE (m:Medication {canonical_name: $med_name})
                        MERGE (reg)-[rel:CONTAINS]->(m)
                        SET rel.evidence_id = $evidence_id, rel.confidence = $confidence
                        """,
                        reg_name=reg_name,
                        med_name=med_name,
                        evidence_id=evidence_id,
                        confidence=confidence,
                    )
                    written_count += 1

            elif relation == "HAS_RESULT":
                raw_test_name = str(obj_name or props.get("test_name", "")).strip()
                # Reject values/units/row-ids the extractor puts in the test-name slot, and
                # merge spelling variants so one test keeps one node (and therefore one trend).
                test_name = resolve_lab_test_name(raw_test_name)
                if raw_test_name and not test_name:
                    print(f"  [SKIP] Lab result discarded: {raw_test_name!r} is not a test name")
                val = str(props.get("value", "")).strip()
                unit = str(props.get("unit", "")).strip()
                # Use result_date if available, fall back to date, then report_date
                res_date = str(props.get("result_date") or props.get("date") or report_date or "").strip()

                # Abnormal flag: the range printed on the report first (2.5), the dictionary second
                abnormal_flag = (printed_range_flag(val, props.get("ref_range", ""))
                                 or compute_abnormal_flag(test_name, val) or "")

                if test_name:
                    session.run(
                        """
                        MERGE (r:Report {report_id: $report_id})
                        CREATE (lr:LabResult {value: $value, unit: $unit, date: $date,
                                             result_date: $result_date, abnormal_flag: $abnormal_flag,
                                             ref_range: $ref_range})
                        MERGE (lt:LabTest {canonical_name: $test_name})
                        MERGE (r)-[rel1:HAS_RESULT]->(lr)
                        SET rel1.evidence_id = $evidence_id, rel1.confidence = $confidence
                        MERGE (lr)-[rel2:OF_TEST]->(lt)
                        SET rel2.evidence_id = $evidence_id, rel2.confidence = $confidence
                        """,
                        report_id=report_id,
                        value=val,
                        unit=unit,
                        date=res_date,
                        result_date=res_date,
                        abnormal_flag=abnormal_flag,
                        ref_range=str(props.get("ref_range") or "").strip(),
                        test_name=test_name,
                        evidence_id=evidence_id,
                        confidence=confidence,
                    )
                    written_count += 1

            elif relation == "HAS_STAGING":
                t_val = str(props.get("t") or obj_name or "").strip()
                n_val = str(props.get("n", "")).strip()
                m_val = str(props.get("m", "")).strip()
                st_date = str(props.get("date") or report_date or "").strip()
                session.run(
                    """
                    MERGE (r:Report {report_id: $report_id})
                    CREATE (st:Staging {t: $t, n: $n, m: $m, date: $date})
                    MERGE (r)-[rel:HAS_STAGING]->(st)
                    SET rel.evidence_id = $evidence_id, rel.confidence = $confidence
                    """,
                    report_id=report_id,
                    t=t_val,
                    n=n_val,
                    m=m_val,
                    date=st_date,
                    evidence_id=evidence_id,
                    confidence=confidence,
                )
                written_count += 1

            elif relation == "HAS_BIOMARKER":
                # Not subject_name: that is the report id, never the marker
                marker = str(props.get("marker") or obj_name or "").strip()
                if not marker:
                    continue
                val =str(props.get("value") or obj_name or "").strip()
                bm_date = str(props.get("date") or report_date or "").strip()
                session.run(
                    """
                    MERGE (r:Report {report_id: $report_id})
                    CREATE (b:Biomarker {marker: $marker, value: $val, date: $date})
                    MERGE (r)-[rel:HAS_BIOMARKER]->(b)
                    SET rel.evidence_id = $evidence_id, rel.confidence = $confidence
                    """,
                    report_id=report_id,
                    marker=marker,
                    val=val,
                    date=bm_date,
                    evidence_id=evidence_id,
                    confidence=confidence,
                )
                written_count += 1

            elif relation == "SUGGESTS_TEST":
                # Test was SUGGESTED/ADVISED but not necessarily performed
                raw_test = str(obj_name).strip()
                canonical_test = resolve_lab_test_name(raw_test) or canonicalize_lab_name(raw_test)
                suggest_date = str(props.get("date") or report_date or "").strip()
                if canonical_test:
                    # Determine target node label
                    if obj_label == "Procedure":
                        session.run(
                            """
                            MERGE (r:Report {report_id: $report_id})
                            MERGE (pr:Procedure {canonical_name: $canonical_name})
                            MERGE (r)-[rel:SUGGESTS_TEST]->(pr)
                            SET rel.date = $date,
                                rel.evidence_id = $evidence_id,
                                rel.confidence = $confidence
                            """,
                            report_id=report_id,
                            canonical_name=canonical_test,
                            date=suggest_date,
                            evidence_id=evidence_id,
                            confidence=confidence,
                        )
                    else:
                        session.run(
                            """
                            MERGE (r:Report {report_id: $report_id})
                            MERGE (lt:LabTest {canonical_name: $canonical_name})
                            MERGE (r)-[rel:SUGGESTS_TEST]->(lt)
                            SET rel.date = $date,
                                rel.evidence_id = $evidence_id,
                                rel.confidence = $confidence
                            """,
                            report_id=report_id,
                            canonical_name=canonical_test,
                            date=suggest_date,
                            evidence_id=evidence_id,
                            confidence=confidence,
                        )
                    written_count += 1

            elif relation in ("HAS_CHEMO_ADMIN", "HAS_MED_ADMIN"):
                # Explicit chemotherapy or medication cycle/course administration with cycle number
                cycle_number = props.get("cycle_number")
                admin_date = str(props.get("date") or report_date or "").strip()
                regimen_name = canonicalize_lab_name(str(props.get("regimen") or obj_name or "").strip())
                medications = props.get("medications", [])
                
                if relation == "HAS_MED_ADMIN" or obj_label == "MedicationAdministration":
                    admin_id = f"{report_id}__med_{cycle_number or 'unknown'}_{admin_date}"
                    label_name = "MedicationAdministration"
                    rel_name = "HAS_MED_ADMIN"
                else:
                    admin_id = f"{report_id}__chemo_{cycle_number or 'unknown'}_{admin_date}"
                    label_name = "ChemoAdministration"
                    rel_name = "HAS_CHEMO_ADMIN"

                if cycle_number is not None:
                    try:
                        cycle_num_int = int(cycle_number)
                    except (ValueError, TypeError):
                        cycle_num_int = -1
                else:
                    cycle_num_int = -1

                session.run(
                    f"""
                    MERGE (r:Report {{report_id: $report_id}})
                    MERGE (admin:{label_name} {{admin_id: $admin_id}})
                    ON CREATE SET admin.cycle_number = $cycle_number,
                                  admin.date = $date,
                                  admin.regimen = $regimen,
                                  admin.medications = $medications
                    MERGE (r)-[rel:{rel_name}]->(admin)
                    SET rel.evidence_id = $evidence_id, rel.confidence = $confidence
                    """,
                    report_id=report_id,
                    admin_id=admin_id,
                    cycle_number=cycle_num_int,
                    date=admin_date,
                    regimen=regimen_name,
                    medications=medications if isinstance(medications, list) else [str(medications)],
                    evidence_id=evidence_id,
                    confidence=confidence,
                )
                written_count += 1

            elif relation == "HAS_TREATMENT_PLAN":
                # Treatment plan with planned cycle count (LLM-extracted from prose)
                regimen_name = canonicalize_lab_name(str(props.get("regimen") or obj_name or "").strip())
                planned_cycles = props.get("planned_cycles")
                confidence_note = str(props.get("confidence_note", "inferred from prose")).strip()
                plan_id = f"{patient_id}__plan_{regimen_name}"

                if planned_cycles is not None:
                    try:
                        planned_int = int(planned_cycles)
                    except (ValueError, TypeError):
                        planned_int = -1
                else:
                    planned_int = -1

                # Lower confidence since this is inferred from prose, not a structured field
                plan_confidence = min(confidence, 0.7)
                session.run(
                    """
                    MERGE (r:Report {report_id: $report_id})
                    MERGE (tp:TreatmentPlan {plan_id: $plan_id})
                    ON CREATE SET tp.regimen = $regimen,
                                  tp.planned_cycles = $planned_cycles,
                                  tp.confidence_note = $confidence_note
                    MERGE (r)-[rel:HAS_TREATMENT_PLAN]->(tp)
                    SET rel.evidence_id = $evidence_id, rel.confidence = $confidence
                    """,
                    report_id=report_id,
                    plan_id=plan_id,
                    regimen=regimen_name,
                    planned_cycles=planned_int,
                    confidence_note=confidence_note,
                    evidence_id=evidence_id,
                    confidence=plan_confidence,
                )
                written_count += 1

            elif relation == "COMPARED_TO":
                # Radiology comparison between reports
                comparison_text = str(props.get("comparison_text") or obj_name or "").strip()
                target_report_ref = str(props.get("target_report") or "").strip()
                if comparison_text:
                    session.run(
                        """
                        MERGE (r:Report {report_id: $report_id})
                        SET r.comparison_text = $comparison_text,
                            r.compared_to_ref = $target_report_ref
                        """,
                        report_id=report_id,
                        comparison_text=comparison_text,
                        target_report_ref=target_report_ref,
                    )
                    written_count += 1

    return written_count


def triples_cache_path(patient_id: str, data_dir: Optional[Path | str] = None) -> Path:
    """data/graph/{patient_id}_triples.json: the extracted triples, keyed by evidence_id."""
    base = Path(data_dir) if data_dir is not None else storage_data_dir()
    return base / "graph" / f"{patient_id}_triples.json"


def build_graph_for_patient(
    patient_id: str,
    driver=None,
    data_dir: Optional[Path | str] = None,
    from_cache: bool = False,
    incremental: bool = False,
) -> Dict[str, Any]:
    """
    Constructs the knowledge graph for a patient sequentially.
    Reads chunks from data/reports/{patient_id}_chunks.json.

    The triples are saved to triples_cache_path(), keyed by evidence id, so the graph can be
    rewritten into a fresh Neo4j (from_cache=True) without any LLM call.
    incremental=True adds a patient's new document: a chunk whose evidence id is already in
    the cache is already in Neo4j and is skipped (LabResult and Staging nodes are CREATEd, so
    writing it again would duplicate them); only the new chunks are extracted and written.
    """
    if data_dir is None:
        data_dir = storage_data_dir()
    else:
        data_dir = Path(data_dir)

    chunks_file = data_dir / "reports" / f"{patient_id}_chunks.json"
    if not chunks_file.exists():
        raise FileNotFoundError(f"Chunks file not found at: {chunks_file}")

    with open(chunks_file, "r", encoding="utf-8") as f:
        chunks_data = json.load(f)

    cache_file = triples_cache_path(patient_id, data_dir)
    if from_cache:
        if not cache_file.exists():
            raise FileNotFoundError(
                f"No cached triples at {cache_file}; process the patient's documents first."
            )
    cached = json.loads(cache_file.read_text(encoding="utf-8")) if (from_cache or incremental) and cache_file.exists() else {}
    extracted: Dict[str, List[Dict[str, Any]]] = {}

    should_close_driver = False
    if driver is None:
        driver = get_driver()
        should_close_driver = True

    stats = {
        "patient_id": patient_id,
        "total_chunks": len(chunks_data),
        "triples_extracted": 0,
        "triples_written": 0,
        "chunks_skipped": 0,  # incremental: already in the graph
    }

    print(f"\n--- Building Knowledge Graph for {patient_id} ({len(chunks_data)} chunks) ---")
    try:
        for idx, chunk in enumerate(chunks_data, 1):
            ev = chunk.get("evidence_record", {})
            norm_entities = chunk.get("normalized_entities", [])
            evidence_id = ev.get("evidence_id", f"{patient_id}_chunk_{idx}")
            raw_text = ev.get("raw_text", "")
            confidence = float(ev.get("confidence", 0.9))

            report_meta = {
                "patient_id": patient_id,
                "report_id": ev.get("report_id", ""),
                "report_type": ev.get("report_type", ""),
                "report_date": ev.get("report_date", ""),
            }

            if incremental and evidence_id in cached:
                stats["chunks_skipped"] += 1
                continue
            parsed_tests = set((chunk.get("metadata") or {}).get("parsed_lab_tests") or [])
            if chunk.get("chunk_type") == "lab_row":
                # a printed lab result is written by code, no LLM call.
                triples = lab_row_triples(chunk["metadata"]["lab"], ev.get("result_date") or ev.get("report_date"))
                extracted[evidence_id] = triples  # so an incremental build knows it is written
            elif from_cache:
                triples = cached.get(evidence_id, [])
            else:
                print(f"[{idx}/{len(chunks_data)}] Extracting triples for {evidence_id} ...", end=" ", flush=True)
                triples = extract_triples(raw_text, norm_entities, report_meta)
                extracted[evidence_id] = triples
            if parsed_tests:  # the page's printed results already came from its lab_row chunks
                triples = [t for t in triples if not (t.get("relation") == "HAS_RESULT" and resolve_lab_test_name(
                    str(t.get("object_name") or (t.get("properties") or {}).get("test_name", ""))) in parsed_tests)]
            if chunk.get("chunk_type", "page") in ("page", "table_summary"):
                # receptor status and TNM from code; the LLM's copies of them are dropped.
                coded = marker_triples(raw_text, ev.get("report_date"))
                markers = {t["object_name"] for t in coded if t["relation"] == "HAS_BIOMARKER"}
                staged = any(t["relation"] == "HAS_STAGING" for t in coded)
                triples = coded + [t for t in triples if not (
                    (t.get("relation") == "HAS_BIOMARKER" and canonical_marker(str(
                        (t.get("properties") or {}).get("marker") or t.get("object_name") or "")) in markers)
                    or (t.get("relation") == "HAS_STAGING" and staged))]
            stats["triples_extracted"] += len(triples)

            written = write_triples_to_neo4j(
                driver=driver,
                patient_id=patient_id,
                report_meta=report_meta,
                triples=triples,
                evidence_id=evidence_id,
                confidence=confidence,
            )
            stats["triples_written"] += written
            if not from_cache:
                print(f"extracted: {len(triples)}, written: {written}")
                # Short delay between chunks for rate limiting
                time.sleep(0.2)

        # Only after every chunk succeeded, so a build that dies midway keeps the old cache.
        if not from_cache:
            atomic_write_json(cache_file, {**cached, **extracted})

    finally:
        if should_close_driver and driver is not None:
            driver.close()

    print(f"Finished {patient_id}: {stats['triples_extracted']} triples extracted, {stats['triples_written']} written.")
    return stats
