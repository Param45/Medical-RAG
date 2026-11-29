# Medical Records RAG: Project Overview and Status

*Snapshot written 2026-11-29. Based on the working tree on branch `fix/retrieval-quality` (including uncommitted changes), all 49 commits (2026-09-09 to 2026-10-24), and the original SRS and build guide, which were deleted in `c927b5f` and are still in git history.*

---

## 1. In one paragraph

This is a **demo-scale Retrieval-Augmented Generation (RAG) system over scanned oncology patient records**. Two real hospital PDF bundles (Patient A: 36 pages, Patient B: 40 pages) are OCR'd in English and Hindi, split into reports, normalized and chunked. Every chunk becomes a citable **evidence record**. The data is indexed two ways: a **Neo4j knowledge graph (GraphRAG)** and an **LLM-traversed document tree (PageIndex)**. A Streamlit chat app then answers questions such as "what chemotherapy have I received?" or "compare Patient A and Patient B". Every claim must be cited back to the source page, with an OCR-confidence badge. The pipeline is built end to end and 352 automated tests pass. The weak point is **answer correctness on real data**. Extraction F1 against a hand-annotated gold set is 0.40. Lab trends cannot be computed because the OCR does not recover table structure. The manual acceptance checklist (the six use cases) has never been signed off.

---

## 2. Overall aim

From the original SRS (`git show c927b5f^:docs/Medical_RAG_System_SRS_v2.md`):

- **Two user roles**, picked from a dropdown, with no login:
  - **Individual**: a patient asking about their own records. One patient only.
  - **Group**: hospital staff. One, several or all patients, including cross-patient comparison.
- **Two interchangeable retrieval backends**, built from one shared ingestion pipeline:
  - **GraphRAG**: facts extracted by an LLM into a small, fixed Neo4j schema, then queried with parameterized Cypher templates. An LLM-generated Cypher query is the fallback.
  - **PageIndex**: a tree per patient (Patient → Report → Page). The LLM reads node summaries and chooses which branches to open. Embeddings and vector stores are explicitly ruled out.
  - Comparing the two backends on the same questions was described as "the whole point of building both".
- **Evidence first (hard requirement).** Every answer cites source pages. Citations that don't match retrieved evidence are dropped. Low-confidence or handwritten evidence must look visibly different from typed text. The client's words: "Evidence is extremely important for medical RAG."
- **No medical advice.** The system reports only what is documented, with a disclaimer.

### The six acceptance use cases (SRS §4.2)

| ID | Mode | Query | Must include |
|---|---|---|---|
| UC-1 | Individual | "What is my health progress after multiple reports?" | Cited timeline of metrics |
| UC-2 | Individual | "What diseases was I suffering from in the last year?" | Diagnoses with dates |
| UC-3 | Individual | "What chemotherapy/medications have I received and when?" | Drug, dose, cycle, date |
| UC-4 | Group, 1 patient | "Give me the treatment details for Patient B" | Structured, cited summary |
| UC-5 | Group, 2 patients | "Compare health recovery of Patient A vs Patient B" | Each claim tagged with its patient |
| UC-6 | Group, all | "Which patients have HER2-positive status documented?" | Matching patients with evidence |

---

## 3. How expectations changed over time

The SRS was written as a **local-only demo** and explicitly removed production concerns: no REST API, no Docker, no auth, and a single `streamlit run app.py`. The project then moved past that:

| Phase | Dates | What changed |
|---|---|---|
| Build guide, tasks 0.x to 6.x | 09-09 → 09-14 | Followed the build guide task by task. "Base Complete" landed on 09-14. |
| LLM experimentation | 09-15 → 09-17 | Local GGUF support, per-task LLM routing ("Task Distribution for LLMs"). One rollback (`11d9339` reverted "Fixing Stuff"). |
| **Generalization** | 09-22 | "Specialized to Generalized": a 530-term `medical_terms.json`, generic report types and auto-discovery of patients. The system is no longer tuned only to the two sample PDFs. |
| UI simplification | 09-22 | Removed the GraphRAG/PageIndex toggle and the "compare both" option. |
| **Upload sandbox** | 09-23 | `temp_session.py`: a user uploads their own PDF, which is ingested into an isolated temp Neo4j instance and purged afterwards. Not in the SRS. |
| **Local LLM everywhere** | 09-23 | `USE_LOCAL_LLM_EVERYWHERE = True` (MedGemma 4B GGUF). GPU/CPU auto-detection. |
| **Deployment** | 09-24 → 09-25 | FastAPI backend (`api/main.py`) in Docker on Azure. Streamlit frontend on Streamlit Community Cloud, talking to it via `api_client.py` with an `X-API-Key`. This reverses SRS decisions D1 and D2. SRS and build guide deleted. |
| **Quality hardening** | 10-18 → 10-24 | Measured correctness work: retrieval bug fixes, routing persistent builds to cloud Gemini, robust JSON parsing, a gold-standard extraction eval, analyte-merge fix, biomarker and drug fast paths. |
| **Uncommitted, in progress** | ~10-24 | Split into **two single-engine builds** (`RAG_ENGINE=graph` or `pageindex`), multi-user upload sessions, OCR working inside Docker, removal of hard-coded credentials. See §7. |

**Current expectation in practice:** a deployable demo. It has two separately deployed engines, each with a Streamlit frontend and a Docker backend, persistent Patients A and B, and a private upload sandbox. Uploaded reports must not leave the host, so they are processed only by the local model.

---

## 4. How it works

### 4.1 Pipeline

```
data/raw/{patient}.pdf
  │  ingest.py           pdf2image/Poppler → data/pages/{patient}/page_N.png
  ▼
  │  ocr.py              MinerU (PaddleOCR on PyTorch), dual pass English + Devanagari,
  │                      keep the better-scoring pass → data/ocr/{patient}/page_N.json
  ▼
  │  split_reports.py    text anchors → report spans + dates → data/reports/{patient}.json
  ▼
  │  normalize.py        dictionary → regex (TNM, ER/PR/HER2, Ki-67, dates…) → LLM fallback
  ▼
  │  chunk.py            1 chunk per page (row chunks for flowsheets, if OCR gave rows)
  │  evidence_store.py   1 evidence record per chunk → data/evidence/{patient}.json
  ▼
  ├── graph_backend/build.py      LLM triple extraction (grammar-constrained JSON) → Neo4j MERGE
  └── pageindex_backend/build.py  LLM report/root summaries + "structured facts" → data/pageindex/{patient}.json
  ▼
orchestrate.answer_question(question, mode, patients, backend)
  │  graph:     classify_intents → Cypher templates (union) │ fallback: LLM Cypher, read-only + scope-checked
  │  pageindex: structured fast path (labs, chemo, biomarkers, drugs) │ else LLM tree traversal (depth 3, ≤6–12 nodes)
  ▼
  build_facts_block (budget split per patient) → LLM answer with [evidence_id] citations
  → grounding check drops any citation not in the retrieved facts → UI evidence inspector
```

### 4.2 Modules

| Area | Files |
|---|---|
| Entry points | `app.py` (shared Streamlit UI, ~50 KB), `app_graph.py`, `app_pageindex.py`, `engine.py` (`RAG_ENGINE`) |
| Backend service | `api/main.py` (FastAPI: `/health`, `/patients`, `/query`, `/evidence`, `/upload_report`, `/cleanup_session`, TTL janitor), `api_client.py` (frontend → backend) |
| Shared core | `ingest.py`, `ocr.py`, `split_reports.py`, `normalize.py`, `chunk.py`, `evidence_store.py`, `patients.py`, `llm_client.py`, `device_utils.py` |
| GraphRAG | `graph_backend/schema.cypher`, `build.py`, `retrieve.py` |
| PageIndex | `pageindex_backend/build.py`, `retrieve.py` |
| Sandbox | `temp_session.py` |
| Orchestration | `orchestrate.py` |
| Batch scripts | `run_pipeline_phase1.py`, `rebuild_backends.py`, `download_models.py`, `scripts/install_ocr_resources.py` |
| Evaluation | `eval/run_extraction_eval.py`, `eval/gold_patient_a.json` (26 expected and 19 forbidden facts), `eval/results/*.json` |
| Dictionaries | `data/normalization/{oncology_terms,medical_terms,hindi_terms,lab_reference_ranges}.json` |

### 4.3 LLM routing (current)

| Work | Model | Why |
|---|---|---|
| Persistent patients' graph extraction and PageIndex summaries | Cloud: Gemini (`gemini-3.5-flash-lite`), throttled to 15 RPM / 250k TPM / 500 RPD | The local 4B model failed JSON extraction on 5/5 chunks (`3c209e4`) |
| Upload-sandbox ingestion | Local GGUF | Uploaded reports must not leave the host |
| Query-time answering | Local GGUF | Same reason, plus no per-query cloud cost |

Local model files: `models/medgemma-1.5-4b-it-Q4_K_M.gguf` and `models/Qwen2.5-7B-Instruct-Q4_K_M.gguf` (Qwen2.5-3B was deleted on 2026-11-29 after scoring F1 0.0). The local `.env` currently selects **Qwen2.5-7B**, which was the best performer in the eval. `.env.example` still names MedGemma.

---

## 5. What is built

| Requirement | Status | Notes |
|---|---|---|
| PDF → page images | Done | |
| Bilingual OCR (MinerU) | Done | Average confidence about 90%. 4 Hindi/mixed pages detected on Patient A. |
| Chandra OCR as the alternative provider | **Not done** | `get_ocr_provider()` accepts only `mineru` |
| Flowsheet table parsing (FR-5.2.3) | **Not done** | OCR never emits `table_rows`, so row-level chunking in `chunk.py` never runs. 76 chunks for 76 pages. |
| Handwriting flag / `source_type` (FR-5.5.4) | **Not done** | `is_handwritten` is hard-coded `False`. 76/76 pages read "typed", including handwritten flowsheets. |
| Duplicate-page detection (FR-5.2.5) | Implemented, finds 0 | The SRS expected the discharge summary to show up as a duplicate |
| Report splitting and date extraction | Done | 34 reports across 2 patients |
| Normalization (dictionary, regex, LLM) | Done, generalized | |
| Evidence store | Done | 76 records |
| Neo4j schema and graph build | Done | `MERGE`-idempotent, grammar-constrained extraction, confidence-scaled triple budget |
| Cypher templates and safe LLM-Cypher fallback | Done | Read-only and patient-scope assertion added in `0646569` |
| PageIndex tree build and LLM traversal | Done | Plus a "structured facts" fast path for numeric, biomarker and drug questions |
| Orchestration, citations, grounding check | Done | Citation parser accepts labelled and multi-id brackets (`566eed0`) |
| Per-patient group mode | Done | Facts budget split equally per patient |
| Streamlit UI (roles, patients, chat, evidence inspector, confidence badges, admin rebuild) | Done | Polished dark theme |
| Upload sandbox | Done | Becoming multi-user in the uncommitted work |
| FastAPI backend, Docker, Azure / Streamlit Cloud split | Done (beyond SRS) | |
| GPU/CPU auto-detection | Done | |
| Automated tests | Done | **352 passed** (2026-11-29, about 2 minutes) |
| Extraction eval harness | Done | |
| Manual acceptance checklist (UC-1 to UC-6 on both engines) | **Not done** | `tests/manual_checklist.md`: 5 pre-flight boxes ticked, **all 28 use-case boxes unticked** |

---

## 6. Past issues, all fixed and committed

These are listed because several were **silent correctness failures**. Each one produced fluent, cited and wrong answers.

1. **Junk lab-test names** (`0646569`). The extractor's values became test names (`1.10`, `ANC=7992`, `hemoglobin_11.5`), giving 48 "tests" for Patient A. This fragmented each real series and filled answers with noise. Fixed by `resolve_lab_test_name` at both write and read.
2. **Distinct analytes merged** (`233f4ba`, introduced by fix 1). "Mean Corpuscular Hemoglobin" matched "Hemoglobin" by substring, so Hb, MCH and MCHC became one series reported as "improving" when the real Hb value was LOW. Fixed. **This also withdrew earlier claims of "6 computable trends": zero multi-date lab series actually exist.**
3. **Cohort answers missing one patient** (`0646569`). The evidence block was truncated from the tail, so Patient B kept 4 of 17 facts. The budget is now split per patient.
4. **Compound questions answered by halves** (`0646569`, `566eed0`). Intent classification returned a single intent. It now returns a union.
5. **Fabricated facts and citations** (`0646569`). `planned_cycles or 8` invented "8 planned cycles". Minted evidence IDs passed the grounding check and then resolved to nothing. A default of "Random Blood Sugar" answered unrelated lab questions.
6. **Unchecked LLM-written Cypher** (`0646569`). Now rejected unless read-only and patient-scoped.
7. **PageIndex fast path uncitable** (`48da5c8`). It read `evidence_id` from the node instead of the relationship (0 of 82 rows had an ID) and matched a `PRESCRIBES` relation the build never writes, which left medications always empty.
8. **Local model wrote an empty graph** (`cc0a67b`). MedGemma prefixed about 900 words of reasoning, ran past the token limit, and padded the output with placeholder triples. `json.loads` then failed and every fact was dropped silently. Fixed with `parse_json_list` (strips the reasoning, anchors on the array, salvages truncated output). A zero-fact build now reports itself.
9. **Repetition trap / schema-shaped hallucination** (`1d8d834`). An unbounded JSON array let the model emit 72 schema-valid "facts" for a chunk with 3. Alphabetical key order forced the name before the relation. Fixed with `maxItems` and `prop_order`.
10. **Wrong biomarker polarity and invented doses** (`566eed0`). PageIndex read "HER2 Positive (3)" off its own cited page and answered "Negative". It also paired an antiemetic's dose with Taxol. Biomarker and drug questions are now answered verbatim from structured facts.
11. **Context-window mismatch in Docker** (`0646569`). `LOCAL_LLM_N_CTX` fell back to 4096 in the image. It is now 8192, and the reply size is fitted to the remaining space.
12. **Wrong Gemini key type** (`3c209e4`). The `.env` held a Google access token (`AQ.…`) instead of an AI Studio key (`AIza…`), which returns 401.

### Measured dead ends (don't retry without re-running the eval)

From `233f4ba`, on Qwen-7B:

| Idea | Result |
|---|---|
| Retry unconstrained on an empty reply | Recall unchanged (0.423), extra model calls |
| Scope prompt rule 5b to diagnoses only | F1 0.400 → 0.250 |
| Per-category decomposition | F1 0.400 → 0.339, unsupported facts 2 → 8. MedGemma: 0.364 → 0.194. Destroys abstention. |
| Worked example in the prompt | Recall 0.423 → 0.308 |

### Extraction eval: current numbers (`eval/results/`)

| Run | Model | Recall | Precision | F1 | Negated rate | Unsupported | JSON valid |
|---|---|---|---|---|---|---|---|
| **FINAL_shipping_config** | Qwen2.5-7B | 0.423 | 0.379 | **0.400** | 0.034 | 2 | 0.75 |
| medgemma4b_v2_negation | MedGemma 4B | 0.462 | 0.300 | 0.364 | 0.025 | 5 | 1.0 |
| qwen3b_v2 | Qwen2.5-3B | 0.0 | — | 0.0 | — | 0 | 1.0 |

About 60–70 s per chunk on CPU. The gold set is small: one patient, chunks 0–7, 26 facts. Differences of one or two facts are noise.

---

## 7. Current work in progress (uncommitted, 20 modified and 5 new files)

The working tree implements a **"two single-engine builds"** design. None of it is committed yet. The tests pass with it.

- **`engine.py` + `RAG_ENGINE`**: each deployment serves exactly one engine. `app_graph.py` and `app_pageindex.py` are the two Streamlit entry points. The Dockerfile requires `--build-arg RAG_ENGINE=graph|pageindex`. `/query` for the other engine returns 400. The PageIndex build never touches Neo4j (`neo4j_enabled()`).
- **Multi-user upload sandbox**: each upload gets an unguessable `temp_<12 hex>` ID instead of the single shared `temp_user_report`. There is per-session TTL tracking, a per-session subgraph delete instead of wiping the whole temp DB, ID validation (blocks path traversal), and users only see their own upload. Uploads are capped at 50 MB, checked for the `%PDF` magic bytes, and ingested off the event loop.
- **Thread safety**: `_LOCAL_LLAMA_LOCK` serializes calls to the shared llama.cpp context.
- **Security**: **hard-coded temp-Neo4j credentials were removed** from `graph_backend/build.py`. The temp DB must now come from `TEMP_NEO4J_*` environment variables. CORS `allow_credentials` is off. The backend logs a warning when `BACKEND_API_KEY` is unset.
- **OCR inside Docker**: CPU-only torch, `magic-pdf==1.3.12` plus its dependencies, `libglib2.0`, and `ocr_resources/` with `scripts/install_ocr_resources.py`. The latter patches magic-pdf's v3/v4 configs to match the PP-OCRv5 weights, which otherwise fail with "size mismatch for head.ctc_head.fc.weight".
- **Graph build guards**: report IDs copied into the entity slot are discarded, and the biomarker marker is never taken from `subject_name`.
- **Small fixes**: the OCR fallback path for the raw PDF (`data/data/raw` bug), a missing `cv2.imread` and a `None` check.
- **README** was already updated to describe the two-build design.

**Next step for this work:** commit it, as one or a few commits on `fix/retrieval-quality`, then deploy and smoke-test both images.

---

## 8. Open issues and risks

### Correctness (highest priority, because this is medical evidence)
1. **Lab trends have no data.** 21 of 23 lab rows carry only the report date and none carries a result date. Flowsheet OCR interleaves values and dates so `26/1.1` can't be told apart from the date `26/1`. UC-1 ("health progress") cannot be answered properly. Fixing this needs **table-structure OCR**, not prompt work.
2. **Extraction quality is modest.** F1 0.40 and JSON-valid 0.75 on the shipping local model. The persistent graph uses Gemini, which extracts more but also commits negation errors: it extracted "Ascites" from "No ascites". There is **no eval of the Gemini-built graph**, of patient_b, or of end-to-end answers.
3. **Handwriting is never flagged**, so the hard requirement NFR-1 (low-confidence handwritten evidence must look different) is effectively unmet. OCR confidence is the only signal, and it scores handwritten flowsheets about 0.9.
4. **The persistent indexes may predate the fixes.** `48da5c8` and the graph-build guards only take effect after a rebuild. The last Phase 1 run was on 2026-10-24, and nothing records when Neo4j or PageIndex were last rebuilt.
5. **Use-case acceptance has never been run.** All 28 UC checks in `tests/manual_checklist.md` are open.
6. **Keyword and regex intent routing** (`classify_intents`, `is_structured_query`) is brittle and grows by keyword lists, such as the recurrence words added in `566eed0`. Phrasings it doesn't anticipate fall through to weaker paths.

### Security and operations
7. **Leaked credential in git history.** The temp Neo4j URI, username and password were committed in `graph_backend/build.py`. Removing them from the working tree doesn't remove them from history, so **rotate that password**. If the repo is public, also consider rewriting history.
8. **`BACKEND_API_KEY` is optional.** Without it, patient records and uploads are open to anyone who can reach the backend. CORS is `*`.
9. **Docker image size.** `COPY models/` ships every GGUF in the folder (about 6.8 GB: MedGemma and Qwen-7B) when one is used.
10. **Upload latency.** Local-LLM ingestion takes minutes per page on CPU. The client timeout was raised to 1800 s. Concurrent users queue on one model lock.
11. **Tests touch the network.** The `atexit` purge in `temp_session.py` tries to reach the real temp Neo4j when the test run exits, and fails harmlessly when offline.
12. **The sandbox registry lives in process memory.** `_TEMP_SESSION_ACTIVITY` and `PATIENTS` are lost on restart. Running more than one backend worker would break session ownership.

### Housekeeping
- `.env.example` names MedGemma while the local `.env` uses Qwen-7B. Decide which model ships and make them agree.
- The Chandra OCR provider in the SRS was never implemented. Either drop it from the docs or build it.
- The SRS and build guide are deleted. This file and the README are now the only design docs. Recover the SRS with `git show c927b5f^:docs/Medical_RAG_System_SRS_v2.md`.
- Commit-message quality is uneven. Many messages are bare `git status` output, e.g. `566eed0`.

---

## 9. What's remaining, in suggested order

1. **Commit the uncommitted two-build work** (§7) and **rotate the leaked temp-Neo4j password**.
2. **Rebuild the persistent indexes** (`python rebuild_backends.py`) so the committed fixes reach the data, then verify node and relationship counts.
3. **Run the manual checklist**: UC-1 to UC-6 on both engines, recording real answers. This is the acceptance bar from the SRS.
4. **End-to-end answer eval**: extend `eval/` from extraction to question → answer, with expected and forbidden facts per use case. Include patient_b and the Gemini-built graph.
5. **Flowsheet table OCR**, to unblock lab trends (UC-1) and populate `table_rows`, which enables row-level chunking.
6. **A handwriting signal**, from layout or OCR features, to satisfy NFR-1.
7. **Deployment hardening**: require `BACKEND_API_KEY`, ship only the one GGUF in use, and decide whether persistent session state or a single worker is acceptable.
8. **Align docs and config**: `.env.example` model, README test count ("200" is stale; the count is now 352), Chandra.

---

## 10. Running it

```bash
pip install -r requirements.txt --extra-index-url https://abetlen.github.io/llama-cpp-python/whl/cpu
python scripts/install_ocr_resources.py     # once, after installing magic-pdf
cp .env.example .env                        # fill in Neo4j, TEMP_NEO4J_*, LLM keys

python run_pipeline_phase1.py               # OCR → split → normalize → chunk → evidence
python rebuild_backends.py                  # wipe and rebuild Neo4j graph + PageIndex trees

streamlit run app_graph.py                  # or app_pageindex.py (not both from one checkout)

docker build --build-arg RAG_ENGINE=graph -t medrag-graph .
docker run --env-file .env -p 8000:8000 medrag-graph

pytest -q                                   # 352 tests, ~2 min
python eval/run_extraction_eval.py --label mylabel --n 8
```

Requirements: Python 3.10–3.13, Poppler, two Neo4j instances (persistent and temp sandbox) for the graph build, a Gemini AI Studio key (`AIza…`) for persistent builds, and a local GGUF in `models/`.
