# Medical Records RAG: Project Overview and Status

> **Current state (2026-12-04):** the project is now an API-only pre-visit history engine. There is no Streamlit app, upload sandbox or patient/staff split. The backend sends each patient's PDFs. The engine processes them on local models and serves a summary and a streamed chat; the images ship no patient data. See [README.md](README.md) for what it is and [ENGINE_API_PLAN.md](ENGINE_API_PLAN.md) for the decisions and the work record (§7). ENGINE_API_PLAN §2.3 lists the claims below that are out of date. The rest of this file is the history up to 2026-11-29.

*Snapshot written 2026-11-29 on branch `fresh-start`. It reflects the git history (2026-09-09 onward), the original SRS and build guide (deleted in `c927b5f`, still in git history), and the 2026-11-29 changes: local Neo4j, Azure OpenAI `gpt-5.4-mini` for rebuilds, and the restructured repository (§7).*

---

## 1. In one paragraph

This is a **demo-scale Retrieval-Augmented Generation (RAG) system over scanned oncology patient records**. Two real hospital PDF bundles (Patient A: 36 pages, Patient B: 40 pages) are OCR'd in English and Hindi, split into reports, normalized and chunked. Every chunk becomes a citable **evidence record**. The data is indexed two ways: a **Neo4j knowledge graph (GraphRAG)** and an **LLM-traversed document tree (PageIndex)**. A Streamlit chat app then answers questions such as "what chemotherapy have I received?" or "compare Patient A and Patient B". Every claim must be cited back to the source page, with an OCR-confidence badge. The pipeline is built end to end and 360 automated tests pass. The weak point is **answer correctness on real data**. Extraction F1 against a hand-annotated gold set is 0.40. Lab trends cannot be computed because the OCR does not recover table structure. The manual acceptance checklist (the six use cases) has never been signed off.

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
| **Single-engine builds** | ~10-24, committed 11-29 (`1251c09`) | Split into **two single-engine builds** (`RAG_ENGINE=graph` or `pageindex`), multi-user upload sessions, OCR working inside Docker, removal of hard-coded credentials. |
| **Local-first infrastructure** | 11-29 | Neo4j moved off AuraDB, which pauses after inactivity, into the GraphRAG image itself. Persistent rebuilds use Azure OpenAI `gpt-5.4-mini` instead of Gemini. Repository reorganized into packages. See §7. |

**Current expectation in practice:** a deployable demo. It has two separately deployed engines, each with a Streamlit frontend and a self-contained Docker backend, persistent Patients A and B, and a private upload sandbox. Uploaded reports must not leave the host, so they are processed only by the local model.

---

## 4. How it works

### 4.1 Pipeline

```
data/raw/{patient}.pdf
  │  pipeline/ingest.py           pdf2image/Poppler → data/pages/{patient}/page_N.png
  ▼
  │  pipeline/ocr.py              persistent patients: Azure Document Intelligence prebuilt-layout
  │                               (tables as "a | b" rows, handwriting flag); uploads: local MinerU,
  │                               dual pass English + Devanagari → data/ocr/{patient}/page_N.json
  ▼
  │  pipeline/split_reports.py    text anchors → report spans + dates → data/reports/{patient}.json
  ▼
  │  pipeline/normalize.py        dictionary → regex (TNM, ER/PR/HER2, Ki-67, dates…) → LLM fallback
  ▼
  │  pipeline/chunk.py            1 chunk per page (row chunks for flowsheets, if OCR gave rows)
  │  pipeline/evidence_store.py   1 evidence record per chunk → data/evidence/{patient}.json
  ▼
  ├── graph_backend/build.py      LLM triple extraction → data/graph/{patient}_triples.json → Neo4j MERGE
  └── pageindex_backend/build.py  LLM report/root summaries + "structured facts" → data/pageindex/{patient}.json
  ▼
services/orchestrate.answer_question(question, mode, patients, backend)
  │  graph:     classify_intents → Cypher templates (union) │ fallback: LLM Cypher, read-only + scope-checked
  │  pageindex: structured fast path (labs, chemo, biomarkers, drugs) │ else LLM tree traversal (depth 3, ≤6–12 nodes)
  ▼
  build_facts_block (budget split per patient) → LLM answer with [evidence_id] citations
  → grounding check drops any citation not in the retrieved facts → UI evidence inspector
```

### 4.2 Modules

| Area | Files |
|---|---|
| Frontend (`frontend/`) | `app.py` (shared Streamlit UI, ~50 KB), `app_graph.py` and `app_pageindex.py` (entry points), `api_client.py` (frontend → backend), `requirements.txt` |
| Backend service (`api/`) | `main.py` (FastAPI: `/health`, `/patients`, `/query`, `/evidence`, `/upload_report`, `/cleanup_session`, TTL janitor; loads the persistent graph at startup) |
| Foundations (`core/`) | `engine.py` (`RAG_ENGINE`), `llm_client.py`, `patients.py`, `device_utils.py` |
| Ingestion (`pipeline/`) | `ingest.py`, `ocr.py`, `split_reports.py`, `normalize.py`, `chunk.py`, `evidence_store.py` |
| GraphRAG | `graph_backend/schema.cypher`, `build.py`, `retrieve.py` |
| PageIndex | `pageindex_backend/build.py`, `retrieve.py` |
| Services (`services/`) | `orchestrate.py` (question answering), `temp_session.py` (upload sandbox) |
| Scripts (`scripts/`) | `run_pipeline_phase1.py`, `rebuild_backends.py` (`--graph-from-cache`), `download_models.py`, `install_ocr_resources.py` |
| Config and Docker | `config/magic-pdf.json`, `config/ocr_resources/`, `docker/entrypoint.sh` (bundled Neo4j), `docker/neo4j-dev.yml` (local dev Neo4j), `Dockerfile` |
| Evaluation | `eval/run_extraction_eval.py`, `eval/gold_patient_a.json` (26 expected and 19 forbidden facts), `eval/results/*.json` |
| Dictionaries | `data/normalization/{oncology_terms,medical_terms,hindi_terms,lab_reference_ranges}.json` |

### 4.3 LLM routing (current)

| Work | Model | Why |
|---|---|---|
| Persistent patients' graph extraction and PageIndex summaries | External: **Azure OpenAI `gpt-5.4-mini`** via the Responses API, reasoning effort pinned to `none`, throttled by `LLM_CLOUD_RPM/TPM/RPD` | The local 4B model failed JSON extraction on 5/5 chunks (`3c209e4`) |
| Upload-sandbox ingestion | Local GGUF | Uploaded reports must not leave the host |
| Query-time answering | Local GGUF | Same reason, plus no per-query cloud cost |

Configured by `EXTERNAL_LLM_PROVIDER`, `EXTERNAL_LLM_MODEL` (the Azure deployment name), `EXTERNAL_LLM_BASE_URL` (the full Responses URL, including `?api-version=`) and `LLM_API_KEY`.

Local model file: `models/Qwen2.5-7B-Instruct-Q4_K_M.gguf` (from `bartowski/Qwen2.5-7B-Instruct-GGUF`), the best performer in the eval and the only local model. Qwen2.5-3B was deleted on 2026-11-29 after scoring F1 0.0, and MedGemma 4B on 2026-11-30. The code default, `.env`, `.env.example` and the Docker image all select it.

### 4.4 Neo4j (local, no cloud)

| Instance | URI | Holds |
|---|---|---|
| Persistent | `bolt://localhost:7687` | Patient A/B graph |
| Sandbox | `bolt://localhost:7688` | upload sessions; wiped on start; never the persistent DB |

- **In the GraphRAG image:** both are Neo4j Community 5.26 processes inside the container, bound to `127.0.0.1`, started by `docker/entrypoint.sh`. Each new container starts empty. At API startup, `load_persistent_graph_if_empty()` replays the triples saved in `data/graph/` into it, with no LLM calls.
- **For local development:** the same two instances run in `docker/neo4j-dev.yml`, on the same ports, so one `.env` works for both.
- **Rebuild once, ship forever:** `scripts/rebuild_backends.py` makes the paid extraction calls once and saves the triples. `--graph-from-cache` refills a fresh Neo4j for free.

---

## 5. What is built

| Requirement | Status | Notes |
|---|---|---|
| PDF → page images | Done | |
| Bilingual OCR (MinerU, local) | Done | Used for uploads. Average confidence about 90%. 4 Hindi/mixed pages detected on Patient A. |
| Azure Document Intelligence OCR for persistent PDFs | Done, **not yet run** | `prebuilt-layout`; tested offline against a mocked Azure API. The current `data/ocr/` is still MinerU output. |
| Chandra OCR as the alternative provider | **Not done** | `get_ocr_provider()` accepts only `mineru` |
| Flowsheet table parsing (FR-5.2.3) | **Partly** | With Azure OCR, persistent flowsheet tables come through as one `cell \| cell` line per row, so values stay paired with their dates. `table_rows` is still not emitted, so row-level chunking never runs (76 chunks for 76 pages). |
| Handwriting flag / `source_type` (FR-5.5.4) | **Partly** | Azure OCR sets `is_handwritten` when handwriting covers at least 30% of a page's text. MinerU (uploads) still hard-codes `False`. |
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
| Upload sandbox | Done | Multi-user, one unguessable session ID per upload |
| FastAPI backend, Docker, Azure / Streamlit Cloud split | Done (beyond SRS) | |
| Local Neo4j bundled in the GraphRAG image | Done, **image not yet built** | Logic verified with stubs; a real `docker build` + start is still needed (§8) |
| GPU/CPU auto-detection | Done | |
| Automated tests | Done | **360 passed** (2026-11-29, about 30 seconds, no network) |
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

## 7. Recent changes (branch `fresh-start`)

### 7.1 Single-engine builds (`1251c09`)
- **`core/engine.py` + `RAG_ENGINE`**: each deployment serves exactly one engine. `frontend/app_graph.py` and `frontend/app_pageindex.py` are the two Streamlit entry points. The Dockerfile requires `--build-arg RAG_ENGINE=graph|pageindex`. `/query` for the other engine returns 400. The PageIndex build never touches Neo4j (`neo4j_enabled()`).
- **Multi-user upload sandbox**: each upload gets an unguessable `temp_<12 hex>` ID, with per-session TTL, per-session subgraph delete, ID validation (blocks path traversal), and per-user visibility. Uploads are capped at 50 MB, checked for `%PDF`, and ingested off the event loop.
- **Thread safety**: `_LOCAL_LLAMA_LOCK` serializes calls to the shared llama.cpp context.
- **Security**: hard-coded temp-Neo4j credentials removed; CORS `allow_credentials` off; warning when `BACKEND_API_KEY` is unset.
- **OCR inside Docker**: CPU-only torch, `magic-pdf==1.3.12`, and `config/ocr_resources/` with `scripts/install_ocr_resources.py`, which patches magic-pdf's configs to match the PP-OCRv5 weights.

### 7.2 Local-first infrastructure (2026-11-29)
- **Neo4j is local** (§4.4): AuraDB is gone because it pauses after inactivity. The GraphRAG image bundles two Neo4j Community 5.26 instances. Persistent triples are saved in `data/graph/` and replayed at startup. The certificate-bypass fallback (`NEO4J_ALLOW_SELF_SIGNED_CERT`), which existed only for AuraDB behind a TLS-intercepting proxy, was removed.
- **External LLM is Azure OpenAI `gpt-5.4-mini`** via the Responses API (§4.3). `_call_openai` builds an `AzureOpenAI` client from `EXTERNAL_LLM_BASE_URL`. The old alias names (`LLM_PROVIDER_EXTERNAL`, `LLM_BUILD_*`, `*_INGESTION`) were dropped. `openai` replaces `google-genai` in `requirements-backend.txt`.
- **Repository restructured** into `api/`, `frontend/`, `core/`, `pipeline/`, `services/`, `scripts/`, `config/`, `docker/` (see README). Streamlit Cloud apps must point at `frontend/app_graph.py` / `frontend/app_pageindex.py`.
- **Tests**: 8 new, for the Azure wire format (offline mock transport), the triple cache, and the startup loader.

### 7.3 Deployment prep (2026-11-30)
Requirements fixed for the Azure Container Apps deployment: two images, external APIs only for building the persistent Patient A/B data, all graphs and trees stored inside the image (no storage service), local models for uploads, and the persistent data regenerated fresh.
- **Fail-closed cloud routing**: a PageIndex summary with no patient id now stays on the local model; only a named persistent patient reaches the cloud.
- **One local model**: MedGemma removed. Qwen2.5-7B is the code default and `download_models.py`'s default, and the image sets `LLM_PROVIDER`/`LLM_MODEL`/`LOCAL_MODEL_PATH` itself.
- **Per-engine Dockerfile stages**: a shared `base` stage, then `engine-graph` (adds Neo4j and Java) or `engine-pageindex`. The PageIndex image no longer carries Neo4j.
- Azure Document Intelligence is on the S0 tier, so the two Patient B page images over 4 MB are accepted (the 4 MB limit applies to F0 only).

---

## 8. Open issues and risks

### Correctness (highest priority, because this is medical evidence)
1. **Lab trends have no data.** 21 of 23 lab rows carry only the report date and none carries a result date. MinerU interleaves flowsheet values and dates, so `26/1.1` can't be told apart from the date `26/1`. UC-1 ("health progress") cannot be answered properly. Azure `prebuilt-layout` is the intended fix (table rows survive OCR), but it is **unmeasured** until the first Azure run and a rebuild.
2. **Extraction quality is modest.** F1 0.40 and JSON-valid 0.75 on the shipping local model. The previous persistent graph used Gemini, which committed negation errors: it extracted "Ascites" from "No ascites". **gpt-5.4-mini has not been evaluated at all.** `eval/run_extraction_eval.py` measures the local model only, and there is no eval of patient_b or of end-to-end answers.
3. **Handwriting is flagged only once Azure OCR has run**, and only for the persistent patients. Uploads (MinerU) are still never flagged, so NFR-1 remains unmet for the sandbox. Azure's handwriting detection does not cover Hindi.
4. **There is no persistent graph yet.** The old one lived in AuraDB, and `data/graph/` is empty until the first rebuild on gpt-5.4-mini (cost: §9.2). The PageIndex trees (2026-10-19) predate the `48da5c8` fixes and were built on Gemini.
5. **Use-case acceptance has never been run.** All 28 UC checks in `tests/manual_checklist.md` are open.
6. **Keyword and regex intent routing** (`classify_intents`, `is_structured_query`) is brittle and grows by keyword lists, such as the recurrence words added in `566eed0`. Phrasings it doesn't anticipate fall through to weaker paths.

### Security and operations
7. **Leaked AuraDB credential in git history.** The temp AuraDB URI, username and password were committed in `graph_backend/build.py`. The project no longer uses AuraDB, so **delete that AuraDB instance** (or rotate its password). If the repo is public, also consider rewriting history.
8. **`BACKEND_API_KEY` is optional.** Without it, patient records and uploads are open to anyone who can reach the backend. CORS is `*`.
9. **The Docker image with Neo4j has not been built or run yet.** The entrypoint was dry-run with stubbed Neo4j tools, but `docker build` and a real start are unverified. That includes the paths copied from the `neo4j:5.26.0-community` image and Neo4j running as root.
10. **Docker image size and memory.** `COPY models/` ships every GGUF in the folder (about 6.8 GB). Neo4j and its JRE add about 0.5 GB, to the PageIndex image too, which never uses them. The GraphRAG container runs two Neo4j JVMs (512 MB heap + 256 MB page cache each) next to the local LLM.
11. **Bundled Neo4j data is per-container.** Upload sessions and the graph live inside the container. The persistent graph is rebuilt from `data/graph/` on each start, and restarts wipe sandbox data, which is the intent. Nothing written to the persistent DB at runtime survives a restart.
12. **Upload latency.** Local-LLM ingestion takes minutes per page on CPU. The client timeout was raised to 1800 s. Concurrent users queue on one model lock.
13. **The test suite writes real data.** `tests/test_run_pipeline_phase1.py` re-runs the split and chunk stages on the real cached OCR, rewriting `data/reports/` and `data/_phase1_summary.md`. The output is deterministic, so it's harmless today, but it isn't isolated. The `atexit` purge also tries to reach `localhost:7688` when the run exits.
14. **The sandbox registry lives in process memory.** `_TEMP_SESSION_ACTIVITY` and `PATIENTS` are lost on restart. Running more than one backend worker would break session ownership.
15. **Azure deployment name.** `EXTERNAL_LLM_MODEL` must equal the Azure *deployment* name. Reasoning effort is pinned to `none` only when that name matches `gpt-5.<n>…`.

### Housekeeping
- The Chandra OCR provider in the SRS was never implemented. Either drop it from the docs or build it.
- The SRS and build guide are deleted. This file and the README are now the only design docs. Recover the SRS with `git show c927b5f^:docs/Medical_RAG_System_SRS_v2.md`.
- Commit-message quality is uneven. Many messages are bare `git status` output, e.g. `566eed0`.

---

## 9. Cost of the persistent data

### 9.1 OCR: Azure Document Intelligence `prebuilt-layout` (one-time)

Billing is per page analysed. Measured from the files: **76 pages** (Patient A 36, Patient B 40, matching the PDFs exactly). Each page is sent as its rendered PNG, which bills as 1 page.

| | Pages | Rate (S0 pay-as-you-go) | Cost |
|---|---|---|---|
| `prebuilt-layout` (chosen) | 76 | ~$10 per 1,000 pages | **~$0.76** |
| `prebuilt-read` (for comparison) | 76 | ~$1.50 per 1,000 pages | ~$0.11 |
| F0 (free) resource | 76 | 500 pages/month free | $0 |

- It's one-time: results are cached in `data/ocr/`, and later pipeline runs reuse them. Polling calls and failed requests are not billed. No paid add-ons are requested (high resolution, languages, formulas).
- Rates come from a Microsoft Q&A answer; the official pricing page renders them client-side. Check them for your region.
- On an F0 resource, the 4 MB file limit rejects 2 Patient B page images (4.1–4.6 MB). S0 accepts up to 500 MB.
- Azure output changes chunk text, so the gpt-5.4-mini rebuild estimate below will shift a little once it has run.

### 9.2 Graph and PageIndex rebuild (gpt-5.4-mini)

Measured offline on 2026-11-29. The real prompt builders ran over the real chunks with the LLM call replaced by a recorder, so no API call was made. Token counts use about 4 characters per token for Latin text and 2 for Devanagari, which is roughly ±20%. Prices: **$0.75 per 1M input tokens, $4.50 per 1M output tokens**, the OpenAI list price; Azure Global Standard matches it, and regional or data-zone deployments can be about 10% higher.

| Rebuild | Calls | Input tokens (measured) | Output tokens (estimated) | Cost per call | Cost per rebuild |
|---|---|---|---|---|---|
| **GraphRAG** (1 extraction call per chunk) | 76 (A 36, B 40) | ~137k (avg 1.8k, max 2.6k) | ~16k–84k (3–12 triples × ~70–90 tokens) | ~$0.002–0.007 (typical ~$0.003) | **~$0.17–0.48, typically ~$0.24** |
| **PageIndex** (1 summary per report, plus 1 root per patient) | 36 (34 + 2) | ~23k (avg 0.65k) | ~4.6k (~120 per report, ~250 per root) | ~$0.001 | **~$0.04** |

- Reasoning effort is pinned to `none`. At `low` or `medium`, each call would add a few hundred to ~1.5k billed reasoning tokens: about +$0.10–0.50 for the graph rebuild.
- Retries (one per failed call) and the triple budget are already in these ranges. Chunking and normalization run locally and cost nothing.
- Throughput: at `LLM_CLOUD_RPM=15`, the 112 calls take about 8 minutes minimum. Raise it to your Azure deployment's limit for a faster rebuild.

---

## 10. What's remaining, in suggested order

1. **OCR the persistent PDFs with Azure** (`python scripts/run_pipeline_phase1.py`, about $0.76), and check a few flowsheet pages in `data/ocr/`.
2. **Start Docker Desktop, run `docker/neo4j-dev.yml`, and do the first rebuild** (`python scripts/rebuild_backends.py`, about $0.30). This creates `data/graph/` and new PageIndex trees on gpt-5.4-mini. Then verify node and relationship counts.
3. **Build and start the GraphRAG image** and confirm: both Neo4j instances start, the graph loads from `data/graph/`, `/health` is green, and an upload round-trip works. Point the Streamlit Cloud apps at `frontend/app_graph.py` / `frontend/app_pageindex.py`.
4. **Delete the old AuraDB instances** (the leaked credential, §8 item 7).
5. **Run the manual checklist**: UC-1 to UC-6 on both engines, recording real answers. This is the acceptance bar from the SRS.
6. **End-to-end answer eval**: extend `eval/` from extraction to question → answer, with expected and forbidden facts per use case. Include patient_b, and score gpt-5.4-mini's extraction against the gold set.
7. **Row-level flowsheet chunks**: turn Azure's `tables` into `table_rows`, so `chunk.py` emits one dated chunk per row and lab trends (UC-1) get dated series. This increases chunk count, and so the rebuild's LLM calls.
8. **A handwriting signal for uploads** (MinerU), to satisfy NFR-1 in the sandbox as well.
9. **Deploy on Azure Container Apps**: exactly one replica per app (an upload session lives inside one container), minimum one replica (cold start reloads the model and Neo4j), about 8 GB+ memory for the GraphRAG app, so a dedicated workload profile. Set no `LLM_API_KEY` or `AZURE_OCR_*` there. Require `BACKEND_API_KEY`.

---

## 11. Running it

```bash
pip install -r requirements.txt --extra-index-url https://abetlen.github.io/llama-cpp-python/whl/cpu
python scripts/install_ocr_resources.py          # once, after installing magic-pdf
cp .env.example .env                             # Neo4j passwords (+ build-only keys to rebuild)

docker compose -f docker/neo4j-dev.yml --env-file .env up -d   # local Neo4j (7687 + 7688)

python scripts/run_pipeline_phase1.py            # OCR → split → normalize → chunk → evidence
python scripts/rebuild_backends.py               # graph + PageIndex on gpt-5.4-mini (paid)
python scripts/rebuild_backends.py --graph-from-cache   # refill Neo4j from data/graph/ (free)

streamlit run frontend/app_graph.py              # or frontend/app_pageindex.py (not both at once)

docker build --build-arg RAG_ENGINE=graph -t medrag-graph .
docker run -p 8000:8000 medrag-graph

pytest -q                                        # 360 tests, ~30 s
python eval/run_extraction_eval.py --label mylabel --n 8
```

Requirements: Python 3.10–3.13, Poppler, Docker (local Neo4j and images), an Azure OpenAI key with a `gpt-5.4-mini` deployment for persistent rebuilds, and a local GGUF in `models/`.
