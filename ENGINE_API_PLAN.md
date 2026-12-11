# Engine API Plan: from a Streamlit demo to an API-only engine

Status: built, 2026-12-08. Phases 1–7 are done (§7), and both engines pass the PostgreSQL backend simulator (§7.8). Not yet deployed on Azure. The architecture in §4 was reviewed and accepted by the mentor on 2026-12-04 ([docs/system_architecture.png](docs/system_architecture.png)).
Companions: [PROJECT_OVERVIEW.md](PROJECT_OVERVIEW.md) (history up to 2026-11-29; partly out of date, see §2.3) and [QUALITY_PLAN.md](QUALITY_PLAN.md) (quality work, stages 1–7, all done).

---

## 1. In one paragraph

Today the project is a demo over two fixed patient PDFs (Patients A and B). Each of its two engines (GraphRAG and PageIndex) has a Streamlit app and a FastAPI backend. User uploads are temporary sessions that are deleted after 30 minutes. The new purpose is a **pre-visit history engine**:
- A patient uploads old medical records before a visit.
- When the doctor opens that patient, they see a summary of the history at once, and can ask follow-up questions in a chat.
- The mentor has built the frontend, the backend and a PostgreSQL database.
- **We deliver only the engine: an HTTP API with Swagger documentation, one deployment per engine.**

The pipeline (OCR, report splitting, evidence, graph or tree, answer checking) is kept. What changes:
- the API
- the data model (several documents per patient, kept instead of purged)
- a summary that runs on the local model
- streamed chat with follow-ups
- removal of the Streamlit frontend and of the temporary-session machinery

---

## 2. The current project

### 2.1 What it does
Scanned oncology records in English and Hindi go through this pipeline:

```
PDF → page images (pdf2image) → OCR → identifier scrub → report split + dates → chunks + lab rows → evidence records
    → GraphRAG: model extracts facts → Neo4j            (graph_backend/)
    → PageIndex: report summaries → per-patient tree    (pageindex_backend/)
question → retrieve (graph templates + BM25, or tree navigation) → local model answer
         → numbers checked against cited evidence → cited answer
```

| Area | Where | Notes |
|---|---|---|
| Ingestion | `pipeline/` | `ingest`, `ocr` (Azure layout for A/B, local MinerU for uploads), `scrub`, `split_reports`, `chunk`, `labs`, `markers`, `normalize`, `evidence_store`, `summaries` |
| GraphRAG | `graph_backend/` | Model extraction plus a fact check (A/B only), lab rows and receptor/TNM written by code, fixed Cypher templates, BM25 fallback |
| PageIndex | `pageindex_backend/` | Root → report summaries → pages. One routing model call per patient. Structured-fact fast path. |
| Answering | `services/orchestrate.py` | `[E1]` labels, BM25 ranking, 6,000-character budget, template answers, number check with one retry, disclaimer added in code |
| Uploads | `services/temp_session.py` | `temp_<hex>` IDs, local models only, sandbox Neo4j on port 7688, purged after 30 minutes |
| API | `api/main.py` | `/health`, `/patients`, `/query`, `/evidence/{id}`, `/upload_report`, `/cleanup_session` |
| Frontend | `frontend/` | Streamlit: `app.py`, `app_graph.py`, `app_pageindex.py`, `api_client.py` |
| Packaging | `Dockerfile`, `docker/entrypoint.sh`, `scripts/check_image.py`, `scripts/split_engines.py` | One image per engine. Patient A/B data is baked in. Two Neo4j instances in the graph image. |
| Models | `models/` | Qwen2.5-7B-Instruct Q4_K_M (llama.cpp, CPU) and MinerU OCR weights. No external API calls at runtime (`ALLOW_EXTERNAL_APIS=false`, `openai` not installed). |
| Evaluation | `eval/` | Fact sheets for all 76 pages, 39 answer questions, extraction, OCR and report evals |
| Tests | `tests/` | 383 test functions |

### 2.2 Measured numbers (the baseline to keep or beat)
From QUALITY_PLAN.md and `eval/results/`. Dev machine, 16 CPU threads, no GPU. Nothing has been measured on an Azure-sized container yet.

| | GraphRAG | PageIndex |
|---|---|---|
| Answer recall, A/B built with gpt-5.4-mini (item 36) | 0.717 | 0.697 |
| Answer recall, A/B uploaded through the local path | 0.60–0.62 | 0.59–0.60 |
| Forbidden-fact hits (item 36) | 0 | 2 |
| Answer latency, mean / median / slowest | 75 / 87 / 159 s | 230 / 259 / 622 s |
| Upload of the 40-page Patient B (local OCR + local model) | 43 min | 18–26 min |
| Upload of the 36-page Patient A | 57 min | 28–34 min |

- OCR takes 21–33 s per page.
- Graph extraction takes ~42 s per chunk.
- PageIndex is slow because its routing call reads every report summary (~3,900–4,450 tokens per patient) before the answer call.
- Report dates are right only ~55% of the time on local OCR text; handwriting is read poorly.

### 2.3 Where PROJECT_OVERVIEW.md is out of date
It is a 2026-11-29 snapshot, and some of its claims are now wrong:
- It says `data/graph/` is empty, Azure OCR hasn't run and the images aren't built. All three have been done since.
- It says there are 76 evidence records and 34 reports. There are 98 records (58 for A, 40 for B) and 49 reports.
- It still describes the model-written Cypher fallback, which was deleted in item 33.

QUALITY_PLAN.md §5 is the accurate record.

---

## 3. Decisions made (and why)

| # | Decision | Choice | Source and reason |
|---|---|---|---|
| D1 | Purpose | Pre-visit history: the doctor sees a summary at once and can ask follow-up questions | Mentor's requirement |
| D2 | Temporary sessions | **Dropped.** Documents are kept per patient. No 30-minute purge, no purge at startup or shutdown. | Mentor's requirement |
| D3 | What we deliver | **API only.** The mentor's frontend and backend call it. Streamlit is removed. | Mentor: "everything is API" |
| D4 | Documentation | Swagger UI (FastAPI's `/docs`) showing every endpoint: what it does and how | Mentor's request |
| D5 | Engines | **Both, deployed separately**, with the **same API contract**, to compare which works better | Mentor's answer 2 |
| D6 | Callers | Only the mentor's backend calls the engine, with an `X-API-Key` header. The browser never does. | Keeps the key and patient data out of the browser |
| D7 | Patient identity | The mentor's internal **UUID**. The engine never sees the MRN or the patient's name. | Mentor's patient API: MRN → UUID search, history by UUID |
| D8 | Document identity | `document_id` is sent by the mentor's backend with each PDF | Mentor's answer |
| D9 | Where PDFs live | In the mentor's PostgreSQL. **Only their backend can reach the database.** Their backend provides PDFs to the engine. | Mentor's answer 1 |
| D10 | How PDFs reach us | **Push:** the backend sends the PDF in the upload request. After a restart, the backend re-sends the documents the engine reports it no longer holds. | Follows from D9. Needs no endpoint on their side. |
| D11 | Job status | **Polling** (`GET /jobs/{id}`), no callbacks | Mentor's answer |
| D12 | Summary storage | The mentor's DB stores the summary. The engine builds it at the end of processing, and their backend fetches and saves it. | Mentor's answer. The doctor's summary survives our restarts. |
| D13 | Summary schema | **Our choice** (§5.5) | Mentor's answer 6 |
| D14 | EHR data (encounters, allergies) | **Not used and not shown.** Everything the frontend shows comes from the engine. | Mentor's answer |
| D15 | Chat | **Streamed**, follow-ups expected, history sent by the backend with each question | Mentor's answers |
| D16 | Citations | **Dropped from the output.** Kept *inside* the engine, because the number check and invented-source removal depend on them; they are stripped before sending. | Mentor: citations dropped. Safety checks kept. |
| D17 | Page images | **Not stored.** Rendered for OCR, then deleted. The PDF is deleted after processing too. | Mentor: no page-image storage. No viewer needs them without citations. |
| D18 | PDF deletion | **None.** No delete endpoints. | Mentor's answer 5 |
| D19 | Storage | **Ephemeral container disk (~8 GB) for testing.** Everything the engine holds is lost on redeploy or restart. | Mentor's answer. Footprint after D17 is under 1 MB per 40-page record (85 MB while processing). |
| D20 | Replicas | **Exactly one** (min = max = 1) | Ephemeral files, in-memory jobs and one model all live in one container. Min 1 prevents scale-to-zero from wiping data. |
| D21 | Hardware | **CPU only for now.** A better configuration may come later. | Mentor's answer 3 |
| D22 | Timeouts | Not a concern for now | Mentor's answer 4 |
| D23 | Models at runtime | Local only: Qwen2.5-7B-Instruct Q4_K_M and MinerU OCR. No external APIs. | Earlier requirement (WS8), unchanged |
| D24 | Graph storage | Neo4j **inside the graph container**, one instance (the 7688 sandbox goes). Patients are separated by patient-keyed IDs and patient-filtered queries. Triples are also saved per patient, so Neo4j can be refilled without re-extraction. | Community Edition allows one user database. All 15 retrieval queries already start `MATCH (p:Patient {patient_id: $patient_id})`. |
| D25 | Patients A and B | **Not shipped in the image.** The engine starts empty. Their PDFs and fact sheets become test fixtures. | Real use is upload-only. Their gpt-built data stays on the dev machine for comparison. |
| D26 | Testing | Done entirely by us (§8): the mentor's backend is not available yet | Mentor's answer |

**Considered and rejected:**
- **Neo4j data on Azure Files.** Network filesystems are discouraged for Neo4j.
- **Neo4j on a VM, AKS, AuraDB or Cosmos DB for Gremlin.** More infrastructure than a test deployment needs. Cosmos would also mean rewriting every query.
- **Writing extracted facts into the mentor's clinical tables.** Unverified model output would mix with the real record.
- **Fetching EHR data from the mentor's API.** Ruled out by D14.
- **A long-running HTTP request per upload.** Uploads take 18–57 minutes.

---

## 4. The target system

Diagram: [docs/system_architecture.png](docs/system_architecture.png) (generated by [docs/make_architecture.py](docs/make_architecture.py)).

```
Patient → mentor frontend → mentor backend → saves PDF in PostgreSQL (document_id)
                                           → POST /patients/{uuid}/documents (PDF, document_id) → 202 job_id
                                             engine: render → OCR → scrub → split → evidence → graph | tree → summary
                                           → GET /jobs/{job_id} until done → GET /patients/{uuid}/summary → saved in PostgreSQL
Doctor  → mentor frontend → mentor backend → reads the stored summary (engine not called)
        → asks a question → POST /patients/{uuid}/chat {question, history} → streamed sentences
```

**After a restart** (redeploy, crash, maintenance), the engine holds nothing:
1. Polling an old `job_id` returns 404.
2. `GET /patients/{uuid}/documents` returns an empty list.
3. `/chat` for that patient returns `409 no_documents`.
4. The backend re-sends the patient's PDFs, which it always has (D10). Meanwhile, the summary already stored in its database stays visible.

---

## 5. API contract

Both engines expose the same contract. Each deployment reports its engine in `/health`.
- All endpoints except `/health` require `X-API-Key`.
- The Swagger UI is at `/docs`, and the machine-readable contract at `/openapi.json`.

| Method and path | Purpose |
|---|---|
| `GET /health` | Liveness, engine name, whether the model is loaded, queue length |
| `POST /patients/{patient_id}/documents` | Accept one PDF for a patient and queue it for processing |
| `GET /jobs/{job_id}` | Processing status of one document |
| `GET /patients/{patient_id}/documents` | Which documents the engine currently holds for the patient |
| `GET /patients/{patient_id}/summary` | The patient's history summary, over every document processed so far |
| `POST /patients/{patient_id}/chat` | Answer a question about the patient, streamed sentence by sentence |

### 5.1 Identifiers
- `patient_id`: a UUID (validated: lowercase hex and hyphens).
- `document_id`: 1–64 characters of `[A-Za-z0-9-]`.
- Neither may contain `__`, because the engine uses it as a separator inside evidence IDs.
- Invalid IDs return 400. This also blocks path traversal, since the IDs become folder names.

### 5.2 `POST /patients/{patient_id}/documents`
- **Request:** `multipart/form-data` with `file` (a PDF, JPEG or PNG; repeat it to send several files as one document, their pages joined in the order sent; at most 50 MB in all) and `document_id`.
- **Responses:**
  - `202 {job_id, patient_id, document_id, status: "queued"}`
  - `200 {status: "already_processed", ...}` if this `document_id` is already held; re-sending is harmless
  - `400` for a bad ID or a non-PDF; `413` if too large
- **How it works:** the PDF is saved to the engine's disk and a job is queued. One worker thread processes jobs one at a time, in order. The steps are in §6.2.

### 5.3 `GET /jobs/{job_id}`
- **Response:** `{job_id, patient_id, document_id, status: queued|running|done|failed, step: "2/7 OCR", pages_done, pages_total, started_at, finished_at, error}`
- `404` if the job is unknown, for example after a restart. The backend then checks the documents list.

### 5.4 `GET /patients/{patient_id}/documents`
- **Response:** `{patient_id, documents: [{document_id, filename, pages, status: queued|processing|done|failed, processed_at}]}`
- An empty list means the engine holds nothing for this patient.

### 5.5 `GET /patients/{patient_id}/summary` (schema: our choice, D13)
```json
{
  "patient_id": "7f3c9a2e-…",
  "engine": "graph",
  "generated_at": "2026-12-04T10:15:00Z",
  "status": "ready",
  "documents_included": ["doc-17", "doc-18"],
  "documents_pending": [],
  "sections": {
    "diagnosis":  [{"text": "Infiltrating ductal carcinoma, left breast, ER/PR negative, HER2 3+", "date": "2017-09-25"}],
    "treatments": [{"text": "Paclitaxel 250 mg, cycle 2 given", "date": "2018-03-20"}],
    "timeline":   [{"text": "FNAC of left breast lump: carcinoma", "date": "2017-09-25"}]
  },
  "gaps": [
    "4 pages were hard to read; values on them may be misread.",
    "3 reports have no date.",
    "No allergy information was found in the uploaded records."
  ]
}
```
- `status: processing` means some documents are still being processed: the summary covers `documents_included`. `404` means no documents are held.
- Sections start as the three the existing builder writes. Allergies, other conditions and current medications can be added once the first real output has been reviewed.
- The **`gaps` are computed by code**, not the model:
  - low-legibility pages
  - undated reports
  - failed documents
  - sections that came out empty
- No citations are output (D16).

### 5.6 `POST /patients/{patient_id}/chat`
- **Request:**
  ```json
  {"question": "What chemotherapy was given?", "history": [{"role": "user", "content": "…"}, {"role": "assistant", "content": "…"}]}
  ```
- **Response:** `text/event-stream`:
  ```
  event: sentence   data: {"text": "Paclitaxel 250 mg was given on 20 Mar 2018."}
  event: sentence   data: {"text": "…"}
  event: notice     data: {"text": "1 document is still being processed and is not included."}   (only if so)
  event: done       data: {"seconds": 82.4}
  event: error      data: {"code": "...", "message": "..."}                                     (if it fails mid-answer)
  ```
- `409 no_documents` if the engine holds nothing for the patient. This is returned before the stream starts.
- Swagger's "Try it out" shows the stream only once it has finished. Use `curl -N` or the mock backend (§8) to watch it live.

---

## 6. Modifications

### 6.1 Data model and storage
1. **One data-folder setting.** About 29 places build `data/...` from the project root. Replace them with one `DATA_DIR` setting (default `./data`), so a mounted share can be pointed at later with no code change.
2. **Several documents per patient: append pages to the patient.**
   - Existing pipeline code is keyed by `patient_id` and expects one PDF.
   - Each new document's pages continue the patient's page numbering (document 2 of a 40-page document 1 starts at `page_41`).
   - Report numbering continues the same way: a report's id is its first page (`report_0041`), so ids never repeat or shift.
   - Everything keyed by `patient_id` then keeps working unchanged: evidence, graph, tree, retrieval and answering.
   - Changes needed:
     - `render_pdf_to_pages` gains a page offset.
     - Report splitting runs **per document** (a report never spans two PDFs), so earlier reports and their IDs never change.
     - A manifest `DATA_DIR/manifests/{patient_id}.json` maps each `document_id` to its page range, reports and status.
   - The document is not in the evidence ID. That's fine: citations are not output, and documents are never deleted (D18).
   - Rejected alternative: a separate pipeline ID per document, which would need patient-level aggregation in every loader and query.
3. **After OCR, delete the page images and the PDF** (D17). The OCR JSON is all later steps need. Check that no later step reads `page_image_path` or the PDF; the evidence records carry the image path, so set it to empty.
4. **Atomic writes** (write to a temporary file, then rename) for evidence, chunk, tree and manifest JSON. Chat may read them while a job writes.

### 6.2 Processing jobs
`services/temp_session.py` becomes `services/documents.py`. For one document, the steps are:
1. Validate and save the PDF.
2. Render its pages at the patient's next page numbers.
3. OCR the new pages (local MinerU; existing pages are cached).
4. Scrub identifiers.
5. Split the new pages into reports and dates, continuing report numbering.
6. Rebuild chunks and evidence for the patient. This is code only, 4–9 s.
7. Update the index **incrementally**:
   - **Graph:** extract facts only for evidence IDs not already in the patient's triples file. The cache-by-evidence-ID mechanism already exists (`from_cache` in `build_graph_for_patient`). Save the triples for uploads too; that save is currently skipped for temporary patients.
   - **PageIndex:** reuse existing report nodes and their summaries, summarise only the new reports, and regenerate the root.
8. Build the patient summary (§6.3).
9. Update the manifest. Delete the page images and the PDF.

**Remove the temporary-patient logic:**
- **This is critical: uploads would fail today.** `require_build_access` ([core/external.py:38](core/external.py#L38)) raises for any patient whose ID doesn't start with `temp_` when external APIs are off, which is how the image runs.
  - All uploads become "local-only patients". The whole job runs inside the existing `local_only()` context, and `require_build_access` and the `is_temp_patient` checks are removed from the runtime path.
  - The A/B build path with external models leaves the runtime. Its scripts stay for the dev machine.
- Remove: the janitor, startup and shutdown purges, `cleanup_temp_patient`, `purge_all_temporary_data`, `_TEMP_SESSION_ACTIVITY`, `new_temp_patient_id`, the sandbox Neo4j (`TEMP_NEO4J_*`, `get_temp_driver`, `get_driver_for_patient`) and `load_persistent_graph_if_empty`.
- The patient registry (`core/patients.py`) is read from the manifests on disk, not from an in-memory dictionary.

**Job runner:**
- One worker thread and an in-memory queue and job registry. Jobs run one at a time, so two jobs never write the same patient's files.
- Chat runs alongside. The model lock is held **per model call**, so a question waits for at most one in-flight call (~40–60 s), not for the whole job. CPU contention still slows both.

### 6.3 The patient summary on the local model
- **Today:** `build_patient_summary` makes **one external call with every page of the patient** and refuses to run without external access.
  - Locally that can't fit: a 36-page record is about 13k tokens against an 8k context.
- **New:**
  1. Run the same prompt, schema and line checker **once per report**. The checker keeps a line only if its page exists and contains every number and date in it.
  2. Cache each report's lines.
  3. Merge by code: remove duplicates, sort the timeline by date, cap each section (`MAX_LINES`). *Changed in phase 3: the API returns every merged line and chat reads the latest `MAX_LINES` (§7.3).*
  4. Compute the gaps by code.
- A new document only adds calls for its own reports.
- **Cost:** about one model call per report, 20–27 reports per 40-page record. That is roughly 10–25 min more per upload on CPU (estimate; measure it).
  - For PageIndex, a later option is to produce the report summary and the summary lines in one call.
- Both engines use **the same summary builder**, so the comparison between them is about chat.

### 6.4 Chat
1. **One patient and one view.** Remove `mode` and `selected_patients`. Always use the clinical-staff style. Drop the group-comparison prompt. *(Changed in phase 7, §7.7: the clinical-staff style made the local model refuse; the chat uses the plain-language style.)*
2. **Follow-ups:**
   - Retrieval uses the previous question plus the new one. This is cheap, with no extra model call, and lets "and the dose?" still find the drug.
   - The answer prompt includes the last two turns of `history`. More turns would slow the prompt.
   - Rewriting the question with the model is a later option if this proves weak.
3. **Streaming with the safety check kept:**
   - Add a streaming mode to the local call (`create_chat_completion(stream=True)`).
   - Buffer tokens into sentences. Check each finished sentence's numbers against the evidence it cites. Send it with its citations stripped, or drop it.
   - Template answers (labs, receptors, staging, cycle counts) are code-built and sent at once.
   - The disclaimer is added by code.
   - **What changes:** the whole-answer retry (`generate_answer` today) is replaced by dropping failed sentences, because text already sent can't be retracted.
4. **No documents held:** return `409 no_documents`. While a job for the patient is running, answer from the processed documents and send a `notice` event.
5. **Load the model at startup** (in the background), so the first question isn't a cold start. That was 308 s in the Docker test.

### 6.5 API and Swagger (`api/main.py`)
- Rewrite the routes as in §5.
- Use Pydantic request and response models with `examples`, so Swagger shows real payloads.
- Use tags (Documents, Jobs, Summary, Chat, System) and an `X-API-Key` security scheme, so Swagger shows an **Authorize** button.
- Each endpoint's description explains **what it does and how**: pipeline steps, expected time on CPU, errors.
- `BACKEND_API_KEY` is **required**: the API refuses to start without it. Any value works locally.
- Remove the CORS middleware. Only the backend calls the API, and Swagger is same-origin.
- Delete `/patients`, `/query`, `/evidence/{id}`, `/upload_report` and `/cleanup_session`.

### 6.6 Packaging
- **Dockerfile:** copy no patient data. `data/` in the image holds only `data/normalization/`. Keep the per-engine stages.
- **`docker/entrypoint.sh`:** start one Neo4j instance (7687). Drop the 7688 sandbox and its password.
- **`scripts/check_image.py`:**
  - Replace "A/B evidence and index present" with "no patient data in the image".
  - Keep: one GGUF, external APIs off, no `openai`, no `eval/`, no `.env`.
- **`scripts/split_engines.py` and `deploy_docs/`:**
  - Drop the frontend and `FRONTEND_CHANGES_*`.
  - The DEPLOY docs state: min = max = 1 replica, `BACKEND_API_KEY` required, ephemeral storage, about 8 GB RAM for the graph image.
- **Delete:**
  - `frontend/`, `.streamlit/`, `frontend/requirements.txt`
  - the Streamlit parts of `requirements.txt`
  - tests tied to the frontend or temporary sessions: `test_api_client.py`, `test_app_admin.py`, `test_app_skeleton.py`, `test_chat_interface.py`, `test_evidence_panel.py`
  - rewrite `test_api.py`, `test_local_only.py` and `test_split_engines.py`

### 6.7 Documentation
- Update README and PROJECT_OVERVIEW (§2.3) to describe the API engine.
- Keep this plan as the decision record.

---

## 7. Order of work

Each phase ends with the test suite green.

| Phase | Work | Done when |
|---|---|---|
| 0 | Branch; record the baseline (§2.2) | — |
| 1 | `DATA_DIR`, ID validation, manifest, page offset, per-document split, atomic writes | Two PDFs for one patient give one continuous patient with stable report IDs. **Done 2026-12-04** (§7.1) |
| 2 | Job runner, `services/documents.py`, temp logic removed, incremental graph and tree, single Neo4j | A second upload for the same patient extracts only its own pages. **Done 2026-12-04** (§7.2) |
| 3 | Local per-report summary and gaps | Summary JSON as in §5.5 for A and B. **Done 2026-12-04** (§7.3) |
| 4 | Chat: one view, history, follow-up retrieval, sentence streaming | A streamed answer passes the number check sentence by sentence. **Done 2026-12-04** (§7.4) |
| 5 | New API, Swagger descriptions and examples, API key required, model warm-up | `/docs` shows the full contract, and every call works from "Try it out". **Done 2026-12-04** (§7.5) |
| 6 | Docker, entrypoint, `check_image`, `split_engines`, deploy docs, frontend deleted | Both images build, start empty and pass the mock-backend run (§8) **Done 2026-12-04** (§7.6) |
| 7 | Measurement on both engines | Numbers in §8.4 recorded **Done 2026-12-05** (§7.7) |

### 7.1 Phase 1 record (2026-12-04)
- **Where:** `core/storage.py` holds `data_dir()` (`DATA_DIR`, default `./data`), the id checks, atomic writes and the manifest (`DATA_DIR/manifests/{patient_id}.json`). `services/documents.py` `process_document` adds one PDF to a patient: save it as `raw/{patient_id}/{document_id}.pdf`, render at the next page numbers, OCR the new pages, split them, rebuild the evidence, record the result in the manifest. Phase 2 adds the job runner, the index update, the summary and the clean-up.
- **OCR across documents:** `ocr_all_pages(pages=…)` reads only the new pages. A new page that repeats an earlier document's page is marked as the duplicate, never the earlier one. The identifier scrub runs over all the patient's pages, so a name found in one document is redacted in the others. A page's digital text is read from its own document's PDF and page (`_source_pdf` reads the manifest).
- **Ids:** `patient_id` must be a lowercase UUID. `document_id` is 1–64 characters of `[A-Za-z0-9-]`, which also rules out `__`.
- **Atomic writes:** evidence, chunks, reports, OCR pages, trees, triples, summaries and the manifest.
- **Checked:** `tests/test_documents.py` (18 tests; suite 464 passed). A smoke run on scanned pages, Patient B pages 33–34 and 36 as two documents through local OCR, gave pages 1–2 and 3, kept the first document's report ids, and split no report across the two (~28 s per document).
- **Not changed yet:** the old upload path (`services/temp_session.py`, `/upload_report`) still runs as before; it is replaced in phase 2. Evidence records still carry `page_image_path` relative to the project; §6.1 item 3 empties it in phase 2. The dev scripts and `eval/` still read the project's `data/`.

### 7.2 Phase 2 record (2026-12-04)
- **Jobs (`services/documents.py`):** `submit_document` checks the ids and the PDF, saves it, reserves its pages in the manifest (status `queued`) and queues a job; one worker thread runs jobs in order. A document already held returns `already_processed` with no job; one already queued or running returns its job. `get_job` gives `status`, `step` (`"2/6 OCR"`), `pages_done`/`pages_total`, times and the error. `process_document` is the same work, synchronous, for scripts and tests. Steps: render, OCR, split, evidence, index, clean-up. The summary step joined in phase 3.
- **Incremental index:** `build_graph_for_patient(incremental=True)` skips every chunk whose evidence id is in the patient's triples file: not extracted, and not written again, because LabResult and Staging nodes are CREATEd and would duplicate. Lab-row triples are now saved in that file too. `build_pageindex_for_patient(incremental=True)` keeps the summary of every report already in the saved tree; only new reports and the root cost a model call.
- **Local only:** the job runs in `local_only()`. The cloud is used where `external_apis_allowed()` is true, which is the dev machine's A/B build only (extraction, the 3.1 fact check, PageIndex summaries, Azure OCR). `require_build_access` became `require_external_apis`, called by `scripts/rebuild_backends.py` (before it wipes anything) and the A/B summary builder.
- **Removed:** `services/temp_session.py`, the janitor and the purges, `/upload_report` and `/cleanup_session`, `is_temp_patient`, the sandbox Neo4j (`TEMP_NEO4J_*`, `get_temp_driver`, `get_driver_for_patient`, the 7688 instance in `docker/entrypoint.sh` and `docker/neo4j-dev.yml`) and `load_persistent_graph_if_empty` (the rebuild script's `--graph-from-cache` does that job on the dev machine).
- **Moved forward from phase 6:** the Streamlit frontend (`frontend/`, `.streamlit/`, `FRONTEND_CHANGES_*`, its five test files) was deleted here, because it was built on the temporary sessions.
- **API in between:** `POST /patients/{patient_id}/documents` and `GET /jobs/{job_id}` exist already, so the engine can take uploads; phase 5 adds the rest of the contract and the Swagger write-ups. `/patients`, `/query` and `/evidence` stay until phase 5.
- **Deleted after each job (D17):** the PDF and the page images, whether the job succeeded or failed (a failed document is re-sent). Evidence records carry an empty `page_image_path`.
- **Checked:** suite 417 passed (the deleted frontend and sandbox tests are gone; 9 new). End to end on the PageIndex engine through the HTTP API, local models: Patient B pages 33–34, then 36, as two documents of one patient. Each job reported its steps and pages, took about 60 s, and left no PDF or page image. The manifest held pages 1–2 and 3, reports `report_0001`–`0002` and `report_0003`, and re-sending the first document answered 200 `already_processed`. The graph engine was not run end to end (Docker Desktop was not running); its incremental build is covered by `test_a_new_document_extracts_only_its_own_chunks`.
- **Not changed yet:** README, PROJECT_OVERVIEW and `deploy_docs/` still describe the sandbox (phase 6). `scripts/split_engines.py` still ships the A/B data, and `scripts/check_image.py` still requires it (phase 6).

### 7.3 Phase 3 record (2026-12-04)
- **Builder (`pipeline/summaries.py`):** `summarise_report` makes one call per report with the existing prompt, schema and line checker (a report's pages up to ~12k characters). The call goes to the cloud only where `external_apis_allowed()`; a document job's `local_only()` keeps it local. `build_patient_summary(previous=…)` keeps every report already in the summary file, keyed by report id, so a new document costs calls for its own reports only. A report whose call fails is left out, named in `failed_reports`, and retried at the next build. `merge_reports` drops exact repeats and sorts each section by date. A line's date is its own if `normalize_date` reads it, otherwise its report's; that ISO date (`when`) is what the API shows. `summary_gaps` states the gaps by code: low-legibility pages, undated reports, failed documents, reports not summarised, and empty sections. Both engines use this builder.
- **Job:** a new step `6/7 Writing the summary` comes after the index update.
- **API:** `GET /patients/{patient_id}/summary` returns §5.5 (`services.documents.patient_summary`). It is 404 with no documents and 400 for a bad id. Status is `processing` while a document is queued or running. Gaps are counted over the included documents only.
- **Cap moved:** the first real output showed that keeping the latest `MAX_LINES` cut all of B's 2014 history (the first diagnosis, grade and receptors) and A's 2004 course. The cap existed for the chat prompt, so the API summary now returns every merged line, and `summary_facts` gives chat the latest `MAX_LINES` of each section, as before.
- **Checked:** suite 424 passed (7 new tests). The local model (Qwen2.5-7B Q4_K_M, CPU) ran over A and B's existing chunks:

  | Patient | Reports | Time | Lines kept (diagnosis / treatments / timeline) | Rejected by the number check |
  |---|---|---|---|---|
  | A | 22 | 1377 s (23 min) | 33 / 25 / 40 | 14 |
  | B | 27 | 1402 s (23 min) | 35 / 22 / 52 | 10 |

  Per report: 7–159 s, median 51 s. Both views have the §5.5 shape, cover 2004–2018 (A) and 2014–2018 (B) in date order, and list the undated reports as gaps (2 for A, 4 for B).
- **Quality seen (for the §8.4 summary eval):**
  - A's diagnosis section holds a full blood count (the prompt does not keep lab values out).
  - B's treatments hold receptor results marked "planned".
  - OCR fragments pass the checker because they hold no numbers ("magn free", "VI", "C2").
  - The same fact worded differently stays twice (only exact repeats are dropped).
  - Prompt changes wait for that eval.
- **Not changed yet:** the job's `pages_done` does not count reports during the summary step. `scripts/rebuild_backends.py` still writes A/B summaries with the cloud, now one call per report.

### 7.4 Phase 4 record (2026-12-04)
- **One patient, one view (`services/orchestrate.py`):** `mode`, `selected_patients`, the patient-view style and its explanation call, and the group prompt are gone. The prompt is written for clinical staff (reverted to the plain-language style in phase 7, §7.7). `answer_question(question, patient_id, history, backend)` defaults to the deployment's engine.
- **Follow-ups:** retrieval searches the previous user question plus the new one. The answer prompt carries the last two exchanges of `history` (4 messages, each cut to 600 characters) before the evidence and the question.
- **Streaming (`stream_answer`):** `chat(stream=True)` yields the local model's reply as it is written (`create_chat_completion(stream=True)`), and the model lock is held for that one call only. The reply is cut into sentences: after `. ! ?` unless a citation follows, after a citation when a capital starts the next sentence, or at a line break. A boundary counts once the next character has arrived, so a citation written after the full stop stays with its sentence. Each finished sentence goes through the 5.4 number check. One that passes is sent with its citations taken out of the text (D16; a non-citation bracket such as a `[low]` lab flag stays). One that fails is dropped. If every sentence was dropped, the best-matching evidence is quoted. Template facts are sent at once, written by code, with no model call. The advice disclaimer is added by code. The whole-answer retry is gone. `generate_answer` and `answer_question` collect the same stream, with the citations alongside, for the eval.
- **API:** `POST /patients/{patient_id}/chat` returns `text/event-stream`: `sentence` events, a `notice` when a document is queued or processing, then `done` with the seconds taken, or an `error` event if the answer fails mid-stream. It returns 409 `no_documents` when no document is processed (including when every document is still queued or running), 400 for a bad id, and 422 for an empty question. `/query` was removed here, because it was built on `mode` and `selected_patients`. `/patients` and `/evidence` stay until phase 5.
- **Eval:** `eval/run_answer_eval.py` asks the one-patient questions and lists the 5 two-patient questions as skipped.
- **Checked:** suite 423 passed (the 2 `/query` tests replaced by 4 chat tests; orchestrate tests rewritten for the stream).
  - **End to end on PageIndex, HTTP, local models:** B pages 33–34 and 36 as two documents. The jobs took 87 s and 123 s, including the summary step, and `/summary` gave the §5.5 shape with 2 gaps. Chat before any upload gave 409. Three chat turns with history gave `sentence` and `done` events; the "Not documented" answers took 9–11 s. Local OCR of these handwritten pages lost "CECT" and read "Bone scan" as "Bonc Scar", so the CT and bone-scan questions were answered "Not documented".
  - **Sentence by sentence, Patient A** (in process; A's id is not a UUID). First question, cold model: first token 54.8 s, sentences released at 62.0 and 65.6 s. Follow-up "What was the dose?": first token 19.4 s, sentences at 23.7, 28.1 and 33.5 s, each released as the next began. Each passed the number check, and retrieval through the previous question found paclitaxel 250 mg on 12/5/2017.
- **Not changed yet:** the model is still loaded on the first question (phase 5 warm-up). An uncited sentence is checked against all retrieved evidence, as before. A sentence already sent cannot be withdrawn when a later one is dropped, so an answer can end shorter (measured in phase 7).

### 7.5 Phase 5 record (2026-12-04)
- **Routes (`api/main.py`):** exactly the §5 contract: `/health`, `POST` and `GET /patients/{patient_id}/documents`, `/jobs/{job_id}`, `/patients/{patient_id}/summary` and `/patients/{patient_id}/chat`. `/patients` and `/evidence/{id}` were deleted (`/query`, `/upload_report` and `/cleanup_session` went earlier), along with the CORS middleware. The new `GET /patients/{patient_id}/documents` lists each document's id, filename, pages, status and processed time. It returns an empty list when the engine holds nothing, and 400 for a bad id.
- **API key required:** startup raises without `BACKEND_API_KEY`. Every route except `/health` sits on a router whose dependency checks `X-API-Key` (`secrets.compare_digest`; 401 when it is missing or wrong). The key is read per request, and the dependency gives Swagger its **Authorize** button. `.env.example` now sets it.
- **Swagger:**
  - Pydantic response models with examples: `Health`, `Job`, `AlreadyProcessed`, `Documents`, `Summary`, `ChatRequest` and `Error`.
  - Tags Documents, Jobs, Summary, Chat and System, and an overview of the flow, authentication, ids and storage.
  - Each endpoint's description covers what it does, how, its time on CPU and its errors.
  - Chat documents its `text/event-stream` with an example stream.
- **Model warm-up:** at startup a background thread loads the model under the call lock (`core.llm_client.warm_up_local_model`), so a job or question arriving meanwhile waits instead of loading a second copy. `/health` reports `model_loaded` and `jobs_queued`.
- **Checked:** suite 440 passed (key, removed routes, no CORS, OpenAPI contract, documents list, startup without the key, warm-up started). Against a live server (PageIndex, local models, `BACKEND_API_KEY` set), every call as "Try it out" sends it:
  - `/docs` serves the Swagger UI, and `/openapi.json` lists the 5 paths and 5 tags.
  - No key or a wrong key gives 401.
  - Before any upload: documents `[]`, summary 404, chat 409 `no_documents`.
  - A bad document id gives 400, and so does a non-PDF.
  - The upload returned 202, and the job ran its 7 steps in ~2 minutes.
  - A resend gave 200 `already_processed`, and an unknown job 404.
  - The documents list, the summary and a chat with a follow-up all returned 200.
  - The warm-up loaded the model in 22 s: `/health` showed `model_loaded: false` at 3 s, then `true`.
  - The gap text now reads "1 page was hard to read; values on it may be misread" (it said "them").
- **Not changed yet:** the Docker images and deploy docs still describe the key as optional and do not set it (phase 6). The other A/B dev scripts still use `core.patients`, which the API no longer reads.

### 7.6 Phase 6 record (2026-12-04)
- **No patient data in the image:**
  - `.dockerignore` excludes `data/*` except `data/normalization/`, and the Streamlit lines are gone.
  - The Dockerfile no longer creates `data/`.
  - `scripts/check_image.py` (the build's last step) fails the build on any file under `data/` other than the normalization dictionaries. It also fails on `ALLOW_EXTERNAL_APIS` on, `openai` installed, anything but one GGUF, `eval/` or `.env`.
  - The entrypoint was unchanged: it already ran the one bundled Neo4j.
- **Build-time request:** `check_image` now also sends `GET /health` through FastAPI's `TestClient` (no lifespan, so no key and no model load). It was added because the first container run returned 500 on every request: the image resolved `fastapi>=0.111` to 0.165.1 and opentelemetry-api to 1.46.0, whose `get_logger` no longer takes FastAPI's telemetry call. The venv had 0.143.5 with 1.45.1, so the test suite never saw it. `requirements-backend.txt` now pins `fastapi==0.143.5` and `opentelemetry-api==1.45.1` and adds `httpx` for the `TestClient`.
- **`split_engines`:** each deploy folder holds the code, the models and `data/normalization` only; the engine data copying and its missing-data check were removed. There is no frontend: the empty `frontend/` folder (only `__pycache__`) was deleted.
- **Deploy docs (`deploy_docs/`):**
  - The API table and "no patient data".
  - Build and run with `-e BACKEND_API_KEY` (required; the env examples mark it).
  - Exactly one replica (min = max = 1), and ephemeral storage: after a restart the backend sends the PDFs again.
  - Memory: about 8 GB for GraphRAG, 7 GB for PageIndex.
  - Speed, and how to check a deployment with `mock_backend.py`.
- **README and PROJECT_OVERVIEW** describe the API engine: contract, structure, quickstart, configuration, images and tests.
- **`scripts/mock_backend.py` (§8.2):**
  - Cuts the documents from a PDF (default B pages 33–34 and 36, as two documents), checks the engine starts empty, uploads them and follows each job.
  - Checks a re-send gives 200 `already_processed`, saves the summary, and runs a scripted 3-question chat with history.
  - With `--restart` it restarts the container and checks documents `[]` and chat 409 `no_documents`, then re-sends, checks the summary covers both documents and asks again.
  - Timings go to a JSON file. Non-JSON error pages (a proxy while the container starts) no longer crash it.
- **Checked:**
  - Suite 443 passed.
  - Both images built (13.0 GB PageIndex, 13.8 GB GraphRAG), each printing "`<engine>` image OK: no patient data, local models only".
  - Both passed the full mock run, restart included. GraphRAG's was its first end-to-end run.

  | | PageIndex | GraphRAG |
  |---|---|---|
  | `/health` answers after start | 4 s | 14–16 s (Neo4j first) |
  | Job, 2-page document | 79 s / 91 s after restart | 103 s / 110 s |
  | Job, 1-page document | 115 s / 127 s | 139 s / 139 s |
  | of which "Updating the index" | 42–51 s | 63–72 s |
  | of which "Writing the summary" | 24–66 s | 24–63 s |
  | First sentence / full answer | 45–49 s / 47–50 s | 10–22 s / 14–22 s |
  | Container memory with the model loaded | | 5.4 GiB of 7.6 |

- **Seen, left for phase 7:**
  - On these handwritten pages the summary lines quote the OCR nearly verbatim ("Tumour fixed node -bsetdh obl que fasure likely 1bongn"). Both engines answer the diagnosis "Not documented".
  - One GraphRAG sentence lost its subject most likely because the model wrote an evidence id as the subject ("…was given. [id] mentions a planned treatment…"). The id was stripped and the two sentences ran together.
  - PageIndex is slower to the first sentence here (45 s against 10–22 s), likely because its tree navigation is a model call of its own (not timed separately).

### 7.7 Phase 7 record (2026-12-05)
**Setup.**
- Both images, local models only, on the dev machine (16 threads, Docker Desktop with 8 GB).
- Each engine started empty. `mock_backend.py` uploaded A (36 pages) and B (40 pages) through the API, each cut at report boundaries into 4 documents: A `1-8, 9-14, 15-22, 23-36`, B `1-7, 8-17, 18-27, 28-40`. Every check passed.
- The 34 single-patient questions were asked over `/chat` with `eval/run_answer_eval.py --url`. The 5 two-patient questions are not asked (§6.4).
- The API sends no citations, so cited and right-page rates do not apply. Numbers are checked against all of the patient's evidence, copied out of the container.
- Nothing was measured on Azure: there is no deployment yet.

**First run: recall fell to 0.38–0.39.**

| | PageIndex | GraphRAG |
|---|---|---|
| Recall | 0.381 | 0.390 |
| False refusals | 12 | 11 |
| Forbidden hits | 0 | 1 |
| Correct refusals | 5/5 | 4/5 |

**Cause, found by asking the same retrieved facts different ways** (`generate_answer` before phase 4 against now, then one change at a time):
- Retrieval was not the cause. It brought the right pages (A11: page 1, which says "Free fluid: No ascites."), and the OCR text was clean.
- The model replied "Not documented in the available records" over them. Neither the question's wording ("my" against "the patient's") nor streaming changed that.
- The pre-phase-4 code answered B07 correctly in its patient view and refused in its clinical view. The difference is rule 7: "The reader is clinical staff. Be concise and clinical; do not explain terms."
- Six other style rules (one of them no rule at all) and removing the "reply just 'Not documented'" sentence each fixed one of the tested questions at most.
- The history rule (8) also tipped A11 into a refusal when no history was sent.
- The upload baseline (0.59–0.62) had been measured in the patient view.

**Fix (`services/orchestrate.py`), the user's choice:**
- Rule 7 is again the plain-language style: "The reader is the patient. Use plain language and explain each medical term…".
- The task line says "the user's question".
- The history rule is added only when history is sent.
- Answers therefore address the reader as the patient ("you do not have ascites").
- Tests check the style and that the history rule is conditional.

**Re-run with the fix:**
- The images were rebuilt, and each engine's processed data was restored into a fresh container. GraphRAG's Neo4j was refilled from the saved triples with no model calls: A 136, B 104 written.
- The questions were asked again. Rescored with the engine's evidence: `answers_p7b_*_rs`.

| Through the API | PageIndex | GraphRAG | Upload baseline (in-process) |
|---|---|---|---|
| Recall | **0.659** | **0.592** | 0.594 / 0.621 |
| Forbidden hits | 1 | 0 | 5 / 3 |
| False refusals | 4 | 6 | 4 / 6 |
| Correct refusals | 5/5 | 4/5 | 5/5 / – |
| Number faithfulness | 1.00 | 0.981 | 1.00 / 0.983 |
| Answer time, mean / median | 159 / 174 s | 97 / 112 s | 156 / 73 s mean |
| First sentence, median | 167 s | 107 s | – |

- **PageIndex:**
  - False refusals: A06 (hemoglobin trend), A13 (stage; the OCR reads "T3NoMO"), B08 (echo) and B09 (counts of 9 April 2018).
  - Its one forbidden hit, B02, states the 2014 HER2-negative result and that it later turned positive; the pattern cannot see the time.
- **GraphRAG:**
  - False refusals: A13, A14, A17, B06, B09 and B10.
  - Its code-written biomarker answer lists junk entries extracted by the local model, such as "Biomarker 'Pleural Effusion'", dated 2004-06-29. The same list answers A19 (HbA1c, not documented), which is its failed refusal. It also holds the two numbers that are not on their pages (6.3 and 67).
- **Both:** a sentence whose subject was an evidence id loses it when the id is stripped ("…as stated above. provides additional details…").

**Summary eval (new: `eval/run_summary_eval.py`).**
- Each line is scored against its page in the fact sheets, and the summary as a whole against the `expect`/`forbid` patterns of the diagnosis and treatment questions.
- "Supported" is approximate: at least half the line's words are in its page's facts.
- Both engines wrote identical summaries (same OCR, same per-report calls):

| | A | B | Dev reference (cloud-built), A / B |
|---|---|---|---|
| Lines supported by their page | 37 / 63 | 64 / 84 | 35 / 41, 20 / 27 |
| Lines asserting a negated finding | 0 | 1 | 0 / 0 |
| Expected facts found | 16 / 21 | 12 / 15 | 18 / 21, 14 / 15 |
| Forbidden (e.g. Herceptin as given) | 0 | 0 | 0 / 0 |
| Gaps stated | 8 hard pages, 4 undated reports | 14 hard pages, 7 undated reports | – |

- Missed facts:
  - A: palbociclib, letrozole, EC/epirubicin, tamoxifen and T3N0M0.
  - B: PR positive, the 2-cycle count and the chest-wall nodule excision.
- Unsupported lines are mostly OCR fragments copied as written ("R Ca brast", "Plw Pailitaxel Rewineet 1 # 29-12-16") or abbreviations the fact sheet spells out ("MBC").
- The one negated finding is B page 12, an anaesthesia checklist: "Cough/Hemoptysis", which the page marks absent.

**Times, through the API (first run):**

| | PageIndex A / B | GraphRAG A / B |
|---|---|---|
| Whole record (4 documents) | 44.1 / 39.3 min | 64.9 / 55.9 min |
| Per page | 74 / 59 s | 108 / 84 s |
| OCR | 5.1 / 4.3 min | 5.2 / 5.0 min |
| Updating the index | 17.3 / 15.1 min | 38.2 / 31.0 min |
| Writing the summary | 21.0 / 19.3 min | 20.7 / 19.2 min |
| Peak container memory | 5.8 GiB | 6.2 GiB |

- The summary step is about 50 s per report on both engines.
- OCR in the container took about 7–9 s a page, against the 21–33 s noted in §2.2.
- The deploy docs' speed and memory lines now use these numbers.

**Eval tooling:**
- `run_answer_eval.py --url/--key` asks a running engine over the API, and `--rescore` keeps that mode.
- `run_summary_eval.py` is new.
- Both have tests: suite 445 passed.

### 7.8 Backend simulator with PostgreSQL (2026-12-08)

**What was added:**
- `docker/postgres-dev.yml`: PostgreSQL 17 on `127.0.0.1:5432` (user `medrag`, password `POSTGRES_PASSWORD`, default `medrag-dev`).
- `scripts/backend_sim.py` plays the mentor's backend:
  - It keeps patients, their PDFs (bytea), engine jobs, summaries and chat messages in PostgreSQL.
  - `setup` cuts A and B into documents and stores them. `--quick` uses a separate `mentor_quick` database: A pages 1, 3, 4 as three documents, and B page 36.
  - `test` sends a patient's documents together, follows the jobs, stores the summaries and chats with history taken from the database. On a 409 it re-sends the documents from PostgreSQL and asks again.
- `tests/test_backend_sim.py` checks that the demo cuts cover every page once and checks the summary shape. `psycopg[binary]` is added to `requirements.txt`.

**Engine bug found and fixed:**
- **The bug:** the job worker wrote back its own old copy of the manifest. A document uploaded while another was processing was then lost (KeyError at its job).
- **The fix:** `services/documents.py` now changes the manifest under one lock, re-reading it each time (`_set_doc`).
- **Regression test:** `test_a_document_sent_while_another_is_processing_is_kept`.
- Both images were rebuilt with the fix.

**What the test checks:**
1. Health.
2. Requests with no key or a wrong key get 401.
3. A bad id or a non-PDF gets 400, and over 50 MB gets 413.
4. An unknown job gets 404, and an empty question gets 422.
5. The engine starts empty: no documents, summary 404, chat 409.
6. During processing:
   - the summary is `processing`;
   - chat answers with a `notice`;
   - re-sending a document gets `already_processed`.
7. The summary is `ready` over the patient's own documents only.
8. Chat on A:
   - three follow-up turns with history;
   - an unanswerable question gets "Not documented";
   - an advice question gets the disclaimer.
9. No answer contains a report id or citation.
10. After a restart:
    - both patients hold nothing;
    - the backend re-sends from PostgreSQL;
    - the summary is rebuilt with the same lines.

**Results (quick set, Docker images, 54 checks each):**

| | GraphRAG | PageIndex |
|---|---|---|
| Checks | 54 ok, 0 failed | 54 ok, 0 failed |
| Whole run | 23.6 min | 17.8 min |
| Job time per one-page document | 139–254 s | 106–139 s |
| First chat sentence | 9–95 s | 40–56 s |
| Restart until healthy | 18 s | 5 s |
| Summary lines the same after recovery | 7/7 | 7/7 |
| Container memory at the end | 5.5 GiB | 4.9 GiB |

**Answer quality on the quick set:**
- With only four pages, the follow-ups are weak:
  - GraphRAG's "What treatment was given?" repeats the diagnosis.
  - PageIndex's "When was it given?" gives the PET-CT date.
- The full set (`setup` without `--quick`, 2–3 h per engine) was not run.

---

## 8. Testing without the mentor's backend (D26)

### 8.1 Test data
- `data/raw/patient_a.pdf` (36 pages) and `patient_b.pdf` (40 pages), **split into several documents per patient** with PyMuPDF (already installed). For example, cut B at report boundaries into 3–4 PDFs, to exercise multi-document upload. Each piece gets a fixed fake UUID and `document_id`.
- A 3-page cut (B pages 33, 34, 36, as in item 35) for quick smoke runs (~2 min).
- Answers are scored against the existing fact sheets and questions (`eval/facts/`, `eval/answer_questions.json`).

### 8.2 A mock of the mentor's backend
`scripts/mock_backend.py` plays the mentor's backend against a running engine:
1. Upload each document of a test patient.
2. Poll `/jobs/{id}` until done.
3. Fetch `/summary` and save it to a local JSON file standing in for PostgreSQL.
4. Run a scripted chat with follow-ups (sending `history`) and print the stream as it arrives.
5. Simulate a restart: restart the engine, see `/documents` empty and `/chat` return 409, re-send, confirm recovery.

It records the time per step, time to first sentence and total answer time.

### 8.3 Automated tests (pytest, no model, no network)
- **API contract:** ID validation, 202/200/400/409/413/404, required API key, the schemas Swagger shows.
- **Job lifecycle** with the pipeline mocked: queued → running → done or failed, idempotent re-send, sequential jobs.
- **Multi-document:** page offsets, continued report numbering, manifest contents, incremental extraction (the model is not called for known evidence IDs).
- **Patient isolation:** two patients in one Neo4j; every query returns only its own patient's facts.
- **Chat:** SSE event format, citations stripped, a sentence with an unsupported number dropped, `409` with no documents, `notice` during processing.
- **Summary:** per-report merge, sorting, caps, gaps computed by code.
- **Image check:** no patient data, one GGUF, external APIs off.

### 8.4 Measurement (both engines, local models)
- **Answer eval:** the 39 questions through the API (A and B uploaded via the mock backend). Compare with the upload baseline: recall 0.60–0.62, forbidden hits, false refusals, number faithfulness.
  - Expect small shifts from three changes: the single clinical view, history in the prompt, and dropping sentences instead of retrying.
- **Summary eval (new, small):** for each summary line, is it on a page the fact sheets support, and was a protocol drug written as given? Also count the expected diagnosis and treatment facts the summary misses.
- **Times:**
  - upload time per document and per page
  - summary build time
  - chat time to first sentence and total
  - all on the dev machine and, once deployed, on the Azure container

---

## 9. Risks and known limits

| Risk | Effect | Mitigation |
|---|---|---|
| CPU only | 1–4 min per answer; 20–60+ min per 40-page upload, more once the summary step is added | Streaming hides part of it. Pre-visit processing tolerates slow uploads. A GPU would bring both down to seconds or minutes (estimate). |
| Summary completeness | The mentor's goal is "the doctor shouldn't have to ask". Local OCR misses handwriting, and dates are right ~55% of the time on local text. | Gaps listed by code; summary eval (§8.4). Present the summary as preparation, not a replacement for asking. |
| Ephemeral storage | Every redeploy or restart loses all processed documents | Summaries live in the mentor's DB. The backend re-sends PDFs. Recovery takes as long as the original processing. |
| One replica, one model | Uploads and chat share CPUs | Per-call lock (chat never waits for a whole job). A second worker container is the next step if needed. |
| Dropping sentences instead of retrying | Answers may come out shorter | Measured by the answer eval's recall |
| Follow-up retrieval by concatenating questions | Vague follow-ups may retrieve the wrong evidence | Model rewriting as a fallback, if the eval shows misses |
| No citations in the output | The doctor can't verify a claim | Internal checks stay. Raise with the mentor if testing shows a need. |
| PageIndex latency | Its routing call reads every report summary | Later: keep the report list as a cached prompt prefix per patient, or use shorter routing summaries |

---

## 10. Still open

1. **Push vs pull for PDFs (D10).** The plan assumes the backend sends each PDF with the upload request and re-sends after a restart. Confirm with the mentor when their backend becomes available.
2. **Summary sections** beyond diagnosis, treatments and timeline (allergies, other conditions, current medications): decide after reviewing the first output.
3. **Should A and B be uploaded into each deployment** as demo patients after every deploy? The mock backend can do it.
4. **GPU or a larger CPU**, if the mentor's configuration improves (D21).

---

## Appendix: footprint per 40-page record
| Item | Size | Kept? |
|---|---|---|
| PDF | ~12 MB | No (deleted after processing) |
| Page images (250 dpi PNG) | ~72 MB | No (deleted after OCR) |
| OCR, reports, chunks, evidence, triples or tree, summary, manifest | < 1 MB | Yes |

At its peak, while one record is being processed, it needs about 85 MB. Kept data is a few MB per patient, so 8 GB is far more than testing needs.
