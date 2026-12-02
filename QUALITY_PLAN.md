# Answer-Quality Plan: getting good answers out of local OCR and a local LLM

Status: proposal, 2026-11-30. Only the data fixes in §2.1 are done; the workstreams are not started. §5 gives the order of execution. Companion to [PROJECT_OVERVIEW.md](PROJECT_OVERVIEW.md).

## 1. The problem in one paragraph

Every answer is written by the local Qwen2.5-7B on CPU, and every uploaded report is read by local OCR and indexed by that same model. Only the Patient A/B build may use Azure OCR and `gpt-5.4-mini`. A 7B model can't be made as good as the external model by better prompting. The plan therefore stops relying on it for anything code can do, and hands it a small, clean, pre-verified context. Four levers do that:

1. **Do it in code.** Wherever a deterministic parser, template or check can do the job, use it instead of the local model.
2. **Do the hard work at build time.** For Patient A/B, the reasoning-heavy work moves into the one-time external build: verification, timelines, lab series.
3. **Show the 7B less, better chosen.** Give it a short context of relevant passages, with short citation labels.
4. **Check every answer after it is written.** Citations must exist, numbers must match the cited text, and uncited claims are flagged.

None of this can be judged without an answer-level evaluation, which doesn't exist yet. That comes first (§4, WS0).

## 2. Where quality is lost today (findings, with evidence)

Ranked by estimated effect on the final answer. "Measured" means I ran it on the repo's data; the rest comes from reading the code.

### 2.1 Verification of the existing data (2026-11-30)

Everything in `data/` except the two PDFs was generated automatically, and nobody on the project has a medical background. So the generated files were checked against the page images themselves. This is a transcription-level check (does the page say this?), not a clinical review.

| # | Finding | Status |
|---|---|---|
| D1 | **The extraction gold set (`eval/gold_patient_a.json`) had errors.** Page 5 required Trastuzumab (Herceptin) as *administered*, but the page lists it only in the protocol; only Taxol 250 mg was given. Page 7 forbade "Hemoglobin" and "Platelet Count", which the image shows are true. Pages 1 and 3 omitted the impression's metastases (bone, adrenal, nodal, pleural) and the recurrence, and the scorer counts any unlisted prediction as wrong, so correct extractions lowered precision. The recorded F1 of 0.40 is therefore not trustworthy. | **Fixed:** gold v2, checked fact by fact against pages 1–8. It is anchored to page numbers (the chunk index would have broken on re-OCR) and adds "acceptable" facts, which are excluded from precision. Old `eval/results/*` files aren't comparable with v2. |
| D2 | **Abnormal flags were wrong on most real lab values.** Ranges are in thousands per µL, but reports write absolute counts ("8400") or lakhs ("5.09L" = 509,000). Measured on values from these flowsheets: a normal WBC of 8,400, normal platelets of 265,000 and a normal ANC of 5,880 were all flagged **high**, and a high platelet count of 5.09 lakh was flagged **low**. "Blood Urea" carried the BUN range (7–20), so a normal urea of 26 was flagged high. 5 of 6 test values were wrong. | **Fixed** in `compute_abnormal_flag` plus `lab_reference_ranges.json`, with a regression test. The ranges are still not sex-adjusted (both patients are female; Hb uses 12.0–17.5). |
| D3 | **Report dates and boundaries are often wrong.** The FNAC on page 4 is dated 2016-12-08 (the hospital registration date); the test was done 18 Sep 2017 and reported 25 Sep 2017. Patient A pages 22–35 are dated 2004, a year mentioned in the history, though the visit is 8 Dec 2016. Patient B pages 23–40 (18 pages) were merged into one "flowsheet". Several reports have no date or the wrong type. The full page-by-page reading (0.0) found more: Patient A pages 13–14 (two ultrasounds) typed "lab report" and undated; Patient B page 6 (a bone scan) typed "PET-CT", page 14 (pre-anaesthetic lab values) typed "MRI", page 18 (an ultrasound) typed "flowsheet", pages 8 and 21 (pathology) undated. Dates drive timelines and trends, so these errors reach answers directly. The fact sheets in `eval/facts/` hold the correct type and date for every page, so 2.4 can be measured exactly. | Open: WS2.4 |
| D4 | **The generated text contains unredacted personal details.** Names are blacked out on the page images, but the local OCR text of Patient A page 36 contains the patient's full name, a relative's name, a phone number, a home address and the hospital ID. The PDFs' hidden scanner-OCR text layer also keeps a name that is blacked out on the page image (page 1). All of this flows into the evidence store, the indexes, the Docker image, the evidence viewer and the answers. | Decided: treat as de-identified. 7.4 done; 7.2 and 7.3 open (WS7) |
| D5 | Flowsheet pages carry several dated columns (e.g. 3/12/16 to 17/4/17), but each page gets one report date. | Open: covered by WS2.1 (row chunks carry the column date) |

### Local OCR (all uploads)

| # | Finding | Evidence |
|---|---|---|
| O1 | **The local OCR detector shrinks each page to 960 px before finding text.** A 250-dpi page is about 2,067 × 2,923 px, so detection runs at roughly one-third scale and small print disappears. **Measured** on Patient A page 1: the whole "Patient Name" line and the "3" in "56 Years and 3 Months" are missing from the local OCR output. | `det_limit_side_len=960`, `det_limit_type='max'` in magic-pdf's `pytorchocr_utility.py:33-34`; the engine is built with no override at [pipeline/ocr.py:149](pipeline/ocr.py#L149) |
| O2 | **The OCR output is a bag of fragments, not lines or rows.** Each detected box becomes its own line, joined in detection order. Sentences break into words ("RADIOLOGY / UNIT / Dr. B. / R. / Ambedkar"), and a lab row's test, value and range become separate lines with no tie between them. This is the root of the "lab trends have no data" problem (overview §8 item 1) for uploads. | [pipeline/ocr.py:222](pipeline/ocr.py#L222); **measured** on Patient A pages 1 and 20 |
| O3 | **Born-digital PDFs are OCR'd anyway.** Many uploaded lab reports are digital and already carry exact text. PyMuPDF is used only when the OCR engine can't be imported. **Measured:** the two dataset PDFs are scans whose text layer is a scanner's hidden OCR (render mode 3, poor quality: "CIICT olChest"), so they must not use it, but a real digital upload should. | [pipeline/ocr.py:158-159](pipeline/ocr.py#L158) |
| O4 | **Both language models run on every page.** The Hindi (Devanagari) pass runs even on all-English pages, which doubles OCR time. | [pipeline/ocr.py:201-207](pipeline/ocr.py#L201) |
| O5 | **Uploads are never flagged as handwritten or low quality**, so nothing tells the answer that a page was hard to read. | [pipeline/ocr.py:227](pipeline/ocr.py#L227) |

### What the answer model sees

| # | Finding | Evidence |
|---|---|---|
| A1 | **Each piece of evidence is cut to its first 1,000 characters.** **Measured:** this drops 26% of Patient A's page text and 11% of Patient B's (12 and 11 pages are longer). PageIndex passes whole pages, so the cut often removes the lines that answer the question. Azure's markdown tables will make pages longer still. | [services/orchestrate.py:135](services/orchestrate.py#L135) |
| A2 | **The evidence block is up to 15,000 characters (~4k tokens).** On CPU, reading the prompt is the slow part of each answer. A 7B model also uses long contexts poorly and misses facts in the middle. | [services/orchestrate.py:98](services/orchestrate.py#L98) |
| A3 | **The model must copy long citation IDs** (`patient_a__report_0001__page_1__chunk_0`) character-perfectly. A repeat penalty of 1.1 is applied to every reply, answers included. It penalises tokens seen recently, exactly what a repeated ID prefix or a number that appears twice ("1.10" in a value and its range) is made of. | [core/llm_client.py:222](core/llm_client.py#L222) |
| A4 | **The citation check checks nothing.** `extract_and_filter_citations` collects the valid IDs but returns the text unchanged. Invalid citations stay in the answer, uncited sentences pass, and a wrong number with a valid citation passes. | [services/orchestrate.py:41-75](services/orchestrate.py#L41) |
| A5 | **Graph facts arrive as bare one-liners** ("Diagnosis 'X' documented in CECT (2018-03-20)"), without the source sentence. The model can't explain them, and nothing can check a number against its source. | e.g. [graph_backend/retrieve.py:113-157](graph_backend/retrieve.py#L113) |
| A6 | **Uncovered graph questions go to the local model writing Cypher**, which a 7B does unreliably. On failure the result is an empty fact list, so the answer is "Not documented" even when the text holds the answer. There is no text-search fallback. | [graph_backend/retrieve.py:830-911](graph_backend/retrieve.py#L830) |
| A7 | **The routing calls parse free text.** Picking report nodes and classifying intent both ask the 7B for a free-form answer and parse it, though the code already has a schema mechanism that could restrict each answer to the valid IDs or intent names. | [pageindex_backend/retrieve.py:591](pageindex_backend/retrieve.py#L591), [graph_backend/retrieve.py:785](graph_backend/retrieve.py#L785) |

### How the answer is written

| # | Finding | Evidence |
|---|---|---|
| G1 | **Style is chosen by a number-word check, not by the view.** Hospital staff asking a non-numeric question get the patient-friendly "reassuring" style; patients asking about values get terse output. | [services/orchestrate.py:185-204](services/orchestrate.py#L185) |
| G2 | **"If the facts are insufficient to *fully* answer, say Not documented"** pushes a small model to all-or-nothing answers: it either refuses a question it could half-answer or pads it. | [services/orchestrate.py:211](services/orchestrate.py#L211) |
| G3 | **The disclaimer depends on the model choosing to add it.** | [services/orchestrate.py:214-216](services/orchestrate.py#L214) |
| G4 | **Structured answers are re-written by the LLM.** Cycle counts, biomarker values and lab values are already computed exactly, then the 7B paraphrases them and can drop or alter one. | [services/orchestrate.py:187-192](services/orchestrate.py#L187) |

### Upload-sandbox indexing (local LLM)

| # | Finding | Evidence |
|---|---|---|
| B1 | **Every fact in an upload comes from the 7B extractor** (F1 0.40, valid JSON on 75% of chunks, 60–70 s per chunk). The normalizer already finds lab tests, biomarkers, staging and drugs by dictionary and regex, but that output is only shown to the model as hints and never written to the graph. | [graph_backend/build.py:534-566](graph_backend/build.py#L534); **measured** on Patient A's chunks: 40 LabTest, 10 Biomarker, 14 Medication, 2 Staging mentions |

### Runtime

| # | Finding | Evidence |
|---|---|---|
| R1 | **The thread count is wrong inside Azure Container Apps.** It is computed from `os.cpu_count()`, which in a container reports the host's cores, not the container's vCPU limit. The model can then run far more threads than it has CPUs, which slows it badly. | [core/llm_client.py:92](core/llm_client.py#L92) |

## 3. Principles

- **Production is local-only.** The submitted Docker images run only the local OCR and the local Qwen model. `gpt-5.4-mini` and Azure Document Intelligence are build tools: they produce the ground truth and the stored data for the two persistent PDFs, before the image is built, and are never called from a container.
- **Temporary sessions are built locally, always.** An upload's OCR, report split, evidence, sandbox graph (Neo4j 7688) and PageIndex tree are built with the local OCR and Qwen only. This holds on the dev machine too, where the external switch is on. Upload quality is therefore measured with local components only (WS8, 0.4).
- **Code beats the 7B wherever it can do the job:** parsing lab rows, biomarkers, staging, counting cycles, ordering by date, adding the disclaimer, checking citations.
- **Build-time beats query-time.** Patient A/B may use `gpt-5.4-mini` while building, so anything that needs judgement and doesn't depend on the question is precomputed then, verified, and stored with citations.
- **Show less, choose it better.** The answer model gets the relevant passages, not the first 1,000 characters of each page.
- **Constrain, then verify.** The code already has a way to force the local model's reply into a fixed schema (used today for extraction). Extend it to routing, then check the finished answer in code.
- **Measure each change** against the answer eval and keep only what improves it. The overview's measured dead ends (§6) stay dead.

## 4. Workstreams

Size: **S** ≤ half a day, **M** 1–2 days, **L** 3+ days. Every item lists how it is measured.

### WS0. Measurement first (prerequisite)

| Item | What | Size |
|---|---|---|
| 0.0 Patient fact sheets | The ground truth for everything below. A per-page fact sheet for both patients (76 pages): report type, the report's true date, diagnoses, procedures, drugs with doses, biomarkers, staging, lab values with their column dates, and negated findings. It is transcribed from the **page images**, not from OCR text, so it doesn't depend on any OCR engine, and is stored in `eval/` as page-anchored JSON. Like gold v2 (§2.1, D1), it is a transcription check, not a clinical review. | M |
| 0.1 Answer eval | `eval/run_answer_eval.py`: about 30 questions covering UC-1 to UC-6 from `tests/manual_checklist.md`, across both patients and both views, including about 6 questions the records can't answer. Expected and forbidden facts come from the fact sheets (0.0). It scores fact recall, forbidden-fact hits, valid-citation rate, number faithfulness, correct refusals and latency, and runs offline on the local model. | M |
| 0.2 Independent cross-check | After the Azure OCR run, `gpt-5.4-mini` extracts the same fact sheets from the Azure text. Every disagreement with 0.0 is settled by looking at the page image again. Two independent readings plus the image replace the human medical review the project doesn't have. | S (+~$0.05) |
| 0.3 OCR reference | After the Azure OCR run, Azure's text for the 76 pages serves as the reference for the local OCR. Word recall and character error rate of local vs Azure give a free yardstick for every WS1 change. | S |
| 0.4 Shadow upload | Run `patient_a.pdf` through the upload path (local OCR + local 7B) as if a user uploaded it, and score it with 0.1. This measures exactly the local-versus-external gap uploads suffer. It is slow (about 40 min CPU) but free. | S |

### WS1. Local OCR (uploads)

| Item | What | Why | Measure | Size |
|---|---|---|---|---|
| 1.1 Detector resolution | Pass `det_limit_side_len` (try 1,600 / 2,048 / 2,560) when building `PytorchPaddleOCR`; its constructor already accepts it. | O1 | word recall vs Azure (0.3); seconds per page | S |
| 1.2 Rebuild lines and rows from box positions | Group boxes whose vertical ranges overlap into one line and sort them left to right. Join them with a space, or with ` \| ` across wide gaps, so a lab row becomes `SERUM CREATININE \| 1.10 \| mg/dl \| 0.6-1.20`, the same shape as Azure's table rows. Plain geometry, no model. | O2; it also unlocks 2.1 for uploads | row-level lab facts recovered on the shadow upload | M |
| 1.3 Digital text first | If a page has visible text (not render mode 3) and no full-page scan image, take PyMuPDF's text (with `find_tables()` for rows) and skip OCR. | O3: exact text, much faster | a digital lab report: chars and time vs OCR | S |
| 1.4 Run the Hindi pass only when needed | Run the Devanagari pass only when the English pass shows a weak or Devanagari signal. | O4: about half the OCR time on English pages | time; no loss on the Hindi test pages | S |
| 1.5 Flag low-quality pages | Mark a page "low legibility" when OCR confidence is low or many boxes score low. It carries a lower confidence badge, and the answer is told to treat its values cautiously. This is not handwriting detection, but it is an honest proxy for the sandbox (NFR-1). | O5 | confidence on known-bad pages | S |
| 1.6 Image clean-up (try later) | Deskew and contrast-normalise phone photos before OCR. | Real uploads are often photos; the dataset isn't | only with a photo test set | M |

### WS2. Structure and deterministic facts (both paths)

| Item | What | Why | Measure | Size |
|---|---|---|---|---|
| 2.1 Row-level lab chunks | Planned item 7 of the overview. Rows come from Azure tables (persistent) or from 1.2 (uploads). Each lab row becomes its own dated chunk and evidence record. | UC-1 lab trends need dated series; today there are none | dated lab series per patient (today 0 multi-date series) | M |
| 2.2 Deterministic lab parser | From a row: test name (via `lab_reference_ranges.json` and `resolve_lab_test_name`), value, unit, reference range, abnormal flag (`compute_abnormal_flag` already exists), date. Write `LabResult` facts with no LLM. Rows the parser can't parse go to the LLM. | B1: labs are most report content; code is exact | lab-fact precision and recall on the gold set; extraction calls saved | M |
| 2.3 Deterministic biomarkers and staging | Where the normalizer already parses a value (ER/PR/HER2/Ki-67, TNM), write the fact directly. The LLM then extracts diagnoses, procedures and medications only. | B1 | biomarker/staging errors (the HER2-polarity bug class, overview §6.10) | S |
| 2.4 Report dates, types and boundaries | Rules for all patients: prefer labelled document dates ("Reporting Date", "Date of Examination", "Sample Collection Date", "Report Date") over "Reg Date"; ignore dates inside history sentences ("diagnosed ... in 2004"); start a new report at a new letterhead or form title. Persistent patients additionally get one `gpt-5.4-mini` call per page for document type, date and "continues previous page?". Code accepts a model date only if that date appears on the page. | D3 | report type and date accuracy against the fact sheets (0.0) | M |
| 2.5 Lab ranges printed on the report | When a lab row carries its own reference range (e.g. "0.6-1.20"), use it for the abnormal flag, with the dictionary as fallback (D2). | D2 | flag accuracy against the fact sheets | S |

**Cost note:** 2.1 raises the number of chunks, so the paid rebuild costs more. 2.2 and 2.3 lower it again, because parsed rows need no LLM call. The paid rebuild should therefore run **after** WS2.

### WS3. Persistent build: use the external model where it pays (Patient A/B only)

| Item | What | Why | Cost | Size |
|---|---|---|---|---|
| 3.1 Verification pass | After extraction, a second `gpt-5.4-mini` call per chunk checks each fact against its chunk: supported, negated, value and date correct. Facts that fail are dropped or fixed. | The earlier Gemini graph extracted "Ascites" from "No ascites"; gpt-5.4-mini is unevaluated | about +$0.20–0.30 (roughly doubles the extraction calls; estimate) | M |
| 3.2 Build-time summaries with citations | Once per patient, generate a dated **clinical timeline**, a **treatment history** (regimens, cycles, surgeries), a **diagnosis, staging and biomarker snapshot**, and **lab series tables**. Every line carries the evidence ID it came from, and a code validator rejects any line whose ID doesn't exist or whose numbers aren't in that evidence. They are stored in `data/graph/` and `data/pageindex/` and shipped in the image. At query time the 7B reads a verified summary instead of reasoning over 36 pages. | Moves UC-1/2/3/5 reasoning to the strong model, within requirement 2 | about $0.05–0.15 (estimate) | M |
| 3.3 Score gpt-5.4-mini on the gold set | Run `eval/run_extraction_eval.py` with the external model on the existing gold chunks. | Overview §8 item 2: never measured | about $0.02 | S |
| 3.4 Reasoning effort for extraction | Extraction runs with reasoning effort `none`. Try `low` on the gold set (3.3) and keep it only if F1 improves. | One-time build, small spend | small | S |

### WS4. Retrieval: what reaches the answer model

| Item | What | Why | Measure | Size |
|---|---|---|---|---|
| 4.1 Choose relevant passages within a page | Replace the 1,000-character head cut with scored lines: question terms, expanded by the existing `_LAY_TO_CLINICAL`, plus table header lines and the page's date, up to a per-fact budget. | A1 | answer-eval fact recall | S |
| 4.2 Keyword search over the evidence (BM25) | A small in-memory BM25 index over each patient's evidence. Pure Python, under 100 lines, no embeddings and no new model. Used (a) as the graph engine's fallback in place of local Cypher writing and (b) to add up to three source passages to graph answers. | A6, A5 | the "Not documented while the text has it" rate | M |
| 4.3 Attach source text to graph facts | Each graph fact carries the matching line from its evidence record, so the answer can explain it and 5.4 can check its numbers. | A5 | number faithfulness | S |
| 4.4 Constrain routing replies | Node selection restricted to the valid node IDs; intent classification restricted to a list of the valid intents, unioned with the keyword rules. | A7 | routing accuracy on the eval | S |
| 4.5 Rank and cap the evidence | Order evidence by relevance (dates kept for trend questions) and cap the block at about 6,000 characters. | A2: faster prompt reading, fewer facts lost in the middle | latency and fact recall together | S |
| 4.6 Retire local Cypher writing | Once 4.2 is in, remove `open_ended_query` from the default path, keeping it behind a flag if wanted. Model-written Cypher is the least reliable path and a security surface. | A6 | no recall loss on the eval | S |

### WS5. Writing and checking the answer

| Item | What | Why | Measure | Size |
|---|---|---|---|---|
| 5.1 Short citation labels | Label evidence `[E1]…[En]` in the prompt and map them back to real IDs in code. | A3 | valid-citation rate | S |
| 5.2 No repeat penalty for answers | Repeat penalty 1.0 for answering and routing; keep 1.1 for extraction, where it was added against loops. | A3 | valid-citation rate, number faithfulness | S |
| 5.3 Templates first for structured questions | For cycle status, biomarkers, staging, specific lab values and lab trends, the answer's facts come from a code-built template (table or sentences), with citations attached in code. The 7B adds only a one- or two-sentence plain-language explanation, or nothing in the staff view. | G4: removes the paraphrase errors | number faithfulness should reach 100% on these | M |
| 5.4 Check every answer in code | (a) Remove unknown citation markers. (b) Mark sentences without a valid citation. (c) Every number and date in a sentence must appear in its cited evidence; if not, retry once with the error pointed out, then fall back to the template or quoted evidence. (d) Add the disclaimer in code (G3). | A4: the core safety net for a 7B | forbidden-fact hits, number faithfulness | M |
| 5.5 Style by view | Patient view: plain language, jargon explained. Staff view: concise and clinical. Numbers are exact in both. | G1 | review of sample answers | S |
| 5.6 Partial answers | "Answer what is documented, then list what is not documented", replacing the all-or-nothing rule. | G2 | correct-refusal rate without lower recall | S |
| 5.7 Experiment: answer as checked claims | The reply is forced into JSON `claims[{text, cites[]}]`, with cites restricted to the valid labels, then rendered in code. This guarantees every claim is cited. Prose may get stiffer and output slower, so keep it only if the eval says so. | A3, A4 | full eval | M |

### WS6. Runtime and model

| Item | What | Size |
|---|---|---|
| 6.1 Threads | Set `LOCAL_LLM_N_THREADS` to the container's vCPU count in the Azure settings (R1). Better, read the container's real CPU limit, with a fallback. | S |
| 6.2 Prompt-prefix caching | Enable llama.cpp's prompt cache so the fixed system prompt isn't re-read on every call. | S |
| 6.3 Model candidates, measured only | Try Qwen2.5-7B at Q5_K_M (~5.4 GB) and Q6_K (~6.3 GB), and one newer 7–8B instruct model in non-thinking mode, on the answer eval. A candidate must fit in 8 GB next to two Neo4j instances. Switch only on an eval win. | M |

### WS7. Privacy (from §2.1, D4)

| Item | What | Size |
|---|---|---|
| 7.1 Decide | **Decided 2026-11-30: the dataset is treated as de-identified.** No identifier may reach the evidence store, the indexes, the Docker image, the evidence viewer or an answer. | done |
| 7.2 Scrub the text | After OCR, before splitting, replace values of labelled identity fields ("Patient Name", "W/O", "F/H Name", "Phone", "Address", "UHID", "IRCH No", "Hosp. Reg. No.") with `[REDACTED]`. Also replace any occurrence of a name found that way elsewhere in the same document. Runs for both persistent data and uploads. A test asserts that no known identifier survives in `data/evidence`. | S |
| 7.3 Redact the images | The source redaction is incomplete on the images too: identifiers are visible on Patient A pages 9 (handwritten name, address), 11–12 (relative's name), 36 (printed hospital label: name, phone, address, IDs) and Patient B pages 1 (printed footer: name, date of birth), 35 and 37 (handwritten name, hospital numbers). Azure's word positions show where printed and handwritten values sit, so black them out in `data/pages` (the evidence viewer shows these images), then check those pages by eye. | S |
| 7.4 Keep the PDFs out of the image | **Done:** `data/raw/` and `data/eval_snapshot/` are in `.dockerignore`. Runtime doesn't need them (patients are also discovered from `data/evidence/`; uploads write into the `data/raw/` the Dockerfile creates), and the PDFs carry the hidden text layer with names. | done |

### WS8. Production is local-only (audit 2026-11-30)

**Already true:**
- Query answering always runs on the local model; no answer or retrieval path calls an external model.
- Uploads are temp patients, and their OCR, extraction and PageIndex summaries are local even when keys are set (`ocr_engine_for` is tested for this).
- Startup makes no model calls: Neo4j is refilled from the cached triples in `data/graph/`, and the trees are read from files.
- The image sets `LLM_PROVIDER=local`, excludes `.env`, and the docs say to give the containers no `LLM_API_KEY` or `AZURE_OCR_*`.

**Gaps:**
- **G1:** "local-only" holds by convention, not in code. Persistent patients go to the cloud whenever keys exist (`graph_backend/build.py:577`, `pageindex_backend/build.py:47`, `pipeline/ocr.py:358`). No endpoint rebuilds persistent data today, but nothing stops a future one. A persistent build without keys also fails late, deep in a chunk loop.
- **G2:** `COPY models/` would ship the three Stage 3 candidate models (16.7 GB).
- **G3:** the `openai` client is installed in the image, though nothing at runtime uses it.
- **G4:** `eval/` (fact sheets and gold sets transcribed from the records) and the persistent `data/ocr/patient_*` (raw Azure text) are copied into the image. Runtime reads neither: patients are found from `data/evidence/`, and `data/ocr/` is used only for temp sessions.
- **G5:** no test proves that the production configuration makes zero external calls.

| Item | Change | Size |
|---|---|---|
| 8.1 External-API switch | Add `ALLOW_EXTERNAL_APIS`, default off. Off: `chat()` refuses every external route, `ocr_engine_for` never picks Azure, and a persistent graph/PageIndex build stops at the start with a clear error instead of quietly using the local model. The dev `.env` turns it on for build scripts and `eval --cloud`; the Dockerfile sets it off. A temp patient stays local whatever the switch says: one check in `chat()` forces `use_external=False` for temp patients, so a missed call site cannot leak an upload. Closes G1. | S |
| 8.2 Build-only dependencies | Move `openai` to a new `requirements-build.txt`; the image installs only `requirements-backend.txt`. It is already imported lazily. Closes G3. | S |
| 8.3 Image contents | `.dockerignore`: `models/*.gguf` except `Qwen2.5-7B-Instruct-Q4_K_M.gguf`; `eval/`; `data/ocr/patient_*`. Closes G2 and G4. | S |
| 8.4 Production test | With keys set and the switch off: `chat(use_external=True)` raises; Azure is never chosen; one query and one upload run end to end with the external client patched to fail. Then the same upload with the switch **on**: the temp session's OCR, evidence, graph triples and PageIndex tree still make no external call. Closes G5. | S |
| 8.6 Upload quality, measured locally | Move the PageIndex half of **0.4** (shadow upload) forward to stage 5. Upload the two persistent PDFs as temp sessions, build them locally, and run the answer eval against the temp patients. That is the production number for uploads. The graph half still needs Docker Desktop for the sandbox Neo4j. Also time the build: local extraction runs ~69 s per chunk, so a 40-page upload could take most of an hour on CPU. The upload latency budget is set from this measurement. | M |
| 8.5 Plan labels | Done in §5 as [build] / [runtime] / [both]; §6 has the upload targets. Mark each item build-time or runtime. Build-time only: Azure OCR, 0.2, 0.3, the 2.4 page call, 3.1, 3.2, persistent extraction. Runtime work for uploads (1.x, 2.1–2.3, 2.5, 5.x) is judged on local-only numbers. Qwen's extraction F1 (0.44) is the upload figure; `gpt-5.4-mini`'s (0.65) applies only to the two persistent PDFs. | S |

Phase 2 adds a pre-build check that `data/graph/`, the PageIndex trees and the evidence exist for both persistent patients, so an image is never built with an empty graph.

## 5. Order of execution

Each stage depends on the ones before it. Within a stage, run the items in the order listed: each one is measured on the eval before the next goes in, so every change's effect is visible. Paid steps are marked.

**Three constraints set this order:**
- **No graph yet.** There is no persistent graph, so the graph engine can't be measured until stage 6. Earlier stages measure on PageIndex only (its trees are the old Gemini-built ones).
- **Ground truth first.** Expected answers must exist before any tuning. Nobody on the project can review medical content, so they come from the page images (0.0) and are later cross-checked by an independent model (0.2).
- **One paid rebuild.** It runs once, after every change that alters OCR text, report splitting, chunking or extraction. Otherwise it has to be paid again.

### Stage 1: ground truth and baseline (free)
1. ~~Gold set v2, abnormal-flag fix, eval snapshot~~ (done, §2.1 D1–D2). The old MinerU chunks are saved in `data/eval_snapshot/` (gitignored), so the old-OCR results stay reproducible.
2. ~~**0.0** Patient fact sheets for all 76 pages, from the images~~ (done: `eval/facts/patient_a.json`, `eval/facts/patient_b.json`).
3. ~~**0.1** Answer eval, built on the fact sheets~~ (done: `eval/answer_questions.json`, 39 questions incl. 6 unanswerable; `eval/run_answer_eval.py`).
4. ~~Baseline: answer eval on PageIndex, and the extraction eval with Qwen on gold v2~~ (done 2026-11-30; numbers in the Stage 2 table below). Extraction, Qwen2.5-7B on the old MinerU chunks vs gold v2: recall 0.38, precision 0.52, F1 0.44, valid JSON 75%, ~69 s per chunk.
5. ~~**7.1** Privacy decision~~ (done: treat as de-identified; 7.2 and 7.3 run in stages 5 and 6).

### Stage 2: answer quick wins (free; measured one at a time against stage 1)
6. **5.2** Repeat penalty 1.0 for answers: one line, measured alone.
7. **5.1** Short `[E1]` citation labels; 5.4's checker reads them.
8. **4.2** BM25 keyword search: the one relevance scorer that 4.1 and 4.5 both reuse.
9. **4.1** Choose passages within a page, and **4.5** rank and cap the evidence.
10. **4.3** Attach source text to graph facts, so 5.4's number check has text to check against.
11. **5.4** Check every answer in code; 3.2's validator reuses it.
12. **5.5** Style by view and **5.6** partial answers. Prompt-only, so they come after the checks, which catch their regressions.
13. **5.3, first part:** templates for biomarkers, staging and cycle counts. Lab templates need dated rows (stage 5).
14. **4.4** Constrain routing replies to the valid IDs and intent names.
15. **6.1** Thread count, so latency numbers mean something.

**Stage 2 done (2026-11-30), items 6–15 together.** One item at a time would have taken 10+ hours of CPU eval, so all ten went in and were measured as one run, with the regressions traced and fixed. PageIndex, 39 questions, Qwen2.5-7B Q4 on CPU:

| Metric | Baseline | Stage 2 |
|---|---|---|
| Fact recall | 0.57 | 0.565 |
| Wrong facts asserted | 4 | 3 |
| Correct "not documented" | 5/5 | 4/5 |
| Wrong "not documented" | 7 | 6 |
| Answers with a citation | 100% | 100% |
| Citation on a page holding the answer | 76.5% | 79.4% |
| Invented citation ids | 1 | 0 |
| Numbers found in the cited evidence | 72.1% | 77.9% |
| Seconds per answer, mean | 148 | 122 |

Fixed during measurement: citation brackets with 14+ ids exceeded a 400-character pattern limit, so their digits were read as numbers and the checker deleted the cited sentences. Removing the limit fixed it, and the checker now falls back to quoting the records when no cited sentence is left. That fallback quotes only passages that share a word with the question.

Still open:
- **B13:** a PET-CT question is answered from the bone scan, whose page header names the "Nuclear Medicine and PET CT" department. A prompt rule did not stop it. It needs report types taken from the scan title (2.4).
- **B07:** stress changes on the bone scan are read as metastasis.
- **A04:** Herceptin is said to be given because the day-care protocol lists it; only Taxol is recorded as given.
- **G01/G02:** the template answers carry the wrong 2004 biomarker dates (D3, fixed by 2.4). The scorer flags their numbers because it checks the page text, not the stored facts.

Graph-engine changes (4.2 fallback, 4.3, 4.4) are covered by unit tests only, until stage 6.

### Stage 3: choose the local model (free)
16. ~~**6.3** Try the model candidates on the answer eval now: prompt tuning is model-specific, so a later switch would waste stages 2 and 5. Keep Qwen2.5-7B Q4 unless a candidate wins and fits in 8 GB.~~ (done 2026-11-30: **keep Qwen2.5-7B Q4_K_M**)

| Metric | Q4_K_M (current) | Q5_K_M | Q6_K | Qwen3-8B Q4_K_M |
|---|---|---|---|---|
| File size | 4.7 GB | 5.4 GB | 6.3 GB | 5.0 GB |
| Fact recall | 0.565 | 0.564 | 0.559 | stopped at 13/39 |
| Wrong facts asserted | 3 | 3 | 2 | 2 on A04 alone |
| Correct "not documented" | 4/5 | 4/5 | 4/5 | |
| Wrong "not documented" | 6 | 4 | 6 | |
| Citation on the right page | 79.4% | 82.4% | 82.4% | |
| Numbers found in the cited evidence | 77.9% | 78.1% | 79.0% | |
| Seconds per answer, mean | 122 | 136 | 134 | ~1,200 per model-written answer |
| Peak memory (Windows working set) | not measured | 6.2 GB | 6.9 GB | ~9 GB |

The three Qwen2.5 runs differ on only three questions:
- Q5 avoided the false refusal on A06 and B03.
- Q6 avoided B13's wrong claim but still did not refuse.

That is within run-to-run noise, so there is no eval win. Q5 and Q6 are also ~10% slower and leave too little of the 8 GB for two Neo4j instances. Qwen3-8B ran to the 4,096-token limit on every model-written answer (~20 min each) even with `/no_think`, and was stopped. The run with its recommended sampling (temperature 0.7, presence penalty) was not tried, because the eval assumes deterministic answers.

### Stage 4: decide the extraction setting, then Azure OCR (paid, ~$0.80)
17. ~~**3.3** Score `gpt-5.4-mini` on gold v2, using the saved old chunks so the run is comparable with Qwen (~$0.02).~~ (done 2026-11-30)
18. ~~**3.4** Reasoning effort `none` vs `low`, on the same chunks (~$0.02).~~ (done: **keep `none`**)

    | Gold v2, 8 chunks, old MinerU text | Qwen2.5-7B Q4 | gpt-5.4-mini, effort none | gpt-5.4-mini, effort low |
    |---|---|---|---|
    | Recall | 0.38 | 0.71 | 0.74 |
    | Precision | 0.52 | 0.60 | 0.66 |
    | F1 | 0.44 | 0.65 | 0.69 |
    | Relation accuracy | 0.92 | 1.00 | 0.96 |
    | Forbidden facts asserted | 1 | 0 | 1 (a lab value used as a test name) |
    | Seconds per chunk | 69 | 4.2 | 6.0 |

    `low` finds one more of the 34 gold facts, which is within noise. It is 40% slower and pays for reasoning tokens. `EXTERNAL_LLM_REASONING_EFFORT` now selects the effort; the default stays `none`.

    **Found and fixed on the way:** the Azure call never sent the extraction JSON schema. `gpt-5.4-mini` then nested its objects (`{"label", "name"}`) and the validator dropped every fact. The first run scored recall 0.0, and a persistent graph rebuild would have produced an empty graph. The schema now goes to the Responses API as `text.format` (non-strict).
19. ~~Azure OCR of the 76 pages: `run_pipeline_phase1.py` (~$0.76)~~ (done 2026-11-30: all 76 pages on `azure-layout`, 19 + 16 reports detected). The new text moved some report boundaries: 17 of 76 evidence ids changed (13 for A, 4 for B), so the old PageIndex trees cite ids that no longer exist until the stage 6 rebuild. The pre-Azure `data/ocr`, `reports`, `evidence` and `pageindex` are kept in `data/eval_snapshot/pre_azure/`.
19a. ~~**WS8** (8.1–8.5): make "production is local-only, uploads always local" a tested guarantee~~ (done).
    - `core/external.py` holds the `ALLOW_EXTERNAL_APIS` switch, `local_only()` and `require_build_access()`.
    - `ingest_user_report` runs inside `local_only()`.
    - The Dockerfile sets the switch off, `openai` moved to `requirements-build.txt`, and `.dockerignore` drops the extra models, `eval/` and the persistent raw OCR.
    - `tests/test_local_only.py` covers it, and the suite passes with the switch on and off (`conftest` pins it off; routing tests opt in).

    8.6 runs in stage 5, once local OCR and the lab parser exist to measure.
20. ~~**0.2** Cross-check the fact sheets against `gpt-5.4-mini`'s reading of the Azure text, settling disagreements on the image (~$0.05).~~ (done 2026-11-30; `eval/crosscheck_facts.py`, readings and disagreements in the gitignored `data/eval_runs/`)
    - **The comparison:** 76 hard disagreements (dates, lab values, biomarkers, drug given, diagnosis status), plus 241 conditions only GPT listed. All 76 were settled on the page image or the Azure text.
    - **The sheets were right on every one.** GPT's errors:
      - It read handwritten dates month-first (2/1/17 is 2 January), or took a page's later entry as its date.
      - It shifted lab columns.
      - It read "planned" where the page records a drug as received.
      - It read printed checklist labels as symptoms, where each was marked ⊝.
      - It turned "likely metastatic" into "present".
    - **Corrections:**
      - A29 ER is now "8/8 or 5/8". The handwritten digit is ambiguous; the printed report for the same specimen (page 8) says 8/8, and ER is positive either way.
      - B32's year is noted as ambiguous (2018 by context).
      - B30 and B38 gained the negated skeletal metastasis that both pages state ("No e/o skeletal mets", bone scan 31/1/18).
      - Those two pages joined B07's source pages.
    - **The 241 GPT-only conditions** were scanned for metastasis, recurrence, cancer, effusion, thrombus and nodes. They are the sheets' grouped findings split apart, apart from the two negations above.

**Where each item runs (WS8).**
- **[build]** runs on the build machine with `ALLOW_EXTERNAL_APIS=true`, for the two persistent patients only, and may use `gpt-5.4-mini` and Azure.
- **[runtime]** runs in the image and in every upload session, on the local OCR and Qwen only. A runtime item is judged on local-only numbers.
- **[both]** is code with no model call, so it serves both paths.

### Stage 5: structure and local OCR (free, except 2.4's page calls)
21. ~~**0.3** [build] Azure text becomes the reference for scoring local OCR.~~ (done 2026-12-01: `eval/run_ocr_eval.py`; `--run --tag X` OCRs the pages afresh with local MinerU into the gitignored `data/eval_runs/ocr_local/X/`)
    - It scores bags of tokens: word recall and precision, and number recall (lab values and dates).
    - Character error rate was left out: the two engines order a page's lines differently, and that alone would dominate it.

    | Saved MinerU text vs Azure | Word recall | Word precision | Number recall |
    |---|---|---|---|
    | All 76 pages | 0.73 | 0.82 | 0.65 |
    | Printed | 0.85 | 0.92 | 0.76 |
    | Handwritten | 0.37 | 0.48 | 0.48 |
    | Patient A / B | 0.76 / 0.69 | 0.84 / 0.81 | 0.71 / 0.60 |

    Worst pages: B40 (MinerU read nothing), B37, B36, A32, A27, B33, A33 and B26, all handwritten. This is the yardstick for items 25–26.
22. ~~**7.2** [both] Text scrub: everything downstream reads scrubbed text, on the persistent data and on uploads.~~ (done: `pipeline/scrub.py`, run at the end of `ocr_all_pages`, so `data/ocr` and everything after it hold only scrubbed text)
    - **Rules:**
      - A labelled field's value on the same line is redacted; an age/sex sharing the name cell is kept.
      - A titled name ("Mrs.", "Smt.", "Shri") is redacted.
      - Every name word found either way is redacted on all of that patient's pages.
      - Mobile numbers are redacted.
    - **Deliberately not redacted:**
      - `c/o` and `s/o`, which in these records mostly mean "complains of" and "suggestive of".
      - "Test Name" and "Drug Name".
      - The line after a bare label: on these forms it was always the next label or "Age/Sex", never a name.
    - **On the data:**
      - The printed reports were already blacked out at the source, so their name fields read empty.
      - Patient A: 8 name words, 40 redactions on 16 pages.
      - Patient B: 6 redactions (no names in the text).
      - No redacted word is in the fact sheets or the questions.
      - Evidence ids are unchanged.
    - **Tests:**
      - `tests/test_scrub.py` covers the rules on invented names.
      - It also checks that scrubbing the stored evidence again finds nothing.
    - **Limit (a `ponytail:` note in the code):** label rules, not NER. A name never written next to a label or a title survives.
    - **Gaps found during item 23 and fixed:**
      - B35 and B37, handwritten radiotherapy notes, open with the patient's name and hospital numbers, with no label in front.
      - A9, a Hindi consent form, has the name on the line after "नाम" and a village address.
      - Fixes:
        - A name-shaped first line followed by an id line is redacted, along with the numbers in that header.
        - Id codes ("RT-DI-…", "HPR-…") and 8+ digit runs are redacted.
        - Hindi name, address and phone labels are covered, and so are "Vill.", "Teh." and "Distt.".
        - A name on the line after its label counts when the age/sex field follows it.
      - These were in the OCR text, evidence and eval runs from before; the stored text is now re-scrubbed.
      - One false positive found and fixed: "DIST." (RED CELL DIST. WIDTH).
23. ~~**2.4** Report dates, types and boundaries. The rules are [both] and come first; uploads get only these, so they are measured alone against the fact sheets' dates, as the upload number. Then a [build] per-page `gpt-5.4-mini` call for the persistent patients (~$0.05), measured on top.~~ (done 2026-12-01; `eval/run_report_eval.py` scores each page's report type and date against the fact sheets)

    | Pages scored against the fact sheets | Type (76 pages) | Date (69 dated pages) |
    |---|---|---|
    | Before | 0.46 | 0.23 |
    | Rules (shipped, persistent and uploads) | **1.00** | **0.80** |
    | Rules + `gpt-5.4-mini` page reading, as planned | 1.00 | 0.71 |
    | Rules + the reading, only where the rules have no date | 1.00 | 0.80 |

    - **The rules:**
      - **Labelled dates:** the best-labelled date wins ("Reporting Date" over "Date of Examination" or "DOD", over "Date"). Registration, receipt, admission and print dates are never the document's date. Earlier dates win ties, so a history year further down the page cannot.
      - **Handwritten pages:** they never take a printed-report anchor; A24's mention of a PET-CT made it a "PET-CT" before. A handwritten page that opens with its own new date starts a new visit note, and one without continues the note or form before it. A note dated more than a year before the note it follows is a misread and is ignored (A33's "12/12/12").
      - **Covers:** short pages naming only the hospital or department are file covers.
      - **Anchors:** bone scan is checked before PET-CT (same department). Ultrasound matches anywhere in the header. FNAC on a lab form is cytology, and a histopathology title further down the page counts. An OPD ticket is a clinic note.
      - **`normalize_date`:** it now parses the first date it is given; it used to call the document-date picker.
    - **The model reading did not pay off; it is not used.** It said "continues the previous page" for nearly every handwritten page, including new dated visits. Its dates were history dates printed on the page (2014 surgery dates on 2018 notes) or later entries on multi-entry pages. It was right on A36 and B14, but no way of combining it beats the rules. The readings stay in the gitignored `data/reports/*_page_meta.json`, and the code was removed.
    - **Still wrong:**
      - OCR misreads of handwritten dates: A32 "16/8/17" for 16/X/17, B4 "0/4/18".
      - A31–A36 and B30–B32: later entries on multi-entry pages, or a test date opening the page.
      - B13/B14: anaesthesia pages continuing a February record.
      - A9: the date is only in the procedure text.
    - **Changes downstream:** 49 reports instead of 35, so evidence ids changed. The old PageIndex trees were already stale and are rebuilt in stage 6.
24. ~~**2.1** Row-level lab chunks, **2.2** lab-row parser and **2.5** printed ranges [both]: built on Azure's `a | b` rows first, because those are clean.~~ (done 2026-12-01: `pipeline/labs.py`)
    - **What it reads:**
      - Printed table rows ("HEMOGLOBIN | 11.5 | gm/dl | 12.0-15.0").
      - Stacked single-test reports (name, method, value, unit and range on separate lines).
      - A row without a printed range counts only for a test the dictionary knows; this keeps echo and anaesthesia grid rows out.
    - **2.1:** each result is also its own dated evidence record (`__chunk_1…n`, `chunk_type: lab_row`), for example "HEMOGLOBIN: 11.5 gm/dl (reference 12.0-15.0) [low] on 2016-12-03". The page record stays as well.
    - **2.2:** the graph build writes a lab row's `HAS_RESULT` from code, with no LLM call, even on a cached rebuild. On the same page it drops the LLM's results for the tests the parser read, and keeps the rest; rows the parser cannot read still come from the LLM.
    - **2.5:** the abnormal flag comes from the printed range first and the dictionary second. A21's platelets of 522 are "high" against the printed 150-450.

    | Fact-sheet labs on non-flowsheet pages (44) | Parsed | Right value | Precision | Recall |
    |---|---|---|---|---|
    | Printed lab reports (A20, A21) | 22 | 22 | 1.00 | 22/22 |
    | All non-flowsheet pages | 22 | 22 | 1.00 | 0.50 |

    The misses are B14 (a handwritten pre-anaesthetic form with paired columns) and values written inside clinic notes; both stay with the LLM.
    - **Not parsed on purpose: the handwritten flowsheets** (A2, A6, A7, B2). Azure shifts their cells between rows: A2's WBC values sit under "ESR" and B2's under "Blood Sugar". The dates are spread over the drug rows. A rule parser would write confident, wrong trends.
    - **So multi-date series still come from the build-time extraction in stage 6.** 2.1's target ("today 0 multi-date series") is measured there.
    - **Uploads:** printed lab reports, which are what most uploads are, get the full benefit. Item 25 (row rebuilding for local OCR) must produce the same `a | b` rows.
    - **Gap in the dictionary:** some printed names are not in it ("NEUTROPHILS", the OCR typo "LAPHOCYTES", the RDW and absolute counts), so they keep their printed name and get no dictionary flag. Their printed ranges still flag them.
25. ~~**1.1** Detector resolution, then **1.2** row rebuilding [runtime]: local OCR produces the same `a | b` format, so the 2.2 parser serves uploads unchanged. Scored against 0.3.~~ (done 2026-12-01: `rows_from_boxes` and `MinerUProvider.DET_LIMIT_SIDE_LEN` in `pipeline/ocr.py`; `eval/run_ocr_eval.py --run --det N` now also scores lab rows and seconds per page)
    - **1.1:** the detector now works at 1,600 px instead of 960.
    - **1.2:** word boxes whose heights overlap by half form one line, read left to right. A gap wider than 1.5 line heights becomes ` | `. A20's rows come out exactly as Azure's: `SERUM CREATININE | 1.10 | mg/dl | 0.6-1.20`.
    - **The parser** now also splits a range off the end of a unit cell ("X 1000 micL 150-450"), a gap local OCR leaves too narrow. Azure's rows are unaffected (still 22).

    | Local MinerU vs Azure, 76 pages | Word recall | Word precision | Number recall | Printed number recall | Lab results recovered |
    |---|---|---|---|---|---|
    | Before: 960 px, one box per line | 0.73 | 0.82 | 0.65 | 0.76 | 5/22 |
    | 960 px + rows (A20, A21 only) | | | | | 7/22 |
    | **1,600 px + rows (shipped)** | **0.75** | **0.82** | **0.67** | **0.78** | **21/22** |
    | 2,048 px + rows | 0.75 | 0.82 | 0.66 | 0.76 | 19/22 |

    - **Resolution alone gains little on words (+0.02).** O1's guess that small print vanishes was true on A1 but is not the main loss. The handwritten pages stay at 0.38–0.39 whatever the size.
    - **For lab rows, both changes are needed.** Rows alone at 960 px give 7/22. At 960 px the detector merges or drops the short value cells ("23", "06"), and at 2,048 it drops some of them again; 1,600 keeps them.
    - **The one miss** is A21's RDW: the OCR reads "KCELL" where Azure reads "K CELL", so the names differ, not the value.
    - **Time:** the English pass on A20 takes 20 s at 1,600 px against 15.6 s at 960 (one process, 16 threads). The Hindi pass still runs on every page and doubles that; 1.4 (item 26) is the fix. Seconds per page in the eval files were measured with two runs sharing the CPU, so only compare them with each other.
    - **Still to measure:** row-level lab facts on the shadow upload (8.6, item 28a), through the whole upload path.
26. ~~**1.3** Digital text first, **1.4** Hindi pass only when needed, **1.5** low-quality flag [runtime].~~ (done 2026-12-01, all in `MinerUProvider`, so uploads only; Azure pages are untouched)
    - **1.3 Digital text first:**
      - A page with visible text and no full-page image is read from the PDF itself (`engine: pdf-text`, confidence 1.0). Its words go through the same row rebuild as OCR boxes (1.2), so lab tables come out as `a | b` rows without `find_tables()`.
      - Both dataset PDFs are scans with an invisible OCR layer (render mode 3) on every page, so they still go to OCR, as they should.
      - On a digital 12-row lab report: PDF text in under 0.01 s against 3.1 s for OCR on that sparse page (about 20 s on a dense one). Both read all 9 results; the PDF text is exact by construction.
      - Limit (a `ponytail:` note): Hindi set in legacy, non-Unicode fonts would extract as gibberish.
    - **1.4 Hindi pass only when needed:** the English pass runs first. The Devanagari pass runs only when the English pass scores below 0.95, or when 8 or more of its boxes score under 0.6.
      - The thresholds were measured with an English-only pass over the 76 pages. All four pages with Hindi trip it: A9 and A10 score 0.65–0.66, A22 0.86, and A4 (English with Hindi lines) 0.936 with 10 weak boxes.
      - The 33 pages it skips are clean printed pages with at most 5 weak boxes. All of them kept the English text in item 25's run, so their output does not change.
      - **Time:** the Hindi pass is skipped on 33 of 45 printed pages. A clean printed page drops from about 40 s to about 20 s; handwritten pages still run both passes.
    - **1.5 Low-legibility flag:** a local page whose kept pass scores below 0.85 is marked `low_legibility`.
      - That flags 24 of 31 handwritten pages and no printed page. Mean word recall vs Azure is 0.31 on the flagged pages and 0.82 on the rest. At 0.90 it would also flag A7, a printed flowsheet.
      - The page's evidence confidence is capped under 0.5, so it shows the red "Low confidence" badge.
      - In the answer prompt, any fact under 0.5 is marked "(low legibility: values may be misread)", and rule 6 tells the model to say so when it uses one.
      - PageIndex leaves now carry the page's confidence instead of a fixed 1.0 / 0.8 from `source_type`. Trees built before this fall back to the old values.
      - On the persistent data only B31 (Azure confidence 0.49, already red) gets the caution.
      - This is not handwriting detection. Seven handwritten pages score above 0.85 and are not flagged.
27. ~~**2.3** Biomarkers and staging written without the LLM [both].~~ (done 2026-12-01: `pipeline/markers.py`)
    - **What it reads:** ER, PR, HER2 and Ki-67 results and TNM stages, in the forms these records use. That includes spelled-out names ("Estrogen receptor-positive(8/8)"), signs ("IDC/ER+/PR+/Her2+") and OCR slips ("He-2-neu", "Herzneu", "P ( Tlc NO Mx)", "rT2NIM0").
    - **Polarity by rule:** a written word or sign counts as written. Otherwise an Allred score of 3/8 or more is positive and 0–2/8 negative; HER2 0 or 1+ is negative, 2+ equivocal and 3+ positive.
      - The score stays beside the polarity, as in "negative (1+)".
      - A dash before a score or a word is a separator, not a minus: "PR -8/8" and "Receptor - Positive".
    - **No result, no fact:** a marker named without a result gives nothing, so "biopsy for ER, PR, Her 2" yields no fact. "PR-78 min" (a pulse rate) gives nothing either.
    - **History stages:** a TNM stage with a year written right after it ("T3 No Mo. 2004") is dated to that year, not to the page.
    - **In the graph build:** on each page's whole-text chunk, these facts are written by code. The LLM's own receptor facts for the same markers, and its stages when the page has a coded one, are dropped. It still extracts everything else, including other biomarkers such as LVEF. A page still costs one LLM call, so this buys correctness, not cost.
    - **The normalizer's older regexes** (which keep "8/8" or "+" without a polarity) are left as hints for the model only.

    | Against the fact sheets (all 76 pages) | Receptors right | Receptors wrong | Receptors missed | TNM right | TNM wrong | TNM missed |
    |---|---|---|---|---|---|---|
    | Old normalizer regexes, Azure text | 2 | 22 | 42 | 3 | 1 | 7 |
    | New parser, Azure text (persistent) | **28** | 5 | 16 | **5** | 1 | 5 |
    | New parser, local OCR text (uploads) | 17 | 1 | 27 | 5 | 0 | 5 |

    - **No polarity is flipped** in either text.
    - **The "wrong" ones are fact-sheet gaps:** B37 and B38 write "ER 8/8 PR 8/8 Herzneu 3+ … ki67-12-15%", and A36 has the 2004 stage. The sheets do not list them for those pages.
    - **The misses are handwritten pages whose OCR is garbled** ("ER, PR the", "BRIT / PR fr / Hererante", "Herzneu-3"); those stay with the LLM. On local text A29, A30, A34 and B39 also lose markers to OCR.
    - **Still to measure:** the old LLM-written receptor facts were not cached, so the before/after comparison of graph facts (the HER2-polarity bug class) is measured in the stage 6 rebuild.
28. ~~**5.3, second part:** lab-value and trend templates [both], now that dated rows exist.~~ (done 2026-12-01: `lab_answer_facts` in `pipeline/labs.py`, used by both engines)
    - **What a template states:** for a lab question naming a test, code states one line per recorded result, worded, flagged and cited to that result's own evidence. An example: "Platelet Count: 522 X 1000 / micL (reference 150-450) [high] on 2016-12-03 [its lab_row id]".
      - A trend question also gets one direction line per test (improving, worsening, persistently low/high, or within range). That line contains no numbers, so number faithfulness cannot slip.
      - The answer goes through the existing template path (item 13): the facts are listed by code, and the model adds at most a short explanation in the patient view.
    - **Question parsing:** every test the question names is found through the lab dictionary, so "blood urea and creatinine" gets both. The graph used to take the first name from a fixed list.
      - A date is read as a day or a month ("December 2016"). The graph used to match "december 2016" as a substring of ISO dates, so its date filter never applied.
    - **When there is no template:** the question goes to normal retrieval if it names no test, or names a date with no result recorded that day. A question that names a date is never a trend: the graph classifies A08 as `lab_trend` and would otherwise have listed every platelet count.
    - **PageIndex without a graph (its own image):**
      - Its structured facts used to hold no lab series at all. They now read the parsed `lab_row` chunks.
      - That series is printed results only, because the handwritten flowsheets stay page text. So only dated questions are templated; trend questions still read the pages, as before.
    - **Graph:** `LabResult` nodes now keep the printed `ref_range`, so the template can show it. When both lab intents match, the template runs once.

    | Lab questions, PageIndex on patient A's parsed rows (no model) | Template answer | Eval expect / forbid |
    |---|---|---|
    | A05 hemoglobin on 3 Dec 2016 | "11.5 gm/dl (reference 12.0-15.0) [low]", cited to its row | pass (no 8.4) |
    | A07 urea and creatinine on 3 Dec 2016 | 26.22 and 1.10, each cited to its own row | pass |
    | A08 platelets normal in Dec 2016? | "522 … (reference 150-450) [high]" | pass |
    | A06 hemoglobin over time | not templated: the values are on the flowsheets, so page retrieval | stage 6 |

    - **Still to measure:** the full answer eval, with the model's explanation and the graph engine on a rebuilt graph, runs in stage 6 and in 8.6. A06's trend template becomes possible once the stage 6 extraction puts the flowsheet values in the graph.
28a. ~~**8.6** [runtime] Shadow upload, PageIndex half: upload the two PDFs as temp sessions and build them locally. Then run the answer eval against them (the upload number) and time the build (sets the upload latency budget). The graph half follows in stage 7.~~ (done 2026-12-01: `eval/run_shadow_upload.py`; `run_answer_eval.py` and `run_report_eval.py` take `--as patient_a=temp_…`)
    - **How it ran:** each PDF went through `ingest_user_report`, the app's own upload function, as a temp session (`temp_00000000000a` / `…b`). External APIs were off and every model was local: MinerU OCR, Qwen2.5-7B Q4_K_M.
      - The app purges temp sessions when its process exits (`atexit`). The eval scripts unregister that hook so the sessions outlive the run; the app keeps it.
      - Any other process that imports `services.temp_session` still purges them on exit, the test suite included. Rebuild them with `run_shadow_upload.py` (about an hour) before scoring them again.
      - Questions are asked of the temp sessions under the dataset labels ("Patient A"). Citations are mapped back to dataset ids for scoring.
    - **Build time** (this machine, 16 threads; a 4 vCPU host is not measured yet):

    | Upload | Pages | Total | Render | OCR | Split + chunk | PageIndex tree (local summaries) |
    |---|---|---|---|---|---|---|
    | Patient A | 36 | 34 min | 40 s | 20 min (33 s/page) | 9 s | 13.5 min (19 reports) |
    | Patient B | 40 | 26 min | 44 s | 14 min (21 s/page) | 4 s | 11 min (22 reports) |

    - **Answers, PageIndex on the uploads** (39 questions, local model only). Stage 2's run on the old local OCR text is shown for reference only; the code differs in many ways since then.

    | | Fact recall | Forbidden hits | Correct refusals | False refusals | Right page | Number faithfulness | Mean s/question |
    |---|---|---|---|---|---|---|---|
    | **Upload (now)** | **0.62** | 6 (3 questions) | **5/5** | 3 | 0.82 | **1.00** | 136 |
    | Stage 2, old local text | 0.57 | 3 (3 questions) | 4/5 | 6 | 0.79 | 0.78 | 122 |

    - **By patient:** recall is 0.75 on patient A, 0.45 on patient B and 0.58 on the group questions.
    - **The lab templates (item 28) answer on the upload:** A05, A07 and A08 were correct in 6–9 s, each cited to its own lab row.
    - **Lab rows:** the upload has the same 22 as the Azure text.
    - **Forbidden hits:**
      - A04 and A03 say Herceptin was given or received. Page 5's protocol line reads "Taxol D1,D8,D15 + Herceptin wkly", and the model takes the protocol for administration. The fact sheet marks it "in protocol, not recorded as given".
      - B07 opens with "the cancer has spread to the bones", then quotes the scan's "no definite evidence of skeletal metastasis".
      - A04 and B07 were already wrong in stage 2, so these are answer-step errors, not upload errors.
    - **Report types and dates on local OCR text: 0.54 and 0.57** (Azure text: 1.00 and 0.80). Local OCR never marks a page handwritten, so the item 23 rules for handwritten pages never fire. On patient A, page 24 (a handwritten note naming a PET-CT) takes the PET-CT anchor, and the twelve visit notes after it merge into one "PET-CT report" dated 2004.
      - Measured offline by re-splitting the uploads' OCR with a handwriting signal:

      | Handwritten signal for splitting | Types | Dates |
      |---|---|---|
      | none (shipped) | 0.54 | 0.57 |
      | `low_legibility` (< 0.85) | 0.86 | 0.48 |
      | OCR confidence < 0.90 | 0.89 | 0.55 |
      | Azure's handwritten labels (ceiling) | 0.92 | 0.55 |

      - The 0.90 cut nearly reaches the ceiling for types (it also marks A7, a printed flowsheet). Dates stay low whatever the signal, because local OCR misreads the handwritten dates themselves.
    - **(a) applied (2026-12-01):** `looks_handwritten` in `pipeline/split_reports.py`. For splitting only, a local-OCR page (engine `mineru`) read below 0.90 confidence counts as handwritten. `is_handwritten` itself stays as OCR reported it, and Azure and PDF-text pages are unaffected.
      - **Refinement:** a table page right after a flowsheet continues that flowsheet. Without it, A7, the flowsheet's second sheet (confidence 0.889), became a separate undated note, and A06 (hemoglobin over time) refused. Exempting every table page instead would let the handwritten notes A24 and A25 take the PET-CT anchor again.
      - The shadow sessions were rebuilt and re-measured. The final run is the fix (a) run with A06 asked again after the refinement:

      | Shadow upload, PageIndex | Report types | Report dates | Fact recall | Forbidden hits | False refusals | Right page | Number faithfulness |
      |---|---|---|---|---|---|---|---|
      | First run | 0.54 | 0.57 | 0.62 | 6 | 3 | 0.82 | 1.00 |
      | **With (a) + flowsheet refinement** | **0.91** | 0.55 | 0.60 | 5 | 3 | 0.85 | 1.00 |

      - **Answers barely move.** PageIndex reaches pages by their summaries, so report types matter less to it than to the graph, whose facts carry the report's type and date.
      - **Three questions changed:** A12 went up (0.6 to 1.0). A17 went down (1.0 to 0.0), but it cites the same page in the same report and only worded the finding differently ("no significant change", not "stable"), which is run-to-run variance. A06 is back to its first-run result after the refinement.
      - **Persistent (Azure text) splitting is unchanged:** 76/76 types and 55/69 dates.
      - **Builds with (a):** patient A 28 min, patient B 18 min. A tree rebuild alone (no OCR) takes 12–14 min per patient.
    - **Left for later:** the answer-step errors (the protocol read as given, a lead sentence contradicting its own quote) belong to 5.4 and the stage 7 answer work. Handwritten dates stay low on uploads (0.55): local OCR misreads the dates themselves.

### Stage 6: persistent rebuild (paid, ~$0.40–0.70)
29. ~~**3.1** verification and **3.2** summaries.~~ (done 2026-12-01)
    - [build] for the persistent patients, with `gpt-5.4-mini` checked by 5.4's checker.
    - Uploads keep their local Qwen summaries [runtime], checked by the same 5.4 checker in code; no external model is involved.
    - **3.1 fact check** (`verify_triples` in `graph_backend/build.py`):
      - A second call per page sees the page and the numbered facts extracted from it, and answers keep, drop or fix for each.
      - It drops what the page doesn't state, negates, only suspects, or only plans: a drug in a protocol recorded as given is dropped.
      - It fixes a wrong value or date. The fix is applied only if the corrected value is on the page; otherwise the fact is dropped.
      - Before the call, code drops any fact whose value is not on the page.
      - If the call fails, the facts stay as extracted.
      - Persistent patients only. Every drop and fix is saved with its reason to `data/graph/{patient}_verification.json`.
    - **3.2 summaries** (`pipeline/summaries.py`):
      - One call per patient reads every page, labelled P1..Pn, and writes three sections: diagnosis (with stage and receptors), treatments given, and a timeline.
      - Each line names the one page it came from. Code keeps a line only if that page exists and holds every number and date in the line (5.4's check, with the record's date counted as on the page).
      - The prompt says that a drug in a protocol or plan is "planned", never "given". This targets the A03/A04 error.
      - Saved to `data/graph/{patient}_summary.json`, which both images ship.
      - At question time, `summary_facts` adds the sections a question asks about (diagnosis, treatment, or course words) to the evidence of both engines.
      - Lab questions get no summary lines: the lab templates answer them. Summary lines don't stop a template answer, and get no source text attached.
      - Lab series tables are not written by the model: the graph and the PageIndex structured facts already hold them, and the templates state them.
    - **Local summaries:** every PageIndex report and root summary, upload or persistent, now loses any sentence stating a number or date its source lacks.
30. ~~[build] Re-estimate the cost (2.1 changed the chunk count), then rebuild graph and PageIndex once, with `ALLOW_EXTERNAL_APIS=true`. The output (`data/graph/`, trees, evidence) is what the image ships.~~ (done 2026-12-01)
    - **Estimate:** at $0.75/$4.50 per million tokens:

      | Step | Calls | Cost |
      |---|---|---|
      | Extraction | 76 | ~$0.28 |
      | 3.1 fact checks | 76 | ~$0.12 |
      | Report and root summaries | 51 | ~$0.06 |
      | 3.2 summaries | 2 | ~$0.05 |
      | **Total** | | **~$0.51** |

      Lab rows (22) need no call. Actual tokens are not logged, so this is the estimate, not a bill.
    - **Run:**
      - `scripts/rebuild_backends.py` against the local Neo4j (`docker/neo4j-dev.yml`) took 26 min: graph 11 min, trees 4 min.
      - A second summary run (`--summaries-only`, ~$0.05) fixed patient A's lines, which copied form fields and unreadable fragments.
    - **Graph:**

      | Patient | Facts written | Fact check: dropped | Fact check: fixed |
      |---|---|---|---|
      | A | 174 | 35 | 18 |
      | B | 166 | 39 | 15 |

      - Four pages gave no facts: a consent form and three file covers.
    - **Fact-check verdicts:**
      - **Right drops:** negated findings ("No pericardial effusion", "no evidence of metastasis", "No H/o HTN, TB", "NO RUMA"), a pulse rate read as PR 78, an ejection fraction the page doesn't have, a planned EC course recorded as given, and facts named after report ids.
      - **Doubtful:**
        - Some "fix" verdicts replace a value with garbled OCR text (a urea value "Pay", PR "the (8/6"). Others keep a planned drug as given and only reword it (anastrozole, zoledronate).
        - Some drops on handwritten pages are too strict ("Herzneu 3+" is not "HER2"; "EC 3# given").
        - Coded receptor and staging facts (2.3) are not checked, so the receptor errors don't reach those answers.
        - Stage 7 measures the net effect.
      - **Possible tightening:** accept a fix only for a numeric value or date, and turn "plan recorded as given" into a drop. This needs a re-extraction (~$0.40), because the facts before the check are not kept.
    - **Budget cap:** seven dense pages had more than the 12-fact cap and kept the first 12. The cap was set against the local model's inventions; with the external model and the check it may be too low. It goes to Stage 7 too.
    - **Summaries:**
      - Patient A: diagnosis 11 lines, treatments 21, timeline 18, none rejected.
      - Patient B: 11, 8 and 14, none rejected. (The first run rejected 4 lines for numbers not on the page.)
      - Patient A's timeline now runs from the 2004 diagnosis and treatment, through the 2016 relapse, to the 2018 brain lesions.
      - The trastuzumab protocol is written as "the protocol listed", not as given.
      - A few unreadable handwritten fragments remain in A's treatment list.
31. ~~**7.3** [build] Image redaction (7.4 is already done).~~ (done 2026-12-01: `scripts/redact_images.py`)
    - **How:**
      - Azure layout (7 pages, ~$0.07) gives word positions on the listed pages. 7.2's scrub rules, run line by line, pick the identifier words, which are filled black.
      - Boxes the rules miss were added by eye (`MANUAL`): misread handwritten names, a relative's name, a town, a barcode, a printout footer, and edges of names showing past the source's own marks.
      - All 7 pages were checked by eye after the run. Doctors' names are left.
    - **Originals:** kept in `data/eval_runs/pages_original/` (gitignored, not in the image). Each run starts from them.
    - **Caught on the way:**
      - 7.2's scrub missed patient B's footer record number and date of birth, so it gained two rules: a date-of-birth label, and `ddd-dd-dddd` record numbers. Page B1's text was re-scrubbed. The header numbers of B35/B37 went too.
      - A redacted image is newer than its OCR cache, so the pipeline read those pages again from the blacked-out images. That cost ~$0.07, and the names came back into the text, because the scrub finds a name through its now-hidden label.
      - The text was restored from the cached Azure results of the original images. The script now refreshes each page's OCR cache, so a redacted image is never read again.
      - Evidence ids are unchanged.

### Stage 7: full measurement, then Phase 2
32. ~~Answer eval on both engines over the persistent data. The answers come from the local model [runtime]; the data was built with the external models [build]. This is the first graph result.~~ (done 2026-12-02: `stage7_pageindex`, `stage7_graph`; 39 questions, Qwen2.5-7B Q4_K_M, no errors)

    | Run | Recall | Forbidden hits | False refusals | Right page | Number faithfulness | Mean seconds |
    |---|---|---|---|---|---|---|
    | Stage 3 PageIndex (`stage3_qwen25_q5km`) | 0.564 | 3 | 4 | 0.824 | 0.781 | 136 |
    | Stage 7 PageIndex | **0.686** | 6 | 5 | 0.853 | 0.929 | 221 |
    | Stage 7 graph | 0.599 | 1 | 9 | **0.882** | **0.989** | **71** |

    - **PageIndex gains** come from the summaries (3.2): A03/A04 Herceptin, A12 first diagnosis and treatment, A17 CT findings, B01, A10. It is ~60% slower, because the summary lines lengthen the prompt.
    - **The forbidden hits read by hand:**
      - PageIndex has 2 real errors.
        - A04: the local model turns the summary's "protocol listed … Herceptin wkly" into "Herceptin was given". The one claim matches two patterns.
        - A19: a haemoglobin value from a lab table is read as HbA1c 9.7.
      - B06 is ambiguous: the answer cites real 2018 chemotherapy after the recurrence, while the gold reads the question as asking about adjuvant treatment.
      - B07 and G05 (and the graph's single hit, B07) are pattern false positives: "no definite scan evidence of skeletal metastasis", and "Patient B does not have bone metastases". The forbid patterns need a negation guard.
    - **Graph refusals, A11–A17 (fixed in part):**
      - `retrieve` dropped a keyword-search page whenever graph facts came from it. The model then saw only the facts' 300-character excerpts, often the page header. The filter is removed.
      - Re-run (`stage7_graph_fix`): A11 0 → 1, A16 0 → 1, A17 0 → 0.5. That puts graph recall near 0.67 and false refusals near 6; this is an estimate, not a full re-run.
      - Still missed: A14 (pleural fluid; "test" routes it to the lab template, which floods the budget with blood counts), A12/A13 (the 2004 history is on one handwritten note), G06 (mastectomy).
    - **Two engines, two strengths:** PageIndex answers more. The graph is faster, almost never states a number its page lacks, and refuses rather than invents.
33. ~~**4.6** Retire local Cypher writing: measurable only now; 4.2 replaces it.~~ (done 2026-12-02)
    - Only G04 reaches the open-ended path. With `GRAPH_LLM_CYPHER=true` (`stage7_graph_cypher`), the model's Cypher failed with a syntax error, and the answer came from the text passages anyway: recall 0.6 both ways, 203 s against 86 s.
    - `open_ended_query`, its flag and its read-only guard are deleted. Questions no template covers are answered from record text (4.2) and the summaries (3.2).
34. ~~**0.4** [runtime] Shadow upload, graph half (8.6): needs Docker Desktop for the sandbox Neo4j. It gives the graph engine's upload number and build time.~~ (done 2026-12-02: `upload_graph`, local only)

    | Upload run | Recall | Forbidden hits | False refusals | Right page | Number faithfulness | Mean seconds | Upload time A / B |
    |---|---|---|---|---|---|---|---|
    | PageIndex (`upload_pageindex_fixa`) | 0.594 | 5 | 4 | 0.848 | 1.00 | 156 | 28 / 18 min |
    | Graph (`upload_graph`) | 0.621 (0.60 with B04) | 3 | 6 | 0.848 | 0.983 | 73 | 57 / 43 min |

    - **Report eval:** the same as PageIndex's upload: types 0.91, dates 0.55 (the same pipeline up to step 6).
    - **Upload time:** the graph's step 6 (local triple extraction, 129 and 108 triples) takes ~36 and ~29 min on top of OCR. The upload screen must say so.
    - **Forbidden hits:**
      - A04 (×2) is one real error: "Herceptin was given", read from the protocol line, the same as on the persistent data.
      - B07 is a pattern false positive ("not documented that the cancer has spread to the bones").
    - **Crash found:** B04 failed with `max()` of nothing. The upload's graph held chemotherapy administrations with no cycle number. `get_chemo_cycle_status` now counts numbered cycles only, with a test. Re-run (`upload_graph_B04`): B04 now refuses (recall 0) instead of crashing.
    - **The upload gap is small on both engines:** graph persistent ~0.67 against upload 0.60; PageIndex 0.686 against 0.594.
35. ~~Phase 2: build and test both Docker images, including the WS8 checks:~~ (done 2026-12-02)
    - ~~the pre-build check that `data/graph/`, the trees and the evidence exist for both persistent patients;~~
    - ~~inside the image, `ALLOW_EXTERNAL_APIS` is off and `openai` is not installed;~~
    - ~~the image size shows the `.dockerignore` rules took effect (one GGUF, no `eval/`);~~
    - ~~one upload runs end to end in the container with no keys set.~~
    - **Build check:** `scripts/check_image.py` is the Dockerfile's last step, so a build fails if any of these is wrong:
      - the evidence, the record summaries and the engine's index (triples or tree) are missing or empty for either persistent patient;
      - `ALLOW_EXTERNAL_APIS` is on, or `openai` is importable;
      - the number of GGUFs is not exactly one;
      - `eval/`, a source PDF, the persistent raw OCR or `.env` is inside.
      Both builds printed "image OK". It has a test (`tests/test_check_image.py`).
    - **Image size:**

      | Image | Compressed (pushed) | On disk |
      |---|---|---|
      | PageIndex | 5.7 GB | 13.3 GB |
      | Graph | 6.0 GB | 14.1 GB |

      - The layers: the GGUF 4.4 GB, OCR and layout models 0.2 GB, Python packages 2.0 GB (CPU torch 0.8 GB), apt packages 0.45 GB, app and data 0.15 GB.
      - Only `Qwen2.5-7B-Instruct-Q4_K_M.gguf` is in `models/`, against 21 GB on the build machine.
    - **End to end, no keys set:** health, the patient list, a 3-page upload cut from patient B (pages 33, 34, 36), one question on it, one on patient A, then cleanup. The container log has no Azure, openai or external trace.

      | Image | Ready | Upload (3 pages) | Upload question | Patient A question | Cleanup |
      |---|---|---|---|---|---|
      | PageIndex | 6 s | 104 s | 44 s | 308 s (first, cold model) | 7 files |
      | Graph | 51 s (two Neo4j instances and the graph load) | 123 s, 1 triple | 18 s | 110 s | 6 files, 5 nodes |

    - **Seen on the way, not fixed:**
      - Both engines answered the upload's chemotherapy question "not documented". The answer is on the handwritten progress note (EC, C2), which the local OCR reads poorly.
      - The graph's answer quotes summary facts with their "Record summary (diagnosis):" prefix.

36. ~~Known wrong answers after Stage 7~~ (done 2026-12-02: `item1_graph`, `item1_pageindex`)
    - **Scorer:** a forbidden pattern no longer counts inside a negated clause ("no definite evidence of…", "Patient B does not have…"). A clause starts at the last `. , ; :` or but/while/whereas/although. Re-scoring the Stage 7 answers: PageIndex 6 → 4 hits, graph 1 → 0, graph upload 3 → 2, PageIndex upload 5 → 3.
    - **Answer prompt:** a drug named only in a protocol, plan or recommendation is "planned", and "given" only where the record says so.
    - **Summary facts:** they lose the "Record summary (section):" prefix, which answers copied.

    | Run | Recall | Forbidden hits | False refusals | Right page | Number faithfulness | Mean seconds |
    |---|---|---|---|---|---|---|
    | PageIndex, Stage 7 (re-scored) | 0.686 | 4 | 5 | 0.853 | 0.929 | 221 |
    | **PageIndex, item 36** | **0.697** | **2** | 5 | 0.794 | 0.916 | 230 |
    | Graph, Stage 7 (re-scored) | 0.599 | 0 | 9 | 0.882 | 0.989 | 71 |
    | **Graph, item 36** (with the 32 page fix) | **0.717** | **0** | **5** | 0.794 | **1.00** | 75 |

    - **A04 Herceptin is now right on both engines.** PageIndex's 2 remaining hits are A19 (a haemoglobin value read as HbA1c) and B06 (ambiguous, see 32).
    - **Graph recall now leads:**
      - Gains: A11, A16, B03, B06, and B11 no longer refused.
      - Losses: B05, B10 (treatment details), A03 (now refuses).
    - **Right-page rate fell on both engines** (0.85/0.88 → 0.79), on different questions. This was not checked; a likely cause is the model citing summary lines, whose real pages may be outside the question's `source_pages`.
    - Answers now often add "not documented whether …" for the part a record leaves open. This is counted as a refusal flag but not a false refusal, because recall is kept.

**Later:** 5.7 (answer as checked claims), 6.2 (prompt caching), 1.6 (photo clean-up).

Total paid spend is about $1.30–1.60 (Azure OCR ~$0.76, extraction checks ~$0.04, cross-check ~$0.05, report metadata ~$0.05, rebuild ~$0.40–0.70), versus about $1.06 before. The difference buys verification, build-time summaries, correct report dates and an independent check of the ground truth.

## 6. Targets (set after the WS0 baseline; first guesses)

The answer targets apply twice: once to the persistent patients (data built with the external models), once to the same PDFs uploaded as temp sessions (8.6, local only). Only the second is what a user's upload gets. The upload targets may sit lower, but they are reported every time, never left out.

| Metric | Target |
|---|---|
| External calls from the image or from any upload session | 0 (enforced by WS8 and its tests) |
| Valid-citation rate | 100% (enforced by 5.4) |
| Number faithfulness (every number in the answer is in its cited evidence) | 100% for template answers, ≥ 95% for free text |
| Forbidden-fact hits | 0 |
| Correct "not documented" on unanswerable questions | ≥ 90% |
| Expected-fact recall | set after the baseline; must not fall when 5.4 starts removing claims |
| Local OCR word recall vs Azure (uploads) | 0.75 all pages, 0.87 printed (after 1.1/1.2); must not fall. Lab results recovered: 21/22 |
| Answer latency, 4 vCPU | measure first; 4.5 and 6.1 should cut it |
| Upload build time (OCR to finished graph/tree), 4 vCPU | PageIndex: 26–34 min for 36–40 pages on a 16-thread machine (8.6); 4 vCPU still to measure. OCR is ~60%, the tree's local summaries ~40% |
| Report dates from the rules alone (what uploads get) | 0.80 on Azure text (2.4); **0.55 on local OCR text** (8.6). Types on uploads: 0.91 with the local handwriting signal (0.54 without) |

## 7. Deliberately not planned

- **The measured dead ends** (overview §6): per-category extraction, a worked example in the prompt, retry on an empty reply.
- **An embedding model or neural reranker:** RAM is already tight in the 8 GB GraphRAG container. BM25 plus the graph covers this dataset. Revisit only if the eval shows misses BM25 can't fix.
- **A second local model as answer judge:** another full model call per answer on CPU, for a weaker check than the code checks in 5.4.
- **Larger local models (13B+):** they don't fit next to Neo4j in 8 GB, and are too slow on CPU.
- **External APIs for uploads or answers:** ruled out by requirements 2 and 4.

## 8. Risks

- **Nobody on the project can review the ground truth clinically.** The fact sheets (0.0) are transcribed from the page images and cross-checked by an independent model reading (0.2). That catches misreadings, not clinical misinterpretation, and handwritten flowsheets stay the weakest part.
- **5.4 can make answers shorter** by removing claims it can't verify. The recall target exists to catch that.
- **Row reconstruction (1.2)** depends on the layout. Multi-column reports and rotated scans need their own test pages.
- **More chunks from 2.1** mean more graph facts. Parsing rows in code (2.2) keeps the LLM call count in check, but the rebuild cost estimate must be redone once 2.1 exists.
