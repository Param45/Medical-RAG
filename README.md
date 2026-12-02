# Medical Records RAG — Clinical Workstation

A Retrieval-Augmented Generation (RAG) workstation over scanned oncology patient records. It ships as two independent builds, one per retrieval engine: **GraphRAG** on a local Neo4j, or **PageIndex** hierarchical reasoning trees. Each build has its own Streamlit frontend and Docker backend image, strict evidence grounding, patient and staff views, and a private upload sandbox.

For the project's aim, history, status and open issues, see [PROJECT_OVERVIEW.md](PROJECT_OVERVIEW.md).

---

## Key Features

- **Two access roles**: an *Individual* (patient) view scoped to one patient, and a *Group* (hospital staff) view for one, several or all patients, including comparisons.
- **Two single-engine builds**, selected by `RAG_ENGINE`:
  - **GraphRAG**: an LLM extracts facts into a fixed Neo4j schema, answered by parameterized Cypher (lab values, TNM staging, ER/PR/HER2/Ki-67, treatment history).
  - **PageIndex**: the LLM navigates a per-patient tree of report summaries. No embeddings.
- **Evidence grounding**: every claim cites a source page and chunk; citations that don't match retrieved evidence are dropped; confidence badges (High ≥ 80%, Medium 50–79%, Low < 50%).
- **Upload sandbox**: a user's own PDF is ingested into an isolated, per-session index and purged afterwards.
- **No cloud database**: Neo4j runs locally, bundled inside the GraphRAG image. That rules out a cloud database pausing after inactivity.
- **Two-tier models**: answers and uploaded reports use local models (a GGUF LLM and MinerU OCR), so nothing leaves the host. The persistent Patient A/B data is OCR'd once with Azure AI Document Intelligence (`prebuilt-layout`) and indexed once with Azure OpenAI `gpt-5.4-mini`.

---

## Repository Structure

```text
├── api/                     FastAPI backend (the Docker image's server)
│   └── main.py              /health, /patients, /query, /evidence, /upload_report, /cleanup_session
├── frontend/                Streamlit UI (deployed on Streamlit Community Cloud)
│   ├── app_graph.py         entry point: GraphRAG build
│   ├── app_pageindex.py     entry point: PageIndex build
│   ├── app.py               the shared dashboard both entry points run
│   ├── api_client.py        HTTP client for the backend
│   └── requirements.txt     frontend-only dependencies
├── core/                    shared foundations
│   ├── engine.py            RAG_ENGINE selection ('graph' | 'pageindex')
│   ├── llm_client.py        local GGUF / OpenAI & Azure OpenAI / Gemini / Anthropic wrapper
│   ├── patients.py          patient registry
│   └── device_utils.py      CPU/GPU detection
├── pipeline/                ingestion: PDF → evidence records
│   ├── ingest.py            PDF → page images
│   ├── ocr.py               OCR: Azure Document Intelligence (persistent) / local MinerU (uploads)
│   ├── split_reports.py     report boundaries and dates
│   ├── normalize.py         medical terminology normalization
│   ├── chunk.py             chunking + evidence records
│   └── evidence_store.py    evidence JSON read/write
├── graph_backend/           GraphRAG: build.py, retrieve.py, schema.cypher
├── pageindex_backend/       PageIndex: build.py, retrieve.py
├── services/
│   ├── orchestrate.py       question → retrieval → cited answer
│   └── temp_session.py      upload sandbox lifecycle
├── scripts/                 command-line tools
│   ├── run_pipeline_phase1.py    OCR → split → normalize → chunk → evidence
│   ├── rebuild_backends.py       rebuild the graph + PageIndex (external LLM)
│   ├── download_models.py        fetch OCR and GGUF weights
│   └── install_ocr_resources.py  patch magic-pdf configs to match models/OCR
├── config/                  magic-pdf.json (MinerU) and ocr_resources/
├── docker/
│   ├── entrypoint.sh        starts the bundled Neo4j instances, then the API
│   └── neo4j-dev.yml        the same two Neo4j instances for local development
├── eval/                    extraction-quality eval against a hand-annotated gold set
├── tests/                   pytest suite + manual acceptance checklist
├── data/                    patient data (gitignored except data/normalization/)
├── models/                  GGUF and OCR weights (gitignored)
├── Dockerfile               one backend image per engine
├── requirements.txt         full local install (frontend + backend)
├── requirements-backend.txt backend image dependencies
└── requirements-build.txt   build machine only: the paid-API client (not in the image)
```

### Data layout

| Folder | Contents | Produced by |
|---|---|---|
| `data/raw/` | source PDFs (`patient_a.pdf`, `patient_b.pdf`) | you |
| `data/pages/`, `data/ocr/` | page images, per-page OCR | `run_pipeline_phase1.py` |
| `data/reports/`, `data/evidence/` | report spans, chunks, evidence records | `run_pipeline_phase1.py` |
| `data/graph/` | extracted graph triples, shipped in the GraphRAG image | `rebuild_backends.py` |
| `data/pageindex/` | PageIndex trees | `rebuild_backends.py` |
| `data/normalization/` | curated term dictionaries (tracked in git) | hand-maintained |

---

## Prerequisites

- **Python** 3.10–3.13
- **Docker**, for the local Neo4j (development) and the backend images
- **Poppler** for `pdf2image`: `apt-get install poppler-utils`, `brew install poppler`, or on Windows `winget install -e --id osdn.poppler` (or set `POPPLER_PATH`)
- An **Azure OpenAI** (or OpenAI) key with a `gpt-5.4-mini` deployment, and an **Azure AI Document Intelligence** resource. Both are needed only to rebuild the persistent data.

---

## Quickstart (local development)

```bash
python -m venv .venv
.venv\Scripts\activate            # Linux/macOS: source .venv/bin/activate
pip install -r requirements.txt --extra-index-url https://abetlen.github.io/llama-cpp-python/whl/cpu
python scripts/install_ocr_resources.py
python scripts/download_models.py --all

cp .env.example .env              # Neo4j passwords; the build-only keys only to rebuild the persistent data

# Local Neo4j (GraphRAG only): persistent on 7687, upload sandbox on 7688
docker compose -f docker/neo4j-dev.yml --env-file .env up -d

python scripts/run_pipeline_phase1.py      # PDFs in data/raw/ → evidence records (Azure OCR, paid, once)
python scripts/rebuild_backends.py         # graph + PageIndex (external LLM, paid)

streamlit run frontend/app_graph.py        # or: streamlit run frontend/app_pageindex.py
```

The app opens at `http://localhost:8501`. Run one frontend at a time from the same checkout: both use the same `data/temp_*` sandbox paths.

OCR results are cached per page in `data/ocr/`. Pages OCR'd locally are redone once with Azure when `AZURE_OCR_*` is set; Azure results are never overwritten by local OCR.

If the local Neo4j volume is ever reset, refill it from the saved triples without paying for another rebuild:

```bash
python scripts/rebuild_backends.py --graph-from-cache
```

---

## Configuration

Settings live in `.env` (template: [.env.example](.env.example)). Only these are needed; everything else has a default in the code.

| Setting | Where | Purpose |
|---|---|---|
| `NEO4J_PASSWORD`, `TEMP_NEO4J_PASSWORD` | dev machine, GraphRAG container | passwords of the persistent (7687) and sandbox (7688) Neo4j instances |
| `BACKEND_API_KEY` | deployed backends and their frontends (optional) | shared key the API requires in `X-API-Key` |
| `ALLOW_EXTERNAL_APIS=true` | build machine only | allows the paid calls below; off everywhere else, and in the images |
| `LLM_API_KEY`, `EXTERNAL_LLM_BASE_URL` | build machine only | `gpt-5.4-mini` for the persistent rebuild; the URL is the Azure Responses URL with `?api-version=` (unset for api.openai.com) |
| `AZURE_OCR_BASE_URL`, `AZURE_OCR_API_KEY` | build machine only | Azure Document Intelligence for the persistent PDFs |

Defaults that can still be overridden when needed: `LOCAL_LLM_N_THREADS` (physical cores), `LOCAL_LLM_N_CTX` (8192), `EXTERNAL_LLM_MODEL` (`gpt-5.4-mini`; on Azure, the deployment name), `LLM_CLOUD_RPM`/`TPM`/`RPD` (15 / 250000 / 500), `NEO4J_URI` / `TEMP_NEO4J_URI` (`bolt://localhost:7687` / `7688`), `POPPLER_PATH` (Windows, if poppler is not on PATH). `RAG_ENGINE` is set by the entry points and the image.

Neo4j passwords must be at least 8 characters; they are applied the first time each instance starts.

---

## Backend Docker Images

One image per engine, from the same Dockerfile:

```bash
docker build --build-arg RAG_ENGINE=graph     -t medrag-graph .
docker build --build-arg RAG_ENGINE=pageindex -t medrag-pageindex .

docker run -p 8000:8000 -e NEO4J_PASSWORD=... -e TEMP_NEO4J_PASSWORD=... medrag-graph
docker run -p 8000:8000 medrag-pageindex
```

- **GraphRAG image**: contains Neo4j Community 5.26. On start, `docker/entrypoint.sh` launches two instances inside the container, bound to `127.0.0.1` (persistent on 7687, sandbox on 7688). The API then loads the persistent graph from `data/graph/` with no LLM calls. **Run `rebuild_backends.py` before building the image**, so `data/graph/` exists.
- **PageIndex image**: built without Neo4j; never starts or contacts it.
- Both images run the local Qwen2.5-7B model only. The image sets `ALLOW_EXTERNAL_APIS=false` and does not install the `openai` client; give the deployed containers no `LLM_API_KEY` or `AZURE_OCR_*` either. Paid APIs are for building the persistent data, before the image is built. Upload sessions are built with the local OCR and model only, on any machine.
- A backend answers only for its own engine: `/health` reports it, and a `/query` for the other engine returns 400.

On Streamlit Community Cloud, deploy two apps with main file `frontend/app_graph.py` or `frontend/app_pageindex.py`, and `BACKEND_API_URL` pointing at the matching backend. Streamlit Cloud picks up `frontend/requirements.txt`.

### Per-engine deploy folders

To ship each engine on its own, generate a self-contained folder per engine:

```bash
python scripts/split_engines.py          # writes deploy/graphrag/ and deploy/pageindex/
docker build -t medrag-graph     deploy/graphrag
docker build -t medrag-pageindex deploy/pageindex
```

- **Contents:** each folder holds only its own engine's code and index, plus the local model, the OCR weights, the persistent patient data and the frontend. Each also has three files:
  - `DEPLOY.md`: how to build and deploy that image;
  - `FRONTEND_CHANGES.md`: how to make the frontend serve that engine only;
  - `.env.example`: that container's settings.
- **The folders are generated (gitignored); don't edit them.** Change the project, then re-run the script; it copies only what changed and removes what is gone. Their docs come from [deploy_docs/](deploy_docs/).

---

## Testing

```bash
pytest -q                                          # full suite, ~30 s, no network needed
python eval/run_extraction_eval.py --label mylabel --n 8   # extraction quality (local model)
```

Manual acceptance checklist: [tests/manual_checklist.md](tests/manual_checklist.md).
