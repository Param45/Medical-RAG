# Medical Records Engine — Pre-visit History API

An API-only engine over scanned oncology patient records (English and Hindi). The backend sends a patient's PDFs; the engine reads them on local models (MinerU OCR and a Qwen2.5-7B GGUF on CPU), keeps what it extracted, and serves the patient's **history summary** and a **chat** about the records, streamed sentence by sentence. Nothing leaves the host.

It ships as two independent builds, one per retrieval engine, behind the same API:
- **GraphRAG**: the local model extracts facts into a fixed Neo4j schema (bundled inside the image), answered by parameterized Cypher.
- **PageIndex**: the local model navigates a per-patient tree of report summaries. No database, no embeddings.

Design decisions, the API contract and the work record: [ENGINE_API_PLAN.md](ENGINE_API_PLAN.md). The project's history and earlier quality work: [PROJECT_OVERVIEW.md](PROJECT_OVERVIEW.md), [QUALITY_PLAN.md](QUALITY_PLAN.md).

---

## The API

Every endpoint except `/health` requires the `X-API-Key` header (`BACKEND_API_KEY`). Swagger, with examples and "Try it out", is at `/docs`.

| Method and path | Purpose |
|---|---|
| `GET /health` | Liveness, engine, whether the model is loaded, queue length |
| `POST /patients/{patient_id}/documents` | Send one document: a PDF, a JPEG or PNG, or several files joined in order by repeating `file` (multipart `file` + `document_id`); 202 with a job, 200 if already processed |
| `GET /jobs/{job_id}` | Processing status of one document: step `n/7`, pages read, error |
| `GET /patients/{patient_id}/documents` | The documents the engine holds for the patient |
| `GET /patients/{patient_id}/summary` | Diagnosis, treatments and timeline over every processed document, with gaps stated by code |
| `POST /patients/{patient_id}/chat` | `{question, history}` → `text/event-stream`: `sentence`… `notice`? `done` (or `error`); 409 with no documents |

- `patient_id` is a lowercase UUID; `document_id` is 1–64 characters of `[A-Za-z0-9-]`.
- A patient may have several documents; each new one continues the patient's page numbering, and only its own pages are extracted and summarised.
- **Grounding:** every summary line and every chat sentence must have each of its numbers and dates on the page it came from, checked by code; a sentence that fails is dropped. Lab values, receptors, staging and cycle counts are stated by code. Citations are checked internally and not sent.
- **Storage is ephemeral:** after a restart the engine holds nothing and the backend sends the PDFs again. PDFs and page images are deleted once processed.

---

## Repository Structure

```text
├── api/main.py              the HTTP API (the image's server)
├── core/                    engine selection, LLM client (local GGUF; cloud only on the dev machine),
│                            storage (DATA_DIR, ids, manifests, atomic writes), number checks
├── pipeline/                PDF → pages → OCR → reports → evidence; patient summaries
├── graph_backend/           GraphRAG: build.py, retrieve.py, schema.cypher
├── pageindex_backend/       PageIndex: build.py, retrieve.py
├── services/
│   ├── documents.py         documents per patient and the job runner (one worker, in order)
│   └── orchestrate.py       question → retrieval → answer streamed and checked sentence by sentence
├── scripts/
│   ├── mock_backend.py      plays the backend against a running engine (upload, summary, chat, restart)
│   ├── backend_sim.py       the mentor's backend with PostgreSQL: every feature of the contract, recovery
│   ├── split_engines.py     one self-contained deploy folder per engine
│   ├── check_image.py       the image build's own check (no patient data, local models only)
│   ├── download_models.py   fetch OCR and GGUF weights
│   └── rebuild_backends.py  dev machine: the Patient A/B eval data
├── docker/                  entrypoint.sh (starts the bundled Neo4j, then the API); neo4j-dev.yml, postgres-dev.yml
├── deploy_docs/             DEPLOY_*.md and env examples copied into each deploy folder
├── eval/                    extraction and answer evals against hand-transcribed facts
├── tests/                   pytest suite
├── data/                    patient data (gitignored except data/normalization/)
├── models/                  GGUF and OCR weights (gitignored)
├── Dockerfile               one image per engine (RAG_ENGINE build arg)
├── requirements.txt         local development install
├── requirements-backend.txt image dependencies
└── requirements-build.txt   dev machine only: the paid-API client (never in the image)
```

The engine keeps everything under `DATA_DIR` (default `./data`): `manifests/` (each patient's documents), `ocr/`, `reports/`, `evidence/`, `graph/` (triples and summaries) and `pageindex/`.

---

## Quickstart (local development)

Requires Python 3.10–3.13, Docker (for Neo4j and the images) and Poppler (`apt-get install poppler-utils`, `brew install poppler`, or on Windows `winget install -e --id osdn.poppler`).

```bash
python -m venv .venv
.venv\Scripts\activate            # Linux/macOS: source .venv/bin/activate
pip install -r requirements.txt --extra-index-url https://abetlen.github.io/llama-cpp-python/whl/cpu
python scripts/install_ocr_resources.py
python scripts/download_models.py --all
cp .env.example .env              # set BACKEND_API_KEY (any value) and NEO4J_PASSWORD

docker compose -f docker/neo4j-dev.yml --env-file .env up -d     # GraphRAG only: Neo4j on 7687
RAG_ENGINE=pageindex uvicorn api.main:app --port 8000            # or RAG_ENGINE=graph
```

Open http://localhost:8000/docs, click **Authorize**, enter the key, then send a PDF. Or play the backend against it:

```bash
python scripts/mock_backend.py --url http://localhost:8000 --key <key> --pdf data/raw/patient_b.pdf --docs 33-34,36
```

To test every feature of the contract the way the mentor's backend will use it, `scripts/backend_sim.py` keeps the patients, their PDFs, the summaries and the chats in a local PostgreSQL. It sends a patient's documents together, and re-sends them from the database when the engine has lost them after a restart. Start it on an engine that holds nothing yet:

```bash
docker compose -f docker/postgres-dev.yml --env-file .env up -d
python scripts/backend_sim.py setup --quick       # without --quick: A and B in full, 4 PDFs each (2-3 h per engine)
python scripts/backend_sim.py test --quick --url http://localhost:8000 --key <key> \
    --restart "docker rm -f medrag && docker run -d --name medrag -p 8000:8000 -e BACKEND_API_KEY=<key> medrag-graph"
```

---

## Configuration

Settings live in `.env` (template: [.env.example](.env.example)).

| Setting | Where | Purpose |
|---|---|---|
| `BACKEND_API_KEY` | everywhere, **required** | the shared key every endpoint but `/health` checks |
| `RAG_ENGINE` | dev machine (the image sets it) | `graph` or `pageindex` |
| `NEO4J_PASSWORD` | dev machine | the local dev Neo4j's password; the GraphRAG container makes its own |
| `DATA_DIR` | optional | where the engine keeps patient data (default `./data`) |
| `ALLOW_EXTERNAL_APIS=true`, `LLM_API_KEY`, `EXTERNAL_LLM_BASE_URL`, `AZURE_OCR_*` | dev machine only | the paid APIs that built the Patient A/B eval data; off in the images, and never used for uploaded documents |

Defaults that can be overridden: `LOCAL_LLM_N_THREADS` (physical cores), `LOCAL_LLM_N_CTX` (8192), `NEO4J_URI` (`bolt://localhost:7687`), `POPPLER_PATH`.

---

## Docker images

```bash
docker build --build-arg RAG_ENGINE=graph     -t medrag-graph .
docker build --build-arg RAG_ENGINE=pageindex -t medrag-pageindex .
docker run -p 8000:8000 -e BACKEND_API_KEY=<key> medrag-graph
```

- The images hold **no patient data** and run local models only (`ALLOW_EXTERNAL_APIS=false`, no `openai` client); `scripts/check_image.py` fails the build otherwise.
- The GraphRAG image runs Neo4j Community inside the container on `127.0.0.1:7687`, with a password generated on first start.
- Deploy with exactly one replica: documents, jobs and the index live inside the container.

To ship each engine on its own, generate a self-contained folder per engine (gitignored; don't edit it):

```bash
python scripts/split_engines.py          # deploy/graphrag/ and deploy/pageindex/, each with DEPLOY.md and .env.example
docker build -t medrag-graph deploy/graphrag
```

---

## Testing

```bash
pytest -q                                                     # full suite, no network or model needed
python eval/run_answer_eval.py --label mylabel --backend pageindex   # answer quality (local model, dev data)
```
