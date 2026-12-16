# GraphRAG (Neo4j) engine: build and deploy

## What it is

An API-only engine. The backend sends a patient's PDFs; the engine reads them with local OCR and a local 7B model, both served by the separate **models container** (`medrag-models`), builds a knowledge graph per patient, and serves the patient's history summary and a chat about the records. The full contract, with examples, is at `/docs` (Swagger) on the running engine.

| Method and path | Purpose |
|---|---|
| `GET /health` | Liveness, engine, whether the model is loaded, queue length (no key needed) |
| `POST /patients/{patient_id}/documents` | Send one document: a PDF, a JPEG or PNG, or several files joined in order by repeating `file` (multipart `file` + `document_id`); answers 202 with a job |
| `GET /jobs/{job_id}` | Processing status of one document |
| `GET /patients/{patient_id}/documents` | The documents the engine holds for the patient |
| `GET /patients/{patient_id}/summary` | The patient's history summary over every processed document |
| `POST /patients/{patient_id}/chat` | Ask a question; the answer streams sentence by sentence (`text/event-stream`) |

## What is inside

- The API (`api/`), the shared code (`core/`, `pipeline/`, `services/`) and the GraphRAG backend (`graph_backend/`). There is no PageIndex code.
- **No models.** The LLM and the OCR run in the models container, reached at `MODEL_SERVER_URL`. Changing the model or giving it more CPU or a GPU redeploys that container only.
- Neo4j Community and its Java runtime, which run inside the container.
- **No patient data.** The image starts empty; `data/` holds only the normalization dictionaries.

## Build

```bash
docker build -t medrag-graph .
```

The build's last step (`scripts/check_image.py`) fails the build if any patient data or model got in, or if anything that must not ship is inside. Build the models container from its own folder (`medrag-models`).

## Run locally

```bash
docker network create medrag
docker run -d --name models --network medrag -e MODEL_SERVER_API_KEY=models-key medrag-models
docker run -p 8000:8000 --network medrag -e BACKEND_API_KEY=any-value \
  -e MODEL_SERVER_URL=http://models:9000 -e MODEL_SERVER_API_KEY=models-key medrag-graph
curl http://localhost:8000/health
```

Then open http://localhost:8000/docs, click **Authorize** and enter the same key.

## Deploy (Azure Container Apps or any container host)

- **Replicas: exactly one (min = max = 1).** Documents, jobs and the graph live inside the container, so a second replica would not see them.
- **Environment variables:**
  - `BACKEND_API_KEY` (**required**): the shared key every endpoint but `/health` checks in `X-API-Key`. The engine refuses to start without it. The backend sends the same value.
  - `MODEL_SERVER_URL` and `MODEL_SERVER_API_KEY` (**required**): the models container's address (internal to your network) and its key. The engine refuses to start without the address.
  - Nothing else. Neo4j's password is generated inside the container on first start, because Neo4j listens on 127.0.0.1 only. Setting `NEO4J_PASSWORD` overrides it on a fresh container.
- **Port:** 8000. **Health check:** `GET /health`. Ready in about 15 seconds (Neo4j starts first); `/health` shows `model_loaded` once the models container has loaded the LLM.
- **Memory:** about 2-3 GB (Neo4j about 1 GB) for the engine. The models container needs its own 7-8 GB (see its README).
- **Storage is ephemeral.** A restart or redeploy loses every processed document. `GET /patients/{patient_id}/documents` then returns an empty list and chat answers 409 `no_documents`: the backend sends the PDFs again. Store the summaries on the backend's side.
- **Speed on CPU (16 threads, measured with the models inside the engine, not yet re-measured with the separate models container):** a 36-40 page record, sent as 4 documents, took 56-65 minutes end to end: OCR about 5, the graph 31-38, the summary 19-21 (about 50 seconds per report). Answers took 1.5-2 minutes, with a median of 107 seconds to the first sentence.
