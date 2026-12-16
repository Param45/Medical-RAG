# PageIndex engine: build and deploy

## What it is

An API-only engine. The backend sends a patient's PDFs; the engine reads them with local OCR and a local 7B model on CPU, builds a tree of the patient's reports, and serves the patient's history summary and a chat about the records. The full contract, with examples, is at `/docs` (Swagger) on the running engine.

| Method and path | Purpose |
|---|---|
| `GET /health` | Liveness, engine, whether the model is loaded, queue length (no key needed) |
| `POST /patients/{patient_id}/documents` | Send one document: a PDF, a JPEG or PNG, or several files joined in order by repeating `file` (multipart `file` + `document_id`); answers 202 with a job |
| `GET /jobs/{job_id}` | Processing status of one document |
| `GET /patients/{patient_id}/documents` | The documents the engine holds for the patient |
| `GET /patients/{patient_id}/summary` | The patient's history summary over every processed document |
| `POST /patients/{patient_id}/chat` | Ask a question; the answer streams sentence by sentence (`text/event-stream`) |

## What is inside

- The API (`api/`), the shared code (`core/`, `pipeline/`, `services/`) and the PageIndex backend (`pageindex_backend/`). There is no GraphRAG code and no Neo4j.
- The local model `models/Qwen2.5-7B-Instruct-Q4_K_M.gguf` and the OCR weights (`models/OCR`, `models/Layout`), once downloaded (see Build). They are not in the repository.
- **No patient data.** The image starts empty; `data/` holds only the normalization dictionaries.

## Build

Download the model weights first (about 4.6 GB, from Hugging Face), then build:

```bash
pip install huggingface_hub
python scripts/download_models.py --all
docker build -t medrag-pageindex .
```

The build's last step (`scripts/check_image.py`) fails the build if any patient data got in, if external APIs are on, or if anything that must not ship is inside.

## Run locally

```bash
docker run -p 8000:8000 -e BACKEND_API_KEY=any-value medrag-pageindex
curl http://localhost:8000/health
```

Then open http://localhost:8000/docs, click **Authorize** and enter the same key.

## Deploy (Azure Container Apps or any container host)

- **Replicas: exactly one (min = max = 1).** Documents, jobs and the trees live inside the container, so a second replica would not see them.
- **Environment variables:**
  - `BACKEND_API_KEY` (**required**): the shared key every endpoint but `/health` checks in `X-API-Key`. The engine refuses to start without it. The backend sends the same value.
  - Nothing else; everything has a default in the code.
  - Give the container no `LLM_API_KEY` or `AZURE_OCR_*`. The image refuses external calls anyway.
- **Port:** 8000. **Health check:** `GET /health`. Ready in seconds; the model loads in the background after that, and `/health` shows `model_loaded`.
- **Memory:** plan for about 7 GB: the 7B model takes about 5 GB, and OCR about 1-2 GB while a document is read. The measured peak was 5.8 GiB.
- **Storage is ephemeral.** A restart or redeploy loses every processed document. `GET /patients/{patient_id}/documents` then returns an empty list and chat answers 409 `no_documents`: the backend sends the PDFs again. Store the summaries on the backend's side.
- **Speed on CPU (16 threads):** a 36-40 page record, sent as 4 documents, took 39-44 minutes end to end: OCR about 5, the tree 15-17, the summary 19-21 (about 50 seconds per report). Answers took 2-3 minutes, with a median of 167 seconds to the first sentence.
