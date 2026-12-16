# Models container (LLM + OCR): build and deploy

## What it is

The models both engines call: the local 7B language model (Qwen2.5-7B-Instruct, llama.cpp) and the bilingual OCR (MinerU's PaddleOCR), behind a small HTTP API on port 9000. The GraphRAG and PageIndex engines hold no models; they reach this container at `MODEL_SERVER_URL`. Changing the model, or giving it more CPUs or a GPU, redeploys this container only.

| Method and path | Purpose |
|---|---|
| `GET /health` | Liveness, whether the LLM is loaded, the model file, the device (no key needed) |
| `POST /llm/chat` | One LLM call: `{messages, system, json_schema, repeat_penalty, stream}` |
| `POST /ocr?lang=en\|hi` | OCR of one page image (PNG/JPEG bytes) |

Every endpoint but `/health` needs the `X-API-Key` header (`MODEL_SERVER_API_KEY`).

## What is inside

- `model_server/` and the code it runs (`core/`, `pipeline/`), the same code the engines used to run in-process.
- The model `models/Qwen2.5-7B-Instruct-Q4_K_M.gguf` and the OCR weights (`models/OCR`, `models/Layout`), once downloaded (see Build). They are not in the repository.
- **No patient data.** It keeps nothing: each call's text or image is processed and forgotten.

## Build

Download the weights first (about 4.6 GB, from Hugging Face), then build for CPU or for an NVIDIA GPU:

```bash
pip install huggingface_hub
python scripts/download_models.py --all
docker build -t medrag-models .                              # CPU
docker build --build-arg DEVICE=cuda -t medrag-models-gpu .  # NVIDIA GPU (CUDA 12.4)
```

To serve another GGUF, put it in `models/`, let it through `.dockerignore`, rebuild and set `LLM_MODEL`.

## Run locally

```bash
docker run -d --name models -p 9000:9000 --cpus 8 --memory 8g -e MODEL_SERVER_API_KEY=models-key medrag-models
docker run -d --name models -p 9000:9000 --gpus all -e MODEL_SERVER_API_KEY=models-key medrag-models-gpu
curl http://localhost:9000/health
```

## Deploy

- **Reach it from the engines only** (an internal address). It answers with patient text.
- **Environment variables:** `MODEL_SERVER_API_KEY` (**required**; the engines send the same value). The rest are in `.env.example` with their defaults.
- **Sizing:** the CPU limit sets the LLM's threads unless `LOCAL_LLM_N_THREADS` says otherwise. On a GPU host the LLM offloads every layer (`LOCAL_LLM_N_GPU_LAYERS` to change); the OCR is set to CUDA mode when a GPU is detected (not yet measured on a GPU). Resize by changing the container's CPUs, memory or GPU and restarting it; the engines need no change.
- **Memory:** about 7-8 GB on CPU: the 7B model about 5 GB, OCR 1-2 GB.
- **Port:** 9000. **Health check:** `GET /health`. The LLM loads in the background after start (1-5 minutes on CPU); `model_loaded` turns true.
- **Replicas:** one serves one call at a time per model. Both engines may share it; their calls then take turns.
