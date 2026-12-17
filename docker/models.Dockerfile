# syntax=docker/dockerfile:1
# Medical Records RAG — models image: the local LLM (llama.cpp GGUF) and the OCR (MinerU) behind
# model_server/ on port 9000. The engines reach it at MODEL_SERVER_URL.
#   docker build -f docker/models.Dockerfile -t medrag-models .                      # CPU
#   docker build -f docker/models.Dockerfile --build-arg DEVICE=cuda -t medrag-models-gpu .
# Size it at run time: CPU count and memory from the host (docker run --cpus/--memory, or
# docker-compose.yml), LOCAL_LLM_N_THREADS / LOCAL_LLM_N_GPU_LAYERS / FORCE_CPU in its environment.
ARG DEVICE=cpu

FROM python:3.11-slim AS device-cpu
# ponytail: pinned because torch 2.16 refuses MinerU's old-format OCR weights; re-test OCR before raising it.
ENV TORCH_PKGS="torch==2.15.0 torchvision==0.29.2" \
    TORCH_INDEX=https://download.pytorch.org/whl/cpu \
    LLAMA_INDEX=https://abetlen.github.io/llama-cpp-python/whl/cpu

# CUDA 12.4 runtime; the host needs an NVIDIA driver and the NVIDIA Container Toolkit.
FROM nvidia/cuda:12.4.1-runtime-ubuntu22.04 AS device-cuda
RUN apt-get update && apt-get install -y --no-install-recommends python3 python3-pip python-is-python3 \
    && rm -rf /var/lib/apt/lists/*
# The cu124 index stops at older torch releases, which still load those weights.
ENV TORCH_PKGS="torch torchvision" \
    TORCH_INDEX=https://download.pytorch.org/whl/cu124 \
    LLAMA_INDEX=https://abetlen.github.io/llama-cpp-python/whl/cu124

FROM device-${DEVICE}
ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    IMAGE_ROLE=models

# curl for the health check, build tools in case a dependency has no wheel for this Python,
# glib for OpenCV in the OCR engine
RUN apt-get update && apt-get install -y --no-install-recommends \
    curl build-essential cmake libglib2.0-0 \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app

COPY requirements-models.txt .
# --only-binary: PyPI's newer llama-cpp-python is source only and would compile without CUDA,
# so the GPU image's LLM would run on the CPU. The wheel index (0.3.19 at most) is used instead.
RUN pip install --no-cache-dir -U pip wheel && \
    pip install --no-cache-dir ${TORCH_PKGS} --index-url ${TORCH_INDEX} && \
    pip install --no-cache-dir -r requirements-models.txt --extra-index-url ${LLAMA_INDEX} \
        --only-binary llama-cpp-python

# magic-pdf's packaged OCR configs predate the PP-OCRv5 weights in models/OCR
COPY config/ocr_resources/ ./config/ocr_resources/
COPY scripts/install_ocr_resources.py ./scripts/
RUN python scripts/install_ocr_resources.py

# The weights in their own layer, cached across code edits. models.Dockerfile.dockerignore lets
# only the one GGUF the code defaults to through; to serve another, change both and LLM_MODEL.
COPY models/ ./models/

# Only what the model server imports
COPY core/ ./core/
COPY pipeline/ ./pipeline/
COPY model_server/ ./model_server/
COPY config/ ./config/
COPY scripts/check_image.py ./scripts/

RUN python scripts/check_image.py

EXPOSE 9000
HEALTHCHECK --interval=30s --timeout=10s --start-period=60s --retries=3 \
    CMD curl -f http://localhost:9000/health || exit 1

CMD ["sh", "-c", "exec uvicorn model_server.main:app --host 0.0.0.0 --port ${PORT:-9000}"]
