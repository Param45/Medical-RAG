# syntax=docker/dockerfile:1
# Medical Records RAG — Production Backend Dockerfile (Azure Container Deployment)
# One image per retrieval engine; RAG_ENGINE is required:
#   docker build --build-arg RAG_ENGINE=graph     -t medrag-graph .
#   docker build --build-arg RAG_ENGINE=pageindex -t medrag-pageindex .
FROM python:3.11-slim

# Prevent Python from writing .pyc files and enable unbuffered output
ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PORT=8000 \
    LOCAL_LLM_N_CTX=8192

# Install Linux system dependencies (Poppler for PDF rendering, build tools for local LLM,
# glib for OpenCV in the OCR engine)
RUN apt-get update && apt-get install -y --no-install-recommends \
    poppler-utils \
    curl \
    build-essential \
    cmake \
    libglib2.0-0 \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app

# Install Python backend dependencies
COPY requirements-backend.txt .

# Install dependencies, fetching pre-built CPU wheels for llama-cpp-python to accelerate build.
# CPU-only torch goes first: the OCR engine needs torch, and the default PyPI build
# would pull several GB of CUDA libraries this CPU container never uses.
RUN pip install --no-cache-dir -U pip wheel && \
    pip install --no-cache-dir torch torchvision --index-url https://download.pytorch.org/whl/cpu && \
    pip install --no-cache-dir -r requirements-backend.txt --extra-index-url https://abetlen.github.io/llama-cpp-python/whl/cpu

# magic-pdf's packaged OCR configs predate the PP-OCRv5 weights in models/OCR
COPY ocr_resources/ ./ocr_resources/
COPY scripts/install_ocr_resources.py ./scripts/
RUN python scripts/install_ocr_resources.py

# Copy heavy model weights first into their own dedicated layer (cached across code edits)
COPY models/ ./models/

# Engine selection, declared after the heavy layers so both images share their cache
ARG RAG_ENGINE
RUN case "$RAG_ENGINE" in graph|pageindex) ;; *) echo "Build with --build-arg RAG_ENGINE=graph or RAG_ENGINE=pageindex" >&2; exit 1 ;; esac
ENV RAG_ENGINE=${RAG_ENGINE}

# Copy application source code and pre-indexed data structures (models/ already has its own layer)
COPY --exclude=models . .

# Ensure data directories exist with proper write permissions for ephemeral processing
RUN mkdir -p /app/data/raw /app/data/pages /app/data/ocr /app/data/reports /app/data/evidence /app/data/pageindex /app/models

# Expose backend service port
EXPOSE 8000

# Health check probe
HEALTHCHECK --interval=30s --timeout=10s --start-period=60s --retries=3 \
    CMD curl -f http://localhost:8000/health || exit 1

# Start FastAPI server
CMD ["uvicorn", "api.main:app", "--host", "0.0.0.0", "--port", "8000"]
