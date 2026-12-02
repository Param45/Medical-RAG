# syntax=docker/dockerfile:1
# Medical Records RAG — Production Backend Dockerfile (Azure Container Deployment)
# One image per retrieval engine; RAG_ENGINE is required:
#   docker build --build-arg RAG_ENGINE=graph     -t medrag-graph .
#   docker build --build-arg RAG_ENGINE=pageindex -t medrag-pageindex .
# A missing or misspelled RAG_ENGINE fails at the final FROM (no stage "engine-<value>").
ARG RAG_ENGINE

FROM python:3.11-slim AS base

# Prevent Python from writing .pyc files and enable unbuffered output.
# The local GGUF model answers every query and the upload sandbox.
ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PORT=8000 \
    LOCAL_LLM_N_CTX=8192 \
    LLM_PROVIDER=local \
    ALLOW_EXTERNAL_APIS=false \
    LLM_MODEL=Qwen2.5-7B-Instruct-Q4_K_M.gguf \
    LOCAL_MODEL_PATH=models/Qwen2.5-7B-Instruct-Q4_K_M.gguf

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
COPY config/ocr_resources/ ./config/ocr_resources/
COPY scripts/install_ocr_resources.py ./scripts/
RUN python scripts/install_ocr_resources.py

# Copy heavy model weights first into their own dedicated layer (cached across code edits)
COPY models/ ./models/

# GraphRAG only: Neo4j Community and its Java runtime, taken from the official image.
# It runs two local instances (docker/entrypoint.sh) instead of a cloud database.
FROM base AS engine-graph
COPY --from=neo4j:5.26.0-community /opt/java/openjdk /opt/java/openjdk
COPY --from=neo4j:5.26.0-community /var/lib/neo4j /opt/neo4j
ENV JAVA_HOME=/opt/java/openjdk \
    NEO4J_HOME=/opt/neo4j \
    PATH="/opt/neo4j/bin:/opt/java/openjdk/bin:${PATH}" \
    NEO4J_URI=bolt://localhost:7687 \
    NEO4J_USERNAME=neo4j \
    TEMP_NEO4J_URI=bolt://localhost:7688 \
    TEMP_NEO4J_USERNAME=neo4j

FROM base AS engine-pageindex

# Engine selection, after the heavy layers so both images share the base stage's cache
FROM engine-${RAG_ENGINE}
ARG RAG_ENGINE
ENV RAG_ENGINE=${RAG_ENGINE}

# Copy application source code and pre-indexed data structures (models/ already has its own layer).
# data/graph/ holds the extracted triples the GraphRAG image loads into its Neo4j at startup.
COPY --exclude=models . .

# Ensure data directories exist with proper write permissions for ephemeral processing
RUN mkdir -p /app/data/raw /app/data/pages /app/data/ocr /app/data/reports /app/data/evidence /app/data/pageindex /app/data/graph /app/models

# Fail the build if the persistent data is missing or a WS8 rule is broken (QUALITY_PLAN item 35)
RUN python scripts/check_image.py

# Expose backend service port
EXPOSE 8000

# Health check probe (start period covers Neo4j startup plus the graph load)
HEALTHCHECK --interval=30s --timeout=10s --start-period=180s --retries=3 \
    CMD curl -f http://localhost:8000/health || exit 1

# Start the bundled Neo4j (GraphRAG build only), then the FastAPI server.
# Run through sh so a checkout without the executable bit still works.
CMD ["sh", "/app/docker/entrypoint.sh"]
