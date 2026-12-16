# syntax=docker/dockerfile:1
# Medical Records RAG — engine image. No models inside: the LLM and
# the OCR run in the models container (docker/models.Dockerfile), reached at MODEL_SERVER_URL,
# so a model change or more CPU/GPU redeploys that container only.
# One image per retrieval engine; RAG_ENGINE is required:
#   docker build --build-arg RAG_ENGINE=graph     -t medrag-graph .
#   docker build --build-arg RAG_ENGINE=pageindex -t medrag-pageindex .
# A missing or misspelled RAG_ENGINE fails at the final FROM (no stage "engine-<value>").
ARG RAG_ENGINE

FROM python:3.11-slim AS base

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    IMAGE_ROLE=engine

# Poppler renders PDF pages; curl serves the health check.
RUN apt-get update && apt-get install -y --no-install-recommends \
    poppler-utils \
    curl \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app

COPY requirements-backend.txt .
RUN pip install --no-cache-dir -U pip wheel && \
    pip install --no-cache-dir -r requirements-backend.txt

# GraphRAG only: Neo4j Community and its Java runtime, taken from the official image.
# One instance runs inside the container (docker/entrypoint.sh).
FROM base AS engine-graph
COPY --from=neo4j:5.26.0-community /opt/java/openjdk /opt/java/openjdk
COPY --from=neo4j:5.26.0-community /var/lib/neo4j /opt/neo4j
# The app's Neo4j address defaults to this instance; its password is made at first start.
ENV JAVA_HOME=/opt/java/openjdk \
    NEO4J_HOME=/opt/neo4j \
    PATH="/opt/neo4j/bin:/opt/java/openjdk/bin:${PATH}"

FROM base AS engine-pageindex

# Engine selection, after the heavy layers so both images share the base stage's cache
FROM engine-${RAG_ENGINE}
ARG RAG_ENGINE
ENV RAG_ENGINE=${RAG_ENGINE}

# Application code. No patient data: the image starts empty, and documents sent to it are kept
# in DATA_DIR (default /app/data) until the container is replaced. .dockerignore keeps the
# models out of this build.
COPY --exclude=model_server . .

# Fail the build if patient data or a model got in
RUN python scripts/check_image.py

EXPOSE 8000

# Health check probe (start period covers the Neo4j start)
HEALTHCHECK --interval=30s --timeout=10s --start-period=180s --retries=3 \
    CMD curl -f http://localhost:8000/health || exit 1

# Start the bundled Neo4j (GraphRAG build only), then the FastAPI server.
# Run through sh so a checkout without the executable bit still works.
CMD ["sh", "/app/docker/entrypoint.sh"]
