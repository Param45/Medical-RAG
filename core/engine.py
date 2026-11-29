"""
Medical Records RAG — Retrieval Engine Selection

Each deployment serves exactly one engine, chosen by the RAG_ENGINE environment
variable: 'graph' (GraphRAG on Neo4j) or 'pageindex' (PageIndex reasoning tree).
The frontend entry points (frontend/app_graph.py, frontend/app_pageindex.py) and the Docker build arg
set it; nothing else picks an engine.
"""

import os

ENGINE_LABELS = {
    "graph": "GraphRAG (Neo4j)",
    "pageindex": "PageIndex (Tree Index)",
}


def get_engine() -> str:
    """Returns the engine this deployment serves; raises if RAG_ENGINE is unset or unknown."""
    engine = os.getenv("RAG_ENGINE", "").strip().lower()
    if engine not in ENGINE_LABELS:
        raise RuntimeError(
            f"RAG_ENGINE must be 'graph' or 'pageindex' (got {engine!r}). "
            "Run frontend/app_graph.py / frontend/app_pageindex.py, or build the image with --build-arg RAG_ENGINE=..."
        )
    return engine


def neo4j_enabled() -> bool:
    """False only in the PageIndex build, which must never read or write Neo4j."""
    return os.getenv("RAG_ENGINE", "").strip().lower() != "pageindex"
