"""GraphRAG-only frontend: `streamlit run app_graph.py` (Streamlit Cloud main file)."""

import os

os.environ["RAG_ENGINE"] = "graph"

import app

app.main()
