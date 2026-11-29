"""PageIndex-only frontend: `streamlit run frontend/app_pageindex.py` (Streamlit Cloud main file)."""

import os

os.environ["RAG_ENGINE"] = "pageindex"

import app

app.main()
