# Making the frontend GraphRAG-only

Today one Streamlit app (`frontend/app.py`) serves both engines. A small entry file picks the engine by setting `RAG_ENGINE`: `frontend/app_graph.py` or `frontend/app_pageindex.py`. The app then branches on `get_engine()` in about ten places. This guide lists what to change so this folder's frontend is GraphRAG only.

The app already works unchanged as a GraphRAG frontend through `frontend/app_graph.py`. Step 1 is the only one needed to deploy. Steps 3–6 remove the PageIndex code paths, so nothing in the UI refers to the other engine.

Line numbers refer to `frontend/app.py` as generated; each step also names the function, in case the lines have moved.

## 1. Deploy settings (required)

- **Deploy from the main project's GitHub repository, not from this folder.** Streamlit Community Cloud deploys from a GitHub repository, and this folder is generated, gitignored and holds a 4.4 GB model, over GitHub's 100 MB file limit. Both frontends can be deployed from the same repository, one Streamlit app each, told apart by the main file below.
- **Streamlit Community Cloud, "Main file path":** `frontend/app_graph.py`.
- **Secrets** (Streamlit's secrets box, or environment variables when run elsewhere):
  - `BACKEND_API_URL`: the GraphRAG backend's URL, e.g. `https://<your-app>.azurecontainerapps.io`.
  - `BACKEND_API_KEY`: only if the backend sets one; the same value.
- The frontend's dependencies are `frontend/requirements.txt`. The app also imports three light modules from `core/` (`engine.py`, `patients.py`, `device_utils.py`), so the deployed repository must contain `core/` as well as `frontend/`.

## 2. Only for a frontend in its own repository: remove the other entry file

Skip this step while both apps deploy from the main repository: the other app needs `frontend/app_pageindex.py`.

If this engine's frontend gets its own repository (`frontend/` and `core/` only), delete `frontend/app_pageindex.py` there. Started through it, this app would talk to this backend while claiming to be the other engine, and every question would be rejected (the backend answers only for its own engine, HTTP 400).

Steps 3–5 change `frontend/app.py`, which both apps share. Make them only in such a separate copy; in the shared repository, either app would lose the other engine's screens.

## 3. Pin the engine in `app.py`

Replace the engine lookup with constants, so the UI cannot show the other engine:

- Line 36: replace `from core.engine import ENGINE_LABELS, get_engine` with:

  ```python
  ENGINE = "graph"
  ENGINE_LABEL = "GraphRAG (Neo4j)"
  ```

- Then replace each use:

  | Line | Function | Today | Change to |
  |---|---|---|---|
  | 730 | `render_sidebar` | `ENGINE_LABELS[get_engine()]` | `ENGINE_LABEL` |
  | 741 | `render_sidebar` | `if get_engine() == "graph" and any(...)` | `if any(...)` |
  | 874 | chat history | `ENGINE_LABELS.get(backend_used, backend_used)` | `ENGINE_LABEL` |
  | 896 | query handler | `backend = get_engine()` | `backend = ENGINE` |
  | 908 | query handler | `ENGINE_LABELS[backend]` | `ENGINE_LABEL` |
  | 1189 | `main` | `ENGINE_LABELS[get_engine()]` | `ENGINE_LABEL` |

- Keep `frontend/app_graph.py` as the entry file. It still sets `RAG_ENGINE=graph`, which the backend modules read in local-direct mode (no `BACKEND_API_URL` set).

## 4. Drop the PageIndex branches in the upload tab (`render_user_report_tab`)

- Line 963: delete `is_graph = get_engine() == "graph"`, and in each place below keep only the GraphRAG side.
- Lines 964–968: `index_desc` becomes `"GraphRAG nodes are saved to an isolated local sandbox Neo4j instance"`.
- Lines 1048–1051: keep only `index_label, index_value, index_sub = "NEO4J TRIPLES", summary.get("triples_written", "—"), "Sandbox: local Neo4j"`.
- Line 1122: the pipeline step name becomes `Neo4j Sandbox`.
- Line 1143: the button help ends with `Temporary Neo4j Graph`.

## 5. Text

- Lines 6–7 (module docstring): say the app is the GraphRAG frontend, launched through `frontend/app_graph.py`.
- Line 960 (`render_user_report_tab` docstring): drop "or a PageIndex tree".

## 6. Check

```bash
BACKEND_API_URL=http://localhost:8000 streamlit run frontend/app_graph.py
```

With the GraphRAG container running locally (see `DEPLOY.md`), check four things:

- the sidebar and the header show "GraphRAG (Neo4j)";
- a question on Patient A is answered with citations;
- an uploaded PDF shows "NEO4J TRIPLES" and the "Isolated Sandbox: local Neo4j" badge;
- "End Session & Purge Report" clears the session.

Then search the frontend for anything left over:

```bash
grep -n -i "pageindex\|get_engine\|ENGINE_LABELS" frontend/*.py
```

It should find nothing.
