# Making the frontend PageIndex-only

Today one Streamlit app (`frontend/app.py`) serves both engines. A small entry file picks the engine by setting `RAG_ENGINE`: `frontend/app_graph.py` or `frontend/app_pageindex.py`. The app then branches on `get_engine()` in about ten places. This guide lists what to change so this folder's frontend is PageIndex only.

The app already works unchanged as a PageIndex frontend through `frontend/app_pageindex.py`. Step 1 is the only one needed to deploy. Steps 3–6 remove the GraphRAG and Neo4j code paths, so nothing in the UI refers to the other engine.

Line numbers refer to `frontend/app.py` as generated; each step also names the function, in case the lines have moved.

## 1. Deploy settings (required)

- **Deploy from the main project's GitHub repository, not from this folder.** Streamlit Community Cloud deploys from a GitHub repository, and this folder is generated, gitignored and holds a 4.4 GB model, over GitHub's 100 MB file limit. Both frontends can be deployed from the same repository, one Streamlit app each, told apart by the main file below.
- **Streamlit Community Cloud, "Main file path":** `frontend/app_pageindex.py`.
- **Secrets** (Streamlit's secrets box, or environment variables when run elsewhere):
  - `BACKEND_API_URL`: the PageIndex backend's URL, e.g. `https://<your-app>.azurecontainerapps.io`.
  - `BACKEND_API_KEY`: only if the backend sets one; the same value.
- The frontend's dependencies are `frontend/requirements.txt`. The app also imports three light modules from `core/` (`engine.py`, `patients.py`, `device_utils.py`), so the deployed repository must contain `core/` as well as `frontend/`.

## 2. Only for a frontend in its own repository: remove the other entry file

Skip this step while both apps deploy from the main repository: the other app needs `frontend/app_graph.py`.

If this engine's frontend gets its own repository (`frontend/` and `core/` only), delete `frontend/app_graph.py` there. Started through it, this app would talk to this backend while claiming to be the other engine, and every question would be rejected (the backend answers only for its own engine, HTTP 400).

Steps 3–5 change `frontend/app.py`, which both apps share. Make them only in such a separate copy; in the shared repository, either app would lose the other engine's screens.

## 3. Pin the engine in `app.py`

Replace the engine lookup with constants, so the UI cannot show the other engine:

- Line 36: replace `from core.engine import ENGINE_LABELS, get_engine` with:

  ```python
  ENGINE = "pageindex"
  ENGINE_LABEL = "PageIndex (Tree Index)"
  ```

- Then replace each use:

  | Line | Function | Today | Change to |
  |---|---|---|---|
  | 730 | `render_sidebar` | `ENGINE_LABELS[get_engine()]` | `ENGINE_LABEL` |
  | 874 | chat history | `ENGINE_LABELS.get(backend_used, backend_used)` | `ENGINE_LABEL` |
  | 896 | query handler | `backend = get_engine()` | `backend = ENGINE` |
  | 908 | query handler | `ENGINE_LABELS[backend]` | `ENGINE_LABEL` |
  | 1189 | `main` | `ENGINE_LABELS[get_engine()]` | `ENGINE_LABEL` |

- Keep `frontend/app_pageindex.py` as the entry file. It still sets `RAG_ENGINE=pageindex`, which the backend modules read in local-direct mode (no `BACKEND_API_URL` set).

## 4. Remove the Neo4j parts

- **Sidebar badge** (`render_sidebar`, lines 740–749): delete the whole `if get_engine() == "graph" and any(...)` block that shows "Isolated Sandbox: local Neo4j". It never shows in this build.
- **Upload tab** (`render_user_report_tab`):
  - Line 963: delete `is_graph = get_engine() == "graph"`, and in each place below keep only the PageIndex side.
  - Lines 964–968: `index_desc` becomes `"the hierarchical reasoning tree is saved to a temporary PageIndex file"`.
  - Lines 1048–1051: keep only `index_label, index_value, index_sub = "PAGEINDEX TREE", "Ready" if summary.get("pageindex_ready") else "—", "Reasoning Tree"`.
  - Line 1122: the pipeline step name becomes `Reasoning Tree`.
  - Line 1143: the button help ends with `PageIndex Tree`.
  - Line 1068: the "End Session & Purge Report" help text says "graph records"; say "index records".
- **Styles** (`CUSTOM_CSS`, around line 170): `--graph-indigo` and `--graph-indigo-glow` are colour names only and are still used by other cards. Rename them if you like (e.g. `--accent-indigo`), everywhere they are used.

## 5. Text

- Lines 6–7 (module docstring): say the app is the PageIndex frontend, launched through `frontend/app_pageindex.py`.
- Line 960 (`render_user_report_tab` docstring): drop "an isolated local sandbox Neo4j instance for GraphRAG, or".

## 6. Check

```bash
BACKEND_API_URL=http://localhost:8000 streamlit run frontend/app_pageindex.py
```

With the PageIndex container running locally (see `DEPLOY.md`), check four things:

- the sidebar and the header show "PageIndex (Tree Index)";
- a question on Patient A is answered with citations;
- an uploaded PDF shows "PAGEINDEX TREE: Ready", with no Neo4j badge;
- "End Session & Purge Report" clears the session.

Then search the frontend for anything left over:

```bash
grep -n -i "neo4j\|graph\|get_engine\|ENGINE_LABELS" frontend/*.py
```

It should find only the renamed colour names, if you kept them.
