"""scripts/split_engines.py: each engine's deploy folder holds its own backend and data only."""

import json

from scripts.split_engines import COMMON, ENGINE_DATA, build


def _project(root):
    for rel in COMMON + ENGINE_DATA["graph"] + ENGINE_DATA["pageindex"]:
        if "." in rel.rsplit("/", 1)[-1]:
            (root / rel).parent.mkdir(parents=True, exist_ok=True)
            (root / rel).write_text(json.dumps([1]) if rel.endswith(".json") else "x")
        else:
            (root / rel).mkdir(parents=True, exist_ok=True)
            (root / rel / "f.py").write_text("x")
    for rel in ("graph_backend/retrieve.py", "pageindex_backend/retrieve.py", "frontend/__pycache__/a.pyc",
                "services/temp_session.py", "data/pages/temp_0123456789ab/page_1.png",
                "frontend/.streamlit/secrets.toml", "data/evidence/patient_a.json", "data/evidence/patient_b.json",
                "data/evidence/temp_0123456789ab.json"):
        (root / rel).parent.mkdir(parents=True, exist_ok=True)
        (root / rel).write_text(json.dumps([1]))
    (root / "deploy_docs").mkdir(parents=True)
    for name in ("graphrag", "pageindex"):
        for doc in (f"DEPLOY_{name}.md", f"FRONTEND_CHANGES_{name}.md", f"env_{name}.example"):
            (root / "deploy_docs" / doc).write_text(doc)
    (root / "Dockerfile").write_text("# x\nARG RAG_ENGINE\nFROM engine-${RAG_ENGINE}\n")


def test_each_folder_holds_its_engine_only(tmp_path):
    _project(tmp_path)
    g = build("graph", tmp_path)
    p = build("pageindex", tmp_path)

    assert (g / "graph_backend/retrieve.py").exists() and not (g / "pageindex_backend").exists()
    assert (p / "pageindex_backend/retrieve.py").exists() and not (p / "graph_backend").exists()
    assert (g / "data/graph/patient_a_triples.json").exists() and not (g / "data/pageindex").exists()
    assert (p / "data/pageindex/patient_a.json").exists() and not (p / "data/graph/patient_a_triples.json").exists()
    assert "ARG RAG_ENGINE=graph\n" in (g / "Dockerfile").read_text()
    assert (p / "FRONTEND_CHANGES.md").read_text() == "FRONTEND_CHANGES_pageindex.md"
    # never shipped: caches, Streamlit secrets, upload-session leftovers
    assert not list(g.rglob("__pycache__")) and not list(g.rglob(".streamlit"))
    assert [f.name for f in g.rglob("temp_*")] == ["temp_session.py"]  # module kept, sessions not

    # a re-run removes what the project no longer has
    (tmp_path / "graph_backend/retrieve.py").unlink()
    build("graph", tmp_path)
    assert not (g / "graph_backend/retrieve.py").exists()
