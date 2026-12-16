"""scripts/split_engines.py: each engine's deploy folder holds its own backend and no patient data."""

import json

from scripts.split_engines import COMMON, MODELS, build


def _project(root):
    for rel in COMMON + MODELS:
        if "." in rel.rsplit("/", 1)[-1]:
            (root / rel).parent.mkdir(parents=True, exist_ok=True)
            (root / rel).write_text("x")
        else:
            (root / rel).mkdir(parents=True, exist_ok=True)
            (root / rel / "f.py").write_text("x")
    for rel in ("graph_backend/retrieve.py", "pageindex_backend/retrieve.py", "services/__pycache__/a.pyc",
                "data/evidence/patient_a.json", "data/pageindex/patient_a.json", "data/graph/patient_a_triples.json",
                "data/manifests/7f3c9a2e-1b4d-4c8e-9a0f-123456789abc.json"):
        (root / rel).parent.mkdir(parents=True, exist_ok=True)
        (root / rel).write_text(json.dumps([1]))
    (root / "deploy_docs").mkdir(parents=True)
    for name in ("graphrag", "pageindex", "models"):
        for doc in (f"DEPLOY_{name}.md", f"env_{name}.example"):
            (root / "deploy_docs" / doc).write_text(doc)
    (root / "deploy_docs" / "gitignore").write_text("models/")
    (root / "Dockerfile").write_text("# x\nARG RAG_ENGINE\nFROM engine-${RAG_ENGINE}\n")
    (root / "docker/models.Dockerfile").write_text("models dockerfile")
    (root / "docker/models.Dockerfile.dockerignore").write_text("models ignore")


def test_each_folder_holds_its_engine_only(tmp_path):
    _project(tmp_path)
    g = build("graph", tmp_path)
    p = build("pageindex", tmp_path)

    assert (g / "graph_backend/retrieve.py").exists() and not (g / "pageindex_backend").exists()
    assert (p / "pageindex_backend/retrieve.py").exists() and not (p / "graph_backend").exists()
    for folder in (g, p):
        data = {f.relative_to(folder).as_posix() for f in (folder / "data").rglob("*") if f.is_file()}
        assert data == {"data/normalization/f.py"}  # no patient data
        assert not list(folder.rglob("__pycache__"))
    assert "ARG RAG_ENGINE=graph\n" in (g / "Dockerfile").read_text()
    assert (p / "README.md").read_text() == "DEPLOY_pageindex.md"
    assert (p / ".gitignore").exists()

    # a re-run removes what the project no longer has, and keeps the folder's own repository
    (g / ".git").mkdir()
    (g / ".git/HEAD").write_text("x")
    (tmp_path / "graph_backend/retrieve.py").unlink()
    build("graph", tmp_path)
    assert not (g / "graph_backend/retrieve.py").exists()
    assert (g / ".git/HEAD").exists()


def test_only_the_models_folder_holds_weights(tmp_path):
    _project(tmp_path)
    g, m = build("graph", tmp_path), build("models", tmp_path)
    assert not (g / "models").exists() and not (g / "model_server").exists()
    assert (m / "models/OCR/f.py").exists() and (m / "model_server/f.py").exists()
    assert not (m / "api").exists() and not (m / "graph_backend").exists()
    assert (m / "Dockerfile").read_text() == "models dockerfile"
    assert (m / ".dockerignore").read_text() == "models ignore"
    assert (m / "README.md").read_text() == "DEPLOY_models.md"
