"""Item 35: the image build's own check (scripts/check_image.py)."""

import json

from scripts.check_image import PATIENTS, problems


def _shippable(root):
    for p in PATIENTS:
        for rel in (f"data/evidence/{p}.json", f"data/graph/{p}_summary.json",
                    f"data/graph/{p}_triples.json", f"data/pageindex/{p}.json"):
            (root / rel).parent.mkdir(parents=True, exist_ok=True)
            (root / rel).write_text(json.dumps([{"x": 1}]), encoding="utf-8")
    (root / "models").mkdir()
    (root / "models" / "one.gguf").write_text("")


def test_checks(tmp_path, monkeypatch):
    monkeypatch.setenv("ALLOW_EXTERNAL_APIS", "false")
    monkeypatch.setattr("importlib.util.find_spec", lambda name: None)
    _shippable(tmp_path)
    assert problems(tmp_path, "graph") == [] and problems(tmp_path, "pageindex") == []

    (tmp_path / "data/graph/patient_b_triples.json").write_text("[]")
    (tmp_path / "models" / "two.gguf").write_text("")
    (tmp_path / "eval").mkdir()
    found = problems(tmp_path, "graph")
    assert any("patient_b_triples" in f for f in found)
    assert any("one GGUF" in f for f in found) and any("eval" in f for f in found)
    assert problems(tmp_path, "pageindex") == [f for f in found if "triples" not in f]
