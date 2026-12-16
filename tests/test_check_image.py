"""ENGINE_API_PLAN §6.6: the image build's own check (scripts/check_image.py)."""

from scripts.check_image import api_answers, problems


def _shippable(root):
    (root / "data" / "normalization").mkdir(parents=True)
    (root / "data" / "normalization" / "oncology_terms.json").write_text("{}")
    (root / "models").mkdir()
    (root / "models" / "one.gguf").write_text("")


def test_checks(tmp_path, monkeypatch):
    monkeypatch.setenv("ALLOW_EXTERNAL_APIS", "false")
    monkeypatch.setattr("importlib.util.find_spec", lambda name: None)
    _shippable(tmp_path)
    (tmp_path / "data" / "raw").mkdir()  # an empty folder is not data
    assert problems(tmp_path) == []

    for rel in ("data/evidence/patient_a.json", "data/graph/patient_a_summary.json", "data/manifests/x.json"):
        (tmp_path / rel).parent.mkdir(parents=True, exist_ok=True)
        (tmp_path / rel).write_text("[]")
    (tmp_path / "models" / "two.gguf").write_text("")
    (tmp_path / "eval").mkdir()
    monkeypatch.setenv("ALLOW_EXTERNAL_APIS", "true")
    assert problems(tmp_path) == [
        "patient data must not ship: data/evidence/patient_a.json",
        "patient data must not ship: data/graph/patient_a_summary.json",
        "patient data must not ship: data/manifests/x.json",
        "ALLOW_EXTERNAL_APIS is on",
        "expected one GGUF, found ['one.gguf', 'two.gguf']",
        "must not ship: eval",
    ]


def test_the_installed_web_stack_answers_health(monkeypatch):
    monkeypatch.setenv("RAG_ENGINE", "pageindex")
    assert api_answers() == []
