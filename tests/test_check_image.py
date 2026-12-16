"""ENGINE_API_PLAN §6.6: the image build's own check (scripts/check_image.py)."""

from scripts.check_image import api_answers, problems


def _shippable(root, models=False):
    (root / "data" / "normalization").mkdir(parents=True)
    (root / "data" / "normalization" / "oncology_terms.json").write_text("{}")
    if models:
        (root / "models").mkdir()
        (root / "models" / "one.gguf").write_text("")


def test_checks(tmp_path):
    _shippable(tmp_path)
    (tmp_path / "data" / "raw").mkdir()  # an empty folder is not data
    assert problems(tmp_path) == []

    for rel in ("data/evidence/patient_a.json", "data/graph/patient_a_summary.json", "data/manifests/x.json"):
        (tmp_path / rel).parent.mkdir(parents=True, exist_ok=True)
        (tmp_path / rel).write_text("[]")
    (tmp_path / "models").mkdir()
    (tmp_path / "models" / "two.gguf").write_text("")
    (tmp_path / "eval").mkdir()
    assert problems(tmp_path) == [
        "patient data must not ship: data/evidence/patient_a.json",
        "patient data must not ship: data/graph/patient_a_summary.json",
        "patient data must not ship: data/manifests/x.json",
        "models must not ship in an engine image: they run in the models container",
        "must not ship: eval",
    ]


def test_the_models_image_ships_exactly_one_gguf(tmp_path):
    _shippable(tmp_path, models=True)
    assert problems(tmp_path, "models") == []
    (tmp_path / "models" / "two.gguf").write_text("")
    assert problems(tmp_path, "models") == ["expected one GGUF, found ['one.gguf', 'two.gguf']"]


def test_the_installed_web_stack_answers_health(monkeypatch):
    monkeypatch.setenv("RAG_ENGINE", "pageindex")
    assert api_answers() == []
    assert api_answers("models") == []
