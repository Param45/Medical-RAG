import pytest


@pytest.fixture(autouse=True)
def models_in_process(monkeypatch):
    """Tests run the models in-process (or mock them), never against a models container from .env."""
    monkeypatch.setenv("MODEL_SERVER_URL", "")
