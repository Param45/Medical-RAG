import pytest


@pytest.fixture(autouse=True)
def no_paid_azure_ocr(monkeypatch):
    """
    Some tests run the real pipeline over the real dataset; with the Azure OCR key from .env
    they would send the persistent PDFs to a paid service. Empty strings, not delenv:
    load_dotenv() runs again at call time and refills only variables that are absent.
    """
    monkeypatch.setenv("AZURE_OCR_BASE_URL", "")
    monkeypatch.setenv("AZURE_OCR_API_KEY", "")
