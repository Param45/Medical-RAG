"""HTTP client for the models container (model_server/), used when MODEL_SERVER_URL is set."""

import os
from typing import Any, Dict, Iterator, List, Optional

import requests

# Generous: one CPU answer or extraction call can take minutes, and the server serves one call at a time.
TIMEOUT_S = float(os.getenv("MODEL_SERVER_TIMEOUT") or 1800)


def model_server_url() -> str:
    return (os.getenv("MODEL_SERVER_URL") or "").strip().rstrip("/")


def _headers() -> Dict[str, str]:
    return {"X-API-Key": os.getenv("MODEL_SERVER_API_KEY") or ""}


def _post(path: str, headers: Optional[Dict[str, str]] = None, **kwargs: Any) -> requests.Response:
    resp = requests.post(f"{model_server_url()}{path}", headers={**_headers(), **(headers or {})},
                         timeout=TIMEOUT_S, **kwargs)
    if resp.status_code != 200:
        raise RuntimeError(f"Model server {path} answered {resp.status_code}: {resp.text[:300]}")
    return resp


def chat(messages: List[Dict[str, str]], system: Optional[str], json_schema: Optional[Dict[str, Any]],
         repeat_penalty: float) -> str:
    return _post("/llm/chat", json={"messages": messages, "system": system, "json_schema": json_schema,
                                    "repeat_penalty": repeat_penalty}).json()["content"]


def stream(messages: List[Dict[str, str]], system: Optional[str], repeat_penalty: float) -> Iterator[str]:
    with _post("/llm/chat", json={"messages": messages, "system": system, "repeat_penalty": repeat_penalty,
                                  "stream": True}, stream=True) as resp:
        resp.encoding = "utf-8"
        for piece in resp.iter_content(chunk_size=None, decode_unicode=True):
            if piece:
                yield piece


def ocr(image: bytes, lang: str) -> list:
    """PaddleOCR's result for one page image: [[[box, [text, score]], ...]] (or [None])."""
    return _post("/ocr", params={"lang": lang}, data=image,
                 headers={"Content-Type": "application/octet-stream"}).json()["result"]


def model_loaded() -> bool:
    try:
        return bool(requests.get(f"{model_server_url()}/health", timeout=3).json().get("model_loaded"))
    except Exception:
        return False
