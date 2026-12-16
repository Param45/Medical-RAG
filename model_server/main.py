"""The models container: the local LLM and the OCR behind one HTTP API.

    uvicorn model_server.main:app --host 0.0.0.0 --port 9000
"""

import os
import secrets
import threading
import time
from contextlib import asynccontextmanager
from typing import Any, Dict, List, Optional

# This process runs the models itself: never forward to another model server. Empty, not unset,
# so load_dotenv() (which never overrides) cannot bring a .env's MODEL_SERVER_URL back.
os.environ["MODEL_SERVER_URL"] = ""

from fastapi import Body, FastAPI, HTTPException, Security  # noqa: E402
from fastapi.responses import StreamingResponse  # noqa: E402
from fastapi.security.api_key import APIKeyHeader  # noqa: E402
from pydantic import BaseModel  # noqa: E402

from core import llm_client  # noqa: E402
from core.device_utils import get_device_info  # noqa: E402

_key = APIKeyHeader(name="X-API-Key", auto_error=False)


def verify_key(key: Optional[str] = Security(_key)) -> None:
    expected = os.getenv("MODEL_SERVER_API_KEY") or ""
    if not expected or not secrets.compare_digest((key or "").encode(), expected.encode()):
        raise HTTPException(status_code=401, detail="Invalid or missing X-API-Key header")


@asynccontextmanager
async def lifespan(app: FastAPI):
    if not os.getenv("MODEL_SERVER_API_KEY"):
        raise RuntimeError("MODEL_SERVER_API_KEY must be set: the engines send it with every call.")

    def warm_up() -> None:
        t = time.time()
        try:
            llm_client.warm_up_local_model()
            print(f"[models] LLM loaded in {time.time() - t:.0f}s.")
        except Exception as exc:  # the first call will try again and report it
            print(f"[models] LLM warm-up failed: {type(exc).__name__}: {exc}")

    threading.Thread(target=warm_up, name="llm-warm-up", daemon=True).start()
    yield


app = FastAPI(title="Medical Records Engine: models", version="1.0.0", lifespan=lifespan)


class ChatRequest(BaseModel):
    messages: List[Dict[str, str]]
    system: Optional[str] = None
    json_schema: Optional[Dict[str, Any]] = None
    repeat_penalty: float = 1.1
    stream: bool = False


@app.get("/health")
def health() -> Dict[str, Any]:
    path = llm_client._LOCAL_LLAMA_MODEL_PATH
    return {"status": "healthy", "model_loaded": llm_client.local_model_loaded(),
            "model": os.path.basename(path) if path else None, "device": get_device_info()}


@app.post("/llm/chat", dependencies=[Security(verify_key)])
def llm_chat(req: ChatRequest):
    model = os.getenv("LLM_MODEL") or llm_client.DEFAULT_LOCAL_MODEL
    if req.stream:
        return StreamingResponse(llm_client._stream_local(model=model, messages=req.messages, system=req.system,
                                                          repeat_penalty=req.repeat_penalty),
                                 media_type="text/plain; charset=utf-8")
    return {"content": llm_client._call_local(model=model, messages=req.messages, system=req.system,
                                              json_schema=req.json_schema, repeat_penalty=req.repeat_penalty)}


_OCR_LOCK = threading.Lock()  # one PaddleOCR engine is not safe to share between threads
_OCR = None


def _plain(result) -> list:
    """PaddleOCR's result (numpy boxes) as JSON: [[[box, [text, score]], ...]] per page."""
    return [None if page is None else [[[[float(c) for c in pt] for pt in box], [str(text), float(score)]]
                                       for box, (text, score) in page]
            for page in result or [None]]


@app.post("/ocr", dependencies=[Security(verify_key)])
def ocr(body: bytes = Body(..., media_type="application/octet-stream"), lang: str = "en") -> Dict[str, Any]:
    """One page image (PNG/JPEG bytes); lang 'en' or 'hi'. Sync, so it runs off the event loop."""
    import cv2
    import numpy as np
    global _OCR
    image = cv2.imdecode(np.frombuffer(body, np.uint8), cv2.IMREAD_COLOR)
    if image is None:
        raise HTTPException(status_code=400, detail="The body is not a readable image")
    with _OCR_LOCK:
        if _OCR is None:
            from pipeline.ocr import MinerUProvider
            _OCR = MinerUProvider()
        engine = _OCR._get_engine(lang)
        if engine is None:
            raise HTTPException(status_code=503, detail="MinerU OCR is not installed in this container")
        return {"result": _plain(engine.ocr(image))}
