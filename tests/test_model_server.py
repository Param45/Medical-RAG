"""The models container (model_server/) and the engine's client for it (core/model_client.py):
with MODEL_SERVER_URL set, the engine's LLM and OCR calls go over HTTP and come back unchanged."""

from fastapi.testclient import TestClient

from core import llm_client, model_client
import model_server.main as server


class _Response:
    """An httpx response with the requests calls model_client uses."""

    def __init__(self, resp):
        self.status_code, self.text, self.json, self.encoding = resp.status_code, resp.text, resp.json, None
        self._bytes = resp.content

    def iter_content(self, chunk_size=None, decode_unicode=False):
        yield self._bytes.decode(self.encoding) if decode_unicode else self._bytes

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        return None


class _Via:
    """requests, routed into the model server's TestClient."""

    def __init__(self, client):
        self.client = client

    def post(self, url, headers=None, timeout=None, stream=False, data=None, **kw):
        resp = self.client.post(url.replace("http://models:9000", ""), headers=headers, content=data, **kw)
        return _Response(resp)

    def get(self, url, timeout=None):
        return self.client.get(url.replace("http://models:9000", ""))


def _wire(monkeypatch, key="secret", sent_key="secret"):
    monkeypatch.setenv("MODEL_SERVER_API_KEY", key)
    client = TestClient(server.app)  # no `with`: the lifespan (model warm-up) does not run
    monkeypatch.setattr(model_client, "requests", _Via(client))
    monkeypatch.setenv("MODEL_SERVER_URL", "http://models:9000")
    monkeypatch.setattr(model_client, "_headers", lambda: {"X-API-Key": sent_key})
    return client


def test_llm_calls_go_to_the_server_and_back(monkeypatch):
    _wire(monkeypatch)
    seen = []

    def call_local(model, messages, system=None, json_schema=None, repeat_penalty=1.1):
        seen.append((messages, system, json_schema, repeat_penalty))
        return "Hb 11.5 [E1]."
    # The server's own in-process call (the engine's _call_local forwards before reaching it).
    monkeypatch.setattr(server.llm_client, "_call_local", call_local)
    monkeypatch.setattr(server.llm_client, "_stream_local",
                        lambda model, messages, system=None, repeat_penalty=1.0: iter(["Hb ", "11.5 ", "\u00e9"]))

    reply = model_client.chat([{"role": "user", "content": "Q"}], "sys", {"type": "object"}, 1.0)
    assert reply == "Hb 11.5 [E1]."
    assert seen == [([{"role": "user", "content": "Q"}], "sys", {"type": "object"}, 1.0)]
    assert "".join(model_client.stream([{"role": "user", "content": "Q"}], None, 1.0)) == "Hb 11.5 \u00e9"


def test_the_engine_forwards_instead_of_loading_a_model(monkeypatch):
    monkeypatch.setenv("MODEL_SERVER_URL", "http://models:9000")
    monkeypatch.setattr(model_client, "chat", lambda *a: "remote")
    monkeypatch.setattr(model_client, "stream", lambda *a: iter(["re", "mote"]))
    monkeypatch.setattr(llm_client, "_get_local_llama_client", lambda *a: (_ for _ in ()).throw(AssertionError))
    assert llm_client._call_local(model="m", messages=[{"role": "user", "content": "Q"}]) == "remote"
    assert "".join(llm_client._stream_local(model="m", messages=[])) == "remote"
    llm_client.warm_up_local_model()  # nothing to load here


def test_a_wrong_key_is_refused(monkeypatch):
    _wire(monkeypatch, sent_key="wrong")
    try:
        model_client.chat([{"role": "user", "content": "Q"}], None, None, 1.0)
    except RuntimeError as e:
        assert "401" in str(e)
    else:
        raise AssertionError("the call went through with a wrong key")


def test_ocr_goes_to_the_server(monkeypatch):
    import cv2
    import numpy as np
    _wire(monkeypatch)

    class Engine:
        def ocr(self, image):
            assert image.shape == (20, 30, 3)
            return [[[np.array([[1, 2], [3, 2], [3, 4], [1, 4]], dtype=np.float32), ("HEMOGLOBIN", np.float32(0.97))]]]

    class Provider:
        def _get_engine(self, lang):
            assert lang == "hi"
            return Engine()
    monkeypatch.setattr(server, "_OCR", Provider())
    png = cv2.imencode(".png", np.zeros((20, 30, 3), np.uint8))[1].tobytes()

    from pipeline.ocr import MinerUProvider
    result = MinerUProvider()._get_engine("hindi").ocr(png)
    assert result == [[[[[1.0, 2.0], [3.0, 2.0], [3.0, 4.0], [1.0, 4.0]], ["HEMOGLOBIN", 0.9700000286102295]]]]
