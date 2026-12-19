from __future__ import annotations

import pytest
import requests

from upig.llm.ollama import OllamaClient, OllamaError


class FakeResponse:
    def __init__(self, status=200, data=None, text=""):
        self.status_code, self._data, self.text = status, data or {}, text

    def json(self):
        return self._data

    def raise_for_status(self):
        if self.status_code >= 400:
            raise requests.HTTPError(str(self.status_code))


class FakeSession:
    def __init__(self, get=None, post=None, exc=None):
        self._get, self._post, self.exc, self.sent = get, post, exc, None

    def get(self, url, timeout=None):
        if self.exc:
            raise self.exc
        return self._get

    def post(self, url, json=None, timeout=None):
        self.sent = (url, json)
        return self._post


def test_chat_sends_schema_and_parses_metrics():
    resp = FakeResponse(data={"model": "qwen2.5:1.5b-instruct", "message": {"content": "{\"a\":1}"},
                              "prompt_eval_count": 100, "eval_count": 50, "eval_duration": 2_000_000_000,
                              "total_duration": 3_000_000_000, "load_duration": 500_000_000})
    s = FakeSession(post=resp)
    c = OllamaClient("http://x:1/", "qwen2.5:1.5b-instruct", session=s)
    r = c.chat([{"role": "user", "content": "hi"}], format={"type": "object"}, num_ctx=2048)
    url, body = s.sent
    assert url == "http://x:1/api/chat" and body["format"] == {"type": "object"} and body["stream"] is False
    assert body["options"]["num_ctx"] == 2048 and body["options"]["temperature"] == 0.0
    assert r.content == "{\"a\":1}" and r.tokens_per_s == pytest.approx(25.0) and r.total_s == pytest.approx(3.0)


def test_chat_http_error():
    c = OllamaClient(session=FakeSession(post=FakeResponse(status=404, text="model not found")))
    with pytest.raises(OllamaError, match="404"):
        c.chat([])


def test_ensure_model():
    ok = FakeSession(get=FakeResponse(data={"models": [{"name": "qwen2.5:1.5b-instruct"}]}))
    OllamaClient(model="qwen2.5:1.5b-instruct", session=ok).ensure_model()
    with pytest.raises(OllamaError, match="ollama pull llama3.2:3b"):
        OllamaClient(model="llama3.2:3b", session=ok).ensure_model()
    down = FakeSession(exc=requests.ConnectionError("refused"))
    with pytest.raises(OllamaError, match="not reachable"):
        OllamaClient(session=down).ensure_model()
