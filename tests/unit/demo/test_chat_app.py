from __future__ import annotations

import json

from fastapi.testclient import TestClient

from upig.config import Settings
from upig.demo.chat_app import ChatService, create_app
from upig.llm.ollama import ChatResult, OllamaError
from upig.rag.retriever import RetrievalResult, Retrieved


class FakeRetriever:
    min_dense = 0.45
    reranker = None

    def retrieve(self, queries, **kw):
        payload = {"chunk_id": "capec:630#000", "doc_id": "capec:630", "title": "CAPEC-630: TypoSquatting",
                   "section": "Description", "text": "Adversary registers a misspelled domain.",
                   "source_url": "https://capec.mitre.org/data/definitions/630.html", "source": "capec"}
        return RetrievalResult(queries=list(queries), insufficient=False, best_dense=0.7, mode=kw.get("mode") or "hybrid",
                               reranked=False, chunks=[Retrieved("C1", "capec:630#000", 0.03, 0.03, 0.7, None, payload)],
                               timings_ms={"encode": 1.0, "search": 1.0})


class FakeLLM:
    def __init__(self, fail=False):
        self.fail = fail

    def list_models(self):
        if self.fail:
            raise OllamaError("down")
        return ["qwen2.5:1.5b-instruct"]

    def chat(self, messages, **kw):
        if self.fail:
            raise OllamaError("Ollama is not reachable")
        return ChatResult(json.dumps({"points": [{"text": "Đăng ký tên miền viết sai.", "sources": ["C1"]}],
                                      "insufficient_context": False}), "qwen2.5:1.5b-instruct", 100, 20, 1.0, 0.0, 20.0)


def make_client(fail=False):
    svc = ChatService(Settings(), FakeRetriever(), llm_factory=lambda m: FakeLLM(fail),
                      info={"chunks": 1, "device": "cpu", "embedding_model": "test", "reranker": None,
                            "default_model": "qwen2.5:1.5b-instruct"})
    return TestClient(create_app(lambda: svc), client=("127.0.0.1", 50000))


def test_index_page_served():
    with make_client() as c:
        r = c.get("/")
        assert r.status_code == 200 and "U-PIG KB1" in r.text and "text/html" in r.headers["content-type"]


def test_health_reports_models():
    with make_client() as c:
        h = c.get("/api/health").json()
        assert h["ollama_ok"] and h["default_model_installed"] and h["chunks"] == 1
    with make_client(fail=True) as c:
        assert c.get("/api/health").json()["ollama_ok"] is False


def test_ask_returns_points_and_sources():
    with make_client() as c:
        r = c.post("/api/ask", json={"question": "Typosquatting là gì?", "top_k": 4})
        assert r.status_code == 200
        d = r.json()
        assert d["answer"]["points"][0] == {"text": "Đăng ký tên miền viết sai.", "sources": ["C1"]}
        assert d["sources"][0]["cid"] == "C1" and d["sources"][0]["cited"] is True
        assert d["sources"][0]["url"].startswith("https://capec.mitre.org")
        assert d["llm"]["output_tokens"] == 20 and "total_ms" in d


def test_ask_validation_and_llm_down():
    with make_client() as c:
        assert c.post("/api/ask", json={"question": ""}).status_code == 422
        assert c.post("/api/ask", json={"question": "x", "top_k": 50}).status_code == 422
    with make_client(fail=True) as c:
        r = c.post("/api/ask", json={"question": "What is typosquatting?"})
        assert r.status_code == 503 and "LLM" in r.json()["detail"]
