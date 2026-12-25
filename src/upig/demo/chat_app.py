"""Local web chatbot over the KB1 index: ask a question in the browser, get a cited answer.

The server loads the retrieval models once at start-up and keeps them in memory; each question
runs retrieval (Qdrant) -> optional reranking -> Qwen via Ollama -> validation. It is a demo for
manual testing: single user, bound to localhost, requests are processed one at a time.

``POST /api/explain`` resolves U-PIG scan evidence, plans searches and returns citations
with the original display ids (``upig-rag-request-v2``).

Start it with ``python scripts/run_chat_demo.py``.
"""
from __future__ import annotations

import hmac
import threading
import time
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Callable, Literal

from fastapi import Depends, FastAPI, Header, HTTPException, Request
from fastapi.responses import FileResponse
from pydantic import BaseModel, Field

from upig.explain import ExplainRequest, Explainer
from upig.explain.signcheck import CheckRequest, check_signs
from upig.llm.kb_qa import answer_question, result_to_dict
from upig.llm.ollama import OllamaClient, OllamaError

STATIC = Path(__file__).parent / "static"


class AskRequest(BaseModel):
    question: str = Field(min_length=1, max_length=1000)
    model: str | None = None
    rerank: bool = True
    top_k: int | None = Field(default=None, ge=1, le=8)
    mode: Literal["dense", "sparse", "hybrid"] | None = None


class ChatService:
    """Holds the loaded components; ``ask`` is serialised with a lock (one GPU, one user)."""

    def __init__(self, settings, retriever, *, llm_factory: Callable[[str], object], info: dict,
                 closer: Callable[[], None] | None = None) -> None:
        self.settings = settings
        self.retriever = retriever
        self.llm_factory = llm_factory
        self.info = info
        self._closer = closer
        self._lock = threading.Lock()

    def models(self) -> list[str]:
        try:
            return self.llm_factory(self.settings.llm_model).list_models()
        except OllamaError:
            return []

    def ask(self, req: AskRequest) -> dict:
        model = req.model or self.settings.llm_model
        llm = self.llm_factory(model)
        with self._lock:
            t = time.perf_counter()
            res = answer_question(req.question, self.retriever, llm, self.settings, mode=req.mode, top_k=req.top_k,
                                  rerank=req.rerank and self.retriever.reranker is not None)
            out = result_to_dict(res)
            out["total_ms"] = round((time.perf_counter() - t) * 1000, 1)
            return out

    def explain(self, req: ExplainRequest) -> dict:
        r = self.retriever
        explainer = Explainer(r.encoder, r.store, r.reranker, self.llm_factory, self.settings)
        with self._lock:
            return explainer.explain(req)

    def check_signs(self, req: CheckRequest) -> dict:
        # No lock: only Ollama works here, and it queues the calls itself.
        return check_signs(req, self.llm_factory, self.settings.explain_llm_model)

    def close(self) -> None:
        if self._closer:
            self._closer()


def build_service(settings, *, device: str = "auto", rerank: bool = True) -> ChatService:
    """Load encoder, optional reranker and the Qdrant collection (takes ~20-40 s)."""
    import upig.rag  # noqa: F401  (USE_TF=0)
    from upig.rag.encoders import BGEM3Encoder
    from upig.rag.retriever import Retriever
    from upig.rag.store import QdrantStore

    store = QdrantStore.from_settings(settings, "cyber")
    if not store.exists():
        store.close()
        raise RuntimeError(f"Collection '{store.collection}' not found. Run: python scripts/index_kb.py cyber")
    encoder = BGEM3Encoder.from_settings(settings, device=device)
    reranker = None
    if rerank:
        from upig.rag.reranker import BGEReranker

        reranker = BGEReranker.from_settings(settings, device=device)
    retriever = Retriever.from_settings(settings, encoder, store, reranker=reranker)
    info = {"chunks": store.count(), "collection": store.collection, "device": str(encoder.device),
            "embedding_model": encoder.name, "reranker": reranker.name if reranker else None,
            "default_model": settings.llm_model, "ollama_url": settings.ollama_url}
    return ChatService(settings, retriever, llm_factory=lambda m: OllamaClient.from_settings(settings, model=m),
                       info=info, closer=store.close)


LOOPBACK = {"127.0.0.1", "::1", "::ffff:127.0.0.1"}


def create_app(service_factory: Callable[[], ChatService], api_key: str = "") -> FastAPI:
    """Other machines must send X-API-Key: ``api_key``, else the service's RAG_API_KEY (.env).
    Without a key they are refused."""

    def remote_guard(request: Request, x_api_key: str | None = Header(default=None)) -> None:
        if (request.client.host if request.client else "") in LOOPBACK:
            return  # this machine (the demo page, the backend on the same computer)
        svc = getattr(request.app.state, "service", None)
        key = api_key or getattr(getattr(svc, "settings", None), "rag_api_key", "")
        if not key:
            raise HTTPException(403, "Máy khác chỉ gọi được khi máy RAG đặt RAG_API_KEY trong .env")
        if not x_api_key or not hmac.compare_digest(x_api_key.encode(), key.encode()):
            raise HTTPException(401, "Thiếu hoặc sai X-API-Key")

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        app.state.service = service_factory()
        try:
            yield
        finally:
            app.state.service.close()

    app = FastAPI(title="U-PIG KB1 chat demo", lifespan=lifespan)

    @app.get("/", include_in_schema=False)
    def index() -> FileResponse:
        return FileResponse(STATIC / "index.html", media_type="text/html; charset=utf-8")

    @app.get("/api/health")
    def health() -> dict:
        svc: ChatService = app.state.service
        models = svc.models()
        return {**svc.info, "ollama_ok": bool(models), "models": models,
                "default_model_installed": svc.settings.llm_model in models}

    @app.post("/api/ask", dependencies=[Depends(remote_guard)])
    def ask(req: AskRequest) -> dict:
        svc: ChatService = app.state.service
        if not req.question.strip():
            raise HTTPException(422, "Câu hỏi trống")
        try:
            return svc.ask(req)
        except OllamaError as e:
            raise HTTPException(503, f"Không gọi được LLM: {e}") from e

    @app.post("/api/explain", dependencies=[Depends(remote_guard)])
    def explain(req: ExplainRequest) -> dict:
        """Sources for the signs of one U-PIG scan. LLM problems never fail the call: quotes stay untranslated."""
        svc: ChatService = app.state.service
        return svc.explain(req)

    @app.post("/api/check-signs", dependencies=[Depends(remote_guard)])
    def check(req: CheckRequest) -> dict:
        """The backend's keyword signs read again by the LLM (upig.explain.signcheck). 503 when Ollama is down: the
        backend then keeps the signs as they were."""
        svc: ChatService = app.state.service
        try:
            return svc.check_signs(req)
        except OllamaError as e:
            raise HTTPException(503, f"Không gọi được LLM: {e}") from e

    return app
