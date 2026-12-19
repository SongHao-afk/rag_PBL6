"""Hybrid (dense + sparse) multi-query retriever with optional cross-encoder reranking.

Pipeline for a list of queries (one query is the single-query case):

1. each query -> BGE-M3 dense and sparse vectors -> ``candidates`` hits per vector type;
   the sparse list is skipped for a query that cannot match the English KB lexically
   (e.g. a Vietnamese query: lexical weights of different languages never overlap);
2. all lists are fused with Reciprocal Rank Fusion;
3. optional rerank: cross-encoder probability, max over the queries; chunks below
   ``min_rerank`` are dropped;
4. at most ``per_doc_cap`` chunks per source document, then the top ``top_k``;
5. relevance gate: if the best dense cosine of any query is below ``min_dense`` the result is
   marked ``insufficient`` so the caller can say "no relevant document" instead of letting the
   LLM improvise.

Each returned chunk gets a citation id ``C1..Ck`` in final order.
"""
from __future__ import annotations

import re
import time
from dataclasses import dataclass, field
from typing import Sequence

from upig.rag.chunking import embed_text
from upig.rag.fusion import reciprocal_rank_fusion
from upig.kb.schema import Chunk

MODES = ("dense", "sparse", "hybrid")
_VI_CHARS = re.compile(r"[ăâđêôơưàáảãạằắẳẵặầấẩẫậèéẻẽẹềếểễệìíỉĩịòóỏõọồốổỗộờớởỡợùúủũụừứửữựỳýỷỹỵ]", re.I)


def lexically_compatible(query: str) -> bool:
    """False for queries written in Vietnamese: their tokens do not occur in the English KB."""
    letters = [c for c in query if c.isalpha()]
    return not letters or len(_VI_CHARS.findall(query)) / len(letters) < 0.05


@dataclass
class Retrieved:
    cid: str                       # citation id shown to the LLM and the user: C1, C2, ...
    chunk_id: str
    score: float                   # rerank probability if reranked, else RRF score
    rrf: float
    dense: float | None            # best dense cosine over the queries (None if not in any dense list)
    rerank: float | None
    payload: dict

    @property
    def title(self) -> str:
        return self.payload.get("title", "")

    @property
    def text(self) -> str:
        return self.payload.get("text", "")


@dataclass
class RetrievalResult:
    queries: list[str]
    chunks: list[Retrieved]
    insufficient: bool
    best_dense: float
    mode: str
    reranked: bool
    sparse_skipped: list[str] = field(default_factory=list)
    timings_ms: dict = field(default_factory=dict)

    def by_cid(self) -> dict[str, Retrieved]:
        return {c.cid: c for c in self.chunks}


class Retriever:
    def __init__(self, encoder, store, *, reranker=None, rrf_k: int = 60, candidates: int = 30,
                 per_doc_cap: int = 2, min_dense: float = 0.45, min_rerank: float = 0.05) -> None:
        self.encoder = encoder
        self.store = store
        self.reranker = reranker
        self.rrf_k = rrf_k
        self.candidates = candidates
        self.per_doc_cap = per_doc_cap
        self.min_dense = min_dense
        self.min_rerank = min_rerank

    @classmethod
    def from_settings(cls, settings, encoder, store, reranker=None) -> "Retriever":
        return cls(encoder, store, reranker=reranker, rrf_k=settings.rrf_k, candidates=settings.retrieval_candidates,
                   per_doc_cap=settings.retrieval_per_doc_cap, min_dense=settings.retrieval_min_dense,
                   min_rerank=settings.retrieval_min_rerank)

    def retrieve(self, queries: Sequence[str], *, top_k: int = 4, mode: str = "hybrid",
                 rerank: bool | None = None) -> RetrievalResult:
        if mode not in MODES:
            raise ValueError(f"mode must be one of {MODES}")
        queries = [q.strip() for q in queries if q and q.strip()]
        if not queries:
            raise ValueError("at least one non-empty query is required")
        use_rerank = bool(self.reranker) if rerank is None else bool(rerank and self.reranker)
        timings: dict[str, float] = {}

        t = time.perf_counter()
        encoded = self.encoder.encode(queries)
        timings["encode"] = (time.perf_counter() - t) * 1000

        t = time.perf_counter()
        rankings: list[list[str]] = []
        payloads: dict[str, dict] = {}
        dense_best: dict[str, float] = {}
        best_dense = 0.0
        skipped: list[str] = []
        for q, enc in zip(queries, encoded):
            dense_hits = self.store.search_dense(enc.dense, limit=self.candidates)
            for h in dense_hits:
                payloads[h.chunk_id] = h.payload
                dense_best[h.chunk_id] = max(dense_best.get(h.chunk_id, -1.0), h.score)
            if dense_hits:
                best_dense = max(best_dense, dense_hits[0].score)
            if mode in ("dense", "hybrid"):
                rankings.append([h.chunk_id for h in dense_hits])
            if mode in ("sparse", "hybrid"):
                if lexically_compatible(q):
                    sparse_hits = self.store.search_sparse(enc.sparse, limit=self.candidates)
                    for h in sparse_hits:
                        payloads[h.chunk_id] = h.payload
                    rankings.append([h.chunk_id for h in sparse_hits])
                else:
                    skipped.append(q)
        fused = reciprocal_rank_fusion(rankings, k=self.rrf_k)
        timings["search"] = (time.perf_counter() - t) * 1000

        rerank_scores: dict[str, float] = {}
        order = [cid for cid, _ in fused]
        if use_rerank and order:
            t = time.perf_counter()
            pool = order[: self.candidates]
            texts = [embed_text(Chunk.model_validate(payloads[cid])) for cid in pool]
            for q in queries:
                for cid, s in zip(pool, self.reranker.score(q, texts)):
                    rerank_scores[cid] = max(rerank_scores.get(cid, 0.0), s)
            order = sorted((cid for cid in pool if rerank_scores[cid] >= self.min_rerank),
                           key=lambda cid: -rerank_scores[cid])
            timings["rerank"] = (time.perf_counter() - t) * 1000

        rrf = dict(fused)
        per_doc: dict[str, int] = {}
        chosen: list[Retrieved] = []
        for cid in order:
            doc_id = payloads[cid].get("doc_id", cid)
            if per_doc.get(doc_id, 0) >= self.per_doc_cap:
                continue
            per_doc[doc_id] = per_doc.get(doc_id, 0) + 1
            chosen.append(Retrieved(cid=f"C{len(chosen) + 1}", chunk_id=cid,
                                    score=rerank_scores.get(cid, rrf.get(cid, 0.0)) if use_rerank else rrf.get(cid, 0.0),
                                    rrf=rrf.get(cid, 0.0), dense=dense_best.get(cid),
                                    rerank=rerank_scores.get(cid) if use_rerank else None, payload=payloads[cid]))
            if len(chosen) >= top_k:
                break
        insufficient = best_dense < self.min_dense or not chosen
        return RetrievalResult(queries=queries, chunks=[] if insufficient else chosen, insufficient=insufficient,
                               best_dense=best_dense, mode=mode, reranked=use_rerank, sparse_skipped=skipped,
                               timings_ms={k: round(v, 1) for k, v in timings.items()})
