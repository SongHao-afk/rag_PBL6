from __future__ import annotations

import pytest

from upig.kb.schema import Chunk
from upig.rag.chunking import embed_text
from upig.rag.retriever import Retriever, lexically_compatible
from upig.rag.store import QdrantStore

DOCS = [
    ("cred", 0, "Credential harvesting", "fake login form collects password credential harvesting phishing"),
    ("cred", 1, "Credential harvesting", "password form posts to attacker server credential theft"),
    ("cred", 2, "Credential harvesting", "credential harvesting password login kit"),
    ("typo", 0, "Typosquatting", "lookalike domain typosquatting brand impersonation registration"),
    ("click", 0, "Clickjacking", "transparent iframe overlay tricks user clicks clickjacking"),
]


def _chunk(doc: str, i: int, title: str, text: str) -> Chunk:
    return Chunk(chunk_id=f"test:{doc}#{i:03d}", doc_id=f"test:{doc}", kb="cyber", source="test",
                 source_url=f"https://example.org/{doc}", title=title, section="Body", text=text,
                 chunk_index=i, n_words=len(text.split()))


class FakeReranker:
    """Prefers passages containing the word 'kit' (lets the test see reranking change the order)."""

    def score(self, query, passages):
        return [0.9 if "kit" in p else (0.01 if "iframe" in p else 0.5) for p in passages]


@pytest.fixture
def retriever(hashing_encoder):
    from qdrant_client import QdrantClient

    chunks = [_chunk(*d) for d in DOCS]
    store = QdrantStore(QdrantClient(":memory:"), "t")
    store.recreate(hashing_encoder.dim)
    store.upsert(chunks, hashing_encoder.encode([embed_text(c) for c in chunks]))
    yield Retriever(hashing_encoder, store, candidates=10, per_doc_cap=2, min_dense=0.1, min_rerank=0.05)
    store.close()


def test_lexical_compatibility():
    assert lexically_compatible("credential harvesting login page")
    assert not lexically_compatible("trang đăng nhập giả mạo đánh cắp mật khẩu")
    assert lexically_compatible("123 !!")


def test_hybrid_retrieval_caps_documents_and_assigns_citation_ids(retriever):
    r = retriever.retrieve(["password credential harvesting login"], top_k=4, mode="hybrid")
    assert not r.insufficient
    assert [c.cid for c in r.chunks] == [f"C{i}" for i in range(1, len(r.chunks) + 1)]
    assert sum(c.payload["doc_id"] == "test:cred" for c in r.chunks) == 2      # per-doc cap
    assert r.chunks[0].payload["doc_id"] == "test:cred"
    assert set(r.timings_ms) >= {"encode", "search"}


def test_multi_query_fuses_lists(retriever):
    r = retriever.retrieve(["typosquatting lookalike domain", "clickjacking iframe overlay"], top_k=3, mode="hybrid")
    docs = [c.payload["doc_id"] for c in r.chunks]
    assert "test:typo" in docs and "test:click" in docs


def test_gate_marks_insufficient(hashing_encoder, retriever):
    retriever.min_dense = 0.99
    r = retriever.retrieve(["completely unrelated chocolate cake recipe"], top_k=3)
    assert r.insufficient and r.chunks == []


def test_vietnamese_query_skips_sparse(retriever):
    r = retriever.retrieve(["trang giả mạo đánh cắp mật khẩu password"], top_k=2, mode="hybrid")
    assert r.sparse_skipped == ["trang giả mạo đánh cắp mật khẩu password"]


def test_rerank_reorders_and_drops_low_scores(retriever):
    retriever.reranker = FakeReranker()
    r = retriever.retrieve(["credential password clickjacking iframe"], top_k=5, mode="hybrid", rerank=True)
    assert r.reranked
    assert r.chunks[0].chunk_id == "test:cred#002" and r.chunks[0].rerank == pytest.approx(0.9)
    assert all(c.payload["doc_id"] != "test:click" for c in r.chunks)        # 0.01 < min_rerank


def test_bad_arguments(retriever):
    with pytest.raises(ValueError):
        retriever.retrieve([" "])
    with pytest.raises(ValueError):
        retriever.retrieve(["x"], mode="bm25")
