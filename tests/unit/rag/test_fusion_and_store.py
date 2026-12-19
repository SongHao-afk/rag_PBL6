from __future__ import annotations

import pytest

from upig.kb.schema import Chunk
from upig.rag.chunking import embed_text
from upig.rag.encoders import lexical_weights
from upig.rag.fusion import reciprocal_rank_fusion
from upig.rag.store import QdrantStore, point_id


def test_lexical_weights_keeps_max_and_drops_special_tokens():
    ids = [0, 10, 11, 10, 2, 1, 12]
    w = [0.9, 0.2, 0.0, 0.5, 0.7, 0.3, -0.1]
    assert lexical_weights(ids, w, skip_ids={0, 1, 2}) == {10: 0.5}


def test_rrf_scores_and_order():
    fused = reciprocal_rank_fusion([["a", "b", "c"], ["b", "c", "d"]], k=60)
    scores = dict(fused)
    assert fused[0][0] == "b"                                       # rank 2 + rank 1 beats rank 1 alone
    assert scores["a"] == pytest.approx(1 / 61)
    assert scores["b"] == pytest.approx(1 / 62 + 1 / 61)
    assert [k for k, _ in fused] == ["b", "c", "a", "d"]


def test_rrf_ignores_duplicates_and_checks_weights():
    assert dict(reciprocal_rank_fusion([["a", "a", "b"]], k=0)) == {"a": 1.0, "b": 0.5}
    with pytest.raises(ValueError):
        reciprocal_rank_fusion([["a"]], weights=[1.0, 2.0])
    assert dict(reciprocal_rank_fusion([["a"], ["a"]], k=0, weights=[2.0, 0.0])) == {"a": 2.0}


def test_point_id_is_deterministic_uuid():
    assert point_id("attack:T1566#000") == point_id("attack:T1566#000")
    assert point_id("attack:T1566#000") != point_id("attack:T1566#001")


def _chunk(i: int, title: str, text: str) -> Chunk:
    return Chunk(chunk_id=f"test:{i}#000", doc_id=f"test:{i}", kb="cyber", source="test",
                 source_url=f"https://example.org/{i}", title=title, section="Body", text=text, n_words=len(text.split()))


@pytest.fixture
def store(hashing_encoder):
    from qdrant_client import QdrantClient

    chunks = [
        _chunk(1, "Credential harvesting", "fake login form collects password credential harvesting"),
        _chunk(2, "Typosquatting", "lookalike domain typosquatting brand impersonation registration"),
        _chunk(3, "Clickjacking", "transparent iframe overlay tricks user clicks clickjacking"),
    ]
    s = QdrantStore(QdrantClient(":memory:"), "upig_kb_test")
    s.recreate(hashing_encoder.dim)
    s.upsert(chunks, hashing_encoder.encode([embed_text(c) for c in chunks]), extra_payload={"embedding_model": "test"})
    yield s
    s.close()


def test_store_roundtrip_dense_and_sparse(store, hashing_encoder):
    assert store.exists() and store.count() == 3
    q = hashing_encoder.encode(["password login form"])[0]
    dense = store.search_dense(q.dense, limit=3)
    sparse = store.search_sparse(q.sparse, limit=3)
    assert dense[0].chunk_id == "test:1#000" and dense[0].rank == 1
    assert sparse[0].chunk_id == "test:1#000"
    assert sparse[0].payload["source_url"] == "https://example.org/1"
    assert sparse[0].payload["embedding_model"] == "test"
    assert store.search_sparse({}, limit=3) == []


def test_recreate_empties_collection_and_length_mismatch_fails(store, hashing_encoder):
    store.recreate(hashing_encoder.dim)
    assert store.count() == 0
    with pytest.raises(ValueError):
        store.upsert([_chunk(9, "x", "y")], [])
