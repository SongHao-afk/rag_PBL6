"""Qdrant vector store with one dense and one sparse named vector per chunk.

* Embedded local mode (``QdrantClient(path=data/qdrant)``) by default: no server, the index is a
  folder on disk. Only one process can open that folder at a time.
* Server mode when ``QDRANT_URL`` is set (e.g. ``docker run -p 6333:6333 qdrant/qdrant``); the
  code is the same.
* The collection is an index, not the source of truth: it is rebuilt from
  ``data/chunks/<kb>.jsonl`` by ``scripts/index_kb.py``.
"""
from __future__ import annotations

import uuid
from dataclasses import dataclass
from typing import Sequence

from upig.kb.schema import Chunk
from upig.rag.encoders import Encoded

DENSE = "dense"
SPARSE = "sparse"
_NS = uuid.uuid5(uuid.NAMESPACE_URL, "upig-kb-chunk")


@dataclass
class Hit:
    chunk_id: str
    score: float
    rank: int                 # 1-based rank in this result list
    payload: dict


def collection_name(settings, kb: str) -> str:
    return f"{settings.collection_prefix}_{kb}"


def point_id(chunk_id: str) -> str:
    return str(uuid.uuid5(_NS, chunk_id))


def open_client(settings):
    from qdrant_client import QdrantClient

    if settings.qdrant_url:
        return QdrantClient(url=settings.qdrant_url, api_key=settings.qdrant_api_key or None, timeout=60)
    settings.qdrant_path.mkdir(parents=True, exist_ok=True)
    return QdrantClient(path=str(settings.qdrant_path))


class QdrantStore:
    def __init__(self, client, collection: str) -> None:
        self.client = client
        self.collection = collection

    @classmethod
    def from_settings(cls, settings, kb: str) -> "QdrantStore":
        return cls(open_client(settings), collection_name(settings, kb))

    # ------------------------------------------------------------------ admin
    def exists(self) -> bool:
        return bool(self.client.collection_exists(self.collection))

    def recreate(self, dim: int) -> None:
        from qdrant_client import models

        if self.exists():
            self.client.delete_collection(self.collection)
        self.client.create_collection(
            collection_name=self.collection,
            vectors_config={DENSE: models.VectorParams(size=int(dim), distance=models.Distance.COSINE)},
            # Plain dot product on BGE-M3 lexical weights (no IDF modifier: the weights are learned).
            sparse_vectors_config={SPARSE: models.SparseVectorParams()},
        )

    def count(self) -> int:
        return int(self.client.count(self.collection, exact=True).count)

    def close(self) -> None:
        try:
            self.client.close()
        except Exception:  # pragma: no cover - best effort
            pass

    # ------------------------------------------------------------------ write
    def upsert(self, chunks: Sequence[Chunk], encoded: Sequence[Encoded], *, extra_payload: dict | None = None,
               batch_size: int = 64) -> int:
        from qdrant_client import models

        if len(chunks) != len(encoded):
            raise ValueError("chunks and encodings differ in length")
        extra = dict(extra_payload or {})
        n = 0
        for start in range(0, len(chunks), batch_size):
            points = []
            for chunk, enc in zip(chunks[start:start + batch_size], encoded[start:start + batch_size]):
                sparse = enc.sparse or {}
                idx = sorted(sparse)
                vector = {DENSE: enc.dense.astype("float32").tolist()}
                if idx:
                    vector[SPARSE] = models.SparseVector(indices=idx, values=[float(sparse[i]) for i in idx])
                payload = chunk.payload()
                payload.update(extra)
                points.append(models.PointStruct(id=point_id(chunk.chunk_id), vector=vector, payload=payload))
            self.client.upsert(collection_name=self.collection, points=points, wait=True)
            n += len(points)
        return n

    # ------------------------------------------------------------------ read
    @staticmethod
    def _hits(points) -> list[Hit]:
        return [Hit(chunk_id=str(p.payload.get("chunk_id", p.id)), score=float(p.score), rank=r, payload=dict(p.payload))
                for r, p in enumerate(points, start=1)]

    def search_dense(self, vector, limit: int = 10, query_filter=None) -> list[Hit]:
        res = self.client.query_points(self.collection, query=[float(x) for x in vector], using=DENSE,
                                       limit=limit, query_filter=query_filter, with_payload=True)
        return self._hits(res.points)

    def search_sparse(self, weights: dict[int, float], limit: int = 10, query_filter=None) -> list[Hit]:
        from qdrant_client import models

        if not weights:
            return []
        idx = sorted(weights)
        res = self.client.query_points(self.collection,
                                       query=models.SparseVector(indices=idx, values=[float(weights[i]) for i in idx]),
                                       using=SPARSE, limit=limit, query_filter=query_filter, with_payload=True)
        return self._hits(res.points)
