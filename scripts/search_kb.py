"""Quick manual check of the index: run one query in dense, sparse and hybrid (RRF) mode.

    python scripts/search_kb.py "fake login page that steals passwords"
    python scripts/search_kb.py "tên miền giả mạo thương hiệu" --mode hybrid -k 5

This is an inspection tool, not the production retriever (multi-query, reranking and
deduplication live in upig.rag.retriever).
"""
from __future__ import annotations

import argparse
import sys
import time

import upig.rag  # noqa: F401  (sets USE_TF=0 before transformers is imported)
from upig.config import Settings
from upig.rag.fusion import reciprocal_rank_fusion


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("query")
    ap.add_argument("--kb", default="cyber")
    ap.add_argument("--mode", default="all", choices=["dense", "sparse", "hybrid", "all"])
    ap.add_argument("-k", type=int, default=5)
    ap.add_argument("--candidates", type=int, default=30)
    ap.add_argument("--device", default="cpu", help="query encoding device (default cpu)")
    args = ap.parse_args(argv)
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")

    from upig.rag.encoders import BGEM3Encoder
    from upig.rag.store import QdrantStore

    settings = Settings.from_env()
    store = QdrantStore.from_settings(settings, args.kb)
    if not store.exists():
        print(f"Collection '{store.collection}' not found. Run: python scripts/index_kb.py {args.kb}", file=sys.stderr)
        return 1
    encoder = BGEM3Encoder.from_settings(settings, device=args.device)
    t = time.perf_counter()
    q = encoder.encode([args.query])[0]
    t_enc = time.perf_counter() - t

    t = time.perf_counter()
    dense = store.search_dense(q.dense, limit=args.candidates)
    sparse = store.search_sparse(q.sparse, limit=args.candidates)
    t_search = time.perf_counter() - t
    payload = {h.chunk_id: h.payload for h in dense + sparse}
    fused = reciprocal_rank_fusion([[h.chunk_id for h in dense], [h.chunk_id for h in sparse]], k=settings.rrf_k)
    d_rank = {h.chunk_id: h.rank for h in dense}
    s_rank = {h.chunk_id: h.rank for h in sparse}

    print(f"query: {args.query!r}  (encode {t_enc * 1000:.0f} ms, search {t_search * 1000:.0f} ms, "
          f"{store.count()} chunks)")

    def show(title: str, rows: list[tuple[str, float]]) -> None:
        print(f"\n== {title}")
        for i, (cid, score) in enumerate(rows[:args.k], start=1):
            p = payload[cid]
            sec = f" — {p['section'][:50]}" if p.get("section") else ""
            print(f"{i}. [{score:.4f}] {p['title'][:70]}{sec}")
            print(f"   dense#{d_rank.get(cid, '-')} sparse#{s_rank.get(cid, '-')}  {p['source_url']}")
            print(f"   {p['text'][:160].replace(chr(10), ' ')}...")

    if args.mode in ("dense", "all"):
        show("dense (cosine)", [(h.chunk_id, h.score) for h in dense])
    if args.mode in ("sparse", "all"):
        show("sparse (lexical dot product)", [(h.chunk_id, h.score) for h in sparse])
    if args.mode in ("hybrid", "all"):
        show(f"hybrid (RRF k={settings.rrf_k})", fused)
    store.close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
