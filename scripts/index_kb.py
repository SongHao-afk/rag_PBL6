"""Chunk a knowledge base, embed it with BGE-M3 (dense + sparse) and load it into Qdrant.

    python scripts/index_kb.py                 # KB1 (cyber): chunk + embed + index
    python scripts/index_kb.py --chunks-only   # only write data/chunks/cyber.jsonl and print stats

Inputs : data/processed/<kb>/*.jsonl          (from scripts/build_kb.py)
Outputs: data/chunks/<kb>.jsonl               (chunks + citation metadata, the index source)
         data/chunks/<kb>.manifest.json        (model, revision, counts, config, timings)
         data/qdrant/                          (embedded Qdrant) or the server at QDRANT_URL
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
import time
from collections import Counter
from pathlib import Path

import upig.rag  # noqa: F401  (sets USE_TF=0 before transformers is imported)
from upig.config import Settings
from upig.kb.collect import load_documents
from upig.kb.schema import utc_now, write_jsonl
from upig.rag.chunking import chunk_documents, chunking_config, embed_text, load_rag_config


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("kb", nargs="?", default="cyber", choices=["cyber", "cti"])
    ap.add_argument("--config", type=Path, default=None, help="RAG config (default configs/rag.yaml)")
    ap.add_argument("--chunks-only", action="store_true")
    ap.add_argument("--device", default=None, help="auto | cpu | cuda (default RAG_DEVICE)")
    ap.add_argument("--batch-size", type=int, default=None)
    args = ap.parse_args(argv)

    settings = Settings.from_env()
    cfg_path = args.config or settings.configs_dir / "rag.yaml"
    cfg = chunking_config(load_rag_config(cfg_path))

    docs = load_documents(settings, args.kb)
    if not docs:
        print(f"No processed documents for '{args.kb}'. Run: python scripts/build_kb.py {args.kb}", file=sys.stderr)
        return 1
    chunks, excluded = chunk_documents(docs, cfg)
    chunk_path = settings.data_dir / "chunks" / f"{args.kb}.jsonl"
    write_jsonl(chunk_path, chunks)
    chunk_sha = hashlib.sha256(chunk_path.read_bytes()).hexdigest()

    words = sorted(c.n_words for c in chunks)
    print(f"documents={len(docs)} excluded={len(excluded)} chunks={len(chunks)} -> {chunk_path}")
    print(f"words per chunk: min={words[0]} median={words[len(words) // 2]} max={words[-1]}")
    print("chunks per source:", dict(Counter(c.source for c in chunks)))
    if args.chunks_only:
        return 0

    from upig.rag.encoders import BGEM3Encoder
    from upig.rag.store import QdrantStore

    t0 = time.perf_counter()
    encoder = BGEM3Encoder.from_settings(settings, device=args.device, batch_size=args.batch_size)
    t_load = time.perf_counter() - t0
    print(f"encoder {encoder.name}@{encoder.revision[:10]} on {encoder.device} fp16={encoder.fp16} ({t_load:.1f}s)")

    t1 = time.perf_counter()
    encoded = encoder.encode([embed_text(c) for c in chunks], show_progress=True)
    t_embed = time.perf_counter() - t1
    truncated = sum(e.n_tokens > encoder.max_length for e in encoded)
    tokens = sorted(e.n_tokens for e in encoded)
    print(f"embedded {len(encoded)} chunks in {t_embed:.1f}s; tokens median={tokens[len(tokens) // 2]} "
          f"max={tokens[-1]}; truncated at {encoder.max_length}: {truncated}")

    store = QdrantStore.from_settings(settings, args.kb)
    t2 = time.perf_counter()
    store.recreate(encoder.dim)
    store.upsert(chunks, encoded, extra_payload={"embedding_model": encoder.name, "embedding_revision": encoder.revision})
    n_points = store.count()
    t_index = time.perf_counter() - t2
    store.close()
    if n_points != len(chunks):
        print(f"ERROR: collection has {n_points} points, expected {len(chunks)}", file=sys.stderr)
        return 2

    manifest = {
        "kb": args.kb,
        "created_at": utc_now(),
        "collection": store.collection,
        "qdrant": settings.qdrant_url or str(settings.qdrant_path),
        "vectors": {"dense": {"dim": encoder.dim, "distance": "cosine"}, "sparse": {"kind": "bge-m3 lexical weights", "modifier": None}},
        "embedding_model": encoder.name,
        "embedding_revision": encoder.revision,
        "embed_max_length": encoder.max_length,
        "fp16": encoder.fp16,
        "embed_text": "'<title> — <section>\\n\\n<text>'",
        "chunking": {"target_words": cfg.target_words, "max_words": cfg.max_words, "min_words": cfg.min_words,
                     "overlap_words": cfg.overlap_words, "config_file": str(cfg_path)},
        "excluded_doc_ids": excluded,
        "n_documents": len(docs),
        "n_chunks": len(chunks),
        "chunks_per_source": dict(Counter(c.source for c in chunks)),
        "chunk_file": str(chunk_path),
        "chunk_file_sha256": chunk_sha,
        "truncated_chunks": truncated,
        "timings_s": {"load_model": round(t_load, 1), "embed": round(t_embed, 1), "index": round(t_index, 1)},
    }
    manifest_path = chunk_path.with_suffix(".manifest.json")
    manifest_path.write_text(json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"indexed {n_points} points into '{store.collection}' ({t_index:.1f}s); manifest -> {manifest_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
