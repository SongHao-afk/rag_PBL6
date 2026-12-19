"""Ask the KB1 knowledge base a question: Qdrant retrieval -> Qwen (Ollama) answer with citations.

    python scripts/ask_kb.py "What is typosquatting and how do attackers use it?"
    python scripts/ask_kb.py "Trang đăng nhập giả mạo đánh cắp mật khẩu như thế nào?" --rerank
    python scripts/ask_kb.py -i                      # interactive: models load once, ask many questions
    python scripts/ask_kb.py "..." --no-llm          # retrieval only (no Ollama needed)
    python scripts/ask_kb.py "..." --show-prompt     # print the exact prompt sent to the LLM

Requires: the index (python scripts/index_kb.py) and, unless --no-llm, a running Ollama with the
model pulled (ollama pull qwen2.5:1.5b-instruct).
"""
from __future__ import annotations

import argparse
import json
import sys
import time

import upig.rag  # noqa: F401  (sets USE_TF=0 before transformers is imported)
from upig.config import Settings


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("question", nargs="?")
    ap.add_argument("-i", "--interactive", action="store_true")
    ap.add_argument("--kb", default="cyber")
    ap.add_argument("--mode", choices=["dense", "sparse", "hybrid"], default=None)
    ap.add_argument("--top-k", type=int, default=None)
    ap.add_argument("--rerank", action="store_true", help="rerank candidates with bge-reranker-v2-m3")
    ap.add_argument("--model", default=None, help="Ollama model (default LLM_MODEL)")
    ap.add_argument("--lang", choices=["vi", "en"], default=None)
    ap.add_argument("--device", default=None, help="device for query encoding / reranking (default QUERY_DEVICE=cpu)")
    ap.add_argument("--no-llm", action="store_true")
    ap.add_argument("--show-prompt", action="store_true")
    ap.add_argument("--json", action="store_true", help="print the full result as JSON")
    args = ap.parse_args(argv)
    if not args.question and not args.interactive:
        ap.error("give a question or use -i")
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    if hasattr(sys.stdin, "reconfigure"):
        sys.stdin.reconfigure(encoding="utf-8")

    from upig.llm.kb_qa import answer_question, render
    from upig.llm.ollama import OllamaClient, OllamaError
    from upig.rag.encoders import BGEM3Encoder
    from upig.rag.retriever import Retriever
    from upig.rag.store import QdrantStore

    settings = Settings.from_env()
    lang = args.lang or settings.report_language
    llm = None
    if not args.no_llm:
        llm = OllamaClient.from_settings(settings, model=args.model)
        try:
            llm.ensure_model()
        except OllamaError as e:
            print(f"LLM unavailable: {e}\n(use --no-llm to test retrieval only)", file=sys.stderr)
            return 1

    store = QdrantStore.from_settings(settings, args.kb)
    if not store.exists():
        print(f"Collection '{store.collection}' not found. Run: python scripts/index_kb.py {args.kb}", file=sys.stderr)
        return 1
    t = time.perf_counter()
    device = args.device or settings.query_device
    encoder = BGEM3Encoder.from_settings(settings, device=device)
    reranker = None
    if args.rerank or settings.retrieval_rerank:
        from upig.rag.reranker import BGEReranker

        reranker = BGEReranker.from_settings(settings, device=device)
    retriever = Retriever.from_settings(settings, encoder, store, reranker=reranker)
    print(f"[ready in {time.perf_counter() - t:.1f}s: {store.count()} chunks, encoder on {encoder.device}"
          f"{', reranker on' if reranker else ''}{', LLM ' + llm.model if llm else ', no LLM'}]")

    def ask(question: str) -> None:
        if llm is None:
            r = retriever.retrieve([question], top_k=args.top_k or settings.retrieval_top_k,
                                   mode=args.mode or settings.retrieval_mode, rerank=bool(reranker))
            print(f"\nbest dense={r.best_dense:.3f} insufficient={r.insufficient} timings={r.timings_ms}")
            for c in r.chunks:
                print(f"[{c.cid}] score={c.score:.4f} dense={c.dense if c.dense is None else round(c.dense, 3)} "
                      f"{c.title} — {c.payload.get('section', '')}\n     {c.payload.get('source_url', '')}")
            return
        res = answer_question(question, retriever, llm, settings, mode=args.mode, top_k=args.top_k,
                              rerank=bool(reranker), language=lang)
        if args.show_prompt and res.messages:
            print("\n----- PROMPT -----")
            for m in res.messages:
                print(f"<{m['role']}>\n{m['content']}\n")
        if args.json:
            print(json.dumps({
                "question": res.question,
                "retrieval": {"best_dense": res.retrieval.best_dense, "insufficient": res.retrieval.insufficient,
                              "mode": res.retrieval.mode, "reranked": res.retrieval.reranked,
                              "sparse_skipped": res.retrieval.sparse_skipped,
                              "chunks": [{"cid": c.cid, "chunk_id": c.chunk_id, "score": c.score, "dense": c.dense,
                                          "rerank": c.rerank, "title": c.title, "url": c.payload.get("source_url")}
                                         for c in res.retrieval.chunks]},
                "answer": {"points": [p.__dict__ for p in res.answer.points], "insufficient": res.answer.insufficient,
                           "fallback": res.answer.fallback, "issues": res.answer.issues},
                "llm": res.llm.__dict__ if res.llm else None, "timings_ms": res.timings_ms,
            }, ensure_ascii=False, indent=2))
            return
        print()
        print(render(res, language=lang))
        info = [f"retrieval {res.retrieval.mode}{'+rerank' if res.retrieval.reranked else ''}",
                f"best dense {res.retrieval.best_dense:.2f}"]
        if res.retrieval.sparse_skipped:
            info.append("sparse skipped (non-English query)")
        if res.llm:
            info.append(f"LLM {res.llm.output_tokens} tok in {res.llm.total_s:.1f}s ({res.llm.tokens_per_s:.0f} tok/s, "
                        f"prompt {res.llm.prompt_tokens} tok)")
        info.append("timings " + ", ".join(f"{k} {v:.0f}ms" for k, v in res.timings_ms.items()))
        if len(res.retrieval.queries) > 1:
            info.append("queries " + " / ".join(repr(q) for q in res.retrieval.queries))
        print("\n[" + " | ".join(info) + "]")
        if res.answer.issues:
            print("[validator: " + "; ".join(res.answer.issues) + "]")

    try:
        if args.question:
            ask(args.question)
        if args.interactive:
            print("Nhập câu hỏi (Enter trống để thoát).")
            while True:
                try:
                    q = input("\n? ").strip()
                except (EOFError, KeyboardInterrupt):
                    break
                if not q:
                    break
                ask(q)
    finally:
        store.close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
