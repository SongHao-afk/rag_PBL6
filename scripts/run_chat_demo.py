"""Start the local KB1 chat demo: a web page where you type questions and read cited answers.

    python scripts/run_chat_demo.py                 # then open http://127.0.0.1:8000
    python scripts/run_chat_demo.py --no-rerank     # faster start, less precise ranking
    python scripts/run_chat_demo.py --device cpu    # keep the GPU free (reranking on CPU is slow)
    python scripts/run_chat_demo.py --host 0.0.0.0 --port 8001
        # let the U-PIG backend on another machine call /api/explain; needs RAG_API_KEY in .env
        # (the backend sends the same value as RAG_EXPLAIN_API_KEY). Only this machine may call
        # without the key.

Needs the index (python scripts/index_kb.py) and Ollama running with the model pulled.
While the server runs it holds the embedded Qdrant folder: stop it before running index_kb.py
or ask_kb.py.
"""
from __future__ import annotations

import argparse
import dataclasses
import sys
from pathlib import Path

# A copied virtualenv may still point its editable install at a different checkout.
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
import upig.rag  # noqa: F401  (sets USE_TF=0 before transformers is imported)
from upig.config import Settings


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--host", default="127.0.0.1",
                    help="127.0.0.1: only this machine; 0.0.0.0: other machines too, with RAG_API_KEY")
    ap.add_argument("--port", type=int, default=6969)
    ap.add_argument("--device", default="auto", help="device for embedding + reranking: auto | cuda | cpu")
    ap.add_argument("--no-rerank", action="store_true")
    ap.add_argument("--model", default=None, help="default Ollama model (default LLM_MODEL)")
    args = ap.parse_args(argv)

    import uvicorn

    from upig.demo.chat_app import build_service, create_app

    settings = Settings.from_env()
    if args.model:
        settings = dataclasses.replace(settings, llm_model=args.model)
    if args.host not in ("127.0.0.1", "localhost"):
        if settings.rag_api_key:
            print(f"Listening on {args.host}: other machines must send X-API-Key (RAG_API_KEY).", file=sys.stderr)
        else:
            print(f"WARNING: listening on {args.host} but RAG_API_KEY is not set: other machines are refused.",
                  file=sys.stderr)
    app = create_app(lambda: build_service(settings, device=args.device, rerank=not args.no_rerank),
                     api_key=settings.rag_api_key)
    print(f"Loading models... then open http://{args.host}:{args.port}  (Ctrl+C to stop)")
    uvicorn.run(app, host=args.host, port=args.port, log_level="info")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
