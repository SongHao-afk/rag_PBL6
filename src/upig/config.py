"""Environment-driven configuration (12-factor). Loads an optional ``.env`` at the project root.

Every module receives a ``Settings`` instance instead of reading ``os.environ`` itself, so tests
can build isolated configurations with ``dataclasses.replace``.
"""
from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path

from dotenv import load_dotenv

ROOT = Path(__file__).resolve().parents[2]
load_dotenv(ROOT / ".env")


def _bool(name: str, default: bool) -> bool:
    return os.getenv(name, str(default)).strip().lower() in {"1", "true", "yes", "on"}


def _path(name: str, default: str | Path) -> Path:
    value = Path(os.getenv(name, str(default)))
    return value if value.is_absolute() else ROOT / value


def _list(name: str, default: str = "") -> tuple[str, ...]:
    return tuple(s.strip() for s in os.getenv(name, default).split(",") if s.strip())


@dataclass(frozen=True)
class Settings:
    # --- paths ---------------------------------------------------------------------------
    root: Path = ROOT
    data_dir: Path = ROOT / "data"
    configs_dir: Path = ROOT / "configs"
    checkpoint_path: Path = ROOT / "models" / "upig_v5_xai_best.pt"
    artifacts_dir: Path = ROOT / "artifacts"
    # --- model / XAI -----------------------------------------------------------------------
    device: str = "auto"                     # auto | cpu | cuda
    ig_steps: int = 32
    xai_stability_runs: int = 0              # >0 enables perturbation-stability diagnostics (slower)
    # --- knowledge bases -------------------------------------------------------------------
    http_user_agent: str = "upig-kb-builder/0.1 (academic phishing-XAI research)"
    http_contact: str = ""                   # optional contact appended to the UA (Wikimedia policy)
    http_min_interval_s: float = 1.0         # politeness delay per host
    http_timeout_s: float = 30.0
    brand_db_path: Path = ROOT / "data" / "brand" / "brands.sqlite"
    reputation_db_path: Path = ROOT / "data" / "reputation" / "reputation.sqlite"
    phishtank_app_key: str = ""
    virustotal_api_key: str = ""
    virustotal_enabled: bool = False         # sends the URL to a third party; off by default
    # --- RAG -------------------------------------------------------------------------------
    qdrant_url: str = ""                     # empty -> embedded local mode at qdrant_path
    qdrant_path: Path = ROOT / "data" / "qdrant"
    qdrant_api_key: str = ""
    collection_prefix: str = "upig_kb"
    embedding_model: str = "BAAI/bge-m3"
    reranker_model: str = "BAAI/bge-reranker-v2-m3"
    rag_device: str = "auto"
    rag_fp16: bool = True
    embed_batch_size: int = 8
    embed_max_length: int = 1024
    rerank_max_length: int = 1024
    retrieval_mode: str = "hybrid"           # dense | sparse | hybrid (several queries are fused with RRF)
    retrieval_rerank: bool = False           # cross-encoder reranking with reranker_model
    retrieval_top_k: int = 4                 # chunks given to the LLM (kept small for a 1.5B model)
    retrieval_candidates: int = 30           # per query and per vector type, before fusion / reranking
    retrieval_per_doc_cap: int = 2           # at most this many chunks from one source document
    retrieval_min_dense: float = 0.45        # best dense cosine below this -> "no relevant document"
    retrieval_min_rerank: float = 0.05       # chunks under this reranker probability are dropped
    rrf_k: int = 60
    query_device: str = "cpu"                # query encoding + reranking at serving time (GPU left to the LLM)
    # --- LLM (local, Ollama) ---------------------------------------------------------------
    llm_provider: str = "ollama"             # ollama | template
    llm_model: str = "qwen2.5:1.5b-instruct"
    ollama_url: str = "http://localhost:11434"
    llm_temperature: float = 0.0
    llm_num_ctx: int = 8192                  # prompt (~3k tokens for 4 chunks) + answer must fit
    llm_num_predict: int = 700
    llm_keep_alive: str = "10m"
    llm_timeout_s: float = 180.0
    report_language: str = "vi"              # vi | en
    llm_repair_attempts: int = 1
    explain_llm_model: str = "qwen2.5:3b-instruct"
    explain_rewrite_queries: bool = False    # let the LLM reword each page search (slower; refused if it drops details)
    scan_base_url: str = ""
    scan_api_key: str = field(default="", repr=False)
    # Shared secret for calls from other machines (the U-PIG backend sends it as X-API-Key).
    rag_api_key: str = field(default="", repr=False)
    # --- external brand lookup (reused from the U-PIG v3 backend) ---------------------------
    brand_lookup_enabled: bool = False
    brand_lookup_base_url: str = ""
    brand_lookup_api_path: str = ""
    brand_lookup_timeout_seconds: float = 180
    brand_lookup_http_timeout_seconds: float = 15
    brand_lookup_cache_ttl_seconds: int = 86400
    # --- API -------------------------------------------------------------------------------
    api_key: str = ""
    cors_origins: tuple[str, ...] = field(default_factory=tuple)
    enable_browser: bool = True
    enable_requests: bool = True
    navigation_timeout_ms: int = 20000
    requests_timeout_s: int = 12
    max_pending_scans: int = 8
    job_ttl_seconds: int = 3600
    explain_on_scan: bool = True

    @property
    def user_agent(self) -> str:
        return f"{self.http_user_agent}; contact: {self.http_contact}" if self.http_contact else self.http_user_agent

    @classmethod
    def from_env(cls) -> "Settings":
        e = os.getenv
        return cls(
            data_dir=_path("UPIG_DATA_DIR", "data"),
            configs_dir=_path("UPIG_CONFIGS_DIR", "configs"),
            checkpoint_path=_path("UPIG_CHECKPOINT", "models/upig_v5_xai_best.pt"),
            artifacts_dir=_path("UPIG_ARTIFACTS_DIR", "artifacts"),
            device=e("UPIG_DEVICE", "auto"),
            ig_steps=max(2, int(e("UPIG_IG_STEPS", 32))),
            xai_stability_runs=max(0, int(e("UPIG_XAI_STABILITY_RUNS", 0))),
            http_user_agent=e("KB_HTTP_USER_AGENT", cls.http_user_agent),
            http_contact=e("KB_HTTP_CONTACT", ""),
            http_min_interval_s=float(e("KB_HTTP_MIN_INTERVAL_S", 1.0)),
            http_timeout_s=float(e("KB_HTTP_TIMEOUT_S", 30)),
            brand_db_path=_path("BRAND_DB_PATH", "data/brand/brands.sqlite"),
            reputation_db_path=_path("REPUTATION_DB_PATH", "data/reputation/reputation.sqlite"),
            phishtank_app_key=e("PHISHTANK_APP_KEY", ""),
            virustotal_api_key=e("VIRUSTOTAL_API_KEY", ""),
            virustotal_enabled=_bool("VIRUSTOTAL_ENABLED", False),
            qdrant_url=e("QDRANT_URL", ""),
            qdrant_path=_path("QDRANT_PATH", "data/qdrant"),
            qdrant_api_key=e("QDRANT_API_KEY", ""),
            collection_prefix=e("QDRANT_COLLECTION_PREFIX", "upig_kb"),
            embedding_model=e("EMBEDDING_MODEL", "BAAI/bge-m3"),
            reranker_model=e("RERANKER_MODEL", "BAAI/bge-reranker-v2-m3"),
            rag_device=e("RAG_DEVICE", "auto"),
            rag_fp16=_bool("RAG_FP16", True),
            embed_batch_size=max(1, int(e("EMBED_BATCH_SIZE", 8))),
            embed_max_length=int(e("EMBED_MAX_LENGTH", 1024)),
            rerank_max_length=int(e("RERANK_MAX_LENGTH", 1024)),
            retrieval_mode=e("RETRIEVAL_MODE", "hybrid"),
            retrieval_rerank=_bool("RETRIEVAL_RERANK", False),
            retrieval_top_k=max(1, int(e("RETRIEVAL_TOP_K", 4))),
            retrieval_candidates=max(1, int(e("RETRIEVAL_CANDIDATES", 30))),
            retrieval_per_doc_cap=max(1, int(e("RETRIEVAL_PER_DOC_CAP", 2))),
            retrieval_min_dense=float(e("RETRIEVAL_MIN_DENSE", 0.45)),
            retrieval_min_rerank=float(e("RETRIEVAL_MIN_RERANK", 0.05)),
            rrf_k=int(e("RRF_K", 60)),
            query_device=e("QUERY_DEVICE", "cpu"),
            llm_provider=e("LLM_PROVIDER", "ollama"),
            llm_model=e("LLM_MODEL", "qwen2.5:1.5b-instruct"),
            ollama_url=e("OLLAMA_URL", "http://localhost:11434").rstrip("/"),
            llm_temperature=float(e("LLM_TEMPERATURE", 0.0)),
            llm_num_ctx=int(e("LLM_NUM_CTX", 8192)),
            llm_num_predict=int(e("LLM_NUM_PREDICT", 700)),
            llm_keep_alive=e("LLM_KEEP_ALIVE", "10m"),
            llm_timeout_s=float(e("LLM_TIMEOUT_S", 180)),
            report_language=e("REPORT_LANGUAGE", "vi"),
            llm_repair_attempts=max(0, int(e("LLM_REPAIR_ATTEMPTS", 1))),
            explain_llm_model=e("EXPLAIN_LLM_MODEL", "qwen2.5:3b-instruct"),
            explain_rewrite_queries=_bool("EXPLAIN_REWRITE_QUERIES", False),
            scan_base_url=e("UPIG_SCAN_BASE_URL", "").strip().rstrip("/"),
            scan_api_key=e("UPIG_SCAN_API_KEY", "").strip(),
            rag_api_key=e("RAG_API_KEY", "").strip(),
            brand_lookup_enabled=_bool("BRAND_LOOKUP_ENABLED", False),
            brand_lookup_base_url=e("BRAND_LOOKUP_BASE_URL", "").strip(),
            brand_lookup_api_path=e("BRAND_LOOKUP_API_PATH", "").strip(),
            brand_lookup_timeout_seconds=max(.1, float(e("BRAND_LOOKUP_TIMEOUT_SECONDS", 180))),
            brand_lookup_http_timeout_seconds=max(.1, float(e("BRAND_LOOKUP_HTTP_TIMEOUT_SECONDS", 15))),
            brand_lookup_cache_ttl_seconds=max(0, int(e("BRAND_LOOKUP_CACHE_TTL_SECONDS", 86400))),
            api_key=e("API_KEY", ""),
            cors_origins=_list("CORS_ORIGINS"),
            enable_browser=_bool("ENABLE_BROWSER", True),
            enable_requests=_bool("ENABLE_REQUESTS", True),
            navigation_timeout_ms=max(1000, int(e("NAVIGATION_TIMEOUT_MS", 20000))),
            requests_timeout_s=max(2, int(e("REQUESTS_TIMEOUT_S", 12))),
            max_pending_scans=max(1, int(e("MAX_PENDING_SCANS", 8))),
            job_ttl_seconds=max(60, int(e("JOB_TTL_SECONDS", 3600))),
            explain_on_scan=_bool("EXPLAIN_ON_SCAN", True),
        )


def resolve_device(name: str):
    import torch

    name = (name or "auto").lower()
    if name not in {"auto", "cpu", "cuda"}:
        raise ValueError("device must be auto, cpu or cuda")
    if name == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA requested but unavailable")
    return torch.device("cuda" if (name == "cuda" or (name == "auto" and torch.cuda.is_available())) else "cpu")
