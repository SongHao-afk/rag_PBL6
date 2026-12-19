"""BGE-M3 encoder producing a dense and a sparse (lexical) vector from one forward pass.

Implemented directly on ``transformers`` (no FlagEmbedding dependency), following the BGE-M3
model card / reference implementation:

* dense  = L2-normalised hidden state of the first token ([CLS]);
* sparse = ``relu(sparse_linear(hidden_states))`` per token, keeping the maximum weight per
  token id and dropping special tokens; the relevance of two texts is the dot product of their
  lexical weights, which is what Qdrant's sparse vectors compute.

Both vectors come from the same model, so the hybrid retriever needs no second model.
"""
from __future__ import annotations

import logging
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable, Protocol, Sequence

import numpy as np

from upig.config import resolve_device

log = logging.getLogger(__name__)


@dataclass
class Encoded:
    dense: np.ndarray            # float32, L2-normalised
    sparse: dict[int, float]     # token id -> weight (> 0)
    n_tokens: int                # tokens before truncation (incl. special tokens)


class Encoder(Protocol):
    name: str
    dim: int
    max_length: int

    def encode(self, texts: Sequence[str], *, show_progress: bool = False) -> list[Encoded]: ...


def lexical_weights(input_ids: Iterable[int], weights: Iterable[float], skip_ids: set[int]) -> dict[int, float]:
    """Max weight per token id, ignoring special tokens and non-positive weights."""
    out: dict[int, float] = {}
    for tid, w in zip(input_ids, weights):
        tid = int(tid)
        w = float(w)
        if tid in skip_ids or w <= 0.0:
            continue
        if w > out.get(tid, 0.0):
            out[tid] = w
    return out


class BGEM3Encoder:
    """Dense + sparse BGE-M3 embeddings. Loads from the local Hugging Face cache when possible."""

    def __init__(self, model_name: str = "BAAI/bge-m3", *, device: str = "auto", fp16: bool = True,
                 max_length: int = 1024, batch_size: int = 8) -> None:
        import torch
        from transformers import AutoModel, AutoTokenizer

        self.name = model_name
        self.max_length = int(max_length)
        self.batch_size = max(1, int(batch_size))
        self.device = resolve_device(device)
        self._torch = torch

        def load(local_only: bool):
            tok = AutoTokenizer.from_pretrained(model_name, local_files_only=local_only)
            model = AutoModel.from_pretrained(model_name, local_files_only=local_only)
            return tok, model, self._sparse_path(model_name, local_only)

        try:
            self.tokenizer, model, sparse_path = load(True)
        except OSError:
            log.info("%s not fully cached; downloading from the Hugging Face Hub", model_name)
            self.tokenizer, model, sparse_path = load(False)

        self.revision = getattr(model.config, "_commit_hash", None) or ""
        self.dim = int(model.config.hidden_size)
        self.fp16 = bool(fp16 and self.device.type == "cuda")
        self.model = (model.half() if self.fp16 else model.float()).to(self.device).eval()

        state = torch.load(sparse_path, map_location="cpu", weights_only=True)
        self.sparse_linear = torch.nn.Linear(self.dim, 1)
        self.sparse_linear.load_state_dict(state)
        self.sparse_linear = self.sparse_linear.float().to(self.device).eval()

        t = self.tokenizer
        self.skip_ids = {i for i in (t.cls_token_id, t.eos_token_id, t.pad_token_id, t.unk_token_id,
                                     t.bos_token_id, t.sep_token_id) if i is not None}

    @staticmethod
    def _sparse_path(model_name: str, local_only: bool) -> str:
        local = Path(model_name) / "sparse_linear.pt"
        if local.is_file():
            return str(local)
        from huggingface_hub import hf_hub_download

        return hf_hub_download(model_name, "sparse_linear.pt", local_files_only=local_only)

    @classmethod
    def from_settings(cls, settings, *, device: str | None = None, batch_size: int | None = None) -> "BGEM3Encoder":
        return cls(settings.embedding_model, device=device or settings.rag_device, fp16=settings.rag_fp16,
                   max_length=settings.embed_max_length, batch_size=batch_size or settings.embed_batch_size)

    def encode(self, texts: Sequence[str], *, show_progress: bool = False) -> list[Encoded]:
        torch = self._torch
        texts = list(texts)
        if not texts:
            return []
        lengths = [len(ids) for ids in self.tokenizer(texts, add_special_tokens=True, truncation=False)["input_ids"]]
        order = sorted(range(len(texts)), key=lambda i: -lengths[i])     # similar lengths per batch
        out: list[Encoded | None] = [None] * len(texts)
        batches = [order[i:i + self.batch_size] for i in range(0, len(order), self.batch_size)]
        iterator = batches
        if show_progress:
            try:
                from tqdm import tqdm

                iterator = tqdm(batches, desc="embed", unit="batch")
            except ImportError:
                pass
        with torch.inference_mode():
            for idx in iterator:
                enc = self.tokenizer([texts[i] for i in idx], padding=True, truncation=True,
                                     max_length=self.max_length, return_tensors="pt").to(self.device)
                hidden = self.model(**enc).last_hidden_state
                dense = torch.nn.functional.normalize(hidden[:, 0].float(), dim=-1).cpu().numpy()
                weights = torch.relu(self.sparse_linear(hidden.float())).squeeze(-1).cpu().numpy()
                ids = enc["input_ids"].cpu().numpy()
                for row, i in enumerate(idx):
                    out[i] = Encoded(dense=dense[row].astype(np.float32),
                                     sparse=lexical_weights(ids[row], weights[row], self.skip_ids),
                                     n_tokens=lengths[i])
        return out  # type: ignore[return-value]

    def close(self) -> None:
        """Free GPU memory (e.g. before loading the LLM on a small GPU)."""
        self.model = None
        self.sparse_linear = None
        if self.device.type == "cuda":
            self._torch.cuda.empty_cache()
