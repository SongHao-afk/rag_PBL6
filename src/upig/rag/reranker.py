"""Cross-encoder reranker (BAAI/bge-reranker-v2-m3).

Scores (query, passage) pairs jointly; the sigmoid of the logit is used as a relevance
probability, as in the model card's ``normalize=True``. Much more precise than vector similarity
but runs one forward pass per pair, so it is applied only to the fused candidate list.
"""
from __future__ import annotations

import logging
from typing import Sequence

from upig.config import resolve_device

log = logging.getLogger(__name__)


class BGEReranker:
    def __init__(self, model_name: str = "BAAI/bge-reranker-v2-m3", *, device: str = "auto", fp16: bool = True,
                 max_length: int = 1024, batch_size: int = 8) -> None:
        import torch
        from transformers import AutoModelForSequenceClassification, AutoTokenizer

        self._torch = torch
        self.name = model_name
        self.max_length = int(max_length)
        self.batch_size = max(1, int(batch_size))
        self.device = resolve_device(device)

        def load(local_only: bool):
            return (AutoTokenizer.from_pretrained(model_name, local_files_only=local_only),
                    AutoModelForSequenceClassification.from_pretrained(model_name, local_files_only=local_only))

        try:
            self.tokenizer, model = load(True)
        except OSError:
            log.info("%s not fully cached; downloading from the Hugging Face Hub", model_name)
            self.tokenizer, model = load(False)
        self.revision = getattr(model.config, "_commit_hash", None) or ""
        self.fp16 = bool(fp16 and self.device.type == "cuda")
        self.model = (model.half() if self.fp16 else model.float()).to(self.device).eval()

    @classmethod
    def from_settings(cls, settings, *, device: str | None = None) -> "BGEReranker":
        return cls(settings.reranker_model, device=device or settings.query_device, fp16=settings.rag_fp16,
                   max_length=settings.rerank_max_length)

    def score(self, query: str, passages: Sequence[str]) -> list[float]:
        torch = self._torch
        out: list[float] = []
        with torch.inference_mode():
            for start in range(0, len(passages), self.batch_size):
                batch = list(passages[start:start + self.batch_size])
                enc = self.tokenizer([query] * len(batch), batch, padding=True, truncation="only_second",
                                     max_length=self.max_length, return_tensors="pt").to(self.device)
                logits = self.model(**enc).logits.view(-1).float()
                out.extend(torch.sigmoid(logits).cpu().tolist())
        return out

    def close(self) -> None:
        self.model = None
        if self.device.type == "cuda":
            self._torch.cuda.empty_cache()
