"""Test-only helpers for the RAG layer. Nothing here is used for production indexing."""
from __future__ import annotations

import hashlib
import re

import numpy as np
import pytest

from upig.rag.encoders import Encoded

_WORD = re.compile(r"[a-z0-9]+")


class HashingEncoder:
    """Deterministic bag-of-words encoder (TEST ONLY): words hashed into a small dense vector and
    a sparse vector with one weight per word. Lets store/fusion tests run without downloading
    BGE-M3."""

    name = "test-hashing-encoder"
    dim = 64
    max_length = 512

    @staticmethod
    def _wid(word: str) -> int:
        return int(hashlib.md5(word.encode()).hexdigest()[:8], 16)

    def encode(self, texts, *, show_progress: bool = False):
        out = []
        for text in texts:
            words = _WORD.findall(text.lower())
            dense = np.zeros(self.dim, dtype=np.float32)
            sparse: dict[int, float] = {}
            for w in words:
                wid = self._wid(w)
                dense[wid % self.dim] += 1.0
                sparse[wid] = 1.0
            norm = float(np.linalg.norm(dense)) or 1.0
            out.append(Encoded(dense=dense / norm, sparse=sparse, n_tokens=len(words) + 2))
        return out


@pytest.fixture
def hashing_encoder() -> HashingEncoder:
    return HashingEncoder()
