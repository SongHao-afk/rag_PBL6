"""Reciprocal Rank Fusion (Cormack, Clarke & Büttcher, SIGIR 2009).

score(d) = sum_i  w_i / (k + rank_i(d)), ranks 1-based; documents missing from a list get nothing
from it. Done client-side (not Qdrant's built-in fusion) so the dense / sparse / hybrid ablation
uses exactly the same candidate lists and the per-list ranks can be logged.
"""
from __future__ import annotations

from typing import Sequence


def reciprocal_rank_fusion(rankings: Sequence[Sequence[str]], *, k: int = 60,
                           weights: Sequence[float] | None = None) -> list[tuple[str, float]]:
    if weights is not None and len(weights) != len(rankings):
        raise ValueError("one weight per ranking")
    scores: dict[str, float] = {}
    for i, ranking in enumerate(rankings):
        w = 1.0 if weights is None else float(weights[i])
        seen: set[str] = set()
        rank = 0
        for key in ranking:
            if key in seen:            # duplicates inside one list count once, at the best rank
                continue
            seen.add(key)
            rank += 1
            scores[key] = scores.get(key, 0.0) + w / (k + rank)
    return sorted(scores.items(), key=lambda kv: (-kv[1], kv[0]))
