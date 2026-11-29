"""Reciprocal rank fusion (Cormack, Clarke & Buettcher, SIGIR 2009).

    RRF(d) = sum_r 1 / (k + rank_r(d))

with rank starting at 1 and k = 60 as in the original paper. RRF uses only
ranks, so it needs no score calibration between BM25 (unbounded) and cosine
similarity (in [-1, 1]).
"""

from __future__ import annotations


def reciprocal_rank_fusion(rankings: list[list[int]], k: int = 60,
                           top_n: int | None = None) -> list[tuple[int, float]]:
    """Fuse several ranked lists of doc ids into one list of (doc id, RRF score)."""
    scores: dict[int, float] = {}
    for ranking in rankings:
        for rank, doc in enumerate(ranking, start=1):
            scores[doc] = scores.get(doc, 0.0) + 1.0 / (k + rank)
    # Sort by score desc, then doc id for deterministic tie-breaking.
    fused = sorted(scores.items(), key=lambda x: (-x[1], x[0]))
    return fused[:top_n] if top_n else fused
