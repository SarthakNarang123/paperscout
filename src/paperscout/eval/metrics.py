"""Ranking metrics with binary relevance.

Relevance is decided per *chunk* by the caller (see ``eval.qa``): a chunk is
relevant if it contains the gold evidence passage. Because a long evidence
string may straddle a chunk boundary, several chunks can be relevant.

* recall@k  - did any relevant chunk appear in the top k? (a.k.a. hit rate /
              success@k; we use this "any relevant" form because one evidence
              chunk is enough to answer the question)
* MRR@k     - 1 / rank of the first relevant chunk (0 if none in top k)
* nDCG@k    - DCG / ideal DCG with gain 1 for relevant chunks:
              DCG = sum_i rel_i / log2(i + 1), i starting at 1
"""

from __future__ import annotations

import math


def recall_at_k(rels: list[bool], k: int) -> float:
    return float(any(rels[:k]))


def mrr_at_k(rels: list[bool], k: int) -> float:
    for i, r in enumerate(rels[:k], start=1):
        if r:
            return 1.0 / i
    return 0.0


def ndcg_at_k(rels: list[bool], k: int, n_relevant: int) -> float:
    """nDCG with binary gains; ``n_relevant`` = total relevant chunks in the corpus."""
    dcg = sum(1.0 / math.log2(i + 1) for i, r in enumerate(rels[:k], start=1) if r)
    ideal = sum(1.0 / math.log2(i + 1) for i in range(1, min(n_relevant, k) + 1))
    return dcg / ideal if ideal > 0 else 0.0
