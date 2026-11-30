"""Hand labels for experiments/10_false_miss.py.

For each target question (BM25 had the gold chunk in its top 5, BM25 + cross-encoder
did not), one label per reranked top-5 chunk, in rank order:
1 = a reader could answer the question from this chunk alone, 0 = could not.
Labelled from the snippets in data/cache/false_miss_review.txt by Claude (the coding
assistant) on 2026-11-29. Rule used: the chunk must state the answer itself, not just
be on the same topic. Borderline calls were labelled 0 (strict) and are noted below,
so the count of false misses is a conservative lower bound.
"""

LABELS: dict[str, list[int]] = {
    "q002": [0, 0, 0, 0, 0],  # query-dropout rate: no chunk mentions it
    "q006": [0, 0, 0, 0, 0],  # [2] MST-R contributions say "multi-stage", not the multi-level fusion asked (borderline)
    "q014": [0, 0, 0, 0, 0],  # chunks name Vicuna-13B as reader but never say why (rate limit)
    "q036": [0, 0, 1, 0, 0],  # [3] same paper: robustness "against noise in retrieved documents"
    "q038": [1, 0, 0, 0, 0],  # [1] same paper abstract: bioinformatics KGs, SIB
    "q044": [0, 0, 0, 0, 0],  # [2] says use smaller embedding models, not "+ ranking model" (borderline)
    "q062": [0, 0, 0, 0, 0],  # [4] right paper, but the chunk discusses token init, not personalization
    "q065": [1, 0, 0, 0, 0],  # [1] same paper, different passage stating the finding
    "q077": [0, 0, 0, 0, 0],  # no chunk gives the effectiveness criterion
    "q080": [0, 0, 1, 0, 0],  # [3] "easy-to-use resource for the information retrieval community"
    "q091": [1, 0, 0, 0, 0],  # [1] Ragas paper itself: faster evaluation cycles (a different paper answers)
    "q092": [1, 1, 0, 0, 0],  # [1],[2] same paper, describe the RE's relevance scoring
    "q094": [0, 0, 0, 0, 0],  # [2] mentions page-snippet chunks but not page names (borderline)
    "q096": [0, 0, 0, 0, 0],  # no chunk contrasts generative vs extractive
}
