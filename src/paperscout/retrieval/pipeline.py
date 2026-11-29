"""End-to-end retriever: first stage (BM25 / dense / hybrid) + optional reranker.

Every call returns per-stage latencies so the evaluation can report where
time is spent.
"""

from __future__ import annotations

import json
import time
from dataclasses import dataclass, field

from paperscout.config import INDEX_DIR, PARSED_DIR
from paperscout.ingest.chunking import Chunk, chunk_paper
from paperscout.ingest.pdf import ParsedPaper
from paperscout.retrieval.bm25 import BM25
from paperscout.retrieval.dense import DEFAULT_MODEL, DenseIndex
from paperscout.retrieval.fusion import reciprocal_rank_fusion
from paperscout.retrieval.rerank import DEFAULT_RERANKER, rerank

MODES = ("bm25", "dense", "hybrid")


@dataclass
class Hit:
    chunk: Chunk
    score: float


@dataclass
class RetrievalResult:
    hits: list[Hit]
    timings_ms: dict[str, float] = field(default_factory=dict)


def load_parsed_papers() -> list[ParsedPaper]:
    """Load every parsed paper JSON written by experiments/02_parse_and_index.py."""
    return [ParsedPaper.from_dict(json.loads(p.read_text("utf-8")))
            for p in sorted(PARSED_DIR.glob("*.json"))]


def build_chunks(papers: list[ParsedPaper], strategy: str) -> list[Chunk]:
    return [c for p in papers for c in chunk_paper(p, strategy)]


class Retriever:
    """Holds one chunk collection plus its BM25 and dense indexes."""

    def __init__(self, chunks: list[Chunk], strategy: str, dense_model: str = DEFAULT_MODEL,
                 reranker: str = DEFAULT_RERANKER, use_dense: bool = True) -> None:
        self.chunks = chunks
        self.strategy = strategy
        self.reranker = reranker
        self.bm25 = BM25([c.text for c in chunks])
        self.dense = None
        if use_dense:
            cache = INDEX_DIR / f"{strategy}__{dense_model.replace('/', '_')}.npy"
            self.dense = DenseIndex.build([c.text for c in chunks], dense_model, cache)

    def first_stage(self, query: str, mode: str, k: int) -> tuple[list[tuple[int, float]], dict]:
        """Run the first-stage retriever; returns ranked (chunk idx, score) and timings."""
        t: dict[str, float] = {}
        if mode not in MODES:
            raise ValueError(f"mode must be one of {MODES}")
        lists = {}
        if mode in ("bm25", "hybrid"):
            t0 = time.perf_counter()
            lists["bm25"] = self.bm25.search(query, k)
            t["bm25"] = (time.perf_counter() - t0) * 1e3
        if mode in ("dense", "hybrid"):
            if self.dense is None:
                raise RuntimeError("dense index was not built")
            t0 = time.perf_counter()
            lists["dense"] = self.dense.search(query, k)
            t["dense"] = (time.perf_counter() - t0) * 1e3
        if mode == "hybrid":
            t0 = time.perf_counter()
            ranked = reciprocal_rank_fusion([[d for d, _ in lst] for lst in lists.values()], top_n=k)
            t["fusion"] = (time.perf_counter() - t0) * 1e3
        else:
            ranked = lists[mode]
        return ranked, t

    def retrieve(self, query: str, mode: str = "hybrid", k: int = 10, use_rerank: bool = True,
                 n_candidates: int = 50) -> RetrievalResult:
        """Retrieve the top-``k`` chunks for ``query``.

        With reranking, the first stage returns ``n_candidates`` chunks which the
        cross-encoder reorders; otherwise the first stage returns ``k`` directly.
        """
        ranked, timings = self.first_stage(query, mode, n_candidates if use_rerank else k)
        if use_rerank:
            t0 = time.perf_counter()
            ranked = rerank(query, [(i, self.chunks[i].text) for i, _ in ranked], self.reranker)
            timings["rerank"] = (time.perf_counter() - t0) * 1e3
        hits = [Hit(self.chunks[i], s) for i, s in ranked[:k]]
        timings["total"] = sum(timings.values())
        return RetrievalResult(hits, timings)
