"""Okapi BM25, implemented from scratch with a sparse inverted index.

Score of document d for query q (Robertson & Zaragoza, 2009):

    score(q, d) = sum_{t in q} idf(t) * tf(t,d) * (k1 + 1)
                                 / (tf(t,d) + k1 * (1 - b + b * |d| / avgdl))

    idf(t) = ln(1 + (N - df(t) + 0.5) / (df(t) + 0.5))

The "+1 inside the log" (Lucene's variant) keeps idf positive even for terms
that appear in more than half the documents.

Scoring is term-at-a-time over postings lists, so a query only touches the
documents that contain at least one query term.
"""

from __future__ import annotations

import math
import re
from collections import Counter, defaultdict

import numpy as np

TOKEN = re.compile(r"[a-z0-9]+(?:[-'][a-z0-9]+)*")
# Small English stopword list; deliberately short so technical words survive.
STOPWORDS = frozenset("""
a an the and or of to in on for with by from as at is are was were be been being this that
these those it its we our they their which what how does do did can could would should will
than then there here into such not no also has have had more most other some any each
""".split())


def tokenize(text: str) -> list[str]:
    """Lower-case, split on non-alphanumerics, drop stopwords and 1-char tokens.

    A light suffix strip (plural "s") merges e.g. "retrievers"/"retriever"
    without pulling in a stemmer dependency.
    """
    out = []
    for tok in TOKEN.findall(text.lower()):
        if tok in STOPWORDS or len(tok) < 2:
            continue
        if len(tok) > 4 and tok.endswith("s") and not tok.endswith("ss"):
            tok = tok[:-1]
        out.append(tok)
    return out


class BM25:
    """Inverted-index BM25 over a list of documents."""

    def __init__(self, docs: list[str], k1: float = 1.2, b: float = 0.75) -> None:
        self.k1, self.b = k1, b
        self.n_docs = len(docs)
        self.doc_len = np.zeros(self.n_docs, dtype=np.float64)
        postings: dict[str, list[tuple[int, int]]] = defaultdict(list)
        for i, doc in enumerate(docs):
            tf = Counter(tokenize(doc))
            self.doc_len[i] = sum(tf.values())
            for term, count in tf.items():
                postings[term].append((i, count))
        self.avgdl = float(self.doc_len.mean()) if self.n_docs else 0.0
        # Store each postings list as two numpy arrays for vectorised scoring.
        self.postings = {
            t: (np.array([d for d, _ in p], dtype=np.int64), np.array([c for _, c in p], dtype=np.float64))
            for t, p in postings.items()
        }
        self.idf = {t: self._idf(len(p[0])) for t, p in self.postings.items()}
        # Precompute the length-normalisation term k1 * (1 - b + b*|d|/avgdl).
        self._norm = self.k1 * (1 - self.b + self.b * self.doc_len / max(self.avgdl, 1e-9))

    def _idf(self, df: int) -> float:
        return math.log(1 + (self.n_docs - df + 0.5) / (df + 0.5))

    def scores(self, query: str) -> np.ndarray:
        """BM25 score of every document for ``query`` (zeros where no term matches)."""
        out = np.zeros(self.n_docs, dtype=np.float64)
        for term, qtf in Counter(tokenize(query)).items():
            if term not in self.postings:
                continue
            docs, tf = self.postings[term]
            # Repeated query terms count once per occurrence (standard BM25 w/o k3).
            out[docs] += qtf * self.idf[term] * tf * (self.k1 + 1) / (tf + self._norm[docs])
        return out

    def search(self, query: str, k: int = 10) -> list[tuple[int, float]]:
        """Top-``k`` (doc index, score) pairs, highest first; zero-score docs excluded."""
        s = self.scores(query)
        k = min(k, int((s > 0).sum()))
        if k == 0:
            return []
        top = np.argpartition(-s, k - 1)[:k]
        top = top[np.argsort(-s[top], kind="stable")]
        return [(int(i), float(s[i])) for i in top]
