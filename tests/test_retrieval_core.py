"""Unit tests for BM25, RRF, metrics, chunking, and QA relevance labels."""

import math

import numpy as np
import pytest

from paperscout.eval.metrics import mrr_at_k, ndcg_at_k, recall_at_k
from paperscout.eval.qa import QAItem, evidence_overlap, is_relevant
from paperscout.ingest.chunking import Chunk, chunk_paper, fixed_windows, recursive_split
from paperscout.ingest.pdf import ParsedPaper, Section, clean_block, heading_key, is_heading
from paperscout.retrieval.bm25 import BM25, tokenize
from paperscout.retrieval.fusion import reciprocal_rank_fusion


# ---------------- BM25 ----------------
def test_tokenize_drops_stopwords_and_strips_plural():
    assert tokenize("The retrievers ARE dense, and BM25 is sparse.") == ["retriever", "dense", "bm25", "sparse"]


def test_bm25_matches_hand_computation():
    docs = ["dense retrieval", "sparse retrieval retrieval", "graph neural network"]
    bm = BM25(docs, k1=1.2, b=0.75)
    n, avgdl = 3, (2 + 3 + 3) / 3
    # "retrieval" occurs in docs 0 and 1 -> df = 2
    idf = math.log(1 + (n - 2 + 0.5) / (2 + 0.5))

    def term(tf, dl):
        return idf * tf * 2.2 / (tf + 1.2 * (1 - 0.75 + 0.75 * dl / avgdl))

    s = bm.scores("retrieval")
    assert s[0] == pytest.approx(term(1, 2))
    assert s[1] == pytest.approx(term(2, 3))
    assert s[2] == 0.0


def test_bm25_search_ranks_and_excludes_zero_scores():
    bm = BM25(["cat sat mat", "dog ran far", "cat cat dog"])
    hits = bm.search("cat", k=5)
    assert [d for d, _ in hits] == [2, 0]
    assert bm.search("unicorn") == []


def test_bm25_rare_terms_get_higher_idf():
    bm = BM25(["common rare", "common", "common", "common"])
    assert bm.idf["rare"] > bm.idf["common"] > 0


# ---------------- RRF ----------------
def test_rrf_rewards_agreement():
    fused = reciprocal_rank_fusion([[1, 2, 3], [2, 1, 4]], k=60)
    ids = [d for d, _ in fused]
    assert set(ids[:2]) == {1, 2} and ids[2:] == [3, 4]
    assert fused[0][1] == pytest.approx(1 / 61 + 1 / 62)


# ---------------- metrics ----------------
def test_metrics():
    rels = [False, True, False, True]
    assert recall_at_k(rels, 1) == 0 and recall_at_k(rels, 2) == 1
    assert mrr_at_k(rels, 4) == 0.5
    expected = (1 / math.log2(3) + 1 / math.log2(5)) / (1 + 1 / math.log2(3))
    assert ndcg_at_k(rels, 4, n_relevant=2) == pytest.approx(expected)
    assert ndcg_at_k([True], 10, n_relevant=1) == 1.0
    assert ndcg_at_k([False], 10, n_relevant=0) == 0.0


# ---------------- chunking ----------------
def test_fixed_windows_overlap_and_coverage():
    text = " ".join(f"w{i}" for i in range(450))
    wins = fixed_windows(text, size=200, overlap=40)
    assert [len(w.split()) for w in wins] == [200, 200, 130]
    assert wins[1].split()[0] == "w160"
    assert wins[-1].split()[-1] == "w449"


def test_recursive_split_respects_size_and_keeps_all_words():
    paras = ["Sentence one is here. " * 30, "Short para.", "Another short one."]
    text = "\n\n".join(paras)
    pieces = recursive_split(text, size=50)
    assert all(len(p.split()) <= 50 for p in pieces)
    assert sum(len(p.split()) for p in pieces) == len(text.split())


def _paper():
    return ParsedPaper("1234.5678", "T", [Section("1 Intro", "alpha " * 150), Section("2 Method", "beta " * 150)])


def test_section_chunks_never_cross_sections():
    chunks = chunk_paper(_paper(), "section", size=100)
    for c in chunks:
        assert len(set(c.text.split())) == 1
    assert {c.section for c in chunks} == {"1 Intro", "2 Method"}


def test_fixed_chunks_get_section_labels():
    chunks = chunk_paper(_paper(), "fixed", size=100)
    assert chunks[0].section == "1 Intro" and chunks[-1].section == "2 Method"
    assert chunks[0].chunk_id == "1234.5678::fixed::0"
    with pytest.raises(ValueError):
        chunk_paper(_paper(), "nope")


# ---------------- PDF heuristics ----------------
def test_heading_detection():
    assert is_heading("3.2 Dense Retrieval", 10, True, 10)
    assert is_heading("Introduction", 12, False, 10)
    assert not is_heading("Introduction", 10, False, 10)        # not styled
    assert not is_heading("G F B", 10, True, 10)                 # figure letters
    assert not is_heading("We propose a new method. " * 5, 10, True, 10)
    assert heading_key("4.1 Results") == "results"
    assert clean_block("retriev-\nal augmented\n generation") == "retrieval augmented generation"


# ---------------- QA relevance ----------------
def test_evidence_relevance_tolerates_boundary_split():
    ev = "our model improves recall at ten by four points on the test set"
    item = QAItem("q1", "?", "p1", ev)
    whole = Chunk("p1::x::0", "p1", "", "", "intro text " + ev + " more")
    half = Chunk("p1::x::1", "p1", "", "", "our model improves recall at ten by four")
    other_paper = Chunk("p2::x::0", "p2", "", "", ev)
    assert evidence_overlap(ev, whole.text) == 1.0
    assert is_relevant(item, whole) and is_relevant(item, half)
    assert not is_relevant(item, other_paper)
