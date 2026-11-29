"""Agent-loop tests with a fake retriever (no models needed) plus one slow NLI test."""

import pytest

from paperscout.agent import loop
from paperscout.agent.loop import Agent
from paperscout.agent.verifier import ClaimCheck, citation_precision, split_claims
from paperscout.ingest.chunking import Chunk
from paperscout.retrieval.bm25 import BM25
from paperscout.retrieval.pipeline import Hit, RetrievalResult

TEXTS = [
    "ColBERT uses late interaction over token embeddings. It is efficient at search time.",
    "BM25 is a sparse lexical ranking function based on term frequency and idf weighting.",
    "Reciprocal rank fusion combines rankings using the reciprocal of each rank.",
]


class FakeRetriever:
    """Returns chunks ranked by BM25, with a configurable fake rerank score."""

    def __init__(self, score: float = 5.0):
        self.chunks = [Chunk(f"p{i}::x::0", f"p{i}", f"Paper {i}", "1 Intro", t) for i, t in enumerate(TEXTS)]
        self.bm25 = BM25(TEXTS)
        self.score = score
        self.queries = []

    def retrieve(self, query, mode="hybrid", k=5):
        self.queries.append(query)
        hits = [Hit(self.chunks[i], self.score - r) for r, (i, _) in enumerate(self.bm25.search(query, k))]
        return RetrievalResult(hits)


@pytest.fixture(autouse=True)
def no_nli(monkeypatch):
    """Replace the NLI verifier with a trivial one so tests need no model download."""
    monkeypatch.setattr(loop, "verify", lambda ans, ctx: [
        ClaimCheck(s, c, 1.0, bool(c)) for s, c in split_claims(ans)])


def test_split_claims_handles_trailing_markers():
    claims = split_claims("BM25 is sparse [1]. RRF fuses ranks. [2][3] No citation here.")
    assert claims == [("BM25 is sparse.", [1]), ("RRF fuses ranks.", [2, 3]), ("No citation here.", [])]


def test_citation_precision():
    checks = [ClaimCheck("a", [1], 0.9, True), ClaimCheck("b", [2], 0.1, False), ClaimCheck("c", [], 0, False)]
    assert citation_precision(checks) == 0.5


def test_extractive_agent_answers_with_citations():
    agent = Agent(FakeRetriever(score=5.0), llm=None, k=2)
    res = agent.run("What ranking function uses term frequency and idf?")
    assert "[1]" in res.answer and "term frequency" in res.answer
    assert [t["step"] for t in res.trace] == ["plan", "retrieve", "judge", "verify"]


def test_low_confidence_triggers_prf_rewrite():
    fr = FakeRetriever(score=-3.0)  # below min_logit -> judged insufficient
    agent = Agent(fr, llm=None, k=2, max_rounds=1)
    res = agent.run("late interaction search")
    steps = [t["step"] for t in res.trace]
    assert "rewrite" in steps
    rewritten = next(t["query"] for t in res.trace if t["step"] == "rewrite")
    assert rewritten.startswith("late interaction search ") and len(rewritten.split()) > 3


class EchoLLM:
    name = "echo"

    def __init__(self):
        self.prompts = []

    def complete(self, system, prompt, max_tokens=600):
        self.prompts.append(prompt)
        if "search queries" in prompt:
            return "bm25 idf\nterm frequency"
        if "SUFFICIENT" in prompt:
            return "SUFFICIENT"
        return "BM25 is a sparse lexical ranking function. [1]"


def test_llm_agent_uses_plan_and_answer():
    fr = FakeRetriever()
    agent = Agent(fr, llm=EchoLLM(), k=2)
    res = agent.run("what is bm25?")
    assert fr.queries == ["bm25 idf", "term frequency"]
    assert res.citation_precision == 1.0


@pytest.mark.slow
def test_nli_verifier_distinguishes_support():
    from paperscout.agent.verifier import verify

    ctx = ["BM25 is a sparse lexical ranking function based on term frequency and inverse document frequency."]
    good = verify("BM25 is a lexical ranking function. [1]", ctx)[0]
    bad = verify("BM25 is a dense neural retriever trained with contrastive learning. [1]", ctx)[0]
    assert good.supported and not bad.supported


@pytest.mark.slow
def test_verbatim_sentence_in_long_chunk_is_supported():
    """Regression: whole-chunk premises made the NLI model miss verbatim quotes."""
    from paperscout.agent.verifier import verify

    filler = " ".join(f"Sentence number {i} talks about an unrelated retrieval detail." for i in range(15))
    claim = "Although kNN-LM needs no extra training, it requires access to internal LM representations."
    check = verify(claim + " [1]", [filler + " " + claim + " " + filler])[0]
    assert check.supported, check.entail_prob
