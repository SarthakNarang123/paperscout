"""API smoke tests with the retriever and agent swapped for fakes (no models, no corpus)."""

from fastapi.testclient import TestClient

from paperscout import api
from paperscout.agent.loop import Agent
from tests.test_agent import FakeRetriever


class FakeRetrieverWithTimings(FakeRetriever):
    def retrieve(self, query, mode="hybrid", k=5, use_rerank=True):
        res = super().retrieve(query, mode, k)
        res.timings_ms = {"bm25": 0.1, "total": 0.1}
        return res


def _client(monkeypatch):
    fr = FakeRetrieverWithTimings()
    monkeypatch.setattr(api, "get_retriever", lambda: fr)
    monkeypatch.setattr(api, "get_agent", lambda: Agent(fr, llm=None, k=2))
    return TestClient(api.app)


def test_health_and_search(monkeypatch):
    c = _client(monkeypatch)
    assert c.get("/health").json()["llm"].startswith("none")
    r = c.post("/search", json={"query": "bm25 term frequency", "mode": "bm25", "k": 2}).json()
    assert r["hits"][0]["paper_id"] == "p1"
    assert c.post("/search", json={"query": "x", "mode": "bogus"}).status_code == 422


def test_ask_returns_answer_and_trace(monkeypatch):
    from paperscout.agent import loop
    from paperscout.agent.verifier import ClaimCheck, split_claims

    monkeypatch.setattr(loop, "verify", lambda a, ctx: [ClaimCheck(s, c, 1.0, bool(c)) for s, c in split_claims(a)])
    r = _client(monkeypatch).post("/ask", json={"question": "what uses idf weighting?"}).json()
    assert "[1]" in r["answer"] and r["trace"][0]["step"] == "plan"
