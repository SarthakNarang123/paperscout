"""The agent loop: plan -> retrieve -> judge -> (rewrite -> retrieve)* -> answer -> verify.

Each step has an LLM implementation and a non-LLM fallback, so the whole loop
runs (and can be evaluated) with no API key:

| step      | with LLM                               | without LLM                                  |
|-----------|----------------------------------------|----------------------------------------------|
| plan      | decompose into <= 3 search queries      | the question itself                          |
| judge     | LLM says SUFFICIENT / INSUFFICIENT      | top cross-encoder logit >= ``min_logit``     |
| rewrite   | LLM rewrites the query                  | pseudo-relevance feedback: add top BM25-idf  |
|           |                                         | terms from the best chunks (RM3-style)       |
| answer    | grounded answer with [n] citations      | extractive: best-matching sentences, cited   |
| verify    | NLI cross-encoder (same in both modes)                                                |

The trace of every step is returned so the UI can show the agent's reasoning.
"""

from __future__ import annotations

import re
from collections import Counter
from dataclasses import asdict, dataclass, field

from paperscout.agent.llm import LLM
from paperscout.agent.verifier import ClaimCheck, citation_precision, verify
from paperscout.retrieval.bm25 import tokenize
from paperscout.retrieval.pipeline import Hit, Retriever

SYSTEM = ("You are a careful research assistant answering questions about arXiv papers. "
          "Use ONLY the provided context passages.")


@dataclass
class AgentResult:
    question: str
    answer: str
    contexts: list[Hit]
    checks: list[ClaimCheck]
    trace: list[dict] = field(default_factory=list)

    @property
    def citation_precision(self) -> float:
        return citation_precision(self.checks)

    def to_dict(self) -> dict:
        return {
            "question": self.question, "answer": self.answer,
            "citation_precision": self.citation_precision,
            "contexts": [{"n": i + 1, "score": h.score, **h.chunk.to_dict()} for i, h in enumerate(self.contexts)],
            "checks": [asdict(c) for c in self.checks], "trace": self.trace,
        }


def _numbered(hits: list[Hit]) -> str:
    return "\n\n".join(f"[{i + 1}] ({h.chunk.paper_title} - {h.chunk.section})\n{h.chunk.text}"
                       for i, h in enumerate(hits))


class Agent:
    def __init__(self, retriever: Retriever, llm: LLM | None = None, k: int = 5,
                 max_rounds: int = 2, min_logit: float = 2.0, mode: str = "hybrid") -> None:
        self.retriever, self.llm, self.k = retriever, llm, k
        self.max_rounds, self.min_logit, self.mode = max_rounds, min_logit, mode

    # ---------------- steps ----------------
    def plan(self, question: str) -> list[str]:
        if self.llm is None:
            return [question]
        out = self.llm.complete(SYSTEM, "Write up to 3 short search queries (one per line, no numbering) "
                                f"that together would find the evidence needed to answer:\n{question}", 150)
        queries = [q.strip(" -*0123456789.") for q in out.splitlines() if q.strip()]
        return queries[:3] or [question]

    def retrieve(self, queries: list[str]) -> list[Hit]:
        """Retrieve for every query and keep the best-scoring copy of each chunk."""
        best: dict[str, Hit] = {}
        for q in queries:
            for h in self.retriever.retrieve(q, mode=self.mode, k=self.k).hits:
                if h.chunk.chunk_id not in best or h.score > best[h.chunk.chunk_id].score:
                    best[h.chunk.chunk_id] = h
        return sorted(best.values(), key=lambda h: -h.score)[: self.k]

    def judge(self, question: str, hits: list[Hit]) -> bool:
        if self.llm is None:
            return bool(hits) and hits[0].score >= self.min_logit
        out = self.llm.complete(SYSTEM, f"Context:\n{_numbered(hits)}\n\nQuestion: {question}\n"
                                "Is the context sufficient to answer? Reply with exactly one word: "
                                "SUFFICIENT or INSUFFICIENT.", 5)
        return "INSUFFICIENT" not in out.upper()

    def rewrite(self, question: str, hits: list[Hit]) -> str:
        if self.llm is not None:
            return self.llm.complete(SYSTEM, "The search query below did not find enough evidence. "
                                     "Rewrite it as one better keyword-rich search query. Output only the query.\n"
                                     f"Query: {question}", 60).strip()
        # Pseudo-relevance feedback: frequent, rare-ish terms from the top chunks.
        bm = self.retriever.bm25
        seen = set(tokenize(question))
        counts = Counter(t for h in hits[:3] for t in tokenize(h.chunk.text) if t not in seen)
        ranked = sorted(counts, key=lambda t: -counts[t] * bm.idf.get(t, 0.0))
        return question + " " + " ".join(ranked[:5])

    def answer(self, question: str, hits: list[Hit]) -> str:
        if self.llm is not None:
            return self.llm.complete(SYSTEM, f"Context:\n{_numbered(hits)}\n\nQuestion: {question}\n"
                                     "Answer in 2-4 sentences. End every sentence with the [n] marker(s) "
                                     "of the passage(s) that support it. If the context does not contain "
                                     "the answer, say so.", 400).strip()
        return self._extractive_answer(question, hits)

    def _extractive_answer(self, question: str, hits: list[Hit], n_sent: int = 2) -> str:
        """Pick the sentences with the most query-term overlap (idf-weighted)."""
        q = set(tokenize(question))
        idf = self.retriever.bm25.idf
        scored = []
        for i, h in enumerate(hits):
            for s in re.split(r"(?<=[.!?])\s+(?=[A-Z])", h.chunk.text):
                if 6 <= len(s.split()) <= 60:
                    score = sum(idf.get(t, 0.0) for t in set(tokenize(s)) & q)
                    scored.append((score - 0.1 * i, s.strip(), i + 1))  # slight preference for top hits
        scored.sort(key=lambda x: -x[0])
        if not scored:
            return "The retrieved context does not contain an answer."
        return " ".join(f"{s.rstrip('.')}. [{n}]" for _, s, n in scored[:n_sent])

    # ---------------- loop ----------------
    def run(self, question: str) -> AgentResult:
        trace: list[dict] = []
        queries = self.plan(question)
        trace.append({"step": "plan", "queries": queries})
        hits = self.retrieve(queries)
        trace.append({"step": "retrieve", "top": [h.chunk.chunk_id for h in hits]})
        for rnd in range(self.max_rounds):
            ok = self.judge(question, hits)
            trace.append({"step": "judge", "round": rnd, "sufficient": ok,
                          "top_score": hits[0].score if hits else None})
            if ok:
                break
            new_q = self.rewrite(question, hits)
            trace.append({"step": "rewrite", "query": new_q})
            hits = self.retrieve([*queries, new_q])
            queries.append(new_q)
            trace.append({"step": "retrieve", "top": [h.chunk.chunk_id for h in hits]})
        ans = self.answer(question, hits)
        checks = verify(ans, [h.chunk.text for h in hits])
        trace.append({"step": "verify", "supported": sum(c.supported for c in checks),
                      "claims": len(checks)})
        return AgentResult(question, ans, hits, checks, trace)
