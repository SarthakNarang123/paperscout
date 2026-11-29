"""FastAPI backend.

    uvicorn paperscout.api:app --port 8000

Endpoints
---------
GET  /health                 corpus size, chunking strategy, LLM backend in use
POST /search {query, mode, k, rerank}   ranked chunks + per-stage latency
POST /ask    {question, k}              agent answer, citations, verification, trace

The retriever is built lazily on the first request (loading models and
cached embeddings takes a few seconds).
"""

from __future__ import annotations

import os
from functools import lru_cache

from fastapi import FastAPI
from pydantic import BaseModel, Field

from paperscout.agent.llm import get_backend
from paperscout.agent.loop import Agent
from paperscout.retrieval.pipeline import Retriever, build_chunks, load_parsed_papers

STRATEGY = os.environ.get("PAPERSCOUT_CHUNKING", "section")
app = FastAPI(title="paperscout", version="0.1.0")


@lru_cache(maxsize=1)
def get_retriever() -> Retriever:
    return Retriever(build_chunks(load_parsed_papers(), STRATEGY), STRATEGY)


@lru_cache(maxsize=1)
def get_agent() -> Agent:
    return Agent(get_retriever(), llm=get_backend())


class SearchRequest(BaseModel):
    query: str
    mode: str = Field("hybrid", pattern="^(bm25|dense|hybrid)$")
    k: int = Field(10, ge=1, le=50)
    rerank: bool = True


class AskRequest(BaseModel):
    question: str


@app.get("/health")
def health() -> dict:
    llm = get_agent().llm
    return {"status": "ok", "chunks": len(get_retriever().chunks), "chunking": STRATEGY,
            "llm": llm.name if llm else "none (extractive fallback)"}


@app.post("/search")
def search(req: SearchRequest) -> dict:
    res = get_retriever().retrieve(req.query, mode=req.mode, k=req.k, use_rerank=req.rerank)
    return {"hits": [{"score": h.score, **h.chunk.to_dict()} for h in res.hits],
            "timings_ms": res.timings_ms}


@app.post("/ask")
def ask(req: AskRequest) -> dict:
    return get_agent().run(req.question).to_dict()
