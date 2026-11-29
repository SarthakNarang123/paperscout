"""paperscout: an agentic RAG research assistant over arXiv papers.

The package is organised as a pipeline:

    ingest/    arXiv API -> PDF -> section-aware text -> chunks
    retrieval/ BM25 (from scratch), dense (sentence-transformers + FAISS),
               hybrid (reciprocal rank fusion), cross-encoder reranking
    agent/     plan -> retrieve -> judge -> rewrite -> answer -> verify citations
    eval/      retrieval metrics (recall@k, MRR, nDCG) and QA-set utilities
"""

__version__ = "0.1.0"
