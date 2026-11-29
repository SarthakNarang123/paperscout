"""Cross-encoder reranking.

A cross-encoder reads (query, passage) jointly and outputs one relevance
logit, which is far more accurate than comparing two independent embeddings
but costs a full transformer pass per candidate. So it is only applied to the
top-N candidates of a cheaper first-stage retriever.
"""

from __future__ import annotations

from paperscout.config import limit_threads

DEFAULT_RERANKER = "cross-encoder/ms-marco-MiniLM-L-6-v2"
_MODELS: dict[str, object] = {}


def load_cross_encoder(name: str = DEFAULT_RERANKER):
    if name not in _MODELS:
        limit_threads()
        from sentence_transformers import CrossEncoder

        _MODELS[name] = CrossEncoder(name, device="cpu", max_length=320)
    return _MODELS[name]


def rerank(query: str, candidates: list[tuple[int, str]], model_name: str = DEFAULT_RERANKER,
           batch_size: int = 32) -> list[tuple[int, float]]:
    """Score (doc id, text) candidates against ``query``; return (doc id, logit) sorted desc."""
    if not candidates:
        return []
    model = load_cross_encoder(model_name)
    logits = model.predict([(query, text) for _, text in candidates], batch_size=batch_size)
    ranked = sorted(zip((d for d, _ in candidates), map(float, logits)), key=lambda x: -x[1])
    return ranked
