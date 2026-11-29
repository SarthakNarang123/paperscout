"""Dense retrieval: sentence-transformers bi-encoder + FAISS exact inner-product index.

Embeddings are L2-normalised, so inner product == cosine similarity. With
~10k chunks an exact ``IndexFlatIP`` search takes well under a millisecond,
so approximate indexes (IVF/HNSW) would add complexity without benefit here.
Embeddings are cached to ``data/indexes/<name>.npy`` because encoding is the
slow step on CPU.
"""

from __future__ import annotations

from pathlib import Path

import faiss
import numpy as np

from paperscout.config import limit_threads

DEFAULT_MODEL = "sentence-transformers/all-MiniLM-L6-v2"

# Some models (BGE, E5) expect an instruction prefix on queries only.
QUERY_PREFIX = {
    "BAAI/bge-small-en-v1.5": "Represent this sentence for searching relevant passages: ",
}

_MODELS: dict[str, object] = {}


def load_encoder(name: str = DEFAULT_MODEL):
    """Load (and memoise) a SentenceTransformer on CPU."""
    if name not in _MODELS:
        limit_threads()
        from sentence_transformers import SentenceTransformer

        model = SentenceTransformer(name, device="cpu")
        # Chunks are <= 200 words (~260 tokens); capping at 256 keeps BGE's
        # cost comparable to MiniLM's (whose limit is already 256).
        model.max_seq_length = min(model.max_seq_length, 256)
        _MODELS[name] = model
    return _MODELS[name]


def encode(texts: list[str], model_name: str = DEFAULT_MODEL, batch_size: int = 32,
           is_query: bool = False, show_progress: bool = False) -> np.ndarray:
    """Encode texts into L2-normalised float32 vectors."""
    if is_query:
        texts = [QUERY_PREFIX.get(model_name, "") + t for t in texts]
    model = load_encoder(model_name)
    emb = model.encode(texts, batch_size=batch_size, normalize_embeddings=True,
                       convert_to_numpy=True, show_progress_bar=show_progress)
    return emb.astype(np.float32)


class DenseIndex:
    """FAISS inner-product index over precomputed normalised embeddings."""

    def __init__(self, embeddings: np.ndarray, model_name: str = DEFAULT_MODEL) -> None:
        self.model_name = model_name
        self.index = faiss.IndexFlatIP(embeddings.shape[1])
        self.index.add(np.ascontiguousarray(embeddings, dtype=np.float32))

    @classmethod
    def build(cls, texts: list[str], model_name: str = DEFAULT_MODEL,
              cache: Path | None = None) -> "DenseIndex":
        """Encode ``texts`` (or load cached embeddings) and build the index."""
        if cache is not None and cache.exists():
            emb = np.load(cache)
            if emb.shape[0] == len(texts):
                return cls(emb, model_name)
        emb = encode(texts, model_name, show_progress=True)
        if cache is not None:
            cache.parent.mkdir(parents=True, exist_ok=True)
            np.save(cache, emb)
        return cls(emb, model_name)

    def search_vec(self, qvec: np.ndarray, k: int = 10) -> list[tuple[int, float]]:
        scores, ids = self.index.search(qvec.reshape(1, -1).astype(np.float32), k)
        return [(int(i), float(s)) for i, s in zip(ids[0], scores[0]) if i >= 0]

    def search(self, query: str, k: int = 10) -> list[tuple[int, float]]:
        return self.search_vec(encode([query], self.model_name, is_query=True)[0], k)
