"""Project-wide paths and resource limits.

All paths are derived from the repository root so scripts work from any
working directory. ``PAPERSCOUT_DATA`` overrides the data directory (used by
the Docker image).
"""

from __future__ import annotations

import os
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
DATA_DIR = Path(os.environ.get("PAPERSCOUT_DATA", REPO_ROOT / "data"))
PDF_DIR = DATA_DIR / "pdfs"          # raw PDFs (gitignored, re-downloadable)
PARSED_DIR = DATA_DIR / "parsed"     # parsed JSON per paper (gitignored)
INDEX_DIR = DATA_DIR / "indexes"     # embeddings / FAISS indexes (gitignored)
MANIFEST_PATH = DATA_DIR / "manifest.json"  # committed: pins the corpus
QA_PATH = DATA_DIR / "qa.jsonl"             # committed: labeled questions
RESULTS_DIR = REPO_ROOT / "results"

# The laptop is shared with other CPU-heavy jobs, so torch is capped.
TORCH_THREADS = int(os.environ.get("PAPERSCOUT_THREADS", "2"))


def limit_threads() -> None:
    """Cap torch / BLAS thread pools at ``TORCH_THREADS``."""
    for var in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
        os.environ.setdefault(var, str(TORCH_THREADS))
    try:
        import torch

        torch.set_num_threads(TORCH_THREADS)
    except ImportError:  # torch is optional for BM25-only use
        pass
