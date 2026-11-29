"""Build (or re-download) the pinned paper corpus.

First run: queries the arXiv API and writes ``data/manifest.json`` (committed),
which pins the exact paper ids. Later runs read the manifest and only download
missing PDFs, so the corpus is reproducible even if arXiv's ranking changes.

    python experiments/01_build_corpus.py [--n 200]
"""

from __future__ import annotations

import argparse
import json

from paperscout.config import MANIFEST_PATH, PDF_DIR
from paperscout.ingest.arxiv import PaperMeta, download_pdf, search

# Topic: retrieval-augmented generation / neural retrieval, 2023-2024.
# A single topic makes retrieval *hard*: many papers share vocabulary.
QUERY = ('(abs:"retrieval-augmented" OR abs:"retrieval augmented" OR abs:"dense retrieval" '
         'OR abs:"reranking") AND (cat:cs.CL OR cat:cs.IR) '
         'AND submittedDate:[202301010000 TO 202412312359]')


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=200)
    args = ap.parse_args()

    if MANIFEST_PATH.exists():
        papers = [PaperMeta(**p) for p in json.loads(MANIFEST_PATH.read_text("utf-8"))["papers"]]
        print(f"manifest has {len(papers)} papers")
    else:
        # Over-fetch so papers whose PDFs fail can be dropped.
        candidates = search(QUERY, max_results=int(args.n * 1.15))
        papers = []
        for p in candidates:
            if len(papers) >= args.n:
                break
            try:
                download_pdf(p.arxiv_id, PDF_DIR)
                papers.append(p)
                print(f"[{len(papers)}/{args.n}] {p.arxiv_id} {p.title[:60]}", flush=True)
            except Exception as e:  # noqa: BLE001 - log and skip bad PDFs
                print(f"skip {p.arxiv_id}: {e}", flush=True)
        MANIFEST_PATH.parent.mkdir(parents=True, exist_ok=True)
        MANIFEST_PATH.write_text(json.dumps(
            {"query": QUERY, "papers": [p.to_dict() for p in papers]}, indent=1), "utf-8")
    for p in papers:
        download_pdf(p.arxiv_id, PDF_DIR)
    print("done")


if __name__ == "__main__":
    main()
