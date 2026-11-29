"""Parse every PDF in the manifest, report parser statistics, and pre-build dense indexes.

    python experiments/02_parse_and_index.py

Writes data/parsed/<id>.json (gitignored), data/indexes/*.npy (gitignored) and
results/corpus_stats.json (committed).
"""

from __future__ import annotations

import json
import statistics
import time

from paperscout.config import MANIFEST_PATH, PARSED_DIR, PDF_DIR, RESULTS_DIR
from paperscout.ingest.chunking import STRATEGIES
from paperscout.ingest.pdf import parse_pdf
from paperscout.retrieval.dense import DEFAULT_MODEL
from paperscout.retrieval.pipeline import Retriever, build_chunks, load_parsed_papers

# The larger BGE encoder is only run on section chunking to fit the CPU budget.
DENSE_MODELS = {"fixed": [DEFAULT_MODEL], "recursive": [DEFAULT_MODEL],
                "section": [DEFAULT_MODEL, "BAAI/bge-small-en-v1.5"]}


def main() -> None:
    manifest = json.loads(MANIFEST_PATH.read_text("utf-8"))["papers"]
    PARSED_DIR.mkdir(parents=True, exist_ok=True)
    t0 = time.perf_counter()
    for p in manifest:
        out = PARSED_DIR / f"{p['arxiv_id']}.json"
        if not out.exists():
            paper = parse_pdf(PDF_DIR / f"{p['arxiv_id']}.pdf", p["arxiv_id"], p["title"])
            out.write_text(json.dumps(paper.to_dict(), ensure_ascii=False), "utf-8")
    parse_s = time.perf_counter() - t0

    papers = load_parsed_papers()
    n_sections = [len(p.sections) for p in papers]
    stats = {
        "n_papers": len(papers),
        "parse_seconds_total": round(parse_s, 1),
        "words_per_paper_median": statistics.median(len(p.full_text.split()) for p in papers),
        "sections_per_paper_median": statistics.median(n_sections),
        "papers_with_<=2_sections": sum(n <= 2 for n in n_sections),
        "chunks": {},
    }
    for strategy in STRATEGIES:
        chunks = build_chunks(papers, strategy)
        lens = [len(c.text.split()) for c in chunks]
        stats["chunks"][strategy] = {"n": len(chunks), "words_median": statistics.median(lens),
                                     "words_min": min(lens), "words_max": max(lens)}
        for model in DENSE_MODELS[strategy]:
            t1 = time.perf_counter()
            Retriever(chunks, strategy, dense_model=model)  # builds + caches embeddings
            print(f"{strategy:9s} {model}: {len(chunks)} chunks, {time.perf_counter() - t1:.0f}s", flush=True)
    RESULTS_DIR.mkdir(exist_ok=True)
    (RESULTS_DIR / "corpus_stats.json").write_text(json.dumps(stats, indent=2), "utf-8")
    print(json.dumps(stats, indent=2))


if __name__ == "__main__":
    main()
