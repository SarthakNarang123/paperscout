"""Phase-2 ablations (no reranker unless stated), all on the 103-question QA set.

1. Weighted RRF       - section chunking; BM25 weight w in {1, 2, 3} vs dense weight 1:
                        score = w / (60 + rank_bm25) + 1 / (60 + rank_dense)
2. Contextual headers - section chunking; index "title. section. text" instead of "text"
                        (relevance is still judged on the original chunk text)
3. Chunk size         - section chunking at 100 / 200 / 400 words
4. Rerank depth       - BM25 first stage, cross-encoder over the top 20 / 50 / 100.
                        Cross-encoder scores are per (query, chunk) pair, so one pass over
                        the top 100 yields all three depths exactly. The scores are cached
                        to data/cache/ce_bm25_top100.json for the false-miss analysis.

    python experiments/08_phase2_ablations.py
Outputs: results/phase2_ablations.csv, results/phase2_per_query_ranks.json
"""

from __future__ import annotations

import csv
import json

import numpy as np

from paperscout.config import DATA_DIR, INDEX_DIR, QA_PATH, RESULTS_DIR, limit_threads
from paperscout.eval.metrics import mrr_at_k, ndcg_at_k, recall_at_k
from paperscout.eval.qa import is_relevant, load_qa
from paperscout.ingest.chunking import chunk_paper
from paperscout.retrieval.bm25 import BM25
from paperscout.retrieval.dense import DEFAULT_MODEL, DenseIndex
from paperscout.retrieval.pipeline import load_parsed_papers
from paperscout.retrieval.rerank import rerank

BGE = "BAAI/bge-small-en-v1.5"
rng = np.random.default_rng(0)


def weighted_rrf(rankings: list[list[int]], weights: list[float], k: int = 60, top_n: int = 50) -> list[int]:
    """RRF where list r contributes weights[r] / (k + rank)."""
    scores: dict[int, float] = {}
    for ranking, w in zip(rankings, weights):
        for rank, d in enumerate(ranking, start=1):
            scores[d] = scores.get(d, 0.0) + w / (k + rank)
    return [d for d, _ in sorted(scores.items(), key=lambda x: (-x[1], x[0]))[:top_n]]


def evaluate(name: str, ranked: list[list[int]], rel_sets: list[set[int]], rows: list, ranks: dict) -> None:
    m = {"recall@1": [], "recall@5": [], "recall@10": [], "mrr@10": [], "ndcg@10": []}
    first = []
    for lst, rel in zip(ranked, rel_sets):
        flags = [i in rel for i in lst]
        for k in (1, 5, 10):
            m[f"recall@{k}"].append(recall_at_k(flags, k))
        m["mrr@10"].append(mrr_at_k(flags, 10))
        m["ndcg@10"].append(ndcg_at_k(flags, 10, len(rel)))
        first.append(next((r for r, f in enumerate(flags, 1) if f), None))
    row = {"config": name}
    for key, vals in m.items():
        arr = np.array(vals)
        boots = arr[rng.integers(0, len(arr), (1000, len(arr)))].mean(axis=1)
        row[key] = round(float(arr.mean()), 4)
        row[f"{key}_ci"] = f"[{np.percentile(boots, 2.5):.3f}, {np.percentile(boots, 97.5):.3f}]"
    rows.append(row)
    ranks[name] = first
    print(f"{name:40s} R@5={row['recall@5']:.3f} MRR={row['mrr@10']:.3f}", flush=True)


def main() -> None:
    limit_threads()
    qa = load_qa(QA_PATH)
    papers = load_parsed_papers()
    rows: list[dict] = []
    ranks: dict[str, list] = {}

    # ---- section chunks at 200 words: base for 1, 2, 4 ----
    chunks = [c for p in papers for c in chunk_paper(p, "section", 200)]
    texts = [c.text for c in chunks]
    rel = [{i for i, c in enumerate(chunks) if is_relevant(q, c)} for q in qa]
    bm25 = BM25(texts)
    mini = DenseIndex.build(texts, DEFAULT_MODEL, INDEX_DIR / f"section__{DEFAULT_MODEL.replace('/', '_')}.npy")
    bge = DenseIndex.build(texts, BGE, INDEX_DIR / f"section__{BGE.replace('/', '_')}.npy")
    bm_lists = [[d for d, _ in bm25.search(q.question, 100)] for q in qa]
    mini_lists = [[d for d, _ in mini.search(q.question, 50)] for q in qa]
    bge_lists = [[d for d, _ in bge.search(q.question, 50)] for q in qa]

    # 4. rerank depth (cache CE scores; this is the slow part)
    cache = DATA_DIR / "cache" / "ce_bm25_top100.json"
    cache.parent.mkdir(parents=True, exist_ok=True)
    ce = json.loads(cache.read_text("utf-8")) if cache.exists() else {}
    for q, b in zip(qa, bm_lists):
        if q.qid not in ce:
            ce[q.qid] = {str(i): s for i, s in rerank(q.question, [(i, texts[i]) for i in b])}
            cache.write_text(json.dumps(ce), "utf-8")
    for depth in (20, 50, 100):
        lists = [sorted(b[:depth], key=lambda i: -ce[q.qid][str(i)]) for q, b in zip(qa, bm_lists)]
        evaluate(f"bm25-ce-depth{depth}", lists, rel, rows, ranks)

    # 1. weighted RRF
    for dense_name, dl in (("minilm", mini_lists), ("bge", bge_lists)):
        for w in (1, 2, 3):
            fused = [weighted_rrf([b[:50], d], [w, 1]) for b, d in zip(bm_lists, dl)]
            evaluate(f"wrrf-{dense_name}-w{w}", fused, rel, rows, ranks)

    # 2. contextual headers
    headed = [f"{c.paper_title}. {c.section}. {c.text}" for c in chunks]
    bm_h = BM25(headed)
    evaluate("headers-bm25", [[d for d, _ in bm_h.search(q.question, 50)] for q in qa], rel, rows, ranks)
    evaluate("noheaders-bm25", [b[:50] for b in bm_lists], rel, rows, ranks)
    mini_h = DenseIndex.build(headed, DEFAULT_MODEL, INDEX_DIR / "section_headers__minilm.npy")
    mini_h_lists = [[d for d, _ in mini_h.search(q.question, 50)] for q in qa]
    evaluate("headers-dense-minilm", mini_h_lists, rel, rows, ranks)
    evaluate("noheaders-dense-minilm", mini_lists, rel, rows, ranks)
    evaluate("headers-hybrid-minilm", [weighted_rrf([b, d], [1, 1]) for b, d in
                                       zip([[d for d, _ in bm_h.search(q.question, 50)] for q in qa], mini_h_lists)],
             rel, rows, ranks)

    # 3. chunk size (200 is the base index above)
    for size in (100, 400):
        ch = [c for p in papers for c in chunk_paper(p, "section", size)]
        rl = [{i for i, c in enumerate(ch) if is_relevant(q, c)} for q in qa]
        bm = BM25([c.text for c in ch])
        evaluate(f"size{size}-bm25", [[d for d, _ in bm.search(q.question, 50)] for q in qa], rl, rows, ranks)
        dn = DenseIndex.build([c.text for c in ch], DEFAULT_MODEL, INDEX_DIR / f"section{size}__minilm.npy")
        evaluate(f"size{size}-dense-minilm", [[d for d, _ in dn.search(q.question, 50)] for q in qa], rl, rows, ranks)
        print(f"  size {size}: {len(ch)} chunks", flush=True)
    evaluate("size200-bm25", [b[:50] for b in bm_lists], rel, rows, ranks)
    evaluate("size200-dense-minilm", mini_lists, rel, rows, ranks)

    with open(RESULTS_DIR / "phase2_ablations.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    (RESULTS_DIR / "phase2_per_query_ranks.json").write_text(
        json.dumps({"qids": [q.qid for q in qa], "first_relevant_rank": ranks}), "utf-8")


if __name__ == "__main__":
    main()
