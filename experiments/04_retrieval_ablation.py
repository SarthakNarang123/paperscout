"""Retrieval ablation: chunking x first-stage retriever x reranker.

For every QA item and configuration we compute recall@{1,5,10}, MRR@10 and
nDCG@10 (binary relevance via ``eval.qa.is_relevant``) and record per-stage
latency. 95% confidence intervals come from a paired bootstrap over questions
(1000 resamples).

To save CPU, the cross-encoder scores the *union* of all first-stage
candidates once per (strategy, question); each reranked configuration then
re-sorts its own 50 candidates using those cached scores. This gives exactly
the same rankings as reranking each list separately.

    python experiments/04_retrieval_ablation.py
Outputs: results/retrieval_ablation.csv, results/retrieval_latency.json,
         results/per_query_ranks.json
"""

from __future__ import annotations

import csv
import json
import time

import numpy as np

from paperscout.config import INDEX_DIR, QA_PATH, RESULTS_DIR, limit_threads
from paperscout.eval.metrics import mrr_at_k, ndcg_at_k, recall_at_k
from paperscout.eval.qa import is_relevant, load_qa
from paperscout.ingest.chunking import STRATEGIES
from paperscout.retrieval.dense import DEFAULT_MODEL, DenseIndex
from paperscout.retrieval.fusion import reciprocal_rank_fusion
from paperscout.retrieval.pipeline import Retriever, build_chunks, load_parsed_papers
from paperscout.retrieval.rerank import rerank

BGE = "BAAI/bge-small-en-v1.5"
N_CAND = 50
KS = (1, 5, 10)
rng = np.random.default_rng(0)


def bootstrap_ci(values: np.ndarray, n: int = 1000) -> tuple[float, float]:
    idx = rng.integers(0, len(values), size=(n, len(values)))
    means = values[idx].mean(axis=1)
    return float(np.percentile(means, 2.5)), float(np.percentile(means, 97.5))


def timed(fn):
    t0 = time.perf_counter()
    out = fn()
    return out, (time.perf_counter() - t0) * 1e3


def main() -> None:
    limit_threads()
    qa = load_qa(QA_PATH)
    papers = load_parsed_papers()
    rows, per_query, latency = [], {}, {}
    for strategy in STRATEGIES:
        chunks = build_chunks(papers, strategy)
        ret = Retriever(chunks, strategy, dense_model=DEFAULT_MODEL)
        # BGE is only indexed for section chunking (CPU budget, see 02_parse_and_index.py).
        bge = (DenseIndex.build([c.text for c in chunks], BGE,
                                INDEX_DIR / f"{strategy}__{BGE.replace('/', '_')}.npy")
               if strategy == "section" else None)
        rel_sets = [{i for i, c in enumerate(chunks) if is_relevant(q, c)} for q in qa]
        n_unlabelable = sum(not r for r in rel_sets)
        print(f"{strategy}: {len(chunks)} chunks, {n_unlabelable} questions with no relevant chunk")

        lat = {k: [] for k in ("bm25", "dense_minilm", "dense_bge", "rrf", "rerank_50")}
        runs: dict[str, list[list[int]]] = {}
        for q in qa:
            bm, t = timed(lambda: [d for d, _ in ret.bm25.search(q.question, N_CAND)]); lat["bm25"].append(t)
            dm, t = timed(lambda: [d for d, _ in ret.dense.search(q.question, N_CAND)]); lat["dense_minilm"].append(t)
            hm, t = timed(lambda: [d for d, _ in reciprocal_rank_fusion([bm, dm], top_n=N_CAND)]); lat["rrf"].append(t)
            first = {"bm25": bm, "dense-minilm": dm, "hybrid-minilm": hm}
            if bge is not None:
                db, t = timed(lambda: [d for d, _ in bge.search(q.question, N_CAND)]); lat["dense_bge"].append(t)
                first["dense-bge"] = db
                first["hybrid-bge"] = [d for d, _ in reciprocal_rank_fusion([bm, db], top_n=N_CAND)]
            # Time a realistic single rerank call (hybrid-minilm's 50 candidates) on the
            # first 30 questions only - it duplicates work, so it is not run for all...
            if len(lat["rerank_50"]) < 30:
                _, t = timed(lambda: rerank(q.question, [(i, chunks[i].text) for i in hm]))
                lat["rerank_50"].append(t)
            # ...then score the union once for all configurations.
            union = sorted(set().union(*first.values()))
            ce = dict(rerank(q.question, [(i, chunks[i].text) for i in union]))
            for name, lst in first.items():
                runs.setdefault(f"{name}|none", []).append(lst)
                runs.setdefault(f"{name}|ce", []).append(sorted(lst, key=lambda i: -ce[i]))
        latency[strategy] = {k: {"median_ms": float(np.median(v)), "p90_ms": float(np.percentile(v, 90))}
                             for k, v in lat.items() if v}

        for cfg, ranked_lists in runs.items():
            retr, rr = cfg.split("|")
            m = {f"recall@{k}": [] for k in KS} | {"mrr@10": [], "ndcg@10": []}
            ranks = []
            for q, rel, lst in zip(qa, rel_sets, ranked_lists):
                flags = [i in rel for i in lst]
                for k in KS:
                    m[f"recall@{k}"].append(recall_at_k(flags, k))
                m["mrr@10"].append(mrr_at_k(flags, 10))
                m["ndcg@10"].append(ndcg_at_k(flags, 10, len(rel)))
                ranks.append(next((r for r, f in enumerate(flags, 1) if f), None))
            row = {"chunking": strategy, "retriever": retr, "reranker": rr}
            for name, vals in m.items():
                arr = np.array(vals)
                lo, hi = bootstrap_ci(arr)
                row[name] = round(arr.mean(), 4)
                row[f"{name}_ci"] = f"[{lo:.3f}, {hi:.3f}]"
            rows.append(row)
            per_query[f"{strategy}|{cfg}"] = ranks
            print(f"  {retr:14s} {rr:4s} R@5={row['recall@5']:.3f} MRR={row['mrr@10']:.3f}")

    RESULTS_DIR.mkdir(exist_ok=True)
    with open(RESULTS_DIR / "retrieval_ablation.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    (RESULTS_DIR / "retrieval_latency.json").write_text(json.dumps(latency, indent=2), "utf-8")
    (RESULTS_DIR / "per_query_ranks.json").write_text(
        json.dumps({"qids": [q.qid for q in qa], "first_relevant_rank": per_query}), "utf-8")


if __name__ == "__main__":
    main()
