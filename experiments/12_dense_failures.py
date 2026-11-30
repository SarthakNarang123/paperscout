"""Failure analysis: questions BM25 ranks correctly at 1 but MiniLM misses from its top 10.

For each such question, record the dense top-1 chunk (paper title + first 160 chars)
and which question terms are rare in the corpus (idf >= 4), to see what dense
retrieval is matching instead.

    python experiments/12_dense_failures.py  -> results/dense_failures.json
"""

from __future__ import annotations

import json

from paperscout.config import INDEX_DIR, QA_PATH, RESULTS_DIR, limit_threads
from paperscout.eval.qa import is_relevant, load_qa
from paperscout.ingest.chunking import chunk_paper
from paperscout.retrieval.bm25 import BM25, tokenize
from paperscout.retrieval.dense import DEFAULT_MODEL, DenseIndex
from paperscout.retrieval.pipeline import load_parsed_papers


def main() -> None:
    limit_threads()
    qa = load_qa(QA_PATH)
    chunks = [c for p in load_parsed_papers() for c in chunk_paper(p, "section", 200)]
    texts = [c.text for c in chunks]
    bm25 = BM25(texts)
    dense = DenseIndex.build(texts, DEFAULT_MODEL, INDEX_DIR / f"section__{DEFAULT_MODEL.replace('/', '_')}.npy")
    out, same_paper_top1 = [], 0
    for q in qa:
        b1 = bm25.search(q.question, 1)[0][0]
        d = [i for i, _ in dense.search(q.question, 10)]
        if is_relevant(q, chunks[b1]) and not any(is_relevant(q, chunks[i]) for i in d):
            top = chunks[d[0]]
            same_paper_top1 += top.paper_id == q.paper_id
            out.append({"qid": q.qid, "question": q.question,
                        "rare_terms": sorted({t for t in tokenize(q.question) if bm25.idf.get(t, 0) >= 4}),
                        "dense_top1_same_paper": top.paper_id == q.paper_id,
                        "dense_top1_title": top.paper_title, "dense_top1_text": top.text[:160]})
    summary = {"n_bm25_top1_but_dense_miss_top10": len(out), "dense_top1_from_gold_paper": same_paper_top1,
               "median_rare_terms_per_question": sorted(len(x["rare_terms"]) for x in out)[len(out) // 2] if out else 0}
    (RESULTS_DIR / "dense_failures.json").write_text(json.dumps({"summary": summary, "cases": out}, indent=1), "utf-8")
    print(summary)
    for x in out[:6]:
        print(x["qid"], x["question"][:80], "| rare:", x["rare_terms"], "| dense:", x["dense_top1_title"][:50])


if __name__ == "__main__":
    main()
