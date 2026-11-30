"""Are the reranker's lost top-5 hits real misses or other papers that also answer?

Target set: questions where BM25 (section chunking) has the gold chunk in its top 5
but BM25 + cross-encoder (depth 50) does not. For those, the reranked top-5 chunks
are hand-labelled: does this chunk answer the question (1) or not (0)?

Step 1 (no labels yet):  python experiments/10_false_miss.py
    -> data/cache/false_miss_review.txt, one block per question showing the
       question, reference answer, and for each top-5 chunk its paper title and the
       two sentences with the most word overlap with the question + answer.
Step 2: labels are written into experiments/false_miss_labels.py (LABELS dict), by
    reading the review file. Re-running then writes results/false_miss_labels.json.

Showing two sentences rather than the whole chunk keeps labelling fast. A chunk was
also opened in full when the snippet was inconclusive (noted per label).
"""

from __future__ import annotations

import json
import re

from paperscout.config import DATA_DIR, QA_PATH, RESULTS_DIR
from paperscout.eval.qa import is_relevant, load_qa
from paperscout.ingest.chunking import chunk_paper
from paperscout.retrieval.bm25 import BM25, tokenize
from paperscout.retrieval.pipeline import load_parsed_papers

SENT = re.compile(r"(?<=[.!?])\s+(?=[A-Z])")


def main() -> None:
    qa = load_qa(QA_PATH)
    chunks = [c for p in load_parsed_papers() for c in chunk_paper(p, "section", 200)]
    bm25 = BM25([c.text for c in chunks])
    ce = json.loads((DATA_DIR / "cache" / "ce_bm25_top100.json").read_text("utf-8"))
    targets = []
    for q in qa:
        bm = [d for d, _ in bm25.search(q.question, 50)]
        reranked = sorted(bm, key=lambda i: -ce[q.qid][str(i)])
        if any(is_relevant(q, chunks[i]) for i in bm[:5]) and not any(is_relevant(q, chunks[i]) for i in reranked[:5]):
            targets.append((q, reranked[:5]))

    lines = []
    for q, top in targets:
        lines.append(f"=== {q.qid}: {q.question}\n    ref: {q.answer}")
        terms = set(tokenize(q.question + " " + q.answer))
        for r, i in enumerate(top, 1):
            sents = sorted(SENT.split(chunks[i].text), key=lambda s: -len(terms & set(tokenize(s))))[:2]
            lines.append(f"  [{r}] {chunks[i].paper_title[:70]} | {' ... '.join(sents)[:420]}")
    (DATA_DIR / "cache" / "false_miss_review.txt").write_text("\n".join(lines), "utf-8")
    print(f"{len(targets)} target questions written to data/cache/false_miss_review.txt")

    try:
        from false_miss_labels import LABELS
    except ImportError:
        return
    per_q = {q.qid: LABELS[q.qid] for q, _ in targets if q.qid in LABELS}
    n_q = len(per_q)
    any_answer = sum(1 for v in per_q.values() if any(v))
    n_chunks = sum(len(v) for v in per_q.values())
    answering = sum(sum(v) for v in per_q.values())
    summary = {"n_target_questions": len(targets), "n_labelled": n_q,
               "questions_with_an_answering_chunk_in_top5": any_answer,
               "fraction_false_misses": round(any_answer / n_q, 3) if n_q else None,
               "answering_chunks": answering, "labelled_chunks": n_chunks}
    (RESULTS_DIR / "false_miss_labels.json").write_text(
        json.dumps({"summary": summary, "labels": per_q}, indent=1), "utf-8")
    print(summary)


if __name__ == "__main__":
    main()
