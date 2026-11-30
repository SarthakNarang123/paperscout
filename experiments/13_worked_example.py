"""One worked example for the one-pager: BM25 vs dense top-3 for one question, plus
the NLI verifier's verdict when the gold evidence sentence is cited against each
retriever's top-1 chunk.

    python experiments/13_worked_example.py [--qid q009]  -> results/worked_example.json
"""

from __future__ import annotations

import argparse
import json

from paperscout.agent.verifier import verify
from paperscout.config import INDEX_DIR, QA_PATH, RESULTS_DIR, limit_threads
from paperscout.eval.qa import is_relevant, load_qa
from paperscout.ingest.chunking import chunk_paper
from paperscout.retrieval.bm25 import BM25
from paperscout.retrieval.dense import DEFAULT_MODEL, DenseIndex
from paperscout.retrieval.pipeline import load_parsed_papers


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--qid", default="q009")
    args = ap.parse_args()
    limit_threads()
    q = next(x for x in load_qa(QA_PATH) if x.qid == args.qid)
    chunks = [c for p in load_parsed_papers() for c in chunk_paper(p, "section", 200)]
    texts = [c.text for c in chunks]
    bm = BM25(texts).search(q.question, 3)
    dn = DenseIndex.build(texts, DEFAULT_MODEL, INDEX_DIR / f"section__{DEFAULT_MODEL.replace('/', '_')}.npy").search(q.question, 3)

    def hits(lst):
        return [{"rank": r, "paper": chunks[i].paper_title.split(":")[0], "section": chunks[i].section,
                 "relevant": is_relevant(q, chunks[i]), "score": round(s, 3)} for r, (i, s) in enumerate(lst, 1)]

    claim = q.evidence + " [1]"
    nli = {name: round(verify(claim, [texts[lst[0][0]]])[0].entail_prob, 3) for name, lst in (("bm25_top1", bm), ("dense_top1", dn))}
    out = {"qid": q.qid, "question": q.question, "answer": q.answer, "evidence": q.evidence,
           "bm25_top3": hits(bm), "dense_top3": hits(dn), "nli_entail_prob_of_evidence_given_top1": nli}
    (RESULTS_DIR / "worked_example.json").write_text(json.dumps(out, indent=1, ensure_ascii=False), "utf-8")
    print(json.dumps(out, indent=1, ensure_ascii=False))


if __name__ == "__main__":
    main()
