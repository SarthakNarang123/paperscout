"""Assemble data/qa.jsonl from sampled candidates + hand-written questions, and validate it.

Checks: every evidence span occurs verbatim (trigram overlap 1.0) in its gold
paper's parsed text. Also reports how lexically close questions are to their
evidence (fraction of question content words appearing in the evidence), a
diagnostic for how much the set favours BM25.

    python experiments/05_build_qa.py   -> data/qa.jsonl, results/qa_stats.json
"""

from __future__ import annotations

import json
import statistics

from qa_questions import QUESTIONS

from paperscout.config import DATA_DIR, QA_PATH, RESULTS_DIR
from paperscout.eval.qa import QAItem, evidence_overlap, save_qa
from paperscout.retrieval.bm25 import tokenize
from paperscout.retrieval.pipeline import load_parsed_papers


def main() -> None:
    cands = {r["cid"]: r for r in map(json.loads, (DATA_DIR / "qa_candidates.jsonl").read_text("utf-8").splitlines())}
    papers = {p.arxiv_id: p for p in load_parsed_papers()}
    items, overlaps = [], []
    for i, (cid, (question, answer)) in enumerate(sorted(QUESTIONS.items())):
        c = cands[cid]
        assert evidence_overlap(c["evidence"], papers[c["paper_id"]].full_text) == 1.0, cid
        items.append(QAItem(f"q{i:03d}", question, c["paper_id"], c["evidence"], answer))
        q_terms = set(tokenize(question))
        overlaps.append(len(q_terms & set(tokenize(c["evidence"]))) / max(len(q_terms), 1))
    save_qa(items, QA_PATH)
    stats = {"n_questions": len(items), "n_candidates_sampled": len(cands),
             "n_distinct_papers": len({i.paper_id for i in items}),
             "question_term_overlap_with_evidence_median": round(statistics.median(overlaps), 3),
             "question_term_overlap_with_evidence_mean": round(statistics.mean(overlaps), 3)}
    RESULTS_DIR.mkdir(exist_ok=True)
    (RESULTS_DIR / "qa_stats.json").write_text(json.dumps(stats, indent=2), "utf-8")
    print(stats)


if __name__ == "__main__":
    main()
