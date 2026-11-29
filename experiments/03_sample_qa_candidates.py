"""Sample candidate evidence sentences for the labeled QA set.

Step 1 of building ``data/qa.jsonl`` (see docs/notes.md, "QA set"):
this script picks, for N randomly chosen papers, one factual-looking
sentence from the paper body (never the front matter or abstract, which are
the easiest passages to find). A question is then written for each candidate
by hand (paraphrased so it does not copy the sentence's wording) and stored
with the verbatim sentence as gold evidence.

    python experiments/03_sample_qa_candidates.py --n 130 --seed 0
"""

from __future__ import annotations

import argparse
import json
import random
import re

from paperscout.config import DATA_DIR
from paperscout.retrieval.pipeline import load_parsed_papers

SENT = re.compile(r"(?<=[.!?])\s+(?=[A-Z])")
SKIP_SECTIONS = re.compile(r"front matter|abstract|acknowledg|ethic|limitation", re.I)
# Prefer sentences that state something specific: numbers, comparisons, or definitions.
SPECIFIC = re.compile(r"\d|outperform|improv|achiev|propose|consist|defin|use[sd]? |compar", re.I)


def candidate_sentences(paper) -> list[tuple[str, str]]:
    out = []
    for sec in paper.sections:
        if SKIP_SECTIONS.search(sec.title):
            continue
        for s in SENT.split(sec.text.replace("\n\n", " ")):
            words = s.split()
            if 15 <= len(words) <= 45 and SPECIFIC.search(s) and not re.search(r"\[\d|et al|Table \d|Figure \d", s):
                # Avoid sentences that are mostly math/garbled extraction.
                alpha = sum(c.isalpha() for c in s) / max(len(s), 1)
                if alpha > 0.7:
                    out.append((sec.title, s.strip()))
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=130)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()
    rng = random.Random(args.seed)
    papers = load_parsed_papers()
    rng.shuffle(papers)
    rows = []
    for p in papers:
        cands = candidate_sentences(p)
        if not cands:
            continue
        section, sent = rng.choice(cands)
        rows.append({"cid": f"c{len(rows):03d}", "paper_id": p.arxiv_id, "title": p.title,
                     "section": section, "evidence": sent})
        if len(rows) >= args.n:
            break
    out = DATA_DIR / "qa_candidates.jsonl"
    out.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows), "utf-8")
    print(f"wrote {len(rows)} candidates to {out}")


if __name__ == "__main__":
    main()
