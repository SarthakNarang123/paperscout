"""End-to-end agent evaluation on the QA set.

Compares the full agent loop (judge + pseudo-relevance-feedback rewrite) with
a single retrieval pass, both on section chunking + hybrid + rerank, k = 5.
Per question we record:
  * context_hit   - a relevant chunk is among the agent's final contexts
  * answer_hit    - the answer contains >= 50% of the gold evidence trigrams
                    (meaningful for the extractive backend, which copies text)
  * citation precision - share of cited sentences entailed by the cited chunk
                    according to the NLI verifier
  * shuffled-citation control - the same answer re-verified after rotating the
                    contexts by one (every [n] now points at the wrong chunk).
                    Support should collapse; if it does not, the verifier is
                    too lenient.
  * per-question latency

The LLM backend is whatever ``get_backend()`` finds (``--llm none`` forces
the extractive fallback). Results: results/agent_eval_<backend>.json

    python experiments/06_agent_eval.py [--llm none]
"""

from __future__ import annotations

import argparse
import json
import math
import time

import numpy as np

from paperscout.agent.llm import get_backend
from paperscout.agent.loop import Agent
from paperscout.agent.verifier import citation_precision, verify
from paperscout.config import QA_PATH, RESULTS_DIR, limit_threads
from paperscout.eval.qa import evidence_overlap, is_relevant, load_qa
from paperscout.retrieval.pipeline import Retriever, build_chunks, load_parsed_papers


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--llm", default=None, help="claude | ollama | none (default: auto)")
    args = ap.parse_args()
    limit_threads()
    qa = load_qa(QA_PATH)
    ret = Retriever(build_chunks(load_parsed_papers(), "section"), "section")
    llm = get_backend(args.llm)
    name = llm.name.replace(":", "_") if llm else "extractive"
    results = {}
    for variant, rounds in (("single_pass", 0), ("agent_loop", 2)):
        agent = Agent(ret, llm=llm, k=5, max_rounds=rounds)
        rows = []
        for q in qa:
            t0 = time.perf_counter()
            r = agent.run(q.question)
            seconds = time.perf_counter() - t0
            texts = [h.chunk.text for h in r.contexts]
            shuffled = citation_precision(verify(r.answer, texts[1:] + texts[:1])) if len(texts) > 1 else float("nan")
            rows.append({
                "qid": q.qid,
                "context_hit": any(is_relevant(q, h.chunk) for h in r.contexts),
                "answer_hit": evidence_overlap(q.evidence, r.answer) >= 0.5,
                "citation_precision": r.citation_precision,
                "citation_precision_shuffled": shuffled,
                "rewrites": sum(t["step"] == "rewrite" for t in r.trace),
                "seconds": seconds,
            })
        def nanmean(key):
            vals = [x[key] for x in rows if not math.isnan(x[key])]
            return float(np.mean(vals)) if vals else None

        results[variant] = {
            "context_hit_rate": float(np.mean([x["context_hit"] for x in rows])),
            "answer_evidence_hit_rate": float(np.mean([x["answer_hit"] for x in rows])),
            "citation_precision_mean": nanmean("citation_precision"),
            "citation_precision_shuffled_control": nanmean("citation_precision_shuffled"),
            "questions_with_rewrite": int(sum(x["rewrites"] > 0 for x in rows)),
            "seconds_median": float(np.median([x["seconds"] for x in rows])),
            "per_question": rows,
        }
        print(variant, {k: v for k, v in results[variant].items() if k != "per_question"}, flush=True)
    out = RESULTS_DIR / f"agent_eval_{name}.json"
    out.write_text(json.dumps({"backend": name, "chunking": "section", "retriever": "hybrid-minilm+ce",
                               "k": 5, **results}, indent=1), "utf-8")


if __name__ == "__main__":
    main()
