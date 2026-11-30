# STATUS: paperscout, end of phase 1 (2026-11-29)

Repo: https://github.com/SarthakNarang123/paperscout

## What works (tested: `pytest` gives 21 passed, including 2 slow NLI tests)
- **Ingestion:** arXiv API client (rate-limited); 200-paper corpus pinned in
  `data/manifest.json`; section-aware PyMuPDF parser (median 16 sections per
  paper); fixed / recursive / section chunkers.
- **Retrieval:** BM25 written from scratch (checked against a hand
  calculation), dense MiniLM / BGE-small with a FAISS exact index, RRF
  hybrid, cross-encoder reranking, and per-stage timings.
- **Agent:** plan → retrieve → judge → rewrite → answer → verify. Claude,
  Ollama, or a no-LLM fallback (reranker-threshold judge, pseudo-relevance
  feedback rewrite, extractive answers). The NLI citation verifier uses
  SummaC-style premise windows.
- **Serving:** FastAPI (`/health`, `/search`, `/ask`), Streamlit UI, and a
  CPU Dockerfile. Docker was not installed on this laptop, so **the
  Dockerfile is unbuilt and untested**.
- **Eval:** a labeled set of 103 questions (`data/qa.jsonl`; method in the
  README and `docs/notes.md`); 22 retrieval configurations with bootstrap
  CIs; agent eval with a shuffled-citation control.

## Headline results
| Result | Value | File |
|---|---|---|
| Best R@5 (BM25, section chunking) | 0.81 [0.73, 0.87] | `results/retrieval_ablation.csv` |
| Best MRR@10 / nDCG@10 (hybrid MiniLM + cross-encoder, section) | 0.65 / 0.70 | same |
| Dense MiniLM / BGE-small R@5 | 0.41 / 0.55 | same |
| Cross-encoder effect on BM25 | R@1 0.46 → 0.56, R@5 0.81 → 0.72 | same |
| Rerank latency (50 candidates, 2 threads) | ≈12 s median, >99% of query time | `results/retrieval_latency.json` |
| Agent, single pass (extractive): evidence in top-5 / answer contains evidence | 0.73 / 0.56 | `results/agent_eval_extractive.json` |
| NLI verifier: genuine vs shuffled citations supported | 0.91 vs 0.09 | same |
| Agent loop with PRF rewrite (fired on 11/103 questions) | evidence in top-5 0.72 (vs 0.73 single pass): **no gain** | same |

Figures are in `results/figures/`.

## Needs the owner
- **No LLM was available** (no `ANTHROPIC_API_KEY`, no Ollama), so
  generative answers and the LLM judge/rewrite path are unit-tested with a
  fake LLM but not evaluated. To evaluate them, set `ANTHROPIC_API_KEY` in
  your environment (never commit it) and run
  `python experiments/06_agent_eval.py`, which writes
  `results/agent_eval_claude_*.json`. Alternatively, install Ollama, run
  `ollama pull qwen2.5:1.5b`, and pass `--llm ollama`.
- Environment quirk: the global `pip_system_certs` conflicts with the venv's
  `truststore`. The code works around it (`config.undo_global_truststore`).
  Details are in `docs/notes.md`.

## Phase 2 to-do
1. Run the generative agent eval with Claude: answer faithfulness, citation
   precision, and the LLM judge vs the threshold judge.
2. Separate the reasons BM25 wins: score questions that don't name a system
   on their own, add a human-written question subset, and hand-label top-5
   lists to measure the false misses from single-gold labels (this tests the
   explanation for the reranker's R@5 drop).
3. More ablations: weighted RRF, contextual chunk headers, chunk size
   (100/200/400 words), rerank depth (20/50/100), BGE on every chunking,
   and a domain-tuned encoder (e.g. SPECTER2) if CPU time allows.
4. Paired significance tests between configurations (per-query ranks are
   already in `results/per_query_ranks.json`).
5. Build and test the Docker image on a machine with Docker; re-measure
   latency on an unloaded CPU.
6. Technical report (25-40 pages) and one-pager.
