# STATUS: paperscout, end of phase 2 (2026-11-30)

Repo: https://github.com/SarthakNarang123/paperscout
Report: `report/paperscout-report.pdf` (27 pages). One-pager: `onepager/paperscout-onepager.pdf`.

## What works (tested: `pytest` gives 21 passed, including 2 slow NLI tests)
- **Ingestion:** arXiv client; 200-paper corpus pinned in `data/manifest.json`;
  section-aware PDF parser; fixed / recursive / section chunkers.
- **Retrieval:** BM25 written from scratch, MiniLM / BGE-small with FAISS, RRF
  (plain and weighted), cross-encoder reranking, per-stage timings.
- **Agent:** plan → retrieve → judge → rewrite → answer → NLI citation verifier
  (SummaC windows). Uses Claude, Ollama, or a non-LLM fallback.
- **Serving:** FastAPI, Streamlit UI. The Dockerfile is written but **not built**
  (no Docker on the laptop).

## Headline results (103 questions, section chunking)
| Result | Value | File |
|---|---|---|
| BM25 R@5 | 0.81 [0.73, 0.87] | `results/retrieval_ablation.csv` |
| Dense MiniLM / BGE-small R@5 | 0.41 / 0.55 (both significantly below BM25) | same + `results/significance.csv` |
| BM25 R@5 on questions naming no system (n = 62) | 0.79 | `results/name_split.csv` |
| Cross-encoder on BM25: R@1 / R@5 | 0.46 → 0.56 / 0.81 → 0.72 (n.s.) | `results/retrieval_ablation.csv` |
| Reranker's lost hits that are false misses (hand-labeled) | 6 / 14 | `results/false_miss_labels.json` |
| Best MRR@10 / nDCG@10 (hybrid MiniLM + CE) | 0.65 / 0.70 | `results/retrieval_ablation.csv` |
| Title/section headers, BM25 MRR@10 | 0.58 → 0.65 (paired CI excludes 0; n.s. after Holm) | `results/phase2_ablations.csv` |
| Weighted RRF w = 3 (BGE) R@5 | 0.71 → 0.74 (n.s.), still below BM25 | same |
| Rerank depth 20 / 50 / 100 R@5 | 0.74 / 0.72 / 0.72 (no difference) | same |
| Chunk size 100 / 200 / 400, BM25 R@5 | 0.70 / 0.81 / 0.77 | same |
| Dense misses where BM25 ranks gold first | 19 (10 right paper, wrong passage) | `results/dense_failures.json` |
| Agent: single pass vs PRF loop, evidence in context | 0.73 vs 0.72 (no gain) | `results/agent_eval_extractive.json` |
| NLI verifier: genuine vs wrong-chunk citations supported | 0.91 vs 0.09 | same |

## Needs the owner
- **Generative evaluation (no API key was available).** To run it, set
  `ANTHROPIC_API_KEY` in your environment (never commit it) and run
  `python experiments/06_agent_eval.py --llm claude`. It writes
  `results/agent_eval_claude_<model>.json` next to the extractive results.
  The Ollama alternative is `ollama pull qwen2.5:1.5b`, then `--llm ollama`.
- Commit history from phase 1 still has `Co-Authored-By` trailers. The history
  rewrite is on hold until you confirm; phase-2 commits have no trailers.

## Left for later (phase 3 / optional)
- A human-written question subset; pooled multi-gold labels.
- Generative eval with Claude (above), then update the report's agent section.
- Build and test the Docker image on a machine with Docker; re-measure latency
  on an unloaded CPU.
- A larger or domain-tuned encoder if a GPU is available (SPECTER2 skipped
  for CPU budget).
