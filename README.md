# paperscout

**An agentic RAG research assistant over 200 arXiv papers, built to measure retrieval quality rather than to demo a chatbot.**

paperscout ingests arXiv PDFs with a section-aware parser and chunks them three
ways. It retrieves with a BM25 index written from scratch, dense embeddings, or
a reciprocal-rank-fusion hybrid, and can rerank with a cross-encoder. Answers
come from an agent loop (plan → retrieve → judge → rewrite → answer) whose
inline citations are checked by an independent NLI model. All 22 retrieval
configurations are scored on a labeled set of 103 questions with recall@k,
MRR, nDCG and 95% bootstrap confidence intervals, plus 21 targeted ablations
and Holm-corrected paired significance tests.

📄 **[Technical report (27 pp, PDF)](report/paperscout-report.pdf)** ·
**[One-pager (PDF)](onepager/paperscout-onepager.pdf)**

![Recall@5 by retriever](results/figures/retrievers_recall_at_5.png)

## Headline results (measured, real data)

Corpus: 200 arXiv papers (cs.CL/cs.IR, 2023–24) on RAG and neural retrieval,
section chunking (7,432 chunks), 103 labeled questions with one gold evidence
sentence each. Source: [`results/retrieval_ablation.csv`](results/retrieval_ablation.csv).

| First stage | Rerank | R@1 | R@5 (95% CI) | R@10 | MRR@10 | nDCG@10 |
|---|---|---|---|---|---|---|
| BM25 (from scratch) | – | 0.46 | **0.81** [0.73, 0.87] | 0.85 | 0.58 | 0.65 |
| BM25 | cross-encoder | 0.56 | 0.72 [0.63, 0.80] | 0.83 | 0.64 | 0.69 |
| Dense MiniLM-L6 | – | 0.23 | 0.41 [0.31, 0.51] | 0.53 | 0.31 | 0.37 |
| Dense BGE-small | – | 0.24 | 0.55 [0.47, 0.64] | 0.65 | 0.36 | 0.43 |
| Hybrid (BM25 + MiniLM, RRF) | – | 0.31 | 0.63 [0.54, 0.73] | 0.75 | 0.45 | 0.52 |
| Hybrid (BM25 + BGE, RRF) | – | 0.34 | 0.71 [0.61, 0.79] | 0.76 | 0.49 | 0.56 |
| Hybrid (BM25 + MiniLM) | cross-encoder | **0.57** | 0.73 [0.64, 0.82] | 0.84 | **0.65** | **0.70** |

What the numbers say:

1. **BM25 is the strongest first stage on this corpus.** Off-the-shelf dense
   encoders trained on web QA lose by 25–40 recall points on technical paper
   text, which matches the BEIR finding (Thakur et al., 2021) that BM25 is a
   strong zero-shot baseline. Part of the gap comes from the QA set: questions
   share a median 50% of their content words with the evidence, and about a
   third name the paper's system
   ([`results/qa_stats.json`](results/qa_stats.json)). But the lead does not
   depend on system names: on the 62 questions that name none, BM25 still gets
   R@5 = 0.79 ([`results/name_split.csv`](results/name_split.csv)). BM25 beats
   both dense encoders significantly (exact McNemar, Holm-corrected,
   [`results/significance.csv`](results/significance.csv)).
2. **The cross-encoder trades recall for precision at the top.** It raises
   R@1 (0.46 → 0.56 for BM25) and MRR, but lowers BM25's R@5 (not significant
   after correction). I hand-labeled all 14 lost questions: in 6 the reranked
   top 5 contains another passage that answers, so about half the loss is an
   artifact of single-gold labels
   ([`results/false_miss_labels.json`](results/false_miss_labels.json)).
3. **Hybrid fusion only pays off when the dense side is decent.** RRF with
   weak MiniLM drags BM25 down (0.81 → 0.63 R@5). With BGE it does less
   damage (0.71). Weighting BM25 3× in RRF recovers part of it (BGE: 0.71 →
   0.74) but never beats BM25 alone.
4. **Chunking matters less than the retriever.** BM25 R@5 is 0.78 / 0.79 /
   0.81 for fixed / recursive / section chunking, all inside overlapping CIs
   ([figure](results/figures/chunking_recall_at_5.png)).
5. **Latency (median per query, 2 CPU threads on a shared laptop):** BM25
   1 ms, MiniLM query encode + FAISS 64 ms, BGE 125 ms, RRF 0.3 ms,
   cross-encoder over 50 candidates ≈ 12 s. Reranking is >99% of query time
   ([`results/retrieval_latency.json`](results/retrieval_latency.json),
   [figure](results/figures/latency_per_stage.png)).

**Agent, extractive backend (no LLM available in phase 1)**, k = 5, section
chunking, hybrid + rerank ([`results/agent_eval_extractive.json`](results/agent_eval_extractive.json)):

| Variant | Evidence in context | Answer contains evidence | Citations supported (NLI) | Shuffled-citation control |
|---|---|---|---|---|
| Single retrieval pass | 0.73 | 0.56 | 0.91 | 0.09 |
| Agent loop (judge + PRF rewrite, fired on 11/103) | 0.72 | 0.54 | 0.92 | 0.08 |

6. **The no-LLM re-query step does not help.** Pseudo-relevance-feedback
   rewriting changed nothing measurable; the LLM rewrite path is the
   job for the LLM path (needs an API key, see below).

**Phase-2 ablations** ([`results/phase2_ablations.csv`](results/phase2_ablations.csv)):
prefixing chunks with title + section headers raises BM25 MRR@10 from 0.58 to 0.65
(paired CI excludes 0, not significant after Holm). Chunk size: BM25 peaks at 200
words (0.70 / 0.81 / 0.77 R@5 at 100 / 200 / 400). Rerank depth: 20, 50 and 100
candidates give the same quality, so depth 20 is 2.5× cheaper at no measured cost.
7. **The citation verifier discriminates.** It supports 91% of genuine
   citations and only 9% of citations deliberately pointed at the wrong
   chunk. Before the SummaC-style windowing fix it supported only 14% of
   verbatim quotes ([notes](docs/notes.md)).

## How it works

```
arXiv API ─► PDF (PyMuPDF) ─► section-aware parse ─► chunk {fixed | recursive | section}
                                                          │
                     ┌──────────────── BM25 (inverted index, from scratch)
 query ─► plan ─►    ├──────────────── dense (MiniLM / BGE + FAISS IndexFlatIP)
                     └─ RRF fusion ─► cross-encoder rerank ─► top-k chunks
                                                          │
          judge sufficient? ── no ─► rewrite (LLM, or pseudo-relevance feedback) ─► retrieve again
                │ yes
                ▼
          answer with [n] citations ─► NLI citation verifier (DeBERTa-v3-xsmall)
```

* **LLM backends** ([`agent/llm.py`](src/paperscout/agent/llm.py)): uses
  Claude if `ANTHROPIC_API_KEY` is set and Ollama if a local server is
  running. Otherwise every step has a non-LLM fallback: the judge thresholds
  the reranker score, the rewrite uses RM3-style pseudo-relevance feedback,
  and the answer is extractive with citations. The full loop is therefore
  testable and measurable with no API key.
* **Citation verifier** ([`agent/verifier.py`](src/paperscout/agent/verifier.py)):
  splits the answer into sentences and scores P(entailment | cited chunk,
  sentence) with an NLI cross-encoder that is independent of the generator.

## QA set: how it was made

1. [`03_sample_qa_candidates.py`](experiments/03_sample_qa_candidates.py)
   samples one specific-looking body sentence per paper (seed 0). Abstracts
   and front matter are excluded because they are the easiest passages to
   find.
2. A question was hand-written for each usable sentence, paraphrased to avoid
   copying its wording ([`qa_questions.py`](experiments/qa_questions.py)).
   27 of the 130 candidates were rejected as garbled or vague. The questions
   were written by Claude (an LLM) while building the project, and that is a
   source of bias.
3. [`05_build_qa.py`](experiments/05_build_qa.py) checks that every gold
   evidence span occurs verbatim in its paper.

Relevance is attached to text, not chunk ids: a chunk is relevant if it comes
from the gold paper and contains at least 50% of the evidence's word trigrams.
One QA set therefore grades every chunking strategy fairly.

## Run it

```bash
python -m venv .venv && .venv/Scripts/activate         # (source .venv/bin/activate on Linux/macOS)
pip install torch --index-url https://download.pytorch.org/whl/cpu
pip install -r requirements.txt && pip install -e .
pytest -m "not slow"                                   # fast tests; drop -m to include the NLI test

python experiments/01_build_corpus.py      # ~20 min: downloads the 200 pinned PDFs (3 s/request)
python experiments/02_parse_and_index.py   # parse + embed (~1 h on 2 threads)
python experiments/05_build_qa.py          # rebuild + validate data/qa.jsonl
python experiments/04_retrieval_ablation.py
python experiments/06_agent_eval.py --llm none
python experiments/07_plots.py
python experiments/08_phase2_ablations.py   # ~2-6 h on 2 shared threads
python experiments/09_analysis.py           # significance + name split
python experiments/10_false_miss.py         # false-miss summary from hand labels
python experiments/11_phase2_plots.py
python experiments/12_dense_failures.py

uvicorn paperscout.api:app --port 8000     # API:  POST /search, POST /ask, GET /health
streamlit run ui/app.py                    # UI
```

Docker: `docker build -t paperscout .` then
`docker run -p 8000:8000 -v "$PWD/data:/app/data" -e ANTHROPIC_API_KEY paperscout`
(build the corpus on the host first). `PAPERSCOUT_THREADS` caps torch threads
(default 2).

## Repo map

| Path | What |
|---|---|
| `src/paperscout/ingest/` | arXiv client, section-aware PDF parser, 3 chunkers |
| `src/paperscout/retrieval/` | BM25, dense + FAISS, RRF, cross-encoder, pipeline with stage timings |
| `src/paperscout/agent/` | LLM backends, agent loop, NLI citation verifier |
| `src/paperscout/eval/` | metrics (recall@k, MRR, nDCG), QA relevance labels |
| `src/paperscout/api.py`, `ui/app.py` | FastAPI backend, Streamlit UI |
| `experiments/` | every script that produces a number in `results/` |
| `data/manifest.json`, `data/qa.jsonl` | pinned corpus ids + labeled questions (PDFs are not committed) |
| `report/`, `onepager/` | Typst sources + PDFs (`report/make_tables.py` regenerates every table from `results/`) |
| `docs/notes.md` | lab notebook: decisions, bugs, dead ends |

## Limitations

* **Single gold passage per question.** Other papers that also answer a
  question count as misses, so absolute scores are lower bounds. This
  probably penalises the cross-encoder most (see result 2).
* **QA set favours lexical matching.** It has moderate word overlap with the
  evidence, many questions name a system, and an LLM wrote it. A
  human-written subset is planned.
* **No generative answer evaluation yet** (run `python experiments/06_agent_eval.py --llm claude` with `ANTHROPIC_API_KEY` set). No API key or local LLM was
  available during phase 1, so the agent was evaluated with its extractive
  fallback only.
* **The parser drops appendices** (everything after "References") and misses
  headings that share a text block with body text.
* **Latency was measured on a laptop shared with other CPU jobs**, with torch
  capped at 2 threads. Absolute times are pessimistic; the relative cost of
  each stage is the useful part.

## References

* S. Robertson, H. Zaragoza. *The Probabilistic Relevance Framework: BM25 and Beyond.* Foundations and Trends in IR, 2009.
* G. Cormack, C. Clarke, S. Buettcher. *Reciprocal Rank Fusion Outperforms Condorcet and Individual Rank Learning Methods.* SIGIR 2009.
* N. Thakur, N. Reimers, A. Rücklé, A. Srivastava, I. Gurevych. *BEIR: A Heterogeneous Benchmark for Zero-shot Evaluation of Information Retrieval Models.* NeurIPS Datasets & Benchmarks, 2021.
* N. Reimers, I. Gurevych. *Sentence-BERT: Sentence Embeddings using Siamese BERT-Networks.* EMNLP 2019.
* R. Nogueira, K. Cho. *Passage Re-ranking with BERT.* arXiv:1901.04085, 2019.
