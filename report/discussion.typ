#import "../../_templates/report.typ": *

= Negative results

Each of these was a design choice I expected to help. They are reported because a
reader building a RAG system is likely to make the same choices.

/ Equal-weight hybrid fusion: RRF of BM25 with a weaker dense list lowered R\@5
  significantly (BM25 0.806 → hybrid-MiniLM 0.631, McNemar $p < 0.01$ after Holm).
  Fusion helps only when the lists are comparably good or when their errors are
  uncorrelated. Neither holds here.
/ Pseudo-relevance-feedback rewriting: no gain (0.728 → 0.718 evidence-in-context) on
  the 11 questions the judge flagged.
/ Whole-chunk NLI premises: 0.14 citation precision on verbatim quotes, fixed by
  sentence windows (@sec-nli).
/ Contextual chunk headers for dense retrieval: slightly negative for MiniLM (R\@5
  0.408 → 0.379), probably because the header uses up the 256-token window. They
  help BM25 (@sec-p2).
/ Deeper reranking: 50 or 100 candidates instead of 20 bought nothing for 2.5–5× the
  cost.

= Limitations <sec-limits>

- *One gold passage per question.* All scores are lower bounds. The hand-labeling in
  @sec-falsemiss covers only the reranker's lost questions, not every miss.
- *An LLM wrote the questions*, and they keep a median 50% term overlap with their
  evidence. Results favour lexical matching to an unknown extent, which only
  human-written questions could settle.
- *n = 103.* Differences below about 0.1 in recall cannot be detected. Several
  plausible effects (BGE vs MiniLM, chunking) are not significant and are not claimed.
- *Small encoders only.* Larger or domain-tuned encoders (for example scientific-text
  embeddings) were out of the CPU budget. The conclusion "BM25 beats dense" applies to
  CPU-sized general-purpose encoders, not to dense retrieval in general.
- *No generative evaluation.* No LLM was available, so answer faithfulness and the
  LLM judge and rewrite paths are untested beyond unit tests with a fake LLM.
- *Parser.* Appendices are dropped, and headings that share a text block with body text
  are missed.
- *Latency* was measured on a shared laptop with 2 threads. Only the relative costs are
  reliable.
- *The Docker image has not been built* (no Docker on the development machine).

= Future work <sec-future>

+ *Generative evaluation with Claude.* With a key in the environment (never committed),
  the same script measures LLM answers, the LLM judge and rewrite, and NLI citation
  precision:
  ```
  $env:ANTHROPIC_API_KEY = "<your key>"      # PowerShell; export ... in bash
  python experiments/06_agent_eval.py --llm claude
  ```
  This writes `results/agent_eval_claude_<model>.json` alongside the extractive
  results, so the two are directly comparable. A local model works the same way:
  `ollama pull qwen2.5:1.5b`, then `--llm ollama`.
+ A human-written question subset (about 30 questions) to measure the bias of the
  LLM-written set.
+ Multi-gold relevance: hand-label the pooled top-10 of all systems for every question
  (TREC-style pooling), which would turn lower bounds into estimates.
+ Learned or score-calibrated fusion in place of RRF, and a domain-tuned encoder if a
  GPU becomes available.
+ Faster reranking: a smaller cross-encoder, ONNX/int8 inference, or reranking only
  when the first-stage scores are ambiguous.

= Conclusion

On a hard, single-topic corpus of 200 RAG papers, a from-scratch BM25 found the
evidence in its top 5 for 81% of questions. That is significantly better than
CPU-sized dense encoders and their equal-weight fusions. The lead does not depend on
questions naming the system. The cross-encoder is the only component that significantly improves the
top-ranked result. Hand-labeling shows that about half of its lost top-5 hits (6 of 14)
are other passages that also answer, so its recall loss is part labeling artifact and
part real, and it costs over 99% of query time; depth 20 is as good as 50.
Prefixing chunks with title and section headers is the most promising cheap change for
BM25 (MRR +0.068), though not significant after correction. The agent loop's non-LLM rewrite did not
help. The NLI verifier works, but only once claims are checked against short premise
windows. The most useful outcome is not a single number but the harness: a pinned
corpus, a validated QA set with measured biases, and paired tests. These turn "which
RAG configuration is better?" into a question that can be answered with evidence.

#bibliography("refs.bib", title: "References", style: "ieee")

#appendix[
= Reproduction

All commands run from the repository root on Windows (PowerShell) or Linux. Total wall
time on the development laptop with 2 torch threads is about 5–6 hours, dominated by
encoding and cross-encoder scoring.

```
python -m venv .venv; .venv\Scripts\activate
pip install torch --index-url https://download.pytorch.org/whl/cpu
pip install -r requirements.txt; pip install -e .
pytest                                          # 21 tests (2 slow NLI tests)

python experiments/01_build_corpus.py           # download the 200 pinned PDFs
python experiments/02_parse_and_index.py        # parse, chunk, embed
python experiments/03_sample_qa_candidates.py --n 130 --seed 0
python experiments/05_build_qa.py               # data/qa.jsonl + results/qa_stats.json
python experiments/04_retrieval_ablation.py     # main ablation (results/retrieval_ablation.csv)
python experiments/06_agent_eval.py --llm none  # agent table
python experiments/07_plots.py                  # figures
python experiments/08_phase2_ablations.py       # targeted ablations (results/phase2_ablations.csv)
python experiments/09_analysis.py               # significance + name split
python experiments/10_false_miss.py             # hand-label summary (labels in experiments/)
python report/make_tables.py                    # regenerate report tables
```

= Hyperparameters

#result-table(columns: (auto, 1fr), align: (left, left),
  header: ([Component], [Setting]),
  [BM25], [$k_1 = 1.2$, $b = 0.75$, Lucene idf @eq-idf, stopword list + plural stripping],
  [Chunking], [200 words (ablation: 100, 400); fixed overlap 40 words],
  [Dense], [all-MiniLM-L6-v2; BGE-small-en-v1.5 (query instruction prefix); max 256 tokens; normalized vectors; FAISS IndexFlatIP],
  [Hybrid], [RRF, $k = 60$, top 50 from each list; weighted variant $w_"bm25" in {1, 2, 3}$],
  [Reranker], [cross-encoder/ms-marco-MiniLM-L-6-v2, max 320 tokens, depth 50 (ablation: 20, 100)],
  [Agent], [$k = 5$, judge threshold: CE logit ≥ 2.0, ≤ 2 rewrite rounds, PRF adds 5 terms from top 3 chunks],
  [Verifier], [cross-encoder/nli-deberta-v3-xsmall, 2-sentence windows, support threshold 0.5],
  [Relevance], [same paper and ≥ 50% of evidence word trigrams],
  [Statistics], [1,000 bootstrap resamples (2,000 for paired differences), seed 0; Holm correction],
  [Hardware], [Intel Tiger Lake laptop CPU, torch capped at 2 threads, shared with other jobs],
)

= Example questions

Five questions from `data/qa.jsonl`, chosen to show the range (sampled evidence and the
paraphrased question):

#result-table(columns: (1fr, 1fr), align: (left, left),
  header: ([Question], [Gold evidence (verbatim)]),
  [How many extra tokens does RARE consume compared with rStar?], [Although RARE uses roughly 27.3k more tokens than rStar, its superior accuracy demonstrates ...],
  [Which sentence of a long-form answer is most often unsupported by retrieved documents?], [We find that the last sentence is almost twice as likely to be unsupported compared to other sentence in the answer.],
  [For what retrieved-text budget does proposition-level retrieval beat passage retrieval by the largest margin?], [The largest improvement of proposition retrieval over passage retrieval occurs within the range of 100-200 words ...],
  [What is the cost overhead of Astute RAG compared with the gain it delivers?], [ASTUTE RAG incurs only a marginal cost increase, \<5%, while delivering substantial improvement, \>11% ...],
  [How do sparse retrieval methods represent queries and passages?], [Sparse methods encode queries and passages into sparse vectors, usually based on terms that appear in the queries and passages ...],
)
]
