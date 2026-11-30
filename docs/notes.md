# paperscout lab notebook

Dated entries, newest last. Numbers quoted here come from files in `results/`.

## 2026-11-29 - Phase 1 build

### Corpus
- arXiv API query (in `experiments/01_build_corpus.py`): abstracts mentioning
  retrieval-augmented / dense retrieval / reranking, categories cs.CL or cs.IR,
  submitted 2023-2024, sorted by relevance. First 200 papers whose PDFs
  downloaded are pinned in `data/manifest.json` (no download failures occurred).
- One topic on purpose: 200 papers that all talk about "retrieval", "RAG",
  "LLM" make lexical matching much harder than a mixed corpus would.
- Requests are spaced 3 s apart as arXiv asks; full download took ~20 min.
- A handful of off-topic papers slipped in (e.g. a human-scene-interaction
  paper, a MEMS-microphone paper). Kept them: they are realistic noise.

### PDF parsing
- PyMuPDF text blocks in content-stream order. Geometric sorting
  (`sort=True`) interleaves the two columns of ACL-style papers, so it is off.
- Headings = short blocks that are bold or larger than the body font AND look
  like `3.2 Title`, `IV. TITLE`, or a known heading word. Body size = the
  length-weighted mode of block font sizes.
- Everything after "References" is dropped. Reference lists are full of
  retrieval words and would pollute every query. Cost: appendices are
  dropped too.
- Failure seen while building: figure-internal labels like "G F B" matched the
  single-letter appendix pattern. Fixed by requiring a 3+ letter word after
  the number (regression test in `tests/test_retrieval_core.py`).
- Known misses: a heading in the same text block as its first paragraph
  isn't detected, so that text is merged into the previous section. Run
  stats are in `results/corpus_stats.json`.

### Chunking
- Sizes are counted in whitespace words: 200-word target, 40-word overlap
  for `fixed`. No tokenizer dependency, and every strategy is measured the
  same way.
- `recursive` and `section` share the same splitter. The only difference is
  that `section` never crosses a section boundary, which isolates the effect
  of structure-awareness.
- Not done yet: prepending "title / section" headers to chunk text
  ("contextual chunk headers"). It's a phase-2 ablation.

### Retrieval
- BM25 written from scratch (Lucene-style idf, k1 = 1.2, b = 0.75), with a
  postings list per term so a query only touches matching chunks. Checked
  against a hand-computed score in the tests.
- Dense: all-MiniLM-L6-v2 (22M params) as the default and BGE-small-en-v1.5
  (33M) as the stronger encoder. Both are capped at 256 tokens, and BGE gets
  its query instruction prefix. Search uses an exact FAISS inner-product
  index, since ~7k vectors doesn't need ANN.
- Hybrid = reciprocal rank fusion (k = 60) of the BM25 top 50 and the dense
  top 50.
- Reranker = cross-encoder/ms-marco-MiniLM-L-6-v2 over 50 candidates.

### QA set (how it was made, and its biases)
1. `03_sample_qa_candidates.py` (seed 0) shuffled the papers and took one
   "specific-looking" body sentence per paper: 15-45 words, contains a
   number or a claim verb, no citation brackets. Front matter, abstract,
   acknowledgements and limitations were excluded. This gave 130 candidates.
2. I (Claude, an LLM working as the coding assistant) wrote one question per
   usable candidate, reading only the sentence and paper title, and
   deliberately paraphrasing. 27 candidates were rejected as garbled
   extraction (math, figure text), boilerplate, or too vague. **103
   questions over 103 distinct papers.**
3. `05_build_qa.py` checks that every evidence span occurs verbatim in its
   paper's parsed text (all 103 pass).
- Relevance is attached to text, not chunk ids: a chunk is relevant if it is
  from the gold paper and contains at least 50% of the evidence's word
  trigrams. One QA set therefore grades every chunking strategy, and a
  sentence split across two chunks counts for both.
- Bias 1, single-relevant labels: other papers may also answer a question
  ("what does a sparse retriever do?"). Those count as misses, so absolute
  scores are lower bounds.
- Bias 2, lexical overlap: median 50% of question content words appear in
  the evidence (`results/qa_stats.json`). Paraphrasing reduced overlap but
  didn't remove it, and about a third of questions name the system, which
  helps BM25.
- Bias 3, author: an LLM wrote the questions. Phase 2 should add a
  human-written subset to check agreement.

### Environment issue
- HF model downloads crashed with infinite recursion inside `ssl`. Cause:
  the global Python has `pip_system_certs`, which injects pip's vendored
  `truststore` at start-up, and the venv's `httpx2` brings its own
  `truststore` copy. The two wrappers recurse. Fix:
  `config.undo_global_truststore()` extracts the vendored injection before
  any model load. It does nothing on other machines.

### CPU budget
- Three other training jobs share the 8 threads, so torch is capped at 2
  threads (`PAPERSCOUT_THREADS`). At that cap MiniLM encodes ~6-7k chunks
  in roughly 10-20 min. BGE-small is about 2x slower, so it is indexed only
  for section chunking. That's the reason `dense-bge` rows exist only for
  `section`.

### Retrieval ablation results (`results/retrieval_ablation.csv`)
- BM25 wins as a first stage: section chunking R@5 = 0.81, against 0.41
  for MiniLM and 0.55 for BGE-small. Off-the-shelf dense encoders are weak
  on paper text, and the QA set's word overlap (median 50%) favours BM25.
  Both explanations probably apply; phase 2 should separate them, e.g. by
  scoring the questions that don't name the system on their own.
- The cross-encoder raises R@1 and MRR everywhere but lowers BM25's R@5
  (0.81 -> 0.72). Possible cause, not yet checked: it promotes chunks from
  other papers that also answer the question, which the single-gold labels
  count as misses. Phase 2: hand-label the top-5 of 20 such questions.
- RRF with a weak dense retriever hurts BM25. Weighted RRF or
  score-calibrated fusion is the obvious next ablation.
- `parse_seconds_total` = 0.0 in `corpus_stats.json` because the parsed
  JSON was cached from an earlier run, so parse time wasn't re-measured.
  Re-measure in phase 2.
- An earlier indexing process slowed to 149 s/batch, against 6-11 s/batch
  for a fresh process under the same load. The cause wasn't found; a
  restart fixed it.

### Bug: NLI verifier rejected verbatim quotes
- First agent eval run: extractive answers, which copy sentences verbatim
  from the cited chunk, got citation precision 0.14. Diagnosis: with the
  whole ~200-word chunk as the premise, nli-deberta-v3-xsmall gave
  P(entail) = 0.47 for a sentence copied from that chunk.
- Fix: score the claim against every 2-sentence window of the chunk and take
  the max (zero-shot SummaC, Laban et al. 2022). There's a regression test,
  and the eval now has a shuffled-citation control that measures how often
  the verifier "supports" a citation pointing at the wrong chunk.

### Agent eval (`results/agent_eval_extractive.json`)
- Single pass vs agent loop (threshold judge with min_logit = 2.0, PRF
  rewrite, max 2 rounds): context hit 0.73 vs 0.72, and the rewrite fired on
  11/103 questions. The threshold of 2.0 was picked a priori, not tuned. A
  negative result: PRF adds top-chunk terms, and when the top chunks are
  wrong it drifts further from the target.
- Verifier after the windowing fix: 0.91 supported on genuine (verbatim)
  citations, 0.09 on rotated citations. The 9% misses on verbatim quotes are
  NLI false negatives that haven't been inspected yet (phase 2).

## 2026-11-30 - Phase 2

- 08_phase2_ablations.py took about 6 h, not the estimated 1.5 h. The size-100
  MiniLM encode hit the same degraded-process slowdown seen in phase 1
  (4:58 h for 231 batches, then normal speed). The cause is still unknown;
  the likely suspect is CPU contention from the other sessions' training jobs.
- Name split: 41/103 questions name the system, and BM25 R@5 is 0.83 on
  those vs 0.79 on the rest. The "it's just system names" hypothesis is
  mostly rejected.
- False misses: 6/14 of the cross-encoder's lost questions have an
  answering chunk in its top 5, with strict labels (borderline calls = 0).
  Before labeling I had written "mostly genuine misses" into the report
  draft. The labels showed that was too strong, so the claim was rewritten
  to "about half".
- Headers: before running it I had pre-written "no measurable effect" for
  BM25 headers. The data says MRR +0.068 (paired CI [0.018, 0.118]), not
  significant after Holm. Corrected. Lesson: write results prose only
  after the numbers exist.
- Rerank depth 20 = 50 = 100 within noise; 20 is the cheap choice.
- Holm over 32 tests is strict. BM25 vs hybrid-MiniLM MRR (raw p ~ 0.003)
  becomes p = 0.06. Reported as is.
- Template note (proposal, not applied): the shared one-pager template has
  no option for a second figure in a column; it fit here by shortening table
  labels.
