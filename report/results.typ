#import "../../_templates/report.typ": *
#import "tables.typ": *

= Results <sec-results>

All results use the 103-question set. "CE" is the cross-encoder reranker over 50
first-stage candidates. Brackets are 95% bootstrap CIs.

== Main ablation: chunking × first stage × reranker

@tab-main shows all 22 configurations of the phase-1 factorial run
(`experiments/04_retrieval_ablation.py` → `results/retrieval_ablation.csv`).
@fig-r5 and @fig-mrr plot the section-chunking rows.

#figure(main-table(), caption: [All 22 retrieval configurations. BGE was indexed only
for section chunking because of the CPU budget.]) <tab-main>

#figure(image("../results/figures/retrievers_recall_at_5.png", width: 92%),
  caption: [Recall\@5 by first-stage retriever, with and without the cross-encoder
  (section chunking, 95% bootstrap CIs).]) <fig-r5>

#figure(image("../results/figures/retrievers_mrr_at_10.png", width: 92%),
  caption: [MRR\@10 for the same configurations. The cross-encoder raises MRR for
  every first stage.]) <fig-mrr>

Five observations, each tested for significance in @sec-sig:

+ *BM25 is the best first stage*, with R\@5 = 0.806 on section chunks. The dense
  encoders reach 0.408 (MiniLM) and 0.553 (BGE-small). This is in line with the BEIR
  benchmark @thakur2021beir, where BM25 is a strong zero-shot baseline that many dense
  models fail to beat outside their training domain.
+ *BGE-small is better than MiniLM* (0.553 vs 0.408 R\@5), as expected from its larger,
  better-trained model, but it remains far below BM25.
+ *Equal-weight RRF hurts BM25.* Fusing with MiniLM drops R\@5 from 0.806 to 0.631;
  fusing with BGE drops it to 0.709. Ranks contributed by the weaker list displace good
  BM25 results (@sec-rrf).
+ *The cross-encoder moves the gold chunk to the top but loses some from the top five.*
  For BM25 it raises R\@1 from 0.456 to 0.563 and MRR from 0.581 to 0.642, but R\@5
  falls from 0.806 to 0.718. For the dense first stages it helps across the board
  (MiniLM R\@5 0.408 → 0.602). The best MRR\@10 (0.653) and nDCG\@10 (0.699) come from
  hybrid-MiniLM + CE.
+ *Chunking strategy barely matters.* BM25 R\@5 is 0.777 / 0.786 / 0.806 for fixed /
  recursive / section chunking, and every pair of CIs overlaps heavily
  (@fig-chunking).

#figure(image("../results/figures/chunking_recall_at_5.png", width: 88%),
  caption: [Recall\@5 by chunking strategy for BM25 and for the best hybrid pipeline.]) <fig-chunking>

== Paired significance <sec-sig>

@tab-sig tests the comparisons behind those observations
(`experiments/09_analysis.py` → `results/significance.csv`). With 16 comparisons, each
tested twice (32 tests), the Holm correction is strict.

#figure(sig-table(), caption: [Paired tests. "A / B only" counts discordant questions (gold in the top 5
for one configuration only). "p McN.": exact McNemar test on recall\@5; "p Wil.":
Wilcoxon signed-rank test on reciprocal rank. Both are Holm-corrected across all 32
tests. ΔMRR = MRR(A) − MRR(B).]) <tab-sig>

The significance results are:
- *Significant after correction:* BM25 beats both dense encoders on R\@5 and MRR, and
  beats the MiniLM hybrid on R\@5 (21 vs 3 discordant questions; its MRR advantage,
  $p = 0.06$, misses the threshold). The cross-encoder improves hybrid-MiniLM's MRR by
  +0.204.
- *Not significant:* the cross-encoder's R\@5 loss on BM25 (5 questions gained, 14
  lost), BGE vs MiniLM, and every chunking comparison. These are not claimed as effects.
  Some may be real but are too small to detect with 103 questions.

== Is BM25 winning because questions name the system? <sec-names>

41 of the 103 questions contain the paper's system name, defined as a title prefix of at
most four words before a colon, for example "RARE" or "MAIN-RAG". A rare exact token
like that is ideal for BM25 and could explain its lead. @tab-names splits every
configuration by this flag.

#figure(name-table(), caption: [Section chunking, split by whether the question contains
the paper's system name (41 named, 62 unnamed). Source: `results/name_split.csv`.]) <tab-names>

The hypothesis is mostly *rejected*. BM25's R\@5 drops only from 0.829 on named
questions to 0.790 on unnamed ones, still far above MiniLM (0.435) and BGE (0.532) on
the same unnamed subset. Surprisingly, MiniLM does *better* on unnamed questions. A
plausible reason is that rare coined names like "RAGGED" are split into meaningless
subword pieces, which add noise to the embedding. So the lexical advantage does not come
from system names. It comes from the many specific technical terms each question
shares with its evidence (median 50% term overlap), which this QA-construction method
cannot fully remove.

== Latency

#figure(latency-table(), caption: [Median and 90th-percentile latency per query and stage
(milliseconds), torch capped at 2 threads on a laptop shared with other CPU jobs.
Source: `results/retrieval_latency.json`.]) <tab-lat>

#figure(image("../results/figures/latency_per_stage.png", width: 85%),
  caption: [Where query time goes (section chunking, log scale).]) <fig-lat>

BM25 answers in about 1 ms. MiniLM needs about 64 ms, almost all of it encoding the
query (exact FAISS search over 7,432 vectors takes well under 1 ms). BGE needs 125 ms,
and RRF takes 0.3 ms. The cross-encoder over 50 candidates takes about 12 s, more than
99% of total query time. Two caveats apply: the numbers are pessimistic, because the
machine was shared with other training jobs, and reranking is a batch of 50 full
transformer passes over about 300 tokens each. On an unloaded CPU with more threads,
or on a GPU, it would be one to two orders of magnitude faster, but it would still be
the dominant cost.

== Agent evaluation <sec-agent>

`experiments/06_agent_eval.py --llm none` runs the agent with its extractive fallback,
using section chunking, hybrid-MiniLM + CE and $k = 5$ (@tab-agent). The
*shuffled control* re-verifies each answer after rotating the contexts by one, so every
[n] points at the wrong chunk. A good verifier should reject almost all of those
citations.

#figure(agent-table(), caption: [Agent with extractive answers (no LLM). "Evidence in context":
a relevant chunk is among the 5 contexts. "Answer has evidence": the answer contains at
least 50% of the gold evidence trigrams. Source: `results/agent_eval_extractive.json`.]) <tab-agent>

- *The re-query loop did not help.* The threshold judge declared 11 of 103 questions
  insufficient. Pseudo-relevance-feedback rewriting then changed evidence-in-context
  from 0.728 to 0.718. Adding terms from the top chunks reinforces whatever those chunks
  are about, and when they are wrong the query drifts further away. This is the
  classic failure mode of pseudo-relevance feedback @lavrenko2001relevance.
- *The extractive answer contains the evidence 56% of the time*, compared with 73% for
  the evidence being in context. The idf-overlap sentence picker misses the right
  sentence in about a quarter of the cases where it was available.
- *The verifier discriminates.* It supports 91% of genuine citations and 8–9% of
  shuffled ones. Extractive answers copy their sentences verbatim from the cited chunk,
  so the 9% of genuine citations it rejects are false negatives of the verifier.

=== The whole-chunk NLI failure <sec-nli>

The first version of the verifier used the whole cited chunk as the NLI premise. On the
same extractive answers it reached a citation precision of only *0.14*, even though
every cited sentence was copied verbatim from its chunk. A direct probe showed
$P("entail") = 0.47$ for a sentence copied out of its own 200-word chunk. The 0.14
figure is recorded in the lab notebook, because it came from a run whose output file
was later overwritten (`docs/notes.md`). Small NLI models are trained on single-sentence
premises, and a long premise dilutes the signal. Switching to SummaC-style
@laban2022summac two-sentence windows with a maximum over windows fixed it (0.91
genuine vs 0.09 shuffled). A regression test now checks that a verbatim sentence buried
in 30 filler sentences is still supported.
