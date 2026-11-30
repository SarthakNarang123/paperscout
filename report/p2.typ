#import "../../_templates/report.typ": *
#import "tables.typ": *

== Are the reranker's lost hits real misses? <sec-falsemiss>

Under single-gold labels, a reranker that promotes a *different* passage that also
answers the question gets penalized. That is the obvious excuse for the cross-encoder's
lower R\@5. `experiments/10_false_miss.py` takes the 14 questions where BM25 had the
gold chunk in its top 5 but BM25 + CE did not, and lists the reranked top 5 with each
chunk's paper title and its two sentences that overlap most with the question and the
reference answer. Each of the 70 chunks was then labeled 1 if a reader could answer the
question from it alone, and 0 otherwise. The rule is strict: being on the same topic is
not enough, and borderline cases were labeled 0. The labels and a note on each question
are in `experiments/false_miss_labels.py`, and the summary is in
`results/false_miss_labels.json`.

#result-table(columns: (1fr, auto), align: (left, right),
  header: ([Outcome over the 14 lost questions], [Count]),
  [Top 5 contains a chunk that answers the question (*false miss*)], [6],
  [Top 5 contains no answering chunk (*genuine miss*)], [8],
  [Answering chunks among the 70 labeled], [7],
)

*The excuse is partly true.* 6 of 14 (43%) are false misses. In five of them the
answering chunk comes from the gold paper itself: a different passage, such as the
abstract or a results paragraph, states the same fact as the sampled evidence sentence.
In the sixth (the Ragas question) a different paper answers. The other 8 are genuine
misses. In those, the cross-encoder promoted chunks that share the question's topic
("query rewriting", "knowledge graphs", "parameter-efficient tuning") but not its
specific fact. For example, for "Why was Vicuna-13B used as a reader?" it ranks four
chunks that mention Vicuna-13B as a reader but never give the reason (a ChatGPT rate
limit). This is a characteristic failure of an MS MARCO reranker: it is trained to
judge whether a passage is *about* the query, not whether it contains the specific
missing fact.

Counting the 6 false misses as hits would raise BM25 + CE's R\@5 from 0.718 to about
0.777, which is still below BM25's 0.806. The comparison is not exact, though, because
BM25's own top-5 lists were not hand-labeled and may contain false misses too. The fair
summary is that the cross-encoder's R\@5 loss is about half labeling artifact and half
real, and neither half is statistically significant (5 vs 14 discordant questions,
McNemar $p = 1.0$ after Holm).

== Targeted ablations <sec-p2>

`experiments/08_phase2_ablations.py` runs four targeted ablations on section chunking
without reranking unless stated (@tab-p2, `results/phase2_ablations.csv`). Two rows
reproduce phase-1 configurations exactly (depth 50 and equal-weight RRF), which checks
that the two pipelines agree.

#figure(p2-table(), caption: [Phase-2 ablations, section chunking, 103 questions.
`wrrf-X-wN`: RRF with BM25 weight N. `headers-*`: chunk text prefixed with
"title. section." for indexing. `sizeN-*`: N-word chunks. `bm25-ce-depthN`: cross-encoder
over the BM25 top N.]) <tab-p2>

=== Weighted RRF
Equal-weight RRF lets the weak dense list displace good BM25 results (@sec-rrf). Giving
BM25 weight $w$ in @eq-rrf raises R\@5 steadily: 0.631 → 0.660 → 0.680 with MiniLM, and
0.709 → 0.728 → 0.738 with BGE, for $w = 1, 2, 3$ (@fig-wrrf). The paired-bootstrap CIs
of the MRR gain exclude zero (MiniLM +0.045 [0.005, 0.087]; BGE +0.041 [0.008, 0.075]),
but neither survives the Holm correction. Even at $w = 3$, the fusion stays below BM25
alone (0.806). With encoders this weak, fusion has nothing useful to add. The weight
matters, but the best weight here would be close to "ignore the dense list".

#figure(image("../results/figures/p2_weighted_rrf.png", width: 72%),
  caption: [Recall\@5 against the BM25 weight in weighted RRF. The dashed line is BM25 alone.]) <fig-wrrf>

=== Contextual chunk headers
Prefixing each chunk's indexed text with its paper title and section heading raises
BM25's MRR\@10 from 0.581 to 0.648 (+0.068, paired CI [0.018, 0.118]) and R\@5 from
0.806 to 0.825. Titles carry exactly the rare tokens (system names, task names) that a
chunk deep inside a paper lacks. For MiniLM the change is slightly negative (R\@5 0.408
→ 0.379, MRR −0.009 [−0.053, 0.034]). A plausible reason is that the header uses up
part of the encoder's 256-token budget and pushes body text out of the window. The BM25
gain is the largest single improvement in the study after the cross-encoder's MRR
effect, but after Holm correction over 32 tests it is not significant (Wilcoxon
$p = 0.45$). I report it as a promising result, not an established one.

=== Chunk size
BM25 does best at 200 words (R\@5 0.699 / 0.806 / 0.767 at 100 / 200 / 400 words). At
100 words a fact and the context that names it are often split across chunks. At 400
words, length normalization dilutes the matching terms. MiniLM moves the other way
(0.437 / 0.408 / 0.408) because it truncates at 256 tokens, so for it longer chunks mean
more unseen text (@fig-sizedepth, left). The default of 200 words was a reasonable
choice for BM25, and smaller chunks would suit the dense encoder.

#figure(image("../results/figures/p2_size_depth.png", width: 100%),
  caption: [Left: recall\@5 against chunk size. Right: cross-encoder depth over BM25 candidates.]) <fig-sizedepth>

=== Rerank depth
Reranking 20, 50 or 100 BM25 candidates gives practically identical quality: R\@5
0.738 / 0.718 / 0.718 and MRR 0.637 / 0.642 / 0.639 (@fig-sizedepth, right). Going from depth 20 to depth 50
moved the gold chunk into the top 5 for one question and out of it for three. Going from
50 to 100 changed no question. Since cross-encoder cost is linear in depth, depth 20 is 2.5× cheaper
than the default of 50 at no measured loss. This is the most practically useful
phase-2 finding.
