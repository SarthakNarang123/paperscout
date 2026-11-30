// Technical report for paperscout. Compile from the repo root:
//   python report/make_tables.py
//   ..\_tools\.venv\Scripts\python -c "import typst; typst.compile('report/report.typ', output='report/paperscout-report.pdf', root='..')"
// Every number in a table is generated from results/ by make_tables.py; numbers quoted
// in the prose were copied from those same files.
#import "../../_templates/report.typ": *
#import "tables.typ": *

#show: report.with(
  title: "paperscout",
  subtitle: "Measuring Retrieval Quality in an Agentic RAG Assistant over arXiv Papers",
  author: "Sarthak Narang",
  date: "December 2026",
  repo: "https://github.com/SarthakNarang123/paperscout",
  abstract: [
    Retrieval-augmented generation (RAG) systems are usually shown off through chat demos,
    but how good the answers are depends on whether the right passage was retrieved. That
    can be measured. paperscout is a research assistant over a pinned corpus of 200 arXiv
    papers on retrieval and RAG. It includes a section-aware PDF parser, three chunking
    strategies, a BM25 index written from scratch, two dense bi-encoders over a FAISS
    index, reciprocal rank fusion, cross-encoder reranking, and an agent loop (plan →
    retrieve → judge → rewrite → answer) whose citations are checked by an independent
    natural-language-inference model. I built a labeled set of 103 questions, each tied
    to one verbatim evidence sentence, and evaluated 22 retrieval configurations plus 21
    targeted ablations with bootstrap confidence intervals, exact McNemar tests and
    Holm-corrected Wilcoxon tests. The main finding contradicts the usual pitch for
    dense retrieval: BM25 reaches recall\@5 = 0.81 [0.73, 0.87], significantly above
    MiniLM (0.41) and BGE-small (0.55) embeddings and above their RRF hybrids. This
    holds even on the 62 questions that do not mention a system name (0.79). A
    cross-encoder raises recall\@1 from 0.46 to 0.56 but lowers recall\@5. I
    hand-labeled every top-5 list where it lost the gold passage: 6 of 14 contain another
    passage that answers the question, so about half of the loss is an artifact of
    single-gold labels. Reranking 20 candidates is as good as 50 or 100. Title and
    section headers raise BM25's MRR by 0.07, though this is not significant after
    correction. Negative results are reported: equal-weight fusion with a weak dense
    retriever, pseudo-relevance-feedback query rewriting, headers for a dense encoder,
    and the naive whole-chunk NLI premise, which judged only 14% of verbatim quotes as
    supported until it was replaced by SummaC-style sentence windows.
  ],
  keywords: ("retrieval-augmented generation", "BM25", "dense retrieval", "reciprocal rank fusion",
             "cross-encoder", "NLI", "evaluation"),
)

= Introduction

A RAG system answers a question by first retrieving passages from a document collection
and then conditioning a language model on them @lewis2020rag. Whether the answer is right
mostly depends on the first step: a generator cannot cite a passage it was never shown. But the
retrieval stage is the part demos hide. A chat interface shows a fluent answer, not the
ranked list behind it.

paperscout is built the other way around. The chat interface is a thin layer, and most
of the code measures retrieval. The project asks four concrete questions about a
realistic, hard corpus: 200 arXiv papers that all discuss retrieval, RAG and language
models, so the vocabulary overlaps heavily between documents.

+ *Which first-stage retriever finds the evidence?* Classical BM25, small dense
  bi-encoders, or a fusion of both?
+ *Does a cross-encoder reranker help, and at what cost?*
+ *Does chunking matter?* Fixed windows, recursive splitting, or section-aware chunks,
  and at what size?
+ *Can an agent loop improve on one-shot retrieval, and can its citations be verified
  automatically?*

Every number in this report comes from a script in `experiments/` and a file in
`results/` of the repository; the appendix lists the commands. Where a result is
negative or the evaluation itself is biased, the report says so, because these
findings matter more than any single headline number.

#note[*Scope and honesty.* No LLM API key or local LLM was available while this
work was done. The agent was therefore evaluated with its non-LLM fallbacks
(extractive answers, a threshold judge, and pseudo-relevance feedback). The LLM code
paths are unit-tested with a fake model but not measured. @sec-future gives the exact
command to run that evaluation.]

== Contributions

- A complete, tested pipeline (21 pytest tests): arXiv ingestion, section-aware PDF
  parsing, three chunkers, BM25 from scratch, dense + FAISS, RRF, cross-encoder, agent,
  NLI citation verifier, FastAPI + Streamlit front ends.
- A labeled QA set built with a documented, reproducible procedure whose biases are
  measured rather than assumed (@sec-qa).
- A factorial ablation (3 chunkings × 5 first stages × reranker on/off) and 21
  targeted ablations, all with 95% bootstrap CIs and paired significance tests.
- A hand-labeled failure analysis that checks the most tempting excuse for
  the reranker's recall loss and largely rules it out.

= Background

== Retrieval-augmented generation

Lewis et al. @lewis2020rag combine a dense retriever over Wikipedia with a sequence-to-sequence
generator, treating the retrieved passage $z$ as a latent variable:
$ p(y | x) approx sum_(z in "top-k"(p(dot|x))) p_eta (z | x) p_theta (y | x, z). $
Two properties of this formulation drive the design here. First, if no relevant $z$ is
in the top $k$, no generator can recover. Retrieval recall at the context size $k$ is
therefore an upper bound on answer quality. Second, the generator only sees $k$
passages, so the *ordering* within a larger candidate list matters as much as recall at
large depth. This is why the evaluation reports recall at $k in {1, 5, 10}$ together
with MRR and nDCG.

== BM25 <sec-bm25>

BM25 comes from the probabilistic relevance framework @robertson2009bm25. Documents are
ranked by the odds that they are relevant, and under term-independence assumptions this
reduces to a sum of per-term weights over the query terms present in the document.

=== From relevance odds to IDF
In the binary independence model each term $t$ is either present or absent in a document.
Let $p_t$ be the probability that $t$ occurs in a relevant document and $q_t$ the
probability that it occurs in a non-relevant one. Ranking by the log-odds of relevance
gives the Robertson/Spärck Jones term weight @robertson1976relevance
$ w_t = log (p_t (1 - q_t)) / (q_t (1 - p_t)). $
With no relevance information, set $p_t = 1/2$ and estimate $q_t$ by the fraction of
the collection that contains $t$, $q_t approx (n_t + 0.5) / (N + 1)$, where $n_t$ is
the document frequency and $N$ the number of documents. Then
$ w_t = log (N - n_t + 0.5) / (n_t + 0.5), $
the classic IDF. Rare terms get large weights because seeing them is strong evidence
of relevance. This weight goes negative when $n_t > N/2$. Lucene (and this
implementation) adds one inside the logarithm,
$ "idf"(t) = ln(1 + (N - n_t + 0.5) / (n_t + 0.5)), $ <eq-idf>
which keeps every weight positive and changes the ranking only for very common terms.

=== Term-frequency saturation
Counting presence only throws away the term frequency $f_(t,d)$. Robertson and
Walker @robertson1994poisson model term occurrences as a mixture of two Poisson
distributions: one for documents that are "elite" for the term (actually about it) and
one for those that are not. The exact weight from this model is unwieldy, but its shape
is clear. It is zero at $f = 0$, grows with $f$, and *saturates* at the presence-only
weight as $f -> oo$, because after a few occurrences more repetitions add little
evidence of eliteness. BM25 approximates that shape with a simple rational function:
$ "tf-part"(f) = (f (k_1 + 1)) / (f + k_1), $
which equals 1 at $f = 1$ and tends to $k_1 + 1$ as $f -> oo$. The parameter $k_1$
controls how fast it saturates: $k_1 = 0$ reduces to binary presence, and a large
$k_1$ approaches raw term frequency.

=== Length normalization
Long documents contain more term occurrences simply because they are long, either by
covering more topics or by being more verbose. BM25 rescales $k_1$ by the document's
length $|d|$ relative to the average length $"avgdl"$:
$ K_d = k_1 (1 - b + b dot |d| / "avgdl"). $
With $b = 0$ there is no normalization; with $b = 1$, term frequency is divided fully
by relative length. Putting the pieces together:
$ "BM25"(q, d) = sum_(t in q) "idf"(t) dot (f_(t,d) (k_1 + 1)) / (f_(t,d) + K_d). $ <eq-bm25>
paperscout uses the common defaults $k_1 = 1.2$ and $b = 0.75$.

=== Implementation
`retrieval/bm25.py` builds an inverted index: for each term, a postings array of
document ids and a parallel array of term frequencies. A query is scored
*term-at-a-time*. For each query term the contribution @eq-bm25 is computed for its
postings with one vectorized NumPy expression and added into a score accumulator,
so the cost is proportional to the total postings length of the query terms, not to the
corpus size. The length factor $K_d$ is precomputed for every document. The tokenizer
lower-cases, splits on non-alphanumerics, drops a short stopword list and strips a plural
"s" from tokens longer than four characters. A unit test checks the implementation
against @eq-bm25 computed by hand on a three-document corpus.

== Dense retrieval and contrastive embeddings

A dense bi-encoder maps a query and a passage independently to vectors $bold(u) =
E_Q (q)$ and $bold(v) = E_P (p)$ and scores them by inner product, or by cosine
similarity when the vectors are L2-normalized. Passages are encoded once, offline, so
a query costs one encoder pass plus a nearest-neighbor search. Sentence-BERT
@reimers2019sbert showed how to fine-tune BERT-style encoders for this. DPR
@karpukhin2020dpr trains them for passage retrieval with a contrastive objective: for
query $q_i$ with positive passage $p_i^+$ and a batch of other passages as negatives,
$ cal(L)_i = - log exp(s(q_i, p_i^+) \/ tau) / (exp(s(q_i, p_i^+) \/ tau) + sum_(j != i) exp(s(q_i, p_j) \/ tau)), $
the InfoNCE loss @oord2018cpc. Minimizing it pulls each query toward its positive and
pushes it away from the in-batch negatives. The model therefore learns whatever
notion of similarity its training pairs encode. This is the crux for this project:
general-purpose encoders are trained mostly on web question-answer and paraphrase pairs,
not on dense technical prose full of system names and numbers.

Two CPU-sized encoders are compared. *all-MiniLM-L6-v2* (22 M parameters) is a
6-layer MiniLM @wang2020minilm fine-tuned contrastively by the Sentence-Transformers
project. *BGE-small-en-v1.5* (33 M parameters, 12 layers) @xiao2023cpack is trained
with a larger multi-stage contrastive recipe and expects an instruction prefix on
queries, which paperscout adds. Both are capped at 256 input tokens. Vectors go into
an exact FAISS @johnson2019faiss inner-product index. With about 7,000 vectors of
dimension 384, exact search takes well under a millisecond, so an approximate index
would add error and complexity for no benefit.

== Reciprocal rank fusion <sec-rrf>

BM25 scores are unbounded while cosine similarities lie in $[-1, 1]$, so fusing scores
directly requires calibration. Reciprocal rank fusion @cormack2009rrf uses only ranks:
$ "RRF"(d) = sum_(r in R) w_r / (k + "rank"_r (d)), $ <eq-rrf>
with $k = 60$ and, in the original method, all $w_r = 1$. The constant $k$ flattens the
contribution curve, so a document ranked 1st in one list and 30th in another can beat
one that is 5th in one list and absent from the other. Because RRF ignores scores, it
cannot tell a strong retriever from a weak one. @sec-p2 tests the weighted variant
($w_"bm25" > 1$) for exactly this reason.

== Cross-encoder reranking

A cross-encoder concatenates query and passage into a single transformer input and
outputs one relevance logit, so every query token attends to every passage token.
Nogueira and Cho @nogueira2019passage showed that BERT used this way, trained on MS
MARCO @nguyen2016msmarco, greatly improves passage ranking. The cost is one full forward
pass per (query, candidate) pair, so it can only rerank a short list from a cheap first
stage. paperscout uses `ms-marco-MiniLM-L-6-v2` over the top 50 candidates by default
(depths 20 and 100 in @sec-p2).

== NLI-based citation verification

Natural language inference (NLI) classifies a (premise, hypothesis) pair as entailment,
neutral or contradiction @bowman2015snli @williams2018mnli. To check whether a cited
passage supports a sentence, a natural approach is to treat the passage as the premise
and the sentence as the hypothesis. Laban et al. @laban2022summac observed that NLI
models trained on sentence-length premises do poorly when the premise is a whole
document. Their SummaC-ZS method splits the document into sentences, scores the claim
against each, and takes the maximum. paperscout uses a DeBERTa-v3 @he2023debertav3
NLI cross-encoder (`nli-deberta-v3-xsmall`) with two-sentence windows. @sec-nli shows
measured evidence that whole-chunk premises fail here too.

#include "design.typ"

#include "results.typ"
#include "p2.typ"
#include "analysis.typ"
#include "discussion.typ"
