#import "../../_templates/report.typ": *

= System design

#figure(
  {
    set text(8.5pt)
    let b(t, f: shade) = rect(fill: f, stroke: 0.6pt + accent, radius: 2pt, inset: 5pt, width: 100%, align(center, t))
    grid(columns: (1fr, 12pt, 1fr, 12pt, 1fr, 12pt, 1fr), row-gutter: 7pt, align: horizon,
      b[*arXiv API* \ 200 pinned ids], [→], b[*PDF parser* \ PyMuPDF, headings], [→], b[*Chunkers* \ fixed · recursive · section], [→], b[*Indexes* \ BM25 · MiniLM · BGE],
      [], [], [], [], [], [], [↓],
      b(f: rgb("#dde6f5"))[*NLI verifier* \ SummaC windows], [←], b[*Answer* \ cited [n]], [←], b[*Judge / rewrite* \ loop ≤ 2 rounds], [←], b[*Retrieve* \ RRF → cross-encoder],
    )
  },
  caption: [paperscout architecture. Offline ingestion (top) builds the indexes. The online agent loop (bottom, right to left) retrieves, judges sufficiency, optionally rewrites, answers with citations, and verifies them.],
) <fig-arch>

== Corpus and ingestion

`experiments/01_build_corpus.py` queries the arXiv API for papers whose abstracts
mention retrieval-augmented generation, dense retrieval or reranking, in cs.CL or cs.IR,
submitted in 2023–2024, sorted by relevance. The first 200 papers whose PDFs downloaded
are pinned in `data/manifest.json`. Later runs read the manifest instead of re-querying,
so the corpus is reproducible even if arXiv's ranking changes. Requests are spaced 3 s
apart, as arXiv asks. All 200 downloads succeeded.

A single topic is a deliberate choice: when 200 papers all discuss "retrieval", "LLM"
and "RAG", lexical matching becomes hard. A few off-topic papers matched the query
anyway (one on human-scene interaction, one on MEMS microphones); I kept them as
realistic noise.

== Section-aware PDF parsing

`ingest/pdf.py` reads PyMuPDF text blocks in content-stream order. For two-column
papers produced by LaTeX this follows reading order, while geometric sorting interleaves
the columns. A block counts as a section heading if it meets three conditions:
- it is short (≤ 80 characters);
- it is bold or larger than the body font, where the body font is the length-weighted
  mode of block font sizes;
- it matches a numbered pattern (`3.2 Dense Retrieval`, `IV. RESULTS`, `A.1 Prompts`)
  or a known heading word (`Abstract`, `Related Work`, ...).

Everything from "References" onward is dropped. Reference lists are dense with retrieval
vocabulary and would pollute every query; the cost is that appendices are lost too.
The median paper parses into 16 sections and 5,220 words; 11 of 200 papers yield two
sections or fewer (`results/corpus_stats.json`).

One parser bug turned up during development and is recorded in the lab notebook:
letters inside figures ("G F B") matched the single-letter appendix pattern. The fix
requires a word of at least three letters after the number, and a regression test now
covers it.

== Chunking

Sizes are counted in whitespace-separated words, so no tokenizer is needed.

/ fixed: sliding 200-word windows with a 40-word overlap over the whole paper,
  ignoring structure.
/ recursive: split on blank lines, then on sentence boundaries, then into raw word
  windows, and greedily merge neighbouring pieces back up to 200 words.
/ section: the same recursive splitter applied *within* each section, so no chunk
  crosses a section boundary.

`recursive` and `section` share their code on purpose: the only difference is
structure-awareness, so its effect is isolated. The three strategies produce 6,614,
6,490 and 7,432 chunks. A 200-word chunk is about 260 WordPiece tokens, so the dense
encoders truncate the tail of the largest chunks while BM25 sees all of the text. The
chunk-size ablation (@sec-p2) probes this.

== Retrieval pipeline

`retrieval/pipeline.py` combines a first stage (`bm25`, `dense`, or a `hybrid` RRF of
the BM25 and dense top 50) with optional cross-encoder reranking of $N = 50$
candidates, and records wall-clock time for every stage. Embeddings are cached to disk
per (chunking, model) pair, since encoding is the slowest offline step on a CPU.

== Agent loop

`agent/loop.py` implements the loop in @fig-arch. Every step has an LLM version and a
non-LLM fallback, so the whole loop runs and can be evaluated without an API key:

#result-table(columns: (auto, 1fr, 1fr), align: (left, left, left),
  header: ([Step], [With an LLM (Claude / Ollama)], [Without an LLM]),
  [plan], [decompose into ≤ 3 search queries], [the question itself],
  [retrieve], table.cell(colspan: 2)[hybrid + rerank for each query; keep each chunk's best score; top $k = 5$],
  [judge], [LLM answers SUFFICIENT / INSUFFICIENT], [top cross-encoder logit ≥ 2.0],
  [rewrite], [LLM rewrites the query], [pseudo-relevance feedback: append 5 terms from the top 3 chunks, ranked by frequency × idf (RM3-style @lavrenko2001relevance)],
  [answer], [2–4 sentences, each ending in [n] markers], [extractive: the two sentences with the highest idf-weighted query overlap, each cited],
  [verify], table.cell(colspan: 2)[NLI verifier (same in both modes)],
)

The judge/rewrite step runs at most twice. The LLM backend is chosen at run time:
Claude if `ANTHROPIC_API_KEY` is set, otherwise Ollama if a local server answers,
otherwise none. The key is read only from the environment and never stored. Every step
is appended to a trace, which the UI displays.

== Citation verifier <sec-verifier>

`agent/verifier.py` splits the answer into sentences and attaches to each the [n]
markers it carries; a marker after the final period belongs to the sentence before it.
For each cited chunk the verifier builds overlapping windows of two consecutive
sentences and computes $P("entailment")$ of the claim given each window with the NLI
cross-encoder. The label index is read from the model config rather than hard-coded.
The rule is

$ "supported"(c) <=> max_(n in "cites"(c)) max_(w in "windows"(n)) P("entail" | w, c) >= 0.5. $ <eq-nli>

*Citation precision* is the fraction of cited sentences that are supported. A separate
NLI model is used on purpose: a generator grading its own citations would share its
blind spots.

== Serving

`api.py` uses FastAPI to expose three endpoints:
- `GET /health`;
- `POST /search`: ranked chunks plus per-stage latency;
- `POST /ask`: the answer, its contexts, the verification checks and the trace.

A Streamlit UI calls the API. A CPU-only Dockerfile installs the CPU PyTorch wheel and
mounts the corpus rather than baking it in. Docker was not available on the development
laptop, so the image has not been built (@sec-limits).

= Evaluation methodology <sec-method>

== Building the QA set <sec-qa>

There is no labeled QA set for a one-off corpus like this, so I built one in three
logged steps.

+ *Sampling evidence.* `03_sample_qa_candidates.py` (seed 0) shuffles the papers and
  takes one body-text sentence per paper. Front matter, abstract, acknowledgements and
  limitations are excluded, because abstracts are the easiest passages to find. A
  sentence qualifies if it has 15–45 words, contains a number or a claim verb
  ("outperform", "propose", "achieve", ...), has no citation brackets or figure
  references, and is more than 70% letters (which filters out garbled math). This gave
  130 candidates.
+ *Writing questions.* For each candidate, a question and a short reference answer were
  written from only the sentence and the paper title. The questions deliberately
  paraphrase the sentence (synonyms, reordered clauses) rather than copy it. 27
  candidates were rejected as garbled extraction, boilerplate or too vague, leaving
  *103 questions over 103 distinct papers* (`experiments/qa_questions.py`). The
  questions were written by Claude, the LLM coding assistant used to build this project.
+ *Validation.* `05_build_qa.py` asserts that every evidence span occurs verbatim in
  its paper's parsed text. All 103 pass.

== Relevance labels that work for any chunking

A label tied to a chunk id is only valid for one chunking strategy, so each question
instead carries its *evidence text*. A chunk $c$ is relevant to question $q$ if it
comes from $q$'s paper and contains at least half of the evidence's word trigrams:

$ "rel"(q, c) <=> "paper"(c) = "paper"(q) and (|T(e_q) inter T(c)|) / (|T(e_q)|) >= 0.5, $

where $T(dot)$ is the set of lower-cased word trigrams. If an evidence sentence is split
across two chunks, both halves count as relevant, and small whitespace or hyphenation
differences are tolerated. Every question has at least one relevant chunk under every
chunking strategy.

== Known biases of the QA set

/ Single gold passage: another paper may also answer a question (for example "how do
  sparse retrievers represent text?"). Such hits count as misses, so all scores are
  lower bounds. @sec-falsemiss measures how often this happens.
/ Lexical overlap: despite the paraphrasing, a median of 50% of each question's content
  terms appear in its evidence sentence (`results/qa_stats.json`), and 41 of the 103
  questions name the paper's system (for example "What is OS3 ..."). Both favour BM25;
  @sec-names measures by how much.
/ Authorship: an LLM wrote the questions. Questions written by people may be phrased
  differently, so a human-written subset is future work.

== Metrics

For one question, let $r_1, ..., r_K in {0, 1}$ be the relevance flags of the ranked
list and $R$ the number of relevant chunks in the corpus. Then

$ "Recall@"k = bb(1)[exists i <= k : r_i = 1], quad "MRR@"10 = 1 / (min{i <= 10 : r_i = 1}) $

(with $"MRR" = 0$ if there is no hit), and

$ "nDCG@"10 = (sum_(i=1)^(10) r_i \/ log_2(i + 1)) / (sum_(i=1)^(min(R, 10)) 1 \/ log_2(i + 1)) $

@jarvelin2002cumulated. Recall\@k is used in its "any relevant" (success\@k) form,
because one evidence chunk is enough to answer. Each metric is averaged over the 103
questions.

== Uncertainty and significance

The 95% confidence intervals are percentile bootstrap intervals @efron1993bootstrap
with 1,000 resamples of the 103 questions. Configurations are compared *pairwise*,
because both run on the same questions:
- *Recall\@5* (binary): exact McNemar test @mcnemar1947, i.e. a two-sided binomial test
  on the discordant questions (those hit by only one of the two configurations).
- *MRR\@10*: Wilcoxon signed-rank test @wilcoxon1945 on the per-question differences
  in reciprocal rank, plus a paired-bootstrap CI of the mean difference.

All $p$-values in a family are Holm–Bonferroni corrected @holm1979. Smucker et al.
@smucker2007comparison discuss how to choose significance tests in IR. With $n = 103$,
recall differences below about 0.1 are generally not detectable, and the report says so
where it matters.
