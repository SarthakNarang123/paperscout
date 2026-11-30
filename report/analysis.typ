#import "../../_templates/report.typ": *

= Failure analysis

== Where dense retrieval fails <sec-densefail>

`experiments/12_dense_failures.py` collects the questions where BM25 ranks a relevant
chunk *first* but MiniLM has none in its top 10. There are 19 such questions
(`results/dense_failures.json`). They split into two clear groups.

/ Right paper, wrong passage (10 of 19): the dense top-1 chunk comes from the gold
  paper but not the passage holding the fact. For example, for "What kind of architecture
  does MST-R propose to exploit complementary retrieval approaches?" MiniLM returns
  MST-R's introduction. A single 384-dimensional vector summarizes what a chunk is
  *about*, and every chunk of a paper is about the same thing. BM25 instead rewards the
  rare combination "complementary" + "exploit" that occurs only in the evidence passage.
/ Wrong paper (9 of 19): the dense top-1 chunk comes from another paper. In 3 cases a
  coined system name is confused with a similar-looking one. Both "What advantage does
  LA-RAG have for speech recognition?" and "What is the cost overhead of Astute RAG ...?"
  retrieve *Adaptive-RAG* first, and "How does REAR make RAG relevance-aware?" retrieves
  *ARAGOG*. Subword tokenization splits such names into common pieces ("la", "-",
  "rag"), whereas BM25 sees "la-rag" and "astute" as single rare tokens with high idf
  (the tokenizer keeps hyphenated words whole). In the other 6 cases dense retrieval
  lands on a paper about a neighbouring topic, for example a robustness question
  retrieves a RAG-alignment paper.

The median failing question contains three corpus-rare terms (idf ≥ 4). This explains
the result in @sec-names: BM25's advantage comes from rare *technical* words, not only
system names, and in this corpus every question has some.

== Where the cross-encoder fails

@sec-falsemiss showed that 8 of the cross-encoder's 14 lost questions are genuine
misses. They follow one pattern: the reranker prefers passages that repeat the
question's *topic* over passages that contain its *answer*. The MS MARCO training data
rewards exactly that, since a passage is relevant there if it addresses the query's
subject. For "Why was Vicuna-13B used as a reader?" four of the top five chunks state
that Vicuna-13B is the reader, and none says why.

== Where the agent fails

Of the 103 questions, the single-pass agent's extractive answer contained the evidence
for 58 (56%), and the evidence was in its context for 75 (73%). The gap of 17 questions
is answer selection: the sentence picker scores sentences by idf-weighted overlap with
the question, and the evidence sentence often paraphrases the question rather than
repeating it. A generative model, or a cross-encoder used to choose sentences, is the
natural fix. Measuring either needs the LLM path (@sec-future).

= Worked example: BM25 by hand

The unit test `test_bm25_matches_hand_computation` uses three documents: "dense
retrieval" (length 2), "sparse retrieval retrieval" (length 3) and "graph neural
network" (length 3), so $N = 3$ and $"avgdl" = 8\/3$. The query is "retrieval", which
has $n_t = 2$:
$ "idf" = ln(1 + (3 - 2 + 0.5) / (2 + 0.5)) = ln 1.6 approx 0.470. $
For document 1 ($f = 1$, $|d| = 2$): $K_d = 1.2 (0.25 + 0.75 dot 2 \/ (8\/3)) = 0.975$, so
the score is $0.470 dot (1 dot 2.2) \/ (1 + 0.975) approx 0.524$.
For document 2 ($f = 2$, $|d| = 3$): $K_d = 1.2 (0.25 + 0.75 dot 3 \/ (8\/3)) = 1.3125$,
so the score is $0.470 dot (2 dot 2.2) \/ (2 + 1.3125) approx 0.624$.
Document 2 ranks above document 1, but by far less than a factor of two, even though it
contains the term twice. This is saturation and length normalization working together.
Document 3 scores 0. The test asserts that the inverted-index implementation reproduces
these values to floating-point precision.

= Engineering and testing

The repository has 21 pytest tests (`pytest -m "not slow"` runs 19 in about 7 s; the 2
slow tests load the NLI model):

- *Retrieval core:* BM25 against the hand computation, ranking order, zero-score
  exclusion, idf monotonicity; RRF tie-breaking and exact scores; recall/MRR/nDCG on
  hand-checked lists, including the $R = 0$ edge case.
- *Ingestion:* fixed-window overlap and coverage; the recursive splitter never exceeds
  the size limit and never loses a word; section chunks never cross sections; the
  heading detector, including the figure-letter regression; dehyphenation.
- *Labels:* evidence relevance across a chunk boundary, and rejection of a chunk from
  the wrong paper.
- *Agent:* citation parsing with trailing markers; the extractive path; that a low
  score triggers the rewrite; the LLM path with a scripted fake LLM; the NLI verifier on
  supported vs unsupported claims; the long-premise regression.
- *API:* health, search (including request validation) and ask, with the retriever
  swapped for a fake so the tests need no models.

Two environment problems were found and fixed during development, and both are
documented in `docs/notes.md`. The first was an infinite recursion in `ssl`, caused by
two copies of `truststore` patching it at once (a globally installed `pip_system_certs`
and the venv's HTTP stack). The second was an encoding process that slowed to 149 s
per batch, against 6–11 s for a fresh process under the same load, and was fixed by
restarting it.
