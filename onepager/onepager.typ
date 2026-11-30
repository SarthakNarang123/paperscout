// One-pager for paperscout. Compile from the repo root:
//   ..\_tools\.venv\Scripts\python -c "import typst; typst.compile('onepager/onepager.typ', output='onepager/paperscout-onepager.pdf', root='..')"
// Every number below comes from results/ (file paths in the report).
#import "../../_templates/onepager.typ": *

#show: onepager.with(
  name: "paperscout",
  subtitle: "Agentic RAG over arXiv with Measured Retrieval Quality",
  role: "Solo project",
  focus: ("Information retrieval", "RAG & agents", "Evaluation methodology", "NLI verification", "Statistical testing"),
  tools: ("Python", "PyTorch", "sentence-transformers", "FAISS", "PyMuPDF", "FastAPI", "Streamlit", "SciPy", "pytest", "Typst"),
  repo: "https://github.com/SarthakNarang123/paperscout",
)

#columns(2, gutter: 14pt)[
  #op-section("Concept")[
    RAG demos show a fluent answer and hide the ranked list behind it. But a generator
    cannot cite a passage it was never shown, so retrieval quality caps answer quality.
    paperscout is a research assistant over a pinned corpus of 200 arXiv papers on RAG
    and retrieval. Because every paper shares the same vocabulary, the retrieval task is
    deliberately hard. I built the system and an evaluation harness that measures each
    retrieval choice with confidence intervals and paired significance tests.
  ]

  #op-section("Technical approach")[
    A section-aware PyMuPDF parser feeds three chunkers (fixed, recursive, section).
    Retrieval uses a BM25 inverted index written from scratch, MiniLM and BGE-small
    embeddings in FAISS, reciprocal rank fusion, and an MS MARCO cross-encoder reranker.
    An agent loop plans, retrieves, judges sufficiency, rewrites, and answers with [n]
    citations. An independent DeBERTa NLI model checks each citation. LLM steps use
    Claude or Ollama when present, with non-LLM fallbacks otherwise. The labeled set has
    103 questions, each tied to a verbatim evidence sentence, with relevance defined by
    trigram overlap so one label set works for every chunking. Tests: 21 pytest.
  ]

  #figure(
    {
      set text(7.2pt)
      let b(t, f: op-shade) = rect(fill: f, stroke: 0.5pt + op-accent, radius: 2pt, inset: 3.5pt, width: 100%, align(center, t))
      grid(columns: (1fr, 8pt, 1fr, 8pt, 1fr), row-gutter: 4pt, align: horizon,
        b[*arXiv API* \ 200 pinned PDFs], [→], b[*Parser* \ sections, no refs], [→], b[*Chunkers* \ fixed · rec. · section],
        [], [], [], [], [↓],
        b[*BM25* \ from scratch], [→], b(f: rgb("#dde6f5"))[*RRF* \ + cross-encoder], [←], b[*Dense* \ MiniLM · BGE + FAISS],
        [], [], [↓], [], [],
        b[*NLI verifier* \ SummaC windows], [←], b[*Agent* \ judge → rewrite → answer], [], [],
      )
    },
    caption: [System: offline ingestion and indexing (top), hybrid retrieval and reranking (middle), agent loop with citation verification (bottom).],
  )

  #op-section("Findings")[
    A from-scratch BM25 significantly beats CPU-sized dense encoders and their
    equal-weight fusions. The lead persists on questions that name no system, so it
    is not an artifact of rare tokens. The cross-encoder is the only component that
    improves the top result. Hand-labeling shows 6 of its 14 lost top-5 hits are other
    passages that also answer, so single-gold labels understate it. Reranking 20
    candidates is as good as 50 or 100, at 2.5× less cost. Negative results are reported
    too: equal-weight fusion, pseudo-relevance-feedback re-querying, and whole-chunk NLI
    premises, which supported only 14% of verbatim quotes until replaced by sentence
    windows.
  ]

  #colbreak()

  #op-section("Measured")[
    #measured(columns: (1fr, auto), align: (left, right),
      header: ("Result (103 questions, section chunks)", "Value"),
      [BM25 R\@5 (95% CI)], [0.81 [0.73, 0.87]],
      [Dense MiniLM / BGE-small R\@5], [0.41 / 0.55],
      [BM25 R\@5, questions naming no system], [0.79],
      [Cross-encoder on BM25: ΔR\@1 / ΔR\@5 (n.s.)], [+0.11 / −0.09],
      [Best MRR\@10 / nDCG\@10 (hybrid + CE)], [0.65 / 0.70],
      [Title/section headers, BM25 MRR\@10], [0.58 → 0.65 (n.s.)],
      [RRF w#sub[bm25] = 1 → 3 (BGE), R\@5], [0.71 → 0.74 (n.s.)],
      [NLI support: genuine / wrong-chunk cites], [0.91 / 0.09],
      [Latency BM25 / MiniLM / rerank 50], [1 ms / 64 ms / 12 s],
    )
  ]

  #figure(image("../results/figures/onepager_ablation.png", width: 100%),
    caption: [Ablation by configuration (103 questions, 95% bootstrap CIs).])

  #figure(image("../results/figures/p2_size_depth.png", width: 100%),
    caption: [Chunk size (BM25 peaks at 200 words) and rerank depth (20 = 50 = 100).])
]

#core-math(
  widths: (1.35fr, 0.9fr, 1.2fr, 1.05fr),
  ($ sum_(t in q) "idf"(t) (f_(t,d)(k_1 + 1)) / (f_(t,d) + k_1(1 - b + b |d|\/"avgdl")) $,
   [BM25 score, Lucene idf (`bm25.py`)]),
  ($ "RRF"(d) = sum_r w_r / (60 + "rank"_r (d)) $,
   [rank fusion of BM25 + dense (`fusion.py`)]),
  ($ "nDCG@"10 = (sum_i r_i \/ log_2(i+1)) / (sum_(i <= min(R,10)) 1 \/ log_2(i+1)) $,
   [ranking metric (`metrics.py`)]),
  ($ max_(w in "win"(n)) P("ent" | w, c) >= 0.5 $,
   [citation supported if a 2-sentence window entails the claim (`verifier.py`)]),
)
#v(-3pt)
#block(width: 100%, breakable: false)[
  #text(10.5pt, weight: "bold", fill: op-accent)[Worked example:]
  #text(8.4pt)[_"What advantage does LA-RAG have for speech recognition?"_]
  #h(1fr) #text(7.2pt, fill: op-muted)[`results/worked_example.json`]
  #v(-3pt)
  #set text(8pt)
  #let ok = text(fill: rgb("#0ca30c"), weight: "bold")[✓]
  #let no = text(fill: op-muted)[✗]
  #grid(columns: (1fr, 1fr, 0.9fr), column-gutter: 8pt,
    rect(width: 100%, inset: 4pt, radius: 2pt, stroke: 0.5pt + op-accent)[
      *BM25 top 3* \
      1 #ok RAG survey, §4 (holds the evidence) \
      2 #no Spoken-dialog RAG, §2 \
      3 #no Spoken-dialog RAG, §1
    ],
    rect(width: 100%, inset: 4pt, radius: 2pt, stroke: 0.5pt + op-accent)[
      *Dense MiniLM top 3* \
      1 #no Adaptive-RAG, Limitations \
      2 #no Meta-prompting RAG, §1.1 \
      3 #no ARAGOG, Limitations
    ],
    rect(width: 100%, inset: 4pt, radius: 2pt, fill: op-shade, stroke: 0.5pt + op-accent)[
      *NLI verdict*, evidence cited against top-1: \
      BM25: P(entail) = *0.984* → supported \
      Dense: P(entail) = *0.002* → rejected
    ],
  )
  #v(-4pt)
  #text(7.8pt)[The coined name "LA-RAG" is one rare token for BM25 but splits into common subwords for the encoder, which retrieves the look-alike _Adaptive_-RAG.]
]
#v(-2pt)
#demonstrates[building a full RAG system from first principles, and evaluating it with
the rigor of an IR paper: a pinned corpus, a validated QA set with measured biases,
bootstrap CIs, paired tests with multiple-comparison correction, hand-labeled failure
analysis, and negative results reported alongside the wins.]
