"""Minimal Streamlit UI that talks to the FastAPI backend.

    uvicorn paperscout.api:app --port 8000      # terminal 1
    streamlit run ui/app.py                      # terminal 2
"""

import os

import httpx
import streamlit as st

API = os.environ.get("PAPERSCOUT_API", "http://localhost:8000")

st.set_page_config(page_title="paperscout", layout="wide")
st.title("paperscout")
st.caption("Agentic RAG over ~200 arXiv papers on retrieval-augmented generation")

tab_ask, tab_search = st.tabs(["Ask", "Search"])

with tab_ask:
    q = st.text_input("Question", "How does reciprocal rank fusion combine retrievers?")
    if st.button("Ask") and q:
        with st.spinner("plan -> retrieve -> judge -> answer -> verify"):
            r = httpx.post(f"{API}/ask", json={"question": q}, timeout=300).json()
        st.markdown(f"### Answer\n{r['answer']}")
        st.metric("Citation precision (NLI-verified)", f"{r['citation_precision']:.2f}"
                  if r["citation_precision"] == r["citation_precision"] else "n/a")
        for c in r["checks"]:
            icon = "✅" if c["supported"] else "⚠️"
            st.write(f"{icon} {c['sentence']}  — cites {c['cited']}, P(entail)={c['entail_prob']:.2f}")
        st.markdown("### Sources")
        for c in r["contexts"]:
            with st.expander(f"[{c['n']}] {c['paper_title']} — {c['section']}"):
                st.write(c["text"])
                st.caption(f"arXiv:{c['paper_id']}  score={c['score']:.2f}")
        with st.expander("Agent trace"):
            st.json(r["trace"])

with tab_search:
    sq = st.text_input("Query", "late interaction retrieval efficiency")
    col1, col2 = st.columns(2)
    mode = col1.selectbox("Retriever", ["hybrid", "bm25", "dense"])
    use_rr = col2.checkbox("Cross-encoder rerank", True)
    if st.button("Search") and sq:
        r = httpx.post(f"{API}/search", json={"query": sq, "mode": mode, "rerank": use_rr}, timeout=120).json()
        st.caption(" · ".join(f"{k}: {v:.0f} ms" for k, v in r["timings_ms"].items()))
        for h in r["hits"]:
            st.markdown(f"**{h['paper_title']}** — {h['section']}  (score {h['score']:.2f})")
            st.write(h["text"][:600] + "…")
