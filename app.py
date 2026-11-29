"""Web frontend for the Hybrid RAG pipeline (Streamlit).

Run:  streamlit run app.py
"""

import pandas as pd
import streamlit as st

import config
from evaluate import K, METHOD_NAMES, load_questions, run_evaluation
from rag.pipeline import HybridRAG

st.set_page_config(page_title="Hybrid RAG + Re-ranking", page_icon="🔎", layout="wide")


@st.cache_resource(show_spinner="Loading models and index...")
def get_rag():
    # Cached so models are loaded once, not on every interaction
    return HybridRAG()


def stage_table(rag, items, n):
    """Turn [(chunk_id, score), ...] into a DataFrame for display."""
    return pd.DataFrame(
        [
            {
                "Rank": rank,
                "Score": round(score, 4),
                "Source": rag.by_id[cid].source,
                "Chunk": cid,
                "Text": rag.by_id[cid].text[:160] + "...",
            }
            for rank, (cid, score) in enumerate(items[:n], start=1)
        ]
    )


rag = get_rag()

# ---------------- Sidebar: documents and settings ----------------
with st.sidebar:
    st.header("📂 Documents")
    docs = sorted(p.name for p in config.DATA_DIR.glob("*") if p.suffix.lower() in {".txt", ".md", ".pdf"})
    st.caption(f"{len(docs)} files · {len(rag.chunks)} chunks")
    for d in docs:
        st.markdown(f"- {d}")

    uploads = st.file_uploader(
        "Add documents", type=["pdf", "txt", "md"], accept_multiple_files=True
    )
    if st.button("Save & rebuild index", disabled=not uploads, width="stretch"):
        for f in uploads:
            (config.DATA_DIR / f.name).write_bytes(f.getbuffer())
        with st.spinner("Rebuilding index..."):
            HybridRAG(use_llm=False, rebuild=True)
        get_rag.clear()
        st.rerun()

    st.divider()
    st.header("⚙️ Settings")
    st.markdown(
        f"""
- **LLM:** {config.LLM_PROVIDER} · `{config.GROQ_MODEL if config.LLM_PROVIDER == "groq" else config.CLAUDE_MODEL}`
- **Chunk size:** {config.CHUNK_SIZE} (overlap {config.CHUNK_OVERLAP})
- **BM25 / Vector top-k:** {config.BM25_TOP_K} / {config.VECTOR_TOP_K}
- **RRF k:** {config.RRF_K}
- **Chunks sent to LLM:** {config.FINAL_TOP_K}
"""
    )

# ---------------- Main area ----------------
st.title("🔎 Hybrid RAG + Re-ranking")
st.caption("BM25 + Vector search → Reciprocal Rank Fusion → Cross-encoder re-ranking → LLM")

tab_ask, tab_eval = st.tabs(["💬 Ask", "📊 Evaluation"])

with tab_ask:
    with st.form("ask_form"):
        question = st.text_input("Your question", placeholder="e.g. What does error E-5003 mean?")
        submitted = st.form_submit_button("Ask", type="primary")

    if submitted and question.strip():
        with st.spinner("Retrieving and generating answer..."):
            answer, chunks, debug = rag.ask(question.strip(), return_debug=True)
        st.session_state["last"] = (question.strip(), answer, chunks, debug)

    if "last" in st.session_state:
        q, answer, chunks, debug = st.session_state["last"]

        st.subheader("Answer")
        st.markdown(answer)

        st.subheader("Sources")
        rerank_scores = dict(debug["reranked"])
        for i, c in enumerate(chunks, start=1):
            with st.expander(f"[{i}] {c.source} · chunk {c.id} · re-rank score {rerank_scores[c.id]:.2f}"):
                st.write(c.text)

        st.subheader("Pipeline steps")
        st.caption("How each stage ranked the chunks for this question.")
        s1, s2, s3, s4 = st.tabs(["1 · BM25", "2 · Vector", "3 · RRF fused", "4 · Re-ranked"])
        with s1:
            st.dataframe(stage_table(rag, debug["bm25"], 10), hide_index=True, width="stretch")
        with s2:
            st.dataframe(stage_table(rag, debug["vector"], 10), hide_index=True, width="stretch")
        with s3:
            st.dataframe(stage_table(rag, debug["fused"], 10), hide_index=True, width="stretch")
        with s4:
            st.dataframe(stage_table(rag, debug["reranked"], config.FINAL_TOP_K),
                         hide_index=True, width="stretch")

with tab_eval:
    st.markdown(
        f"Compares three retrieval methods on the questions in `eval_questions.json`. "
        f"A chunk is relevant if it contains the question's keyword. "
        f"**Hit@{K}**: relevant chunk found in the top {K}. "
        f"**MRR**: average of 1 / rank of the first relevant chunk."
    )
    if st.button("Run evaluation", type="primary"):
        with st.spinner("Running all questions through the three methods..."):
            st.session_state["eval"] = run_evaluation(rag, load_questions())

    if "eval" in st.session_state:
        rows, summary = st.session_state["eval"]
        summary_df = pd.DataFrame(
            [{"Method": m, f"Hit@{K}": round(s["hit"], 3), "MRR": round(s["mrr"], 3)} for m, s in summary.items()]
        )
        c1, c2 = st.columns([1, 1])
        with c1:
            st.dataframe(summary_df, hide_index=True, width="stretch")
        with c2:
            st.bar_chart(summary_df.set_index("Method")["MRR"], horizontal=True)

        st.markdown(f"**Rank of the first relevant chunk per question** (empty = not in top {K})")
        st.dataframe(
            pd.DataFrame(rows).rename(columns={"question": "Question"}),
            hide_index=True, width="stretch",
            column_config={m: st.column_config.NumberColumn(m, format="%d") for m in METHOD_NAMES},
        )
