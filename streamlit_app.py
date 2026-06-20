import streamlit as st
from rag_app import answer_query

st.set_page_config(page_title="PDF RAG Chatbot", page_icon="📚", layout="wide")

st.title("📚 Enterprise PDF RAG Chatbot")
st.caption("Ask questions over your indexed PDF corpus. Answers are grounded "
           "only in retrieved passages and cite source page numbers.")

if "history" not in st.session_state:
    st.session_state.history = []  # list of dicts: query, answer, sources, timings

with st.sidebar:
    st.subheader("Settings")
    show_timings = st.checkbox("Show latency breakdown", value=True)
    if st.button("Clear chat history"):
        st.session_state.history = []
        st.rerun()

# Render past turns
for turn in st.session_state.history:
    with st.chat_message("user"):
        st.write(turn["query"])
    with st.chat_message("assistant"):
        st.write(turn["answer"])
        if turn["sources"]:
            with st.expander("Sources"):
                for s in turn["sources"]:
                    st.write("•", s)
        if show_timings and turn.get("timings"):
            t = turn["timings"]
            st.caption(
                f"⏱ retrieval {t.get('retrieval_s', 0):.2f}s · "
                f"rerank {t.get('rerank_s', 0):.2f}s · "
                f"generation {t.get('generation_s', 0):.2f}s · "
                f"total {t.get('total_s', 0):.2f}s"
            )

query = st.chat_input("Ask a question about your documents...")

if query:
    with st.chat_message("user"):
        st.write(query)

    with st.chat_message("assistant"):
        status_box = st.empty()
        status_box.info("Retrieving relevant passages...")

        try:
            result = answer_query(query)
            status_box.empty()
        except RuntimeError as e:
            status_box.empty()
            st.error(f"Configuration error: {e}")
            st.stop()
        except Exception as e:
            status_box.empty()
            st.error(f"Something went wrong while answering: {e}")
            st.stop()

        st.write(result["answer"])

        if result["sources"]:
            with st.expander("Sources", expanded=True):
                for s in result["sources"]:
                    st.write("•", s)
        else:
            st.warning("No matching sources were found in the indexed corpus.")

        timings = result.get("timings", {})
        if show_timings and timings:
            total = timings.get("total_s", 0)
            badge = "🟢" if total <= 5 else "🟡" if total <= 8 else "🔴"
            st.caption(
                f"{badge} retrieval {timings.get('retrieval_s', 0):.2f}s · "
                f"rerank {timings.get('rerank_s', 0):.2f}s · "
                f"generation {timings.get('generation_s', 0):.2f}s · "
                f"total {total:.2f}s (target: 2-5s)"
            )

    st.session_state.history.append({
        "query": query,
        "answer": result["answer"],
        "sources": result["sources"],
        "timings": timings,
    })
