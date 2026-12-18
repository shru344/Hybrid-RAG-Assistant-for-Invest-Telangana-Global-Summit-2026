import streamlit as st
from rag.pipeline import RAGPipeline

st.set_page_config(page_title="Invest Telangana RAG Assistant", page_icon="🏙️", layout="wide")
st.title("🏙️ Invest Telangana Global Summit 2026 — RAG Assistant")
st.caption("Ask questions grounded in the supplied summit report.")

@st.cache_resource
def load_pipeline():
    return RAGPipeline()

try:
    rag = load_pipeline()
    if not rag.is_ready():
        st.warning("The report has not been indexed yet.")
        if st.button("Download report and build index"):
            with st.spinner("Ingesting PDF and creating the search index..."):
                rag.ingest()
            st.success("Index created. Ask a question below.")
            st.rerun()
except Exception as e:
    st.error(f"Initialization error: {e}")
    st.stop()

question = st.chat_input("Ask about the summit, sectors, investments, sessions...")
if question:
    with st.spinner("Searching the report and preparing an answer..."):
        answer, sources = rag.ask(question)
    with st.chat_message("user"):
        st.write(question)
    with st.chat_message("assistant"):
        st.write(answer)
        with st.expander("Retrieved source chunks"):
            for i, item in enumerate(sources, 1):
                st.markdown(f"**Source {i} — page {item['page']} | hybrid score {item['score']:.4f}**")
                st.write(item["text"])
