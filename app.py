# app.py
import streamlit as st
import os
import uuid
from pathlib import Path
from indexer import PDFIndexer
from llm import generate_answer_from_context

UPLOAD_DIR = "uploads"
os.makedirs(UPLOAD_DIR, exist_ok=True)

st.set_page_config(page_title="PDF Q&A (RAG)", layout="wide")
st.title("📄 PDF Q&A Bot with RAG + Gemini")

indexer = PDFIndexer()

uploaded_file = st.file_uploader("Upload a PDF", type=["pdf"])

if uploaded_file:
    file_path = os.path.join(UPLOAD_DIR, f"{uuid.uuid4().hex}_{uploaded_file.name}")
    with open(file_path, "wb") as f:
        f.write(uploaded_file.getbuffer())
    st.success(f"Uploaded: {uploaded_file.name}")

    if st.button("Build Index"):
        with st.spinner("Building FAISS index..."):
            n_chunks = indexer.build_index(file_path)
            st.success(f"Index built with {n_chunks} chunks.")

st.markdown("---")
st.header("Ask a Question")
query = st.text_input("Enter your question:")
top_k = st.slider("Retrieve top_k chunks", 1, 8, 4)

if st.button("Get Answer") and query:
    try:
        results = indexer.query(query, top_k=top_k)
    except Exception:
        st.error("⚠️ No index found. Upload a PDF and build index first.")
        st.stop()

    st.subheader("Retrieved Context")
    for r in results:
        st.markdown(f"**Chunk {r['index']} (score: {r['score']:.4f})**")
        st.write(r['text'][:500] + ("..." if len(r['text']) > 500 else ""))

    contexts = [r["text"] for r in results]
    with st.spinner("Generating answer with Gemini..."):
        answer = generate_answer_from_context(query, contexts)
    st.markdown("### ✅ Final Answer")
    st.write(answer)
