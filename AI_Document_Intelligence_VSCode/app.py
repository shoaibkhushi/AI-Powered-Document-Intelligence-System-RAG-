from dotenv import load_dotenv
import numpy as np
load_dotenv()

import streamlit as st
from rag_pipeline import build_index, answer_question

st.set_page_config(page_title="AI Document Intelligence", page_icon="📚", layout="wide")
st.title("📚 AI-Powered Document Intelligence System Developed By Muhammad Shoaib")
st.write("Upload a PDF, then ask questions about its contents.")

if "collection" not in st.session_state:
    st.session_state.collection = None
if "document_name" not in st.session_state:
    st.session_state.document_name = None

uploaded_file = st.file_uploader("Upload a PDF document", type=["pdf"])

if uploaded_file is not None:
    if st.button("Process Document", type="primary"):
        with st.spinner("Reading PDF, creating chunks and embeddings..."):
            try:
                collection, chunk_count = build_index(uploaded_file.getvalue())
                st.session_state.collection = collection
                st.session_state.document_name = uploaded_file.name
                st.success(f"Processed {uploaded_file.name} successfully. Created {chunk_count} text chunks.")
            except Exception as exc:
                st.error(f"Could not process this PDF: {exc}")

if st.session_state.collection is not None:
    st.info(f"Current document: {st.session_state.document_name}")
    question = st.text_input("Ask a question about your document")
    if st.button("Get Answer") and question.strip():
        with st.spinner("Searching the document and preparing an answer..."):
            try:
                answer, sources = answer_question(st.session_state.collection, question)
                st.subheader("Answer")
                st.write(answer)
                with st.expander("View retrieved document text"):
                    for i, source in enumerate(sources, start=1):
                        st.markdown(f"**Source chunk {i}**")
                        st.write(source)
            except Exception as exc:
                st.error(f"Could not answer the question: {exc}")

st.caption("This application uses RAG: document processing → chunks → embeddings → vector search → answer.")
