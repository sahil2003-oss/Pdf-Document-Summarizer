import streamlit as st
import tempfile
import os
import re
from google import genai
from dotenv import load_dotenv
import hashlib

load_dotenv()


@st.cache_resource
def get_genai_client():
    return genai.Client()


st.set_page_config(layout="centered", page_title="My First RAG Based App")
st.title("PDF Document Summarizer")
uploaded_file = st.file_uploader("Choose a PDF file", type=["pdf"])


def generate_answer(query, relevent_docs):
    context = "\n\n---\n\n".join(
        [
            f"[Page {doc.metadata.get('from', 'N/A')}]: {doc.page_content}"
            for doc in relevent_docs
        ]
    )
    prompt = f"""You are a helpful AI assistant. Answer the user's question accurately using ONLY the provided context below. 
    "Do not Hallucinate facts on your own. Use your Generalization Capability to Properly Respond User Based on 
    the Context Provided to you.
    If the provided context does not contain enough information to answer the question, 
    do not repeat a fixed template phrase.Instead, naturally and politely explain in your own words 
    that the uploaded document does not have sufficient context or relevant details to answer that specific question.
    Do not make up or assume facts outside the context.
    Context:
    {context}

    User Question: {query}
    Answer:"""
    client = (
        get_genai_client()
    )  # this function is wrapped in our @st.cache_resource() decorator
    response = client.models.generate_content(
        model="gemini-2.5-flash",  # this is Gemini's LLM model for response generation
        contents=prompt,
    )
    return response.text


if uploaded_file is not None:
    file_hash = hashlib.md5(uploaded_file.getvalue()).hexdigest()
    if st.session_state.get("processed_hash") != file_hash:
        with st.spinner("processing pdf..."):
            from data_ingestion_by_llama_cloud import run_ingestion_pipeline

            with tempfile.NamedTemporaryFile(delete=False, suffix=".pdf") as temp_file:
                temp_file.write(uploaded_file.getvalue())
                temp_file_path = temp_file.name

            # File ke bytes se ek unique 32-character fingerprint banayein

            clean_name = (
                f"doc_{file_hash}"  # Example: "doc_9f86d081884c7d659a2feaa0c55ad015"
            )

            st.session_state.db = run_ingestion_pipeline(temp_file_path, clean_name)
            st.session_state.processed_hash = file_hash
            os.remove(temp_file_path)

        st.success("PDF processsed successfully!")

query = st.text_area("Ask your query below.")

if st.button("Submit"):
    if "db" not in st.session_state:
        st.warning("kindly upload pdf file first")
    elif not query.strip():
        st.warning("ask your query or question!!")
    else:
        relevent_docs = st.session_state.db.similarity_search(query, k=6)
        with st.spinner("Generating Answer"):
            answer = generate_answer(query, relevent_docs)

        st.subheader("Answer:")
        st.write(answer)
        with st.expander("View Source Chunks Used"):
            for i, doc in enumerate(relevent_docs, 1):
                st.markdown(f"**Chunk {i} (Page {doc.metadata.get('from', 'N/A')}):**")
                st.write(doc.page_content)
                st.divider()
