import os
from pathlib import Path
import time

# import torch
import streamlit as st
from dotenv import load_dotenv

from llama_cloud import LlamaCloud

# LlamaParse and its releted packages were depricated thus using LlamaCloud
from langchain_text_splitters import (
    MarkdownHeaderTextSplitter,
    RecursiveCharacterTextSplitter,
)

# from langchain_huggingface import HuggingFaceEmbeddings
from langchain_chroma import Chroma
from langchain_google_genai import GoogleGenerativeAIEmbeddings


load_dotenv()

CHROMA_DIR = "CHROMA_DB"
# EMBEDDING_MODEL = "sentence-transformers/all-MiniLM-L6-v2"

"""@st.cache_resource, which is a decorator that loads and save objects 
(like database instances, heavy AI Models, APIClients etc) into memory
 to avoid recreate or loading them for every user interaction  to improve Response Time of System
"""


@st.cache_resource
def get_llama_client():
    api_key = os.environ.get("LLAMA_CLOUD_API_KEY")
    if not api_key:
        raise ValueError(
            "LLAMA_CLOUD_API_KEY environment variable missing ! check .env file again."
        )
    return LlamaCloud(api_key=api_key)


@st.cache_resource
def get_embeddings():
    return GoogleGenerativeAIEmbeddings(
        model="models/gemini-embedding-2", google_api_key=os.environ["GEMINI_API_KEY"]
    )


def store_in_vectordb(
    chunks, embeddings, collection_name="langchain", persist_dir=CHROMA_DIR
):
    """return Chroma.from_documents(
        documents=chunks,
        embedding=embeddings,
        persist_directory=persist_dir,
        collection_name=collection_name,
    )"""
    db = Chroma(
        embedding_function=embeddings,
        persist_directory=persist_dir,
        collection_name=collection_name,
    )

    batch_size = 45
    """We are trying to stay under gemini's embedding model's free RPM limit 
    thus giving 45 chunks at a time
    to make their vectors into chromadb"""
    for i in range(0, len(chunks), batch_size):
        batch = chunks[i : i + batch_size]
        db.add_documents(batch)
        if i + batch_size < len(chunks):
            print(
                f"Batch {i // batch_size + 1} embedded. Waiting 35s for rate limit..."
            )
            time.sleep(35)  # Waiting for 35 seconds before sending next batch of chunks

    return db


def clean_and_enrich_chunks(chunks, source_path):
    """
    Cleans metadata for ChromaDB Compatibility
    and Adds Section Headings to each of the Chunk's text to improve Retrieval Accuracy.
    """
    for ch in chunks:
        h1 = ch.metadata.get("H1", "")
        h2 = ch.metadata.get("H2", "")
        h3 = ch.metadata.get("H3", "")
        headings_list = [h for h in (h1, h2, h3) if h]
        headings_str = " > ".join(headings_list)

        # Adding Heading context to the top of page_content of each chunk
        if headings_str and not ch.page_content.startswith(f"Section :{headings_str}"):
            ch.page_content = f"Section :{headings_str}\n{ch.page_content}"

        page_no = ch.metadata.get("from", -1)
        ch.metadata = {
            "source": str(source_path),
            "from": page_no,
            "to": page_no,
            "headings": headings_str,
        }
    return chunks


def load_and_parse_docs(input_path):
    if not input_path:
        raise ValueError(
            "Input File Path is None or Empty!! Please Give Proper Input File Path."
        )

    path_obj = Path(input_path)

    if not path_obj.is_file():
        print("Kindly ensure to upload a valid file, not a folder or missing path.")
        raise ValueError(
            f"File Not Found or else You might have given folder path: {input_path}"
        )

    if path_obj.suffix.lower() != ".pdf":
        print("Upload only PDF files!!")
        raise ValueError(f"Unsupported file format: {path_obj.suffix}")

    client = get_llama_client()

    # 1. Upload the input file on LlamaCloud (Path object must be pass over here)
    print(f"Uploading '{path_obj.name}' to LlamaCloud...")
    uploaded_file = client.files.create(file=path_obj, purpose="parse")

    # 2. Use v2 API to parse the file (Used Cost Optimizer to avoid using AI models unnecessary on normal pages consisting plain text)
    # Cost optimizer ensures use AI models only on those pages containing images, tables, pictures etc. -: MAKE IT COMPUTATIONALLY EFFICIENT
    print("Parsing document with LlamaParse v2 (Agentic + Cost Optimizer)...")
    result = client.parsing.parse(
        file_id=uploaded_file.id,
        tier="agentic",
        version="latest",
        expand=["markdown"],
        processing_options={"cost_optimizer": {"enable": True}},
    )

    if not result.markdown or not result.markdown.pages:
        # To Check if there are no markdown content found in uploaded pdf i.e an empty file was uploaded
        raise RuntimeError(
            f"No markdown content was found in uploaded pdf!!!: {path_obj.name}"
        )

    pages = result.markdown.pages
    print(f"Total {len(pages)} pages parsed.")
    print("-" * 100)

    # 3. Two-Stage Chunking (Markdown Headers -> Recursive Character)
    headers_to_split_on = [("#", "H1"), ("##", "H2"), ("###", "H3")]
    md_splitter = MarkdownHeaderTextSplitter(headers_to_split_on=headers_to_split_on)
    text_splitter = RecursiveCharacterTextSplitter(chunk_size=3000, chunk_overlap=500)
    # overlapping of chunk is 500 characters and length of each chunk is 3000 in terms of no. of characters

    raw_chunks = []
    for page_num, page in enumerate(pages, start=1):
        # start traversing on each page of pdf

        # Skip Empty pages to avoid making chunks for them
        if not page.markdown or not page.markdown.strip():
            continue  # continue means move to next page of the pdf

        md_splits = md_splitter.split_text(page.markdown)
        # this md_splits contains the list of markdown contents of each page

        for split in md_splits:
            # this loop ensures we are traversing on each markdown content of each page of pdf
            split.metadata["from"] = page_num
            # we are adding metadata to each of the markdown content of each page

        raw_chunks.extend(text_splitter.split_documents(md_splits))
        # this raw_chunks contains the pure complete text of markdown content for each page (current page at a time)

    print(f"{len(raw_chunks)} no. of chunks created")
    print("-" * 100)

    if not raw_chunks:
        raise ValueError("Could'nt extract content from uploaded pdfs.")

    return clean_and_enrich_chunks(raw_chunks, path_obj)


def run_ingestion_pipeline(input_file_path=None, collection_name="langchain"):
    embedding = get_embeddings()

    existing_db = Chroma(
        embedding_function=embedding,
        persist_directory=CHROMA_DIR,
        collection_name=collection_name,
    )
    if existing_db._collection.count() > 0:
        print(
            f"Collection '{collection_name}' already exists, so avoiding re-chunking!"
        )
        return existing_db

    filtered_chunks = load_and_parse_docs(input_file_path)
    db = store_in_vectordb(filtered_chunks, embedding, collection_name=collection_name)
    return db


if __name__ == "__main__":
    sample_pdf = "DOCUMENTS/code_enrichment_test.pdf"
    db = run_ingestion_pipeline(
        input_file_path=sample_pdf, collection_name="test_collection"
    )
    print("Total Stored Embedding Vectors:", db._collection.count())
