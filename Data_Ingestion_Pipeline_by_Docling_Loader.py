from pathlib import Path
from docling.chunking import HybridChunker
from docling.document_converter import DocumentConverter, PdfFormatOption
from docling.datamodel.base_models import InputFormat
from docling.datamodel.pipeline_options import PdfPipelineOptions
from langchain_docling import DoclingLoader
from langchain_docling.loader import ExportType
import streamlit as st
from docling_core.transforms.chunker.tokenizer.huggingface import HuggingFaceTokenizer
from transformers import AutoTokenizer
import torch
from docling.datamodel.accelerator_options import AcceleratorDevice, AcceleratorOptions

# from langchain_community.vectorstores.utils import filter_complex_metadata
import shutil
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_chroma import Chroma

# DATA_DIR = "DOCUMENTS/"
CHROMA_DIR = "CHROMA_DB"
EMBEDDING_MODEL = "sentence-transformers/all-MiniLM-L6-v2"
SUPPORTED_FORMATS = [".pdf", ".docx", ".pptx", ".xlsx", ".csv", ".html", ".md"]


def clean_metadata(chunks):
    for ch in chunks:
        dl = ch.metadata.get("dl_meta", {})
        items = dl.get("doc_items", [])
        pages = sorted({p["page_no"] for it in items for p in it.get("prov", [])})
        labels = sorted({it.get("label", "") for it in items})
        headings_str = " > ".join(dl.get("headings") or [])

        if headings_str and not ch.page_content.startswith(headings_str):
            ch.page_content = f"Section :{headings_str}\n{ch.page_content}"

        ch.metadata = {
            "source": ch.metadata.get("source", ""),
            "from": pages[0] if pages else -1,
            "to": pages[-1] if pages else -1,
            "headings": headings_str,
            "content_types": ", ".join(labels),
        }
    return chunks


@st.cache_resource
def get_embeddings(model_name=EMBEDDING_MODEL):
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"loading Embeddings on {device.upper()}")
    return HuggingFaceEmbeddings(model_name=model_name, model_kwargs={"device": device})


def store_in_vectordb(
    chunks, embeddings, collection_name="langchain", persist_dir=CHROMA_DIR
):
    return Chroma.from_documents(
        documents=chunks,
        embedding=embeddings,
        persist_directory=persist_dir,
        collection_name=collection_name,
    )


@st.cache_resource
def get_docling_models(model_name=EMBEDDING_MODEL):
    has_gpu = torch.cuda.is_available()
    device = AcceleratorDevice.CUDA if has_gpu else AcceleratorDevice.CPU
    print(f"loading Docling Converter on {device}")
    pipeline_options = PdfPipelineOptions(
        do_formula_enrichment=has_gpu,
        do_code_enrichment=has_gpu,
        accelerator_options=AcceleratorOptions(num_threads=4, device=device),
    )
    converter = DocumentConverter(
        format_options={
            InputFormat.PDF: PdfFormatOption(pipeline_options=pipeline_options)
        }
    )
    chunker = HybridChunker(
        tokenizer=HuggingFaceTokenizer(
            tokenizer=AutoTokenizer.from_pretrained(model_name),
            max_tokens=252,
        )
    )
    return converter, chunker


def load_and_parse_docs(input_path):
    path_obj = Path(input_path)
    if path_obj.is_file():
        if path_obj.suffix.lower() == ".pdf":
            file = [str(path_obj)]
        else:
            print("upload only pdf files!!")
            raise ValueError(f"uploaded file is not supported !!")
    else:
        print("kindly ensure to upload file, not folder or other stuff")
        raise ValueError(f"Give input file path only!!")

    """if not file:
        raise FileNotFoundError(f"{input_path} has no supported file")"""

    converter, chunker = get_docling_models()

    loader = DoclingLoader(
        file_path=file,
        export_type=ExportType.DOC_CHUNKS,
        chunker=chunker,
        converter=converter,
    )
    chunks = loader.load()
    print(f"{len(chunks)} no. of chunks created")
    print("-" * 100)
    return clean_metadata(chunks)


def run_ingestion_pipeline(input_file_path=None, collection_name="langchain"):
    embedding = get_embeddings()

    existing_db = Chroma(
        embedding_function=embedding,
        persist_directory=CHROMA_DIR,
        collection_name=collection_name,
    )
    if existing_db._collection.count() > 0:
        print(
            f"Collection '{collection_name}' Already exists,so Avoid making its Chunk !! "
        )
        return existing_db

    filtered_chunks = load_and_parse_docs(input_file_path)
    db = store_in_vectordb(filtered_chunks, embedding, collection_name=collection_name)
    return db


if __name__ == "__main__":
    db = run_ingestion_pipeline()
    print("Total Stored Embedding Vectors :", db._collection.count())
    """for r in db.similarity_search("what git branch does? ", k=3):
        print(r.metadata)  # it is the metadata for respective chunks
        print(r.page_content)  # page_content is the actual chunk
        print("-" * 100)
"""

"""  IT IS THE MAIN DATA INGESTION PIPELINE (built using langchain + docling) 
along with a basic Retrieval Check to see 
whether the relevent chunks or vectors are getting extracted or not for respective user query

"""
