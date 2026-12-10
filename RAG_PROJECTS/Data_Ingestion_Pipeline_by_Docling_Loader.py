from pathlib import Path
from docling.chunking import HybridChunker
from docling.document_converter import DocumentConverter, PdfFormatOption
from docling.datamodel.base_models import InputFormat
from docling.datamodel.pipeline_options import PdfPipelineOptions
from langchain_docling import DoclingLoader
from langchain_docling.loader import ExportType

from docling_core.transforms.chunker.tokenizer.huggingface import HuggingFaceTokenizer
from transformers import AutoTokenizer

# from langchain_community.vectorstores.utils import filter_complex_metadata
import shutil
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_chroma import Chroma

DATA_DIR = "DOCUMENTS/"
CHROMA_DIR = "CHROMA_DB"
EMBEDDING_MODEL = "sentence-transformers/all-MiniLM-L6-v2"
SUPPORTED_FORMATS = [".pdf", ".docx", ".pptx", ".xlsx", ".csv", ".html", ".md"]


def clean_metadata(chunks):
    for ch in chunks:
        dl = ch.metadata.get("dl_meta", {})
        items = dl.get("doc_items", [])
        pages = sorted({p["page_no"] for it in items for p in it.get("prov", [])})
        labels = sorted({it.get("label", "") for it in items})

        ch.metadata = {
            "source": ch.metadata.get("source", ""),
            "from": pages[0] if pages else -1,
            "to": pages[-1] if pages else -1,
            "headings": " > ".join(dl.get("headings") or []),
            "content_types": ", ".join(labels),
        }
    return chunks


def get_embeddings(model_name=EMBEDDING_MODEL):
    return HuggingFaceEmbeddings(model_name=model_name)


def store_in_vectordb(chunks, embeddings, persist_dir=CHROMA_DIR):
    if Path(persist_dir).exists():
        shutil.rmtree(persist_dir)
    return Chroma.from_documents(
        documents=chunks, embedding=embeddings, persist_directory=persist_dir
    )


def load_and_parse_docs(folder_path):
    files = [
        str(file)
        for file in Path(folder_path).rglob("*code_enrichment_test.pdf")
        if file.suffix.lower() in SUPPORTED_FORMATS
    ]
    if not files:
        raise FileNotFoundError(f"{folder_path} has no supported file")

    pipeline_options = PdfPipelineOptions(
        do_formula_enrichment=False, do_code_enrichment=True
    )
    converter = DocumentConverter(
        format_options={
            InputFormat.PDF: PdfFormatOption(pipeline_options=pipeline_options)
        }
    )

    loader = DoclingLoader(
        file_path=files,
        export_type=ExportType.DOC_CHUNKS,
        chunker=HybridChunker(
            tokenizer=HuggingFaceTokenizer(
                tokenizer=AutoTokenizer.from_pretrained(EMBEDDING_MODEL),
                max_tokens=252,
            )
        ),
        converter=converter,
    )
    chunks = loader.load()
    print(f"{len(chunks)} no. of chunks created")
    print("-" * 100)
    return clean_metadata(chunks)


def run_ingestion_pipeline():
    filtered_chunks = load_and_parse_docs(DATA_DIR)
    print(filtered_chunks)
    embedding = get_embeddings()
    db = store_in_vectordb(filtered_chunks, embedding)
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
