import os
from pathlib import Path

from dotenv import load_dotenv
from langchain_text_splitters import (
    MarkdownHeaderTextSplitter,
    RecursiveCharacterTextSplitter,
)
from llama_cloud import LlamaCloud

load_dotenv()


def load_and_parse_docs(input_path):
    files = [file for file in Path(input_path).rglob("*data science practical 1.pdf")]
    file = files[0]
    client = LlamaCloud(api_key=os.environ["LLAMA_CLOUD_API_KEY"])

    # 2. File upload karein
    uploaded_file = client.files.create(file=file, purpose="parse")

    result = client.parsing.parse(
        file_id=uploaded_file.id,
        tier="agentic",
        version="latest",
        expand=["markdown", "metadata"],
        processing_options={
            "cost_optimizer": {
                "enable": True
            }  # Simple pages par heavy AI nahi chalayega
        },
    )
    pages = result.markdown.pages
    x = result.metadata.pages
    print("metadata is :\n", x)
    print(f"Total {len(pages)} pages parsed.")
    print(pages)
    print("-" * 100)
    headers_to_split_on = [("#", "H1"), ("##", "H2"), ("###", "H3")]
    md_splitter = MarkdownHeaderTextSplitter(headers_to_split_on=headers_to_split_on)
    text_splitter = RecursiveCharacterTextSplitter(chunk_size=1000, chunk_overlap=150)

    raw_chunks = []
    for page_num, doc in enumerate(pages, start=1):
        md_splits = md_splitter.split_text(doc.markdown)
        print("md_splits contains :\n")
        print(md_splits)
        print("-" * 100)
        for split in md_splits:
            print("split contains :\n", split)
            split.metadata["from"] = page_num
            split.metadata["source"] = str(file)
            print("-" * 100)
        raw_chunks.extend(text_splitter.split_documents(md_splits))

    print(f"{len(raw_chunks)} no. of chunks created")
    print("-" * 100)
    print("chunks are -:\n", raw_chunks)


load_and_parse_docs("DOCUMENTS/")
