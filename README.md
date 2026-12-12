# 📄 AI-Powered PDF Document Q&A & Summarizer (RAG Pipeline)

An end-to-end **Retrieval-Augmented Generation (RAG)** web application built with **Streamlit**, **LlamaParse (LlamaCloud v2)**, **LangChain**, **ChromaDB**, and **Google Gemini**. Users can upload complex PDF documents containing text, tables, and charts, and ask context-aware questions with exact page-level citations.

---

## 🚀 Key Features

* **Layout-Aware Document Parsing (`LlamaCloud v2`):** Uses `tier="agentic"` paired with `cost_optimizer` to intelligently route plain-text pages to lightweight parsing while applying multimodal AI extraction only on pages containing complex tables, charts, or images.
* **Two-Stage Semantic Chunking:**
  1. **Markdown Header Splitting (`H1`, `H2`, `H3`):** Preserves document hierarchy and prepends section headings (`Section : H1 > H2 > H3`) to each chunk for higher retrieval precision.
  2. **Recursive Character Splitting (`chunk_size=3000`, `chunk_overlap=500`):** Splits large sections into overlapping chunks so contextual continuity is never lost.
* **Smart Caching & Deduplication (`MD5` Hashing):** Computes a unique MD5 hash for each uploaded PDF to prevent redundant re-parsing and duplicate vector embeddings when the same file is uploaded again.
* **Rate-Limit-Safe Batch Ingestion:** Processes embeddings in controlled batches (`batch_size=45` with `35s` intervals) using `models/gemini-embedding-2` to stay safely within Gemini API Free Tier RPM limits.
* **Grounded Answer Generation & Source Verification:** Uses `gemini-2.5-flash` strictly grounded on retrieved chunks to eliminate hallucinations, complete with an expandable **"View Source Chunks Used"** panel showing exact page numbers.

---

## 🏗️ System Architecture

```text
PDF Upload (Streamlit UI)
       │
       ▼
MD5 File Hash Check ──► [If Already Indexed] ──► Load Existing ChromaDB Collection
       │
       ▼ [If New Document]
LlamaParse v2 API (Agentic Tier + Cost Optimizer) ──► Structured Markdown Pages
       │
       ▼
Two-Stage Chunking (MarkdownHeaderTextSplitter + RecursiveCharacterTextSplitter)
       │
       ▼
Metadata Cleaning & Heading Context Enrichment
       │
       ▼
Batch Vector Embedding (models/gemini-embedding-2) ──► ChromaDB Vector Store
       │
       ▼
User Query ──► Similarity Search (Top-K Chunks) ──► Gemini 2.5 Flash ──► Grounded Answer + Page Citations
```

---

## 🛠️ Tech Stack

* **Frontend & Deployment:** Streamlit / Streamlit Community Cloud
* **Document Parsing:** LlamaCloud SDK v2 (`llama-cloud`)
* **Orchestration & Splitting:** LangChain (`langchain-text-splitters`, `langchain-chroma`, `langchain-google-genai`)
* **Embedding Model:** Google `models/gemini-embedding-2`
* **LLM:** Google `gemini-2.5-flash` (`google-genai`)
* **Vector Database:** ChromaDB (local persistent storage)
* **Package Management:** `uv` (`pyproject.toml` & `uv.lock`)

---

## 📂 Project Structure

```text
├── main.py                                     # Streamlit UI, query handling, and Gemini answer generation
├── Data_Ingestion_Pipeline_by_Docling_Loader.py # LlamaParse v2 ingestion, two-stage chunking, and ChromaDB storage
├── pyproject.toml                              # Project dependencies
├── uv.lock                                     # Locked dependency versions for reproducible builds
├── .gitignore                                  # Excludes .env, .venv, and local CHROMA_DB
└── README.md                                   # Project documentation
```

---

## ⚙️ Local Setup & Installation

### 1. Clone the Repository
```bash
git clone <your-github-repo-url>
cd <your-repo-folder>
```

### 2. Install Dependencies (using `uv`)
```bash
uv sync
```
*(Alternatively, using `pip`: `pip install streamlit llama-cloud langchain-text-splitters langchain-chroma langchain-google-genai google-genai python-dotenv`)*

### 3. Configure Environment Variables
Create a `.env` file in the root directory and add your API keys:
```env
LLAMA_CLOUD_API_KEY="llx-your-llamacloud-api-key"
GEMINI_API_KEY="AIza-your-gemini-api-key"
```

### 4. Run the Application
```bash
uv run streamlit run main.py
```

---

## ☁️ Streamlit Community Cloud Deployment

1. Push the repository (including `pyproject.toml` and `uv.lock`) to GitHub.
2. Connect the repository on [Streamlit Community Cloud](https://streamlit.io) and select `main.py` as the entry point.
3. Add your API keys under **Advanced Settings → Secrets** in TOML format:
   ```toml
   LLAMA_CLOUD_API_KEY = "llx-your-llamacloud-api-key"
   GEMINI_API_KEY = "AIza-your-gemini-api-key"
   ```
4. Click **Deploy**.

---

## 💡 Engineering Highlights

* **Zero Heavy Local Compute:** Offloads OCR, table parsing, and embedding generation to cloud APIs, allowing smooth deployment on lightweight CPU instances without GPU overhead.
* **Hallucination Guardrails:** Prompt engineering enforces strict adherence to retrieved PDF context, politely declining to answer when information is absent from the document.
