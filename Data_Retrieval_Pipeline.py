from langchain_chroma import Chroma
from langchain_huggingface import HuggingFaceEmbeddings

embeddings = HuggingFaceEmbeddings(model_name="sentence-transformers/all-MiniLM-L6-V2")
db = Chroma(persist_directory="CHROMA_DB", embedding_function=embeddings)

results = db.similarity_search("what is logistic regression?", k=2)

for r in results:
    print(r.page_content)
    print("-" * 50)
