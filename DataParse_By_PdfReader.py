import pypdf
from sentence_transformers import SentenceTransformer

# Data Ingestion
reader = pypdf.PdfReader("mixed_content_test.pdf")

# Text Extraction
text = ""
for page in reader.pages:
    text += page.extract_text()

# Chunking (assuming chunk size of 500 characters)
chunks = []
chunk_size = 500
for i in range(0, len(text), chunk_size):
    chunks.append(text[i : i + chunk_size])

# Vector Embeddings (Numerical Representation)

model = SentenceTransformer("all-MiniLM-L6-V2")
embeddings = model.encode(chunks)

print(f"some glimpses of text are given below -: \n {text}")
print("TEXT LENGTH IS ", len(text))
print(len(chunks), " no. of chunks created")
print("EMBEDDED VECTORS ARE GIVEN BELOW -:")
print(embeddings)
print(embeddings.shape)

for n, i in enumerate(chunks):
    print(f"Chunk {n}")
    print(i)
