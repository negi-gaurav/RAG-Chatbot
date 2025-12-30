from pypdf import PdfReader

def extract_text_from_pdf(pdf_path):
    reader = PdfReader(pdf_path)
    text = ""
    for page in reader.pages:
        text += page.extract_text() + "\n"
    return text

def chunk_text(text, chunk_size=150, overlap=20):
    words = text.split()
    chunks = []
    start = 0

    while start < len(words):
        end = start + chunk_size
        chunk = " ".join(words[start:end])
        chunks.append(chunk)
        start += chunk_size - overlap

    return chunks

from sentence_transformers import SentenceTransformer
import chromadb

def store_embeddings(chunks):
    client = chromadb.PersistentClient(path="data/chroma")
    collection = client.get_or_create_collection("documents")

    model = SentenceTransformer("all-MiniLM-L6-v2")

    for i, chunk in enumerate(chunks):
        embedding = model.encode(chunk).tolist()
        collection.add(
            ids=[f"chunk_{i}"],
            embeddings=[embedding],
            documents=[chunk]
        )
import os

def ingest_documents():
    docs_folder = "data/documents"

    for filename in os.listdir(docs_folder):
        if filename.endswith(".pdf"):
            path = os.path.join(docs_folder, filename)
            print(f"Processing {filename}...")

            text = extract_text_from_pdf(path)
            chunks = chunk_text(text)
            store_embeddings(chunks)

    print("Ingestion complete!")

if __name__ == "__main__":
    ingest_documents()
