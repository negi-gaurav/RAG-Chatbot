from fastapi import FastAPI
from pydantic import BaseModel
import chromadb
from sentence_transformers import SentenceTransformer
import requests

# -----------------------------
# Load Vector DB + Embeddings
# -----------------------------
client = chromadb.PersistentClient(path="data/chroma")
collection = client.get_collection("documents")
embedder = SentenceTransformer("all-MiniLM-L6-v2")

# -----------------------------
# RAG Functions
# -----------------------------
def retrieve_relevant_chunks(query, n_results=1):
    query_embedding = embedder.encode(query).tolist()
    results = collection.query(
        query_embeddings=[query_embedding],
        n_results=n_results,
        include=["documents"]
    )
    return results["documents"][0]

def build_prompt(query, chunks):
    context = "\n\n".join(chunks)
    context = context[:1200]  # safety cap

    return f"""
You are a helpful assistant. Use ONLY the information in the context below to answer the question.

Context:
{context}

Question:
{query}

Answer:
"""

def call_llama(prompt):
    response = requests.post(
        "http://localhost:11434/api/generate",
        json={"model": "llama3", "prompt": prompt, "stream": False}
    )
    return response.json().get("response", "")

def answer_question(query):
    chunks = retrieve_relevant_chunks(query)
    prompt = build_prompt(query, chunks)
    return call_llama(prompt)

# -----------------------------
# FastAPI App
# -----------------------------
app = FastAPI()

class Question(BaseModel):
    question: str

@app.post("/ask")
def ask_question(payload: Question):
    answer = answer_question(payload.question)
    return {"answer": answer}

from fastapi.responses import StreamingResponse
import requests

def stream_llama(prompt):
    response = requests.post(
        "http://localhost:11434/api/generate",
        json={"model": "llama3", "prompt": prompt, "stream": True},
        stream=True
    )

    for line in response.iter_lines():
        if line:
            data = line.decode("utf-8")
            yield data

@app.post("/ask_stream")
def ask_stream(payload: Question):
    chunks = retrieve_relevant_chunks(payload.question)
    prompt = build_prompt(payload.question, chunks)

    return StreamingResponse(
        stream_llama(prompt),
        media_type="text/plain"
    )

from fastapi.staticfiles import StaticFiles

app.mount("/", StaticFiles(directory="static", html=True), name="static")
