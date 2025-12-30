import chromadb
from sentence_transformers import SentenceTransformer

# Load vector DB
client = chromadb.PersistentClient(path="data/chroma")
collection = client.get_collection("documents")

# Load embedding model
embedder = SentenceTransformer("all-MiniLM-L6-v2")


def retrieve_relevant_chunks(query, n_results=3):
    query_embedding = embedder.encode(query).tolist()

    results = collection.query(
        query_embeddings=[query_embedding],
        n_results=n_results,
        include=["documents"]
    )

    return results["documents"][0]


def build_prompt(query, chunks):
    context = "\n\n".join(chunks)

    # Hard cap context to avoid timeouts
    context = context[:1200]

    prompt = f"""
You are a helpful assistant. Use ONLY the information in the context below to answer the question.

Context:
{context}

Question:
{query}

Answer:
"""
    return prompt


import requests
import json

def call_llama(prompt):
    try:
        response = requests.post(
            "http://localhost:11434/api/generate",
            json={
                "model": "llama3",
                "prompt": prompt,
                "stream": False
            }
        )
        data = response.json()
        return data.get("response", "")
    except Exception as e:
        return f"Error calling Llama: {e}"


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





def answer_question(query):
    print("Retrieving chunks...")
    chunks = retrieve_relevant_chunks(query)
    print("Chunks retrieved:", len(chunks))

    print("Building prompt...")
    prompt = build_prompt(query, chunks)
    print("Prompt built. Sending to Llama...")
    print("Prompt length:", len(prompt))
    response = call_llama(prompt)
    print("Llama responded.")
    return response





if __name__ == "__main__":
    print("Asking question...")
    response = answer_question("“What were the key drivers of front store sales")
    print("\nResponse from Llama:")
    print(response)
