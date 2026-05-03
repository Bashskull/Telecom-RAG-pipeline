import chromadb
from sentence_transformers import SentenceTransformer
from groq import Groq
from dotenv import load_dotenv
import os

load_dotenv()
client_ai = Groq(api_key=os.getenv("GROQ_API_KEY"))

# ── Load ChromaDB ─────────────────────────────────────────────────────────────
client = chromadb.PersistentClient(path="./chroma_db")
collection = client.get_collection("telecom_docs")

# ── Load embedding model ──────────────────────────────────────────────────────
model = SentenceTransformer("all-MiniLM-L6-v2")

# ── Retrieve relevant chunks ──────────────────────────────────────────────────
def retrieve(question, n=5):
    embedding = model.encode([question]).tolist()
    results = collection.query(query_embeddings=embedding, n_results=n)
    return results["documents"][0]

# ── Ask Gemini ────────────────────────────────────────────────────────────────
def ask(question):
    chunks = retrieve(question)

    context = ""
    for i, chunk in enumerate(chunks):
        context += f"[Source {i+1}]\n{chunk}\n\n"

    prompt = f"""You are an assistant that answers questions about Ericsson telecom documentation.
Use ONLY the sources below to answer. At the end of each sentence, cite the source number like [Source 1].
If the answer is not in the sources, say "I don't have enough information."

{context}

Question: {question}
Answer:"""

    response = client_ai.chat.completions.create(
            model="llama-3.1-8b-instant",
            messages=[{"role": "user", "content": prompt}],
            max_tokens=1024
        )
    return response.choices[0].message.content, chunks

# ── Run ───────────────────────────────────────────────────────────────────────
if __name__ == "__main__":
    questions = [
        "What is the impact of 5G on enterprise industries?",
        "What is Fixed Wireless Access and how is it growing?",
        "Which countries are leading in 5G adoption?"
    ]

    for q in questions:
        print(f"\n{'='*60}")
        print(f"Q: {q}")
        print('='*60)
        answer, chunks = ask(q)
        print(answer)
        print(f"\n[Retrieved {len(chunks)} source chunks]")