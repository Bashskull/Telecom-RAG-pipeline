from flask import Flask, request, jsonify, send_from_directory
import chromadb
from sentence_transformers import SentenceTransformer
from groq import Groq
from dotenv import load_dotenv
import os

load_dotenv()
app = Flask(__name__)

# ── Load resources ────────────────────────────────────────────────────────────
client_db = chromadb.PersistentClient(path="./chroma_db")
collection = client_db.get_collection("telecom_docs")
model = SentenceTransformer("all-MiniLM-L6-v2")
groq_client = Groq(api_key=os.getenv("GROQ_API_KEY"))

def ask(question):
    embedding = model.encode([question]).tolist()
    results = collection.query(query_embeddings=embedding, n_results=5)
    chunks = results["documents"][0]

    context = ""
    for i, chunk in enumerate(chunks):
        context += f"[Source {i+1}]\n{chunk}\n\n"

    prompt = f"""You are an assistant that answers questions about Ericsson telecom documentation.
Use ONLY the sources below. Cite inline like [Source 1].
If the answer is not in the sources, say "I don't have enough information."

{context}

Question: {question}
Answer:"""

    response = groq_client.chat.completions.create(
        model="llama-3.1-8b-instant",
        messages=[{"role": "user", "content": prompt}],
        max_tokens=1024
    )
    return response.choices[0].message.content, chunks

@app.route("/")
def index():
    return send_from_directory(".", "index.html")

@app.route("/ask", methods=["POST"])
def ask_route():
    question = request.json.get("question", "")
    answer, chunks = ask(question)
    return jsonify({"answer": answer, "sources": chunks})

if __name__ == "__main__":
    app.run(port=5000, debug=False)