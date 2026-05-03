import pdfplumber
import chromadb
from sentence_transformers import SentenceTransformer
import os

# ── 1. Extract text ───────────────────────────────────────────────────────────
def extract_text(pdf_path):
    text = ""
    with pdfplumber.open(pdf_path) as pdf:
        for page in pdf.pages:
            page_text = page.extract_text()
            if page_text:
                text += page_text + "\n"
    return text

# ── 2. Chunk text ─────────────────────────────────────────────────────────────
def chunk_text(text, chunk_size=500, overlap=50):
    chunks = []
    start = 0
    while start < len(text):
        end = start + chunk_size
        chunk = text[start:end]
        if chunk.strip():
            chunks.append(chunk)
        start += chunk_size - overlap
    return chunks

# ── 3. Embed and store in ChromaDB ────────────────────────────────────────────
def store_in_chromadb(chunks):
    print("Loading embedding model...")
    model = SentenceTransformer("all-MiniLM-L6-v2")

    print("Embedding chunks... (this takes 1-2 mins first time)")
    embeddings = model.encode(chunks, show_progress_bar=True)

    print("Storing in ChromaDB...")
    client = chromadb.PersistentClient(path="./chroma_db")

    # Delete collection if it exists (so re-runs don't duplicate)
    try:
        client.delete_collection("telecom_docs")
    except:
        pass

    collection = client.create_collection("telecom_docs")

    collection.add(
        documents=chunks,
        embeddings=embeddings.tolist(),
        ids=[f"chunk_{i}" for i in range(len(chunks))]
    )

    print(f"Stored {collection.count()} chunks in ChromaDB.")
    return collection

# ── 4. Test retrieval ─────────────────────────────────────────────────────────
def test_query(collection, question):
    model = SentenceTransformer("all-MiniLM-L6-v2")
    question_embedding = model.encode([question]).tolist()

    results = collection.query(
        query_embeddings=question_embedding,
        n_results=3
    )

    print(f"\n Query: {question}")
    print("─" * 60)
    for i, doc in enumerate(results["documents"][0]):
        print(f"\n[Chunk {i+1}]\n{doc[:300]}...")

# ── 5. Run ────────────────────────────────────────────────────────────────────
if __name__ == "__main__":
    raw_text = extract_text("ericsson.pdf")
    chunks = chunk_text(raw_text)
    print(f"{len(chunks)} chunks ready.")

    collection = store_in_chromadb(chunks)

    # Test with a real question
    test_query(collection, "What is the impact of 5G on enterprise industries?")