cat > README.md << 'EOF'
# Telecom Document Intelligence — RAG Pipeline

An end-to-end Retrieval-Augmented Generation pipeline for querying Ericsson 5G whitepapers using natural language.

## Architecture
PDF → pdfplumber → text chunks → sentence-transformers embeddings → ChromaDB → Groq LLM → Flask UI

## Stack
- **PDF Parsing**: pdfplumber
- **Embeddings**: sentence-transformers (all-MiniLM-L6-v2)
- **Vector Store**: ChromaDB
- **LLM**: Groq (Llama 3.1)
- **UI**: Flask + HTML

## Setup
```bash
pip install -r requirements.txt
# Add GROQ_API_KEY to .env
python3 ingest.py   # Run once to index PDFs
python3 app_flask.py  # Start the web UI
```

## Features
- Semantic search over 100+ pages of telecom documentation
- Sub-second chunk retrieval
- Inline source citations in every answer
- Expandable source chunk viewer
EOF