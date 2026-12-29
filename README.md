# Local RAG System

An offline-capable Retrieval-Augmented Generation (RAG) document search system built with **FastAPI**, **FAISS**, **Sentence Transformers**, **Ollama**, and a **React + Vite** frontend.

## Tech Stack

- **Backend:** Python, FastAPI, Uvicorn, Pydantic Settings, SQLite (`aiosqlite`)
- **Document Processing:** PyPDF, `python-docx`, `docx2txt`, recursive `TextChunker`
- **Embeddings & Search:** Sentence Transformers (`all-MiniLM-L6-v2`), FAISS (`faiss-cpu`)
- **LLM Runtime:** Ollama (`mistral`, `phi3:mini`, or other local models)
- **Frontend:** React 19, Vite, Tailwind CSS, Axios

## Repository Layout

- `backend/` — FastAPI app (`main.py`), API routes (`health`, `documents`, `query`), middleware, processors, RAG pipeline, and config
- `frontend/` — React + Vite UI with document upload panel, chat history, and status bar
- `tests/` — Phase-based test modules (see `tests/README.md`)
- `.env.example` — Environment configuration template

## Prerequisites

- Python 3.11+
- Node.js 20+
- [Ollama](https://ollama.com) running locally with a pulled model (e.g., `ollama pull mistral`)

## Setup

### 1. Clone and configure environment

```bash
git clone https://github.com/akashjha18/-local-rag.git
cd -local-rag
cp .env.example .env
```

Key settings in `.env`:

| Variable | Default | Purpose |
| --- | --- | --- |
| `HOST` / `PORT` | `0.0.0.0` / `8000` | FastAPI bind address and port |
| `EMBEDDING_MODEL` | `all-MiniLM-L6-v2` | Sentence Transformers model |
| `CHUNK_SIZE` / `CHUNK_OVERLAP` | `512` / `50` | Recursive chunking parameters |
| `TOP_K_RESULTS` / `SIMILARITY_THRESHOLD` | `5` / `0.3` | Retrieval ranking limits |
| `OLLAMA_BASE_URL` / `OLLAMA_MODEL` | `http://localhost:11434` / `mistral` | Local LLM endpoint and model |

### 2. Backend

```bash
python -m venv .venv
source .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install -r requirements.txt
uvicorn backend.main:app --reload --host 0.0.0.0 --port 8000
```

Interactive API docs are available at `http://localhost:8000/docs` and `http://localhost:8000/redoc`, and system readiness is reported at `GET /health`.

### 3. Frontend

```bash
cd frontend
npm ci
npm run dev
```

Build and lint the frontend with:

```bash
npm run lint
npm run build
```

## Testing

```bash
pytest
```

## Notes

- Uploaded documents, SQLite databases, FAISS indexes, and `.env` are excluded via `.gitignore`.
- Do not commit API keys, private documents, or local model caches.
