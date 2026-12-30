# Contributing to Local RAG System

Thank you for contributing. Follow the workflow and verification steps below.

## Development Workflow

1. Branch from `main` using a descriptive prefix (`feat/`, `fix/`, `sec/`, `test/`, `docs/`, `ci/`, `build/`).
2. Keep pull requests focused on one cohesive improvement.
3. Never commit `.env` files, uploaded documents, SQLite databases, FAISS indexes, or model caches.

## Local Checks

### Backend

```bash
python -m compileall -q backend tests
python -m unittest tests/test_file_utils.py tests/test_query_processor.py -v
```

### Frontend

```bash
cd frontend
npm install --no-audit --no-fund
npm run lint
npm run build
```

## Docker Compose

```bash
docker compose up --build
```
