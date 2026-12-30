# Security Policy

## Reporting a Vulnerability

Please report security issues privately through GitHub Security Advisories or directly to the repository owner before public disclosure.

## Security Practices

- All document processing, embeddings, vector storage, and LLM queries are designed to run locally via Sentence Transformers, FAISS, and Ollama.
- Filename sanitization and extension validation protect document storage paths (`backend/utils/file_utils.py`).
- Keep frontend dependencies up to date using compatible upgrades (`npm audit fix` without `--force`) and weekly Dependabot updates.
- Never commit `.env` files, private documents, or local vector-store artifacts.
