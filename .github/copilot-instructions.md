# Repository guide

## Commands

Install dependencies and run the local Django app:

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
python manage.py migrate
python manage.py runserver
```

Set `GOOGLE_API_KEY` in the root `.env` file when using the server-side Gemini key. The app also accepts Gemini or OpenAI keys through the UI and keeps those user keys in the session.

Run Django checks and tests:

```bash
python manage.py check
python manage.py test
python manage.py test chat
python manage.py test chat.tests.TestClass.test_method
```

Replace `TestClass.test_method` with the desired test class and method. `chat/tests.py` is currently a placeholder, so the repository has no established test cases yet. No lint command is configured.

Build the production container with `docker build -t simple-rag .`. The image startup command runs migrations and `collectstatic` before starting Gunicorn.

## Architecture

- `pdf_chat_project/` configures Django, environment-backed settings, database/media locations, and the root URL include. `chat/` owns the application routes, views, upload form, and `PDFDocument` model.
- The upload flow in `chat/views.py` saves a PDF and records a per-document vector-store path under `DATA_DIR/vector_stores/doc_<id>`. It calls `chat/utils.py` to load and split the PDF, embed its chunks, and persist a local FAISS index. The document status tracks processing as `PENDING`, `COMPLETED`, or `FAILED`.
- The question flow loads that document's FAISS index and builds a LangChain retrieval chain to answer from retrieved context. `chat/utils.py` selects Gemini or OpenAI embeddings/chat models based on the provided key and selected model; the server-configured Gemini key comes from Django settings, while non-admin users' Gemini and OpenAI keys come from their session.
- By default, SQLite is stored under `DATA_DIR`; `DATABASE_URL` can select another database. Uploaded media and FAISS indices are also placed under `DATA_DIR` (media under `DATA_DIR/media`). Keep those paths persistent in deployments. The Kubernetes deployment is configured for one replica; its manifest notes that SQLite is not suitable for scaling this setup to multiple writers.

## Repository-specific conventions

- Keep document processing and provider/model integration in `chat/utils.py`; views coordinate requests, persistence, status updates, and JSON/redirect responses.
- Use Django migrations for model changes. `PDFDocument.vector_store_path` is the link between a database record and its FAISS files, so changes to storage paths must keep both sides of that relationship consistent.
- Treat the Gemini key as either server configuration (`GOOGLE_API_KEY`) or a session-scoped user key; OpenAI keys are session-scoped. The views intentionally select between the server Gemini key for authenticated users and the session keys for unauthenticated users.
- Runtime data such as `.env`, SQLite databases, uploaded PDFs, and FAISS indices is local/persistent data and is excluded from Git.

## Production RAG app (`rag/`)

- `rag/` is served at `/` (chat + dashboard in `rag/templates/rag/workspace.html`); the original `chat/` app is mounted at `/legacy/`.
- Pipeline code lives in `rag/pipeline/` (one module per stage); views only validate input and call `pipeline.service.answer_question` or `pipeline.ingest.ingest_upload`.
- Corpus: SQuAD v1.1 via `manage.py rag_download_squad`, indexed with `rag_ingest_squad`; offline metrics via `rag_eval`. Runtime data (`datasets/`, `qdrant/`, `models/`) lives under `DATA_DIR` and is git-ignored.
- Vector store: Qdrant, one collection per embedding model (`RagSettings.collection_for`). Without `QDRANT_URL` it runs embedded, and only one process may open it, so do not run ingestion/eval commands while the dev server is running.
- LLM: Groq free tier (`GROQ_API_KEY`). Keep per-request token use small; free limits are per model and per minute.
- Tests: `python manage.py test rag chat`. Metric functions in `rag/pipeline/metrics.py` are pure and must stay covered by tests.
