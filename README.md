# RAG App

Upload PDFs, ask questions, get answers only from those PDFs, with the PDF name and page for every claim.

Status: **Phase 1 (skeleton).** Google login, logout, delete account, and the page layout. Upload and chat come in the next phases.

## Run it on your PC

1. Start Docker Desktop.
2. Start the databases (Postgres with pgvector, and Redis):
   ```
   docker compose up -d
   ```
3. Copy `.env.example` to `.env` and fill in `GOOGLE_CLIENT_ID` and `GOOGLE_CLIENT_SECRET`.
4. Install the packages (once):
   ```
   python -m venv .venv
   .venv\Scripts\python -m pip install -r requirements-dev.txt
   ```
5. Start the app and open http://localhost:8000
   ```
   .venv\Scripts\python -m uvicorn app.main:app --reload
   ```

## Tests

```
.venv\Scripts\python -m pytest -v
```

The tests use the same Docker databases, but a separate database (`rag_test`) and Redis number 1.

## Ports

The databases use host ports 5433 (Postgres) and 6380 (Redis), so the LLM Gateway's databases (5432, 6379) can run at the same time. The app itself uses port 8000, because that is the address registered with Google: run one app at a time.
