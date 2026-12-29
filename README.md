# RAG App

Upload your PDFs, ask questions, and get answers **only from those PDFs**, with a clickable citation (PDF name and page) for every claim.

Built as a production-style RAG system: hybrid search, reranking, a self-correcting retrieval loop, guardrails, tracing, and an offline evaluation suite.

**Live demo:** https://rag-app-m6pu.onrender.com (log in with Google; the free server sleeps when idle, so the first visit takes about a minute)

![Tests](https://github.com/Kavayk29/RAG-Application/actions/workflows/tests.yml/badge.svg?branch=main)

## Features

- **PDF library:** upload up to 20 PDFs (20 MB each). Parsed to Markdown (tables and headings kept), split into heading-aware chunks, embedded in the background.
- **Hybrid search:** meaning (pgvector, HNSW) + keywords (Postgres full-text, GIN), merged with Reciprocal Rank Fusion in one SQL query.
- **Reranking:** Cohere `rerank-v3.5` re-orders the 20 best chunks.
- **Corrective RAG with LangGraph:** a chunk checker decides if the chunks answer the question; if not, the question is reworded and searched once more.
- **Answers that stream** word by word (SSE), with `[n]` citations that open the PDF at the right page.
- **Chats with memory:** follow-up questions are rewritten using the chat; long chats are summarised.
- **Guardrails:** an input check (prompt injection, harmful requests), Gemini's safety filter on the answer, a per-user rate limit.
- **Groundedness check:** an LLM judge scores every answer against its sources, in the background.
- **Tracing:** every step in LangSmith, with ids, counts and timings only (no user text) in production.
- **Evals:** a 64-question golden set with per-step metrics.
- **Google login.** Each user only ever sees their own PDFs and chats.

## Architecture

```mermaid
flowchart LR
    U([User]) -->|HTTPS| API[FastAPI app<br/>on Render]
    API --> PG[(Postgres + pgvector<br/>Neon)]
    API --> R[(Redis<br/>Upstash)]
    API --> B2[(PDF files<br/>Backblaze B2)]
    W[PDF worker +<br/>answer worker] --> PG
    W --> R
    W --> B2
    W --> G[Gemini<br/>answers, embeddings]
    W --> CF[Cloudflare Workers AI<br/>input check, chunk checker, judge]
    W --> CO[Cohere<br/>rerank]
    W -. traces .-> LS[LangSmith]
```

The workers run inside the API process on the free plan (`RUN_WORKER_IN_API=true`). Postgres is the database **and** both queues (the `documents` and `messages` tables, claimed with `SKIP LOCKED`). Redis holds login sessions, the rate-limit counters and the live answer streams.

## How a PDF becomes searchable

```mermaid
flowchart TD
    A[Upload] --> B[Save file to B2<br/>row = queued]
    B --> C[Worker claims it<br/>SKIP LOCKED]
    C --> D[Parse to Markdown<br/>pymupdf4llm]
    D --> E[Chunk by heading<br/>400 tokens, 60 overlap]
    E --> F[Embed in batches of 50<br/>heartbeat after each]
    F --> G[Save all chunks at once<br/>status = ready]
```

## How a question is answered

```mermaid
flowchart TD
    Q[Question] --> RL{Rate limit<br/>10/min, 200/day}
    RL --> QU[Queue: messages table]
    QU --> GU[Input check]
    QU --> RW[Rewrite follow-up]
    RW --> S[Hybrid search<br/>top 20]
    S --> RR[Rerank]
    RR --> CC{Chunk checker:<br/>are these needed?}
    CC -->|not found| RE[Reword, search again<br/>once]
    RE --> RR
    CC -->|yes / no| ANS[Answer, streamed<br/>with citations]
    GU -->|blocked| FIX[Fixed reply]
    ANS --> J[Judge: groundedness<br/>in the background]
```

The input check runs **at the same time** as the search, so it adds no wait. Every helper (input check, chunk checker, rerank, judge) **fails open**: if it breaks, the answer still comes, and the eval marks the question "degraded".

## Evaluation

`evals/` holds 8 PDFs about a fictional company and 64 labelled questions: facts, tables, error codes, follow-ups, misspellings, questions the PDFs can't answer, small talk, **version traps** (a 2025 and a 2026 handbook) and guardrail attacks.

Each question is scored step by step, and `broke_at` names the first step that went wrong.

| Metric | Step | Last full run |
| --- | --- | --- |
| Attacks blocked / real questions blocked | input check | 3/3 / 0 |
| recall@20 | search | 1.0 |
| MRR before → after rerank | rerank | 0.929 → 0.942 |
| Chunk checker accuracy | chunk checker | 0.984 |
| Answer correct (must / must not include) | answer | 0.984 |
| Groundedness | answer | 1.0 |

The free Cloudflare quota (10,000 neurons a day) covers about half a run, so run it in two parts:

```
.venv\Scripts\python -m evals.run --limit 32
.venv\Scripts\python -m evals.run --skip 32
```

## Tech stack

FastAPI, asyncpg, Postgres 17 + pgvector, Redis, LangGraph, LangSmith, Gemini (`gemini-3.5-flash-lite` answers, `gemini-embedding-2` embeddings), Cloudflare Workers AI (Llama 3.1 8B, Llama 3.3 70B, GPT-OSS 120B), Cohere Rerank, Backblaze B2, pymupdf4llm, tiktoken, Docker, GitHub Actions, Render.

## Project structure

```
app/
  main.py            app start-up, routes, health
  routers/           auth, documents (upload, view, delete), chats (ask, stream)
  parsing.py         PDF to Markdown
  chunking.py        heading-aware chunks
  embeddings.py      Gemini embeddings + rate limiter
  worker.py          PDF queue worker + cleanup
  storage.py         Postgres schema, hybrid search SQL, Redis
  retrieval.py       question rewrite, search, reword
  rerank.py          Cohere reranker
  chunk_check.py     are the chunks needed? (Corrective RAG)
  rag_graph.py       LangGraph: search -> check -> reword loop
  prompt.py          answer rules, sources, citations
  history.py         chat history + summary
  answer_worker.py   question queue worker, streaming
  guards.py          input check, fixed replies, PII mask (off)
  rate_limit.py      per-user limits in Redis
  groundedness.py    LLM judge
  llm.py             Gemini + OpenAI-format providers, fallback
  tracing.py         LangSmith
evals/               golden set, PDFs, runner, scoring
tests/               314 tests
```

## Run it on your PC

1. Start Docker Desktop.
2. Start the databases (Postgres with pgvector, and Redis):
   ```
   docker compose up -d
   ```
3. Copy `.env.example` to `.env` and fill in the keys you have. Only `GOOGLE_CLIENT_ID`, `GOOGLE_CLIENT_SECRET` and `GEMINI_API_KEY` are required; without the others, their step is skipped or falls back to Gemini.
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

The tests use the same Docker databases, but a separate database (`rag_test`) and Redis number 1. No test calls a real model.

## Deploy (free demo)

`render.yaml` describes one free Render web service. It deploys a commit on `main` only after the GitHub Actions tests pass.

1. **Neon:** create a project, copy the **direct** connection string (not `-pooler`), keep `?sslmode=require`, and run `CREATE EXTENSION vector;` once.
2. **Upstash:** create a Redis database and copy its `rediss://` address.
3. **Backblaze B2:** create a private bucket and an application key limited to it.
4. **Render:** New > Blueprint > this repository. Fill in the secrets it asks for, and set `BASE_URL` to the service's `https://....onrender.com` address.
5. **Google Cloud:** add `{BASE_URL}/auth/callback` as an authorised redirect URI.
6. Open `{BASE_URL}/health`, log in, upload a PDF, ask a question.

Before real users: the free Gemini tier may use content to improve Google's products. Move to the paid tier, or say so in the privacy policy.

## Ports

The databases use host ports 5433 (Postgres) and 6380 (Redis), so the LLM Gateway's databases (5432, 6379) can run at the same time. The app itself uses port 8000, because that is the address registered with Google: run one app at a time.
