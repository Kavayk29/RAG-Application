"""The tests use the real Postgres and Redis from docker-compose.yml, but a separate database.
Google is not called, and PDF files go to an in-memory store, never to the real B2 bucket."""

import os

LOCAL_POSTGRES = "postgresql://rag:rag_local@localhost:5433"
TEST_DATABASE = os.environ.get("TEST_DATABASE", "rag_test")
# Set before the app is imported, so a test can never touch the databases named in .env.
os.environ.update(
    DATABASE_URL=f"{LOCAL_POSTGRES}/{TEST_DATABASE}",
    REDIS_URL=os.environ.get("TEST_REDIS_URL", "redis://localhost:6380/1"),
    GOOGLE_CLIENT_ID="",
    GOOGLE_CLIENT_SECRET="",
    S3_BUCKET="",  # so the app never builds the real B2 store, even if .env has the settings
    RUN_WORKER_IN_API="false",  # tests run the worker's steps themselves, one at a time
    GEMINI_API_KEY="",  # tests never call Gemini: they use FakeEmbedder and FakeTextModel
    GROQ_API_KEY="",  # Groq is never called: llm.use_groq() swaps in a fake where a test needs it
    CLOUDFLARE_API_TOKEN="",  # nor Cloudflare
    GROUNDEDNESS_CHECK="false",  # test_groundedness.py turns it on
    INPUT_CHECK="false",  # test_guards.py turns it on; otherwise it would take FakeTextModel's replies
)

import secrets  # noqa: E402
import time  # noqa: E402

import asyncpg  # noqa: E402
import httpx2  # noqa: E402
import pytest_asyncio  # noqa: E402

from app import embeddings, files, llm, rerank, storage  # noqa: E402
from app.auth import SESSION_COOKIE, hash_secret  # noqa: E402
from app.config import get_settings  # noqa: E402
from app.main import app  # noqa: E402
from app.models import Session  # noqa: E402


@pytest_asyncio.fixture
async def db():
    """An empty database and an empty Redis for each test."""
    admin = await asyncpg.connect(f"{LOCAL_POSTGRES}/rag")
    if not await admin.fetchval("SELECT 1 FROM pg_database WHERE datname = $1", TEST_DATABASE):
        await admin.execute(f'CREATE DATABASE "{TEST_DATABASE}"')
    await admin.close()
    await storage.connect()
    await storage.postgres().execute("TRUNCATE users RESTART IDENTITY CASCADE")
    await storage.cache().flushdb()
    files.use(files.MemoryStore())
    embeddings.use(embeddings.FakeEmbedder())
    llm.use(llm.FakeTextModel())
    llm.use_groq(None)  # off: chunk checker and judge calls go to the fallback (the fake above)
    llm.use_provider("cf", None)
    rerank.use(None)  # off by default: tests see the search's own order; test_rerank.py turns it on
    yield storage.postgres()
    files.use(None)
    embeddings.use(None)
    llm.use(None)
    await storage.disconnect()


@pytest_asyncio.fixture
async def user(db):
    return await storage.find_or_create_google_user("google-sub-1", "tester@example.com", "Tester")


async def log_in(user) -> str:
    """What the Google callback does, without Google: store a session and return the cookie value."""
    session_id = secrets.token_urlsafe(32)
    session = Session(user=user, created_at=time.time())
    await storage.save_session(hash_secret(session_id), session, get_settings().session_idle_seconds)
    return session_id


def client_with(session_id: str | None = None) -> httpx2.AsyncClient:
    cookies = {SESSION_COOKIE: session_id} if session_id else None
    return httpx2.AsyncClient(transport=httpx2.ASGITransport(app=app), base_url="http://test", cookies=cookies)
