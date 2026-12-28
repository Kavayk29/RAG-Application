"""All database access.

Postgres is the permanent record: users, documents (facts about each PDF), chunks with their vectors,
and chats with their messages. The PDF files themselves are in object storage (see files.py).
Redis holds short-lived data: login sessions now; live answers later.
"""

import json
import logging
from typing import TYPE_CHECKING

import asyncpg
import numpy as np
from pgvector.asyncpg import register_vector
import redis.asyncio as redis
from redis.asyncio.retry import Retry
from redis.backoff import ConstantBackoff

from langsmith import traceable

from app.config import get_settings
from app import tracing
from app.files import document_key
from app.models import Chat, Citation, Document, Message, Session, User

if TYPE_CHECKING:  # only for type hints: chunking imports parsing, which loads the PDF libraries
    from app.chunking import Chunk

settings = get_settings()
logger = logging.getLogger(__name__)

# Created once at startup by connect(), closed at shutdown by disconnect().
_redis: redis.Redis | None = None
_live_redis: redis.Redis | None = None  # for long blocking reads (live answers): no 5-second read timeout
_pg_pool: asyncpg.Pool | None = None

# Give up quickly instead of making a request hang when Redis is not reachable.
REDIS_LIMITS = {"socket_connect_timeout": 2, "socket_timeout": 5, "retry": Retry(ConstantBackoff(0.1), 1)}

CREATE_TABLES_SQL = """
-- pgvector: adds the "vector" column type and nearest-neighbour search to Postgres.
-- An extension is turned on once per database, so the test database and Neon each run this too.
CREATE EXTENSION IF NOT EXISTS vector;

CREATE TABLE IF NOT EXISTS users (
    id         SERIAL PRIMARY KEY,
    name       TEXT        NOT NULL,
    email      TEXT,
    google_sub TEXT        NOT NULL UNIQUE,  -- Google's id for this person; never changes
    created_at TIMESTAMPTZ NOT NULL DEFAULT now()
);
-- Every later table points at users with ON DELETE CASCADE, so deleting a user deletes all their data.

-- One row per uploaded PDF. The file itself is in object storage (Backblaze B2) at storage_key;
-- this row holds everything about it: whose it is, where it is, and how far processing has got.
CREATE TABLE IF NOT EXISTS documents (
    id           SERIAL PRIMARY KEY,
    user_id      INTEGER     NOT NULL REFERENCES users(id) ON DELETE CASCADE,
    filename     TEXT        NOT NULL,  -- the name the user uploaded, shown in the sidebar
    size_bytes   INTEGER     NOT NULL,
    sha256       TEXT        NOT NULL,  -- hash of the bytes: the same file uploaded twice has the same hash
    storage_key  TEXT,                  -- users/<user_id>/<id>.pdf; set once the id exists, just after insert
    status       TEXT        NOT NULL DEFAULT 'uploading'
                 CHECK (status IN ('uploading', 'queued', 'processing', 'ready', 'failed')),
    error        TEXT,                  -- why it failed, in words the user can act on
    pages        INTEGER,               -- filled in by the worker
    attempts     INTEGER     NOT NULL DEFAULT 0,  -- worker tries so far; it gives up after 3
    created_at   TIMESTAMPTZ NOT NULL DEFAULT now(),
    last_used_at TIMESTAMPTZ NOT NULL DEFAULT now(),  -- updated when a chat searches it; drives the 30-day cleanup
    -- A user can't have the same file twice. This index also makes "this user's PDFs" lookups and counts fast,
    -- because user_id is its first column, so no separate index on user_id is needed.
    UNIQUE (user_id, sha256)
);
-- The worker asks "which PDF has waited longest?" over and over. This index holds only waiting rows,
-- so it stays tiny however many PDFs are ready.
CREATE INDEX IF NOT EXISTS documents_waiting ON documents (created_at) WHERE status = 'queued';

-- Columns added after the table first existed. CREATE TABLE IF NOT EXISTS skips a table that is already there,
-- so new columns are added here, each only if missing. (A small, hand-written migration.)
-- available_at: a PDF that failed for a passing reason (storage briefly down) waits until then before its next try.
ALTER TABLE documents ADD COLUMN IF NOT EXISTS available_at TIMESTAMPTZ NOT NULL DEFAULT now();
-- scanned_pages: page numbers that are scans (an image, no text) and could not be read without OCR.
ALTER TABLE documents ADD COLUMN IF NOT EXISTS scanned_pages INTEGER[] NOT NULL DEFAULT '{}';
-- parser_version: which parser read this PDF, so we know which ones to parse again after an improvement.
ALTER TABLE documents ADD COLUMN IF NOT EXISTS parser_version TEXT;
-- chunk_count: how many chunks the worker cut this PDF into, shown in the sidebar.
ALTER TABLE documents ADD COLUMN IF NOT EXISTS chunk_count INTEGER;

-- The pieces of each PDF that search will look through. Phase 4 adds an embedding column to this table,
-- so a chunk's text, pages and vector live in one row and one query can search them and filter by user.
CREATE TABLE IF NOT EXISTS chunks (
    id           BIGSERIAL PRIMARY KEY,
    document_id  INTEGER NOT NULL REFERENCES documents(id) ON DELETE CASCADE,  -- PDF deleted: its chunks go too
    user_id      INTEGER NOT NULL REFERENCES users(id) ON DELETE CASCADE,  -- search only ever looks at one user's chunks
    position     INTEGER NOT NULL,  -- 1, 2, 3... in reading order
    page_start   INTEGER NOT NULL,  -- the pages it covers, for citations
    page_end     INTEGER NOT NULL,
    heading_path TEXT    NOT NULL DEFAULT '',  -- "Acme Report > 3 Refunds"
    text         TEXT    NOT NULL,  -- heading path + Markdown body: what is searched and sent to Gemini
    token_count  INTEGER NOT NULL,  -- for fitting chunks into the prompt's token budget
    CHECK (page_start <= page_end),
    -- One chunk per position in a PDF. Its index also serves "all chunks of this PDF, in order".
    UNIQUE (document_id, position)
);
-- Phase 4: each chunk's meaning as 768 numbers (gemini-embedding-2), saved in the same row as its text.
ALTER TABLE chunks ADD COLUMN IF NOT EXISTS embedding vector(768);
-- Which model made the vector: vectors from different models can't be compared, so a model change
-- shows exactly which chunks need embedding again.
ALTER TABLE chunks ADD COLUMN IF NOT EXISTS embedding_model TEXT;
-- HNSW: a graph over the vectors, so "nearest chunks to this question" takes milliseconds instead of
-- comparing the question with every chunk. vector_cosine_ops: distance is measured by angle (cosine).
CREATE INDEX IF NOT EXISTS chunks_embedding ON chunks USING hnsw (embedding vector_cosine_ops);
-- Search always filters by user; this index lets Postgres find one user's chunks fast.
CREATE INDEX IF NOT EXISTS chunks_user ON chunks (user_id);
-- Phase 6: keyword search. Each chunk's words as root forms ("Refunds" -> 'refund'), with positions.
-- GENERATED ... STORED: Postgres fills it in from text on every insert, and for the chunks already saved.
ALTER TABLE chunks ADD COLUMN IF NOT EXISTS search_words tsvector
    GENERATED ALWAYS AS (to_tsvector('english', text)) STORED;
-- GIN = an inverted index: each word -> the chunks that contain it, like the index at the back of a book.
CREATE INDEX IF NOT EXISTS chunks_search_words ON chunks USING gin (search_words);
-- processing_started_at: when the worker took it, so a PDF left "processing" by a crashed worker can be found.
ALTER TABLE documents ADD COLUMN IF NOT EXISTS processing_started_at TIMESTAMPTZ;

-- Phase 5: conversations. One chat has many messages (one-to-many), so they are two tables:
-- the sidebar reads only the small chats table, and a new message is one small INSERT.
CREATE TABLE IF NOT EXISTS chats (
    id         SERIAL PRIMARY KEY,
    user_id    INTEGER     NOT NULL REFERENCES users(id) ON DELETE CASCADE,
    title      TEXT        NOT NULL DEFAULT 'New chat',  -- set from the first question
    created_at TIMESTAMPTZ NOT NULL DEFAULT now(),
    updated_at TIMESTAMPTZ NOT NULL DEFAULT now()  -- last message; sorts the sidebar and drives the 30-day cleanup
);
-- "This user's chats, most recent first" reads straight from this index, already in order.
CREATE INDEX IF NOT EXISTS chats_user ON chats (user_id, updated_at DESC);

CREATE TABLE IF NOT EXISTS messages (
    id         BIGSERIAL PRIMARY KEY,
    chat_id    INTEGER     NOT NULL REFERENCES chats(id) ON DELETE CASCADE,  -- chat deleted: its messages go too
    role       TEXT        NOT NULL CHECK (role IN ('user', 'assistant')),  -- who wrote it: the person or Gemini
    content    TEXT        NOT NULL,
    -- Answers only: where each [n] came from. A copy of filename and pages, not just chunk ids,
    -- so an old answer still shows its sources after the PDF is deleted.
    citations  JSONB       NOT NULL DEFAULT '[]',
    status     TEXT        NOT NULL DEFAULT 'done',
    created_at TIMESTAMPTZ NOT NULL DEFAULT now()
);
-- Phase 5 part 4: the messages table is also the queue of questions (see answers.py).
--   question: waiting -> processing -> done, or failed (it then pauses its chat until retried or removed)
--   answer:   saved once, complete, as done
ALTER TABLE messages DROP CONSTRAINT IF EXISTS messages_status_check;
ALTER TABLE messages ADD CONSTRAINT messages_status_check CHECK (status IN ('waiting', 'processing', 'done', 'failed'));
ALTER TABLE messages
    ADD COLUMN IF NOT EXISTS reply_to     BIGINT REFERENCES messages(id) ON DELETE CASCADE,  -- answers: their question
    ADD COLUMN IF NOT EXISTS error        TEXT,  -- failed questions: why, in words the user can act on
    ADD COLUMN IF NOT EXISTS attempts     INTEGER NOT NULL DEFAULT 0,  -- tries so far; failed after max_attempts
    ADD COLUMN IF NOT EXISTS available_at TIMESTAMPTZ NOT NULL DEFAULT now(),  -- a retry waits until then
    ADD COLUMN IF NOT EXISTS claim_token  TEXT,  -- which claim holds it: a worker that lost it can't save
    ADD COLUMN IF NOT EXISTS lease_until  TIMESTAMPTZ;  -- the claim ends then unless renewed (worker died)
-- One answer per question, and one question being answered at a time per chat.
CREATE UNIQUE INDEX IF NOT EXISTS messages_one_reply ON messages (reply_to);
CREATE UNIQUE INDEX IF NOT EXISTS messages_one_processing ON messages (chat_id) WHERE status = 'processing';
-- History summary (history.py): old turns folded into a running summary for Gemini.
-- summarized_until: the last folded turn (a question's id); later turns are sent word for word.
ALTER TABLE chats
    ADD COLUMN IF NOT EXISTS summary          TEXT   NOT NULL DEFAULT '',
    ADD COLUMN IF NOT EXISTS summarized_until BIGINT NOT NULL DEFAULT 0;
-- The queue: only unfinished rows, so it stays tiny however long the chats get.
CREATE INDEX IF NOT EXISTS messages_unfinished ON messages (chat_id, id) WHERE status <> 'done';
-- Opening a chat reads its messages from this index.
CREATE INDEX IF NOT EXISTS messages_chat ON messages (chat_id, id);
-- Phase 9 part 2: groundedness checks (groundedness.py). One row per checked answer, for the developer.
-- score = supported claims / claims. unsupported: the claims the sources don't back (user text: deleted
-- with the chat, through the answer).
CREATE TABLE IF NOT EXISTS answer_checks (
    answer_id   BIGINT      PRIMARY KEY REFERENCES messages(id) ON DELETE CASCADE,
    score       REAL        NOT NULL,
    claims      INTEGER     NOT NULL,
    supported   INTEGER     NOT NULL,
    unsupported JSONB       NOT NULL DEFAULT '[]',
    judge_model TEXT        NOT NULL,
    created_at  TIMESTAMPTZ NOT NULL DEFAULT now()
);
"""


# ---------- connect / disconnect ----------

async def connect() -> None:
    """Open the Redis client and the Postgres connection pool, and make sure the tables exist."""
    global _redis, _live_redis, _pg_pool
    _redis = redis.from_url(settings.redis_url, decode_responses=True, **REDIS_LIMITS)
    await _redis.ping()  # fail fast if Redis is not reachable
    # A page waiting for the next words blocks for up to 15 s, longer than _redis's read timeout allows.
    _live_redis = redis.from_url(settings.redis_url, decode_responses=True, socket_connect_timeout=2, socket_timeout=None)
    # Tables first, on a plain connection: the pool's connections need the vector type to exist already.
    setup = await asyncpg.connect(settings.database_url)
    try:
        async with setup.transaction():
            # Several servers may start together, so only one of them at a time sets up the tables.
            await setup.execute("SELECT pg_advisory_xact_lock(7231)")
            await setup.execute(CREATE_TABLES_SQL)
    finally:
        await setup.close()
    # init: every connection learns to send and receive vectors as Python number arrays.
    _pg_pool = await asyncpg.create_pool(settings.database_url, min_size=1, max_size=10, init=register_vector)


async def disconnect() -> None:
    if _redis is not None:
        await _redis.aclose()
    if _live_redis is not None:
        await _live_redis.aclose()
    if _pg_pool is not None:
        await _pg_pool.close()


def postgres() -> asyncpg.Pool:
    return _pg_pool


def cache() -> redis.Redis:
    return _redis


def live_cache() -> redis.Redis:
    return _live_redis


# ---------- Users: Postgres ----------

async def find_or_create_google_user(google_sub: str, email: str | None, name: str) -> User:
    """Return the user with this Google id. A first login adds them; later logins refresh name and email."""
    row = await _pg_pool.fetchrow(
        """
        INSERT INTO users (google_sub, email, name) VALUES ($1, $2, $3)
        ON CONFLICT (google_sub) DO UPDATE SET email = EXCLUDED.email, name = EXCLUDED.name
        RETURNING id, name
        """,
        google_sub, email, name,
    )
    return User(**row)


async def delete_user(user_id: int) -> bool:
    """Delete the user row. ON DELETE CASCADE removes everything that belongs to them.

    Files outside Postgres (PDFs in B2) must be deleted by the caller first:
    their keys are in rows that this delete removes.
    """
    result = await _pg_pool.execute("DELETE FROM users WHERE id = $1", user_id)
    return result != "DELETE 0"


# ---------- Documents: Postgres ----------

DOCUMENT_COLUMNS = "id, filename, size_bytes, status, pages, scanned_pages, chunk_count, error, created_at"


class TooManyDocuments(Exception):
    """The user already has the most PDFs allowed."""


async def add_document(user_id: int, filename: str, size_bytes: int, sha256: str, max_documents: int) -> tuple[Document, str | None]:
    """Add a document row in status "uploading", unless the user already has this exact file.

    Returns (document, storage_key). storage_key is None when the file was already there (a duplicate):
    then nothing was added and the existing document comes back.

    The count check and the insert run in one transaction, under a lock held per user: two uploads at the same
    moment from the same user wait for each other, so neither can slip past the limit.
    """
    async with _pg_pool.acquire() as conn, conn.transaction():
        # Lock id = the user id. Only this user's uploads wait; other users' uploads go ahead.
        await conn.execute("SELECT pg_advisory_xact_lock(1, $1)", user_id)
        existing = await conn.fetchrow(
            f"SELECT {DOCUMENT_COLUMNS} FROM documents WHERE user_id = $1 AND sha256 = $2", user_id, sha256
        )
        if existing:
            return Document(**existing), None
        if await conn.fetchval("SELECT count(*) FROM documents WHERE user_id = $1", user_id) >= max_documents:
            raise TooManyDocuments
        doc_id = await conn.fetchval(
            "INSERT INTO documents (user_id, filename, size_bytes, sha256) VALUES ($1, $2, $3, $4) RETURNING id",
            user_id, filename, size_bytes, sha256,
        )
        # The key needs the id, so it is set right after the insert, inside the same transaction.
        storage_key = document_key(user_id, doc_id)
        row = await conn.fetchrow(
            f"UPDATE documents SET storage_key = $2 WHERE id = $1 RETURNING {DOCUMENT_COLUMNS}", doc_id, storage_key
        )
        return Document(**row), storage_key


async def mark_document_queued(document_id: int) -> Document:
    """The file is safely in object storage: hand the document to the worker."""
    row = await _pg_pool.fetchrow(
        f"UPDATE documents SET status = 'queued' WHERE id = $1 RETURNING {DOCUMENT_COLUMNS}", document_id
    )
    return Document(**row)


async def remove_document_row(document_id: int) -> None:
    """Undo add_document, when the file could not be stored."""
    await _pg_pool.execute("DELETE FROM documents WHERE id = $1", document_id)


async def list_documents(user_id: int) -> list[Document]:
    """The user's PDFs, newest first. Reads only this user's rows (the unique index starts with user_id)."""
    rows = await _pg_pool.fetch(
        f"SELECT {DOCUMENT_COLUMNS} FROM documents WHERE user_id = $1 ORDER BY created_at DESC, id DESC", user_id
    )
    return [Document(**row) for row in rows]


async def document_file(user_id: int, document_id: int) -> tuple[str, str] | None:
    """(storage_key, filename) of one of this user's PDFs, or None (not theirs, missing, or not stored yet)."""
    row = await _pg_pool.fetchrow(
        "SELECT storage_key, filename FROM documents WHERE id = $1 AND user_id = $2 AND storage_key IS NOT NULL "
        "AND status <> 'uploading'",
        document_id, user_id,
    )
    return (row["storage_key"], row["filename"]) if row else None


async def document_storage_key(user_id: int, document_id: int) -> str | None:
    """Where this user's document is stored. None if it doesn't exist or belongs to someone else."""
    return await _pg_pool.fetchval(
        "SELECT storage_key FROM documents WHERE id = $1 AND user_id = $2", document_id, user_id
    )


async def delete_document(user_id: int, document_id: int) -> bool:
    """Delete the row (its chunks go with it, by cascade, from Phase 3). False if it wasn't this user's."""
    result = await _pg_pool.execute("DELETE FROM documents WHERE id = $1 AND user_id = $2", document_id, user_id)
    return result != "DELETE 0"


# ---------- Documents: the worker's side ----------
# The queue is the documents table itself: status = 'queued' means "waiting for the worker".


async def claim_document() -> asyncpg.Record | None:
    """Take the PDF that has waited longest and mark it processing. None if nothing is waiting.

    FOR UPDATE SKIP LOCKED: if another worker is taking a row at this same moment, skip that row instead of
    waiting for it. So several workers never take the same PDF, and never block each other.
    """
    return await _pg_pool.fetchrow(
        """
        UPDATE documents SET status = 'processing', attempts = attempts + 1, processing_started_at = now()
        WHERE id = (
            SELECT id FROM documents
            WHERE status = 'queued' AND available_at <= now()
            ORDER BY created_at
            FOR UPDATE SKIP LOCKED
            LIMIT 1
        )
        RETURNING id, user_id, storage_key, attempts
        """
    )


CHUNK_COLUMNS = [
    "document_id", "user_id", "position", "page_start", "page_end", "heading_path", "text", "token_count",
    "embedding", "embedding_model",
]


async def finish_document(
    document_id: int,
    pages: int,
    scanned_pages: list[int],
    parser_version: str,
    chunks: list["Chunk"],
    embeddings: list[list[float]],
    embedding_model: str,
) -> bool:
    """Save a processed PDF: replace its chunks (text and vector together) and mark it ready, in one transaction.

    All or nothing: a crash half-way leaves the old state, never half the chunks. Old chunks are deleted first,
    so processing the same PDF again (a retry, a parser upgrade) never makes duplicates.
    Returns False if the PDF was deleted (or taken away) meanwhile: then nothing is saved.
    """
    async with _pg_pool.acquire() as conn, conn.transaction():
        # Lock the row, so a delete can't land between our checks and our writes.
        user_id = await conn.fetchval(
            "SELECT user_id FROM documents WHERE id = $1 AND status = 'processing' FOR UPDATE", document_id
        )
        if user_id is None:
            return False
        await conn.execute("DELETE FROM chunks WHERE document_id = $1", document_id)
        # COPY: one bulk write, much faster than one INSERT per chunk.
        await conn.copy_records_to_table(
            "chunks",
            columns=CHUNK_COLUMNS,
            records=[
                (
                    document_id, user_id, c.position, c.page_start, c.page_end, c.heading_path, c.text,
                    c.token_count, np.asarray(vector, dtype=np.float32), embedding_model,
                )
                for c, vector in zip(chunks, embeddings, strict=True)
            ],
        )
        await conn.execute(
            """
            UPDATE documents SET status = 'ready', pages = $2, scanned_pages = $3, parser_version = $4,
                                 chunk_count = $5, error = NULL
            WHERE id = $1
            """,
            document_id, pages, scanned_pages, parser_version, len(chunks),
        )
    return True


async def touch_document(document_id: int) -> None:
    """Heartbeat: "still working on it". A big PDF can take minutes to embed on the free tier; without this,
    lost-job recovery would think the worker had crashed and hand the PDF to another worker."""
    await _pg_pool.execute(
        "UPDATE documents SET processing_started_at = now() WHERE id = $1 AND status = 'processing'", document_id
    )


@traceable(name="hybrid_search", run_type="retriever")
async def search_chunks(
    user_id: int, query_vector: list[float], query_text: str, embedding_model: str, limit: int = 20, rrf_k: int = 60
) -> list[dict]:
    """Hybrid search over this user's ready PDFs: meaning AND exact words, merged with RRF. Best first.

    1. Vector search: the `limit` chunks closest in meaning (pgvector HNSW, cosine).
    2. Keyword search: the `limit` chunks sharing the most words with the question (GIN index, ts_rank).
       The question's words are joined with OR, so a chunk needs only some of them.
    3. Reciprocal Rank Fusion: each list gives a chunk 1 / (rrf_k + its position in that list); a chunk in
       both lists gets both. Positions, not scores, because cosine and ts_rank are on different scales.

    Each row also has: similarity (cosine, for every row), vector_rank and keyword_rank (None if not in that
    list), and rrf (the merged score, used for the order).

    hnsw.iterative_scan: the index finds nearest chunks across ALL users, then the user filter runs. Without
    this, a user with few chunks could get back fewer results than asked for; with it, the index keeps
    looking until it has enough of this user's chunks (pgvector 0.8+).
    """
    async with _pg_pool.acquire() as conn, conn.transaction():
        await conn.execute("SET LOCAL hnsw.iterative_scan = relaxed_order")
        rows = await conn.fetch(
            """
            WITH nearest AS (
                SELECT c.id, c.embedding <=> $2 AS distance
                FROM chunks c JOIN documents d ON d.id = c.document_id
                WHERE c.user_id = $1 AND c.embedding_model = $3 AND d.status = 'ready'
                ORDER BY c.embedding <=> $2
                LIMIT $5
            ),
            by_meaning AS (
                SELECT id, row_number() OVER (ORDER BY distance) AS rank FROM nearest
            ),
            question AS (
                -- 'how many days for a refund' -> 'mani' & 'day' & 'refund' -> OR instead of AND
                SELECT replace(plainto_tsquery('english', $4)::text, '&', '|')::tsquery AS words
            ),
            by_words AS (
                SELECT c.id, row_number() OVER (ORDER BY ts_rank(c.search_words, q.words) DESC, c.id) AS rank
                FROM chunks c JOIN documents d ON d.id = c.document_id, question q
                WHERE c.user_id = $1 AND c.embedding_model = $3 AND d.status = 'ready' AND c.search_words @@ q.words
                ORDER BY ts_rank(c.search_words, q.words) DESC, c.id
                LIMIT $5
            ),
            fused AS (
                SELECT COALESCE(m.id, w.id) AS id, m.rank AS vector_rank, w.rank AS keyword_rank,
                       COALESCE(1.0 / ($6 + m.rank), 0) + COALESCE(1.0 / ($6 + w.rank), 0) AS rrf
                FROM by_meaning m FULL OUTER JOIN by_words w ON w.id = m.id
            )
            SELECT c.id, c.document_id, d.filename, c.position, c.page_start, c.page_end, c.heading_path,
                   c.text, c.token_count, 1 - (c.embedding <=> $2) AS similarity,
                   f.vector_rank, f.keyword_rank, f.rrf::float8 AS rrf
            FROM fused f JOIN chunks c ON c.id = f.id JOIN documents d ON d.id = c.document_id
            ORDER BY f.rrf DESC, c.id
            LIMIT $5
            """,
            user_id, np.asarray(query_vector, dtype=np.float32), embedding_model, query_text, limit, rrf_k,
        )
    found = [dict(row) for row in rows]
    tracing.note(chunk_ids=[r["id"] for r in found], by_meaning=sum(r["vector_rank"] is not None for r in found),
                 by_words=sum(r["keyword_rank"] is not None for r in found))
    return found


async def document_counts(user_id: int) -> tuple[int, int]:
    """(PDFs ready to search, PDFs still on their way: uploading, queued or processing)."""
    row = await _pg_pool.fetchrow(
        """
        SELECT count(*) FILTER (WHERE status = 'ready') AS ready,
               count(*) FILTER (WHERE status IN ('uploading', 'queued', 'processing')) AS pending
        FROM documents WHERE user_id = $1
        """,
        user_id,
    )
    return row["ready"], row["pending"]


async def mark_documents_used(user_id: int, document_ids: list[int]) -> None:
    """A chat just used these PDFs: the 30-day cleanup counts from now."""
    if document_ids:
        await _pg_pool.execute(
            "UPDATE documents SET last_used_at = now() WHERE user_id = $1 AND id = ANY($2::int[])", user_id, document_ids
        )


async def fail_document(document_id: int, error: str) -> None:
    await _pg_pool.execute(
        "UPDATE documents SET status = 'failed', error = $2 WHERE id = $1 AND status = 'processing'", document_id, error
    )


async def retry_document_later(document_id: int, delay_seconds: int) -> None:
    """Back to the queue, but not before delay_seconds, so a storage outage isn't hammered with retries."""
    await _pg_pool.execute(
        """
        UPDATE documents SET status = 'queued', available_at = now() + make_interval(secs => $2)
        WHERE id = $1 AND status = 'processing'
        """,
        document_id, delay_seconds,
    )


async def document_exists(document_id: int) -> bool:
    return bool(await _pg_pool.fetchval("SELECT 1 FROM documents WHERE id = $1", document_id))


async def recover_lost_documents(timeout_seconds: int, max_attempts: int) -> int:
    """PDFs stuck in 'processing' for too long belonged to a worker that crashed or was stopped mid-way.
    Give them another try, or mark them failed when they have used all their tries."""
    rows = await _pg_pool.fetch(
        """
        UPDATE documents
        SET status = CASE WHEN attempts >= $2 THEN 'failed' ELSE 'queued' END,
            error  = CASE WHEN attempts >= $2 THEN 'Processing kept stopping part-way. Delete this PDF and upload it again.' END
        WHERE status = 'processing' AND processing_started_at < now() - make_interval(secs => $1)
        RETURNING id
        """,
        timeout_seconds, max_attempts,
    )
    return len(rows)


async def documents_to_clean_up(retention_days: int) -> list[asyncpg.Record]:
    """Two kinds of rows to delete, with their files:
    - not used for retention_days (the 30-day rule)
    - stuck in 'uploading' for over an hour: the server stopped mid-upload, so the file may or may not be there
    """
    return await _pg_pool.fetch(
        """
        SELECT id, storage_key FROM documents
        WHERE last_used_at < now() - make_interval(days => $1)
           OR (status = 'uploading' AND created_at < now() - interval '1 hour')
        """,
        retention_days,
    )


async def delete_document_row(document_id: int) -> None:
    await _pg_pool.execute("DELETE FROM documents WHERE id = $1", document_id)


# ---------- Login sessions: Redis ----------
# session:<hash>          -> the Session, with a time limit (TTL)
# user_sessions:<user id> -> a set of that user's session hashes, so all their devices can be logged out at once

def _session_key(session_hash: str) -> str:
    return f"{settings.redis_prefix}session:{session_hash}"


def _user_sessions_key(user_id: int) -> str:
    return f"{settings.redis_prefix}user_sessions:{user_id}"


async def save_session(session_hash: str, session: Session, ttl_seconds: int) -> None:
    async with _redis.pipeline(transaction=True) as pipe:
        pipe.set(_session_key(session_hash), session.model_dump_json(), ex=ttl_seconds)
        pipe.sadd(_user_sessions_key(session.user.id), session_hash)
        # The set lives as long as the longest possible session. Hashes of expired sessions in it are harmless.
        pipe.expire(_user_sessions_key(session.user.id), settings.session_max_seconds)
        await pipe.execute()


async def load_session(session_hash: str) -> Session | None:
    raw = await _redis.get(_session_key(session_hash))
    return Session.model_validate_json(raw) if raw else None


async def extend_session(session_hash: str, ttl_seconds: int) -> None:
    await _redis.expire(_session_key(session_hash), ttl_seconds)


async def delete_session(session_hash: str, user_id: int | None = None) -> None:
    await _redis.delete(_session_key(session_hash))
    if user_id is not None:
        await _redis.srem(_user_sessions_key(user_id), session_hash)


async def delete_all_sessions(user_id: int) -> int:
    """Log the user out on every device. Returns how many sessions were deleted."""
    hashes = await _redis.smembers(_user_sessions_key(user_id))
    keys = [_session_key(h) for h in hashes]
    deleted = await _redis.delete(*keys) if keys else 0
    await _redis.delete(_user_sessions_key(user_id))
    return deleted


# ---------- Chats and messages: Postgres ----------
# Messages have no user_id of their own: they belong to a chat, and the chat belongs to a user.
# So every read checks the chat's user_id first, and one user can never see another's messages.

CHAT_COLUMNS = "id, title, created_at, updated_at"
MESSAGE_COLUMNS = "id, role, content, citations, status, error, reply_to, created_at"
# Questions can be sent faster than they are answered, so rows arrive Q1, Q2, A1, A2.
# Each answer is placed right after its question: Q1, A1, Q2, A2.
CONVERSATION_ORDER = "COALESCE(m.reply_to, m.id), m.id"


def _message(row: asyncpg.Record) -> Message:
    citations = json.loads(row["citations"])  # asyncpg hands JSONB over as text
    return Message(**{**dict(row), "citations": [Citation(**c) for c in citations]})


async def create_chat(user_id: int, title: str = "New chat") -> Chat:
    row = await _pg_pool.fetchrow(
        f"INSERT INTO chats (user_id, title) VALUES ($1, $2) RETURNING {CHAT_COLUMNS}", user_id, title
    )
    return Chat(**row)


async def list_chats(user_id: int) -> list[Chat]:
    """The user's chats, most recently used first."""
    rows = await _pg_pool.fetch(
        f"SELECT {CHAT_COLUMNS} FROM chats WHERE user_id = $1 ORDER BY updated_at DESC, id DESC", user_id
    )
    return [Chat(**row) for row in rows]


async def get_chat(user_id: int, chat_id: int) -> Chat | None:
    """None if the chat doesn't exist or belongs to someone else."""
    row = await _pg_pool.fetchrow(
        f"SELECT {CHAT_COLUMNS} FROM chats WHERE id = $1 AND user_id = $2", chat_id, user_id
    )
    return Chat(**row) if row else None


async def list_messages(user_id: int, chat_id: int) -> list[Message]:
    """The chat's messages, oldest first. Empty if the chat isn't this user's."""
    rows = await _pg_pool.fetch(
        f"""
        SELECT {", ".join("m." + c for c in MESSAGE_COLUMNS.split(", "))}
        FROM messages m JOIN chats c ON c.id = m.chat_id
        WHERE m.chat_id = $1 AND c.user_id = $2
        ORDER BY {CONVERSATION_ORDER}
        """,
        chat_id, user_id,
    )
    return [_message(row) for row in rows]


async def history_before(chat_id: int, message_id: int) -> list[Message]:
    """The finished conversation before this question, in order: what the answer may build on."""
    rows = await _pg_pool.fetch(
        f"""
        SELECT {", ".join("m." + c for c in MESSAGE_COLUMNS.split(", "))} FROM messages m
        WHERE m.chat_id = $1 AND m.status = 'done' AND COALESCE(m.reply_to, m.id) < $2
        ORDER BY {CONVERSATION_ORDER}
        """,
        chat_id, message_id,
    )
    return [_message(row) for row in rows]


async def chat_summary(chat_id: int) -> tuple[str, int]:
    """(summary, last summarized turn) of a chat."""
    row = await _pg_pool.fetchrow("SELECT summary, summarized_until FROM chats WHERE id = $1", chat_id)
    return (row["summary"], row["summarized_until"]) if row else ("", 0)


async def save_chat_summary(chat_id: int, summary: str, until: int, message_id: int, claim_token: str) -> None:
    """Save a new summary, only while this worker still holds the question it was made for."""
    await _pg_pool.execute(
        """
        UPDATE chats SET summary = $2, summarized_until = $3
        WHERE id = $1 AND EXISTS (
            SELECT 1 FROM messages WHERE id = $4 AND claim_token = $5 AND status = 'processing'
        )
        """,
        chat_id, summary, until, message_id, claim_token,
    )


async def add_message(
    chat_id: int, role: str, content: str, status: str = "done", citations: list[Citation] | None = None
) -> Message:
    """Add a message and mark the chat as just used, in one transaction. The caller has checked the chat is theirs."""
    async with _pg_pool.acquire() as conn, conn.transaction():
        row = await conn.fetchrow(
            f"""
            INSERT INTO messages (chat_id, role, content, status, citations) VALUES ($1, $2, $3, $4, $5)
            RETURNING {MESSAGE_COLUMNS}
            """,
            chat_id, role, content, status, json.dumps([c.model_dump() for c in citations or []]),
        )
        await conn.execute("UPDATE chats SET updated_at = now() WHERE id = $1", chat_id)
    return _message(row)


async def delete_chat(user_id: int, chat_id: int) -> bool:
    """Delete the chat; its messages go with it, by cascade. False if it wasn't this user's."""
    result = await _pg_pool.execute("DELETE FROM chats WHERE id = $1 AND user_id = $2", chat_id, user_id)
    return result != "DELETE 0"


# ---------- groundedness checks ----------

async def save_answer_check(
    answer_id: int, score: float, claims: int, supported: int, unsupported: list[str], judge_model: str
) -> None:
    await postgres().execute(
        """
        INSERT INTO answer_checks (answer_id, score, claims, supported, unsupported, judge_model)
        VALUES ($1, $2, $3, $4, $5, $6)
        ON CONFLICT (answer_id) DO UPDATE SET score = EXCLUDED.score, claims = EXCLUDED.claims,
            supported = EXCLUDED.supported, unsupported = EXCLUDED.unsupported,
            judge_model = EXCLUDED.judge_model, created_at = now()
        """,
        answer_id, score, claims, supported, json.dumps(unsupported), judge_model,
    )
