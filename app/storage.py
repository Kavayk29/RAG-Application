"""All database access.

Postgres is the permanent record: users now; PDFs, chunks, vectors and chats in later phases.
Redis holds short-lived data: login sessions now; live answers later.
"""

import logging

import asyncpg
import redis.asyncio as redis
from redis.asyncio.retry import Retry
from redis.backoff import ConstantBackoff

from app.config import get_settings
from app.models import Session, User

settings = get_settings()
logger = logging.getLogger(__name__)

# Created once at startup by connect(), closed at shutdown by disconnect().
_redis: redis.Redis | None = None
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
"""


# ---------- connect / disconnect ----------

async def connect() -> None:
    """Open the Redis client and the Postgres connection pool, and make sure the tables exist."""
    global _redis, _pg_pool
    _redis = redis.from_url(settings.redis_url, decode_responses=True, **REDIS_LIMITS)
    await _redis.ping()  # fail fast if Redis is not reachable
    _pg_pool = await asyncpg.create_pool(settings.database_url, min_size=1, max_size=10)
    async with _pg_pool.acquire() as conn, conn.transaction():
        # Several servers may start together, so only one of them at a time sets up the tables.
        await conn.execute("SELECT pg_advisory_xact_lock(7231)")
        await conn.execute(CREATE_TABLES_SQL)


async def disconnect() -> None:
    if _redis is not None:
        await _redis.aclose()
    if _pg_pool is not None:
        await _pg_pool.close()


def postgres() -> asyncpg.Pool:
    return _pg_pool


def cache() -> redis.Redis:
    return _redis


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

    Files outside Postgres (PDFs in R2, from Phase 2) must be deleted by the caller first:
    their keys are in rows that this delete removes.
    """
    result = await _pg_pool.execute("DELETE FROM users WHERE id = $1", user_id)
    return result != "DELETE 0"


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
