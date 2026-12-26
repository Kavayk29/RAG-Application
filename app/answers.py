"""The question queue. It is not a separate service: the queue is the `messages` rows that are not done yet.

A question moves through these states:

    waiting -> processing -> done
       ^           |
       |           +-> failed   (pauses its chat until the user retries or removes the question)
       +-----------+            (the worker stopped or the answer broke off: try again)

Rules, enforced by Postgres so that any number of workers can run (the same design as the LLM Gateway):
- One chat answers one question at a time, oldest first. Different chats run in parallel.
  So a follow-up is answered only after the answer before it is saved, and its history includes that answer.
- A worker holds a question with a lease that it keeps renewing. If the worker dies, the lease runs out
  and another worker takes over.
- Every claim gets a new token. A worker that lost its lease has an old token, so it cannot save anything.
"""

import json
import uuid
from dataclasses import dataclass

import asyncpg

from app import storage
from app.config import get_settings
from app.models import Citation

settings = get_settings()

CHANNEL = "rag_new_question"  # Postgres NOTIFY channel that wakes the workers
MAX_TITLE_CHARS = 60


class ChatNotFound(Exception):
    pass


class QueueFull(Exception):
    pass


@dataclass
class Job:
    """A question that this worker has claimed."""

    message_id: int
    chat_id: int
    user_id: int
    question: str
    attempts: int  # including this one
    token: str
    queue_wait_ms: int = 0  # from sending to the start of this attempt


def make_title(question: str) -> str:
    title = " ".join(question.split())
    return title if len(title) <= MAX_TITLE_CHARS else title[: MAX_TITLE_CHARS - 1].rstrip() + "…"


# ---------- For the API ----------

async def enqueue(user_id: int, chat_id: int, question: str) -> int:
    """Save a question as "waiting" and wake a worker. Saving it and queueing it are the same step."""
    async with storage.postgres().acquire() as conn, conn.transaction():
        # Lock the chat first. Two questions sent at once (two tabs) then get their ids one after the other,
        # and the same lock order everywhere means no deadlocks.
        found = await conn.fetchval(
            "SELECT id FROM chats WHERE id = $1 AND user_id = $2 FOR UPDATE", chat_id, user_id
        )
        if found is None:
            raise ChatNotFound()
        active = await conn.fetchval(
            """
            SELECT count(*) FROM messages m JOIN chats c ON c.id = m.chat_id
            WHERE c.user_id = $1 AND m.status IN ('waiting', 'processing')
            """,
            user_id,
        )
        if active >= settings.queue_max_per_user:
            raise QueueFull()
        first = not await conn.fetchval("SELECT EXISTS (SELECT 1 FROM messages WHERE chat_id = $1)", chat_id)
        message_id = await conn.fetchval(
            "INSERT INTO messages (chat_id, role, content, status) VALUES ($1, 'user', $2, 'waiting') RETURNING id",
            chat_id, question,
        )
        if first:
            await conn.execute(
                "UPDATE chats SET title = $2, updated_at = now() WHERE id = $1", chat_id, make_title(question)
            )
        else:
            await conn.execute("UPDATE chats SET updated_at = now() WHERE id = $1", chat_id)
        await _notify(conn)
    return message_id


async def retry(message_id: int, user_id: int) -> int | None:
    """Put a failed question back in the queue. Returns its chat id, or None if there is no such failed question."""
    async with storage.postgres().acquire() as conn, conn.transaction():
        chat_id = await conn.fetchval(
            """
            UPDATE messages m SET status = 'waiting', attempts = 0, error = NULL, available_at = now()
            FROM chats c
            WHERE m.id = $1 AND c.id = m.chat_id AND c.user_id = $2 AND m.status = 'failed'
            RETURNING m.chat_id
            """,
            message_id, user_id,
        )
        await _notify(conn)
    return chat_id


async def remove(message_id: int, user_id: int) -> int | None:
    """Take a question that is waiting or failed out of the queue. Returns its chat id, or None."""
    async with storage.postgres().acquire() as conn, conn.transaction():
        chat_id = await conn.fetchval(
            """
            SELECT c.id FROM chats c
            WHERE c.user_id = $2 AND c.id = (SELECT chat_id FROM messages WHERE id = $1) FOR UPDATE
            """,
            message_id, user_id,
        )
        removed = await conn.fetchval(
            "DELETE FROM messages WHERE id = $1 AND chat_id = $2 AND status IN ('waiting', 'failed') RETURNING id",
            message_id, chat_id,
        )
        if removed is None:
            return None
        await _notify(conn)  # the questions behind it may start now
    return chat_id


async def is_active(chat_id: int) -> bool:
    """True if a worker is answering this chat, or is about to (something unfinished and nothing failed)."""
    return await storage.postgres().fetchval(
        """
        SELECT count(*) > 0 AND count(*) FILTER (WHERE status = 'failed') = 0
        FROM messages WHERE chat_id = $1 AND status <> 'done'
        """,
        chat_id,
    )


async def _notify(conn: asyncpg.Connection) -> None:
    await conn.execute(f"NOTIFY {CHANNEL}")  # delivered only when the transaction commits


# ---------- For the workers ----------

async def claim() -> Job | None:
    """Take the oldest question that may be answered now, or None.

    SKIP LOCKED: workers asking at the same moment get different questions instead of waiting for each other.
    NOT EXISTS: a question is skipped while an earlier one in its chat is waiting, processing or failed.
    The unique index messages_one_processing is the final guard behind both.
    """
    token = str(uuid.uuid4())
    row = await storage.postgres().fetchrow(
        """
        WITH next AS MATERIALIZED (
            SELECT m.id FROM messages m
            WHERE m.status <> 'done'
              AND (m.status = 'waiting' AND m.available_at <= now()
                   OR m.status = 'processing' AND m.lease_until < now())
              AND NOT EXISTS (
                  SELECT 1 FROM messages earlier
                  WHERE earlier.chat_id = m.chat_id AND earlier.id < m.id AND earlier.status <> 'done'
              )
            ORDER BY m.id LIMIT 1
            FOR UPDATE SKIP LOCKED
        )
        UPDATE messages SET status = 'processing', attempts = attempts + 1, claim_token = $1,
                            lease_until = now() + make_interval(secs => $2)
        FROM next, chats c
        WHERE messages.id = next.id AND c.id = messages.chat_id
        RETURNING messages.id, messages.chat_id, c.user_id, messages.content, messages.attempts,
                  (extract(epoch FROM now() - messages.created_at) * 1000)::int AS queue_wait_ms
        """,
        token, settings.lease_seconds,
    )
    if row is None:
        return None
    return Job(
        row["id"], row["chat_id"], row["user_id"], row["content"], row["attempts"], token, row["queue_wait_ms"]
    )


async def renew_lease(job: Job) -> bool:
    """Say "I am still working on it". False if the question was given to another worker or deleted."""
    return await _update_claimed(job, "lease_until = now() + make_interval(secs => $3)", settings.lease_seconds)


async def put_back(job: Job, delay_seconds: float = 0, count_attempt: bool = True) -> bool:
    """Let any worker answer this question again, after delay_seconds."""
    return await _update_claimed(
        job,
        "status = 'waiting', claim_token = NULL, lease_until = NULL, "
        "available_at = now() + make_interval(secs => $3), attempts = attempts - $4::int",
        delay_seconds, 0 if count_attempt else 1,
    )


async def fail(job: Job, error: str) -> bool:
    return await _update_claimed(job, "status = 'failed', claim_token = NULL, lease_until = NULL, error = $3", error)


async def _update_claimed(job: Job, assignments: str, *values) -> bool:
    """Change a question only if this worker still holds it."""
    result = await storage.postgres().execute(
        f"UPDATE messages SET {assignments} WHERE id = $1 AND claim_token = $2 AND status = 'processing'",
        job.message_id, job.token, *values,
    )
    return result != "UPDATE 0"


async def complete(job: Job, answer: str, citations: list[Citation]) -> int | None:
    """Save the answer with its citations and mark the question done, together. Returns the answer's id.

    None means this worker no longer holds the question (or the chat was deleted), and nothing was saved.
    """
    async with storage.postgres().acquire() as conn, conn.transaction():
        # Lock the chat before the message, the same order as enqueue and deleting a chat, so they can't deadlock.
        if not await conn.fetchval("SELECT 1 FROM chats WHERE id = $1 FOR UPDATE", job.chat_id):
            return None
        updated = await conn.execute(
            """
            UPDATE messages SET status = 'done', claim_token = NULL, lease_until = NULL
            WHERE id = $1 AND claim_token = $2 AND status = 'processing'
            """,
            job.message_id, job.token,
        )
        if updated == "UPDATE 0":
            return None
        answer_id = await conn.fetchval(
            """
            INSERT INTO messages (chat_id, role, content, citations, reply_to)
            VALUES ($1, 'assistant', $2, $3, $4) RETURNING id
            """,
            job.chat_id, answer, json.dumps([c.model_dump() for c in citations]), job.message_id,
        )
        await conn.execute("UPDATE chats SET updated_at = now() WHERE id = $1", job.chat_id)
        await _notify(conn)  # the next question of this chat may start now
    return answer_id
