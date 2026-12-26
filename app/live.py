"""Live updates: how the words of an answer travel from the worker to every open page.

The worker writes events to a Redis Stream, one per chat, and the API reads them from there. A stream keeps
recent events, so a page that opens in the middle of an answer still gets its beginning, and two tabs on the
same chat see the same words. (The same design as the LLM Gateway.)

Redis is only the fast path. Postgres holds the truth, so a lost event never loses a message.
"""

import asyncio
import json
import logging
import time
from collections.abc import AsyncIterator

from redis.exceptions import RedisError

from app import answers, storage
from app.config import get_settings

settings = get_settings()
logger = logging.getLogger("app.live")

STREAM_TTL_SECONDS = 10 * 60  # the live words are deleted this long after the last event
STREAM_MAX_EVENTS = 5000
QUIET_SECONDS = 15  # after this long without events, check that none was lost
REDIS_PAUSE_SECONDS = 5  # after a Redis error, do not try to send live words for this long
MAX_WATCH_SECONDS = 10 * 60  # then the page reconnects, which also checks that the user is still logged in

_paused_until = 0.0


def _stream_key(chat_id: int) -> str:
    return f"{settings.redis_prefix}live:{chat_id}"


def _start_key(chat_id: int) -> str:
    return f"{settings.redis_prefix}live-start:{chat_id}"


# ---------- Writing ----------

async def publish(chat_id: int, event: str, message_id: int | None = None, **data) -> None:
    """Tell open pages what happened. Never raises: a Redis problem must not stop the answer.

    Events: queued, started (forget earlier words of this answer), piece, reset (waiting again), done,
    failed, removed, and deleted (the whole chat).
    """
    global _paused_until
    if time.monotonic() < _paused_until:
        return  # an answer has many pieces; waiting for a broken Redis at each one would take minutes
    key = _stream_key(chat_id)
    body = json.dumps({"message_id": message_id, **data})
    try:
        async with storage.cache().pipeline(transaction=False) as pipe:
            pipe.xadd(key, {"event": event, "data": body}, maxlen=STREAM_MAX_EVENTS, approximate=True)
            pipe.expire(key, STREAM_TTL_SECONDS)
            pipe.expire(_start_key(chat_id), STREAM_TTL_SECONDS)
            await pipe.execute()
    except RedisError as error:
        _paused_until = time.monotonic() + REDIS_PAUSE_SECONDS
        logger.warning("live event not sent", extra={"event": event, "error": repr(error)})


async def publish_started(chat_id: int, message_id: int) -> None:
    """Announce a new answer, and remember where in the stream it begins."""
    global _paused_until
    if time.monotonic() < _paused_until:
        return
    try:
        last = await storage.cache().xrevrange(_stream_key(chat_id), count=1)
        await storage.cache().set(_start_key(chat_id), last[0][0] if last else "0-0", ex=STREAM_TTL_SECONDS)
    except RedisError as error:
        _paused_until = time.monotonic() + REDIS_PAUSE_SECONDS
        logger.warning("start of the answer not saved", extra={"error": repr(error)})
    await publish(chat_id, "started", message_id)


# ---------- Reading ----------

async def watch(chat_id: int, user_id: int) -> AsyncIterator[tuple[str, dict]]:
    """Yield (event, data): first a snapshot of the whole chat, then everything that happens to it.

    The position in the stream is read BEFORE the snapshot, so nothing can fall between the two. Some events
    may describe what the snapshot already shows, so the page ignores events about questions that are done.
    """
    stop_at = time.monotonic() + MAX_WATCH_SECONDS
    try:
        while time.monotonic() < stop_at:
            position = await storage.cache().get(_start_key(chat_id)) or "0-0"
            snapshot = await _snapshot(chat_id, user_id)
            yield snapshot
            if snapshot[0] == "deleted":
                return

            while time.monotonic() < stop_at:
                streams = await storage.live_cache().xread({_stream_key(chat_id): position}, block=QUIET_SECONDS * 1000)
                if not streams:
                    if await answers.is_active(chat_id):
                        break  # something should be happening: take a new snapshot in case an event was lost
                    continue
                for position, fields in streams[0][1]:
                    yield fields["event"], json.loads(fields["data"])
                    if fields["event"] == "deleted":
                        return
    except RedisError as error:
        # Without Redis there are no live words, but the page reconnects and gets each finished answer from Postgres.
        logger.warning("live updates stopped", extra={"error": repr(error)})
        yield await _snapshot(chat_id, user_id)
        await asyncio.sleep(1)


async def _snapshot(chat_id: int, user_id: int) -> tuple[str, dict]:
    chat = await storage.get_chat(user_id, chat_id)
    if chat is None:
        return "deleted", {"message_id": None}
    messages = await storage.list_messages(user_id, chat_id)
    return "snapshot", {
        "chat": chat.model_dump(mode="json"),
        "messages": [m.model_dump(mode="json") for m in messages],
    }
