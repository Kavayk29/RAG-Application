"""Per-user rate limits, counted in Redis so every API process shares them.

Fixed windows: one counter per user per minute (and per day). INCR and EXPIRE run together in one
transaction, so a counter can never be left without its expiry. If Redis is down, the request is allowed:
the queue limit (queue_max_per_user) still caps what one user can have waiting.
"""

import logging
import time

from redis.exceptions import RedisError

from app import storage
from app.config import get_settings

settings = get_settings()
logger = logging.getLogger("app.rate_limit")


async def hit(name: str, user_id: int, limits: list[tuple[int, int]]) -> int | None:
    """Count one request against each (limit, window_seconds). Returns seconds to wait if any limit is
    exceeded, else None."""
    now = int(time.time())
    try:
        pipe = storage.cache().pipeline(transaction=True)
        windows = []
        for limit, seconds in limits:
            start = now - now % seconds
            key = f"{settings.redis_prefix}rate:{name}:{seconds}:{user_id}:{start}"
            pipe.incr(key)
            pipe.expire(key, seconds)
            windows.append((limit, start + seconds))
        replies = await pipe.execute()
    except RedisError as error:
        logger.warning("rate limit unavailable, allowing", extra={"error": type(error).__name__})
        return None
    waits = [end - now for (limit, end), count in zip(windows, replies[::2]) if count > limit]
    if waits:
        logger.info("rate limited", extra={"limit": name, "retry_after": max(waits)})
        return max(1, max(waits))
    return None


async def questions(user_id: int) -> int | None:
    return await hit("questions", user_id, [(settings.questions_per_minute, 60), (settings.questions_per_day, 86400)])
