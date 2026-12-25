"""Who is calling? Turns a request into a User, using the session cookie made at login.

Every other file only depends on get_current_user().
"""

import hashlib
import secrets
import time

from fastapi import HTTPException, Request, Response, status

from app import storage
from app.config import get_settings
from app.logging_setup import set_user
from app.models import Session, User

settings = get_settings()

# Browsers accept a "__Host-" cookie only over HTTPS and only from this exact domain.
# "rag_" so it never mixes with the LLM Gateway's cookie: on localhost, cookies are shared by every port.
SESSION_COOKIE = "__Host-rag_session" if settings.cookie_secure else "rag_session"


def hash_secret(secret: str) -> str:
    """One-way hash: we store this, so a leaked Redis does not leak working sessions.

    Plain SHA-256 is enough because session ids are long and random. Passwords would need a slow hash (argon2, bcrypt).
    """
    return hashlib.sha256(secret.encode()).hexdigest()


# ---------- Sessions ----------

async def start_session(user: User, response: Response) -> None:
    """Log the user in: a new random session id goes to the browser, its hash goes to Redis."""
    session_id = secrets.token_urlsafe(32)
    session = Session(user=user, created_at=time.time())
    await storage.save_session(hash_secret(session_id), session, settings.session_idle_seconds)
    response.set_cookie(
        SESSION_COOKIE,
        session_id,
        max_age=settings.session_max_seconds,  # the shorter idle limit is enforced by Redis
        httponly=True,  # JavaScript cannot read it
        secure=settings.cookie_secure,  # sent only over HTTPS (off on localhost)
        samesite="lax",  # other websites cannot send POST or DELETE requests with it
        path="/",
    )


def clear_cookie(response: Response) -> None:
    response.delete_cookie(
        SESSION_COOKIE, httponly=True, secure=settings.cookie_secure, samesite="lax", path="/"
    )


async def end_session(request: Request, response: Response) -> None:
    """Log out this browser: delete its session on the server, so the old cookie stops working immediately."""
    session_id = request.cookies.get(SESSION_COOKIE)
    if session_id:
        session_hash = hash_secret(session_id)
        session = await storage.load_session(session_hash)
        await storage.delete_session(session_hash, session.user.id if session else None)
    clear_cookie(response)


async def _user_from_session(session_id: str) -> User | None:
    session_hash = hash_secret(session_id)
    session = await storage.load_session(session_hash)
    if session is None:
        return None
    seconds_left = int(session.created_at + settings.session_max_seconds - time.time())
    if seconds_left <= 0:
        await storage.delete_session(session_hash, session.user.id)
        return None
    # Active users stay logged in, but never beyond the maximum age.
    await storage.extend_session(session_hash, min(settings.session_idle_seconds, seconds_left))
    return session.user


# ---------- Dependencies ----------

async def get_optional_user(request: Request) -> User | None:
    """Return the caller, or None if they are not logged in."""
    session_id = request.cookies.get(SESSION_COOKIE)
    return await _user_from_session(session_id) if session_id else None


async def get_current_user(request: Request) -> User:
    """Return the caller, or stop the request with a 401."""
    user = await get_optional_user(request)
    if user is None:
        raise HTTPException(status_code=status.HTTP_401_UNAUTHORIZED, detail="Not logged in")
    set_user(user.id)
    return user
