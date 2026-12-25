"""Phase 1: the app starts, pgvector is on, and login, logout and account delete work."""

from app import storage
from tests.conftest import client_with, log_in


async def test_health(db):
    async with client_with() as client:
        assert (await client.get("/health")).json() == {"status": "ok"}


async def test_pgvector_is_installed(db):
    assert await db.fetchval("SELECT extname FROM pg_extension WHERE extname = 'vector'") == "vector"
    # The vector type works: the distance between two 3-number vectors.
    assert await db.fetchval("SELECT '[1,0,0]'::vector <-> '[0,0,0]'::vector") == 1.0


async def test_page_is_served_with_security_headers(db):
    async with client_with() as client:
        response = await client.get("/")
    assert response.status_code == 200
    assert "script-src" not in response.headers["content-security-policy"]  # default-src 'self' covers scripts
    assert "default-src 'self'" in response.headers["content-security-policy"]


async def test_me_logged_out_and_logged_in(user):
    async with client_with() as client:
        assert (await client.get("/auth/me")).json() == {"user": None, "google_login": False}
    async with client_with(await log_in(user)) as client:
        assert (await client.get("/auth/me")).json()["user"] == {"id": user.id, "name": "Tester"}


async def test_login_is_off_without_google_settings(db):
    async with client_with() as client:
        assert (await client.get("/auth/login")).status_code == 404


async def test_logout_ends_only_this_session(user):
    phone, laptop = await log_in(user), await log_in(user)
    async with client_with(phone) as client:
        assert (await client.post("/auth/logout")).status_code == 204
        assert (await client.get("/auth/me")).json()["user"] is None
    async with client_with(laptop) as client:
        assert (await client.get("/auth/me")).json()["user"] is not None


async def test_delete_account_needs_login(db):
    async with client_with() as client:
        assert (await client.delete("/auth/me")).status_code == 401


async def test_delete_account_removes_the_user_and_every_session(user, db):
    phone, laptop = await log_in(user), await log_in(user)
    async with client_with(phone) as client:
        assert (await client.delete("/auth/me")).status_code == 204
    for session_id in (phone, laptop):  # both devices are logged out
        async with client_with(session_id) as client:
            assert (await client.get("/auth/me")).json()["user"] is None
    assert await db.fetchval("SELECT count(*) FROM users") == 0
    assert await storage.cache().keys("*") == []  # nothing about the user is left in Redis


async def test_redis_keys_have_the_app_prefix(user):
    await log_in(user)
    assert all(key.startswith("rag:") for key in await storage.cache().keys("*"))
