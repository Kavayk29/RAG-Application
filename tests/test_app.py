"""Phase 1: the app starts, pgvector is on, and login, logout and account delete work. Phase 2: documents."""

import asyncpg
import pytest

from app import files, storage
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


# ---------- documents table ----------

async def add_document(db, user_id: int, sha256: str = "a" * 64) -> int:
    return await db.fetchval(
        "INSERT INTO documents (user_id, filename, size_bytes, sha256) VALUES ($1, 'notes.pdf', 1000, $2) RETURNING id",
        user_id, sha256,
    )


async def test_a_user_cannot_have_the_same_file_twice(user, db):
    await add_document(db, user.id)
    with pytest.raises(asyncpg.UniqueViolationError):
        await add_document(db, user.id)
    await add_document(db, user.id, sha256="b" * 64)  # a different file is fine


async def test_documents_start_as_uploading_and_reject_unknown_statuses(user, db):
    doc_id = await add_document(db, user.id)
    assert await db.fetchval("SELECT status FROM documents WHERE id = $1", doc_id) == "uploading"
    with pytest.raises(asyncpg.CheckViolationError):
        await db.execute("UPDATE documents SET status = 'done' WHERE id = $1", doc_id)


async def test_deleting_a_user_deletes_their_documents(user, db):
    await add_document(db, user.id)
    await db.execute("DELETE FROM users WHERE id = $1", user.id)
    assert await db.fetchval("SELECT count(*) FROM documents") == 0


# ---------- file storage ----------

def test_keys_hold_only_ids():
    assert files.document_key(7, 12) == "users/7/12.pdf"
    assert files.user_prefix(7) == "users/7/"


async def test_delete_removes_one_file_and_delete_prefix_removes_a_users_files(db):
    for key in ("users/7/12.pdf", "users/7/120.pdf", "users/8/13.pdf"):
        await files.put(key, b"%PDF-1.7 test")
    assert await files.delete("users/7/12.pdf") == 1
    assert await files.get("users/7/120.pdf") == b"%PDF-1.7 test"  # a key that only starts the same way stays
    assert await files.delete_prefix(files.user_prefix(7)) == 1
    assert await files.get("users/8/13.pdf") == b"%PDF-1.7 test"  # other users' files stay
    with pytest.raises(FileNotFoundError):
        await files.get("users/7/120.pdf")


async def test_static_files_are_rechecked_so_new_code_reaches_the_browser():
    async with client_with() as client:
        response = await client.get("/static/app.js")
    assert response.status_code == 200 and response.headers["cache-control"] == "no-cache"


async def test_the_page_links_its_script_by_content_hash():
    async with client_with() as client:
        page = (await client.get("/")).text
    assert '/static/app.js?v=' in page and '/static/app.css?v=' in page


def test_a_key_prefix_keeps_live_files_apart_from_local_ones(monkeypatch):
    from app.config import get_settings

    monkeypatch.setattr(get_settings(), "s3_key_prefix", "live")
    assert files.document_key(7, 12) == "live/users/7/12.pdf"
    assert files.user_prefix(7) == "live/users/7/"
