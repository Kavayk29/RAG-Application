"""Phase 2: uploading PDFs. Files go to the in-memory store set up in conftest.py, never to the real bucket."""

import pytest

from app import files, storage
from app.config import get_settings
from tests.conftest import client_with, log_in

PDF = b"%PDF-1.7\n1 0 obj << >> endobj\n%%EOF\n"


async def upload(session_id: str | None, data: bytes = PDF, filename: str = "notes.pdf"):
    async with client_with(session_id) as client:
        return await client.post("/documents", files={"file": (filename, data, "application/pdf")})


async def test_upload_stores_the_file_and_queues_it(user, db):
    response = await upload(await log_in(user))
    assert response.status_code == 202
    document = response.json()
    assert document["status"] == "queued" and document["filename"] == "notes.pdf" and document["size_bytes"] == len(PDF)
    key = await db.fetchval("SELECT storage_key FROM documents WHERE id = $1", document["id"])
    assert key == f"users/{user.id}/{document['id']}.pdf"
    assert await files.get(key) == PDF


async def test_upload_needs_login(db):
    assert (await upload(None)).status_code == 401


async def test_only_pdfs_are_accepted_whatever_the_name_says(user, db):
    response = await upload(await log_in(user), data=b"just text", filename="fake.pdf")
    assert response.status_code == 415
    assert await db.fetchval("SELECT count(*) FROM documents") == 0


async def test_empty_files_are_refused(user, db):
    assert (await upload(await log_in(user), data=b"")).status_code == 400


async def test_too_big_files_are_refused(user, db, monkeypatch):
    monkeypatch.setattr(get_settings(), "max_pdf_bytes", len(PDF) - 1)
    assert (await upload(await log_in(user))).status_code == 413
    assert await db.fetchval("SELECT count(*) FROM documents") == 0


async def test_the_same_file_twice_gives_back_the_first_one(user, db):
    session = await log_in(user)
    first = await upload(session)
    second = await upload(session, filename="copy.pdf")
    assert second.status_code == 200 and second.json()["id"] == first.json()["id"]
    assert await db.fetchval("SELECT count(*) FROM documents") == 1


async def test_a_user_cannot_go_past_the_pdf_limit(user, db, monkeypatch):
    monkeypatch.setattr(get_settings(), "max_pdfs_per_user", 1)
    session = await log_in(user)
    assert (await upload(session)).status_code == 202
    assert (await upload(session, data=PDF + b"another file")).status_code == 409


async def test_nothing_is_kept_when_storage_fails(user, db):
    class BrokenStore(files.MemoryStore):
        async def put(self, key, data, content_type):
            raise ConnectionError("B2 is down")

    files.use(BrokenStore())
    assert (await upload(await log_in(user))).status_code == 503
    assert await db.fetchval("SELECT count(*) FROM documents") == 0


async def test_upload_is_off_without_storage_settings(user, db):
    files.use(None)
    assert (await upload(await log_in(user))).status_code == 503


@pytest.mark.parametrize(
    ("sent", "kept"),
    [("../../etc/passwd.pdf", "passwd.pdf"), ("C:\\Users\\me\\report.pdf", "report.pdf"), ("", "document.pdf")],
)
def test_file_names_lose_any_folder_part(sent, kept):
    from app.routers.documents import clean_filename

    assert clean_filename(sent) == kept


# ---------- list and delete ----------

async def test_list_shows_only_my_pdfs_newest_first(user, db):
    other = await storage.find_or_create_google_user("google-sub-2", "other@example.com", "Other")
    mine = await log_in(user)
    first = (await upload(mine)).json()
    second = (await upload(mine, data=PDF + b"two")).json()
    await upload(await log_in(other), data=PDF + b"theirs")
    async with client_with(mine) as client:
        listed = (await client.get("/documents")).json()
    assert [d["id"] for d in listed] == [second["id"], first["id"]]


async def test_delete_removes_the_file_and_the_row(user, db):
    session = await log_in(user)
    document = (await upload(session)).json()
    key = files.document_key(user.id, document["id"])
    async with client_with(session) as client:
        assert (await client.delete(f"/documents/{document['id']}")).status_code == 204
    assert await db.fetchval("SELECT count(*) FROM documents") == 0
    with pytest.raises(FileNotFoundError):
        await files.get(key)


async def test_someone_elses_pdf_looks_like_it_does_not_exist(user, db):
    other = await storage.find_or_create_google_user("google-sub-2", "other@example.com", "Other")
    theirs = (await upload(await log_in(other))).json()
    async with client_with(await log_in(user)) as client:
        assert (await client.delete(f"/documents/{theirs['id']}")).status_code == 404
        assert (await client.delete("/documents/99999")).status_code == 404
    assert await db.fetchval("SELECT count(*) FROM documents") == 1  # still there


async def test_a_failed_file_delete_keeps_the_row_so_it_can_be_retried(user, db):
    session = await log_in(user)
    document = (await upload(session)).json()

    class BrokenDeletes(files.MemoryStore):
        async def delete(self, key):
            raise ConnectionError("B2 is down")

    files.use(BrokenDeletes())
    async with client_with(session) as client:
        assert (await client.delete(f"/documents/{document['id']}")).status_code == 503
    assert await db.fetchval("SELECT count(*) FROM documents") == 1


async def test_deleting_the_account_deletes_every_file(user, db):
    session = await log_in(user)
    await upload(session)
    await upload(session, data=PDF + b"two")
    async with client_with(session) as client:
        assert (await client.delete("/auth/me")).status_code == 204
    assert await db.fetchval("SELECT count(*) FROM documents") == 0
    assert await files.delete_prefix(files.user_prefix(user.id)) == 0  # nothing left in storage
