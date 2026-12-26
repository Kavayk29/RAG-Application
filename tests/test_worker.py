"""The ingestion worker. Each test uploads through the API, then runs the worker's steps directly."""

import pymupdf

from app import files, storage, worker
from app.config import get_settings
from tests.conftest import client_with, log_in


def make_pdf(pages: int = 2, password: str | None = None) -> bytes:
    pdf = pymupdf.open()
    for number in range(pages):
        pdf.new_page().insert_text((72, 72), f"This is the text of page {number + 1}.")
    if password:
        return pdf.tobytes(encryption=pymupdf.PDF_ENCRYPT_AES_256, user_pw=password, owner_pw=password + "!")
    return pdf.tobytes()


async def upload(user, data: bytes) -> int:
    async with client_with(await log_in(user)) as client:
        response = await client.post("/documents", files={"file": ("notes.pdf", data, "application/pdf")})
    assert response.status_code == 202
    return response.json()["id"]


async def status_of(db, document_id: int):
    return await db.fetchrow("SELECT status, pages, error, attempts FROM documents WHERE id = $1", document_id)


async def test_a_good_pdf_becomes_ready_with_its_page_count(user, db):
    document_id = await upload(user, make_pdf(pages=3))
    assert await worker.process_next() is True
    row = await status_of(db, document_id)
    assert (row["status"], row["pages"], row["error"]) == ("ready", 3, None)
    assert await worker.process_next() is False  # nothing else waiting


async def test_a_password_protected_pdf_fails_with_a_clear_reason(user, db):
    document_id = await upload(user, make_pdf(password="secret"))
    await worker.process_next()
    row = await status_of(db, document_id)
    assert row["status"] == "failed" and "password-protected" in row["error"]


async def test_a_damaged_pdf_fails_with_a_clear_reason(user, db):
    document_id = await upload(user, b"%PDF-1.7 this is not really a pdf")
    await worker.process_next()
    row = await status_of(db, document_id)
    assert row["status"] == "failed" and "damaged" in row["error"]


async def test_too_many_pages_fails(user, db, monkeypatch):
    monkeypatch.setattr(get_settings(), "max_pdf_pages", 2)
    document_id = await upload(user, make_pdf(pages=3))
    await worker.process_next()
    assert "limit is 2" in (await status_of(db, document_id))["error"]


async def test_a_storage_outage_is_retried_later_then_fails_after_the_last_try(user, db):
    document_id = await upload(user, make_pdf())

    class DownloadsFail(files.MemoryStore):
        async def get(self, key):
            raise ConnectionError("B2 is down")

    files.use(DownloadsFail())
    for attempt in range(1, get_settings().max_attempts + 1):
        await db.execute("UPDATE documents SET available_at = now() WHERE id = $1", document_id)  # skip the wait
        assert await worker.process_next() is True
        row = await status_of(db, document_id)
        assert row["attempts"] == attempt
    assert row["status"] == "failed" and "tries" in row["error"]


async def test_a_retry_waits_before_it_can_be_taken_again(user, db):
    document_id = await upload(user, make_pdf())

    class DownloadsFail(files.MemoryStore):
        async def get(self, key):
            raise ConnectionError("B2 is down")

    files.use(DownloadsFail())
    await worker.process_next()
    assert (await status_of(db, document_id))["status"] == "queued"
    assert await worker.process_next() is False  # waiting out its delay, so not taken yet


async def test_two_workers_never_take_the_same_pdf(user, db):
    await upload(user, make_pdf())
    first, second = await storage.claim_document(), await storage.claim_document()
    assert first is not None and second is None


async def test_a_pdf_deleted_while_processing_is_simply_skipped(user, db):
    document_id = await upload(user, make_pdf())
    job = await storage.claim_document()
    await db.execute("DELETE FROM documents WHERE id = $1", document_id)
    assert await storage.finish_document(job["id"], 2, [], "test", [], [], "fake/768") is False  # no row: nothing saved
    assert not await storage.document_exists(document_id)


async def test_a_pdf_left_by_a_crashed_worker_gets_another_try(user, db):
    document_id = await upload(user, make_pdf())
    await storage.claim_document()  # taken, then the worker "crashes"
    await db.execute("UPDATE documents SET processing_started_at = now() - interval '1 hour' WHERE id = $1", document_id)
    await worker.recover_lost()
    assert (await status_of(db, document_id))["status"] == "queued"
    await worker.process_next()
    assert (await status_of(db, document_id))["status"] == "ready"


async def test_cleanup_deletes_old_and_abandoned_pdfs_with_their_files(user, db):
    old_id = await upload(user, make_pdf(pages=1))
    new_id = await upload(user, make_pdf(pages=2))
    stuck_id = await upload(user, make_pdf(pages=3))
    await db.execute("UPDATE documents SET last_used_at = now() - interval '31 days' WHERE id = $1", old_id)
    await db.execute("UPDATE documents SET status = 'uploading', created_at = now() - interval '2 hours' WHERE id = $1", stuck_id)
    await worker.delete_old_documents()
    remaining = [row["id"] for row in await db.fetch("SELECT id FROM documents")]
    assert remaining == [new_id]
    assert sorted(files._store.files) == [files.document_key(user.id, new_id)]


async def test_skip_locked_a_second_worker_skips_a_row_another_is_taking_without_waiting(user, db):
    """Worker A has locked the only waiting PDF and hasn't finished its query. Worker B must not take it,
    and must not wait for A either: it gets nothing back straight away."""
    import asyncio

    await upload(user, make_pdf())
    worker_a = await db.acquire()
    try:
        transaction = worker_a.transaction()
        await transaction.start()
        await worker_a.fetchval("SELECT id FROM documents WHERE status = 'queued' FOR UPDATE")  # A holds the row lock
        # Worker B, on another connection. Without SKIP LOCKED this would hang until A finishes.
        assert await asyncio.wait_for(storage.claim_document(), timeout=2) is None
        await transaction.rollback()  # A lets go without taking it
    finally:
        await db.release(worker_a)
    assert await storage.claim_document() is not None  # now it can be taken
