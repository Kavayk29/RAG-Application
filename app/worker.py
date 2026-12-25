"""The ingestion worker: takes uploaded PDFs off the queue and processes them in the background.

Phase 2: download the PDF from storage, open it with PyMuPDF, check it, count its pages, mark it ready.
Phase 3 adds reading the text and cutting it into chunks; Phase 4 adds embeddings.

The queue is the documents table (status 'queued'). Any number of workers can run at once: claim_document()
uses SKIP LOCKED, so each PDF is taken by exactly one of them.

Runs inside the API (RUN_WORKER_IN_API=true, the default) or on its own:  python -m app.worker
"""

import asyncio
import logging
import time

import pymupdf

from app import files, storage
from app.config import get_settings
from app.logging_setup import request_context

settings = get_settings()
logger = logging.getLogger("app.worker")


class BadPdf(Exception):
    """A problem with the PDF itself. Trying again won't help, so it fails at once with this message for the user."""


def inspect_pdf(data: bytes) -> int:
    """Open the PDF and return its page count, or raise BadPdf saying what is wrong.

    PyMuPDF is not async and parsing is CPU work, so this runs in a worker thread (asyncio.to_thread).
    """
    try:
        pdf = pymupdf.open(stream=data, filetype="pdf")
    except (pymupdf.FileDataError, RuntimeError):
        raise BadPdf("This file looks damaged and can't be opened. Try exporting it as a PDF again.") from None
    with pdf:
        if pdf.needs_pass:
            raise BadPdf("This PDF is password-protected. Remove the password and upload it again.")
        pages = pdf.page_count
    if pages == 0:
        raise BadPdf("This PDF has no pages.")
    if pages > settings.max_pdf_pages:
        raise BadPdf(f"This PDF has {pages} pages. The limit is {settings.max_pdf_pages}.")
    return pages


async def process_next() -> bool:
    """Process one waiting PDF. Returns False when nothing was waiting."""
    job = await storage.claim_document()
    if job is None:
        return False
    # Every log line for this PDF carries the same id, so one search shows its whole path through the worker.
    token = request_context.set({"request_id": f"document-{job['id']}", "user_id": job["user_id"]})
    started = time.perf_counter()
    try:
        data = await files.get(job["storage_key"])
        pages = await asyncio.to_thread(inspect_pdf, data)
        await storage.finish_document(job["id"], pages)
        logger.info(
            "document ready",
            extra={"document_id": job["id"], "pages": pages, "duration_ms": round((time.perf_counter() - started) * 1000)},
        )
    except BadPdf as problem:
        await storage.fail_document(job["id"], str(problem))
        logger.info("document failed", extra={"document_id": job["id"], "reason": "bad_pdf"})
    except FileNotFoundError:
        if await storage.document_exists(job["id"]):  # the row is there but its file isn't
            await storage.fail_document(job["id"], "The file is missing from storage. Delete this PDF and upload it again.")
            logger.error("document file missing", extra={"document_id": job["id"]})
        # Otherwise the user deleted it while it was being processed: nothing left to do.
    except Exception:
        # A passing problem (storage or network). Try again later, waiting longer after each try.
        if job["attempts"] >= settings.max_attempts:
            await storage.fail_document(
                job["id"], f"Couldn't process this PDF after {settings.max_attempts} tries. Delete it and upload it again."
            )
        else:
            await storage.retry_document_later(job["id"], delay_seconds=30 * job["attempts"])
        logger.exception("document processing error", extra={"document_id": job["id"], "attempt": job["attempts"]})
    finally:
        request_context.reset(token)
    return True


async def recover_lost() -> None:
    """Give PDFs left "processing" by a crashed worker another try (or fail them after max_attempts)."""
    if recovered := await storage.recover_lost_documents(settings.processing_timeout_seconds, settings.max_attempts):
        logger.info("recovered lost documents", extra={"recovered": recovered})


async def delete_old_documents() -> None:
    """The 30-day rule, plus uploads abandoned mid-way. File first, then row: a file is never left without its row."""
    deleted = 0
    for row in await storage.documents_to_clean_up(settings.retention_days):
        try:
            if row["storage_key"]:
                await files.delete(row["storage_key"])
            await storage.delete_document_row(row["id"])
            deleted += 1
        except Exception:  # leave the row, so the next run tries again
            logger.exception("cleanup could not delete a document", extra={"document_id": row["id"]})
    logger.info("cleanup", extra={"deleted": deleted})


async def _job_loop(stop: asyncio.Event) -> None:
    """Process PDFs one after another; when none is waiting, sleep a little (or until told to stop)."""
    while not stop.is_set():
        try:
            if await process_next():
                continue  # there may be more waiting: look again straight away
        except Exception:  # e.g. the database is briefly unreachable; never let the loop die
            logger.exception("worker loop error")
        try:
            await asyncio.wait_for(stop.wait(), timeout=settings.worker_poll_seconds)
        except TimeoutError:
            pass


async def _cleanup_loop(stop: asyncio.Event) -> None:
    """Every minute: look for lost PDFs. Every cleanup_interval_seconds: delete old ones."""
    last_cleanup = 0.0
    while not stop.is_set():
        try:
            await recover_lost()
            if time.monotonic() - last_cleanup >= settings.cleanup_interval_seconds:
                await delete_old_documents()
                last_cleanup = time.monotonic()
        except Exception:
            logger.exception("cleanup error")
        try:
            await asyncio.wait_for(stop.wait(), timeout=60)
        except TimeoutError:
            pass


async def run(stop: asyncio.Event) -> None:
    """Run worker_concurrency job loops and the cleanup loop until stop is set.

    On stop, a PDF already being processed is finished first, so nothing is left half-done.
    """
    if not files.enabled():
        logger.warning("worker not started: file storage is not set up")
        return
    logger.info("worker started", extra={"concurrency": settings.worker_concurrency})
    loops = [_job_loop(stop) for _ in range(settings.worker_concurrency)] + [_cleanup_loop(stop)]
    await asyncio.gather(*loops)
    logger.info("worker stopped")


async def _main() -> None:
    """python -m app.worker: run the worker on its own, until Ctrl+C."""
    from app.logging_setup import setup_logging

    setup_logging()
    await storage.connect()
    await files.connect()
    stop = asyncio.Event()
    try:
        await run(stop)
    except asyncio.CancelledError:
        stop.set()
    finally:
        await storage.disconnect()


if __name__ == "__main__":
    try:
        asyncio.run(_main())
    except KeyboardInterrupt:
        pass
