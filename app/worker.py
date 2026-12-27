"""The ingestion worker: takes uploaded PDFs off the queue and processes them in the background.

Phase 2: download the PDF from storage, open it with PyMuPDF, check it, mark it ready.
Phase 3: parse it into clean Markdown pages (app/parsing.py), cut those into chunks (app/chunking.py).
Phase 4: embed each chunk with Gemini (app/embeddings.py), then save chunks and vectors together.

The queue is the documents table (status 'queued'). Any number of workers can run at once: claim_document()
uses SKIP LOCKED, so each PDF is taken by exactly one of them.

Runs inside the API (RUN_WORKER_IN_API=true, the default) or on its own:  python -m app.worker
"""

import asyncio
import logging
import time

import pymupdf

from app import chunking, embeddings, files, parsing, storage
from app.config import get_settings
from app.logging_setup import request_context

settings = get_settings()
logger = logging.getLogger("app.worker")


class BadPdf(Exception):
    """A problem with the PDF itself. Trying again won't help, so it fails at once with this message for the user."""


def read_pdf(data: bytes) -> parsing.ParsedDocument:
    """Open the PDF, check it and parse it into clean Markdown pages, or raise BadPdf saying what is wrong.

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
        parsed = parsing.parse_pdf(pdf)
    if parsed.characters == 0 or len(parsed.scanned_pages) == pages:
        if parsed.scanned_pages:
            raise BadPdf("This PDF is a scan, so it has no text we can read. Scanned PDFs aren't supported yet.")
        raise BadPdf("This PDF has no text in it.")
    return parsed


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
        parsed = await asyncio.to_thread(read_pdf, data)
        chunks = await asyncio.to_thread(chunking.chunk_document, parsed.pages)
        # A Gemini error here (a 429 rate limit, a timeout) is a passing problem: nothing is saved, and the
        # except Exception below sends the PDF back to the queue to try again later.
        vectors = await embeddings.embed_documents(chunks, on_batch=lambda done: storage.touch_document(job["id"]))
        saved = await storage.finish_document(
            job["id"], len(parsed.pages), parsed.scanned_pages, parsing.PARSER_VERSION,
            chunks, vectors, embeddings.model_name(),
        )
        if not saved:  # deleted by the user while we worked: nothing to save
            return True
        logger.info(
            "document ready",
            extra={
                "document_id": job["id"],
                "pages": len(parsed.pages),
                "chunks": len(chunks),
                "tokens": sum(chunk.token_count for chunk in chunks),
                "characters": parsed.characters,
                "scanned_pages": len(parsed.scanned_pages),
                "headers_removed": len(parsed.removed_lines),
                "duration_ms": round((time.perf_counter() - started) * 1000),
            },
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
    if not embeddings.enabled():
        logger.warning("worker not started: no GEMINI_API_KEY, so chunks can't be embedded")
        return
    logger.info("worker started", extra={"concurrency": settings.worker_concurrency})
    loops = [_job_loop(stop) for _ in range(settings.worker_concurrency)] + [_cleanup_loop(stop)]
    await asyncio.gather(*loops)
    logger.info("worker stopped")


async def run_answers(stop: asyncio.Event) -> None:
    """The answer worker (answer_worker.py): needs Gemini for both the search and the answer."""
    from app import answer_worker, llm

    if not (embeddings.enabled() and llm.enabled()):
        logger.warning("answer worker not started: no GEMINI_API_KEY")
        return
    await answer_worker.run(stop)


async def _main() -> None:
    """python -m app.worker: run the PDF worker and the answer worker on their own, until Ctrl+C."""
    from app import llm, rerank, tracing
    from app.logging_setup import setup_logging

    setup_logging()
    await storage.connect()
    await files.connect()
    embeddings.connect()
    llm.connect()
    rerank.connect()
    tracing.setup()
    stop = asyncio.Event()
    try:
        await asyncio.gather(run(stop), run_answers(stop))
    except asyncio.CancelledError:
        stop.set()
    finally:
        await storage.disconnect()


if __name__ == "__main__":
    try:
        asyncio.run(_main())
    except KeyboardInterrupt:
        pass
