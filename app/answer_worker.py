"""The answer worker: takes questions from the queue, finds the sources, asks Gemini, saves the answers.

It runs inside the API process (RUN_WORKER_IN_API=true) or with the PDF worker (python -m app.worker).
Each worker answers up to ANSWER_CONCURRENCY chats at the same time, one question per chat.

One answer:
    0. Input guardrail (guards.py), at the same time as steps 1-2: injection or a harmful request gets a
       fixed reply and nothing else runs.
    1. History: a summary of old turns plus the recent ones (history.py).
    2. Retrieval as a LangGraph graph (rag_graph.py): rewrite a follow-up, hybrid search, rerank, chunk check
       (all chunks or none); on a miss, search once more with new wording.
    3. No ready PDFs: a fixed reply, no Gemini call.
    4. Otherwise the prompt (prompt.py), and Gemini's answer streamed to every open page, piece by piece,
       through the output guardrails: Gemini's safety filter, and PII masking (guards.py).
    5. Save the answer with the sources it actually cites, and mark the question done, together.
    6. In the background: the groundedness check (groundedness.py). The user doesn't wait for it.
"""

import asyncio
import logging
import time

import asyncpg
from langsmith import traceable

from app import answers, groundedness, guards, history, live, prompt, rag_graph, tracing
from app.answers import Job
from app.config import get_settings
from app.llm import LLMError, SafetyBlocked, stream_answer

settings = get_settings()
logger = logging.getLogger("app.answer_worker")

UNKNOWN_ERROR = "Something went wrong while answering. Please try again."
DATABASE_ERRORS = (OSError, asyncpg.PostgresError, asyncpg.InterfaceError)
DATABASE_RETRY_SECONDS = 2


# ---------- One question ----------

@traceable(name="question", run_type="chain")
async def answer(job: Job) -> None:
    started = time.perf_counter()
    log = {"message_id": job.message_id, "chat_id": job.chat_id, "attempt": job.attempts,
           "queue_wait_ms": job.queue_wait_ms}

    def write(result: str, **fields) -> None:
        tracing.note(result=result, **log, **fields)  # ids and numbers on the question's trace
        logger.log(logging.INFO if result == "done" else logging.WARNING, "answer",
                   extra={"result": result, "total_ms": round((time.perf_counter() - started) * 1000), **log, **fields})

    if job.attempts > settings.answer_max_attempts:  # earlier workers died while answering it
        return await _fail(job, UNKNOWN_ERROR, write, "WorkerDied")

    await live.publish_started(job.chat_id, job.message_id)
    # The input check runs while history and search run, so it adds no wait. Blocked: their work is thrown away.
    guard = asyncio.create_task(guards.check_input(job.question))
    sources, from_sources = [], False
    try:
        summary, recent = await history.load(job)
        state = await rag_graph.run(job.user_id, job.question, recent)
        check = await guard
        found, sources = state["found"], state["sources"]
        log |= {"found": len(found.sources), "sources": len(sources), "rewritten": found.rewritten,
                "chunk_check": state["reason"], "searches": len(state["queries"]), "input": check.verdict}
        if not check.allowed:
            text, cited, sources = guards.BLOCKED, [], []
            await live.publish(job.chat_id, "piece", job.message_id, text=text)
        elif found.ready_documents == 0:
            text = prompt.STILL_PROCESSING if found.pending_documents else prompt.NO_DOCUMENTS
            await live.publish(job.chat_id, "piece", job.message_id, text=text)
            cited = []
        else:
            rules, turns = prompt.build(job.question, recent, sources, summary)
            pieces: list[str] = []
            masked: dict[str, int] = {}
            try:
                async for piece in guards.mask_stream(stream_answer(rules, turns), masked):
                    if not pieces:
                        log["first_word_ms"] = round((time.perf_counter() - started) * 1000)
                    pieces.append(piece)
                    await live.publish(job.chat_id, "piece", job.message_id, text=piece)
                text = prompt.remove_unknown_citations("".join(pieces), sources)
                cited, from_sources = prompt.cited_sources(text, sources), True
            except SafetyBlocked as blocked:
                # Output moderation. Not retried: the same question would be blocked again. "done" below
                # carries the fixed reply, and the page replaces whatever words it already showed.
                text, cited = guards.OUTPUT_BLOCKED, []
                log["safety_blocked"] = str(blocked)
            if masked:
                log["pii_masked"] = masked  # types and counts only, never the values
        citations = [s.citation() for s in cited]
        answer_id = await answers.complete(job, text, citations)
    except Exception as error:
        known = isinstance(error, LLMError)
        logger.warning("answer broke off", extra={"message_id": job.message_id}, exc_info=not known)
        if job.attempts >= settings.answer_max_attempts:
            return await _fail(job, error.message if known else UNKNOWN_ERROR, write, type(error).__name__)
        delay = settings.answer_retry_base_seconds * 2 ** (job.attempts - 1)
        if await answers.put_back(job, delay_seconds=delay):
            await live.publish(job.chat_id, "reset", job.message_id)  # the page forgets the words so far
        return write("retry", error_type=type(error).__name__)
    finally:
        guard.cancel()  # already finished on the normal path; stops it when the answer broke off or was cancelled

    if answer_id is None:
        return write("dropped", error_type="ClaimLost")  # another worker took over, or the chat was deleted
    write("done", cited=len(citations))
    # Everything is saved. Only now tell the pages. "done" carries the whole answer and its sources,
    # in case a page missed some of the live words.
    await live.publish(
        job.chat_id, "done", job.message_id,
        answer_id=answer_id, text=text, citations=[c.model_dump() for c in citations],
    )
    # Only answers written from sources are checked: the fixed replies and small talk have nothing to check.
    if from_sources and sources and text != prompt.NOT_FOUND:
        groundedness.start(answer_id, text, sources, tracing.current_run_id(), job.question)


async def _fail(job: Job, error: str, write, error_type: str) -> None:
    write("failed", error_type=error_type)
    if await answers.fail(job, error):
        await live.publish(job.chat_id, "failed", job.message_id, error=error)


async def _keep_lease(job: Job) -> None:
    """Renew the lease regularly. Returns when it is lost, so this worker must stop working on the question."""
    while True:
        await asyncio.sleep(settings.lease_seconds / 3)
        try:
            if not await answers.renew_lease(job):
                return
        except DATABASE_ERRORS as error:
            logger.warning("could not renew the lease", extra={"message_id": job.message_id, "error": repr(error)})


async def process(job: Job) -> None:
    """Answer one question while keeping its lease alive."""
    work = asyncio.create_task(answer(job))
    lease = asyncio.create_task(_keep_lease(job))
    try:
        await asyncio.wait({work, lease}, return_when=asyncio.FIRST_COMPLETED)
        if work.done():
            work.result()  # raises if even the error handling failed
        else:
            logger.warning("lease lost, stopping", extra={"message_id": job.message_id})
    except asyncio.CancelledError:  # the worker is shutting down: hand the question to another worker
        work.cancel()
        await asyncio.gather(work, return_exceptions=True)
        if await answers.put_back(job, count_attempt=False):
            await live.publish(job.chat_id, "reset", job.message_id)
        raise
    except Exception:
        # For example, Postgres is down. The lease runs out and the question is picked up again.
        logger.exception("could not save the result", extra={"message_id": job.message_id})
    finally:
        work.cancel()
        lease.cancel()
        await asyncio.gather(work, lease, return_exceptions=True)


# ---------- The loop ----------

async def _listen(wake: asyncio.Event) -> None:
    """Wake up as soon as a question is queued. Without this connection, the regular check still finds it."""
    while True:
        try:
            conn = await asyncpg.connect(settings.database_url)
            try:
                await conn.add_listener(answers.CHANNEL, lambda *_: wake.set())
                while not conn.is_closed():
                    await asyncio.sleep(DATABASE_RETRY_SECONDS)
            finally:
                await conn.close()
        except DATABASE_ERRORS as error:
            logger.warning("lost the queue notifications", extra={"error": repr(error)})
        await asyncio.sleep(DATABASE_RETRY_SECONDS)


async def run(stop: asyncio.Event) -> None:
    """Claim and answer questions until stop is set. Then let the running answers finish, within a time limit."""
    wake = asyncio.Event()
    running: set[asyncio.Task] = set()

    def finished(task: asyncio.Task) -> None:
        running.discard(task)
        wake.set()

    async def wake_on_stop() -> None:
        await stop.wait()
        wake.set()

    helpers = [asyncio.create_task(_listen(wake)), asyncio.create_task(wake_on_stop())]
    logger.info("answer worker started", extra={"concurrency": settings.answer_concurrency})
    try:
        while not stop.is_set():
            wake.clear()  # before looking, so a question that arrives while we look is not missed
            job = None
            if len(running) < settings.answer_concurrency:
                try:
                    job = await answers.claim()
                except DATABASE_ERRORS as error:
                    logger.warning("cannot read the queue", extra={"error": repr(error)})
            if job is not None:
                task = asyncio.create_task(process(job))
                running.add(task)
                task.add_done_callback(finished)
                continue
            try:
                # The regular check also finds questions whose worker died.
                await asyncio.wait_for(wake.wait(), settings.queue_poll_seconds)
            except TimeoutError:
                pass
        if running:
            logger.info("stopping: finishing answers", extra={"running": len(running)})
            await asyncio.wait(running, timeout=20)
        await groundedness.drain(timeout=10)  # checks still running are dropped after that: only a lost score
    finally:
        left = [*running, *helpers]
        for task in left:
            task.cancel()
        await asyncio.gather(*left, return_exceptions=True)
        logger.info("answer worker stopped")
