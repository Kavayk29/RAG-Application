"""Phase 5 part 4: the question queue, the answer worker, and the live words."""

import asyncio

import pytest

from app import answer_worker, answers, live, llm, storage, worker
from app.config import get_settings
from tests.conftest import client_with, log_in
from tests.test_embeddings import REFUNDS, pdf_with
from tests.test_worker import upload


@pytest.fixture(autouse=True)
def fast(monkeypatch):
    """FakeEmbedder's similarities are lower than Gemini's, so the floor is off; and no real waiting."""
    monkeypatch.setattr(get_settings(), "min_similarity", 0.0)
    monkeypatch.setattr(get_settings(), "answer_retry_base_seconds", 0.0)
    monkeypatch.setattr(live, "QUIET_SECONDS", 1)


async def ready_pdf(user):
    await upload(user, pdf_with(REFUNDS))
    await worker.process_next()


async def ask(session: str, chat_id: int, question: str):
    async with client_with(session) as client:
        return await client.post(f"/chats/{chat_id}/messages", json={"question": question})


async def answer_next() -> answers.Job | None:
    job = await answers.claim()
    if job is not None:
        await answer_worker.answer(job)
    return job


async def collect(chat_id: int, user_id: int, until: str = "done") -> list[tuple[str, dict]]:
    events = []
    async with asyncio.timeout(8):
        async for event, data in live.watch(chat_id, user_id):
            events.append((event, data))
            if event == until:
                return events


# ---------- asking and answering ----------

async def test_a_question_is_queued_answered_and_saved_with_its_citations(user, db):
    await ready_pdf(user)
    llm.use(llm.FakeTextModel(answer="Refunds are possible within 30 days [1]. Also [7]."))
    session = await log_in(user)
    chat = await storage.create_chat(user.id)

    response = await ask(session, chat.id, "How many days do I have for a refund?")
    assert response.status_code == 202
    assert (await storage.get_chat(user.id, chat.id)).title == "How many days do I have for a refund?"
    [question] = await storage.list_messages(user.id, chat.id)
    assert question.status == "waiting"

    await answer_next()
    question, reply = await storage.list_messages(user.id, chat.id)
    assert question.status == "done"
    assert reply.role == "assistant" and reply.reply_to == question.id
    # [7] was never sent: it is taken out of the text and is not a citation.
    assert reply.content == "Refunds are possible within 30 days [1]. Also."
    [citation] = reply.citations
    assert citation.n == 1 and citation.filename == "notes.pdf" and citation.page_start >= 1


async def test_no_pdfs_gets_a_fixed_reply_without_calling_gemini(user, db):
    fake = llm.FakeTextModel()
    llm.use(fake)
    chat = await storage.create_chat(user.id)
    await answers.enqueue(user.id, chat.id, "What is the refund policy?")
    await answer_next()
    reply = (await storage.list_messages(user.id, chat.id))[-1]
    assert reply.content == "Upload a PDF first, then ask me about it."
    assert fake.calls == []


async def test_pdfs_still_processing_get_their_own_reply(user, db):
    await upload(user, pdf_with(REFUNDS))  # queued, not processed
    chat = await storage.create_chat(user.id)
    await answers.enqueue(user.id, chat.id, "What is the refund policy?")
    await answer_next()
    assert (await storage.list_messages(user.id, chat.id))[-1].content.startswith("Your PDFs are still being processed")


# ---------- the queue's rules ----------

async def test_one_question_at_a_time_per_chat_and_the_follow_up_sees_the_answer(user, db):
    await ready_pdf(user)
    seen_turns = []

    def reply(turns):
        seen_turns.append(turns)
        return f"Answer {len(seen_turns)} [1]."

    llm.use(llm.FakeTextModel(answer=reply))
    chat, other_chat = await storage.create_chat(user.id), await storage.create_chat(user.id)
    q1 = await answers.enqueue(user.id, chat.id, "What is the refund policy?")
    q2 = await answers.enqueue(user.id, chat.id, "And how is it paid back?")  # sent before q1 is answered
    q3 = await answers.enqueue(user.id, other_chat.id, "Where is the office?")

    first = await answers.claim()
    assert first.message_id == q1
    second = await answers.claim()
    assert second.message_id == q3  # q2 waits for q1; another chat runs in parallel
    assert await answers.claim() is None

    await answer_worker.answer(first)
    await answer_worker.answer(second)
    third = await answers.claim()
    assert third.message_id == q2
    await answer_worker.answer(third)

    # q2's history held q1 and its answer (without the old [1]).
    history = seen_turns[2][:-1]
    assert history == [("user", "What is the refund policy?"), ("model", "Answer 1.")]
    # Rows were inserted q1, q2, a1, a2; the chat shows each answer after its question.
    contents = [m.content for m in await storage.list_messages(user.id, chat.id)]
    assert contents == ["What is the refund policy?", "Answer 1 [1].", "And how is it paid back?", "Answer 3 [1]."]


async def test_a_worker_that_lost_its_claim_cannot_save(user, db):
    chat = await storage.create_chat(user.id)
    await answers.enqueue(user.id, chat.id, "Q")
    job = await answers.claim()
    await db.execute("UPDATE messages SET claim_token = 'someone-else' WHERE id = $1", job.message_id)
    assert await answers.complete(job, "late answer", []) is None
    assert len(await storage.list_messages(user.id, chat.id)) == 1


async def test_a_lost_worker_s_question_is_taken_over_after_its_lease(user, db):
    chat = await storage.create_chat(user.id)
    await answers.enqueue(user.id, chat.id, "Q")
    job = await answers.claim()
    assert await answers.claim() is None
    await db.execute("UPDATE messages SET lease_until = now() - interval '1 second' WHERE id = $1", job.message_id)
    again = await answers.claim()
    assert again.message_id == job.message_id and again.attempts == 2 and again.token != job.token


async def test_a_broken_answer_is_retried_then_fails_and_pauses_the_chat(user, db):
    await ready_pdf(user)
    llm.use(llm.FakeTextModel(answer="Refunds take thirty days [1].", break_after=2))
    chat = await storage.create_chat(user.id)
    q1 = await answers.enqueue(user.id, chat.id, "What is the refund policy?")
    for _ in range(get_settings().answer_max_attempts):
        await db.execute("UPDATE messages SET available_at = now()")
        assert (await answer_next()).message_id == q1
    [question] = await storage.list_messages(user.id, chat.id)
    assert question.status == "failed" and question.error == llm.LLMError.message

    # A failed question pauses its chat: the next one waits until it is retried or removed.
    await answers.enqueue(user.id, chat.id, "Another question")
    assert await answers.claim() is None

    llm.use(llm.FakeTextModel(answer="Fine now [1]."))
    async with client_with(await log_in(user)) as client:
        assert (await client.post(f"/messages/{q1}/retry")).status_code == 204
        assert (await client.post(f"/messages/{q1}/retry")).status_code == 404  # not failed any more
    assert (await answer_next()).message_id == q1
    assert (await storage.list_messages(user.id, chat.id))[1].content == "Fine now [1]."


async def test_a_waiting_question_can_be_removed(user, db):
    chat = await storage.create_chat(user.id)
    q1 = await answers.enqueue(user.id, chat.id, "Q1")
    async with client_with(await log_in(user)) as client:
        assert (await client.delete(f"/messages/{q1}")).status_code == 204
        assert (await client.delete(f"/messages/{q1}")).status_code == 404
    assert await storage.list_messages(user.id, chat.id) == []


# ---------- the API's checks ----------

async def test_questions_are_checked_before_they_are_queued(user, db, monkeypatch):
    session = await log_in(user)
    chat = await storage.create_chat(user.id)
    assert (await ask(session, chat.id, "   ")).status_code == 400
    assert (await ask(session, chat.id, "x" * 2001)).status_code == 413
    assert (await ask(session, 999, "Q?")).status_code == 404
    monkeypatch.setattr(get_settings(), "queue_max_per_user", 1)
    assert (await ask(session, chat.id, "Q1?")).status_code == 202
    assert (await ask(session, chat.id, "Q2?")).status_code == 429


async def test_another_user_can_neither_ask_in_nor_watch_a_chat(user, db):
    other = await storage.find_or_create_google_user("google-sub-2", None, "Other")
    theirs = await storage.create_chat(other.id)
    session = await log_in(user)
    assert (await ask(session, theirs.id, "Q?")).status_code == 404
    async with client_with(session) as client:
        assert (await client.get(f"/chats/{theirs.id}/events")).status_code == 404
    assert await storage.list_messages(other.id, theirs.id) == []


async def test_asking_needs_gemini(user, db):
    llm.use(None)
    chat = await storage.create_chat(user.id)
    assert (await ask(await log_in(user), chat.id, "Q?")).status_code == 503


# ---------- live words ----------

async def test_open_pages_get_a_snapshot_then_the_words_live(user, db):
    await ready_pdf(user)
    llm.use(llm.FakeTextModel(answer="Refunds take thirty days [1]."))
    chat = await storage.create_chat(user.id)
    await answers.enqueue(user.id, chat.id, "What is the refund policy?")

    tabs = [asyncio.create_task(collect(chat.id, user.id)) for _ in range(2)]  # two tabs on the same chat
    await asyncio.sleep(0.2)
    await answer_next()
    for events in await asyncio.gather(*tabs):
        assert events[0][0] == "snapshot"
        assert "".join(d["text"] for e, d in events if e == "piece") == "Refunds take thirty days [1]."
        done = events[-1][1]
        assert done["text"] == "Refunds take thirty days [1]." and done["citations"][0]["n"] == 1


async def test_a_deleted_chat_ends_the_live_stream(user, db):
    chat = await storage.create_chat(user.id)
    tab = asyncio.create_task(collect(chat.id, user.id, until="deleted"))
    await asyncio.sleep(0.2)
    async with client_with(await log_in(user)) as client:
        assert (await client.delete(f"/chats/{chat.id}")).status_code == 204
    assert (await tab)[-1][0] == "deleted"


async def test_the_worker_loop_answers_as_soon_as_a_question_arrives(user, db):
    await ready_pdf(user)
    llm.use(llm.FakeTextModel(answer="Within thirty days [1]."))
    chat = await storage.create_chat(user.id)
    stop = asyncio.Event()
    loop = asyncio.create_task(answer_worker.run(stop))
    try:
        tab = asyncio.create_task(collect(chat.id, user.id))
        await asyncio.sleep(0.3)  # the worker is listening for new questions
        assert (await ask(await log_in(user), chat.id, "What is the refund policy?")).status_code == 202
        events = await tab
        assert events[-1][1]["text"] == "Within thirty days [1]."
    finally:
        stop.set()
        await asyncio.wait_for(loop, 5)
