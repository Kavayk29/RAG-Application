"""Phase 5: chunk_check. After the search, only the chunks that help the message go to the answer."""

import json

from app import answer_worker, answers, chunk_check, llm, storage
from app.retrieval import Source
from tests.test_answers import fast, ready_pdf  # noqa: F401  (fast: autouse fixture)


def source(n: int, text: str) -> Source:
    return Source(n=n, chunk_id=100 + n, document_id=1, filename="policy.pdf", page_start=n, page_end=n,
                  heading_path="", text=text, token_count=10, similarity=0.8)


SOURCES = [source(1, "Refunds within 30 days."), source(2, "Office in Dublin."), source(3, "EU orders: 14 more days.")]


async def test_needed_keeps_every_source(db):
    fake = llm.FakeTextModel(reply=json.dumps({"needed": True}))
    llm.use(fake)
    result = await chunk_check.check("How long are refunds for EU orders?", SOURCES)
    assert result.sources == SOURCES and result.reason == "answers"  # none dropped
    [call] = fake.calls
    assert call["system"] == chunk_check.CHUNK_CHECK_SYSTEM
    assert '<source n="3"' in call["prompt"] and call["prompt"].endswith("Message: How long are refunds for EU orders?")


async def test_small_talk_keeps_nothing(db):
    llm.use(llm.FakeTextModel(reply=json.dumps({"needed": False, "reason": "small_talk"})))
    result = await chunk_check.check("thanks!", SOURCES)
    assert result.sources == [] and result.reason == "small_talk" and not result.worth_retrying


async def test_a_missed_search_is_worth_retrying(db):
    llm.use(llm.FakeTextModel(reply=json.dumps({"needed": False, "reason": "not_found"})))
    result = await chunk_check.check("What is the notice period?", SOURCES)
    assert result.sources == [] and result.worth_retrying


async def test_a_failed_or_odd_grade_keeps_every_source(db):
    for fake in [llm.FakeTextModel(fail=TimeoutError()), llm.FakeTextModel(reply="not json"),
                 llm.FakeTextModel(reply='{"other": 1}'), llm.FakeTextModel(reply='{"needed": "no"}')]:
        llm.use(fake)
        result = await chunk_check.check("Q?", SOURCES)
        assert result.sources == SOURCES and result.reason == "failed"


async def test_no_sources_means_no_grading_call(db):
    fake = llm.FakeTextModel()
    llm.use(fake)
    assert (await chunk_check.check("Q?", [])).sources == [] and fake.calls == []


async def test_thanks_gets_an_answer_without_sources_or_citations(user, db):
    await ready_pdf(user)

    def reply(prompt):  # the chunk checker's call; the rewrite gets the same fake but ignores odd replies
        return json.dumps({"needed": False, "reason": "small_talk"}) if "Message:" in prompt else "thanks!"

    fake = llm.FakeTextModel(reply=reply, answer="You're welcome! [1]")
    llm.use(fake)
    chat = await storage.create_chat(user.id)
    await answers.enqueue(user.id, chat.id, "thanks!")
    await answer_worker.answer(await answers.claim())

    [answer_call] = [c for c in fake.calls if "turns" in c]
    assert "No sources were found" in answer_call["turns"][-1][1]
    reply_message = (await storage.list_messages(user.id, chat.id))[-1]
    assert reply_message.content == "You're welcome!" and reply_message.citations == []
