"""Phase 9 part 2: the groundedness check (LLM-as-judge after the answer, in the background)."""

import json

import pytest

from app import groundedness, llm, storage
from app.config import get_settings
from app.retrieval import Source
from tests.test_answers import answer_next, ask, ready_pdf
from tests.conftest import log_in


def source(n: int, text: str) -> Source:
    return Source(n=n, chunk_id=n, document_id=1, filename="notes.pdf", page_start=1, page_end=1,
                  heading_path="", text=text, token_count=10, similarity=0.9)


def claims(*pairs: tuple[str, bool]) -> str:
    return json.dumps({"claims": [{"claim": c, "supported": s} for c, s in pairs]})


@pytest.fixture
def check_on(monkeypatch):
    monkeypatch.setattr(get_settings(), "groundedness_check", True)


# ---------- the judge ----------

async def test_the_score_is_supported_claims_over_all_claims(db):
    model = llm.FakeTextModel(reply=claims(("Kavay used Python", True), ("for 2 years", False)))
    llm.use(model)
    check = await groundedness.judge("Kavay used Python [1] for 2 years.", [source(1, "Skills: Python, SQL")])
    assert check.claims == 2 and check.supported == 1 and check.score == 0.5
    assert check.unsupported == ["for 2 years"]
    # The judge sees the sources and the answer, and uses its own model.
    [call] = model.calls
    assert "Skills: Python, SQL" in call["prompt"] and "for 2 years" in call["prompt"]
    assert call["model"] == get_settings().fallback_model  # no Groq in tests: the Gemini fallback judges


async def test_nothing_to_check_gives_no_score(db):
    model = llm.FakeTextModel(reply=claims())
    llm.use(model)
    assert await groundedness.judge("Some answer.", []) is None  # no sources: no call at all
    assert model.calls == []
    assert await groundedness.judge("You're welcome!", [source(1, "text")]) is None  # no claims


@pytest.mark.parametrize("reply", ["not json", '{"claims": "x"}', '{"claims": [{"claim": "a"}]}', '{}'])
async def test_a_broken_judge_gives_no_score_and_does_not_raise(db, reply):
    llm.use(llm.FakeTextModel(reply=reply))
    assert await groundedness.judge("An answer [1].", [source(1, "text")]) is None


async def test_a_failing_model_gives_no_score(db):
    llm.use(llm.FakeTextModel(fail=TimeoutError()))
    assert await groundedness.judge("An answer [1].", [source(1, "text")]) is None


# ---------- after a real answer ----------

def judge_or_grade(prompt: str) -> str:
    """One fake model serves the chunk checker (JSON 'needed') and the judge (JSON 'claims')."""
    if "Answer:\n" in prompt:
        return claims(("Refunds are possible within 30 days", True), ("Refunds are instant", False))
    return json.dumps({"needed": True, "reason": "answers"})


async def test_an_answer_is_checked_in_the_background_and_saved(user, db, check_on):
    await ready_pdf(user)
    llm.use(llm.FakeTextModel(reply=judge_or_grade, answer="Refunds are possible within 30 days [1]."))
    session = await log_in(user)
    chat = await storage.create_chat(user.id)
    await ask(session, chat.id, "How many days do I have for a refund?")

    await answer_next()
    await groundedness.drain()
    _, reply = await storage.list_messages(user.id, chat.id)
    row = await db.fetchrow("SELECT * FROM answer_checks WHERE answer_id = $1", reply.id)
    assert row["score"] == 0.5 and row["claims"] == 2 and row["supported"] == 1
    assert json.loads(row["unsupported"]) == ["Refunds are instant"]

    # Deleting the chat deletes the check too: it holds the user's text.
    await storage.delete_chat(user.id, chat.id)
    assert await db.fetchval("SELECT count(*) FROM answer_checks") == 0


async def test_small_talk_and_fixed_replies_are_not_checked(user, db, check_on):
    session = await log_in(user)
    chat = await storage.create_chat(user.id)
    await ask(session, chat.id, "hi")  # no PDFs: the fixed reply
    await answer_next()

    await ready_pdf(user)
    small_talk = json.dumps({"needed": False, "reason": "small_talk"})
    model = llm.FakeTextModel(reply=lambda p: claims(("x", False)) if "Answer:\n" in p else small_talk,
                              answer="You're welcome!")
    llm.use(model)
    await ask(session, chat.id, "thanks!")
    await answer_next()
    await groundedness.drain()

    assert await db.fetchval("SELECT count(*) FROM answer_checks") == 0
    assert not any("Answer:\n" in c.get("prompt", "") for c in model.calls)  # the judge was never called


async def test_the_check_is_off_when_the_setting_is_off(user, db):
    await ready_pdf(user)
    model = llm.FakeTextModel(reply=judge_or_grade, answer="Refunds are possible within 30 days [1].")
    llm.use(model)
    session = await log_in(user)
    chat = await storage.create_chat(user.id)
    await ask(session, chat.id, "How many days do I have for a refund?")
    await answer_next()
    await groundedness.drain()
    assert await db.fetchval("SELECT count(*) FROM answer_checks") == 0


async def test_the_judge_sees_the_question_as_context(db):
    fake = llm.FakeTextModel(reply='{"claims": []}')
    llm.use(fake)
    await groundedness.judge("The gift is over EUR 75 [1].", [source(1, "Gifts up to EUR 75")], "My gift is worth EUR 120")
    sent = fake.calls[-1]
    assert "My gift is worth EUR 120" in str(sent) and "context, not a source" in str(sent)
