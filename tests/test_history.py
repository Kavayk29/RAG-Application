"""Phase 5: the history summary. Old turns are folded into a running summary once the chat grows too long."""

from datetime import datetime, timezone

import pytest

from app import answer_worker, answers, history, llm, prompt, storage
from app.config import get_settings
from app.models import Message
from tests.test_answers import fast, ready_pdf  # noqa: F401  (fast: autouse fixture)


def msg(id: int, role: str, content: str, reply_to: int | None = None) -> Message:
    return Message(id=id, role=role, content=content, status="done", reply_to=reply_to,
                   created_at=datetime.now(timezone.utc))


def chat_of(turns: int, words: int = 20) -> list[Message]:
    messages = []
    for i in range(turns):
        q = 10 * (i + 1)
        messages += [msg(q, "user", f"question {i} " + "word " * words), msg(q + 1, "assistant", f"answer {i} " + "word " * words, q)]
    return messages


def test_nothing_is_folded_while_the_history_fits():
    messages = chat_of(2)
    assert history.split(messages, "", budget=1000) == ([], messages)


def test_the_oldest_whole_turns_are_folded_until_half_the_budget():
    messages = chat_of(6)  # about 22 tokens a message, 264 in all
    to_fold, to_keep = history.split(messages, "", budget=200)
    assert to_fold + to_keep == messages
    assert len(to_fold) % 2 == 0  # a question and its answer stay together
    assert to_keep[0].role == "user"
    assert sum(len(m.content.split()) for m in to_keep) <= 100 + len(to_keep) * 2  # roughly half the budget


def test_the_newest_turn_is_always_kept():
    messages = chat_of(1, words=500)
    to_fold, to_keep = history.split(messages, "", budget=10)
    assert to_fold == [] and to_keep == messages


def test_the_summary_goes_after_the_rules():
    rules, _ = prompt.build("Q?", [], [], summary="The user asked about refunds.")
    assert rules.startswith(prompt.RULES)
    assert rules.endswith("Summary of the earlier conversation:\nThe user asked about refunds.")
    assert prompt.build("Q?", [], [])[0] == prompt.RULES


async def long_chat(user, turns: int) -> tuple[int, int]:
    """A chat with `turns` answered questions and one more waiting. Returns (chat id, last question id)."""
    await ready_pdf(user)  # with no PDF the worker gives a fixed reply and never calls Gemini
    chat = await storage.create_chat(user.id)
    for i in range(turns):
        q = await answers.enqueue(user.id, chat.id, f"question {i} " + "word " * 40)
        job = await answers.claim()
        await answers.complete(job, f"answer {i} " + "word " * 40, [])
    return chat.id, await answers.enqueue(user.id, chat.id, "and the latest question?")


@pytest.mark.parametrize("turns", [6])
async def test_a_long_chat_is_summarized_saved_and_sent_with_the_recent_turns(user, db, monkeypatch, turns):
    monkeypatch.setattr(get_settings(), "history_token_budget", 300)
    fake = llm.FakeTextModel(reply="The user asked six questions about words.", answer="Fine.")
    llm.use(fake)
    chat_id, _ = await long_chat(user, turns)

    job = await answers.claim()
    await answer_worker.answer(job)

    summary, until = await storage.chat_summary(chat_id)
    assert summary == "The user asked six questions about words." and until > 0
    [summary_call] = [c for c in fake.calls if c.get("system") == history.SUMMARY_SYSTEM]
    assert "question 0" in summary_call["prompt"]  # the oldest turn was folded
    [answer_call] = [c for c in fake.calls if "turns" in c]
    assert answer_call["system"].endswith("The user asked six questions about words.")
    sent = " ".join(text for _, text in answer_call["turns"])
    assert "question 0" not in sent and f"question {turns - 1}" in sent  # old ones only in the summary


async def test_the_next_question_reuses_the_summary_without_a_new_call(user, db, monkeypatch):
    monkeypatch.setattr(get_settings(), "history_token_budget", 300)
    fake = llm.FakeTextModel(reply="Summary.", answer="Fine.")
    llm.use(fake)
    chat_id, _ = await long_chat(user, 6)
    await answer_worker.answer(await answers.claim())
    calls = len([c for c in fake.calls if c.get("system") == history.SUMMARY_SYSTEM])
    await answers.enqueue(user.id, chat_id, "one more?")
    await answer_worker.answer(await answers.claim())
    assert len([c for c in fake.calls if c.get("system") == history.SUMMARY_SYSTEM]) == calls


async def test_a_failed_summary_still_answers(user, db, monkeypatch):
    monkeypatch.setattr(get_settings(), "history_token_budget", 300)
    chat_id, last = await long_chat(user, 6)

    class SummaryFails(llm.FakeTextModel):
        async def complete(self, model, system, prompt_text, max_output_tokens):
            if system == history.SUMMARY_SYSTEM:
                raise TimeoutError()
            return await super().complete(model, system, prompt_text, max_output_tokens)

    llm.use(SummaryFails(answer="Still fine."))
    await answer_worker.answer(await answers.claim())
    assert (await storage.chat_summary(chat_id)) == ("", 0)
    assert (await storage.list_messages(user.id, chat_id))[-1].content == "Still fine."
