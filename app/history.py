"""Chat history for the answer call: a running summary of old turns, plus the recent turns word for word.

When the recent turns grow past history_token_budget, the oldest turns are folded into the summary with one
short Gemini call, until they are back under half the budget. Trimming to half (not just under the limit)
means the next summary is needed only after several more turns, not on every question.
(The same method as the LLM Gateway.)

Postgres keeps every message, so the user can still read the folded ones. Only Gemini sees them as a summary.
"""

import logging
from itertools import groupby

from langsmith import traceable

from app import guards, llm, storage
from app.answers import Job
from app.chunking import count_tokens
from app.config import get_settings
from app.models import Message

settings = get_settings()
logger = logging.getLogger("app.history")

SUMMARY_SYSTEM = """You maintain the running summary of a chat between a user and an assistant that answers
questions about the user's PDFs.
Write the updated summary. Keep facts that may matter later: what the user asked about, names, numbers,
dates, decisions and open questions. Drop greetings and small talk. Write in the third person
("The user asked ..."). Do not include citation numbers like [1]."""


def _turn(message: Message) -> int:
    """A question and its answer share one turn number: the question's id."""
    return message.reply_to or message.id


def _tokens(messages: list[Message]) -> int:
    return sum(count_tokens(m.content) for m in messages)


def split(messages: list[Message], summary: str, budget: int) -> tuple[list[Message], list[Message]]:
    """(to_fold, to_keep). Nothing is folded while the summary and messages fit the budget. Otherwise the
    oldest whole turns (question + answer together) are folded until they fit half the budget.
    The newest turn is always kept."""
    if count_tokens(summary) + _tokens(messages) <= budget:
        return [], messages
    turns = [list(group) for _, group in groupby(messages, key=_turn)]
    target = budget // 2
    to_fold: list[Message] = []
    while len(turns) > 1 and count_tokens(summary) + _tokens([m for t in turns for m in t]) > target:
        to_fold.extend(turns.pop(0))
    return to_fold, [m for t in turns for m in t]


@traceable(name="summary_llm", run_type="llm")
async def summarize(old_summary: str, messages: list[Message]) -> str:
    transcript = "\n".join(f"{'User' if m.role == 'user' else 'Assistant'}: {m.content}" for m in messages)
    prompt = (
        f"Current summary (may be empty):\n{old_summary or '(empty)'}\n\n"
        f"Older messages to add to it:\n{transcript}\n\n"
        f"Keep the summary under {settings.summary_max_tokens * 3 // 4} words."
    )
    text = await llm.complete(settings.rewrite_model, SUMMARY_SYSTEM, prompt, settings.summary_max_tokens)
    return text.strip()


@traceable(name="history", run_type="chain")
async def load(job: Job) -> tuple[str, list[Message]]:
    """(summary, recent messages) for this question: everything finished before it in the chat."""
    summary, until = await storage.chat_summary(job.chat_id)
    recent = [m for m in await storage.history_before(job.chat_id, job.message_id) if _turn(m) > until]
    # A blocked turn is left out with its question: the jailbreak text must not reach the next rewrite or answer.
    blocked = {_turn(m) for m in recent if m.role == "assistant" and m.content in guards.FIXED_REPLIES}
    recent = [m for m in recent if _turn(m) not in blocked]
    to_fold, to_keep = split(recent, summary, settings.history_token_budget)
    if not to_fold:
        return summary, recent
    try:
        new_summary = await summarize(summary, to_fold)
    except Exception as error:
        # Still answer: the recent turns go as they are, and prompt.py drops the oldest that don't fit.
        logger.warning("summary failed, answering without it", extra={"error": type(error).__name__})
        return summary, recent
    if not new_summary:
        return summary, recent
    await storage.save_chat_summary(job.chat_id, new_summary, _turn(to_fold[-1]), job.message_id, job.token)
    logger.info("history summarized", extra={"chat_id": job.chat_id, "folded": len(to_fold)})
    return new_summary, to_keep
