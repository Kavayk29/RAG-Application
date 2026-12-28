"""Retrieval: from a question to the numbered chunks Gemini will answer from (the "R" in RAG).

    1. Rewrite a follow-up into a self-contained question ("what about EU orders?" becomes
       "What is the refund policy for EU orders?"), so search knows the topic. First questions skip this.
    2. Embed the question (768 numbers).
    3. Hybrid search (storage.search_chunks): the 20 closest in meaning + the 20 sharing the most words,
       merged with Reciprocal Rank Fusion, all in one Postgres query.
    4. Drop weak matches: found by meaning only, with similarity below min_similarity. A chunk the keyword
       search found is kept whatever its similarity: that is the point of keyword search ("Section 4.2b").
    5. Keep the best chunks that fit the token budget.
    6. Number them [1]..[n], so the answer can cite them and we can map each number back.
    7. Mark those PDFs as used, so the 30-day cleanup leaves them alone.

Every message is searched, even "thanks!". Then chunk_check.py checks which of the chunks actually help, and
only those go to the answer (none for small talk).

After step 3, rerank.py reorders the merged chunks with a cross-encoder (Cohere), so step 5 keeps the
most relevant ones first.
"""

import logging
import time
from dataclasses import dataclass

from langsmith import traceable

from app import embeddings, llm, rerank, storage, tracing
from app.config import get_settings
from app.models import Citation, Message

settings = get_settings()
logger = logging.getLogger("app.retrieval")

REWRITE_SYSTEM = """You rewrite the user's latest question so it can be understood without the chat.
Use the chat only to fill in what the question refers to (it, that, the second one, what about X).
If the question already stands on its own, return it unchanged.
Keep the user's language. Do not answer the question.
Return only the rewritten question, on one line, without quotes."""

MAX_REWRITE_CHARS = 500  # a rewrite longer than this is not a question any more: use the original
HISTORY_CHARS_PER_MESSAGE = 1000  # long answers are cut for the rewrite; the start says what they were about


@dataclass
class Source:
    """One chunk chosen for the prompt. `n` is the number the answer cites it by: [1], [2]..."""

    n: int
    chunk_id: int
    document_id: int
    filename: str
    page_start: int
    page_end: int
    heading_path: str
    text: str
    token_count: int
    similarity: float

    def citation(self) -> Citation:
        return Citation(
            n=self.n, chunk_id=self.chunk_id, document_id=self.document_id, filename=self.filename,
            page_start=self.page_start, page_end=self.page_end,
        )


@dataclass
class Retrieval:
    question: str  # what was searched: the rewritten question, or the original
    rewritten: bool
    sources: list[Source]
    ready_documents: int  # PDFs that can be searched
    pending_documents: int  # PDFs still being processed (uploading, queued or processing)


def _history_text(history: list[Message]) -> str:
    lines = []
    for message in history[-settings.rewrite_history_messages :]:
        if message.status != "done":
            continue
        who = "User" if message.role == "user" else "Assistant"
        lines.append(f"{who}: {message.content[:HISTORY_CHARS_PER_MESSAGE]}")
    return "\n".join(lines)


@traceable(name="rewrite_llm", run_type="llm")
async def rewrite_question(question: str, history: list[Message]) -> tuple[str, bool]:
    """(question to search with, whether it was rewritten). Any failure falls back to the original:
    a weaker search is better than no answer."""
    chat = _history_text(history)
    if not chat:  # the first question of a chat has nothing to resolve: no Gemini call
        tracing.note(skipped="no history")
        return question, False
    prompt = f"Chat so far:\n{chat}\n\nLatest question: {question}"
    started = time.perf_counter()
    try:
        text = await llm.complete(settings.rewrite_model, REWRITE_SYSTEM, prompt, max_output_tokens=200)
    except Exception as error:
        logger.warning("rewrite failed, searching with the original question", extra={"error": type(error).__name__})
        return question, False
    rewritten = text.strip().strip('"').strip()
    if not rewritten or len(rewritten) > MAX_REWRITE_CHARS or "\n" in rewritten:
        logger.warning("rewrite unusable, searching with the original question")
        return question, False
    logger.info("question rewritten", extra={"duration_ms": round((time.perf_counter() - started) * 1000)})
    return rewritten, rewritten != question


RETRY_SYSTEM = """A search of the user's PDFs found nothing that answers their question.
Write ONE new search query for the same question, worded differently: use synonyms, the formal terms a
document would use, or the key nouns alone. Keep the user's language. Do not answer the question.
Return only the query, on one line, without quotes."""


@traceable(name="reword_llm", run_type="llm")
async def retry_query(question: str, tried: list[str]) -> str | None:
    """A differently worded search for a question whose search missed, or None if none can be made."""
    prompt = f"Question: {question}\nAlready searched (found nothing useful):\n" + "\n".join(f"- {q}" for q in tried)
    try:
        text = await llm.complete(settings.rewrite_model, RETRY_SYSTEM, prompt, max_output_tokens=100)
    except Exception as error:
        logger.warning("retry query failed", extra={"error": type(error).__name__})
        return None
    query = text.strip().strip('"').strip()
    if not query or "\n" in query or len(query) > MAX_REWRITE_CHARS or query.lower() in {t.lower() for t in tried}:
        return None
    return query


def pick_sources(chunks: list[dict], token_budget: int, min_similarity: float) -> list[Source]:
    """Best-first: skip weak matches; add each chunk that still fits the budget (a big one that doesn't fit
    is skipped, and smaller ones after it can still fit). Numbered in the order chosen, best first."""
    chosen: list[Source] = []
    used = 0
    for chunk in chunks:  # already sorted, best first
        if chunk["similarity"] < min_similarity and chunk.get("keyword_rank") is None:
            continue  # a weak meaning-only match; a later chunk may be a keyword match
        if used + chunk["token_count"] > token_budget:
            continue
        used += chunk["token_count"]
        chosen.append(
            Source(
                n=len(chosen) + 1, chunk_id=chunk["id"], document_id=chunk["document_id"],
                filename=chunk["filename"], page_start=chunk["page_start"], page_end=chunk["page_end"],
                heading_path=chunk["heading_path"], text=chunk["text"], token_count=chunk["token_count"],
                similarity=chunk["similarity"],
            )
        )
    return chosen


async def retrieve(user_id: int, question: str, history: list[Message], search_question: str | None = None) -> Retrieval:
    """Raises if the question can't be embedded (the caller turns that into a failed answer).

    search_question: search with exactly this (a retry's new wording) instead of rewriting the question.
    """
    ready, pending = await storage.document_counts(user_id)
    if ready == 0:  # nothing to search: no rewrite, no embedding call
        return Retrieval(question, False, [], ready, pending)

    if search_question is None:
        search_question, rewritten = await rewrite_question(question, history)
    else:
        rewritten = search_question != question
    started = time.perf_counter()
    vector = await embeddings.embed_query(search_question)
    chunks = await storage.search_chunks(
        user_id, vector, search_question, embeddings.model_name(), limit=settings.search_limit, rrf_k=settings.rrf_k
    )
    chunks = await rerank.rerank(search_question, chunks)
    sources = pick_sources(chunks, settings.context_token_budget, settings.min_similarity)
    await storage.mark_documents_used(user_id, sorted({s.document_id for s in sources}))

    # Numbers only: the question and the chunk text can be personal.
    logger.info(
        "retrieved",
        extra={
            "rewritten": rewritten,
            "found": len(chunks),
            "chosen": len(sources),
            "tokens": sum(s.token_count for s in sources),
            "best_similarity": round(max(c["similarity"] for c in chunks), 3) if chunks else None,
            "by_meaning": sum(c["vector_rank"] is not None for c in chunks),
            "by_words": sum(c["keyword_rank"] is not None for c in chunks),
            "duration_ms": round((time.perf_counter() - started) * 1000),
        },
    )
    return Retrieval(search_question, rewritten, sources, ready, pending)
