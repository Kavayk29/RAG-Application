"""Phase 5 part 2: retrieval. Rewriting follow-ups, the similarity floor, the token budget, numbering."""

from datetime import datetime, timezone

import pytest

from app import llm, retrieval, storage, worker
from app.config import get_settings
from app.models import Message
from tests.test_embeddings import REFUNDS, pdf_with
from tests.test_worker import upload


@pytest.fixture
def no_floor(monkeypatch):
    """FakeEmbedder's similarities are lower than Gemini's, so tests about search turn the floor off."""
    monkeypatch.setattr(get_settings(), "min_similarity", 0.0)


def msg(role: str, content: str, status: str = "done") -> Message:
    return Message(id=1, role=role, content=content, status=status, created_at=datetime.now(timezone.utc))


HISTORY = [msg("user", "What is the refund policy?"), msg("assistant", "Refunds within 30 days [1].")]


def chunk(id: int, similarity: float, tokens: int = 100, document_id: int = 1) -> dict:
    return {
        "id": id, "document_id": document_id, "filename": "a.pdf", "page_start": 1, "page_end": 1,
        "heading_path": "", "text": f"chunk {id}", "token_count": tokens, "similarity": similarity,
    }


# ---------- rewriting follow-ups ----------

async def test_a_first_question_is_not_rewritten(db):
    fake = llm.FakeTextModel(reply="should not be used")
    llm.use(fake)
    assert await retrieval.rewrite_question("What is the refund policy?", []) == ("What is the refund policy?", False)
    assert fake.calls == []


async def test_a_follow_up_is_rewritten_using_the_chat(db):
    fake = llm.FakeTextModel(reply='"What is the refund policy for EU orders?"\n')
    llm.use(fake)
    assert await retrieval.rewrite_question("what about EU orders?", HISTORY) == (
        "What is the refund policy for EU orders?", True
    )
    [call] = fake.calls
    assert call["model"] == get_settings().rewrite_model
    assert "User: What is the refund policy?" in call["prompt"]
    assert "Assistant: Refunds within 30 days [1]." in call["prompt"]
    assert call["prompt"].endswith("Latest question: what about EU orders?")


async def test_a_failed_or_odd_rewrite_falls_back_to_the_original(db):
    question = "what about EU orders?"
    llm.use(llm.FakeTextModel(fail=TimeoutError()))
    assert await retrieval.rewrite_question(question, HISTORY) == (question, False)
    for bad in ["", "line one\nline two", "x" * 600]:
        llm.use(llm.FakeTextModel(reply=bad))
        assert await retrieval.rewrite_question(question, HISTORY) == (question, False)


async def test_only_recent_finished_messages_are_used_for_the_rewrite(db, monkeypatch):
    monkeypatch.setattr(get_settings(), "rewrite_history_messages", 2)
    fake = llm.FakeTextModel(reply="Q?")
    llm.use(fake)
    history = [msg("user", "old question"), msg("assistant", "old answer"),
               msg("user", "recent question"), msg("assistant", "half an answer", status="failed")]
    await retrieval.rewrite_question("and then?", history)
    prompt = fake.calls[0]["prompt"]
    assert "recent question" in prompt
    assert "old question" not in prompt and "half an answer" not in prompt


# ---------- choosing chunks ----------

def test_sources_are_best_first_numbered_and_within_the_budget():
    chunks = [chunk(1, 0.9, 300), chunk(2, 0.8, 500), chunk(3, 0.7, 150), chunk(4, 0.6, 100)]
    sources = retrieval.pick_sources(chunks, token_budget=600, min_similarity=0.0)
    # 1 fits (300); 2 would go over (800) so it's skipped; 3 and 4 still fit (550).
    assert [(s.n, s.chunk_id) for s in sources] == [(1, 1), (2, 3), (3, 4)]
    assert sum(s.token_count for s in sources) <= 600


def test_weak_matches_are_dropped():
    chunks = [chunk(1, 0.72), chunk(2, 0.51), chunk(3, 0.49), chunk(4, 0.3)]
    assert [s.chunk_id for s in retrieval.pick_sources(chunks, 4000, min_similarity=0.5)] == [1, 2]


def test_a_source_becomes_a_citation():
    [source] = retrieval.pick_sources([chunk(7, 0.9, document_id=3)], 4000, 0.0)
    citation = source.citation()
    assert (citation.n, citation.chunk_id, citation.document_id, citation.filename) == (1, 7, 3, "a.pdf")


# ---------- the whole step ----------

async def test_retrieve_finds_the_right_chunk_and_marks_the_pdf_used(user, db, no_floor):
    document_id = await upload(user, pdf_with(REFUNDS))
    await worker.process_next()
    await db.execute("UPDATE documents SET last_used_at = now() - interval '10 days'")

    result = await retrieval.retrieve(user.id, "How many days do I have to ask for a refund?", [])
    assert result.ready_documents == 1 and result.pending_documents == 0
    assert result.rewritten is False
    assert result.sources[0].n == 1
    assert "Refunds" in result.sources[0].text
    assert result.sources[0].document_id == document_id
    age = await db.fetchval("SELECT now() - last_used_at FROM documents")
    assert age.total_seconds() < 60


async def test_retrieve_searches_with_the_rewritten_question(user, db, no_floor):
    await upload(user, pdf_with(REFUNDS))
    await worker.process_next()
    llm.use(llm.FakeTextModel(reply="When is the office open on weekdays?"))
    result = await retrieval.retrieve(user.id, "and when is it open?", HISTORY)
    assert result.rewritten and result.question == "When is the office open on weekdays?"
    assert "Office" in result.sources[0].text


async def test_retrieve_with_no_ready_pdfs_calls_nothing(user, db):
    fake = llm.FakeTextModel(reply="x")
    llm.use(fake)
    await upload(user, pdf_with(REFUNDS))  # queued, not processed yet
    result = await retrieval.retrieve(user.id, "what about EU orders?", HISTORY)
    assert (result.ready_documents, result.pending_documents, result.sources) == (0, 1, [])
    assert fake.calls == []


async def test_retrieve_only_uses_this_users_pdfs(user, db, no_floor):
    other = await storage.find_or_create_google_user("google-sub-2", None, "Other")
    await upload(other, pdf_with(REFUNDS))
    await worker.process_next()
    result = await retrieval.retrieve(user.id, "refund", [])
    assert result.ready_documents == 0 and result.sources == []

