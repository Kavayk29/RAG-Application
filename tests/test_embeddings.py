"""Phase 4: embeddings (app/embeddings.py), saving vectors with chunks, and searching them with pgvector."""

import math
from types import SimpleNamespace

import pymupdf
import pytest

from app import embeddings, storage, worker
from app.embeddings import DIMENSIONS, FakeEmbedder
from tests.test_worker import status_of, upload


def pdf_with(sections: dict[str, str]) -> bytes:
    """One page per section: a heading and its text."""
    pdf = pymupdf.open()
    for heading, text in sections.items():
        pdf.new_page().insert_htmlbox(pymupdf.Rect(72, 72, 540, 700), f"<h2>{heading}</h2><p>{text}</p>")
    return pdf.tobytes()


REFUNDS = {
    "Refunds": "Customers can request a refund within 30 days of purchase. Refunds are paid back to the card.",
    "Office": "Our office is in Dublin, next to the river, and is open on weekdays from nine to five.",
    "Shipping": "Orders ship within two working days and delivery is free for orders over fifty euro.",
}


async def search(user, question: str, limit: int = 20):
    vector = await embeddings.embed_query(question)
    return await storage.search_chunks(user.id, vector, "", embeddings.model_name(), limit)


# ---------- the embedder ----------

def test_input_formats_follow_googles_task_prefixes():
    assert embeddings.document_input("Report > Refunds", "Text.") == "title: Report > Refunds | text: Text."
    assert embeddings.document_input("", "Text.") == "title: none | text: Text."
    assert embeddings.query_input("Why?") == "task: question answering | query: Why?"


async def test_fake_vectors_are_stable_normalised_and_the_right_size():
    first, again = await FakeEmbedder().embed(["Refunds take five days."]), await FakeEmbedder().embed(["Refunds take five days."])
    assert first == again
    assert len(first[0]) == DIMENSIONS
    assert math.isclose(math.sqrt(sum(v * v for v in first[0])), 1.0)


def gemini_with(embed_content, per_minute: int = 1000):
    """A GeminiEmbedder whose API call is our stub, and whose sleeps are recorded instead of waited."""
    sleeps: list[float] = []

    async def sleep(seconds):
        sleeps.append(seconds)

    embedder = embeddings.GeminiEmbedder.__new__(embeddings.GeminiEmbedder)
    embedder._client = SimpleNamespace(aio=SimpleNamespace(models=SimpleNamespace(embed_content=embed_content)))
    embedder._model = "gemini-embedding-2"
    embedder._limiter = embeddings.RateLimiter(per_minute, sleep=sleep)
    embedder._sleep = sleep
    embedder._max_waits = embeddings.MAX_RATE_LIMIT_WAITS
    embedder.name = "gemini-embedding-2/768"
    return embedder, sleeps


def answer(contents):
    return SimpleNamespace(embeddings=[SimpleNamespace(values=[0.1] * DIMENSIONS) for _ in contents])


def rate_limited(delay: str = "7s"):
    from google.genai import errors

    details = [{"@type": "type.googleapis.com/google.rpc.RetryInfo", "retryDelay": delay}]
    return errors.ClientError(429, {"error": {"code": 429, "message": "quota", "status": "RESOURCE_EXHAUSTED", "details": details}})


async def test_gemini_embedder_sends_one_content_per_text_in_batches():
    calls = []

    async def embed_content(model, contents, config):
        calls.append((model, len(contents), config.output_dimensionality))
        return answer(contents)

    embedder, _ = gemini_with(embed_content)
    done = []

    async def on_batch(count):
        done.append(count)

    vectors = await embedder.embed([f"text {i}" for i in range(120)], on_batch)
    assert len(vectors) == 120
    assert calls == [("gemini-embedding-2", 50, 768), ("gemini-embedding-2", 50, 768), ("gemini-embedding-2", 20, 768)]
    assert done == [50, 100, 120]  # the worker's heartbeat runs after every batch


async def test_gemini_embedder_refuses_a_short_answer():
    async def embed_content(model, contents, config):
        return SimpleNamespace(embeddings=[])  # the API returned fewer vectors than texts

    embedder, _ = gemini_with(embed_content)
    with pytest.raises(RuntimeError):
        await embedder.embed(["a", "b"])


async def test_a_429_waits_the_delay_gemini_asks_for_then_carries_on():
    calls = []

    async def embed_content(model, contents, config):
        calls.append(len(contents))
        if len(calls) == 1:
            raise rate_limited("7s")
        return answer(contents)

    embedder, sleeps = gemini_with(embed_content)
    assert len(await embedder.embed(["a", "b"])) == 2
    assert calls == [2, 2] and sleeps == [8.0]  # 7 s asked, plus 1 s to be safe


async def test_too_many_429s_in_a_row_give_up():
    async def embed_content(model, contents, config):
        raise rate_limited("1s")

    embedder, sleeps = gemini_with(embed_content)
    with pytest.raises(Exception, match="429"):
        await embedder.embed(["a"])
    assert len(sleeps) == embeddings.MAX_RATE_LIMIT_WAITS


async def test_other_errors_are_not_waited_on():
    async def embed_content(model, contents, config):
        raise ValueError("bad request")

    embedder, sleeps = gemini_with(embed_content)
    with pytest.raises(ValueError):
        await embedder.embed(["a"])
    assert sleeps == []


def test_retry_delay_reads_geminis_answer_and_is_capped():
    assert embeddings.retry_delay(rate_limited("57s")) == 58.0
    assert embeddings.retry_delay(rate_limited("600s")) == embeddings.MAX_WAIT_SECONDS
    assert embeddings.retry_delay(ValueError("no")) is None


async def test_the_rate_limiter_waits_once_a_minutes_quota_is_used():
    now = [0.0]
    sleeps = []

    async def sleep(seconds):
        sleeps.append(seconds)
        now[0] += seconds

    limiter = embeddings.RateLimiter(90, clock=lambda: now[0], sleep=sleep)
    await limiter.acquire(50)
    await limiter.acquire(40)  # 90 in this minute: still fine
    assert sleeps == []
    now[0] = 10.0
    await limiter.acquire(50)  # over 90: waits until the first 50 are a minute old
    assert len(sleeps) == 1 and now[0] >= 60


# ---------- the worker saves vectors with the chunks ----------

async def test_every_saved_chunk_has_a_768_number_vector_and_its_model(user, db):
    document_id = await upload(user, pdf_with(REFUNDS))
    await worker.process_next()
    rows = await db.fetch("SELECT embedding, embedding_model FROM chunks WHERE document_id = $1", document_id)
    assert len(rows) == 3
    assert all(len(r["embedding"].to_list()) == DIMENSIONS and r["embedding_model"] == "fake/768" for r in rows)


async def test_an_embedding_error_saves_nothing_and_retries_later(user, db):
    class Failing:
        name = "failing/768"

        async def embed(self, texts, on_batch=None):
            raise RuntimeError("429 RESOURCE_EXHAUSTED")

    embeddings.use(Failing())
    document_id = await upload(user, pdf_with(REFUNDS))
    await worker.process_next()
    row = await status_of(db, document_id)
    assert (row["status"], row["attempts"]) == ("queued", 1)  # back in the queue
    assert await db.fetchval("SELECT count(*) FROM chunks") == 0


async def test_the_worker_does_not_start_without_an_embedder(db):
    import asyncio

    embeddings.use(None)
    await asyncio.wait_for(worker.run(asyncio.Event()), timeout=2)  # returns at once instead of running


# ---------- search ----------

async def test_search_finds_the_chunk_that_answers_the_question(user, db):
    await upload(user, pdf_with(REFUNDS))
    await worker.process_next()
    results = await search(user, "How many days do I have to ask for a refund?")
    assert results[0]["heading_path"] == "Refunds"
    assert results[0]["similarity"] > results[1]["similarity"]
    assert results[0]["filename"] == "notes.pdf" and results[0]["page_start"] == 1


async def test_search_only_ever_returns_this_users_chunks(user, db):
    other = await storage.find_or_create_google_user("google-sub-2", "other@example.com", "Other")
    await upload(other, pdf_with(REFUNDS))
    await worker.process_next()
    assert await search(user, "refund") == []
    assert len(await search(other, "refund")) == 3


async def test_search_respects_the_limit(user, db):
    await upload(user, pdf_with(REFUNDS))
    await worker.process_next()
    assert len(await search(user, "refund", limit=2)) == 2


async def test_chunks_from_another_embedding_model_are_not_compared(user, db):
    await upload(user, pdf_with(REFUNDS))
    await worker.process_next()
    vector = await embeddings.embed_query("refund")
    assert await storage.search_chunks(user.id, vector, "refund", "some-other-model/768") == []


async def test_the_vector_index_exists(db):
    definition = await db.fetchval("SELECT indexdef FROM pg_indexes WHERE indexname = 'chunks_embedding'")
    assert "hnsw" in definition and "vector_cosine_ops" in definition


async def test_embedding_keeps_the_document_alive_for_lost_job_recovery(user, db):
    document_id = await upload(user, pdf_with(REFUNDS))
    seen = []

    class Watching(FakeEmbedder):
        async def embed(self, texts, on_batch=None):
            await db.execute("UPDATE documents SET processing_started_at = now() - interval '1 hour' WHERE id = $1", document_id)
            result = await super().embed(texts, on_batch)  # on_batch is the heartbeat
            seen.append(await db.fetchval("SELECT now() - processing_started_at < interval '1 minute' FROM documents WHERE id = $1", document_id))
            return result

    embeddings.use(Watching())
    await worker.process_next()
    assert seen == [True]
