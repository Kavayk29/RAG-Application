"""Embeddings: turn text into 768 numbers that capture its meaning, so search can compare meanings.

Model: gemini-embedding-2 at 768 dimensions (Google recommends 768, 1536 or 3072; 768 is a quarter of the
storage of the default 3072 for little loss in quality). It normalises vectors itself, so cosine works directly.

Task prefixes tell the model what each text is (Google's recommended format for gemini-embedding-2):
    chunk:     "title: Acme Report > 3 Refunds | text: Customers can request..."
    question:  "task: question answering | query: How long do refunds take?"

Rate limits: Gemini's free tier allows 100 embedded TEXTS per minute, and every chunk in a batch counts as
one. Batching saves round trips, not quota. So we pace ourselves (RateLimiter, 90 a minute by default),
and when Gemini still answers 429 we wait the delay it asks for and carry on, instead of failing the PDF.
The limiter lives in this process: several worker processes would need a shared one (in Redis).

Tests and CI have no Gemini key, so they use FakeEmbedder: stable made-up vectors built from the words of
the text, so texts that share words still come out close. Same idea as the in-memory file store.
"""

import asyncio
import collections
import hashlib
import logging
import math
import re
import time
from collections.abc import Awaitable, Callable

from langsmith import traceable
from typing import Protocol

from app.config import get_settings

settings = get_settings()
logger = logging.getLogger("app.embeddings")

DIMENSIONS = 768  # must match vector(768) in storage.py
BATCH_SIZE = 50  # texts per request: few round trips per PDF, each small enough to retry cheaply
MAX_RATE_LIMIT_WAITS = 5  # 429s in a row before giving up (the worker then retries the PDF later)
MAX_WAIT_SECONDS = 90  # never wait longer than this for one 429

OnBatch = Callable[[int], Awaitable[None]]  # called after each batch with how many texts are done


class RateLimiter:
    """At most `per_minute` texts in any 60 seconds (a sliding window). acquire(n) waits until n more fit."""

    def __init__(self, per_minute: int, clock=time.monotonic, sleep=asyncio.sleep):
        self.per_minute = per_minute
        self._sent: collections.deque[tuple[float, int]] = collections.deque()  # (when, how many texts)
        self._clock, self._sleep = clock, sleep
        self._lock = asyncio.Lock()  # two job loops share it: one waits while the other sends

    async def acquire(self, count: int) -> None:
        count = min(count, self.per_minute)
        async with self._lock:
            while True:
                now = self._clock()
                while self._sent and now - self._sent[0][0] >= 60:
                    self._sent.popleft()
                used = sum(n for _, n in self._sent)
                if used + count <= self.per_minute:
                    self._sent.append((now, count))
                    return
                await self._sleep(60 - (now - self._sent[0][0]) + 0.1)  # until the oldest send leaves the window


def retry_delay(error: Exception) -> float | None:
    """For a 429, the seconds Gemini asks us to wait ("retryDelay": "57s"); None for any other error."""
    if getattr(error, "code", None) != 429:
        return None
    details = (getattr(error, "details", None) or {}).get("error", {}).get("details", [])
    for detail in details:
        if str(detail.get("@type", "")).endswith("RetryInfo"):
            match = re.match(r"([\d.]+)s", str(detail.get("retryDelay", "")))
            if match:
                return min(float(match.group(1)) + 1, MAX_WAIT_SECONDS)
    return 30.0  # a 429 without a delay: wait a fair while


def document_input(heading_path: str, body: str) -> str:
    return f"title: {heading_path or 'none'} | text: {body}"


def query_input(question: str) -> str:
    return f"task: question answering | query: {question}"


class Embedder(Protocol):
    name: str  # saved on each chunk: vectors from different models can't be compared

    async def embed(self, texts: list[str], on_batch: OnBatch | None = None) -> list[list[float]]: ...


class GeminiEmbedder:
    def __init__(self, api_key: str, model: str, texts_per_minute: int, sleep=asyncio.sleep,
                 max_waits: int = MAX_RATE_LIMIT_WAITS):
        from google import genai  # imported here: tests never need it

        self._client = genai.Client(api_key=api_key)
        self._model = model
        self._limiter = RateLimiter(texts_per_minute, sleep=sleep)
        self._max_waits = max_waits
        self._sleep = sleep
        self.name = f"{model}/{DIMENSIONS}"

    async def embed(self, texts: list[str], on_batch: OnBatch | None = None) -> list[list[float]]:
        vectors: list[list[float]] = []
        size = min(BATCH_SIZE, self._limiter.per_minute)
        for start in range(0, len(texts), size):
            batch = texts[start : start + size]
            vectors.extend(await self._embed_batch(batch))
            if on_batch:
                await on_batch(len(vectors))
        return vectors

    async def _embed_batch(self, batch: list[str]) -> list[list[float]]:
        from google.genai import types

        for waits in range(self._max_waits + 1):
            await self._limiter.acquire(len(batch))
            try:
                result = await self._client.aio.models.embed_content(
                    model=self._model,
                    # One Content per text: gemini-embedding-2 would otherwise merge a list into ONE embedding.
                    contents=[types.Content(parts=[types.Part(text=text)]) for text in batch],
                    config=types.EmbedContentConfig(output_dimensionality=DIMENSIONS),
                )
            except Exception as error:
                delay = retry_delay(error)
                if delay is None or waits == self._max_waits:
                    raise
                logger.warning("embedding rate limited, waiting", extra={"wait_seconds": delay, "texts": len(batch)})
                await self._sleep(delay)
                continue
            if len(result.embeddings) != len(batch):
                raise RuntimeError(f"asked for {len(batch)} embeddings, got {len(result.embeddings)}")
            return [embedding.values for embedding in result.embeddings]
        raise AssertionError("unreachable")


class FakeEmbedder:
    """Stable vectors from the words of a text: no network, same input gives the same output."""

    name = f"fake/{DIMENSIONS}"

    async def embed(self, texts: list[str], on_batch: OnBatch | None = None) -> list[list[float]]:
        vectors = [self._vector(text) for text in texts]
        if on_batch:
            await on_batch(len(vectors))
        return vectors

    @staticmethod
    def _vector(text: str) -> list[float]:
        vector = [0.0] * DIMENSIONS
        # Only the text itself counts, not the "title: ... | text:" or "task: ... | query:" labels.
        text = re.sub(r"^(title: .*? \| text: |task: .*? \| query: )", "", text)
        for word in re.findall(r"[a-z0-9]+", text.lower()):
            word = word[:5]  # crude stemming: "refund", "refunds", "refunded" count as one word
            digest = hashlib.sha256(word.encode()).digest()
            vector[int.from_bytes(digest[:4], "big") % DIMENSIONS] += 1.0
        length = math.sqrt(sum(v * v for v in vector)) or 1.0
        return [v / length for v in vector]


_embedder: Embedder | None = None
# Questions get their own embedder and limiter. Sharing the PDF one would make a question wait behind a big
# PDF's batches for up to a minute. Together they stay under the free tier's 100 texts a minute.
_query_embedder: Embedder | None = None


def connect() -> None:
    """Pick the embedder at start-up: Gemini when a key is set."""
    global _embedder, _query_embedder
    if settings.gemini_api_key:
        _embedder = GeminiEmbedder(settings.gemini_api_key, settings.embedding_model, settings.embedding_texts_per_minute)
        _query_embedder = GeminiEmbedder(
            settings.gemini_api_key, settings.embedding_model, settings.query_texts_per_minute, max_waits=1
        )
        logger.info("embeddings ready", extra={"model": _embedder.name})
    else:
        _embedder = _query_embedder = None
        logger.warning("GEMINI_API_KEY is not set: PDFs can't be embedded, so the worker won't start")


def use(embedder: Embedder | None) -> None:
    """Swap the embedder (tests use FakeEmbedder), for PDFs and questions alike."""
    global _embedder, _query_embedder
    _embedder = _query_embedder = embedder


def enabled() -> bool:
    return _embedder is not None


def model_name() -> str:
    if _embedder is None:
        raise RuntimeError("no embedder configured")
    return _embedder.name


async def embed_documents(chunks: list, on_batch: OnBatch | None = None) -> list[list[float]]:
    """One vector per chunk, in the same order. on_batch runs after each batch (the worker's heartbeat).

    Raises on any API error that waiting can't fix: the worker then retries the PDF later.
    """
    if _embedder is None:
        raise RuntimeError("no embedder configured")
    texts = []
    for chunk in chunks:
        body = chunk.text[len(chunk.heading_path) + 2 :] if chunk.heading_path else chunk.text
        texts.append(document_input(chunk.heading_path, body))
    return await _embedder.embed(texts, on_batch)


@traceable(name="embed_query", run_type="embedding")
async def embed_query(question: str) -> list[float]:
    if _query_embedder is None:
        raise RuntimeError("no embedder configured")
    [vector] = await _query_embedder.embed([query_input(question)])
    return vector
