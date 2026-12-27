"""Reranking: after the hybrid search, a cross-encoder orders the ~20 chunks by relevance to the question.

The searches compare the question with each chunk separately (two vectors, or two word lists). A cross-encoder
reads the question and one chunk together, through every transformer layer, and gives one relevance score.
More accurate, but nothing can be precomputed, so it only reorders the few chunks the searches found.

Model: Cohere rerank-v3.5, a hosted API, so the server loads no model (a local cross-encoder would need
PyTorch and hundreds of MB of RAM). Free trial key: 10 calls a minute, 1,000 a month.

Any failure keeps the search's own order (RRF): a reranker that is down must not stop the answer.
"""

import logging
import time
from typing import Protocol

import httpx
from langsmith import traceable

from app.config import get_settings
from app import tracing
from app.embeddings import RateLimiter

settings = get_settings()
logger = logging.getLogger("app.rerank")

COHERE_RERANK_URL = "https://api.cohere.com/v2/rerank"


class Reranker(Protocol):
    async def scores(self, query: str, documents: list[str]) -> list[float]:
        """One relevance score per document, in the same order (higher = more relevant)."""
        ...


class CohereReranker:
    def __init__(self, api_key: str, model: str, timeout_seconds: float, calls_per_minute: int):
        self._client = httpx.AsyncClient(
            timeout=timeout_seconds, headers={"Authorization": f"Bearer {api_key}"}
        )
        self._model = model
        self._limiter = RateLimiter(calls_per_minute)

    async def scores(self, query: str, documents: list[str]) -> list[float]:
        await self._limiter.acquire(1)  # one call scores all the documents together
        response = await self._client.post(
            COHERE_RERANK_URL,
            json={"model": self._model, "query": query, "documents": documents, "top_n": len(documents)},
        )
        response.raise_for_status()
        result = [0.0] * len(documents)
        for item in response.json()["results"]:  # sorted by score; `index` points back into `documents`
            result[item["index"]] = float(item["relevance_score"])
        return result


class FakeReranker:
    """For tests: scores by how many of the query's words a document contains."""

    def __init__(self, fail: Exception | None = None):
        self.fail = fail
        self.calls: list[tuple[str, list[str]]] = []

    async def scores(self, query: str, documents: list[str]) -> list[float]:
        self.calls.append((query, documents))
        if self.fail:
            raise self.fail
        words = set(query.lower().split())
        return [float(len(words & set(d.lower().split()))) for d in documents]


_reranker: Reranker | None = None


def connect() -> None:
    """Use Cohere if a key is set; without one, chunks keep the search's order."""
    global _reranker
    if settings.cohere_api_key:
        _reranker = CohereReranker(
            settings.cohere_api_key, settings.rerank_model, settings.rerank_timeout_seconds,
            settings.rerank_calls_per_minute,
        )


def use(reranker: Reranker | None) -> None:
    global _reranker
    _reranker = reranker


def enabled() -> bool:
    return _reranker is not None


@traceable(name="rerank", run_type="chain")
async def rerank(query: str, chunks: list[dict]) -> list[dict]:
    """The chunks, most relevant first, each with `rerank_score`. Unchanged if off or on any failure."""
    if _reranker is None or len(chunks) < 2:
        return chunks
    started = time.perf_counter()
    try:
        scores = await _reranker.scores(query, [c["text"] for c in chunks])
        if len(scores) != len(chunks):
            raise ValueError("one score per chunk expected")
    except Exception as error:
        logger.warning("rerank failed, keeping the search order", extra={"error": type(error).__name__})
        return chunks
    scored = [c | {"rerank_score": s} for c, s in zip(chunks, scores)]
    scored.sort(key=lambda c: c["rerank_score"], reverse=True)  # stable: ties keep the RRF order
    tracing.note(order=[c["id"] for c in scored], scores=[round(c["rerank_score"], 3) for c in scored])
    logger.info(
        "reranked",
        extra={
            "chunks": len(chunks),
            "top_moved_from": chunks.index(next(c for c in chunks if c["id"] == scored[0]["id"])) + 1,
            "duration_ms": round((time.perf_counter() - started) * 1000),
        },
    )
    return scored
