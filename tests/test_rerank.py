"""Phase 6: the reranker reorders the hybrid search's chunks; any failure keeps the search order."""

import httpx
import pytest

from app import rerank, retrieval, storage, worker
from tests.test_hybrid_search import POLICY, ready


def chunk(id: int, text: str) -> dict:
    return {"id": id, "text": text}


CHUNKS = [chunk(1, "office in Dublin"), chunk(2, "opened items can be returned"), chunk(3, "shipping is free")]


async def test_chunks_are_reordered_by_relevance_score():
    fake = rerank.FakeReranker()
    rerank.use(fake)
    ordered = await rerank.rerank("can opened items be returned", CHUNKS)
    assert [c["id"] for c in ordered][0] == 2
    assert ordered[0]["rerank_score"] > ordered[1]["rerank_score"]
    assert fake.calls == [("can opened items be returned", [c["text"] for c in CHUNKS])]  # one call for all


async def test_a_failure_or_no_reranker_keeps_the_search_order():
    for reranker in [None, rerank.FakeReranker(fail=httpx.ConnectTimeout("down"))]:
        rerank.use(reranker)
        assert await rerank.rerank("returned", CHUNKS) == CHUNKS


async def test_one_chunk_needs_no_call():
    fake = rerank.FakeReranker()
    rerank.use(fake)
    assert await rerank.rerank("q", CHUNKS[:1]) == CHUNKS[:1] and fake.calls == []


async def test_cohere_reply_is_mapped_back_by_index(monkeypatch):
    sent = {}

    async def post(url, json):
        sent.update(url=url, body=json)
        return httpx.Response(200, request=httpx.Request("POST", url), json={"results": [
            {"index": 2, "relevance_score": 0.9}, {"index": 0, "relevance_score": 0.4}, {"index": 1, "relevance_score": 0.1},
        ]})

    cohere = rerank.CohereReranker("test-key", "rerank-v3.5", 5, 100)
    monkeypatch.setattr(cohere._client, "post", post)
    assert await cohere.scores("q", ["a", "b", "c"]) == [0.4, 0.1, 0.9]
    assert sent["url"] == rerank.COHERE_RERANK_URL
    assert sent["body"] == {"model": "rerank-v3.5", "query": "q", "documents": ["a", "b", "c"], "top_n": 3}


async def test_cohere_errors_raise_so_rerank_falls_back(monkeypatch):
    async def post(url, json):
        return httpx.Response(429, request=httpx.Request("POST", url))

    cohere = rerank.CohereReranker("test-key", "rerank-v3.5", 5, 100)
    monkeypatch.setattr(cohere._client, "post", post)
    with pytest.raises(httpx.HTTPStatusError):
        await cohere.scores("q", ["a", "b"])
    rerank.use(cohere)
    assert await rerank.rerank("q", CHUNKS) == CHUNKS


async def test_retrieval_uses_the_reranked_order(user, db):
    await ready(user)
    rerank.use(rerank.FakeReranker())
    found = await retrieval.retrieve(user.id, "where is the office in Dublin", [])
    assert "Dublin" in found.sources[0].text
