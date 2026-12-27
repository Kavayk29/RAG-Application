"""Phase 6: hybrid search. Meaning (pgvector) + exact words (Postgres full text), merged with RRF."""

from app import embeddings, retrieval, storage, worker
from tests.test_embeddings import pdf_with
from tests.test_worker import upload

POLICY = {
    "Returns": "Opened items can be returned within 14 days under clause ZX-4471 of the store policy.",
    "Office": "Our office is in Dublin, next to the river, and is open on weekdays from nine to five.",
    "Shipping": "Orders ship within two working days and delivery is free for orders over fifty euro.",
}


async def hybrid(user, question: str, limit: int = 20):
    vector = await embeddings.embed_query(question)
    return await storage.search_chunks(user.id, vector, question, embeddings.model_name(), limit)


async def ready(user, sections=POLICY):
    await upload(user, pdf_with(sections))
    await worker.process_next()


async def test_a_word_match_is_found_by_the_keyword_search(user, db):
    await ready(user)
    rows = await hybrid(user, "what does ZX-4471 say?")
    [returns] = [r for r in rows if "ZX-4471" in r["text"]]
    assert returns["keyword_rank"] == 1  # the only chunk with those words
    assert returns["vector_rank"] is not None  # every chunk is in the meaning list (only 3 here)
    assert rows[0]["id"] == returns["id"]  # in both lists, so it wins the merge


async def test_rrf_adds_one_point_per_list(user, db):
    await ready(user)
    rows = await hybrid(user, "office in Dublin")
    for r in rows:
        expected = sum(1 / (60 + rank) for rank in (r["vector_rank"], r["keyword_rank"]) if rank is not None)
        assert abs(r["rrf"] - expected) < 1e-9
    assert [r["rrf"] for r in rows] == sorted((r["rrf"] for r in rows), reverse=True)


async def test_no_shared_words_means_meaning_only(user, db):
    await ready(user)
    rows = await hybrid(user, "hi")  # 'hi' is not in any chunk
    assert rows and all(r["keyword_rank"] is None for r in rows)
    assert all(r["vector_rank"] is not None for r in rows)


async def test_a_question_of_only_common_words_still_searches_by_meaning(user, db):
    await ready(user)
    rows = await hybrid(user, "what is it")  # all stop words: an empty keyword query, no error
    assert len(rows) == 3 and all(r["keyword_rank"] is None for r in rows)


async def test_keyword_search_stays_inside_the_users_ready_pdfs(user, db):
    other_user = await storage.find_or_create_google_user("google-sub-2", "other@example.com", "Other")
    await ready(other_user)
    await ready(user, {"Notes": "Nothing about clauses here, only notes about the weather in spring."})
    rows = await hybrid(user, "ZX-4471")
    assert rows and all("ZX-4471" not in r["text"] for r in rows)


def test_a_keyword_match_survives_the_similarity_floor():
    weak_but_exact = {"id": 1, "document_id": 1, "filename": "a.pdf", "page_start": 1, "page_end": 1,
                      "heading_path": "", "text": "ZX-4471", "token_count": 10, "similarity": 0.2,
                      "vector_rank": 3, "keyword_rank": 1}
    weak_meaning_only = weak_but_exact | {"id": 2, "keyword_rank": None}
    chosen = retrieval.pick_sources([weak_meaning_only, weak_but_exact], token_budget=100, min_similarity=0.5)
    assert [s.chunk_id for s in chosen] == [1]
