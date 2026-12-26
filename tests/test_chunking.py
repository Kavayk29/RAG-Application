"""Phase 3: cutting parsed pages into chunks (app/chunking.py), and saving them."""

from app import chunking, worker
from app.chunking import MAX_TOKENS, chunk_document, count_tokens
from app.parsing import ParsedPage
from tests.test_parsing import report
from tests.test_worker import upload

LONG = " ".join(f"Sentence {i} explains one detail of the refund policy for our customers." for i in range(120))


def table(rows: int) -> str:
    return "|Plan|Price|\n|---|---|\n" + "\n".join(f"|Plan {i}|${i}|" for i in range(rows))


def test_a_short_section_is_one_chunk_with_its_heading_path_on_top():
    [chunk] = chunk_document([ParsedPage(1, "# Acme Report\n\n## 3 Refunds\n\nRefunds take 5 days.")])
    assert chunk.heading_path == "Acme Report > 3 Refunds"
    assert chunk.text == "Acme Report > 3 Refunds\n\nRefunds take 5 days."
    assert (chunk.position, chunk.page_start, chunk.page_end) == (1, 1, 1)
    assert chunk.token_count == count_tokens(chunk.text)


def test_a_chunk_never_crosses_into_a_new_section():
    chunks = chunk_document([ParsedPage(1, "## Refunds\n\nRefunds take 5 days.\n\n## Shipping\n\nShipping is free.")])
    assert [c.heading_path for c in chunks] == ["Refunds", "Shipping"]
    assert "Shipping" not in chunks[0].text


def test_heading_paths_follow_the_levels():
    pages = [ParsedPage(1, "# Guide\n\n## Billing\n\n### Refunds\n\nText A.\n\n## Support\n\nText B.")]
    assert [c.heading_path for c in chunk_document(pages)] == ["Guide > Billing > Refunds", "Guide > Support"]


def test_text_before_any_heading_has_an_empty_path():
    [chunk] = chunk_document([ParsedPage(1, "Just some text with no heading.")])
    assert (chunk.heading_path, chunk.text) == ("", "Just some text with no heading.")


def test_a_long_section_is_split_under_the_cap_with_overlap():
    chunks = chunk_document([ParsedPage(1, "## Refunds\n\n" + LONG)])
    assert len(chunks) > 2
    assert all(c.token_count <= MAX_TOKENS for c in chunks)
    assert all(c.heading_path == "Refunds" for c in chunks)
    for before, after in zip(chunks, chunks[1:]):
        last_sentence = before.text.rsplit(". ", 1)[-1]
        assert last_sentence in after.text  # the end of one chunk starts the next


def test_no_word_is_cut_in_half():
    words = set(LONG.split())
    for chunk in chunk_document([ParsedPage(1, LONG)]):
        assert set(chunk.text.split()) <= words


def test_a_big_table_is_split_by_rows_and_every_piece_keeps_the_header():
    chunks = chunk_document([ParsedPage(1, "## Prices\n\n" + table(300))])
    assert len(chunks) > 1
    for chunk in chunks:
        assert chunk.text.startswith("Prices\n\n|Plan|Price|\n|---|---|\n|Plan ")
        assert chunk.token_count <= MAX_TOKENS
    rows = [line for c in chunks for line in c.text.splitlines() if line.startswith("|Plan ")]
    assert len(rows) == 300  # every row once: tables get no overlap


def test_a_small_table_stays_whole():
    [chunk] = chunk_document([ParsedPage(1, "## Prices\n\n" + table(5))])
    assert chunk.text.count("|Plan ") == 5


def test_a_section_running_over_two_pages_records_both():
    half = LONG[: len(LONG) // 8]
    [chunk] = chunk_document([ParsedPage(4, "## Refunds\n\n" + half), ParsedPage(5, "And one more sentence.")])
    assert (chunk.page_start, chunk.page_end) == (4, 5)


def test_a_tiny_leftover_joins_the_chunk_before_it():
    chunks = chunk_document([ParsedPage(1, "## Refunds\n\n" + LONG + "\n\nThe end.")])
    assert chunks[-1].text.endswith("The end.")
    assert chunks[-1].token_count > chunking.MIN_TOKENS


def test_positions_count_up_in_reading_order():
    chunks = chunk_document([ParsedPage(1, "## A\n\n" + LONG), ParsedPage(2, "## B\n\nShort.")])
    assert [c.position for c in chunks] == list(range(1, len(chunks) + 1))
    assert chunks[-1].heading_path == "B"


def test_count_tokens_is_close_to_four_characters_a_token():
    sentence = "Customers can request a refund within 30 days of purchase."
    assert 8 <= count_tokens(sentence) <= 16


# ---------- the worker saves chunks ----------

async def test_the_worker_saves_chunks_in_order(user, db):
    document_id = await upload(user, report(pages=3).tobytes())
    await worker.process_next()
    rows = await db.fetch(
        "SELECT position, page_start, page_end, heading_path, text, token_count, user_id FROM chunks"
        " WHERE document_id = $1 ORDER BY position",
        document_id,
    )
    assert [r["position"] for r in rows] == [1, 2, 3]
    assert [r["page_start"] for r in rows] == [1, 2, 3]
    assert rows[0]["heading_path"] == "Section 1" and "part 1 of the plan" in rows[0]["text"]
    assert all(r["user_id"] == user.id and r["token_count"] > 0 for r in rows)
    assert await db.fetchval("SELECT chunk_count FROM documents WHERE id = $1", document_id) == 3


async def test_processing_again_replaces_chunks_instead_of_adding_more(user, db):
    document_id = await upload(user, report(pages=3).tobytes())
    await worker.process_next()
    await db.execute("UPDATE documents SET status = 'queued' WHERE id = $1", document_id)  # e.g. after an upgrade
    await worker.process_next()
    assert await db.fetchval("SELECT count(*) FROM chunks WHERE document_id = $1", document_id) == 3


async def test_deleting_a_pdf_deletes_its_chunks(user, db):
    from tests.conftest import client_with, log_in

    document_id = await upload(user, report(pages=2).tobytes())
    await worker.process_next()
    async with client_with(await log_in(user)) as client:
        assert (await client.delete(f"/documents/{document_id}")).status_code == 204
    assert await db.fetchval("SELECT count(*) FROM chunks") == 0


async def test_the_documents_list_shows_the_chunk_count(user, db):
    from tests.conftest import client_with, log_in

    await upload(user, report(pages=3).tobytes())  # 3 pages: enough for the repeated header to be removed
    await worker.process_next()
    async with client_with(await log_in(user)) as client:
        [document] = (await client.get("/documents")).json()
    assert (document["pages"], document["chunk_count"]) == (3, 3)
