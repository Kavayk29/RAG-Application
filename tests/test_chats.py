"""Phase 5 part 1: chats and messages are stored, listed in order, and private to their owner."""

import asyncio

import asyncpg
import pytest

from app import storage
from app.models import Citation
from tests.conftest import client_with, log_in


async def test_create_and_list_chats_newest_used_first(user, db):
    session = await log_in(user)
    async with client_with(session) as client:
        first = (await client.post("/chats")).json()
        second = (await client.post("/chats")).json()
        assert first["title"] == "New chat"
        listed = (await client.get("/chats")).json()
        assert [c["id"] for c in listed] == [second["id"], first["id"]]

        # A new message in the older chat moves it to the top.
        await asyncio.sleep(0.01)
        await storage.add_message(first["id"], "user", "Hello?")
        listed = (await client.get("/chats")).json()
        assert [c["id"] for c in listed] == [first["id"], second["id"]]


async def test_open_chat_returns_messages_in_order_with_citations(user, db):
    chat = await storage.create_chat(user.id)
    await storage.add_message(chat.id, "user", "How long do refunds take?")
    citation = Citation(n=1, chunk_id=7, document_id=3, filename="policy.pdf", page_start=2, page_end=2)
    await storage.add_message(chat.id, "assistant", "Within 30 days [1].", citations=[citation])

    async with client_with(await log_in(user)) as client:
        body = (await client.get(f"/chats/{chat.id}")).json()
    assert body["chat"]["id"] == chat.id
    assert [(m["role"], m["content"]) for m in body["messages"]] == [
        ("user", "How long do refunds take?"),
        ("assistant", "Within 30 days [1]."),
    ]
    assert body["messages"][0]["citations"] == []
    assert body["messages"][1]["citations"] == [citation.model_dump()]
    assert body["messages"][1]["status"] == "done"


async def test_other_users_chats_are_invisible(user, db):
    other = await storage.find_or_create_google_user("google-sub-2", None, "Other")
    theirs = await storage.create_chat(other.id)
    await storage.add_message(theirs.id, "user", "secret question")

    async with client_with(await log_in(user)) as client:
        assert (await client.get("/chats")).json() == []
        assert (await client.get(f"/chats/{theirs.id}")).status_code == 404
        assert (await client.delete(f"/chats/{theirs.id}")).status_code == 404
    assert await storage.list_messages(user.id, theirs.id) == []
    assert await storage.get_chat(other.id, theirs.id) is not None


async def test_delete_chat_removes_its_messages(user, db):
    chat = await storage.create_chat(user.id)
    await storage.add_message(chat.id, "user", "Q")
    async with client_with(await log_in(user)) as client:
        assert (await client.delete(f"/chats/{chat.id}")).status_code == 204
        assert (await client.get(f"/chats/{chat.id}")).status_code == 404
    assert await db.fetchval("SELECT count(*) FROM messages") == 0


async def test_deleting_the_account_deletes_chats_and_messages(user, db):
    chat = await storage.create_chat(user.id)
    await storage.add_message(chat.id, "user", "Q")
    await storage.delete_user(user.id)
    assert await db.fetchval("SELECT count(*) FROM chats") == 0
    assert await db.fetchval("SELECT count(*) FROM messages") == 0


async def test_chats_need_login(db):
    async with client_with(None) as client:
        assert (await client.get("/chats")).status_code == 401
        assert (await client.post("/chats")).status_code == 401


async def test_database_refuses_unknown_roles_and_statuses(user, db):
    chat = await storage.create_chat(user.id)
    with pytest.raises(asyncpg.CheckViolationError):
        await storage.add_message(chat.id, "system", "not a role we store")
    with pytest.raises(asyncpg.CheckViolationError):
        await storage.add_message(chat.id, "assistant", "x", status="finished")
