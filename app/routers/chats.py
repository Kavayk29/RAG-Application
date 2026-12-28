"""The user's chats: start one, list them, open one, ask in one, watch one live, delete one.

Asking returns at once (202): the question is saved in the queue, and a worker answers it even if the page
goes away. The answer's words arrive through GET /chats/{chat_id}/events (Server-Sent Events).
"""

import logging

from fastapi import APIRouter, Depends, HTTPException, status
from fastapi.sse import EventSourceResponse, ServerSentEvent

from app import answers, embeddings, live, llm, rate_limit, storage
from app.auth import get_current_user
from app.config import get_settings
from app.models import Asked, AskRequest, Chat, ChatWithMessages, User

settings = get_settings()
logger = logging.getLogger(__name__)
router = APIRouter(prefix="/chats", tags=["chats"])
messages_router = APIRouter(prefix="/messages", tags=["chats"])

CHAT_NOT_FOUND = "Chat not found"


async def _limit_questions(user: User) -> None:
    """429 with Retry-After when the user asks too often (rate_limit.py)."""
    wait = await rate_limit.questions(user.id)
    if wait is not None:
        raise HTTPException(
            status.HTTP_429_TOO_MANY_REQUESTS, f"You're asking too fast. Try again in {wait} seconds.",
            headers={"Retry-After": str(wait)},
        )


@router.post("", response_model=Chat, status_code=status.HTTP_201_CREATED)
async def create_chat(user: User = Depends(get_current_user)) -> Chat:
    """Start an empty chat. Its title becomes the first question once one is asked."""
    chat = await storage.create_chat(user.id)
    logger.info("chat created", extra={"chat_id": chat.id})
    return chat


@router.get("", response_model=list[Chat])
async def list_chats(user: User = Depends(get_current_user)) -> list[Chat]:
    """Your chats, most recently used first."""
    return await storage.list_chats(user.id)


@router.get("/{chat_id}", response_model=ChatWithMessages)
async def open_chat(chat_id: int, user: User = Depends(get_current_user)) -> ChatWithMessages:
    """One chat with all its messages, each answer right after its question.

    Another user's chat gets the same 404 as one that doesn't exist, so ids can't be probed.
    """
    chat = await storage.get_chat(user.id, chat_id)
    if chat is None:
        raise HTTPException(status.HTTP_404_NOT_FOUND, CHAT_NOT_FOUND)
    return ChatWithMessages(chat=chat, messages=await storage.list_messages(user.id, chat_id))


@router.post("/{chat_id}/messages", response_model=Asked, status_code=status.HTTP_202_ACCEPTED)
async def ask(chat_id: int, body: AskRequest, user: User = Depends(get_current_user)) -> Asked:
    """Ask a question. It is saved and queued; the answer comes through the chat's events."""
    if not (embeddings.enabled() and llm.enabled()):
        raise HTTPException(status.HTTP_503_SERVICE_UNAVAILABLE, "Answering isn't set up on this server")
    question = body.question.strip()
    if not question:
        raise HTTPException(status.HTTP_400_BAD_REQUEST, "The question is empty")
    if len(question) > settings.max_question_chars:
        raise HTTPException(
            status.HTTP_413_CONTENT_TOO_LARGE, f"Questions can be at most {settings.max_question_chars} characters"
        )
    await _limit_questions(user)
    try:
        message_id = await answers.enqueue(user.id, chat_id, question)
    except answers.ChatNotFound:
        raise HTTPException(status.HTTP_404_NOT_FOUND, CHAT_NOT_FOUND) from None
    except answers.QueueFull:
        raise HTTPException(
            status.HTTP_429_TOO_MANY_REQUESTS,
            f"You have {settings.queue_max_per_user} questions waiting. Wait for some answers first.",
        ) from None
    await live.publish(chat_id, "queued", message_id)
    # Ids and sizes only: a question can be personal.
    logger.info("question queued", extra={"chat_id": chat_id, "message_id": message_id, "chars": len(question)})
    return Asked(chat_id=chat_id, message_id=message_id)


async def _check_owner(chat_id: int, user: User = Depends(get_current_user)) -> None:
    """Runs before the stream starts, so a missing chat is a real 404."""
    if await storage.get_chat(user.id, chat_id) is None:
        raise HTTPException(status.HTTP_404_NOT_FOUND, CHAT_NOT_FOUND)


@router.get("/{chat_id}/events", response_class=EventSourceResponse, dependencies=[Depends(_check_owner)])
async def watch_chat(chat_id: int, user: User = Depends(get_current_user)):
    """Follow one chat live, on any number of tabs.

    The first event is a snapshot of the whole chat, so after a lost connection the page simply connects again.
    Then: queued, started, piece (the next words), reset (start the answer again), done, failed, removed, deleted.
    """
    async for event, data in live.watch(chat_id, user.id):
        yield ServerSentEvent(event=event, data=data, retry=1000 if event == "snapshot" else None)


@router.delete("/{chat_id}", status_code=status.HTTP_204_NO_CONTENT)
async def delete_chat(chat_id: int, user: User = Depends(get_current_user)) -> None:
    """Delete a chat and all its messages for good, including waiting questions. The PDFs are not touched."""
    if not await storage.delete_chat(user.id, chat_id):
        raise HTTPException(status.HTTP_404_NOT_FOUND, CHAT_NOT_FOUND)
    await live.publish(chat_id, "deleted")
    logger.info("chat deleted", extra={"chat_id": chat_id})


# ---------- One question in the queue ----------

@messages_router.post("/{message_id}/retry", status_code=status.HTTP_204_NO_CONTENT)
async def retry_question(message_id: int, user: User = Depends(get_current_user)) -> None:
    """Try a failed question again. A failed question pauses its chat until it is retried or removed."""
    await _limit_questions(user)  # a retry costs the same model calls as a new question
    chat_id = await answers.retry(message_id, user.id)
    if chat_id is None:
        raise HTTPException(status.HTTP_404_NOT_FOUND, "There is no failed question with this id")
    await live.publish(chat_id, "reset", message_id)


@messages_router.delete("/{message_id}", status_code=status.HTTP_204_NO_CONTENT)
async def remove_question(message_id: int, user: User = Depends(get_current_user)) -> None:
    """Take back a question that is waiting or failed (not one being answered right now)."""
    chat_id = await answers.remove(message_id, user.id)
    if chat_id is None:
        raise HTTPException(status.HTTP_404_NOT_FOUND, "There is no waiting or failed question with this id")
    await live.publish(chat_id, "removed", message_id)
