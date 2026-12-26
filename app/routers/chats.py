"""The user's chats: start one, list them, open one, delete one.

Asking a question in a chat (retrieval, the prompt, the streamed answer) is added in the next parts of Phase 5.
"""

import logging

from fastapi import APIRouter, Depends, HTTPException, status

from app import storage
from app.auth import get_current_user
from app.models import Chat, ChatWithMessages, User

logger = logging.getLogger(__name__)
router = APIRouter(prefix="/chats", tags=["chats"])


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
    """One chat with all its messages, oldest first.

    Another user's chat gets the same 404 as one that doesn't exist, so ids can't be probed.
    """
    chat = await storage.get_chat(user.id, chat_id)
    if chat is None:
        raise HTTPException(status.HTTP_404_NOT_FOUND, "Chat not found")
    return ChatWithMessages(chat=chat, messages=await storage.list_messages(user.id, chat_id))


@router.delete("/{chat_id}", status_code=status.HTTP_204_NO_CONTENT)
async def delete_chat(chat_id: int, user: User = Depends(get_current_user)) -> None:
    """Delete a chat and all its messages for good. The PDFs are not touched."""
    if not await storage.delete_chat(user.id, chat_id):
        raise HTTPException(status.HTTP_404_NOT_FOUND, "Chat not found")
    logger.info("chat deleted", extra={"chat_id": chat_id})
