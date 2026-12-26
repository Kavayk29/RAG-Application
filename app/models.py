from datetime import datetime
from typing import Literal

from pydantic import BaseModel


class User(BaseModel):
    """The person making the request."""

    id: int
    name: str


class Session(BaseModel):
    """One login on one browser, stored in Redis."""

    user: User
    created_at: float  # unix time


class Me(BaseModel):
    """What GET /auth/me returns."""

    user: User | None  # None = not logged in
    google_login: bool


class Document(BaseModel):
    """One uploaded PDF, as the sidebar shows it. The file itself is in object storage."""

    id: int
    filename: str
    size_bytes: int
    status: Literal["uploading", "queued", "processing", "ready", "failed"]
    pages: int | None  # known once the worker has opened it
    scanned_pages: list[int] = []  # pages that are scans and could not be read (no OCR yet)
    chunk_count: int | None = None  # how many chunks it was cut into, once ready
    error: str | None  # why it failed, in words the user can act on
    created_at: datetime


class Citation(BaseModel):
    """Where one [n] in an answer came from. Copied into the message, so it outlives the PDF."""

    n: int  # the number used in the answer: [1], [2]...
    chunk_id: int
    document_id: int
    filename: str
    page_start: int
    page_end: int


class Message(BaseModel):
    """One question or one answer in a chat."""

    id: int
    role: Literal["user", "assistant"]  # who wrote it: the person, or Gemini
    content: str
    citations: list[Citation] = []  # answers only
    # Questions: waiting -> processing -> done, or failed. Answers are saved complete, as done.
    status: Literal["waiting", "processing", "done", "failed"]
    error: str | None = None  # failed questions: why
    reply_to: int | None = None  # answers: the question they answer
    created_at: datetime


class Chat(BaseModel):
    """One conversation, as the sidebar shows it."""

    id: int
    title: str
    created_at: datetime
    updated_at: datetime


class ChatWithMessages(BaseModel):
    """What opening a chat returns."""

    chat: Chat
    messages: list[Message]



class AskRequest(BaseModel):
    question: str


class Asked(BaseModel):
    """What sending a question returns: the answer comes through GET /chats/{chat_id}/events."""

    chat_id: int
    message_id: int
