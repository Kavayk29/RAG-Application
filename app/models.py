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
