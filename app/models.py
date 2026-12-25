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
