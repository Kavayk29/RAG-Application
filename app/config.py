import secrets
from functools import lru_cache
from typing import Literal

from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    """All configuration, read from environment variables or the .env file."""

    model_config = SettingsConfigDict(env_file=".env", extra="ignore")

    app_name: str = "RAG App"
    # Logs go to stdout. "json" for deployed servers (log tools read it), "text" to read in your terminal.
    log_format: Literal["text", "json"] = "text"
    log_level: str = "INFO"
    # Storage. Local defaults match docker-compose.yml; deployed values come from env variables.
    # Ports 6380 and 5433 (not the usual 6379 and 5432), so the LLM Gateway's containers can run at the same time.
    redis_url: str = "redis://localhost:6380/0"
    database_url: str = "postgresql://rag:rag_local@localhost:5433/rag"
    # Every Redis key starts with this, so this app never touches another app's keys in a shared Redis.
    redis_prefix: str = "rag:"
    # Web login (Google Cloud Console > OAuth client). Both values are needed to log in.
    base_url: str = "http://localhost:8000"  # the address users open; Google returns them to {base_url}/auth/callback
    google_client_id: str = ""
    google_client_secret: str = ""
    cookie_secure: bool = False  # must be true when deployed (HTTPS)
    session_idle_seconds: int = 7 * 24 * 60 * 60  # logged out after this long without activity
    session_max_seconds: int = 30 * 24 * 60 * 60  # must log in again after this, even if active
    # Signs the short-lived cookie that protects the trip to Google. Set a fixed value when running several servers.
    oauth_state_secret: str = Field(default_factory=lambda: secrets.token_urlsafe(32))

    @property
    def google_login_enabled(self) -> bool:
        return bool(self.google_client_id and self.google_client_secret)


@lru_cache
def get_settings() -> Settings:
    """Build Settings once and reuse it (the .env file is read only on the first call)."""
    return Settings()
