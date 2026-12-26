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
    # Gemini: embeddings now, answers in Phase 5. Free key from https://aistudio.google.com/apikey
    gemini_api_key: str = ""
    embedding_model: str = "gemini-embedding-2"
    # Free tier: 100 embedded texts a minute (each chunk counts). We stay under it, leaving room for questions.
    embedding_texts_per_minute: int = 90
    # PDF files live in object storage: Backblaze B2, through its S3-compatible API. Use a separate bucket per
    # environment (dev on your PC, prod on Render), each with a key that can reach only that bucket.
    s3_endpoint: str = ""  # e.g. https://s3.us-west-004.backblazeb2.com (shown on the bucket's page)
    s3_region: str = ""  # the middle part of the endpoint, e.g. us-west-004
    s3_bucket: str = ""
    s3_access_key_id: str = ""  # B2 "keyID"
    s3_secret_access_key: str = ""  # B2 "applicationKey", shown only once when the key is made
    # Upload limits. They keep one user from filling the bucket, which also keeps storage inside B2's free 10 GB.
    max_pdf_bytes: int = 20 * 1024 * 1024  # 20 MB per PDF
    max_pdfs_per_user: int = 20
    max_pdf_pages: int = 500  # longer PDFs fail with a clear message; every page costs embedding time later
    # The ingestion worker: opens each uploaded PDF in the background.
    # true: it runs inside the API process (one server to start, and the only option on Render's free plan).
    # false: run it on its own with "python -m app.worker", so it can be scaled or restarted without the API.
    run_worker_in_api: bool = True
    worker_concurrency: int = 2  # PDFs processed at the same time by one worker
    worker_poll_seconds: float = 2.0  # how often an idle worker looks for new PDFs
    max_attempts: int = 3  # tries per PDF before it is marked failed
    processing_timeout_seconds: int = 10 * 60  # a PDF "processing" longer than this is assumed lost (worker crashed)
    # Cleanup, run by the worker: PDFs unused for this many days are deleted, file and row.
    retention_days: int = 30
    cleanup_interval_seconds: int = 60 * 60

    @property
    def google_login_enabled(self) -> bool:
        return bool(self.google_client_id and self.google_client_secret)

    @property
    def storage_enabled(self) -> bool:
        return all((self.s3_endpoint, self.s3_region, self.s3_bucket, self.s3_access_key_id, self.s3_secret_access_key))


@lru_cache
def get_settings() -> Settings:
    """Build Settings once and reuse it (the .env file is read only on the first call)."""
    return Settings()
