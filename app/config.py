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
    # Gemini: embeddings, and text models for answers. Free key from https://aistudio.google.com/apikey
    gemini_api_key: str = ""
    # Reranker (Phase 6): Cohere rerank-v3.5. Without a key, chunks keep the hybrid search's order.
    cohere_api_key: str = ""
    rerank_model: str = "rerank-v3.5"
    rerank_calls_per_minute: int = 9  # trial key allows 10
    rerank_timeout_seconds: float = 10
    # LangSmith tracing (Phase 9). Off unless both are set. TRACE_TEXT=true sends questions and PDF text
    # too: only on your own machine. Without it, traces keep only ids, counts, timings and chunk-check verdicts.
    langsmith_tracing: bool = False
    langsmith_api_key: str = ""
    langsmith_project: str = "rag-app"
    # The API address of your LangSmith region: US default; AWS accounts (aws.smith.langchain.com)
    # use https://aws.api.smith.langchain.com, EU https://eu.api.smith.langchain.com
    langsmith_endpoint: str = "https://api.smith.langchain.com"
    langsmith_workspace_id: str = ""  # needed when the key works across several workspaces
    trace_text: bool = False
    pdf_link_seconds: int = 300  # a citation's presigned B2 link works for 5 minutes
    embedding_model: str = "gemini-embedding-2"
    # Free tier: 100 embedded texts a minute (each chunk counts). PDFs and questions together stay under it.
    embedding_texts_per_minute: int = 85  # PDFs' chunks
    query_texts_per_minute: int = 10  # questions: their own limiter, so they never wait behind a big PDF
    # Text models. chat_model writes answers (part 4); rewrite_model turns a follow-up into a self-contained
    # question before search. Check the names your key can use with client.models.list() when Google retires one.
    chat_model: str = "gemini-3.5-flash-lite"  # 3.5-flash took 30-35 s per call when tested (high demand)
    # Free tier: 15 calls a minute PER MODEL. The helpers (rewrite, chunk checker, summary) use a different model from
    # the answers, so each gets its own 15. Measured: 3.1-flash-lite checks chunks in 0.4-1.0 s with the same decisions.
    rewrite_model: str = "gemini-3.1-flash-lite"
    # The checking calls run on another company's models (Cloudflare Workers AI, "cf:<model>"), so a checker
    # doesn't share the answer model's blind spots. "groq:<model>" works the same way. On any failure (no key,
    # 429, down) the call goes to fallback_model on Gemini instead, so the app never breaks.
    # Cloudflare picks, measured on our real prompts (2026-12-29): the chunk checker 6/6 on 20 chunks at 1.2 s and ~64
    # neurons; the 8B model missed one. About 66 neurons per question with the guard: ~150 questions a day free.
    chunk_checker_model: str = "cf:@cf/meta/llama-3.3-70b-instruct-fp8-fast"  # on the user's path (chunk_check.py)
    # Groundedness check (groundedness.py): after each answer, in the background, for the developer only.
    groundedness_check: bool = True
    # Cloudflare GPT-OSS 120B on "medium" (2026-12-29): caught both made-up answers and passed correct ones 4/4,
    # ~100 neurons and 2-4 s a call. Background work, so speed doesn't matter. With guard + chunk checker that is
    # ~170 neurons a question: about 55 questions a day on the free 10,000.
    judge_model: str = "cf:@cf/openai/gpt-oss-120b"
    judge_reasoning_effort: str = "medium"
    judge_max_tokens: int = 1024
    fallback_model: str = "gemini-3.1-flash-lite"
    # Guardrails (guards.py). Input: one call checks the user's message for prompt injection and harmful
    # requests, alongside the search. Its own Groq model, so it doesn't use the chunk checker's daily quota.
    input_check: bool = True
    guard_model: str = "cf:@cf/meta/llama-3.1-8b-instruct-fast"  # 10/10 on the guard set, 0.5 s, ~1.5 neurons
    # (Llama 3.3 70B replied in the wrong format here: ["ok"] instead of "ok".)
    # Output moderation: Gemini's own safety filter on the answer (OFF, BLOCK_ONLY_HIGH, BLOCK_MEDIUM_AND_ABOVE...)
    answer_safety_threshold: str = "BLOCK_ONLY_HIGH"
    # Output PII masking (guards.py), OFF: each user only ever sees their own PDFs, so the data is theirs to see.
    # Turn it on ("card,iban,national_id,secret") if PDFs are ever shared between users (a company knowledge
    # base, where the uploader and the reader differ). Logs and traces never hold text either way.
    pii_mask_types: str = ""
    groq_api_key: str = ""
    # Cloudflare Workers AI ("cf:<model>"): free 10,000 neurons a day, shared by all its models.
    cloudflare_account_id: str = ""
    cloudflare_api_token: str = ""
    cloudflare_calls_per_minute: int = 60
    groq_timeout_seconds: float = 15.0
    groq_calls_per_minute: int = 9  # under the free 10, per model
    # gpt-oss thinks before it replies, and the thinking counts against the token cap: room for it on top.
    groq_reasoning_tokens: int = 1024
    text_calls_per_minute: int = 14  # per model; calls over this wait their turn instead of failing with 429
    helper_thinking_level: str = "minimal"  # small tasks like the rewrite: thinking only adds seconds
    helper_timeout_seconds: float = 15.0
    # Retrieval (see retrieval.py).
    search_limit: int = 20  # per search list (meaning, words); the merged list is cut to this too
    search_retries: int = 1  # LangGraph loop: new wording + new search when the chunk checker says not_found
    rrf_k: int = 60  # Reciprocal Rank Fusion constant: 1 / (60 + position); 60 is the standard value  # nearest chunks fetched per question
    context_token_budget: int = 4000  # chunk tokens put in the prompt: usually 6-10 chunks
    # Chunks below this are dropped. Measured with gemini-embedding-2: on-topic questions scored 0.70-0.74,
    # unrelated ones 0.48-0.63, so this only removes clear junk; the prompt's "I don't know" rule does the rest.
    # Tune it on real questions in Phase 10 (evals).
    min_similarity: float = 0.5
    rewrite_history_messages: int = 6  # the last 3 questions and answers are enough to resolve "it", "that"
    # Past questions and answers sent with each answer. Over this, the oldest are folded into a summary (history.py).
    history_token_budget: int = 3000
    summary_max_tokens: int = 400
    # Answers (answer_worker.py). No browser waits on these calls: the worker makes them, and the page gets the words live.
    answer_thinking_level: str = "low"  # a little thinking helps an answer use its sources; "minimal" is fastest
    answer_max_tokens: int = 2048
    answer_timeout_seconds: float = 60.0  # one call, or the wait for the next piece of a stream
    answer_open_retries: int = 2  # retries of a busy or broken call before its first words
    answer_retry_base_seconds: float = 1.0  # waits about 1, 2 seconds between them
    # The question queue (answers.py): the same design as the LLM Gateway.
    answer_concurrency: int = 5  # chats one worker answers at the same time (PDF processing has its own)
    lease_seconds: float = 30.0  # a worker that is silent for this long is considered dead
    answer_max_attempts: int = 3  # for answers that break off halfway or whose worker died
    queue_poll_seconds: float = 2.0  # workers are woken on new questions; this check is the safety net
    queue_max_per_user: int = 10  # unanswered questions one user may have; each one costs Gemini calls
    # Per-user rate limit on asking (and retrying), on top of the queue limit: stops one user from spending the
    # shared free-tier quota. Counted in Redis, so all API processes share it.
    questions_per_minute: int = 10
    questions_per_day: int = 200
    max_question_chars: int = 2000
    # PDF files live in object storage: Backblaze B2, through its S3-compatible API. Use a separate bucket per
    # environment (dev on your PC, prod on Render), each with a key that can reach only that bucket.
    s3_endpoint: str = ""  # e.g. https://s3.us-west-004.backblazeb2.com (shown on the bucket's page)
    s3_region: str = ""  # the middle part of the endpoint, e.g. us-west-004
    s3_bucket: str = ""
    s3_key_prefix: str = ""  # e.g. "live": every file key starts with it (one bucket, local + live)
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
