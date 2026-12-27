import asyncio
import hashlib
import logging
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI
from fastapi.responses import HTMLResponse
from fastapi.staticfiles import StaticFiles
from starlette.middleware.sessions import SessionMiddleware

from app import embeddings, files, llm, rerank, storage, tracing
from app.config import get_settings
from app.logging_setup import setup_logging
from app.request_log import RequestLogMiddleware
from app.routers import auth, chats, documents

settings = get_settings()
setup_logging()
logger = logging.getLogger(__name__)

STATIC_DIR = Path(__file__).parent / "static"
# The page may only run our own script, so injected code (for example text inside a PDF) cannot run.
PAGE_HEADERS = {
    "Content-Security-Policy": (
        "default-src 'self'; style-src 'self' https://fonts.googleapis.com; font-src https://fonts.gstatic.com; "
        "frame-ancestors 'none'; base-uri 'none'; form-action 'self'"
    ),
    "Cache-Control": "no-cache",
}


class RevalidatedStaticFiles(StaticFiles):
    """Static files (app.js, app.css) that the browser must re-check before each use.

    Without this, a browser may keep using an old app.js after the code changes, so new buttons do nothing.
    "no-cache" still lets it keep a copy: it asks "changed?" (with the file's ETag) and gets a tiny 304 if not.
    """

    def file_response(self, *args, **kwargs):
        response = super().file_response(*args, **kwargs)
        response.headers["Cache-Control"] = "no-cache"
        return response


@asynccontextmanager
async def lifespan(app: FastAPI):
    # Runs once when the server starts: open the database connections and create the tables.
    await storage.connect()
    await files.connect()  # PDF storage (Backblaze B2); without its settings, uploads are off
    embeddings.connect()  # Gemini embeddings; without GEMINI_API_KEY, PDFs wait in the queue
    llm.connect()  # Gemini text models: rewriting questions and writing answers
    rerank.connect()  # Cohere reranker; without COHERE_API_KEY, the search order is kept
    tracing.setup()  # LangSmith; off without LANGSMITH_TRACING + LANGSMITH_API_KEY
    stop_worker, worker_tasks = asyncio.Event(), []
    if settings.run_worker_in_api:
        from app import worker  # only needed in this mode

        # Two workers in one process: PDFs (parse, chunk, embed) and answers (the question queue).
        worker_tasks = [asyncio.create_task(worker.run(stop_worker)), asyncio.create_task(worker.run_answers(stop_worker))]
    yield  # the app serves requests while paused here
    # Runs once when the server stops: let the workers finish what they are on, then close the connections.
    if worker_tasks:
        stop_worker.set()
        await asyncio.gather(*worker_tasks, return_exceptions=True)
    await storage.disconnect()


app = FastAPI(title=settings.app_name, version="0.1.0", lifespan=lifespan)
# Used only by the Google login, to remember the request for the few minutes the user is on Google's page.
app.add_middleware(
    SessionMiddleware,
    secret_key=settings.oauth_state_secret,
    session_cookie="rag_oauth_state",
    max_age=10 * 60,
    same_site="lax",
    https_only=settings.cookie_secure,
)
# Added last, so it runs first and its log line covers the whole request.
app.add_middleware(RequestLogMiddleware)
app.include_router(auth.router)
app.include_router(documents.router)
app.include_router(chats.router)
app.include_router(chats.messages_router)
app.mount("/static", RevalidatedStaticFiles(directory=STATIC_DIR), name="static")


def _versioned(name: str) -> str:
    """/static/app.js?v=<first 10 characters of its hash>: the URL changes whenever the file's content changes.

    A browser that cached an older app.js sees a new URL, so it must fetch the new file. This is called
    cache busting. (The page itself is never cached, so it always carries the current URLs.)
    """
    digest = hashlib.sha256((STATIC_DIR / name).read_bytes()).hexdigest()[:10]
    return f"/static/{name}?v={digest}"


@app.get("/", include_in_schema=False)
def web_page():
    page = (STATIC_DIR / "index.html").read_text(encoding="utf-8")
    for name in ("app.js", "app.css"):
        page = page.replace(f'"/static/{name}"', f'"{_versioned(name)}"')
    return HTMLResponse(page, headers=PAGE_HEADERS)


@app.get("/health", tags=["system"])
def health():
    return {"status": "ok"}
