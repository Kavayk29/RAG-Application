import logging
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from starlette.middleware.sessions import SessionMiddleware

from app import storage
from app.config import get_settings
from app.logging_setup import setup_logging
from app.request_log import RequestLogMiddleware
from app.routers import auth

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


@asynccontextmanager
async def lifespan(app: FastAPI):
    # Runs once when the server starts: open the database connections and create the tables.
    await storage.connect()
    yield  # the app serves requests while paused here
    # Runs once when the server stops.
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
app.mount("/static", StaticFiles(directory=STATIC_DIR), name="static")


@app.get("/", include_in_schema=False)
def web_page():
    return FileResponse(STATIC_DIR / "index.html", headers=PAGE_HEADERS)


@app.get("/health", tags=["system"])
def health():
    return {"status": "ok"}
