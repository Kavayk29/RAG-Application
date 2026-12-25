"""Login pages: Sign in with Google, log out, "who am I?", and delete my account."""

import logging
from urllib.parse import urlsplit

from authlib.integrations.starlette_client import OAuth, OAuthError
from fastapi import APIRouter, Depends, HTTPException, Request, Response, status
from fastapi.responses import RedirectResponse

from app import storage
from app.auth import clear_cookie, end_session, get_current_user, get_optional_user, start_session
from app.config import get_settings
from app.models import Me, User

settings = get_settings()
logger = logging.getLogger(__name__)
router = APIRouter(prefix="/auth", tags=["auth"])

# Authlib does the Google-specific work: it builds the login URL, exchanges the code and verifies the answer.
oauth = OAuth()
oauth.register(
    name="google",
    client_id=settings.google_client_id,
    client_secret=settings.google_client_secret,
    server_metadata_url="https://accounts.google.com/.well-known/openid-configuration",
    client_kwargs={"scope": "openid email profile", "code_challenge_method": "S256"},
)

LOGIN_FAILED_URL = "/?login=failed"


@router.get("/login")
async def login(request: Request):
    """Send the browser to Google's login page."""
    if not settings.google_login_enabled:
        raise HTTPException(status.HTTP_404_NOT_FOUND, "Google login is not set up")
    # Cookies belong to one host. If the page was opened as 127.0.0.1, continue on the registered host (localhost).
    if request.url.netloc != urlsplit(settings.base_url).netloc:
        return RedirectResponse(f"{settings.base_url}/auth/login")
    return await oauth.google.authorize_redirect(
        request, f"{settings.base_url}/auth/callback", prompt="select_account"
    )


@router.get("/callback")
async def callback(request: Request):
    """Google sends the browser back here with a one-time code."""
    if not settings.google_login_enabled:
        raise HTTPException(status.HTTP_404_NOT_FOUND, "Google login is not set up")
    try:
        # Sends the code, client ID and client secret to Google and returns the user's details.
        token = await oauth.google.authorize_access_token(request)
    except OAuthError as error:  # cancelled login, or a fake, expired or already used code
        logger.warning("Google login failed: %s", error.error)
        return RedirectResponse(LOGIN_FAILED_URL)
    except Exception:  # Google not reachable, or an answer that could not be verified
        logger.exception("Google login failed")
        return RedirectResponse(LOGIN_FAILED_URL)

    google_user = token["userinfo"]
    email = google_user.get("email")
    name = google_user.get("name") or email or "User"
    user = await storage.find_or_create_google_user(google_user["sub"], email, name)
    response = RedirectResponse("/")
    await start_session(user, response)
    return response


@router.post("/logout", status_code=status.HTTP_204_NO_CONTENT)
async def logout(request: Request, response: Response) -> None:
    await end_session(request, response)


@router.get("/me", response_model=Me)
async def me(user: User | None = Depends(get_optional_user)) -> Me:
    """Tells the web page whether to show the app or the login screen."""
    return Me(user=user, google_login=settings.google_login_enabled)


@router.delete("/me", status_code=status.HTTP_204_NO_CONTENT)
async def delete_account(response: Response, user: User = Depends(get_current_user)) -> None:
    """Delete the account and everything in it, and log out every device.

    Order matters: sessions first, so no device can act while the data is being deleted.
    From Phase 2, the user's PDF files in R2 are deleted here too, before the user row.
    """
    sessions = await storage.delete_all_sessions(user.id)
    await storage.delete_user(user.id)
    clear_cookie(response)
    logger.info("account deleted", extra={"sessions_ended": sessions})
