"""Phase 8: clickable citations. /documents/{id}/view opens your own PDF; the page adds #page=N."""

from app import files, storage
from tests.conftest import client_with, log_in
from tests.test_documents import PDF, upload


async def view(session_id, document_id):
    async with client_with(session_id) as client:
        return await client.get(f"/documents/{document_id}/view")


async def test_your_pdf_opens_inline(user, db):
    session = await log_in(user)
    doc_id = (await upload(session, filename="Résumé 2026.pdf")).json()["id"]
    response = await view(session, doc_id)
    assert response.status_code == 200 and response.content == PDF
    assert response.headers["content-type"] == "application/pdf"
    assert response.headers["content-disposition"] == "inline; filename*=UTF-8''R%C3%A9sum%C3%A9%202026.pdf"
    assert "no-store" in response.headers["cache-control"]


async def test_another_users_pdf_is_a_404_like_a_missing_one(user, db):
    doc_id = (await upload(await log_in(user))).json()["id"]
    other = await storage.find_or_create_google_user("google-sub-2", "other@example.com", "Other")
    other_session = await log_in(other)
    assert (await view(other_session, doc_id)).status_code == 404
    assert (await view(other_session, 999999)).status_code == 404


async def test_viewing_needs_login(user, db):
    doc_id = (await upload(await log_in(user))).json()["id"]
    assert (await view(None, doc_id)).status_code == 401


async def test_with_a_link_store_the_browser_is_redirected(user, db):
    class LinkStore(files.MemoryStore):
        def view_url(self, key, filename, seconds):
            return f"https://bucket.example/{key}?expires={seconds}"

    files.use(LinkStore())
    session = await log_in(user)
    doc_id = (await upload(session)).json()["id"]
    response = await view(session, doc_id)
    assert response.status_code == 302
    assert response.headers["location"] == f"https://bucket.example/users/{user.id}/{doc_id}.pdf?expires=300"
    assert response.headers["cache-control"] == "no-store"


def test_b2_links_ask_for_an_inline_pdf():
    store = files.B2Store("https://s3.example.com", "us-west-004", "bucket", "key-id", "secret")
    url = store.view_url("users/1/7.pdf", "notes.pdf", 300)
    assert url.startswith("https://") and "users/1/7.pdf" in url
    assert "response-content-type=application%2Fpdf" in url and "response-content-disposition=inline" in url
    assert "X-Amz-Expires=300" in url
