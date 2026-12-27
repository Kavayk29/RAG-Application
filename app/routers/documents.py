"""The user's PDF library: upload a PDF, list them, open one (for citations), delete one.

An upload is checked here, stored in object storage, and handed to the worker, which opens and reads it later.
The answer comes back as soon as the file is safe, so the browser never waits for the slow part.
"""

import hashlib
import logging
from pathlib import PurePath

from fastapi import APIRouter, Depends, File, HTTPException, Response, UploadFile, status
from fastapi.responses import RedirectResponse

from app import files, storage
from app.auth import get_current_user
from app.config import get_settings
from app.models import Document, User

settings = get_settings()
logger = logging.getLogger(__name__)
router = APIRouter(prefix="/documents", tags=["documents"])

# A PDF starts with "%PDF-". The standard allows a few bytes before it, so it is looked for in the first 1 KB.
PDF_SIGNATURE = b"%PDF-"


def clean_filename(name: str | None) -> str:
    """Keep only the last part of the name the browser sent ("../../x.pdf" becomes "x.pdf"), at most 200 characters.

    The name is only shown in the sidebar; it is never used as a path or a storage key.
    """
    name = PurePath((name or "").replace("\\", "/")).name.strip()
    name = "".join(ch for ch in name if ch.isprintable())[:200]
    return name or "document.pdf"


@router.post("", response_model=Document, status_code=status.HTTP_202_ACCEPTED)
async def upload_document(
    response: Response,
    file: UploadFile = File(...),
    user: User = Depends(get_current_user),  # 401 if not logged in
) -> Document:
    """Upload one PDF. 202 = stored and waiting for the worker. 200 = you already have this exact file."""
    if not files.enabled():
        raise HTTPException(status.HTTP_503_SERVICE_UNAVAILABLE, "PDF upload isn't set up on this server")

    # Cheap checks first, so a bad file is turned away before anything is stored.
    data = await file.read(settings.max_pdf_bytes + 1)  # one byte more than allowed is enough to know it's too big
    if len(data) > settings.max_pdf_bytes:
        limit_mb = settings.max_pdf_bytes // (1024 * 1024)
        raise HTTPException(status.HTTP_413_CONTENT_TOO_LARGE, f"PDFs can be at most {limit_mb} MB")
    if not data:
        raise HTTPException(status.HTTP_400_BAD_REQUEST, "The file is empty")
    if PDF_SIGNATURE not in data[:1024]:  # the bytes decide, not the file name or the type the browser claims
        raise HTTPException(status.HTTP_415_UNSUPPORTED_MEDIA_TYPE, "Only PDF files can be uploaded")

    try:
        document, storage_key = await storage.add_document(
            user.id, clean_filename(file.filename), len(data), hashlib.sha256(data).hexdigest(), settings.max_pdfs_per_user
        )
    except storage.TooManyDocuments:
        raise HTTPException(
            status.HTTP_409_CONFLICT, f"You can keep at most {settings.max_pdfs_per_user} PDFs. Delete one first."
        ) from None
    if storage_key is None:  # the same file is already in the library
        response.status_code = status.HTTP_200_OK
        return document

    try:
        await files.put(storage_key, data)
    except Exception:
        # Nothing half-saved: without the file, the row is taken out again.
        await storage.remove_document_row(document.id)
        logger.exception("upload to file storage failed", extra={"document_id": document.id})
        raise HTTPException(status.HTTP_503_SERVICE_UNAVAILABLE, "Couldn't store the PDF. Please try again.") from None

    document = await storage.mark_document_queued(document.id)
    # Ids and sizes only: a file name can be personal ("my_medical_report.pdf").
    logger.info("document uploaded", extra={"document_id": document.id, "size_bytes": document.size_bytes})
    return document


@router.get("", response_model=list[Document])
async def list_documents(user: User = Depends(get_current_user)) -> list[Document]:
    """Your PDFs, newest first, with their status. The page asks again while any is still being processed."""
    return await storage.list_documents(user.id)


@router.get("/{document_id}/view", response_class=Response)
async def view_document(document_id: int, user: User = Depends(get_current_user)) -> Response:
    """Open one of your PDFs in the browser. A citation links to /documents/7/view#page=3: the browser keeps
    "#page=3" through the redirect, and its PDF viewer opens at that page.

    With B2: a redirect to a 5-minute presigned link, so the PDF comes straight from B2, not through us.
    Another user's PDF gets the same 404 as a missing one, so ids can't be probed.
    """
    found = await storage.document_file(user.id, document_id)
    if found is None:
        raise HTTPException(status.HTTP_404_NOT_FOUND, "PDF not found")
    if not files.enabled():
        raise HTTPException(status.HTTP_503_SERVICE_UNAVAILABLE, "PDF storage isn't set up on this server")
    key, filename = found
    url = files.view_url(key, filename, settings.pdf_link_seconds)
    if url:
        # no-store: the link expires, so the browser must ask us again next time
        return RedirectResponse(url, status.HTTP_302_FOUND, headers={"Cache-Control": "no-store"})
    try:
        data = await files.get(key)
    except FileNotFoundError:
        raise HTTPException(status.HTTP_404_NOT_FOUND, "PDF not found") from None
    return Response(data, media_type="application/pdf", headers={
        "Content-Disposition": files.inline_disposition(filename), "Cache-Control": "private, no-store",
    })


@router.delete("/{document_id}", status_code=status.HTTP_204_NO_CONTENT)
async def delete_document(document_id: int, user: User = Depends(get_current_user)) -> None:
    """Delete one PDF for good: the file (every version) and its row.

    Another user's document gets the same 404 as one that doesn't exist, so ids can't be probed.
    The file goes first: if that fails the row stays, so the PDF still shows and the user can try again.
    The other order could leave a file in storage that nothing points to.
    """
    key = await storage.document_storage_key(user.id, document_id)
    if key is None:
        raise HTTPException(status.HTTP_404_NOT_FOUND, "PDF not found")
    if not files.enabled():
        raise HTTPException(status.HTTP_503_SERVICE_UNAVAILABLE, "PDF storage isn't set up on this server")
    try:
        await files.delete(key)
    except Exception:
        logger.exception("file delete failed", extra={"document_id": document_id})
        raise HTTPException(status.HTTP_503_SERVICE_UNAVAILABLE, "Couldn't delete the PDF. Please try again.") from None
    await storage.delete_document(user.id, document_id)
    logger.info("document deleted", extra={"document_id": document_id})
