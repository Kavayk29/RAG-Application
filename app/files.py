"""PDF files in object storage. The only module that talks to Backblaze B2.

B2 is reached through its S3-compatible API with boto3, so the same code would work with Amazon S3, Cloudflare R2,
Google Cloud Storage or MinIO: only the settings change.

Everything else calls the four functions at the bottom (put, get, delete, delete_prefix). Tests swap the real store
for MemoryStore with use(), so they run offline and never touch a real bucket.
"""

import asyncio
import logging
from typing import Protocol
from urllib.parse import quote

import boto3
from botocore.config import Config
from botocore.exceptions import ClientError

from app.config import get_settings

logger = logging.getLogger(__name__)


class FileStore(Protocol):
    async def put(self, key: str, data: bytes, content_type: str) -> None: ...
    async def get(self, key: str) -> bytes: ...
    async def delete(self, key: str) -> int: ...
    async def delete_prefix(self, prefix: str) -> int: ...
    async def check(self) -> None: ...
    def view_url(self, key: str, filename: str, seconds: int) -> str | None: ...


def inline_disposition(filename: str) -> str:
    """Show the PDF in the browser (not download it), under its own name. filename* carries any language."""
    return f"inline; filename*=UTF-8''{quote(filename)}"


class B2Store:
    """Backblaze B2 through the S3 API.

    boto3 is not async: each call runs in a worker thread (asyncio.to_thread), so a slow upload never stops the
    server from answering other requests. One boto3 client is shared by all threads, which boto3 allows.
    """

    def __init__(self, endpoint: str, region: str, bucket: str, key_id: str, secret: str) -> None:
        self.bucket = bucket
        self.client = boto3.client(
            "s3",
            endpoint_url=endpoint,
            region_name=region,
            aws_access_key_id=key_id,
            aws_secret_access_key=secret,
            config=Config(
                signature_version="s3v4",  # how each request is signed with the secret key
                retries={"mode": "standard", "max_attempts": 3},  # retry short network or B2 errors
                connect_timeout=5,
                read_timeout=60,
            ),
        )

    async def put(self, key: str, data: bytes, content_type: str) -> None:
        await asyncio.to_thread(self.client.put_object, Bucket=self.bucket, Key=key, Body=data, ContentType=content_type)

    async def get(self, key: str) -> bytes:
        def download() -> bytes:
            try:
                return self.client.get_object(Bucket=self.bucket, Key=key)["Body"].read()
            except ClientError as error:
                if error.response.get("Error", {}).get("Code") in ("NoSuchKey", "404"):
                    raise FileNotFoundError(key) from None  # the same error MemoryStore raises
                raise

        return await asyncio.to_thread(download)

    def view_url(self, key: str, filename: str, seconds: int) -> str | None:
        """A presigned link: anyone holding it can read this one file, until it expires.

        Signed here with our secret, with no call to B2, so it is instant. The browser then downloads the PDF
        straight from B2, not through our server. The response-* fields make B2 send it as an inline PDF.
        """
        return self.client.generate_presigned_url(
            "get_object",
            Params={
                "Bucket": self.bucket, "Key": key,
                "ResponseContentType": "application/pdf",
                "ResponseContentDisposition": inline_disposition(filename),
            },
            ExpiresIn=seconds,
        )

    async def delete(self, key: str) -> int:
        """Delete one file, every version of it."""
        return await self._delete_versions(key, only_key=key)

    async def delete_prefix(self, prefix: str) -> int:
        """Delete every file whose key starts with prefix (for example all of one user's files)."""
        return await self._delete_versions(prefix)

    async def _delete_versions(self, prefix: str, only_key: str | None = None) -> int:
        """Delete files for good. Returns how many file versions were removed.

        B2 keeps old versions: a plain delete only hides a file, and its bytes stay (and still count toward
        storage). So this lists every version and deletes each one by its version id. When a user deletes a PDF,
        nothing of it is left.
        """

        def delete_all() -> int:
            removed = 0
            pages = self.client.get_paginator("list_object_versions").paginate(Bucket=self.bucket, Prefix=prefix)
            for page in pages:
                versions = [
                    {"Key": item["Key"], "VersionId": item["VersionId"]}
                    for item in page.get("Versions", []) + page.get("DeleteMarkers", [])
                    if only_key is None or item["Key"] == only_key
                ]
                if versions:  # one list page holds at most 1,000, the most one delete_objects call accepts
                    result = self.client.delete_objects(Bucket=self.bucket, Delete={"Objects": versions, "Quiet": True})
                    if errors := result.get("Errors"):
                        raise RuntimeError(f"B2 could not delete {len(errors)} file versions under {prefix}")
                    removed += len(versions)
            return removed

        return await asyncio.to_thread(delete_all)

    async def check(self) -> None:
        """Fail if the bucket can't be reached with these keys."""
        await asyncio.to_thread(self.client.head_bucket, Bucket=self.bucket)


class MemoryStore:
    """A stand-in for B2 that keeps files in a dict. Used by the tests."""

    def __init__(self) -> None:
        self.files: dict[str, bytes] = {}

    async def put(self, key: str, data: bytes, content_type: str) -> None:
        self.files[key] = data

    async def get(self, key: str) -> bytes:
        if key not in self.files:
            raise FileNotFoundError(key)
        return self.files[key]

    async def delete(self, key: str) -> int:
        return 1 if self.files.pop(key, None) is not None else 0

    async def delete_prefix(self, prefix: str) -> int:
        keys = [key for key in self.files if key.startswith(prefix)]
        for key in keys:
            del self.files[key]
        return len(keys)

    async def check(self) -> None:
        pass

    def view_url(self, key: str, filename: str, seconds: int) -> str | None:
        return None  # no links: the route sends the bytes itself


# Set at startup by connect(), or by a test with use(). None means storage is not set up, so uploads are off.
_store: FileStore | None = None


async def connect() -> None:
    """Build the B2 store from the settings and check the bucket. Without the settings, uploads stay off.

    An unreachable bucket is logged, not fatal: login and chats still work, and uploads fail with a clear error.
    """
    global _store
    settings = get_settings()
    if not settings.storage_enabled:
        logger.warning("file storage is not set up (S3_* settings); PDF upload is off")
        return
    _store = B2Store(
        settings.s3_endpoint,
        settings.s3_region,
        settings.s3_bucket,
        settings.s3_access_key_id,
        settings.s3_secret_access_key,
    )
    try:
        await _store.check()
        logger.info("file storage ready", extra={"bucket": settings.s3_bucket})
    except Exception:
        logger.exception("file storage not reachable; uploads will fail until it is")


def use(store: FileStore | None) -> None:
    """Swap the store (tests use MemoryStore)."""
    global _store
    _store = store


def enabled() -> bool:
    return _store is not None


def document_key(user_id: int, document_id: int) -> str:
    """Where a PDF's bytes live. Ids only: no filenames (no clashes, no odd characters) and no personal data."""
    return f"{_prefix()}users/{user_id}/{document_id}.pdf"


def user_prefix(user_id: int) -> str:
    """Every file of one user starts with this, so deleting an account deletes them all in one go."""
    return f"{_prefix()}users/{user_id}/"


def _prefix() -> str:
    """S3_KEY_PREFIX keeps two apps apart in one bucket. Local and live both start user ids at 1, so without it
    a local "delete account" for user 1 would delete the LIVE user 1's PDFs too."""
    from app.config import get_settings

    prefix = get_settings().s3_key_prefix.strip("/")
    return f"{prefix}/" if prefix else ""


async def put(key: str, data: bytes, content_type: str = "application/pdf") -> None:
    await _store.put(key, data, content_type)


async def get(key: str) -> bytes:
    return await _store.get(key)


async def delete(key: str) -> int:
    """Delete one file, every version of it."""
    return await _store.delete(key)


async def delete_prefix(prefix: str) -> int:
    return await _store.delete_prefix(prefix)


def view_url(key: str, filename: str, seconds: int) -> str | None:
    """A short-lived link to show the PDF, or None if the store can't make links."""
    return _store.view_url(key, filename, seconds)
