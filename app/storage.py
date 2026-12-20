"""Object storage helper supporting Azure Blob Storage with local disk fallback."""

from __future__ import annotations

import re
import uuid
from pathlib import Path

from app.config import (
    AZURE_STORAGE_CONNECTION_STRING,
    AZURE_STORAGE_CONTAINER,
    MAX_UPLOAD_BYTES,
    UPLOADS_DIR,
)

try:
    from azure.core.exceptions import ResourceExistsError  # type: ignore
    from azure.storage.blob import BlobServiceClient, ContentSettings  # type: ignore

    _AZURE_SDK_AVAILABLE = True
except ImportError:
    _AZURE_SDK_AVAILABLE = False

_SAFE_NAME_RE = re.compile(r"[^A-Za-z0-9._-]+")


def get_storage_backend_name() -> str:
    if AZURE_STORAGE_CONNECTION_STRING and _AZURE_SDK_AVAILABLE:
        return "azure_blob"
    return "local_disk"


def sanitize_filename(raw_name: str) -> str:
    base = Path(raw_name or "attachment.bin").name
    cleaned = _SAFE_NAME_RE.sub("_", base).strip("._")
    if not cleaned:
        cleaned = "attachment.bin"
    return f"{uuid.uuid4().hex[:10]}_{cleaned[:120]}"


def upload_attachment(
    filename: str,
    content: bytes,
    content_type: str | None = None,
) -> tuple[str, str, str]:
    """Store an uploaded ticket attachment safely.

    Returns (safe_filename, attachment_url, storage_backend).
    """
    if len(content) > MAX_UPLOAD_BYTES:
        raise ValueError("Attachment exceeds the 5 MB upload limit.")

    safe_name = sanitize_filename(filename)

    if AZURE_STORAGE_CONNECTION_STRING and _AZURE_SDK_AVAILABLE:
        client = BlobServiceClient.from_connection_string(
            AZURE_STORAGE_CONNECTION_STRING
        )
        container_client = client.get_container_client(AZURE_STORAGE_CONTAINER)
        try:
            container_client.create_container(public_access="blob")
        except ResourceExistsError:
            pass

        blob_client = container_client.get_blob_client(safe_name)
        settings = ContentSettings(
            content_type=content_type or "application/octet-stream"
        )
        blob_client.upload_blob(content, overwrite=True, content_settings=settings)
        return safe_name, blob_client.url, "azure_blob"

    UPLOADS_DIR.mkdir(parents=True, exist_ok=True)
    target = UPLOADS_DIR / safe_name
    target.write_bytes(content)
    return safe_name, f"/uploads/{safe_name}", "local_disk"
