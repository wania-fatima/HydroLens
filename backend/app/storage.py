"""File storage for uploads and results.

Everything goes through this module, so moving from the local Docker volume to S3-compatible
object storage later (docs/data_retention.md) changes only this file. Paths saved in the database
are relative to settings.storage_dir.
"""
import uuid
from pathlib import Path

from PIL import Image

from app.config import get_settings

settings = get_settings()
KINDS = ("originals", "processed", "thumbnails", "enhanced")


def root() -> Path:
    return Path(settings.storage_dir).resolve()


def new_key(kind: str, ext: str) -> str:
    assert kind in KINDS
    key = f"{kind}/{uuid.uuid4().hex}{ext}"
    (root() / kind).mkdir(parents=True, exist_ok=True)
    return key


def save_bytes(kind: str, data: bytes, ext: str) -> str:
    key = new_key(kind, ext)
    (root() / key).write_bytes(data)
    return key


def save_image(kind: str, img: Image.Image, fmt: str) -> str:
    ext = {"JPEG": ".jpg", "PNG": ".png"}[fmt]
    key = new_key(kind, ext)
    opts = {"quality": 92, "optimize": True} if fmt == "JPEG" else {"optimize": True}
    img.save(root() / key, fmt, **opts)
    return key


def path(key: str) -> Path:
    p = (root() / key).resolve()
    if root() not in p.parents:  # never serve anything outside the storage folder
        raise ValueError("invalid storage key")
    return p


def delete(*keys: str | None) -> None:
    for key in keys:
        if key:
            try:
                path(key).unlink(missing_ok=True)
            except ValueError:
                pass


def size(key: str | None) -> int:
    """Bytes used by a stored file; 0 if there is none (expired, deleted, or never made)."""
    if not key:
        return 0
    try:
        return path(key).stat().st_size
    except (OSError, ValueError):
        return 0
