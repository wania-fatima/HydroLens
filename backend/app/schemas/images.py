"""Shapes for Module 2 (upload) and the result returned to the dashboard (docs/api_contract.md)."""
from datetime import datetime

from pydantic import BaseModel

from app.schemas.inference import InferenceResult


class ImageOut(BaseModel):
    id: int
    original_filename: str
    status: str  # uploaded | queued | processing | completed | failed (FR3.11)
    width: int | None
    height: int | None
    created_at: datetime
    queue_position: int | None = None  # 1 = next (FR4.4)
    error_message: str | None = None
    thumbnail_url: str
    result: InferenceResult | None = None  # set when status == completed


class QuotaOut(BaseModel):
    """FR3.9: what the Guest limit notice shows."""

    unlimited: bool
    limit: int | None = None
    used: int | None = None
    remaining: int | None = None
    resets_in_seconds: int | None = None  # until the oldest counted upload leaves the 1-hour window
