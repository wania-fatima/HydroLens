"""The inference contract between the model and the web app (see docs/api_contract.md).

Every model backend (stub, baseline, UniMamba) must produce exactly this shape,
so the frontend never changes when the model is swapped.
"""
from pydantic import BaseModel, Field

SPECIES = ("holothurian", "echinus", "scallop", "starfish")  # URPC2020 class order (LI-1)
SPECIES_COLORS = {  # FR2.4 / UI-4
    "holothurian": "#22c55e",  # green
    "echinus": "#f97316",  # orange
    "scallop": "#3b82f6",  # blue
    "starfish": "#eab308",  # yellow
}


class BBox(BaseModel):
    """Pixel coordinates in the processed image (longest side 1024 px)."""

    x1: float
    y1: float
    x2: float
    y2: float


class Detection(BaseModel):
    class_id: int = Field(ge=0, le=3)
    class_name: str
    confidence: float = Field(ge=0.0, le=1.0)
    bbox: BBox


class InferenceResult(BaseModel):
    image_id: int
    width: int
    height: int
    original_image_url: str
    enhanced_image_url: str
    detections: list[Detection]
    num_detections: int
    avg_confidence: float | None
    processing_ms: float
    model_version: str
