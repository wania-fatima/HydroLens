"""Model serving layer.

The backend only talks to `Predictor`. Phase 0 ships a `StubPredictor` (a classical
gray-world colour correction, no detections) so the whole web app can be built and
tested before any network is trained. Later phases add BaselinePredictor
(FUnIE-GAN + YOLOv8) and UniMambaPredictor behind the same interface.
"""
from abc import ABC, abstractmethod
from dataclasses import dataclass
from functools import lru_cache

import numpy as np

from app.config import get_settings


@dataclass
class RawDetection:
    class_id: int
    confidence: float
    x1: float
    y1: float
    x2: float
    y2: float


class Predictor(ABC):
    version: str

    @abstractmethod
    def predict(self, image_rgb: np.ndarray) -> tuple[np.ndarray, list[RawDetection]]:
        """image_rgb: HxWx3 uint8 (already resized to 1024 longest side).
        Returns (enhanced HxWx3 uint8, detections after NMS in the same pixel space)."""


class StubPredictor(Predictor):
    version = "stub-grayworld-0.1"

    def predict(self, image_rgb: np.ndarray) -> tuple[np.ndarray, list[RawDetection]]:
        img = image_rgb.astype(np.float32)
        means = img.reshape(-1, 3).mean(axis=0) + 1e-6
        img *= means.mean() / means  # gray-world white balance
        lo, hi = np.percentile(img, (1, 99))
        img = (img - lo) / max(hi - lo, 1e-6) * 255.0  # contrast stretch
        return np.clip(img, 0, 255).astype(np.uint8), []


@lru_cache
def get_predictor() -> Predictor:
    backend = get_settings().model_backend
    if backend == "stub":
        return StubPredictor()
    raise NotImplementedError(f"Model backend '{backend}' is added in a later phase")
