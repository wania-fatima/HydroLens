"""UniMambaPredictor: the trained UniMamba (enhancement + detection in one network) behind `Predictor`.

One forward pass per image, as in the SRS (SI-5: no YOLO at run time):
  1. the upload (longest side <= 1024 px) is letterboxed to 640 x 640, exactly as in training and evaluation
     (aspect ratio kept, grey 114 padding, bilinear resize with antialiasing like PIL);
  2. UniMamba returns the enhanced 640 image and the detections (class-wise NMS, `postprocess`);
  3. boxes are mapped back to the upload's pixels;
  4. the enhanced image is returned at the upload's full size. The decoder is residual (enhanced = input +
     correction), so the 640 px correction is cropped from the padding, upsampled and added to the full-size
     upload: the colour fix comes from the network and the fine detail from the original pixels.

Needs PyTorch + torchvision and the model code `hydrolens_ml` (the ml/ package of this repo: copied into the
Docker image, or found next to backend/ when run from a checkout).
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

from app.inference import Predictor, RawDetection

PAD = 114 / 255.0  # letterbox grey, as in hydrolens_ml.data.detection.letterbox


def _import_model_code():
    try:
        import hydrolens_ml  # noqa: F401  (inside the Docker image)
    except ImportError:
        ml_dir = Path(__file__).resolve().parents[3] / "ml"  # repo checkout: <repo>/ml/hydrolens_ml
        if not (ml_dir / "hydrolens_ml").is_dir():
            raise
        sys.path.insert(0, str(ml_dir))
    from hydrolens_ml.models.unimamba import UniMamba, postprocess
    return UniMamba, postprocess


class UniMambaPredictor(Predictor):
    def __init__(self, checkpoint: str | Path, device: str = "cpu", size: int = 640, conf: float = 0.25,
                 iou: float = 0.6, max_det: int = 300):
        import torch

        checkpoint = Path(checkpoint)
        if not checkpoint.is_file():
            raise FileNotFoundError(f"UniMamba checkpoint not found: {checkpoint}. Put best.pt there or set "
                                    "MODEL_CHECKPOINT in backend/.env.")
        UniMamba, self._postprocess = _import_model_code()
        # weights_only: the checkpoint is plain tensors + dicts, so nothing in it can run code when loaded
        ck = torch.load(checkpoint, map_location="cpu", weights_only=True)
        self.model = UniMamba(**ck["config"], pretrained=False)
        self.model.load_state_dict(ck["state_dict"])
        self.model.eval().to(device)
        self.device, self.size, self.conf, self.iou, self.max_det = device, size, conf, iou, max_det
        self.version = f"unimamba-epoch{ck.get('epoch', 'x')}"
        self.metrics = ck.get("metrics", {})

    def predict(self, image_rgb: np.ndarray) -> tuple[np.ndarray, list[RawDetection]]:
        import torch
        import torch.nn.functional as F

        h, w = image_rgb.shape[:2]
        s = self.size
        r = s / max(h, w)
        nw, nh = max(1, round(w * r)), max(1, round(h * r))
        px, py = (s - nw) // 2, (s - nh) // 2

        full = torch.from_numpy(np.array(image_rgb, dtype=np.uint8)).permute(2, 0, 1)[None].float().div_(255.0)
        small = F.interpolate(full, size=(nh, nw), mode="bilinear", align_corners=False, antialias=True)
        canvas = torch.full((1, 3, s, s), PAD)
        canvas[..., py:py + nh, px:px + nw] = small

        with torch.inference_mode():
            out = self.model(canvas.to(self.device))
            dets = self._postprocess(out["det"], conf=self.conf, iou=self.iou, max_det=self.max_det)[0].float().cpu()
            enhanced = out["enhanced"][..., py:py + nh, px:px + nw].float().cpu()

        correction = F.interpolate(enhanced - small, size=(h, w), mode="bilinear", align_corners=False)
        result = (full + correction).clamp_(0, 1).mul_(255).round_().byte()[0].permute(1, 2, 0).numpy()

        detections = []
        for x1, y1, x2, y2, score, cls in dets.tolist():
            x1, x2 = (min(max((v - px) / r, 0.0), w) for v in (x1, x2))
            y1, y2 = (min(max((v - py) / r, 0.0), h) for v in (y1, y2))
            if x2 - x1 >= 1 and y2 - y1 >= 1:   # a box that was entirely in the padding
                detections.append(RawDetection(int(cls), float(score), x1, y1, x2, y2))
        return result, detections
