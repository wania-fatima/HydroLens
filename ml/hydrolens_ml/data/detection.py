"""URPC2020 detection dataset in YOLO label format (class cx cy w h, normalised).

Used by the custom UniMamba training loop. The YOLOv8 baseline uses Ultralytics'
own loader with data/processed/urpc2020.yaml instead.
"""
import random

import numpy as np
import torch
from PIL import Image
from torch.utils.data import Dataset

from hydrolens_ml import paths

IMG_EXT = {".png", ".jpg", ".jpeg"}


def letterbox(img: Image.Image, size: int) -> tuple[Image.Image, float, tuple[int, int]]:
    """Resize keeping aspect ratio and pad to size x size. Returns (image, scale, (pad_x, pad_y))."""
    w, h = img.size
    r = size / max(w, h)
    nw, nh = round(w * r), round(h * r)
    canvas = Image.new("RGB", (size, size), (114, 114, 114))
    px, py = (size - nw) // 2, (size - nh) // 2
    canvas.paste(img.resize((nw, nh), Image.BILINEAR), (px, py))
    return canvas, r, (px, py)


class URPCDetectionDataset(Dataset):
    """Returns (image 3xSxS float [0,1], targets Nx5 [cls, cx, cy, w, h] normalised to the S x S canvas)."""

    def __init__(self, split: str = "train", size: int = 640, train: bool | None = None):
        self.dir = paths.URPC_DIR / split
        self.images = sorted(p for p in (self.dir / "images").iterdir() if p.suffix.lower() in IMG_EXT)
        self.size = size
        self.train = (split == "train") if train is None else train

    def __len__(self) -> int:
        return len(self.images)

    def _load_labels(self, img_path) -> np.ndarray:
        f = self.dir / "labels" / f"{img_path.stem}.txt"
        rows = [line.split() for line in f.read_text().split("\n") if line.strip()]
        return np.array(rows, dtype=np.float32).reshape(-1, 5)

    def __getitem__(self, i: int):
        img = Image.open(self.images[i]).convert("RGB")
        labels = self._load_labels(self.images[i])
        w, h = img.size
        if self.train and random.random() < 0.5:
            img = img.transpose(Image.FLIP_LEFT_RIGHT)
            labels[:, 1] = 1.0 - labels[:, 1]
        canvas, r, (px, py) = letterbox(img, self.size)
        if len(labels):  # map normalised-to-original -> normalised-to-canvas
            labels[:, 1] = (labels[:, 1] * w * r + px) / self.size
            labels[:, 2] = (labels[:, 2] * h * r + py) / self.size
            labels[:, 3] = labels[:, 3] * w * r / self.size
            labels[:, 4] = labels[:, 4] * h * r / self.size
        x = torch.from_numpy(np.asarray(canvas, dtype=np.float32) / 255.0).permute(2, 0, 1)
        return x, torch.from_numpy(labels)


def detection_collate(batch):
    """Stacks images; targets become one Mx6 tensor [batch_idx, cls, cx, cy, w, h]."""
    imgs, targets = zip(*batch)
    rows = [torch.cat([torch.full((len(t), 1), float(b)), t], 1) for b, t in enumerate(targets)]
    return torch.stack(imgs), torch.cat(rows) if rows else torch.zeros(0, 6)
