"""Paired enhancement datasets (UIEB, EUVP): degraded input -> reference target."""
import json
import random
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from torch.utils.data import Dataset

from hydrolens_ml import paths


def _to_tensor(img: Image.Image) -> torch.Tensor:
    return torch.from_numpy(np.asarray(img, dtype=np.float32) / 255.0).permute(2, 0, 1)


class PairedEnhancementDataset(Dataset):
    """Returns (input, target) as float tensors in [0, 1], shape 3 x size x size.

    train=True  -> random resized crop + horizontal flip, applied identically to both images
    train=False -> plain resize to size x size (deterministic, for PSNR/SSIM evaluation)
    """

    def __init__(self, pairs: list[dict], size: int = 256, train: bool = True, root: Path = paths.RAW_DIR):
        self.pairs, self.size, self.train, self.root = pairs, size, train, root

    @classmethod
    def uieb(cls, split: str, **kw) -> "PairedEnhancementDataset":
        return cls(json.loads(paths.UIEB_SPLIT_FILE.read_text())[split], **kw)

    @classmethod
    def euvp(cls, **kw) -> "PairedEnhancementDataset":
        return cls(json.loads(paths.EUVP_PAIRS_FILE.read_text())["train"], **kw)

    def __len__(self) -> int:
        return len(self.pairs)

    def __getitem__(self, i: int):
        p = self.pairs[i]
        x = Image.open(self.root / p["input"]).convert("RGB")
        y = Image.open(self.root / p["target"]).convert("RGB")
        if y.size != x.size:
            y = y.resize(x.size, Image.BICUBIC)
        if self.train:
            w, h = x.size
            s = random.uniform(0.6, 1.0)
            cw, ch = int(w * s), int(h * s)
            left, top = random.randint(0, w - cw), random.randint(0, h - ch)
            box = (left, top, left + cw, top + ch)
            x, y = x.crop(box), y.crop(box)
            if random.random() < 0.5:
                x, y = x.transpose(Image.FLIP_LEFT_RIGHT), y.transpose(Image.FLIP_LEFT_RIGHT)
        x = x.resize((self.size, self.size), Image.BICUBIC)
        y = y.resize((self.size, self.size), Image.BICUBIC)
        return _to_tensor(x), _to_tensor(y)
