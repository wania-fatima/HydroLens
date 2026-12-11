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


def open_rgb(path, size: int) -> Image.Image:
    """Open an image for a size x size model input. For JPEGs, draft mode lets the decoder produce the image at
    1/2, 1/4 or 1/8 scale directly (DCT scaling), never smaller than needed for a long side of `size`.
    URPC images are 1920 x 1080 and every mosaic sample needs four of them: decoding at 960 x 540 instead of full
    size is several times faster, and the image is resized to `size` afterwards anyway. Boxes are normalised,
    so they are unaffected. Non-JPEG files are opened normally."""
    img = Image.open(path)
    if img.format == "JPEG":
        w, h = img.size
        r = size / max(w, h)
        img.draft("RGB", (max(1, int(w * r)), max(1, int(h * r))))
    return img.convert("RGB")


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
        img = open_rgb(self.images[i], self.size)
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


class MosaicDetectionDataset(Dataset):
    """URPC training images with mosaic + scale jitter + colour jitter (detection-only augmentation).

    Mosaic (Bochkovskiy et al., 2020, YOLOv4) puts four training images around a random centre on a
    2S x 2S canvas, then a random window of S / r pixels (r in [1 - scale, 1 + scale]) is cut around that
    centre and resized to S x S. The model sees more objects per batch, at more sizes and positions; this
    is the augmentation that matters most for the small, crowded objects of URPC. `mosaic = False` (the last
    epochs, like YOLOv8's close_mosaic) gives single letterboxed images with the same scale jitter.

    Colour jitter changes brightness / saturation slightly only: hue is left alone, because the colour cast
    is part of what the enhancement branch must learn to see through.
    Returns the same (image, targets) format as URPCDetectionDataset.
    """

    def __init__(self, split: str = "train", size: int = 640, scale: float = 0.5, mosaic: bool = True):
        self.base = URPCDetectionDataset(split, size, train=False)
        self.size, self.scale, self.mosaic = size, scale, mosaic

    def __len__(self) -> int:
        return len(self.base)

    def _load(self, i: int):
        """Image resized so its long side is `size`, and its labels as pixel xyxy [cls, x1, y1, x2, y2]."""
        img = open_rgb(self.base.images[i], self.size)
        lab = self.base._load_labels(self.base.images[i])
        w, h = img.size
        r = self.size / max(w, h)
        img = img.resize((max(1, round(w * r)), max(1, round(h * r))), Image.BILINEAR)
        w, h = img.size
        xyxy = np.stack([lab[:, 0], (lab[:, 1] - lab[:, 3] / 2) * w, (lab[:, 2] - lab[:, 4] / 2) * h,
                         (lab[:, 1] + lab[:, 3] / 2) * w, (lab[:, 2] + lab[:, 4] / 2) * h], 1)
        if random.random() < 0.5:
            img = img.transpose(Image.FLIP_LEFT_RIGHT)
            xyxy[:, [1, 3]] = w - xyxy[:, [3, 1]]
        return img, xyxy.reshape(-1, 5)

    def __getitem__(self, i: int):
        s = self.size
        if self.mosaic:
            canvas = Image.new("RGB", (2 * s, 2 * s), (114, 114, 114))
            xc, yc = (random.uniform(0.5 * s, 1.5 * s) for _ in range(2))
            boxes = []
            for k, j in enumerate([i] + random.choices(range(len(self)), k=3)):
                img, lab = self._load(j)
                w, h = img.size
                x0 = xc - w if k in (0, 2) else xc         # 0 top-left, 1 top-right, 2 bottom-left, 3 bottom-right
                y0 = yc - h if k in (0, 1) else yc
                canvas.paste(img, (round(x0), round(y0)))
                lab[:, [1, 3]] += round(x0)
                lab[:, [2, 4]] += round(y0)
                boxes.append(lab)
            boxes = np.concatenate(boxes)
            area0 = (boxes[:, 3] - boxes[:, 1]) * (boxes[:, 4] - boxes[:, 2])
            boxes[:, 1:] = boxes[:, 1:].clip(0, 2 * s)    # a tile hanging off the canvas is cut: so are its boxes
            cx, cy = xc, yc
        else:
            img, boxes = self._load(i)
            canvas = Image.new("RGB", (2 * s, 2 * s), (114, 114, 114))
            ox, oy = (s - img.size[0]) // 2 + s // 2, (s - img.size[1]) // 2 + s // 2
            canvas.paste(img, (ox, oy))
            boxes[:, [1, 3]] += ox
            boxes[:, [2, 4]] += oy
            cx = cy = s
            area0 = (boxes[:, 3] - boxes[:, 1]) * (boxes[:, 4] - boxes[:, 2])

        r = random.uniform(1 - self.scale, 1 + self.scale)             # zoom: >1 in, <1 out
        win = s / r
        left = cx - win / 2 + random.uniform(-0.1, 0.1) * win
        top = cy - win / 2 + random.uniform(-0.1, 0.1) * win
        out = canvas.crop((round(left), round(top), round(left + win), round(top + win))).resize((s, s), Image.BILINEAR)
        if len(boxes):
            boxes[:, [1, 3]] = ((boxes[:, [1, 3]] - left) * r).clip(0, s)
            boxes[:, [2, 4]] = ((boxes[:, [2, 4]] - top) * r).clip(0, s)
            bw, bh = boxes[:, 3] - boxes[:, 1], boxes[:, 4] - boxes[:, 2]
            keep = (bw > 2) & (bh > 2) & (bw * bh > 0.25 * area0 * r * r)  # drop boxes mostly cut away
            boxes = boxes[keep]

        arr = np.asarray(out, dtype=np.float32) / 255.0
        arr = arr * random.uniform(0.75, 1.25)                                   # brightness
        grey = arr.mean(-1, keepdims=True)
        arr = (grey + (arr - grey) * random.uniform(0.7, 1.3)).clip(0, 1)        # saturation
        labels = np.zeros((len(boxes), 5), np.float32)
        if len(boxes):
            labels[:, 0] = boxes[:, 0]
            labels[:, 1] = (boxes[:, 1] + boxes[:, 3]) / 2 / s
            labels[:, 2] = (boxes[:, 2] + boxes[:, 4]) / 2 / s
            labels[:, 3] = (boxes[:, 3] - boxes[:, 1]) / s
            labels[:, 4] = (boxes[:, 4] - boxes[:, 2]) / s
        return torch.from_numpy(np.ascontiguousarray(arr)).permute(2, 0, 1), torch.from_numpy(labels)
