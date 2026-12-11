"""Score detection on the held-out URPC2020 test split (800 images). Run from ml/:

    python -m scripts.eval_detection --weights .../yolov8s_urpc/weights/best.pt \
        --funie .../funie_gan/best.pt --out .../eval_detection

Rows in the results table:
  yolo_raw             YOLOv8 on the original underwater images
  funie_then_yolo      cascade: FUnIE-GAN enhances each image first, then the SAME YOLOv8 detects
                       (YOLO never saw enhanced images in training: shows the domain-shift problem)
  funie_then_yolo_ft   fair cascade: FUnIE-GAN first, then a YOLOv8 fine-tuned on FUnIE-enhanced URPC train
                       images (--cascade-weights, from scripts.train_cascade_yolo): the strong two-stage baseline
                       that UniMamba's single unified model must beat
Enhanced copies of the URPC splits are cached in <data>/processed/urpc_funie/<split>/.
Writes results.json and results.md (overall + per-class AP).
"""
import argparse
import json
import shutil
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
import yaml
from PIL import Image
from ultralytics import YOLO

from hydrolens_ml import paths
from hydrolens_ml.models.enhancement.funie_gan import FUnIEGenerator

IMG_EXT = {".png", ".jpg", ".jpeg"}


@torch.no_grad()
def enhance_image(gen: FUnIEGenerator, img: Image.Image, max_side: int, device: str) -> Image.Image:
    """Resize longest side to max_side, reflect-pad to a multiple of 32, enhance, crop back."""
    w, h = img.size
    r = max_side / max(w, h)
    img = img.resize((max(32, round(w * r)), max(32, round(h * r))), Image.BICUBIC)
    x = torch.from_numpy(np.asarray(img, dtype=np.float32) / 127.5 - 1).permute(2, 0, 1)[None].to(device)
    H, W = x.shape[2:]
    x = F.pad(x, (0, (-W) % 32, 0, (-H) % 32), mode="reflect")
    y = gen(x)[0, :, :H, :W]
    y = ((y.clamp(-1, 1) + 1) * 127.5 + 0.5).byte().permute(1, 2, 0).cpu().numpy()
    return Image.fromarray(y)


ENHANCED_ROOT = paths.PROCESSED_DIR / "urpc_funie"


def build_enhanced_split(funie_ckpt: Path, max_side: int, device: str, split: str = "test",
                         root: Path | None = None) -> Path:
    """FUnIE-GAN-enhanced copy of one URPC split (images + the same labels); returns the root holding <split>/."""
    root = root or ENHANCED_ROOT
    src = paths.URPC_DIR / split
    dst = root / split
    images = sorted(p for p in (src / "images").iterdir() if p.suffix.lower() in IMG_EXT)
    stamp = json.dumps({"ckpt": str(funie_ckpt.resolve()), "mtime": funie_ckpt.stat().st_mtime,
                        "max_side": max_side})
    meta = root / f"{split}.meta.json"
    if meta.exists() and meta.read_text() == stamp and len(list((dst / "images").iterdir())) == len(images):
        print(f"Using cached enhanced {split} split:", dst)
        return root
    shutil.rmtree(dst, ignore_errors=True)  # stale cache from another checkpoint/size
    gen = FUnIEGenerator()
    gen.load_state_dict(torch.load(funie_ckpt, map_location=device, weights_only=False)["state_dict"])
    gen.to(device).eval()
    (dst / "images").mkdir(parents=True, exist_ok=True)
    shutil.copytree(src / "labels", dst / "labels", dirs_exist_ok=True)
    t0 = time.time()
    for i, p in enumerate(images):
        enhance_image(gen, Image.open(p).convert("RGB"), max_side, device).save(dst / "images" / f"{p.stem}.jpg", quality=95)
        if i % 100 == 0:
            print(f"  enhanced {i}/{len(images)}", flush=True)
    print(f"Enhanced {len(images)} {split} images in {time.time() - t0:.0f}s")
    meta.write_text(stamp)
    return root


def evaluate(weights: Path, root: Path, name: str, out: Path, imgsz: int, batch: int) -> dict:
    cfg = {"path": root.as_posix(), "train": "test/images", "val": "test/images", "test": "test/images",
           "nc": 4, "names": list(paths.SPECIES)}
    data_yaml = out / f"{name}.yaml"
    data_yaml.write_text(yaml.safe_dump(cfg, sort_keys=False))
    m = YOLO(str(weights)).val(data=str(data_yaml), split="test", imgsz=imgsz, batch=batch,
                               project=str(out), name=name, exist_ok=True, plots=True, verbose=False)
    per_class = {paths.SPECIES[c]: float(ap) for c, ap in zip(m.box.ap_class_index, m.box.ap50)}
    return {"precision": float(m.box.mp), "recall": float(m.box.mr), "map50": float(m.box.map50),
            "map50_95": float(m.box.map), "ap50_per_class": per_class,
            "ms_per_image": float(sum(m.speed.values()))}


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--weights", type=Path, required=True, help="YOLOv8 best.pt")
    p.add_argument("--funie", type=Path, help="FUnIE-GAN best.pt (adds the cascade row)")
    p.add_argument("--cascade-weights", type=Path,
                   help="YOLOv8 fine-tuned on FUnIE-enhanced images (adds the fair cascade row; needs --funie)")
    p.add_argument("--out", type=Path, default=paths.RUNS_DIR / "eval_detection")
    p.add_argument("--imgsz", type=int, default=640)
    p.add_argument("--batch", type=int, default=16)
    a = p.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    device = "cuda" if torch.cuda.is_available() else "cpu"

    results = {"yolo_raw": evaluate(a.weights, paths.URPC_DIR, "yolo_raw", a.out, a.imgsz, a.batch)}
    if a.funie:
        root = build_enhanced_split(a.funie, a.imgsz, device)
        results["funie_then_yolo"] = evaluate(a.weights, root, "funie_then_yolo", a.out, a.imgsz, a.batch)
        if a.cascade_weights:
            results["funie_then_yolo_ft"] = evaluate(a.cascade_weights, root, "funie_then_yolo_ft", a.out,
                                                     a.imgsz, a.batch)

    (a.out / "results.json").write_text(json.dumps({"dataset": "URPC2020 test (800 images)", "results": results}, indent=2))
    sp = paths.SPECIES
    lines = [f"URPC2020 test (800 images), {a.imgsz} px. AP columns are AP@0.5 per class.", "",
             "| Method | Precision | Recall | mAP@0.5 | mAP@0.5:0.95 | " + " | ".join(sp) + " |",
             "|---|---|---|---|---|" + "---|" * len(sp)]
    for name, r in results.items():
        cls = " | ".join(f"{r['ap50_per_class'].get(s, 0):.3f}" for s in sp)
        lines.append(f"| {name} | {r['precision']:.3f} | {r['recall']:.3f} | {r['map50']:.3f} | {r['map50_95']:.3f} | {cls} |")
    (a.out / "results.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
