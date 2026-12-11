"""Fair two-stage baseline: fine-tune YOLOv8s on FUnIE-GAN-enhanced URPC2020 images. Run from ml/:

    python -m scripts.train_cascade_yolo --funie .../funie_gan/best.pt --weights .../yolov8s_urpc/weights/best.pt \
        --project /kaggle/working/runs --max-hours 10.5
    python -m scripts.eval_detection --weights .../yolov8s_urpc/weights/best.pt --funie .../funie_gan/best.pt \
        --cascade-weights /kaggle/working/runs/yolov8s_urpc_funie/weights/best.pt --out .../eval_detection

Why: in the first cascade row (funie_then_yolo, 42.7% mAP@0.5) the detector was trained on raw images and tested on
enhanced ones, so part of the drop is plain domain shift. An examiner can call that baseline unfair. Here the
detector is trained on the same kind of images it is tested on:

  1. FUnIE-GAN enhances URPC train, valid and test (cached in <data>/processed/urpc_funie/, ~2 ms per image on a T4)
  2. YOLOv8s starts from our raw-image YOLOv8s best.pt and is fine-tuned on enhanced train, best epoch picked on
     enhanced valid, with the same recipe as scripts.train_yolo (640 px, cosine LR, mosaic off for the last 10
     epochs, early stop after 25 epochs without improvement, seed 0)
  3. eval_detection --cascade-weights scores it on enhanced test: the row funie_then_yolo_ft

Resumable and --max-hours, as in train_yolo (the helpers are shared).
"""
import argparse
from pathlib import Path

import torch
import yaml

from hydrolens_ml import paths
from scripts.eval_detection import ENHANCED_ROOT, build_enhanced_split
from scripts.train_yolo import _TimeUp, add_time_limit, run_state


def write_data_yaml(root: Path) -> Path:
    cfg = {"path": root.as_posix(), "train": "train/images", "val": "valid/images", "test": "test/images",
           "nc": len(paths.SPECIES), "names": list(paths.SPECIES)}
    out = root / "urpc_funie.yaml"
    out.write_text(yaml.safe_dump(cfg, sort_keys=False))
    return out


def main(argv: list[str] | None = None) -> str:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--funie", type=Path, required=True, help="FUnIE-GAN best.pt")
    p.add_argument("--weights", type=Path, required=True, help="YOLOv8s trained on raw URPC (start point)")
    p.add_argument("--project", type=Path, default=paths.RUNS_DIR)
    p.add_argument("--name", default="yolov8s_urpc_funie")
    p.add_argument("--epochs", type=int, default=40)
    p.add_argument("--batch", type=int, default=16)
    p.add_argument("--imgsz", type=int, default=640)
    p.add_argument("--workers", type=int, default=2)
    p.add_argument("--fraction", type=float, default=1.0, help="<1 trains on a subset (smoke test)")
    p.add_argument("--device", default=None)
    p.add_argument("--max-hours", type=float, default=None)
    p.add_argument("--data-root", type=Path, default=ENHANCED_ROOT, help="where the enhanced splits are cached")
    a = p.parse_args(argv)

    device = "cuda" if torch.cuda.is_available() else "cpu"
    for split in ("train", "valid", "test"):
        build_enhanced_split(a.funie, a.imgsz, device, split, root=a.data_root)
    data_yaml = write_data_yaml(a.data_root)

    from ultralytics import YOLO

    run_dir = a.project / a.name
    last = run_dir / "weights" / "last.pt"
    try:
        if last.exists():
            finished, done, planned = run_state(last)
            if finished:
                print(f"{a.name} is already finished ({planned} epochs planned). Nothing to train.")
                return "finished"
            print(f"Resuming {last} (epoch {done}/{planned} done)")
            model = YOLO(str(last))
            add_time_limit(model, a.max_hours)
            model.train(resume=True, data=str(data_yaml), save_dir=str(run_dir), workers=a.workers,
                        **({"device": a.device} if a.device else {}))
        else:
            model = YOLO(str(a.weights))
            add_time_limit(model, a.max_hours)
            model.train(data=str(data_yaml), epochs=a.epochs, imgsz=a.imgsz, batch=a.batch, workers=a.workers,
                        project=str(a.project), name=a.name, exist_ok=True, patience=25, seed=0,
                        fraction=a.fraction, cos_lr=True, close_mosaic=10, device=a.device, plots=True)
    except _TimeUp as e:
        print(f"\nTime limit of {a.max_hours} h reached after epoch {e}. last.pt is saved: run this "
              "again in the next session to continue.")
        return "paused"
    return "finished"


if __name__ == "__main__":
    main()
