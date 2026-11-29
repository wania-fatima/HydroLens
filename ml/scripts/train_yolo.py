"""Train the YOLOv8 detection baseline on URPC2020. Run from the ml/ folder:

    python -m scripts.train_yolo --project /content/drive/MyDrive/hydrolens/runs

Detection protocol (shared by every detection model in this project):
  train = URPC2020 train (5,543)   val = URPC2020 valid (1,200)   test = URPC2020 test (800)
  4 classes: holothurian, echinus, scallop, starfish; 640 x 640 input; COCO-pretrained start.

Resumable: if <project>/<name>/weights/last.pt exists, Ultralytics continues that run.
Outputs: <project>/<name>/weights/{best,last}.pt, results.csv, training plots.
"""
import argparse
from pathlib import Path

from ultralytics import YOLO

from hydrolens_ml import paths


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--project", type=Path, default=paths.RUNS_DIR)
    p.add_argument("--name", default="yolov8s_urpc")
    p.add_argument("--model", default="yolov8s.pt", help="yolov8n.pt (fast) / yolov8s.pt / yolov8m.pt")
    p.add_argument("--epochs", type=int, default=80)
    p.add_argument("--batch", type=int, default=16)
    p.add_argument("--imgsz", type=int, default=640)
    p.add_argument("--workers", type=int, default=2)
    p.add_argument("--fraction", type=float, default=1.0, help="<1 trains on a subset (smoke test)")
    p.add_argument("--device", default=None)
    a = p.parse_args()

    last = a.project / a.name / "weights" / "last.pt"
    if last.exists():
        print("Resuming", last)
        YOLO(str(last)).train(resume=True)
        return
    YOLO(a.model).train(
        data=str(paths.URPC_YAML), epochs=a.epochs, imgsz=a.imgsz, batch=a.batch, workers=a.workers,
        project=str(a.project), name=a.name, exist_ok=True, patience=25, seed=0, fraction=a.fraction,
        cos_lr=True, close_mosaic=10, device=a.device, plots=True,
    )


if __name__ == "__main__":
    main()
