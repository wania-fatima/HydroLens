"""Train the YOLOv8 detection baseline on URPC2020. Run from the ml/ folder:

    python -m scripts.train_yolo --project /content/drive/MyDrive/hydrolens/runs
    python -m scripts.train_yolo --project /kaggle/working/runs --max-hours 11   # Kaggle 12 h limit

Detection protocol (shared by every detection model in this project):
  train = URPC2020 train (5,543)   val = URPC2020 valid (1,200)   test = URPC2020 test (800)
  4 classes: holothurian, echinus, scallop, starfish; 640 x 640 input; COCO-pretrained start.

Resumable: if <project>/<name>/weights/last.pt exists, Ultralytics continues that run, also on another
machine (Colab -> Kaggle): the dataset file and output folder are re-pointed at this machine.
--max-hours stops cleanly after the epoch that crosses the limit, keeping last.pt resumable, so a
session that is about to be killed loses nothing. A finished run is reported and left alone.
Outputs: <project>/<name>/weights/{best,last}.pt, results.csv, training plots.
"""
import argparse
import time
from pathlib import Path

import torch

from hydrolens_ml import paths


def run_state(last: Path) -> tuple[bool, int, int]:
    """(finished, epochs done, epochs planned) of a run from its last.pt.

    Ultralytics sets epoch = -1 when it finalises a run (all epochs, or early stop by patience).
    """
    ckpt = torch.load(last, map_location="cpu", weights_only=False)
    planned = int(ckpt.get("train_args", {}).get("epochs", 0))
    if ckpt.get("epoch", -1) == -1:
        return True, planned, planned
    return False, int(ckpt["epoch"]) + 1, planned


class _TimeUp(Exception):
    pass


def add_time_limit(model, hours: float | None) -> None:
    """Stop right after last.pt is saved once `hours` have passed (last.pt stays resumable)."""
    if not hours:
        return
    t0 = time.time()

    def check(trainer):
        # not when the run ends anyway (last epoch, or early stop), so it is finalised normally
        if time.time() - t0 > hours * 3600 and trainer.epoch + 1 < trainer.epochs and not trainer.stop:
            raise _TimeUp(trainer.epoch + 1)

    model.add_callback("on_model_save", check)


def main(argv: list[str] | None = None) -> str:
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
    p.add_argument("--max-hours", type=float, default=None,
                   help="stop cleanly (resumable) after the epoch that crosses this many hours")
    a = p.parse_args(argv)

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
            # last.pt remembers the dataset file and output folder of the machine that started the
            # run (e.g. /content/... on Colab). Point both at THIS machine so a run can move hosts.
            model.train(resume=True, data=str(paths.URPC_YAML), save_dir=str(run_dir),
                        workers=a.workers, **({"device": a.device} if a.device else {}))
        else:
            model = YOLO(a.model)
            add_time_limit(model, a.max_hours)
            model.train(
                data=str(paths.URPC_YAML), epochs=a.epochs, imgsz=a.imgsz, batch=a.batch,
                workers=a.workers, project=str(a.project), name=a.name, exist_ok=True, patience=25,
                seed=0, fraction=a.fraction, cos_lr=True, close_mosaic=10, device=a.device, plots=True,
            )
    except _TimeUp as e:
        print(f"\nTime limit of {a.max_hours} h reached after epoch {e}. last.pt is saved: run this "
              "again in the next session to continue.")
        return "paused"
    return "finished"


if __name__ == "__main__":
    main()
