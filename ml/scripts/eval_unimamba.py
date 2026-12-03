"""Score a trained UniMamba on the held-out test splits, in the same format as the baseline tables. Run from ml/:

    python -m scripts.eval_unimamba --weights /kaggle/working/runs/unimamba/best.pt --out /kaggle/working/runs/eval_unimamba

  * enhancement: UIEB test (90 pairs, 256 x 256), PSNR / SSIM / UIQM / UCIQE, as scripts.eval_enhancement
  * detection:   URPC2020 test (800 images, 640 px), P / R / mAP@0.5 / mAP@0.5:0.95 / per-class AP@0.5,
                 the protocol of scripts.eval_detection (conf 0.001, NMS IoU 0.7, max 300 boxes)
Baseline rows (FUnIE-GAN, YOLOv8s, FUnIE-GAN -> YOLOv8s) are copied in from their results.json when
--baselines points to the runs folder, so one table holds the whole comparison (PER-4).
Writes results.json, results.md and comparison.png (input / UniMamba / reference).
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch
from torch.utils.data import DataLoader, Subset
from torchvision.utils import save_image

from hydrolens_ml import paths
from hydrolens_ml.data.enhancement import PairedEnhancementDataset
from hydrolens_ml.evaluation import evaluate_detection, evaluate_enhancement, load_unimamba


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--weights", type=Path, required=True)
    p.add_argument("--out", type=Path, default=paths.RUNS_DIR / "eval_unimamba")
    p.add_argument("--baselines", type=Path, help="runs folder holding eval_enhancement/ and eval_detection/")
    p.add_argument("--imgsz", type=int, default=640)
    p.add_argument("--enh-size", type=int, default=256)
    p.add_argument("--workers", type=int, default=2)
    p.add_argument("--limit", type=int, default=0)
    p.add_argument("--name", default="unimamba", help="row name in the tables (e.g. unimamba_no_skips)")
    a = p.parse_args(argv)
    a.out.mkdir(parents=True, exist_ok=True)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = load_unimamba(a.weights, device)

    ds = PairedEnhancementDataset.uieb("test", size=a.enh_size, train=False)
    if a.limit:
        ds = Subset(ds, range(min(a.limit, len(ds))))
    # a single-task ablation model (--tasks detect / enhance) is scored only on the task it learned
    enh = (evaluate_enhancement(model, DataLoader(ds, 8, num_workers=a.workers), device, full=True)
           if model.tasks in ("both", "enhance") else None)
    det = (evaluate_detection(model, "test", a.imgsz, device=device, workers=a.workers, limit=a.limit)
           if model.tasks in ("both", "detect") else None)

    x = torch.stack([ds[i][0] for i in range(min(6, len(ds)))])
    y = torch.stack([ds[i][1] for i in range(min(6, len(ds)))])
    with torch.no_grad():
        out = model(x.to(device), tasks=("enhance",))["enhanced"].float().cpu()
    save_image(torch.stack([t for trio in zip(x, out, y) for t in trio]), a.out / "comparison.png", nrow=3, padding=4)

    enh_rows, det_rows = {}, {}
    if a.baselines:
        for f, rows in (("eval_enhancement", enh_rows), ("eval_detection", det_rows)):
            j = a.baselines / f / "results.json"
            if j.exists():
                rows.update(json.loads(j.read_text())["results"])
    if enh:
        enh_rows[a.name] = enh
    if det:
        det_rows[a.name] = det
    (a.out / "results.json").write_text(json.dumps({"weights": str(a.weights), "enhancement": enh_rows,
                                                    "detection": det_rows}, indent=2))

    n_enh = a.limit or 90
    lines = [f"UIEB test ({n_enh} pairs, {a.enh_size}x{a.enh_size}). Higher is better.", "",
             "| Method | PSNR (dB) | SSIM | UIQM | UCIQE |", "|---|---|---|---|---|"]
    lines += [f"| {m} | {r['psnr']:.2f} | {r['ssim']:.4f} | {r['uiqm']:.3f} | {r['uciqe']:.4f} |"
              for m, r in enh_rows.items() if "uiqm" in r]
    names = paths.SPECIES
    lines += ["", f"URPC2020 test ({a.limit or 800} images, {a.imgsz} px). AP columns are AP@0.5 per class.", "",
              "| Method | Precision | Recall | mAP@0.5 | mAP@0.5:0.95 | " + " | ".join(names) + " |",
              "|---" * (5 + len(names)) + "|"]
    for m, r in det_rows.items():
        ap = [r.get(f"ap50_{n}", r.get("ap50_per_class", {}).get(n, 0.0)) for n in names]  # ours / Ultralytics
        lines.append(f"| {m} | {r['precision']:.3f} | {r['recall']:.3f} | {r['map50']:.3f} | {r['map50_95']:.3f} | "
                     + " | ".join(f"{v:.3f}" for v in ap) + " |")
    (a.out / "results.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
