"""Score enhancement models on the held-out UIEB test split (90 pairs). Run from ml/:

    python -m scripts.eval_enhancement --funie /content/drive/MyDrive/hydrolens/runs/funie_gan/best.pt \
        --out /content/drive/MyDrive/hydrolens/runs/eval_enhancement

Rows in the results table:
  raw_input   the degraded image itself (lower bound)
  grayworld   classical gray-world white balance + contrast stretch (no learning)
  funie_gan   FUnIE-GAN baseline (if --funie is given)
Writes results.json, results.md (report-ready table) and comparison.png.
"""
import argparse
import json
from pathlib import Path

import numpy as np
import torch
from torchvision.utils import save_image

from hydrolens_ml import metrics, paths
from hydrolens_ml.data.enhancement import PairedEnhancementDataset
from hydrolens_ml.models.enhancement.funie_gan import FUnIEGenerator


def grayworld(img: torch.Tensor) -> torch.Tensor:
    """Classical baseline on a 3xHxW [0,1] tensor."""
    x = img.clone()
    means = x.mean(dim=(1, 2), keepdim=True) + 1e-6
    x = x * (means.mean() / means)
    lo, hi = torch.quantile(x, 0.01), torch.quantile(x, 0.99)
    return ((x - lo) / (hi - lo).clamp(min=1e-6)).clamp(0, 1)


def load_funie(ckpt: Path, device: str) -> FUnIEGenerator:
    gen = FUnIEGenerator()
    gen.load_state_dict(torch.load(ckpt, map_location=device, weights_only=False)["state_dict"])
    return gen.to(device).eval()


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--funie", type=Path, help="FUnIE-GAN best.pt")
    p.add_argument("--out", type=Path, default=paths.RUNS_DIR / "eval_enhancement")
    p.add_argument("--size", type=int, default=256)
    p.add_argument("--limit", type=int, default=0)
    a = p.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    device = "cuda" if torch.cuda.is_available() else "cpu"

    ds = PairedEnhancementDataset.uieb("test", size=a.size, train=False)
    n = a.limit or len(ds)
    methods = {"raw_input": lambda x: x, "grayworld": grayworld}
    if a.funie:
        gen = load_funie(a.funie, device)
        methods["funie_gan"] = lambda x: ((gen(x[None].to(device) * 2 - 1)[0] + 1) / 2).cpu()

    scores = {m: [] for m in methods}
    grid = []
    with torch.no_grad():
        for i in range(n):
            x, y = ds[i]
            target = metrics.to_uint8(y)
            outs = {}
            for name, fn in methods.items():
                outs[name] = fn(x).clamp(0, 1)
                scores[name].append(metrics.all_metrics(metrics.to_uint8(outs[name]), target))
            if i < 6:
                grid += [*outs.values(), y]
            if i % 20 == 0:
                print(f"{i}/{n}", flush=True)

    results = {m: {k: float(np.mean([s[k] for s in v])) for k in v[0]} for m, v in scores.items()}
    (a.out / "results.json").write_text(json.dumps({"dataset": f"UIEB test ({n} pairs)", "size": a.size,
                                                    "results": results}, indent=2))
    lines = [f"UIEB test ({n} pairs, {a.size}x{a.size}). Higher is better for every column.", "",
             "| Method | PSNR (dB) | SSIM | UIQM | UCIQE |", "|---|---|---|---|---|"]
    lines += [f"| {m} | {r['psnr']:.2f} | {r['ssim']:.4f} | {r['uiqm']:.3f} | {r['uciqe']:.4f} |"
              for m, r in results.items()]
    (a.out / "results.md").write_text("\n".join(lines) + "\n")
    save_image(torch.stack(grid), a.out / "comparison.png", nrow=len(methods) + 1, padding=4)
    print("\n".join(lines))
    print(f"\nColumns in comparison.png: {', '.join(methods)}, reference")


if __name__ == "__main__":
    main()
