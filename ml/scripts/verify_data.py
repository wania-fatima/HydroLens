"""Loads one batch from every dataset and saves a visual check to runs/data_preview.png.

    python -m scripts.verify_data
"""
import matplotlib

matplotlib.use("Agg")
import matplotlib.patches as patches
import matplotlib.pyplot as plt
from torch.utils.data import DataLoader

from hydrolens_ml import paths
from hydrolens_ml.data.detection import URPCDetectionDataset, detection_collate
from hydrolens_ml.data.enhancement import PairedEnhancementDataset

COLORS = ["#22c55e", "#f97316", "#3b82f6", "#eab308"]


def main():
    uieb = {s: PairedEnhancementDataset.uieb(s, train=(s == "train")) for s in ("train", "val", "test")}
    euvp = PairedEnhancementDataset.euvp()
    urpc = {s: URPCDetectionDataset(s) for s in ("train", "valid", "test")}
    for name, ds in [*(("UIEB/" + k, v) for k, v in uieb.items()), ("EUVP/train", euvp),
                     *(("URPC/" + k, v) for k, v in urpc.items())]:
        print(f"{name:12s} {len(ds):6d} samples")

    x, y = next(iter(DataLoader(uieb["train"], batch_size=4, shuffle=True)))
    print("UIEB batch:", tuple(x.shape), tuple(y.shape), f"range [{x.min():.2f}, {x.max():.2f}]")
    imgs, tg = next(iter(DataLoader(urpc["train"], batch_size=4, shuffle=True, collate_fn=detection_collate)))
    print("URPC batch:", tuple(imgs.shape), "targets", tuple(tg.shape))

    fig, ax = plt.subplots(2, 4, figsize=(16, 8))
    for i in range(2):
        ax[0, 2 * i].imshow(x[i].permute(1, 2, 0)); ax[0, 2 * i].set_title("UIEB input")
        ax[0, 2 * i + 1].imshow(y[i].permute(1, 2, 0)); ax[0, 2 * i + 1].set_title("UIEB reference")
    s = imgs.shape[-1]
    for b in range(4):
        a = ax[1, b]
        a.imshow(imgs[b].permute(1, 2, 0)); a.set_title(f"URPC train #{b}")
        for _, c, cx, cy, w, h in tg[tg[:, 0] == b].tolist():
            a.add_patch(patches.Rectangle(((cx - w / 2) * s, (cy - h / 2) * s), w * s, h * s,
                                          fill=False, color=COLORS[int(c)], lw=1.5))
    for a in ax.flat:
        a.axis("off")
    paths.RUNS_DIR.mkdir(exist_ok=True)
    out = paths.RUNS_DIR / "data_preview.png"
    fig.tight_layout(); fig.savefig(out, dpi=80)
    print("Preview saved:", out)


if __name__ == "__main__":
    main()
