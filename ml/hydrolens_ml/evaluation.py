"""Evaluation loops for UniMamba, shared by training (validation) and scripts/eval_unimamba.py (test)."""
from __future__ import annotations

import numpy as np
import torch
from torch.utils.data import DataLoader

from hydrolens_ml import det_metrics, metrics, paths
from hydrolens_ml.data.detection import URPCDetectionDataset, detection_collate
from hydrolens_ml.losses import targets_to_xyxy
from hydrolens_ml.models.unimamba import UniMamba, postprocess


def load_unimamba(ckpt, device: str = "cpu") -> UniMamba:
    """A UniMamba from best.pt / last.pt of scripts.train_unimamba (EMA weights when present).
    model.tasks tells which heads were trained ("both", "detect" or "enhance")."""
    ck = torch.load(ckpt, map_location="cpu", weights_only=False)
    model = UniMamba(**{**ck["config"], "pretrained": False})
    model.load_state_dict(ck.get("ema") or ck["state_dict"])
    model.tasks = ck.get("tasks", "both")
    return model.to(device).eval()


@torch.no_grad()
def evaluate_detection(model: UniMamba, split: str = "valid", size: int = 640, batch: int = 16,
                       workers: int = 2, device: str = "cpu", limit: int = 0, amp: bool = True) -> dict:
    """URPC2020 split -> P, R, mAP@0.5, mAP@0.5:0.95, per-class AP@0.5 (Ultralytics-compatible protocol)."""
    ds = URPCDetectionDataset(split, size, train=False)
    if limit:
        ds = torch.utils.data.Subset(ds, range(min(limit, len(ds))))
    dl = DataLoader(ds, batch, num_workers=workers, collate_fn=detection_collate)
    model.eval()
    stats, target_cls = [], []
    for imgs, targets in dl:
        with torch.autocast(device.split(":")[0], enabled=amp and device.startswith("cuda")):
            det = model(imgs.to(device), tasks=("detect",))["det"]
        preds = postprocess(det, conf=0.001, iou=0.7, max_det=300)
        tgt = targets_to_xyxy(targets, size)
        for i, pred in enumerate(preds):
            gt = tgt[tgt[:, 0] == i][:, 1:].to(pred.device)
            tp = det_metrics.match_predictions(pred.float(), gt.float())
            stats.append((tp, pred[:, 4].float().cpu().numpy(), pred[:, 5].cpu().numpy()))
            target_cls.append(gt[:, 0].cpu().numpy())
    return det_metrics.summarize(stats, target_cls, model.nc, paths.SPECIES)


@torch.no_grad()
def evaluate_enhancement(model: UniMamba, loader, device: str = "cpu", amp: bool = True,
                         full: bool = False) -> dict:
    """PSNR / SSIM (and UIQM / UCIQE when full=True) over a loader of (input, reference) pairs."""
    model.eval()
    scores = []
    for x, y in loader:
        with torch.autocast(device.split(":")[0], enabled=amp and device.startswith("cuda")):
            out = model(x.to(device), tasks=("enhance",))["enhanced"].float()
        for o, t in zip(out, y):
            pred, target = metrics.to_uint8(o), metrics.to_uint8(t)
            if full:
                scores.append(metrics.all_metrics(pred, target))
            else:
                scores.append({"psnr": metrics.psnr(pred, target), "ssim": metrics.ssim(pred, target)})
    return {k: float(np.mean([s[k] for s in scores])) for k in scores[0]}
