"""Detection metrics (P, R, mAP@0.5, mAP@0.5:0.95, per-class AP) computed the same way as Ultralytics'
validator, so UniMamba's numbers are comparable with the YOLOv8s baseline (78.7% mAP@0.5):
  * predictions kept down to conf 0.001, NMS IoU 0.7, at most 300 per image;
  * a prediction is a true positive at IoU threshold t if it matches an unmatched box of the same class
    with IoU >= t, matching greedily from the highest IoU;
  * AP = area under the precision envelope, sampled at 101 recall points (COCO);
  * P and R are read at the confidence where the mean F1 over classes is highest;
  * means are taken over the classes that occur in the ground truth.
Written here (not imported from Ultralytics) so evaluation has no YOLO dependency (SI-5).
"""
from __future__ import annotations

import numpy as np
import torch

from hydrolens_ml.losses import box_iou_pairs

IOU_THRESHOLDS = torch.linspace(0.5, 0.95, 10)


def match_predictions(pred: torch.Tensor, gt: torch.Tensor, iouv: torch.Tensor = IOU_THRESHOLDS) -> np.ndarray:
    """pred (n, 6) [x1, y1, x2, y2, score, cls], gt (m, 5) [cls, x1, y1, x2, y2] -> tp (n, len(iouv)) bool."""
    tp = np.zeros((len(pred), len(iouv)), dtype=bool)
    if len(pred) == 0 or len(gt) == 0:
        return tp
    iou = box_iou_pairs(gt[:, 1:], pred[:, :4]) * (gt[:, :1] == pred[:, 5][None])   # (m, n), 0 if class differs
    iou = iou.cpu().numpy()
    for k, t in enumerate(iouv.tolist()):
        g, p = np.nonzero(iou >= t)
        if len(g) == 0:
            continue
        order = iou[g, p].argsort()[::-1]
        g, p = g[order], p[order]
        _, first_p = np.unique(p, return_index=True)          # each prediction matches once
        g, p = g[first_p], p[first_p]
        order = iou[g, p].argsort()[::-1]
        g, p = g[order], p[order]
        _, first_g = np.unique(g, return_index=True)          # each ground-truth box once
        tp[p[first_g], k] = True
    return tp


def _ap(recall: np.ndarray, precision: np.ndarray) -> float:
    r = np.concatenate([[0.0], recall, [1.0]])
    p = np.flip(np.maximum.accumulate(np.flip(np.concatenate([[1.0], precision, [0.0]]))))
    x = np.linspace(0, 1, 101)
    return float(np.trapezoid(np.interp(x, r, p), x))


def ap_per_class(tp: np.ndarray, conf: np.ndarray, pred_cls: np.ndarray, target_cls: np.ndarray, nc: int,
                 eps: float = 1e-16) -> dict:
    """-> {"ap": (nc, T) AP per class and IoU threshold, "p", "r": (nc,), "present": (nc,) bool}."""
    order = np.argsort(-conf)
    tp, conf, pred_cls = tp[order], conf[order], pred_cls[order]
    grid = np.linspace(0, 1, 1000)
    ap = np.zeros((nc, tp.shape[1]))
    p_curve, r_curve = np.zeros((nc, 1000)), np.zeros((nc, 1000))
    for c in range(nc):
        sel = pred_cls == c
        n_gt, n_p = int((target_cls == c).sum()), int(sel.sum())
        if n_gt == 0 or n_p == 0:
            continue
        tpc = tp[sel].cumsum(0)
        fpc = (1 - tp[sel]).cumsum(0)
        recall = tpc / (n_gt + eps)
        precision = tpc / (tpc + fpc)
        r_curve[c] = np.interp(-grid, -conf[sel], recall[:, 0], left=0)        # conf falls along the list
        p_curve[c] = np.interp(-grid, -conf[sel], precision[:, 0], left=1)
        for k in range(tp.shape[1]):
            ap[c, k] = _ap(recall[:, k], precision[:, k])
    present = np.array([(target_cls == c).any() for c in range(nc)], dtype=bool)
    f1 = 2 * p_curve * r_curve / (p_curve + r_curve + eps)
    i = int(f1[present].mean(0).argmax()) if present.any() else 0
    return {"ap": ap, "p": p_curve[:, i], "r": r_curve[:, i], "present": present}


def summarize(stats: list[tuple[np.ndarray, np.ndarray, np.ndarray]], target_cls: list[np.ndarray], nc: int,
              names: tuple[str, ...]) -> dict:
    """stats: per image (tp, conf, pred_cls); target_cls: per image ground-truth classes."""
    if stats:
        tp, conf, pcls = (np.concatenate(x) for x in zip(*stats))
    else:
        tp, conf, pcls = np.zeros((0, 10), bool), np.zeros(0), np.zeros(0)
    res = ap_per_class(tp, conf, pcls, np.concatenate(target_cls) if target_cls else np.zeros(0), nc)
    ap, k = res["ap"], res["present"]
    if not k.any():
        return {"precision": 0.0, "recall": 0.0, "map50": 0.0, "map50_95": 0.0,
                **{f"ap50_{n}": 0.0 for n in names}}
    out = {"precision": float(res["p"][k].mean()), "recall": float(res["r"][k].mean()),
           "map50": float(ap[k, 0].mean()), "map50_95": float(ap[k].mean())}
    out.update({f"ap50_{n}": float(ap[i, 0]) for i, n in enumerate(names)})
    return out
