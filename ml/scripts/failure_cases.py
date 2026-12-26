"""Failure-case analysis of a trained UniMamba (BO-11 / FE-8.3). Runs on CPU in ~15 min. Run from ml/:

    python -m scripts.failure_cases --weights ../backend/models/unimamba_best.pt --out runs/failure_cases

Enhancement (UIEB test, 90 pairs, 256 px as in eval_unimamba): PSNR / SSIM per image, and whether the model made the
image WORSE than the raw input. The worst images are saved as a figure (rows: input / UniMamba / reference).

Detection (URPC2020 test, 800 images, 640 px): predictions at the web app's setting (confidence 0.25, NMS IoU 0.6)
matched to the ground truth at IoU 0.5, then broken down by
  * species (recall, precision),
  * object size (COCO areas on the 640 canvas: small < 32^2, medium < 96^2, large),
  * scene contrast (thirds of the test images by the grey-level standard deviation: hazy -> clear),
  * crowding (objects per image),
  * error type: a missed object that a box of ANOTHER species covers (IoU >= 0.5) is a species confusion,
    otherwise a plain miss; a wrong box is a duplicate, a confusion, or a box on the background.
The images with the most errors are saved with ground truth (green), correct boxes (cyan), wrong boxes (red)
and missed objects (yellow, dashed look). Outputs: results.md, enhancement.csv, detection.csv, *.png.
"""
from __future__ import annotations

import argparse
import csv
from pathlib import Path

import numpy as np
import torch
from PIL import Image, ImageDraw

from hydrolens_ml import metrics, paths
from hydrolens_ml.data.detection import URPCDetectionDataset
from hydrolens_ml.data.enhancement import PairedEnhancementDataset
from hydrolens_ml.evaluation import load_unimamba
from hydrolens_ml.losses import box_iou_pairs
from hydrolens_ml.models.unimamba import postprocess

SIZES = (("small", 0, 32 ** 2), ("medium", 32 ** 2, 96 ** 2), ("large", 96 ** 2, 1e12))


def parse_args(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--weights", type=Path, required=True)
    p.add_argument("--out", type=Path, default=paths.RUNS_DIR / "failure_cases")
    p.add_argument("--conf", type=float, default=0.25)
    p.add_argument("--iou", type=float, default=0.6, help="NMS IoU")
    p.add_argument("--match-iou", type=float, default=0.5)
    p.add_argument("--limit", type=int, default=0)
    p.add_argument("--show", type=int, default=6, help="images per failure figure")
    return p.parse_args(argv)


def match(pred: torch.Tensor, gt: torch.Tensor, thr: float):
    """Greedy one-to-one matching, same species, IoU >= thr. pred (n, 6) xyxy+score+cls, gt (m, 5) cls+xyxy.
    Returns (pred_ok (n,) bool, gt_ok (m,) bool, iou (m, n) class-agnostic)."""
    n, m = len(pred), len(gt)
    pred_ok, gt_ok = np.zeros(n, bool), np.zeros(m, bool)
    if n == 0 or m == 0:
        return pred_ok, gt_ok, np.zeros((m, n))
    iou = box_iou_pairs(gt[:, 1:], pred[:, :4]).numpy()
    same = (gt[:, :1] == pred[:, 5][None]).numpy()
    for p in np.argsort(-pred[:, 4].numpy()):           # highest score first, as in mAP matching
        cand = np.where(same[:, p] & ~gt_ok & (iou[:, p] >= thr))[0]
        if len(cand):
            g = cand[np.argmax(iou[cand, p])]
            gt_ok[g], pred_ok[p] = True, True
    return pred_ok, gt_ok, iou


def grid(rows: list[list[Image.Image]], labels: list[str], cell: int = 256) -> Image.Image:
    out = Image.new("RGB", (cell * len(rows[0]), (cell + 18) * len(rows)), (255, 255, 255))
    d = ImageDraw.Draw(out)
    for r, (row, lab) in enumerate(zip(rows, labels)):
        for c, im in enumerate(row):
            out.paste(im.resize((cell, cell)), (c * cell, r * (cell + 18) + 18))
        d.text((4, r * (cell + 18) + 3), lab, fill=(0, 0, 0))
    return out


@torch.no_grad()
def enhancement(model, out: Path, show: int, limit: int) -> list[str]:
    ds = PairedEnhancementDataset.uieb("test", size=256, train=False)
    n = min(limit, len(ds)) if limit else len(ds)
    rows = []
    for i in range(n):
        x, y = ds[i]
        o = model(x[None], tasks=("enhance",))["enhanced"][0]
        xi, oi, yi = metrics.to_uint8(x), metrics.to_uint8(o), metrics.to_uint8(y)
        name = Path(ds.pairs[i]["input"]).name
        rows.append({"image": name, "psnr": metrics.psnr(oi, yi), "ssim": metrics.ssim(oi, yi),
                     "psnr_input": metrics.psnr(xi, yi), "ssim_input": metrics.ssim(xi, yi),
                     "brightness": float(xi.mean()), "_imgs": (xi, oi, yi)})
    with open(out / "enhancement.csv", "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["image", "psnr", "ssim", "psnr_input", "ssim_input", "brightness"])
        for r in rows:
            w.writerow([r["image"], *(round(r[k], 4) for k in ("psnr", "ssim", "psnr_input", "ssim_input",
                                                                 "brightness"))])
    worst = sorted(rows, key=lambda r: r["psnr"])[:show]
    figure = grid([[Image.fromarray(a) for a in r["_imgs"]] for r in worst],
                  [f"{r['image']}: {r['psnr']:.1f} dB (input {r['psnr_input']:.1f} dB)" for r in worst])
    figure.save(out / "enhancement_worst.png")
    best = sorted(rows, key=lambda r: -r["psnr"])[:3]
    grid([[Image.fromarray(a) for a in r["_imgs"]] for r in best],
         [f"{r['image']}: {r['psnr']:.1f} dB (input {r['psnr_input']:.1f} dB)" for r in best]).save(
        out / "enhancement_best.png")

    p = np.array([r["psnr"] for r in rows]); pin = np.array([r["psnr_input"] for r in rows])
    s = np.array([r["ssim"] for r in rows]); sin = np.array([r["ssim_input"] for r in rows])
    br = np.array([r["brightness"] for r in rows])
    worse = int((p < pin).sum())
    dark = br < np.percentile(br, 33.3)
    lines = ["## Enhancement failures (UIEB test, 256 px)", "",
             f"{len(rows)} images: PSNR {p.mean():.2f} dB (median {np.median(p):.2f}, worst {p.min():.2f}, best "
             f"{p.max():.2f}); SSIM {s.mean():.4f}. Raw input: {pin.mean():.2f} dB / {sin.mean():.4f}.", "",
             f"- Images made worse than the raw input (lower PSNR): **{worse} of {len(rows)}**.",
             f"- Below 18 dB: {int((p < 18).sum())}; below 20 dB: {int((p < 20).sum())}; 22 dB or more: "
             f"{int((p >= 22).sum())}.",
             f"- Darkest third of the inputs: {p[dark].mean():.2f} dB vs. the rest {p[~dark].mean():.2f} dB.", "",
             "| Worst images | PSNR (dB) | input PSNR | SSIM |", "|---|---|---|---|"]
    lines += [f"| {r['image']} | {r['psnr']:.2f} | {r['psnr_input']:.2f} | {r['ssim']:.3f} |" for r in worst]
    lines += ["", "Figure `enhancement_worst.png` (columns: input / UniMamba / reference); best cases in "
              "`enhancement_best.png`.", ""]
    return lines


@torch.no_grad()
def detection(model, out: Path, a) -> list[str]:
    ds = URPCDetectionDataset("test", 640, train=False)
    n = min(a.limit, len(ds)) if a.limit else len(ds)
    nc, names = model.nc, paths.SPECIES
    gt_rows, img_rows, keep = [], [], []
    fp_kind = {"duplicate": 0, "confusion": 0, "background": 0}
    pred_cls_count, tp_cls_count = np.zeros(nc), np.zeros(nc)
    for i in range(n):
        x, lab = ds[i]
        det = model(x[None], tasks=("detect",))["det"]
        pred = postprocess(det, conf=a.conf, iou=a.iou)[0].float()
        g = lab.clone().float()
        gt = torch.zeros((len(g), 5))
        if len(g):
            cx, cy, w, h = (g[:, k] * 640 for k in range(1, 5))
            gt = torch.stack([g[:, 0], cx - w / 2, cy - h / 2, cx + w / 2, cy + h / 2], 1)
        pred_ok, gt_ok, iou = match(pred, gt, a.match_iou)
        grey = x.mean(0)
        contrast = float(grey[grey != 114 / 255].std()) if (grey != 114 / 255).any() else float(grey.std())
        for j in range(len(gt)):
            area = float((gt[j, 3] - gt[j, 1]) * (gt[j, 4] - gt[j, 2]))
            covered_other = bool(len(pred) and ((iou[j] >= a.match_iou) & (pred[:, 5].numpy() != gt[j, 0].item())
                                                & ~pred_ok).any())
            gt_rows.append({"img": i, "cls": int(gt[j, 0]), "area": area, "found": bool(gt_ok[j]),
                            "confused": (not gt_ok[j]) and covered_other, "contrast": contrast, "crowd": len(gt)})
        for p in range(len(pred)):
            c = int(pred[p, 5]); pred_cls_count[c] += 1
            if pred_ok[p]:
                tp_cls_count[c] += 1
                continue
            col = iou[:, p] if len(gt) else np.zeros(0)
            if len(col) and ((col >= a.match_iou) & (gt[:, 0].numpy() == c)).any():
                fp_kind["duplicate"] += 1
            elif len(col) and (col >= a.match_iou).any():
                fp_kind["confusion"] += 1
            else:
                fp_kind["background"] += 1
        fn, fp = int((~gt_ok).sum()), int((~pred_ok).sum())
        img_rows.append({"image": ds.images[i].name, "objects": len(gt), "found": int(gt_ok.sum()), "missed": fn,
                         "wrong_boxes": fp, "contrast": round(contrast, 4)})
        keep.append((x, gt, gt_ok, pred, pred_ok))

    with open(out / "detection.csv", "w", newline="") as fh:
        w = csv.DictWriter(fh, list(img_rows[0]))
        w.writeheader(); w.writerows(img_rows)

    found = np.array([r["found"] for r in gt_rows]); cls = np.array([r["cls"] for r in gt_rows])
    area = np.array([r["area"] for r in gt_rows]); confused = np.array([r["confused"] for r in gt_rows])
    contrast_img = np.array([r["contrast"] for r in img_rows])
    cuts = np.percentile(contrast_img, [33.3, 66.7])
    obj_contrast = np.array([r["contrast"] for r in gt_rows]); crowd = np.array([r["crowd"] for r in gt_rows])
    total_fp = sum(fp_kind.values())
    rec = lambda m: f"{found[m].mean():.3f} ({int(m.sum())})" if m.any() else "-"  # noqa: E731

    lines = ["## Detection failures (URPC2020 test, 640 px)", "",
             f"{n} images, {len(gt_rows)} objects. At confidence {a.conf} (web app setting), IoU {a.match_iou}: "
             f"recall **{found.mean():.3f}**, precision **{tp_cls_count.sum() / max(pred_cls_count.sum(), 1):.3f}**; "
             f"{int((~found).sum())} missed objects, {total_fp} wrong boxes.", "",
             "| Species | objects | recall | boxes | precision |", "|---|---|---|---|---|"]
    for c in range(nc):
        m = cls == c
        lines.append(f"| {names[c]} | {int(m.sum())} | {found[m].mean():.3f} | {int(pred_cls_count[c])} | "
                     f"{tp_cls_count[c] / max(pred_cls_count[c], 1):.3f} |")
    lines += ["", "| Object size (640 canvas) | recall (objects) |", "|---|---|"]
    lines += [f"| {nm} ({'<' if lo == 0 else '>='} {int(np.sqrt(hi if lo == 0 else lo))} px side) | "
              f"{rec((area >= lo) & (area < hi))} |" for nm, lo, hi in SIZES]
    lines += ["", "| Scene contrast (thirds of the test images) | recall (objects) |", "|---|---|",
              f"| low (hazy) | {rec(obj_contrast < cuts[0])} |",
              f"| middle | {rec((obj_contrast >= cuts[0]) & (obj_contrast < cuts[1]))} |",
              f"| high (clear) | {rec(obj_contrast >= cuts[1])} |",
              "", "| Objects in the image | recall (objects) |", "|---|---|",
              f"| 1-5 | {rec(crowd <= 5)} |", f"| 6-15 | {rec((crowd > 5) & (crowd <= 15))} |",
              f"| more than 15 | {rec(crowd > 15)} |", "",
              "| Error type | count | share |", "|---|---|---|",
              f"| missed, no box at all | {int((~found & ~confused).sum())} | "
              f"{(~found & ~confused).sum() / max((~found).sum(), 1):.0%} of misses |",
              f"| missed, covered by a box of another species | {int(confused.sum())} | "
              f"{confused.sum() / max((~found).sum(), 1):.0%} of misses |"]
    lines += [f"| wrong box: {k} | {v} | {v / max(total_fp, 1):.0%} of wrong boxes |" for k, v in fp_kind.items()]

    # images with the most errors (at least 3 objects, so one miss is not "the worst image")
    order = sorted(range(n), key=lambda i: -(img_rows[i]["missed"] + img_rows[i]["wrong_boxes"])
                   / max(img_rows[i]["objects"], 1) if img_rows[i]["objects"] >= 3 else 0)[:a.show]
    tiles = []
    for i in order:
        x, gt, gt_ok, pred, pred_ok = keep[i]
        im = Image.fromarray((x.permute(1, 2, 0).numpy() * 255).astype(np.uint8)); d = ImageDraw.Draw(im)
        for j in range(len(gt)):
            d.rectangle(gt[j, 1:].tolist(), outline=(0, 200, 0) if gt_ok[j] else (255, 220, 0),
                        width=2 if gt_ok[j] else 4)
        for p in range(len(pred)):
            d.rectangle(pred[p, :4].tolist(), outline=(0, 220, 255) if pred_ok[p] else (255, 40, 40), width=2)
            d.text((float(pred[p, 0]) + 2, float(pred[p, 1]) + 1), f"{names[int(pred[p, 5])][:4]} "
                   f"{float(pred[p, 4]):.2f}", fill=(255, 255, 255))
        tiles.append(im)
    fig = Image.new("RGB", (640 * 3, 640 * ((len(tiles) + 2) // 3)), (255, 255, 255))
    for k, im in enumerate(tiles):
        fig.paste(im, ((k % 3) * 640, (k // 3) * 640))
    fig.save(out / "detection_worst.png")
    lines += ["", "| Worst images (>= 3 objects) | objects | found | missed | wrong boxes |", "|---|---|---|---|---|"]
    lines += [f"| {img_rows[i]['image']} | {img_rows[i]['objects']} | {img_rows[i]['found']} | "
              f"{img_rows[i]['missed']} | {img_rows[i]['wrong_boxes']} |" for i in order]
    lines += ["", "Figure `detection_worst.png`: thick yellow = missed object, green = found object, cyan = correct "
              "box, red = wrong box (label: species and confidence).", ""]
    return lines


def main(argv=None):
    a = parse_args(argv)
    a.out.mkdir(parents=True, exist_ok=True)
    torch.set_grad_enabled(False)
    model = load_unimamba(a.weights, "cpu")
    lines = [f"# UniMamba failure cases ({a.weights.name})", ""]
    lines += enhancement(model, a.out, a.show, a.limit)
    print("\n".join(lines), flush=True)
    det_lines = detection(model, a.out, a)
    print("\n".join(det_lines), flush=True)
    (a.out / "results.md").write_text("\n".join(lines + det_lines) + "\n", encoding="utf-8")
    print("Wrote", a.out / "results.md")


if __name__ == "__main__":
    main()
