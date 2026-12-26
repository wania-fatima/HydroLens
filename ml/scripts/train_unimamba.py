"""Train UniMamba (enhancement + detection in one network). Run from ml/:

    python -m scripts.train_unimamba --out /kaggle/working/runs/unimamba --max-hours 11.5
    python -m scripts.train_unimamba --out /tmp/smoke --epochs 1 --limit 16 --batch 2 --no-pretrained   # CPU check

Partial supervision (disjoint datasets): no dataset has both clean references and boxes, so every step takes
  * one URPC2020 batch (mosaic, 640 px)      -> detection loss only
  * one paired batch, EUVP + UIEB-train (256) -> enhancement loss only
and one backward pass on  w_det * L_det + w_enh * L_enh.  Both tasks update the shared backbone; neither needs
labels for the other. One epoch = one pass over URPC train; the enhancement loader cycles endlessly, so the
different dataset sizes do not matter. UIEB-train is repeated --uieb-repeat times (default 6) because EUVP would
otherwise be 94% of the pairs while the enhancement test set is UIEB.

Task weighting (--weighting), so the enhancement task cannot take over the shared features:
  gradnorm    (default) GradNorm (Chen et al., 2018): the weights are adapted every step so the two tasks' gradients
              on the last shared layer stay balanced, scaled by how fast each task is learning
  uncertainty learned homoscedastic-uncertainty weights (Kendall et al., 2018)
  fixed       --w-det / --w-enh
Every --conflict-every steps the cosine similarity between the detection and enhancement gradients is measured on
each shared stage (stem, stage4, stage5) and logged per epoch (cos_*): negative values mean the tasks pull the
shared weights in opposite directions.

GPU memory: mixed precision (FP16 autocast + loss scaling) on by default; enhancement batches at 256 px;
--grad-checkpoint recomputes the SS2D blocks in the backward pass; --accum N accumulates N steps per optimiser step
(effective batch N x --batch). scripts/memcheck_unimamba.py measures the peak memory of each option.

Validation after each epoch on URPC valid (mAP@0.5) and UIEB val (PSNR / SSIM), with the EMA weights.
best.pt = the epoch with the highest  fitness = (mAP@0.5 / 0.787 + PSNR / 22) / 2,  each task scored
against its SRS target, so neither task can win by ruining the other.

Ablations (BO-10 / FE-8.2), each a separate run with its own --out:
  (a) shared vs separate backbones:  --tasks detect  and  --tasks enhance  train two single-task models
                                     (same architecture, same iterations); compare with the shared run
  (b) multi-task loss weighting:     --weighting fixed / uncertainty / gradnorm
  (c) decoder skip connections:      --no-skips

Fine-tuning (--init best.pt): starts a NEW run in --out from the weights of an earlier best.pt (its EMA weights),
with a fresh optimiser and LR schedule; the model design is taken from that checkpoint, so DESIGN_FLAGS are not
needed. Used for the detection fine-tune after run 7, where GradNorm kept w_det at its 0.5 floor all run:
    python -m scripts.train_unimamba --init runs/unimamba/best.pt --out runs/unimamba_ft_det --epochs 30 \
        --weighting fixed --w-det 1.5 --w-enh 0.5 --lr 5e-5 --warmup-iters 300
If <out>/last.pt exists, --init is ignored and the fine-tune itself resumes.

Resumable: if <out>/last.pt exists, training continues from it. --max-hours stops cleanly after the epoch
that crosses the limit (Kaggle sessions end at 12 h). Outputs: last.pt, best.pt, log.csv, samples/.
"""
from __future__ import annotations

import argparse
import copy
import csv
import math
import os
import time
from pathlib import Path

import torch
from torch.utils.data import ConcatDataset, DataLoader, Subset
from torchvision.utils import save_image

from hydrolens_ml import paths
from hydrolens_ml.data.detection import MosaicDetectionDataset, detection_collate
from hydrolens_ml.data.enhancement import PairedEnhancementDataset
from hydrolens_ml.evaluation import evaluate_detection, evaluate_enhancement
from hydrolens_ml.losses import DetectionLoss, EnhancementLoss, GradNorm, UncertaintyWeighting, task_grad_stats
from hydrolens_ml.models.unimamba import UniMamba

TARGET_MAP50, TARGET_PSNR = 0.787, 22.0   # revised SRS BO-3 / PER-2 (78.7%) and BO-2 / PER-1 (22 dB)
LOG_COLS = ["epoch", "lr", "loss", "det_box", "det_cls", "det_obj", "enh_l1", "enh_ssim", "enh_vgg", "w_det", "w_enh",
            "cos_stem", "cos_stage4", "cos_stage5",
            "map50", "map50_95", "precision", "recall", "psnr", "ssim", "fitness", "minutes"]


def parse_args(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--out", type=Path, default=paths.RUNS_DIR / "unimamba")
    p.add_argument("--epochs", type=int, default=120)
    p.add_argument("--batch", type=int, default=8, help="URPC images per step")
    p.add_argument("--enh-batch", type=int, default=8, help="enhancement pairs per step")
    p.add_argument("--imgsz", type=int, default=640)
    p.add_argument("--enh-size", type=int, default=256)
    p.add_argument("--lr", type=float, default=2e-4,
                   help="AdamW peak LR. 1e-3 diverged (NaN) on Kaggle at batch 12 during the warm-up (2026-12-11)")
    p.add_argument("--wd", type=float, default=0.05)
    p.add_argument("--warmup-iters", type=int, default=1000)
    p.add_argument("--close-mosaic", type=int, default=10, help="last N epochs without mosaic")
    p.add_argument("--w-det", type=float, default=1.0)
    p.add_argument("--w-enh", type=float, default=1.0)
    p.add_argument("--weighting", choices=("gradnorm", "uncertainty", "fixed"), default="gradnorm",
                   help="multi-task loss weighting (ablation b)")
    p.add_argument("--uncertainty", action="store_true", help="same as --weighting uncertainty (older notebooks)")
    p.add_argument("--gradnorm-alpha", type=float, default=1.5, help="GradNorm restoring force (paper: 0.12-3)")
    p.add_argument("--gradnorm-min", type=float, default=0.5, help="lowest GradNorm task weight (0.5-1.5 for two tasks)")
    p.add_argument("--gradnorm-lr", type=float, default=0.002,
                   help="GradNorm weight step size (0.025 moved the weights to their bounds within ~3 epochs)")
    p.add_argument("--collapse-ratio", type=float, default=0.6,
                   help="stop if validation fitness stays below this fraction of the best for --collapse-epochs epochs")
    p.add_argument("--collapse-epochs", type=int, default=2)
    p.add_argument("--gradnorm-every", type=int, default=4,
                   help="update the GradNorm weights every N steps (each update costs two partial backward passes)")
    p.add_argument("--conflict-every", type=int, default=200, help="measure task-gradient cosine every N steps (0 = off)")
    p.add_argument("--uieb-repeat", type=int, default=6, help="repeat UIEB-train N times in the enhancement mix")
    p.add_argument("--grad-checkpoint", action="store_true", help="recompute SS2D blocks in backward (less VRAM)")
    p.add_argument("--accum", type=int, default=1, help="gradient accumulation steps (effective batch = accum x batch)")
    p.add_argument("--tasks", choices=("both", "detect", "enhance"), default="both",
                   help="train one task only: the separate-backbone ablation (a)")
    p.add_argument("--no-skips", action="store_true", help="enhancement decoder without skip connections (ablation c)")
    p.add_argument("--mamba", type=int, default=2, choices=(1, 2))
    p.add_argument("--depths", type=int, nargs=2, default=[2, 2], help="SS2D blocks at 1/16 and 1/32")
    p.add_argument("--scan", choices=("cross4", "alt2"), default="cross4",
                   help="scan orders per SS2D block: 4 (VMamba) or 2 alternating rows/columns (faster)")
    p.add_argument("--d-state", type=int, default=None, help="Mamba-2 state size (default 64)")
    p.add_argument("--no-pretrained", action="store_true", help="random init for the ResNet-18 stem")
    p.add_argument("--no-vgg", action="store_true", help="drop the VGG perceptual loss (faster, ablation)")
    p.add_argument("--workers", type=int, default=min(4, os.cpu_count() or 2),
                   help="detection loader workers (the enhancement loader gets half). Mosaic needs 4 URPC images per "
                        "sample, so with 2 workers the GPU waited for data (~2 s per step on Kaggle instead of ~0.8)")
    p.add_argument("--limit", type=int, default=0, help="use only N images of each set (smoke test)")
    p.add_argument("--init", type=Path, default=None,
                   help="fine-tune: start from this best.pt/last.pt's weights (fresh optimiser, design from the checkpoint)")
    p.add_argument("--max-hours", type=float, default=None)
    p.add_argument("--no-amp", action="store_true")
    a = p.parse_args(argv)
    if a.uncertainty:
        a.weighting = "uncertainty"
    if a.tasks != "both":
        a.weighting = "fixed"   # one task: nothing to balance
    return a


class ModelEMA:
    """Exponential moving average of the weights, decay ramping up to 0.9999 (as in YOLOv5/v8)."""

    def __init__(self, model, decay: float = 0.9999, tau: int = 2000, updates: int = 0):
        self.ema = copy.deepcopy(model).eval()
        self.updates, self.decay, self.tau = updates, decay, tau
        for p in self.ema.parameters():
            p.requires_grad_(False)

    @torch.no_grad()
    def update(self, model):
        self.updates += 1
        d = self.decay * (1 - math.exp(-self.updates / self.tau))
        msd = model.state_dict()
        for k, v in self.ema.state_dict().items():
            if v.dtype.is_floating_point:
                v.mul_(d).add_(msd[k].detach(), alpha=1 - d)


def norm_buffers(model) -> list[torch.Tensor]:
    """BatchNorm running statistics. They change in the FORWARD pass, so a batch that is skipped because its
    loss is not finite has already written inf/NaN into them (eval mode then gives garbage: detection mAP
    fell to 0 at epoch 6 while training loss looked normal). They are saved before each batch and put back
    when the batch is skipped."""
    return [b for m in model.modules() if isinstance(m, torch.nn.modules.batchnorm._BatchNorm)
            for b in (m.running_mean, m.running_var) if b is not None]


def all_finite(tensors) -> bool:
    """One GPU sync for many tensors."""
    tensors = [t for t in tensors if t.dtype.is_floating_point]
    return bool(torch.stack([t.detach().float().abs().amax() for t in tensors]).isfinite().all()) if tensors else True


def fp32_tree(x):
    """Cast every floating tensor in a nested list/tuple to FP32 (the detection outputs per scale)."""
    if torch.is_tensor(x):
        return x.float() if x.is_floating_point() else x
    return type(x)(fp32_tree(v) for v in x)


def stem_gamma(model) -> float:
    """Largest BatchNorm scale in the ResNet stem (ImageNet values are below ~4; run 5 reached 41 before it broke)."""
    return max(float(m.weight.detach().abs().max()) for m in model.stem.modules()
               if isinstance(m, torch.nn.BatchNorm2d) and m.weight is not None)


def model_finite(model) -> bool:
    return all_finite(list(model.parameters()) + list(model.buffers()))


def param_groups(model, wd: float):
    """No weight decay on norms, biases and the 1-D Mamba parameters (A_log, D, dt_bias, scales)."""
    decay, no_decay = [], []
    for n, p in model.named_parameters():
        (no_decay if p.ndim <= 1 or n.endswith(".bias") else decay).append(p)
    return [{"params": decay, "weight_decay": wd}, {"params": no_decay, "weight_decay": 0.0}]


def forever(loader):
    while True:
        yield from loader


def build_model(a, device: str = "cpu"):
    """The UniMamba to train and its design. With --init (and no last.pt to resume in --out) the design and weights
    come from that checkpoint: best.pt stores the EMA weights, which are the ones that were validated."""
    config = {"nc": len(paths.SPECIES), "mamba": a.mamba, "depths": list(a.depths), "skips": not a.no_skips,
              "scan": a.scan, "d_state": a.d_state, "decoder_norm": True}
    init_ck = None
    if a.init and not (a.out / "last.pt").exists():
        init_ck = torch.load(a.init, map_location="cpu", weights_only=False)
        config = dict(init_ck["config"])
    model = UniMamba(**config, pretrained=not a.no_pretrained and init_ck is None).to(device)
    if init_ck is not None:
        model.load_state_dict(init_ck["state_dict"])
        print(f"Fine-tuning from {a.init} (epoch {init_ck.get('epoch')}, fitness {init_ck.get('fitness', 0):.4f}), "
              f"design {config}", flush=True)
    return model, config


def main(argv=None):
    a = parse_args(argv)
    a.out.mkdir(parents=True, exist_ok=True)
    (a.out / "samples").mkdir(exist_ok=True)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    amp = device == "cuda" and not a.no_amp
    torch.backends.cudnn.benchmark = True
    torch.manual_seed(0)

    do_det, do_enh = a.tasks in ("both", "detect"), a.tasks in ("both", "enhance")
    det_ds = MosaicDetectionDataset("train", a.imgsz)
    uieb_train = PairedEnhancementDataset.uieb("train", size=a.enh_size, train=True)
    enh_ds = ConcatDataset([PairedEnhancementDataset.euvp(size=a.enh_size, train=True)]
                           + [uieb_train] * max(1, a.uieb_repeat))
    enh_val = PairedEnhancementDataset.uieb("val", size=a.enh_size, train=False)
    if a.limit:
        det_ds = Subset(det_ds, range(a.limit))
        enh_ds = Subset(enh_ds, range(0, len(enh_ds), max(1, len(enh_ds) // a.limit)))
        enh_val = Subset(enh_val, range(min(4, len(enh_val))))
    mosaic_ds = det_ds.dataset if isinstance(det_ds, Subset) else det_ds
    det_dl = DataLoader(det_ds, a.batch, shuffle=True, num_workers=a.workers, drop_last=True,
                        collate_fn=detection_collate, pin_memory=device == "cuda", persistent_workers=False)
    enh_iter = forever(DataLoader(enh_ds, a.enh_batch, shuffle=True, num_workers=max(1, a.workers // 2),
                                  drop_last=True, pin_memory=device == "cuda")) if do_enh else None
    enh_val_dl = DataLoader(enh_val, 8, num_workers=a.workers)
    iters = len(det_dl)  # one epoch = one pass over URPC train, for every variant (same training length)

    model, config = build_model(a, device)
    model.set_grad_checkpointing(a.grad_checkpoint)
    det_loss, enh_loss = DetectionLoss(model.nc), EnhancementLoss(vgg=not a.no_vgg).to(device)
    uw = UncertaintyWeighting(2).to(device) if a.weighting == "uncertainty" else None
    gn = (GradNorm(2, alpha=a.gradnorm_alpha, w_min=a.gradnorm_min, lr=a.gradnorm_lr,
                   start=a.warmup_iters // a.gradnorm_every).to(device)   # weights fixed at 1 during the LR warm-up
          if a.weighting == "gradnorm" else None)
    gn_layer, shared = model.gradnorm_layer(), model.shared_groups()
    groups = param_groups(model, a.wd) + ([{"params": uw.parameters(), "weight_decay": 0.0}] if uw else [])
    opt = torch.optim.AdamW(groups, lr=a.lr, betas=(0.9, 0.999))
    total_iters = a.epochs * iters
    accum = max(1, a.accum)

    def lr_at(it: int) -> float:  # linear warm-up, then cosine down to 1% of lr
        if it < a.warmup_iters:
            return a.lr * (it + 1) / a.warmup_iters
        t = (it - a.warmup_iters) / max(1, total_iters - a.warmup_iters)
        return a.lr * (0.01 + 0.99 * 0.5 * (1 + math.cos(math.pi * min(t, 1.0))))

    scaler = torch.amp.GradScaler("cuda", enabled=amp)
    ema = ModelEMA(model)
    start, best, prev_map50, low_epochs, overflow_reports = 0, -1.0, 0.0, 0, 0
    last = a.out / "last.pt"
    if last.exists():
        ck = torch.load(last, map_location=device, weights_only=False)
        model.load_state_dict(ck["state_dict"]); ema.ema.load_state_dict(ck["ema"])
        opt.load_state_dict(ck["opt"]); scaler.load_state_dict(ck["scaler"])
        if uw and ck.get("uw"):
            uw.load_state_dict(ck["uw"])
        if gn and ck.get("gn"):
            gn.load_state_dict(ck["gn"])
        ema.updates, start, best = ck["ema_updates"], ck["epoch"] + 1, ck["best_fitness"]
        prev_map50 = ck.get("metrics", {}).get("map50", 0.0)
        print(f"Resumed from epoch {ck['epoch']} (best fitness {best:.4f})")
    if start >= a.epochs:
        print(f"Already trained for {a.epochs} epochs. Nothing to do.")
        return

    n_params = sum(p.numel() for p in model.parameters()) / 1e6
    print(f"device={device} amp={amp} params={n_params:.2f}M tasks={a.tasks} skips={not a.no_skips} "
          f"weighting={a.weighting} grad_checkpoint={a.grad_checkpoint} accum={accum} "
          f"det_train={len(det_ds)} enh_train={len(enh_ds)} (UIEB x{a.uieb_repeat}) iters/epoch={iters} "
          f"epochs={start}->{a.epochs}", flush=True)
    fixed_x = torch.stack([enh_val[i][0] for i in range(min(4, len(enh_val)))])
    fixed_y = torch.stack([enh_val[i][1] for i in range(min(4, len(enh_val)))])
    zero = torch.zeros((), device=device)
    bn_bufs = norm_buffers(model)
    t_start = time.time()
    log_new = not (a.out / "log.csv").exists()
    with open(a.out / "log.csv", "a", newline="") as fh:
        log = csv.writer(fh)
        if log_new:
            log.writerow(LOG_COLS)
        for epoch in range(start, a.epochs):
            mosaic_ds.mosaic = epoch < a.epochs - a.close_mosaic
            model.train()
            t0, sums, n, skipped, bad_run = time.time(), torch.zeros(7), 0, 0, 0
            cos_sum, cos_n = {k: 0.0 for k in shared}, 0
            det_it = iter(det_dl) if do_det else None
            opt.zero_grad(set_to_none=True)
            for i in range(iters):
                it = epoch * iters + i
                for g in opt.param_groups:
                    g["lr"] = lr_at(it)
                bn_saved = [b.clone() for b in bn_bufs]
                with torch.autocast(device, enabled=amp):
                    l_det, d = zero, {"box": zero, "cls": zero, "obj": zero}
                    l_enh, e = zero, {"l1": zero, "ssim": zero, "vgg": zero}
                    # the losses run in FP32 (fp32_tree): box areas, SSIM variances and VGG features are where FP16
                    # overflows or cancels (run 6: the AMP loss scale fell from 65536 to 2 in the first epoch)
                    if do_det:
                        imgs, targets = next(det_it)
                        det_out = fp32_tree(model(imgs.to(device, non_blocking=True), tasks=("detect",))["det"])
                        with torch.autocast(device, enabled=False):
                            l_det, d = det_loss(det_out, targets, a.imgsz)
                    if do_enh:
                        x, y = next(enh_iter)
                        enh_out = model(x.to(device, non_blocking=True), tasks=("enhance",))["enhanced"].float()
                        with torch.autocast(device, enabled=False):
                            l_enh, e = enh_loss(enh_out, y.to(device, non_blocking=True).float())
                    loss = uw([l_det, l_enh]) if uw else gn([l_det, l_enh]) if gn else a.w_det * l_det + a.w_enh * l_enh
                if not (torch.isfinite(loss) and all_finite(bn_bufs)):
                    # an overflow in this batch: skip it rather than let NaN reach the weights, the GradNorm weights
                    # or the BatchNorm statistics (restored to their values before this batch)
                    for b, s in zip(bn_bufs, bn_saved):
                        b.copy_(s)
                    skipped += 1
                    bad_run += 1
                    opt.zero_grad(set_to_none=True)
                    if bad_run >= 50:
                        raise SystemExit(f"Training diverged: {bad_run} non-finite losses in a row at epoch {epoch}, "
                                         f"iter {i}. last.pt is from the last good epoch; rerun with a lower --lr.")
                    continue
                bad_run = 0
                both = do_det and do_enh
                if gn and both and i % a.gradnorm_every == 0:   # per-task gradient norms on the last shared layer -> new task weights
                    st = task_grad_stats([scaler.scale(l_det), scaler.scale(l_enh)], {"w": gn_layer},
                                         scale=scaler.get_scale())["w"]
                    gn.update([l_det.detach(), l_enh.detach()], [st["norm_det"], st["norm_enh"]])
                if both and a.conflict_every and i % a.conflict_every == 0:
                    st = task_grad_stats([scaler.scale(l_det), scaler.scale(l_enh)], shared, scale=scaler.get_scale())
                    if all(math.isfinite(v["cos"]) for v in st.values()):
                        for k in shared:
                            cos_sum[k] += st[k]["cos"]
                        cos_n += 1
                scaler.scale(loss / accum).backward()
                if (i + 1) % accum == 0 or i + 1 == iters:
                    scaler.unscale_(opt)
                    gnorm = torch.nn.utils.clip_grad_norm_(model.parameters(), 10.0)
                    if amp and not torch.isfinite(gnorm) and overflow_reports < 20:
                        # which weights got inf/NaN gradients (the step is skipped by the scaler and the scale halves)
                        overflow_reports += 1
                        bad = [n for n, p in model.named_parameters() if p.grad is not None
                               and not torch.isfinite(p.grad).all()]
                        print(f"  FP16 overflow at epoch {epoch} iter {i} (scale {scaler.get_scale():.0f}): "
                              f"{len(bad)} tensors, first: {', '.join(bad[:6])}", flush=True)
                    scaler.step(opt)
                    scaler.update()
                    opt.zero_grad(set_to_none=True)
                    ema.update(model)
                sums += torch.stack([d["box"], d["cls"], d["obj"], e["l1"], e["ssim"], e["vgg"],
                                     loss.detach()]).float().cpu()
                n += 1
                if i % 100 == 0 and amp and scaler.get_scale() < 1.0:
                    # the loss scale starts at 65536 and halves on every overflowing step: below 1 the gradients
                    # are being rounded to zero in FP16 and training has silently stopped (run 5: 4.5e-13)
                    raise SystemExit(f"AMP loss scale fell to {scaler.get_scale():.3g} at epoch {epoch}, iter {i}: "
                                     "repeated FP16 overflow, the model is diverging. Not saved; last.pt is from "
                                     "the last good epoch.")
                if i % 100 == 0:
                    print(f"  epoch {epoch} iter {i}/{iters} loss {loss.item():.3f} box {d['box'].item():.3f} "
                          f"cls {d['cls'].item():.3f} obj {d['obj'].item():.3f} l1 {e['l1'].item():.3f}", flush=True)

            v = {k: 0.0 for k in ("map50", "map50_95", "precision", "recall", "psnr", "ssim")}
            terms = []
            if do_det:
                v.update(evaluate_detection(ema.ema, "valid", a.imgsz, device=device, workers=a.workers,
                                            limit=a.limit, amp=amp))
                terms.append(v["map50"] / TARGET_MAP50)
            if do_enh:
                v.update(evaluate_enhancement(ema.ema, enh_val_dl, device, amp))
                terms.append(v["psnr"] / TARGET_PSNR)
            fitness = sum(terms) / len(terms)
            with torch.no_grad():
                out = ema.ema(fixed_x.to(device), tasks=("enhance",))["enhanced"].float().cpu()
            save_image(torch.cat([fixed_x, out, fixed_y]), a.out / "samples" / f"epoch_{epoch:03d}.png",
                       nrow=len(fixed_x))
            m = (sums / max(n, 1)).tolist()
            w = uw.weights() if uw else gn.weights() if gn else [a.w_det, a.w_enh]
            cos = [round(cos_sum[k] / cos_n, 4) if cos_n else "" for k in shared]
            mins = (time.time() - t0) / 60
            log.writerow([epoch, f"{lr_at(it):.2e}", *(round(x, 4) for x in [m[6], *m[:6], *w]), *cos,
                          *(round(v[k], 4) for k in ("map50", "map50_95", "precision", "recall", "psnr", "ssim")),
                          round(fitness, 4), round(mins, 2)])
            fh.flush()

            if not (model_finite(model) and model_finite(ema.ema)):
                raise SystemExit(f"Non-finite weights or BatchNorm statistics after epoch {epoch}: not saved (last.pt "
                                 "is from the last good epoch). Rerun with a lower --lr.")
            low_epochs = low_epochs + 1 if best > 0 and fitness < a.collapse_ratio * best else 0
            if low_epochs >= a.collapse_epochs or (do_det and prev_map50 >= 0.05 and v["map50"] == 0.0):
                raise SystemExit(f"Validation collapsed at epoch {epoch} (fitness {fitness:.3f}, best {best:.3f}): "
                                 "the model is diverging, so this epoch is not saved. best.pt and last.pt are from "
                                 "earlier epochs.")
            prev_map50 = v["map50"]
            ckpt = {"config": config, "tasks": a.tasks, "epoch": epoch, "metrics": v, "fitness": fitness}
            if fitness > best:
                best = fitness
                torch.save({**ckpt, "state_dict": ema.ema.state_dict()}, a.out / "best.pt")
            if low_epochs == 0:   # a suspicious epoch does not replace the last good last.pt
                torch.save({**ckpt, "state_dict": model.state_dict(), "ema": ema.ema.state_dict(),
                            "ema_updates": ema.updates, "opt": opt.state_dict(), "scaler": scaler.state_dict(),
                            "uw": uw.state_dict() if uw else None, "gn": gn.state_dict() if gn else None,
                            "best_fitness": best}, a.out / "last.pt.tmp")
                (a.out / "last.pt.tmp").replace(last)  # atomic: a disconnect mid-save cannot corrupt last.pt
            print(f"epoch {epoch}: loss {m[6]:.3f} | val mAP50 {v['map50']:.3f} mAP50-95 {v['map50_95']:.3f} "
                  f"| PSNR {v['psnr']:.2f} SSIM {v['ssim']:.3f} | fitness {fitness:.3f} (best {best:.3f}) "
                  f"| w_det {w[0]:.2f} w_enh {w[1]:.2f} | grad cos " + " ".join(f"{k} {c}" for k, c in zip(shared, cos))
                  + (f" | skipped {skipped} non-finite steps" if skipped else "")
                  + (f" | loss scale {scaler.get_scale():.0f}" if amp else "")
                  + f" | stem max BN gamma {stem_gamma(model):.2f} | {mins:.1f} min", flush=True)
            if a.max_hours and time.time() - t_start > a.max_hours * 3600 and epoch + 1 < a.epochs:
                print(f"Stopping after {a.max_hours} h. Run the same command again to resume from last.pt.")
                return
    print("Done. Best model:", a.out / "best.pt")


if __name__ == "__main__":
    main()
