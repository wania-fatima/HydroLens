"""Pick the training batch size: GPU memory and speed of real UniMamba training steps. Run from ml/ on the GPU:

    python -m scripts.memcheck_unimamba

For each URPC batch size, runs a few full training steps (detection batch at 640 px + enhancement batch at
256 px, forward, both losses incl. VGG, backward, AdamW, AMP) on random images with random boxes, and prints
peak GPU memory, seconds per step and the hours 120 epochs would take (5,543 URPC training images).
Memory and speed do not depend on the image content, so random data gives the real numbers.
Choose the largest batch that stays under ~13 GB of the T4's 15 GB.

Each batch size is run in three memory modes, which gives the VRAM table for the report:
  fp32        no mixed precision (reference)
  amp         FP16 autocast + loss scaling (the training default)
  amp+ckpt    amp + gradient checkpointing of the SS2D blocks (--grad-checkpoint)
Gradient accumulation (--accum N) needs the memory of one micro-batch, so it is not a separate row.
"""
from __future__ import annotations

import argparse
import gc
import time

import torch

from hydrolens_ml.losses import DetectionLoss, EnhancementLoss
from hydrolens_ml.models.unimamba import UniMamba

URPC_TRAIN = 5543


def random_targets(batch: int, boxes: int = 15) -> torch.Tensor:
    """[batch_idx, cls, cx, cy, w, h] rows, about as many boxes as a URPC mosaic holds."""
    rows = []
    for b in range(batch):
        wh = torch.rand(boxes, 2) * 0.15 + 0.02
        cxcy = torch.rand(boxes, 2) * (1 - wh) + wh / 2
        rows.append(torch.cat([torch.full((boxes, 1), float(b)), torch.randint(0, 4, (boxes, 1)).float(), cxcy, wh], 1))
    return torch.cat(rows)


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--batches", type=int, nargs="+", default=[8, 12, 16, 24])
    p.add_argument("--enh-batch", type=int, default=8)
    p.add_argument("--imgsz", type=int, default=640)
    p.add_argument("--enh-size", type=int, default=256)
    p.add_argument("--epochs", type=int, default=120)
    p.add_argument("--steps", type=int, default=6)
    p.add_argument("--scan", choices=("cross4", "alt2"), default="alt2", help="UniMamba design (as train --scan)")
    p.add_argument("--modes", nargs="+", default=["fp32", "amp", "amp+ckpt"], choices=("fp32", "amp", "amp+ckpt"))
    a = p.parse_args(argv)
    if not torch.cuda.is_available():
        raise SystemExit("No GPU: this check is for the training GPU (Kaggle T4).")
    dev = "cuda"
    total = torch.cuda.get_device_properties(0).total_memory / 2**30
    print(f"{torch.cuda.get_device_name(0)}, {total:.1f} GB. UniMamba scan={a.scan}. "
          f"Enhancement batch {a.enh_batch} at {a.enh_size} px.")
    print(f"{'batch':>5} {'mode':>9} {'peak GB':>8} {'s/step':>7} {'h for ' + str(a.epochs) + ' epochs':>16}")
    enh_loss = EnhancementLoss().to(dev)
    for bs, mode in [(b, m) for b in a.batches for m in a.modes]:
        use_amp = mode != "fp32"
        model = opt = scaler = det_loss = imgs = tg = x = loss = l1 = l2 = None
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()
        try:
            model = UniMamba(pretrained=False, scan=a.scan).to(dev).train()
            model.set_grad_checkpointing(mode == "amp+ckpt")
            opt = torch.optim.AdamW(model.parameters(), 1e-4)
            scaler = torch.amp.GradScaler("cuda", enabled=use_amp)
            det_loss = DetectionLoss(4)
            imgs = torch.rand(bs, 3, a.imgsz, a.imgsz, device=dev)
            tg = random_targets(bs)
            x = torch.rand(a.enh_batch, 3, a.enh_size, a.enh_size, device=dev)
            for step in range(a.steps):
                if step == 2:  # the first steps include cuDNN autotuning
                    torch.cuda.synchronize()
                    t0 = time.perf_counter()
                with torch.autocast("cuda", enabled=use_amp):
                    l1, _ = det_loss(model(imgs, tasks=("detect",))["det"], tg, a.imgsz)
                    l2, _ = enh_loss(model(x, tasks=("enhance",))["enhanced"], x)
                    loss = l1 + l2
                opt.zero_grad(set_to_none=True)
                scaler.scale(loss).backward()
                scaler.step(opt)
                scaler.update()
            torch.cuda.synchronize()
            sec = (time.perf_counter() - t0) / (a.steps - 2)
            peak = torch.cuda.max_memory_allocated() / 2**30
            hours = sec * (URPC_TRAIN // bs) * a.epochs / 3600
            print(f"{bs:>5} {mode:>9} {peak:>8.2f} {sec:>7.2f} {hours:>16.1f}", flush=True)
        except torch.OutOfMemoryError:
            # do not print or keep the exception here: its traceback holds this step's tensors, and while it is
            # alive their memory cannot be freed, so every later batch size would also run out of memory
            oom = True
        else:
            oom = False
        model = opt = scaler = det_loss = imgs = tg = x = loss = l1 = l2 = None
        gc.collect()
        torch.cuda.empty_cache()
        if oom:
            print(f"{bs:>5} {mode:>9} {'out of memory':>8}", flush=True)
    print("Training time excludes the data loading and the validation after each epoch (~1-2 min per epoch).")


if __name__ == "__main__":
    main()
