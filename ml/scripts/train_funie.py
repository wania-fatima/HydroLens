"""Train the FUnIE-GAN enhancement baseline. Run from the ml/ folder:

    python -m scripts.train_funie --out /content/drive/MyDrive/hydrolens/runs/funie_gan

Enhancement protocol (shared by every enhancement model in this project):
  train = EUVP paired (11,435) + UIEB train (720)
  val   = UIEB val (80)   -> picks best.pt by PSNR
  test  = UIEB test (90)  -> scripts.eval_enhancement, never used during training

Resumable: if <out>/last.pt exists, training continues from it (Colab disconnects).
Outputs in <out>: last.pt, best.pt (generator only), log.csv, samples/epoch_XXX.png
"""
import argparse
import csv
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import ConcatDataset, DataLoader, Subset
from torchvision.utils import save_image

from hydrolens_ml import metrics, paths
from hydrolens_ml.data.enhancement import PairedEnhancementDataset
from hydrolens_ml.models.enhancement.funie_gan import (FUnIEDiscriminator, FUnIEGenerator,
                                                       VGG19Content, init_weights)

LAMBDA_L1, LAMBDA_VGG = 7.0, 3.0


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--out", type=Path, default=paths.RUNS_DIR / "funie_gan")
    p.add_argument("--epochs", type=int, default=40)
    p.add_argument("--batch", type=int, default=16)
    p.add_argument("--size", type=int, default=256)
    p.add_argument("--lr", type=float, default=3e-4)
    p.add_argument("--workers", type=int, default=2)
    p.add_argument("--limit", type=int, default=0, help="use only N training pairs (smoke test)")
    p.add_argument("--no-amp", action="store_true")
    return p.parse_args()


@torch.no_grad()
def validate(gen, loader, device) -> dict:
    gen.eval()
    scores = []
    for x, y in loader:
        out = (gen(x.to(device) * 2 - 1) + 1) / 2
        for o, t in zip(out, y):
            pred, target = metrics.to_uint8(o), metrics.to_uint8(t)
            scores.append((metrics.psnr(pred, target), metrics.ssim(pred, target)))
    gen.train()
    s = np.array(scores)
    return {"val_psnr": float(s[:, 0].mean()), "val_ssim": float(s[:, 1].mean())}


def main():
    a = parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    (a.out / "samples").mkdir(exist_ok=True)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    amp = device == "cuda" and not a.no_amp
    torch.backends.cudnn.benchmark = True

    train_ds = ConcatDataset([PairedEnhancementDataset.euvp(size=a.size, train=True),
                              PairedEnhancementDataset.uieb("train", size=a.size, train=True)])
    val_ds = PairedEnhancementDataset.uieb("val", size=a.size, train=False)
    if a.limit:
        train_ds, val_ds = Subset(train_ds, range(0, len(train_ds), len(train_ds) // a.limit)), Subset(val_ds, range(4))
    train_dl = DataLoader(train_ds, a.batch, shuffle=True, num_workers=a.workers, drop_last=True,
                          pin_memory=device == "cuda", persistent_workers=a.workers > 0)
    val_dl = DataLoader(val_ds, 8, num_workers=a.workers)
    fixed_x, fixed_y = next(iter(DataLoader(val_ds, 4)))

    gen, disc, vgg = FUnIEGenerator().to(device), FUnIEDiscriminator().to(device), VGG19Content().to(device)
    gen.apply(init_weights)
    disc.apply(init_weights)
    opt_g = torch.optim.Adam(gen.parameters(), lr=a.lr, betas=(0.5, 0.99))
    opt_d = torch.optim.Adam(disc.parameters(), lr=a.lr, betas=(0.5, 0.99))
    scaler = torch.amp.GradScaler("cuda", enabled=amp)

    start, best = 0, -1.0
    last = a.out / "last.pt"
    if last.exists():
        ck = torch.load(last, map_location=device, weights_only=False)
        gen.load_state_dict(ck["gen"]); disc.load_state_dict(ck["disc"])
        opt_g.load_state_dict(ck["opt_g"]); opt_d.load_state_dict(ck["opt_d"])
        scaler.load_state_dict(ck["scaler"])
        start, best = ck["epoch"] + 1, ck["best_psnr"]
        print(f"Resumed from epoch {ck['epoch']} (best val PSNR {best:.2f})")
    if start >= a.epochs:
        print("Already trained for", a.epochs, "epochs. Nothing to do.")
        return

    print(f"device={device} amp={amp} train={len(train_ds)} val={len(val_ds)} "
          f"iters/epoch={len(train_dl)} gen_params={sum(p.numel() for p in gen.parameters())/1e6:.2f}M")
    log_new = not (a.out / "log.csv").exists()
    with open(a.out / "log.csv", "a", newline="") as fh:
        log = csv.writer(fh)
        if log_new:
            log.writerow(["epoch", "loss_d", "loss_g", "loss_adv", "loss_l1", "loss_vgg",
                          "val_psnr", "val_ssim", "minutes"])
        for epoch in range(start, a.epochs):
            t0, sums, n = time.time(), np.zeros(5), 0
            for i, (x, y) in enumerate(train_dl):
                x, y = x.to(device, non_blocking=True) * 2 - 1, y.to(device, non_blocking=True) * 2 - 1
                with torch.autocast(device, enabled=amp):
                    fake = gen(x)
                    # discriminator: real pairs -> 1, generated pairs -> 0 (least squares GAN)
                    p_real, p_fake = disc(x, y), disc(x, fake.detach())
                    loss_d = 0.5 * (F.mse_loss(p_real, torch.ones_like(p_real))
                                    + F.mse_loss(p_fake, torch.zeros_like(p_fake)))
                opt_d.zero_grad(set_to_none=True)
                scaler.scale(loss_d).backward()
                scaler.step(opt_d)
                with torch.autocast(device, enabled=amp):
                    p_fake = disc(x, fake)
                    loss_adv = F.mse_loss(p_fake, torch.ones_like(p_fake))
                    loss_l1 = F.l1_loss(fake, y)
                    loss_vgg = vgg(fake.float(), y)
                    loss_g = loss_adv + LAMBDA_L1 * loss_l1 + LAMBDA_VGG * loss_vgg
                opt_g.zero_grad(set_to_none=True)
                scaler.scale(loss_g).backward()
                scaler.step(opt_g)
                scaler.update()
                sums += [loss_d.item(), loss_g.item(), loss_adv.item(), loss_l1.item(), loss_vgg.item()]
                n += 1
                if i % 100 == 0:
                    print(f"  epoch {epoch} iter {i}/{len(train_dl)} loss_g {loss_g.item():.3f} "
                          f"loss_d {loss_d.item():.3f}", flush=True)

            v = validate(gen, val_dl, device)
            with torch.no_grad():
                gen.eval()
                out = (gen(fixed_x.to(device) * 2 - 1) + 1) / 2
                gen.train()
            save_image(torch.cat([fixed_x, out.cpu().clamp(0, 1), fixed_y]), a.out / "samples" / f"epoch_{epoch:03d}.png", nrow=4)
            mins = (time.time() - t0) / 60
            m = sums / max(n, 1)
            log.writerow([epoch, *np.round(m, 4), round(v["val_psnr"], 3), round(v["val_ssim"], 4), round(mins, 2)])
            fh.flush()
            if v["val_psnr"] > best:
                best = v["val_psnr"]
                torch.save({"model": "funie_gan", "state_dict": gen.state_dict(), "epoch": epoch, **v}, a.out / "best.pt")
            torch.save({"gen": gen.state_dict(), "disc": disc.state_dict(), "opt_g": opt_g.state_dict(),
                        "opt_d": opt_d.state_dict(), "scaler": scaler.state_dict(), "epoch": epoch,
                        "best_psnr": best}, a.out / "last.pt.tmp")
            (a.out / "last.pt.tmp").replace(last)  # atomic: a disconnect mid-save can't corrupt last.pt
            print(f"epoch {epoch}: loss_g {m[1]:.3f} loss_d {m[0]:.3f} | val PSNR {v['val_psnr']:.2f} "
                  f"SSIM {v['val_ssim']:.3f} | best {best:.2f} | {mins:.1f} min", flush=True)
    print("Done. Best generator:", a.out / "best.pt")


if __name__ == "__main__":
    main()
