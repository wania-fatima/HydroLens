"""Speed and size benchmark (FE-8.1, PER-3, PER-4). Run from ml/:

    python -m scripts.benchmark --out .../benchmark
    python -m scripts.benchmark --yolo .../yolov8s_urpc/weights/best.pt --out .../benchmark

Every model is timed the same way: batch 1, an imgsz x imgsz input, FP16 on a GPU (FP32 on CPU),
`warmup` untimed runs, then the mean of `runs` timed runs. Speed does not depend on what a network has
learned, so untrained weights give the real numbers. Trained YOLO weights (--yolo) are needed only for
the "+ NMS" rows, because NMS time depends on how many boxes the detector keeps.

Rows:
  funie_gan                  FUnIE-GAN generator, the enhancement stage of the baseline
  yolov8s                    YOLOv8s network (fused), without NMS, the detection stage of the baseline
  two_stage                  FUnIE-GAN, then YOLOv8s on its output: the baseline UniMamba must beat (PER-4)
  ... + NMS                  the same with NMS (only with --yolo)
  mamba1_planned (old scan)  the SS2D blocks planned at 1/16 and 1/32 with the original Mamba-1 selective
                             scan: 370 ms on a T4 (2026-12-03), the reason for Mamba-2. --skip-mamba1 drops it
  mamba2_planned             the same blocks with the chunked Mamba-2 (SSD) scan
  mamba2_if_at_1/8           the same plus Mamba at 1/8 resolution: shows why the design avoids that
  unimamba                   the whole UniMamba: enhanced image + detection outputs, without NMS
  unimamba + NMS             the same with box decoding and NMS (the full PER-3 path)
  ... (compiled)             the same after torch.compile (--compile, GPU only): fuses the small Mamba-2 ops
                             and replays them as a CUDA graph; how UniMamba is meant to be deployed. The
                             baselines get compiled rows too, so the comparison is like for like (PER-4)

The mamba rows are only the Mamba blocks; the unimamba rows are the full model PER-3 is about.

Writes results.json and results.md.
"""
from __future__ import annotations

import argparse
import gc
import json
import platform
import time
from datetime import datetime
from pathlib import Path

import torch
import torch.nn as nn

from hydrolens_ml import paths
from hydrolens_ml.models.backbone.mamba import MAMBA_BACKEND
from hydrolens_ml.models.backbone.mamba2 import MAMBA2_BACKEND
from hydrolens_ml.models.backbone.ss2d import SS2DBlock
from hydrolens_ml.models.enhancement.funie_gan import FUnIEGenerator
from hydrolens_ml.models.unimamba import UniMamba, compile_for_inference, postprocess

TARGET_FPS = 65  # PER-3 / BO-4
TARGET_PARAMS_M = 12
BUDGET_MS = 1000 / TARGET_FPS  # 15.4 ms per image for the whole UniMamba

# (stride, channels, number of SS2D blocks); the stage layout of SDS section 6.2
PLANNED_MAMBA_STAGES = [(16, 192, 4), (32, 384, 2)]
MAMBA_AT_EIGHTH = [(8, 96, 2)] + PLANNED_MAMBA_STAGES


# ---------------------------------------------------------------- measuring
def count_params(model: nn.Module) -> float:
    """Parameters in millions."""
    return sum(p.numel() for p in model.parameters()) / 1e6


def _sync(device: str) -> None:
    if device.startswith("cuda"):
        torch.cuda.synchronize()


@torch.inference_mode()
def time_fn(fn, x, warmup: int, runs: int, device: str) -> float:
    """Mean milliseconds per call of fn(x), after `warmup` untimed calls."""
    for _ in range(warmup):
        fn(x)
    _sync(device)
    t0 = time.perf_counter()
    for _ in range(runs):
        fn(x)
    _sync(device)
    return (time.perf_counter() - t0) * 1000 / max(runs, 1)


# ---------------------------------------------------------------- Mamba cost probe
class MambaProbe(nn.Module):
    """The SS2D blocks of a backbone, one group per stage; forward takes one feature map per stage."""

    def __init__(self, stages: list[tuple[int, int, int]], mamba: int = 2, mlp_ratio: float = 2.0):
        super().__init__()
        self.stages = stages
        self.blocks = nn.ModuleList(
            nn.Sequential(*[SS2DBlock(dim, mamba=mamba, mlp_ratio=mlp_ratio) for _ in range(depth)])
            for _, dim, depth in stages)

    def make_inputs(self, imgsz: int, device: str, dtype: torch.dtype) -> list[torch.Tensor]:
        return [torch.randn(1, dim, imgsz // s, imgsz // s, device=device, dtype=dtype)
                for s, dim, _ in self.stages]

    def forward(self, feats: list[torch.Tensor]) -> list[torch.Tensor]:
        return [blk(f) for blk, f in zip(self.blocks, feats)]


# ---------------------------------------------------------------- models
def load_yolo(weights: Path | None):
    """YOLOv8s DetectionModel for 4 classes, fused like at deployment. None if ultralytics is missing."""
    try:
        from ultralytics import YOLO
        from ultralytics.nn.tasks import DetectionModel
    except ImportError:
        return None
    model = YOLO(str(weights)).model if weights else DetectionModel("yolov8s.yaml", nc=4, verbose=False)
    return model.float().fuse(verbose=False).eval()


def nms(pred, conf: float = 0.25, iou: float = 0.6):
    from ultralytics.utils.nms import non_max_suppression
    return non_max_suppression(pred, conf_thres=conf, iou_thres=iou)


# Candidate faster UniMamba designs (--variants). The default is scan=cross4, d_state=64, depths=(2, 2).
VARIANTS = {
    "alt2": {"scan": "alt2"},                                  # 2 scan orders per block instead of 4
    "alt2_ds32": {"scan": "alt2", "d_state": 32},              # + half the SSM state size
    "cross4_ds32": {"d_state": 32},                            # only the smaller state
    "alt2_d12": {"scan": "alt2", "depths": (1, 2)},            # + one block fewer at 1/16 (the longest scan)
}


def run(a: argparse.Namespace) -> dict:
    device = "cuda" if torch.cuda.is_available() and not a.cpu else "cpu"
    gpu = device == "cuda"
    dtype = torch.float16 if gpu else torch.float32
    warmup = a.warmup if a.warmup is not None else (50 if gpu else 3)
    runs = a.runs if a.runs is not None else (500 if gpu else 10)
    if gpu:
        torch.backends.cudnn.benchmark = True
    torch.manual_seed(0)
    img = torch.rand(1, 3, a.imgsz, a.imgsz, device=device, dtype=dtype)  # [0, 1] like a real image

    rows: list[dict] = []

    def add(name: str, fn, x, params_m: float, note: str = "") -> None:
        if gpu:
            torch.cuda.reset_peak_memory_stats()
        ms = time_fn(fn, x, warmup, runs, device)
        mem = torch.cuda.max_memory_allocated() / 2**20 if gpu else None
        rows.append({"model": name, "params_m": round(params_m, 2), "ms": round(ms, 2),
                     "fps": round(1000 / ms, 1), "budget_pct": round(100 * ms / BUDGET_MS),
                     "gpu_mem_mb": round(mem) if mem is not None else None, "note": note})
        print(f"  {name:22s} {params_m:6.2f}M  {ms:8.2f} ms  {1000 / ms:7.1f} FPS", flush=True)

    print(f"Timing on {device} ({dtype}), {a.imgsz}x{a.imgsz}, {warmup} warm-up + {runs} timed runs")
    funie = FUnIEGenerator().to(device, dtype).eval()
    add("funie_gan", lambda x: funie(x * 2 - 1), img, count_params(funie))  # FUnIE expects [-1, 1]

    yolo = load_yolo(a.yolo)
    if yolo is None:
        print("  ultralytics not installed: YOLO and two-stage rows skipped")
    else:
        yolo = yolo.to(device, dtype)
        both = count_params(funie) + count_params(yolo)
        two_stage = lambda x: yolo((funie(x * 2 - 1) + 1) / 2)  # noqa: E731
        add("yolov8s", lambda x: yolo(x), img, count_params(yolo), "no NMS")
        add("two_stage", two_stage, img, both, "FUnIE-GAN -> YOLOv8s, no NMS")
        if a.yolo:
            add("yolov8s + NMS", lambda x: nms(yolo(x)), img, count_params(yolo), "trained weights")
            add("two_stage + NMS", lambda x: nms(two_stage(x)), img, both, "trained weights")

    probes = [("mamba2_planned", PLANNED_MAMBA_STAGES, 2, 2.0), ("mamba2_if_at_1/8", MAMBA_AT_EIGHTH, 2, 2.0)]
    if not a.skip_mamba1:  # the old Mamba-1 scan, kept as the "before" row (slow: ~370 ms on a T4)
        probes.insert(0, ("mamba1_planned (old scan)", PLANNED_MAMBA_STAGES, 1, 4.0))
    for name, stages, version, ratio in probes:
        probe = MambaProbe(stages, mamba=version, mlp_ratio=ratio).to(device, dtype).eval()
        desc = ", ".join(f"1/{s}: {d}ch x{n}" for s, d, n in stages)
        add(name, probe, probe.make_inputs(a.imgsz, device, dtype), count_params(probe),
            f"SS2D blocks only, Mamba-{version} ({desc})")

    if a.unimamba:
        from hydrolens_ml.evaluation import load_unimamba
        um = load_unimamba(a.unimamba, "cpu")
    else:
        um = UniMamba(pretrained=False).eval()
    um = um.to(device, dtype)
    note = "trained weights" if a.unimamba else "untrained weights"
    add("unimamba", lambda x: um(x), img, count_params(um), f"enhance + detect, no NMS, {note}")
    add("unimamba + NMS", lambda x: postprocess(um(x)["det"]), img, count_params(um),
        f"enhance + detect + NMS, {note}")
    if a.compile and gpu:
        print("  compiling UniMamba (a few minutes) ...", flush=True)
        umc = compile_for_inference(um)
        add("unimamba (compiled)", lambda x: umc(x), img, count_params(um), f"torch.compile, no NMS, {note}")
        add("unimamba + NMS (compiled)", lambda x: postprocess(umc(x)["det"]), img, count_params(um),
            f"torch.compile + NMS, {note}")
        for v in a.variants or []:   # faster UniMamba designs, untrained (speed does not depend on weights)
            cfg = VARIANTS[v]
            vm = UniMamba(pretrained=False, **cfg).eval().to(device, dtype)
            print(f"  compiling UniMamba variant {v} ...", flush=True)
            vmc = compile_for_inference(vm)
            desc = ", ".join(f"{k}={val}" for k, val in cfg.items())
            add(f"unimamba[{v}] (compiled)", lambda x: vmc(x), img, count_params(vm), f"torch.compile, no NMS, {desc}")
            add(f"unimamba[{v}] + NMS (compiled)", lambda x: postprocess(vmc(x)["det"]), img, count_params(vm),
                f"torch.compile + NMS, {desc}")
            vm = vmc = None   # free each compiled variant before the next: after ~7 compiles the Kaggle kernel died
            torch._dynamo.reset()
            gc.collect()
            torch.cuda.empty_cache()
        # the baselines compiled the same way, so the PER-4 speed comparison is like for like
        print("  compiling the baselines ...", flush=True)
        try:
            fc = compile_for_inference(funie)
            add("funie_gan (compiled)", lambda x: fc(x * 2 - 1), img, count_params(funie), "torch.compile")
            if yolo is not None:
                yc = compile_for_inference(yolo)
                tsc = lambda x: yc((fc(x * 2 - 1) + 1) / 2)  # noqa: E731
                add("yolov8s (compiled)", lambda x: yc(x), img, count_params(yolo), "torch.compile, no NMS")
                add("two_stage (compiled)", tsc, img, both, "torch.compile, no NMS")
                if a.yolo:
                    add("two_stage + NMS (compiled)", lambda x: nms(tsc(x)), img, both, "torch.compile, trained weights")
        except Exception as e:  # noqa: BLE001  (a baseline that does not compile must not lose the other rows)
            print(f"  compiling a baseline failed ({type(e).__name__}: {str(e)[:120]}); rows skipped", flush=True)

    return {
        "date": datetime.now().isoformat(timespec="seconds"),
        "device": torch.cuda.get_device_name(0) if gpu else f"CPU ({platform.processor() or platform.machine()})",
        "precision": "fp16" if gpu else "fp32", "torch": torch.__version__, "mamba_backend": f"Mamba-1: {MAMBA_BACKEND}; Mamba-2: {MAMBA2_BACKEND}",
        "imgsz": a.imgsz, "batch": 1, "warmup": warmup, "runs": runs,
        "yolo_weights": str(a.yolo) if a.yolo else None, "rows": rows,
    }


def to_markdown(r: dict) -> str:
    gpu = r["precision"] == "fp16"
    lines = [
        f"Speed and size, {r['device']}, {r['precision']}, batch 1, {r['imgsz']} x {r['imgsz']}, "
        f"{r['warmup']} warm-up + {r['runs']} timed runs. Mamba: {r['mamba_backend']}. {r['date']}.",
        "",
        "| Model | Params (M) | ms / image | FPS | Share of 65 FPS budget |" + (" GPU memory (MB) |" if gpu else "")
        + " Note |",
        "|---|---|---|---|---|" + ("---|" if gpu else "") + "---|",
    ]
    for row in r["rows"]:
        mem = f" {row['gpu_mem_mb']} |" if gpu else ""
        lines.append(f"| {row['model']} | {row['params_m']:.2f} | {row['ms']:.2f} | {row['fps']:.1f} | "
                     f"{row['budget_pct']}% |{mem} {row['note']} |")
    lines += ["", f"PER-3 target for the whole UniMamba: under {TARGET_PARAMS_M}M parameters and over {TARGET_FPS} FPS "
              f"(under {BUDGET_MS:.1f} ms per image), measured by the unimamba + NMS row. The mamba rows are only "
              "the Mamba blocks."]
    if not gpu:
        lines.append("CPU run: use these numbers to check the script and for POR-3 only. "
                     "PER-3 is measured on a T4 GPU.")
    return "\n".join(lines) + "\n"


def main(argv: list[str] | None = None) -> dict:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--yolo", type=Path, help="trained YOLOv8 best.pt (adds the + NMS rows)")
    p.add_argument("--out", type=Path, default=paths.RUNS_DIR / "benchmark")
    p.add_argument("--imgsz", type=int, default=640, help="square input size, a multiple of 32")
    p.add_argument("--warmup", type=int, help="untimed runs (default: 50 on GPU, 3 on CPU)")
    p.add_argument("--runs", type=int, help="timed runs (default: 500 on GPU, 10 on CPU)")
    p.add_argument("--cpu", action="store_true", help="time on CPU even if a GPU is present (POR-3)")
    p.add_argument("--unimamba", type=Path, help="trained UniMamba best.pt (else untrained: same speed, "
                   "but NMS time depends on how many boxes a trained model keeps)")
    p.add_argument("--compile", action="store_true", help="also time UniMamba after torch.compile (GPU)")
    p.add_argument("--skip-mamba1", action="store_true", help="leave out the slow old Mamba-1 row")
    p.add_argument("--variants", nargs="*", choices=sorted(VARIANTS),
                   help="also time these faster UniMamba designs, compiled (needs --compile and a GPU)")
    a = p.parse_args(argv)
    if a.imgsz % 32:
        p.error("--imgsz must be a multiple of 32")

    result = run(a)
    a.out.mkdir(parents=True, exist_ok=True)
    (a.out / "results.json").write_text(json.dumps(result, indent=2))
    md = to_markdown(result)
    (a.out / "results.md").write_text(md, encoding="utf-8")
    print("\n" + md)
    return result


if __name__ == "__main__":
    main()
