"""Prepare a Kaggle session for HydroLens training. Run from ml/ (the Kaggle notebook does this):

    python -m scripts.kaggle_setup --data /tmp/hydrolens_data --runs /kaggle/working/runs

Kaggle has no Google Drive, so data and earlier runs come in as Kaggle inputs ("+ Add Input"):

  * the datasets: raw.zip uploaded as a Kaggle Dataset. Kaggle usually unpacks it, so the folders
    raw/uieb, raw/euvp, raw/urpc2020 appear somewhere under /kaggle/input; a zip that was kept
    packed is unpacked here. <data>/raw is linked to it (inputs are read-only, so processed files
    go to <data>/processed, which is writable).
  * earlier runs: the Drive folder hydrolens/runs uploaded as a Dataset, and/or the output of an
    earlier version of the Kaggle notebook. Each run folder (yolov8s_urpc, funie_gan, ...) is copied
    to <runs>, choosing the copy with the most finished epochs when there are several.

Nothing is ever deleted; a run already in <runs> is replaced only by a copy with more epochs.
"""
from __future__ import annotations

import argparse
import os
import shutil
import zipfile
from pathlib import Path

DATASETS = ("uieb", "euvp", "urpc2020")
RUN_NAMES = ("yolov8s_urpc", "funie_gan", "eval_enhancement", "eval_detection", "benchmark", "unimamba",
             "eval_unimamba")
MAX_DEPTH = 6


def _walk_dirs(root: Path, max_depth: int = MAX_DEPTH):
    """Every directory under root (breadth-first, sorted, no symlink loops), up to max_depth."""
    level = [root]
    for _ in range(max_depth + 1):
        nxt = []
        for d in level:
            yield d
            try:
                nxt += sorted(c for c in d.iterdir() if c.is_dir() and not c.is_symlink())
            except OSError:
                pass
        level = nxt


def find_raw_dir(input_root: Path) -> Path | None:
    """The folder holding uieb/, euvp/ and urpc2020/ side by side."""
    for d in _walk_dirs(input_root):
        if all((d / name).is_dir() for name in DATASETS):
            return d
    return None


def find_raw_zip(input_root: Path) -> Path | None:
    for d in _walk_dirs(input_root):
        for f in sorted(d.glob("*.zip")):
            if f.name.lower().startswith("raw"):
                return f
    return None


def link_data(input_root: Path, data_dir: Path) -> Path:
    """Make <data>/raw point at the datasets. Returns the real raw folder."""
    raw = data_dir / "raw"
    if raw.exists() and all((raw / n).is_dir() for n in DATASETS):
        return raw.resolve()
    src = find_raw_dir(input_root)
    if src is None:
        z = find_raw_zip(input_root)
        if z is None:
            raise SystemExit(f"No datasets found under {input_root}. In the notebook: + Add Input, and "
                             "add your Kaggle Dataset made from raw.zip (folders uieb, euvp, urpc2020).")
        print(f"Unpacking {z} ...", flush=True)
        unpack = data_dir / "unzipped"
        with zipfile.ZipFile(z) as zf:
            zf.extractall(unpack)
        src = find_raw_dir(unpack)
        if src is None:
            raise SystemExit(f"{z} does not contain the folders {', '.join(DATASETS)}.")
    data_dir.mkdir(parents=True, exist_ok=True)
    if raw.is_symlink():
        raw.unlink()
    if src != raw:
        os.symlink(src, raw, target_is_directory=True)
    return src


def run_progress(run: Path) -> int:
    """How far a run got: finished epochs in results.csv (Ultralytics) or log.csv (FUnIE-GAN).

    Runs without a log (eval folders) count as 0, so any copy will do.
    """
    for log in ("results.csv", "log.csv"):
        f = run / log
        if f.is_file():
            return max(sum(1 for line in f.read_text().splitlines() if line.strip()) - 1, 0)
    return 0


def restore_runs(input_root: Path, runs: Path, names=RUN_NAMES) -> dict[str, str]:
    """Copy the furthest-along copy of every run in `names` from the inputs into `runs`."""
    report = {}
    runs.mkdir(parents=True, exist_ok=True)
    found: dict[str, list[Path]] = {n: [] for n in names}
    for d in _walk_dirs(input_root):
        if d.name in found and d.parent != runs:
            found[d.name].append(d)
    for name, cands in found.items():
        dst = runs / name
        have = run_progress(dst) if dst.exists() else -1
        best = max(cands, key=run_progress, default=None)
        if best is None:
            report[name] = f"kept ({have} epochs)" if have >= 0 else "not found"
            continue
        if run_progress(best) > have:
            if dst.exists():
                shutil.rmtree(dst)  # only ever replaced by a copy that is further along
            shutil.copytree(best, dst)
            report[name] = f"copied from {best} ({run_progress(best)} epochs)"
        else:
            report[name] = f"kept ({have} epochs)"
    return report


def main(argv: list[str] | None = None) -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--input", type=Path, default=Path("/kaggle/input"))
    p.add_argument("--data", type=Path, default=Path("/tmp/hydrolens_data"))
    p.add_argument("--runs", type=Path, default=Path("/kaggle/working/runs"))
    a = p.parse_args(argv)

    src = link_data(a.input, a.data)
    print(f"Datasets: {a.data / 'raw'} -> {src}")
    for name, what in restore_runs(a.input, a.runs).items():
        print(f"  {name:18s} {what}")


if __name__ == "__main__":
    main()
