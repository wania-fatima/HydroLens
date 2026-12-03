"""Kaggle session setup and moving a YOLO run between machines (Colab -> Kaggle).

    cd ml && python -m pytest -q tests/test_kaggle.py
"""
import os
import subprocess
import sys
import zipfile
from pathlib import Path

import pytest

from scripts import kaggle_setup as ks

ML_DIR = Path(__file__).resolve().parents[1]
_TEXT = {"capture_output": True, "encoding": "utf-8", "errors": "replace"}  # Ultralytics prints emoji


def _symlinks_work(tmp_path) -> bool:
    try:
        os.symlink(tmp_path, tmp_path / "_probe", target_is_directory=True)
        return True
    except OSError:  # Windows without developer mode
        return False


def _raw(root: Path) -> Path:
    for n in ks.DATASETS:
        (root / "raw" / n).mkdir(parents=True)
    return root / "raw"


def _run(root: Path, name: str, epochs: int, log="results.csv") -> Path:
    d = root / name
    (d / "weights").mkdir(parents=True)
    (d / log).write_text("epoch,loss\n" + "".join(f"{i},0.1\n" for i in range(epochs)))
    return d


def test_find_raw_dir_any_depth(tmp_path):
    raw = _raw(tmp_path / "input" / "datasets" / "someone" / "hydrolens-raw")
    assert ks.find_raw_dir(tmp_path / "input") == raw
    assert ks.find_raw_dir(tmp_path / "nothing") is None


def test_link_data_unpacked_and_zipped(tmp_path):
    if not _symlinks_work(tmp_path):
        pytest.skip("symlinks not allowed here")
    inp = tmp_path / "input"
    raw = _raw(inp / "hydrolens-raw")
    assert ks.link_data(inp, tmp_path / "data") == raw
    assert (tmp_path / "data" / "raw" / "urpc2020").is_dir()

    # a dataset Kaggle left zipped
    zinp = tmp_path / "zinput" / "ds"
    zinp.mkdir(parents=True)
    with zipfile.ZipFile(zinp / "raw.zip", "w") as z:
        for n in ks.DATASETS:
            z.writestr(f"raw/{n}/a.txt", "x")
    src = ks.link_data(tmp_path / "zinput", tmp_path / "data2")
    assert (src / "uieb" / "a.txt").is_file() and (tmp_path / "data2" / "raw" / "euvp").is_dir()


def test_link_data_without_datasets_explains(tmp_path):
    (tmp_path / "input").mkdir()
    with pytest.raises(SystemExit, match="Add Input"):
        ks.link_data(tmp_path / "input", tmp_path / "data")


def test_restore_runs_takes_furthest_copy_and_never_goes_back(tmp_path):
    inp, runs = tmp_path / "input", tmp_path / "working" / "runs"
    _run(inp / "drive-runs" / "runs", "yolov8s_urpc", 30)          # uploaded from Colab Drive
    _run(inp / "kaggle-v1" / "runs", "yolov8s_urpc", 55)           # output of an earlier Kaggle version
    _run(inp / "drive-runs" / "runs", "funie_gan", 40, log="log.csv")
    rep = ks.restore_runs(inp, runs)
    assert ks.run_progress(runs / "yolov8s_urpc") == 55 and "kaggle-v1" in rep["yolov8s_urpc"]
    assert ks.run_progress(runs / "funie_gan") == 40
    assert rep["benchmark"] == "not found"

    # this session trained further: an older input copy must not overwrite it
    _run(tmp_path / "x", "yolov8s_urpc", 60)
    (runs / "yolov8s_urpc" / "results.csv").write_bytes((tmp_path / "x/yolov8s_urpc/results.csv").read_bytes())
    assert ks.restore_runs(inp, runs)["yolov8s_urpc"] == "kept (60 epochs)"
    assert ks.run_progress(runs / "yolov8s_urpc") == 60


# ------------------------------------------------------------------ train_yolo across machines
_TRAIN_STOP_AFTER_EPOCH_1 = """
import sys
from ultralytics import YOLO
from hydrolens_ml import paths
m = YOLO('yolov8n.yaml')
def stop(tr):
    if tr.epoch == 0: raise KeyboardInterrupt
m.add_callback('on_model_save', stop)
try:
    m.train(data=str(paths.URPC_YAML), epochs=3, imgsz=32, batch=4, workers=0, project=sys.argv[1],
            name='yolov8s_urpc', exist_ok=True, device='cpu', plots=False, amp=False, val=False)
except KeyboardInterrupt:
    pass
"""


def _tiny_urpc(data: Path) -> dict:
    """A 4-image URPC look-alike under <data>/raw and its dataset yaml; returns the env to use it."""
    import numpy as np
    from PIL import Image

    rng = np.random.default_rng(0)
    for split in ("train", "valid", "test"):
        for sub in ("images", "labels"):
            (data / "raw" / "urpc2020" / split / sub).mkdir(parents=True)
        for i in range(4):
            Image.fromarray(rng.integers(0, 255, (32, 32, 3), dtype=np.uint8)).save(
                data / "raw" / "urpc2020" / split / "images" / f"{i}.jpg")
            (data / "raw" / "urpc2020" / split / "labels" / f"{i}.txt").write_text(f"{i} 0.5 0.5 0.4 0.4\n")
    env = {**os.environ, "HYDROLENS_DATA": str(data)}
    prep = ("from hydrolens_ml import paths; paths.PROCESSED_DIR.mkdir(parents=True); "
            "from scripts.prepare_data import prepare_urpc; prepare_urpc()")
    subprocess.run([sys.executable, "-c", prep], cwd=ML_DIR, env=env, check=True)
    return env


def test_yolo_run_moves_machine_and_resumes(tmp_path):
    """Start on 'Colab' paths, stop after epoch 1, move the run to 'Kaggle' paths, resume there."""
    pytest.importorskip("ultralytics")
    import shutil

    from scripts.train_yolo import run_state

    env_a = _tiny_urpc(tmp_path / "A" / "data")
    subprocess.run([sys.executable, "-c", _TRAIN_STOP_AFTER_EPOCH_1, str(tmp_path / "A" / "runs")],
                   cwd=ML_DIR, env=env_a, check=True, capture_output=True)
    shutil.copytree(tmp_path / "A" / "runs", tmp_path / "B" / "runs")
    shutil.rmtree(tmp_path / "A")  # the old machine is gone
    last = tmp_path / "B" / "runs" / "yolov8s_urpc" / "weights" / "last.pt"
    assert run_state(last) == (False, 1, 3)

    env_b = _tiny_urpc(tmp_path / "B" / "data")
    cmd = [sys.executable, "-m", "scripts.train_yolo", "--project", str(tmp_path / "B" / "runs"),
           "--workers", "0", "--device", "cpu"]
    # a time limit of ~0 h pauses after the next epoch, still resumable
    out = subprocess.run(cmd + ["--max-hours", "0.000001"], cwd=ML_DIR, env=env_b, check=True, **_TEXT).stdout
    assert "Time limit" in out and run_state(last) == (False, 2, 3)
    assert not (tmp_path / "A").exists()  # nothing written to the old machine's folders

    subprocess.run(cmd, cwd=ML_DIR, env=env_b, check=True, capture_output=True)
    assert run_state(last) == (True, 3, 3)
    assert ks.run_progress(last.parents[1]) == 3  # results.csv continued in the new place
    out = subprocess.run(cmd, cwd=ML_DIR, env=env_b, check=True, **_TEXT).stdout
    assert "already finished" in out
