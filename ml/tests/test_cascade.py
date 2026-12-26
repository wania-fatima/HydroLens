"""CPU check for the fair cascade baseline: FUnIE-enhanced URPC splits and the YOLO data file (tiny fake data)."""
import json

import numpy as np
import pytest
import torch
from PIL import Image

pytest.importorskip("ultralytics")   # before yaml: CI's CPU job has neither (ultralytics brings PyYAML)
import yaml  # noqa: E402

from hydrolens_ml import paths  # noqa: E402
from hydrolens_ml.models.enhancement.funie_gan import FUnIEGenerator  # noqa: E402
from scripts import eval_detection, train_cascade_yolo  # noqa: E402


def test_enhanced_splits_and_data_yaml(tmp_path, monkeypatch):
    urpc = tmp_path / "urpc"
    for split in ("train", "valid", "test"):
        (urpc / split / "images").mkdir(parents=True)
        (urpc / split / "labels").mkdir(parents=True)
        for i in range(2):
            Image.fromarray(np.random.randint(0, 255, (48, 64, 3), np.uint8)).save(urpc / split / "images" / f"{split}{i}.jpg")
            (urpc / split / "labels" / f"{split}{i}.txt").write_text("1 0.5 0.5 0.2 0.2\n")
    monkeypatch.setattr(paths, "URPC_DIR", urpc)
    ckpt = tmp_path / "funie.pt"
    torch.manual_seed(0)
    torch.save({"state_dict": FUnIEGenerator().state_dict()}, ckpt)
    root = tmp_path / "enhanced"
    for split in ("train", "valid", "test"):
        assert eval_detection.build_enhanced_split(ckpt, 64, "cpu", split, root=root) == root
        imgs = sorted((root / split / "images").iterdir())
        assert [p.stem for p in imgs] == [f"{split}0", f"{split}1"] and Image.open(imgs[0]).size == (64, 48)
        assert (root / split / "labels" / f"{split}0.txt").read_text() == "1 0.5 0.5 0.2 0.2\n"   # labels unchanged
        assert json.loads((root / f"{split}.meta.json").read_text())["max_side"] == 64
    mtime = (root / "test" / "images" / "test0.jpg").stat().st_mtime
    eval_detection.build_enhanced_split(ckpt, 64, "cpu", "test", root=root)                     # cached: not rebuilt
    assert (root / "test" / "images" / "test0.jpg").stat().st_mtime == mtime
    cfg = yaml.safe_load(train_cascade_yolo.write_data_yaml(root).read_text())
    assert cfg["train"] == "train/images" and cfg["val"] == "valid/images" and cfg["names"] == list(paths.SPECIES)
