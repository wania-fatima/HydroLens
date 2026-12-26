"""UniMambaPredictor (MODEL_BACKEND=unimamba). Needs PyTorch: skipped where it is not installed (CI's backend job);
runs inside the Docker image, which has it."""
import numpy as np
import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("torchvision")


@pytest.fixture
def checkpoint(tmp_path):
    from app.inference.unimamba import _import_model_code
    UniMamba, _ = _import_model_code()
    cfg = {"nc": 4, "mamba": 2, "depths": [1, 1], "skips": True, "scan": "alt2", "d_state": None, "decoder_norm": True}
    torch.manual_seed(0)
    model = UniMamba(**cfg, pretrained=False)
    path = tmp_path / "best.pt"
    torch.save({"config": cfg, "epoch": 7, "metrics": {"map50": 0.1}, "state_dict": model.state_dict()}, path)
    return path


def test_output_keeps_the_upload_size_and_boxes_stay_inside(checkpoint):
    from app.inference.unimamba import UniMambaPredictor
    p = UniMambaPredictor(checkpoint, conf=0.0, max_det=50)   # conf 0: an untrained model still returns boxes
    assert p.version == "unimamba-epoch7"
    img = np.random.default_rng(0).integers(0, 255, (300, 520, 3), dtype=np.uint8)   # wide: padding top/bottom
    out, dets = p.predict(img)
    assert out.shape == img.shape and out.dtype == np.uint8
    assert dets and len(dets) <= 50
    for d in dets:
        assert 0 <= d.x1 < d.x2 <= 520 and 0 <= d.y1 < d.y2 <= 300
        assert 0 <= d.class_id < 4 and 0.0 <= d.confidence <= 1.0


def test_untrained_decoder_returns_the_input_unchanged(checkpoint):
    """The decoder's last layer starts at zero (enhanced = input), so only resizing could change pixels: the
    full-size output must be the upload itself, not a blurred 640 px copy."""
    from app.inference.unimamba import UniMambaPredictor
    sd = torch.load(checkpoint, weights_only=True)
    sd["state_dict"]["decoder.out.weight"].zero_(); sd["state_dict"]["decoder.out.bias"].zero_()
    torch.save(sd, checkpoint)
    img = np.random.default_rng(1).integers(0, 255, (480, 360, 3), dtype=np.uint8)
    out, _ = UniMambaPredictor(checkpoint).predict(img)
    assert np.abs(out.astype(int) - img).max() <= 1


def test_missing_checkpoint_says_where_to_put_it(tmp_path):
    from app.inference.unimamba import UniMambaPredictor
    with pytest.raises(FileNotFoundError, match="MODEL_CHECKPOINT"):
        UniMambaPredictor(tmp_path / "nope.pt")
