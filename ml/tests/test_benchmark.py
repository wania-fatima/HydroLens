"""CPU checks for scripts/benchmark.py (no GPU, datasets or ultralytics needed).

    cd ml && python -m pytest -q tests/test_benchmark.py
"""
import json

import torch

from hydrolens_ml.models.backbone.ss2d import SS2DBlock
from scripts import benchmark as bm


def test_count_params_in_millions():
    assert bm.count_params(torch.nn.Linear(1000, 1000)) == 1.001  # 1,000,000 weights + 1,000 biases


def test_time_fn_is_positive_and_runs_the_function():
    calls = []
    ms = bm.time_fn(lambda x: calls.append(x), 1, warmup=2, runs=3, device="cpu")
    assert ms >= 0 and len(calls) == 5


class _RunningSum(torch.nn.Module):
    """A causal 'scan' whose memory never fades, so dependence between pixels is exact."""

    def forward(self, x):
        return x.cumsum(1)


def test_ss2d_block_keeps_shape_and_scans_four_directions():
    torch.manual_seed(0)
    blk = SS2DBlock(dim=64, mamba=1).eval()
    assert blk(torch.randn(1, 64, 5, 6)).shape == (1, 64, 5, 6)

    # With a running sum in place of Mamba, every output pixel must see every input pixel: the
    # first pixel only sees the last one through the reversed scans, the last only sees the
    # first through the forward scans. One causal scan would miss one of these.
    blk.mamba = _RunningSum()
    blk.norm1 = torch.nn.Identity()
    x = torch.zeros(1, 64, 5, 6)
    for (i, j), (k, m) in (((-1, -1), (0, 0)), ((0, 0), (-1, -1)), ((0, -1), (-1, 0))):
        x2 = x.clone()
        x2[:, :, i, j] = 1.0
        with torch.no_grad():
            assert not torch.allclose(blk(x)[:, :, k, m], blk(x2)[:, :, k, m])


def test_mamba2_cross_scan_equals_four_separate_scans():
    """forward_cross runs the projections once; it must equal running the whole layer on the 4 orders."""
    torch.manual_seed(0)
    blk = SS2DBlock(dim=64, mamba=2).eval()
    x = torch.randn(2, 64, 5, 6)
    b, c, h, w = x.shape
    t = x.permute(0, 2, 3, 1)
    rows, cols = t.reshape(b, h * w, c), t.transpose(1, 2).reshape(b, h * w, c)
    with torch.no_grad():
        y = blk.mamba(blk.norm1(torch.cat([rows, cols, rows.flip(1), cols.flip(1)], 0)))
        y_r, y_c, y_rr, y_cr = y.chunk(4, 0)
        four = y_r + y_rr.flip(1) + (y_c + y_cr.flip(1)).reshape(b, w, h, c).transpose(1, 2).reshape(b, h * w, c)
        assert torch.allclose(blk.mamba.forward_cross(blk.norm1(rows), h, w), four, atol=1e-5)


def test_mamba_probe_inputs_match_planned_strides():
    probe = bm.MambaProbe(bm.PLANNED_MAMBA_STAGES)
    feats = probe.make_inputs(640, "cpu", torch.float32)
    assert [tuple(f.shape) for f in feats] == [(1, 192, 40, 40), (1, 384, 20, 20)]
    # same layout, but Mamba-2 (expand 2, no dt_rank / x_proj, MLP ratio 2) needs fewer parameters
    assert bm.count_params(probe) < bm.count_params(bm.MambaProbe(bm.PLANNED_MAMBA_STAGES, mamba=1, mlp_ratio=4))


def test_main_writes_tables(tmp_path):
    result = bm.main(["--out", str(tmp_path), "--imgsz", "64", "--warmup", "0", "--runs", "1", "--cpu"])
    names = [r["model"] for r in result["rows"]]
    assert names[0] == "funie_gan" and names[-5:] == ["mamba1_planned (old scan)", "mamba2_planned",
                                                      "mamba2_if_at_1/8", "unimamba", "unimamba + NMS"]
    um = next(r for r in result["rows"] if r["model"] == "unimamba")
    assert um["params_m"] < bm.TARGET_PARAMS_M
    assert json.loads((tmp_path / "results.json").read_text())["imgsz"] == 64
    md = (tmp_path / "results.md").read_text(encoding="utf-8")
    assert "| funie_gan | 7.02 |" in md and "CPU run" in md
