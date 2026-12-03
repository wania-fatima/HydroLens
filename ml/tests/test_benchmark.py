"""CPU checks for scripts/benchmark.py (no GPU, datasets or ultralytics needed).

    cd ml && python -m pytest -q tests/test_benchmark.py
"""
import json

import torch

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


def test_ss2d_probe_keeps_shape_and_scans_four_directions():
    torch.manual_seed(0)
    blk = bm.SS2DProbe(dim=8).eval()
    assert blk(torch.randn(1, 8, 5, 6)).shape == (1, 8, 5, 6)

    # With a running sum in place of Mamba, every output pixel must see every input pixel: the
    # first pixel only sees the last one through the reversed scans, the last only sees the
    # first through the forward scans. One causal scan would miss one of these.
    blk.mamba = _RunningSum()
    blk.norm1 = torch.nn.Identity()
    x = torch.zeros(1, 8, 5, 6)
    for (i, j), (k, m) in (((-1, -1), (0, 0)), ((0, 0), (-1, -1)), ((0, -1), (-1, 0))):
        x2 = x.clone()
        x2[:, :, i, j] = 1.0
        with torch.no_grad():
            assert not torch.allclose(blk(x)[:, :, k, m], blk(x2)[:, :, k, m])


def test_mamba_probe_inputs_match_planned_strides():
    probe = bm.MambaProbe(bm.PLANNED_MAMBA_STAGES)
    feats = probe.make_inputs(640, "cpu", torch.float32)
    assert [tuple(f.shape) for f in feats] == [(1, 192, 40, 40), (1, 384, 20, 20)]


def test_main_writes_tables(tmp_path):
    result = bm.main(["--out", str(tmp_path), "--imgsz", "64", "--warmup", "0", "--runs", "1", "--cpu"])
    names = [r["model"] for r in result["rows"]]
    assert names[0] == "funie_gan" and names[-2:] == ["mamba_planned", "mamba_if_at_1/8"]
    assert json.loads((tmp_path / "results.json").read_text())["imgsz"] == 64
    md = (tmp_path / "results.md").read_text(encoding="utf-8")
    assert "| funie_gan | 7.02 |" in md and "CPU run" in md
