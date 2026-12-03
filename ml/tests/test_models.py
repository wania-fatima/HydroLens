"""Fast CPU checks for the ML code (run in CI on every push). No datasets needed.

    cd ml && python -m pytest -q tests
"""
import numpy as np
import torch

from hydrolens_ml import metrics
from hydrolens_ml.models.backbone.mamba import Mamba, make_mamba, selective_scan
from hydrolens_ml.models.enhancement.funie_gan import FUnIEDiscriminator, FUnIEGenerator


def sequential_scan(a, b):
    h, out = torch.zeros_like(b[:, 0]), []
    for t in range(a.shape[1]):
        h = a[:, t] * h + b[:, t]
        out.append(h)
    return torch.stack(out, 1)


def test_parallel_scan_matches_step_by_step_reference():
    torch.manual_seed(0)
    a = torch.rand(2, 300, 4, 3) * 0.5 + 0.5
    b = torch.randn(2, 300, 4, 3)
    for chunk in (7, 64, 512):  # chunk boundaries must not change the result
        assert torch.allclose(selective_scan(a, b, chunk=chunk), sequential_scan(a, b), atol=1e-5)


def test_mamba_forward_backward_and_mamba_ssm_compatible_names():
    m = Mamba(d_model=32)
    x = torch.randn(2, 128, 32, requires_grad=True)
    y = m(x)
    y.sum().backward()
    assert y.shape == x.shape and torch.isfinite(x.grad).all()
    expected = {"A_log", "D", "conv1d.bias", "conv1d.weight", "dt_proj.bias", "dt_proj.weight",
                "in_proj.weight", "out_proj.weight", "x_proj.weight"}
    assert set(m.state_dict()) == expected  # same keys as mamba_ssm.Mamba -> weights interchangeable
    assert isinstance(make_mamba(32), torch.nn.Module)


def test_mamba_is_causal():
    """Output at step t must not depend on inputs after t."""
    torch.manual_seed(0)
    m = Mamba(d_model=16).eval()
    x = torch.randn(1, 40, 16)
    x2 = x.clone()
    x2[:, 30:] += 5.0
    with torch.no_grad():
        assert torch.allclose(m(x)[:, :30], m(x2)[:, :30], atol=1e-5)


def test_funie_shapes_and_size():
    g, d = FUnIEGenerator(), FUnIEDiscriminator()
    x = torch.randn(1, 3, 256, 256)
    y = g(x)
    assert y.shape == x.shape and y.abs().max() <= 1  # tanh output
    assert d(x, y).shape == (1, 1, 16, 16)  # PatchGAN 16x16
    assert g(torch.randn(1, 3, 96, 160)).shape == (1, 3, 96, 160)  # any size divisible by 32
    n = sum(p.numel() for p in g.parameters())
    assert 6.9e6 < n < 7.1e6  # 7.02M, as in the FUnIE-GAN paper


def test_metrics_behave():
    rng = np.random.default_rng(0)
    img = rng.integers(0, 256, (64, 64, 3), dtype=np.uint8)
    noisy = np.clip(img.astype(int) + rng.integers(-20, 21, img.shape), 0, 255).astype(np.uint8)
    assert metrics.ssim(img, img) == 1.0
    assert 20 < metrics.psnr(noisy, img) < 40
    flat = np.full((64, 64, 3), 128, np.uint8)
    assert metrics.uiqm(img) > metrics.uiqm(flat)  # a busy colourful image beats a grey one
    assert 0 <= metrics.uciqe(img) <= 1.5
    out = metrics.all_metrics(noisy, img)
    assert set(out) == {"psnr", "ssim", "uiqm", "uciqe"}


# ---------------------------------------------------------------- Mamba-2 (chunked SSD scan)
from hydrolens_ml.models.backbone.mamba2 import Mamba2, segsum, segsum_from_cumsum, ssd_scan  # noqa: E402


def ssd_step_by_step(x, log_a, b, c):
    """h_t = exp(log_a_t) h_{t-1} + x_t b_t^T, y_t = h_t c_t, one step at a time (the definition)."""
    h, out = torch.zeros(*x.shape[:1], *x.shape[2:], b.shape[-1]), []
    for t in range(x.shape[1]):
        h = torch.exp(log_a[:, t])[..., None, None] * h + x[:, t, ..., None] * b[:, t, None, None, :]
        out.append((h * c[:, t, None, None, :]).sum(-1))
    return torch.stack(out, 1)


def test_ssd_scan_matches_step_by_step_reference():
    torch.manual_seed(0)
    x, log_a = torch.randn(2, 150, 3, 4), -torch.rand(2, 150, 3)
    b, c = torch.randn(2, 150, 5), torch.randn(2, 150, 5)
    ref = ssd_step_by_step(x, log_a, b, c)
    for chunk in (7, 64, 150, 256):  # chunk size and padding must not change the result
        assert torch.allclose(ssd_scan(x, log_a, b, c, chunk), ref, atol=1e-4)


def test_segsum_forms_agree():
    a = -torch.rand(3, 16)
    assert torch.allclose(segsum(a).exp(), segsum_from_cumsum(a.cumsum(-1)).exp(), atol=1e-6)


def test_mamba2_forward_backward_and_mamba_ssm_compatible_names():
    m = Mamba2(d_model=64)
    x = torch.randn(2, 100, 64, requires_grad=True)
    y = m(x)
    y.sum().backward()
    assert y.shape == x.shape and torch.isfinite(x.grad).all()
    expected = {"A_log", "D", "dt_bias", "conv1d.bias", "conv1d.weight", "in_proj.weight", "norm.weight",
                "out_proj.weight"}
    assert set(m.state_dict()) == expected  # same keys as mamba_ssm.Mamba2 -> weights interchangeable


def test_mamba2_is_causal():
    torch.manual_seed(0)
    m = Mamba2(d_model=64).eval()
    x = torch.randn(1, 90, 64)
    x2 = x.clone()
    x2[:, 70:] += 1.0  # change only the future
    with torch.no_grad():
        assert torch.allclose(m(x)[:, :70], m(x2)[:, :70], atol=1e-5)
