"""Image-quality metrics for underwater enhancement. Every model is scored with this file.

Full-reference (need the ground-truth image):
  PSNR  (dB, higher is better)
  SSIM  (0-1, higher is better)
No-reference (judge the output alone, standard in underwater papers):
  UIQM  Panetta, Gao & Agaian, IEEE J. Oceanic Eng. 2016  (colourfulness + sharpness + contrast)
  UCIQE Yang & Sowmya, IEEE TIP 2015                      (chroma spread + luminance contrast + saturation)

All functions take H x W x 3 uint8 RGB numpy arrays. Absolute UIQM/UCIQE values differ
slightly between public implementations, so compare models only with numbers from this file.
"""
import math

import numpy as np
from scipy import ndimage
from skimage.color import rgb2lab
from skimage.metrics import peak_signal_noise_ratio, structural_similarity


def psnr(pred: np.ndarray, target: np.ndarray) -> float:
    return float(peak_signal_noise_ratio(target, pred, data_range=255))


def ssim(pred: np.ndarray, target: np.ndarray) -> float:
    return float(structural_similarity(target, pred, channel_axis=2, data_range=255))


# ---------------------------------------------------------------- UIQM
def _trimmed_mean(x: np.ndarray, alpha_l: float = 0.1, alpha_r: float = 0.1) -> float:
    """Asymmetric alpha-trimmed mean (drops the lowest/highest 10%)."""
    x = np.sort(x)
    k = len(x)
    lo, hi = math.ceil(alpha_l * k), math.floor(alpha_r * k)
    return float(x[lo:k - hi].mean())


def _uicm(img: np.ndarray) -> float:
    r, g, b = (img[..., c].ravel() for c in range(3))
    rg, yb = r - g, (r + g) / 2 - b
    mu_rg, mu_yb = _trimmed_mean(rg), _trimmed_mean(yb)
    var_rg, var_yb = np.mean((rg - mu_rg) ** 2), np.mean((yb - mu_yb) ** 2)
    return -0.0268 * math.hypot(mu_rg, mu_yb) + 0.1586 * math.sqrt(var_rg + var_yb)


def _blocks(x: np.ndarray, w: int) -> np.ndarray:
    """Split H x W (x C) into non-overlapping w x w blocks -> (n_blocks, w*w*C)."""
    k2, k1 = x.shape[0] // w, x.shape[1] // w
    x = x[: k2 * w, : k1 * w]
    x = x.reshape(k2, w, k1, w, -1).swapaxes(1, 2)
    return x.reshape(k2 * k1, -1)


def _eme(x: np.ndarray, w: int = 10) -> float:
    b = _blocks(x, w)
    mx, mn = b.max(1), b.min(1)
    ok = (mx > 0) & (mn > 0)
    return float(2.0 / len(b) * np.log(mx[ok] / mn[ok]).sum())


def _uism(img: np.ndarray) -> float:
    total = 0.0
    for c, lam in zip(range(3), (0.299, 0.587, 0.114)):
        ch = img[..., c]
        edges = np.hypot(ndimage.sobel(ch, 0), ndimage.sobel(ch, 1))
        edges *= 255.0 / max(edges.max(), 1e-12)
        total += lam * _eme(edges * ch)
    return total


def _uiconm(img: np.ndarray, w: int = 10) -> float:
    b = _blocks(img, w)
    mx, mn = b.max(1), b.min(1)
    top, bot = mx - mn, mx + mn
    ok = (top > 0) & (bot > 0)
    ratio = top[ok] / bot[ok]
    return float(-1.0 / len(b) * (ratio * np.log(ratio)).sum())


def uiqm(img: np.ndarray) -> float:
    x = img.astype(np.float64)
    return 0.0282 * _uicm(x) + 0.2953 * _uism(x) + 3.5753 * _uiconm(x)


# ---------------------------------------------------------------- UCIQE
def uciqe(img: np.ndarray) -> float:
    lab = rgb2lab(img)
    lum, a, b = lab[..., 0] / 100.0, lab[..., 1] / 100.0, lab[..., 2] / 100.0
    chroma = np.hypot(a, b)
    sigma_c = chroma.std()
    lo, hi = np.percentile(lum, (1, 99))
    con_l = hi - lo
    sat = np.where(lum > 0, chroma / np.maximum(lum, 1e-6), 0.0).clip(0, 1)
    return float(0.4680 * sigma_c + 0.2745 * con_l + 0.2576 * sat.mean())


def all_metrics(pred: np.ndarray, target: np.ndarray | None = None) -> dict:
    out = {"uiqm": uiqm(pred), "uciqe": uciqe(pred)}
    if target is not None:
        out |= {"psnr": psnr(pred, target), "ssim": ssim(pred, target)}
    return out


def to_uint8(t) -> np.ndarray:
    """Torch C x H x W in [0, 1] -> H x W x 3 uint8."""
    return (t.detach().clamp(0, 1).permute(1, 2, 0).cpu().numpy() * 255.0 + 0.5).astype(np.uint8)
