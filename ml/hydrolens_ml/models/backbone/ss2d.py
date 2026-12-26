"""SS2D block: a Mamba layer applied to a 2-D feature map along four scan orders (VMamba-style).

A Mamba layer reads a sequence in one direction, so one flattening of an image lets each pixel see only
the pixels before it. Reading the map row by row, column by column and both of those reversed lets every
pixel collect information from the whole map. The four sequences go through ONE Mamba layer (shared
weights), the outputs are put back in place and summed, then an MLP follows. Both parts are residual.

With Mamba-2 the per-token projections run once on the map and only the scan sees the four orders
(`Mamba2.forward_cross`); with Mamba-1 (kept for the benchmark's "before" row) the whole layer runs on
the four sequences.

Precision: while training, the block runs in FP32 even inside an FP16 autocast region. In FP16 the Mamba
projections and the residual stream can overflow (65504 max) once the weights grow, which gives inf, then NaN
in the scan; on a T4 (no bfloat16) this stopped a run at epoch 7. The two Mamba stages work at 1/16 and 1/32
resolution, so FP32 costs little. Inference keeps the autocast dtype (the measured FP16 speed).
"""
from __future__ import annotations

import torch
import torch.nn as nn

from hydrolens_ml.models.backbone.mamba import make_mamba
from hydrolens_ml.models.backbone.mamba2 import Mamba2


class SS2DBlock(nn.Module):
    """(B, C, H, W) -> (B, C, H, W). mamba = 2 (fast chunked SSD, default) or 1 (original selective scan)."""

    def __init__(self, dim: int, mamba: int = 2, d_state: int | None = None, mlp_ratio: float = 2.0,
                 prefer_fast: bool = True, orders=Mamba2.ORDERS):
        super().__init__()
        if mamba != 2 and tuple(orders) != Mamba2.ORDERS:
            raise ValueError("scan orders other than the four VMamba ones need mamba=2")
        self.orders = tuple(orders)
        self.norm1, self.norm2 = nn.LayerNorm(dim), nn.LayerNorm(dim)
        self.version = mamba
        if mamba == 2:  # always the portable module: the CUDA Mamba2 has no cross-scan entry point
            self.mamba = Mamba2(dim, d_state=d_state or 64)
        elif mamba == 1:
            self.mamba = make_mamba(dim, d_state=d_state or 16, prefer_fast=prefer_fast)
        else:
            raise ValueError(f"mamba must be 1 or 2, got {mamba}")
        hidden = int(dim * mlp_ratio)
        self.mlp = nn.Sequential(nn.Linear(dim, hidden), nn.GELU(), nn.Linear(hidden, dim))

    fp32_train = True  # see the module docstring

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self.training and self.fp32_train and torch.is_autocast_enabled(x.device.type):
            with torch.autocast(x.device.type, enabled=False):
                return self._forward(x.float()).to(x.dtype)
        return self._forward(x)

    def _forward(self, x: torch.Tensor) -> torch.Tensor:
        b, c, h, w = x.shape
        t = x.permute(0, 2, 3, 1)                                  # B H W C
        rows = t.reshape(b, h * w, c)                              # row-major order
        if self.version == 2:
            out = rows + self.mamba.forward_cross(self.norm1(rows), h, w, self.orders)
            out = out + self.mlp(self.norm2(out))
            return out.reshape(b, h, w, c).permute(0, 3, 1, 2)
        cols = t.transpose(1, 2).reshape(b, h * w, c)              # column-major order
        y = self.mamba(self.norm1(torch.cat([rows, cols, rows.flip(1), cols.flip(1)], 0)))
        y_r, y_c, y_rr, y_cr = y.chunk(4, 0)
        y_cols = (y_c + y_cr.flip(1)).reshape(b, w, h, c).transpose(1, 2).reshape(b, h * w, c)
        out = rows + y_r + y_rr.flip(1) + y_cols
        out = out + self.mlp(self.norm2(out))
        return out.reshape(b, h, w, c).permute(0, 3, 1, 2)
