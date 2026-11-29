"""Mamba (selective state-space) layer in pure PyTorch.

Why: the official `mamba-ssm` package only ships CUDA kernels that must be compiled for
the exact Python/PyTorch/CUDA combo, which breaks on new Colab images and cannot run on
the CPU-only inference server. This implementation runs anywhere (CPU or GPU).

Parameter names and shapes match `mamba_ssm.Mamba`, so a state_dict trained with one
loads into the other. `make_mamba()` picks the fast CUDA kernels when they are installed
and the model is on a GPU, otherwise this module.
"""
from __future__ import annotations

import math

import torch
import torch.nn as nn
import torch.nn.functional as F

try:  # optional fast path (Linux + CUDA only)
    from mamba_ssm import Mamba as _FastMamba
except Exception:  # noqa: BLE001
    _FastMamba = None


def selective_scan(a: torch.Tensor, b: torch.Tensor, chunk: int = 256) -> torch.Tensor:
    """Solve h_t = a_t * h_{t-1} + b_t (h_{-1} = 0) along dim 1.

    a, b: (B, L, D, N). Uses a log-depth parallel (Hillis-Steele) scan inside chunks and
    carries the state between chunks. Only multiplies values in (0, 1], so it is stable.
    """
    L = a.shape[1]
    outs, h_prev = [], None
    for s in range(0, L, chunk):
        ac, bc = a[:, s:s + chunk], b[:, s:s + chunk]
        n, k = ac.shape[1], 1
        while k < n:
            bc = torch.cat([bc[:, :k], bc[:, k:] + ac[:, k:] * bc[:, :-k]], dim=1)
            ac = torch.cat([ac[:, :k], ac[:, k:] * ac[:, :-k]], dim=1)
            k *= 2
        # ac is now the cumulative product of decays within the chunk
        if h_prev is not None:
            bc = bc + ac * h_prev.unsqueeze(1)
        outs.append(bc)
        h_prev = bc[:, -1]
    return torch.cat(outs, dim=1)


class Mamba(nn.Module):
    """Mamba-1 block, input/output (B, L, d_model). Same constructor args as mamba_ssm.Mamba."""

    def __init__(self, d_model: int, d_state: int = 16, d_conv: int = 4, expand: int = 2,
                 dt_rank: int | str = "auto", dt_min: float = 1e-3, dt_max: float = 0.1,
                 dt_init_floor: float = 1e-4, conv_bias: bool = True, bias: bool = False,
                 scan_chunk: int = 256):
        super().__init__()
        self.d_model, self.d_state, self.d_conv = d_model, d_state, d_conv
        self.d_inner = int(expand * d_model)
        self.dt_rank = math.ceil(d_model / 16) if dt_rank == "auto" else dt_rank
        self.scan_chunk = scan_chunk

        self.in_proj = nn.Linear(d_model, self.d_inner * 2, bias=bias)
        self.conv1d = nn.Conv1d(self.d_inner, self.d_inner, d_conv, groups=self.d_inner,
                                padding=d_conv - 1, bias=conv_bias)
        self.x_proj = nn.Linear(self.d_inner, self.dt_rank + 2 * d_state, bias=False)
        self.dt_proj = nn.Linear(self.dt_rank, self.d_inner, bias=True)

        # dt init as in the Mamba paper: bias = softplus^-1(dt), dt ~ logU[dt_min, dt_max]
        std = self.dt_rank ** -0.5
        nn.init.uniform_(self.dt_proj.weight, -std, std)
        dt = torch.exp(torch.rand(self.d_inner) * (math.log(dt_max) - math.log(dt_min))
                       + math.log(dt_min)).clamp(min=dt_init_floor)
        with torch.no_grad():
            self.dt_proj.bias.copy_(dt + torch.log(-torch.expm1(-dt)))

        A = torch.arange(1, d_state + 1, dtype=torch.float32).repeat(self.d_inner, 1)
        self.A_log = nn.Parameter(torch.log(A))
        self.D = nn.Parameter(torch.ones(self.d_inner))
        self.out_proj = nn.Linear(self.d_inner, d_model, bias=bias)

    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        _, L, _ = hidden_states.shape
        x, z = self.in_proj(hidden_states).chunk(2, dim=-1)              # (B, L, Di)
        x = self.conv1d(x.transpose(1, 2))[..., :L].transpose(1, 2)      # causal depthwise conv
        x = F.silu(x)

        dt, Bm, Cm = self.x_proj(x).split([self.dt_rank, self.d_state, self.d_state], dim=-1)
        delta = F.softplus(self.dt_proj(dt))                             # (B, L, Di)
        A = -torch.exp(self.A_log.float())                               # (Di, N)

        # scan in fp32 for stability even under autocast
        delta_f, x_f = delta.float(), x.float()
        dA = torch.exp(delta_f.unsqueeze(-1) * A)                        # (B, L, Di, N)
        dBx = delta_f.unsqueeze(-1) * Bm.float().unsqueeze(2) * x_f.unsqueeze(-1)
        h = selective_scan(dA, dBx, self.scan_chunk)
        y = (h * Cm.float().unsqueeze(2)).sum(-1) + x_f * self.D.float()
        y = y.to(hidden_states.dtype) * F.silu(z)
        return self.out_proj(y)


MAMBA_BACKEND = "mamba_ssm (CUDA kernels)" if _FastMamba is not None else "pure PyTorch"


def make_mamba(d_model: int, d_state: int = 16, d_conv: int = 4, expand: int = 2,
               prefer_fast: bool = True) -> nn.Module:
    """Fast CUDA Mamba if installed and a GPU exists, else the portable implementation."""
    if prefer_fast and _FastMamba is not None and torch.cuda.is_available():
        return _FastMamba(d_model=d_model, d_state=d_state, d_conv=d_conv, expand=expand)
    return Mamba(d_model=d_model, d_state=d_state, d_conv=d_conv, expand=expand)
