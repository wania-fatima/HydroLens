"""Mamba-2 layer with the chunked SSD scan, in pure PyTorch.

Why this exists (A2): the Mamba-1 layer in mamba.py needs a scan over (B, L, d_inner, d_state) tensors,
because every channel has its own decay per state. On the T4 the planned SS2D blocks took 370 ms with it,
24x the whole 15.4 ms budget of PER-3 (progress.md, 2026-12-03).

Mamba-2 (Dao & Gu, 2024, "Transformers are SSMs") gives each head ONE scalar decay per step. Then the scan
inside a chunk of Q steps is a masked matrix product (like attention with a decay mask), and only one small
state per chunk is carried between chunks. Everything becomes matmuls, which GPUs and CPUs are fast at,
and no (L, d_inner, d_state) tensor is ever built. This is the "SSD" algorithm; `ssd_scan` below follows the
minimal reference in the Mamba-2 paper (Listing 1) and is checked against a step-by-step loop in the tests.

Parameter names match `mamba_ssm.Mamba2` (in_proj, conv1d, dt_bias, A_log, D, norm.weight, out_proj),
so weights can move between this module and the CUDA one.
"""
from __future__ import annotations

import math

import torch
import torch.nn as nn
import torch.nn.functional as F

try:  # optional CUDA kernels (Linux + matching CUDA build only)
    from mamba_ssm import Mamba2 as _FastMamba2
except Exception:  # noqa: BLE001
    _FastMamba2 = None


def segsum(x: torch.Tensor) -> torch.Tensor:
    """out[..., i, j] = x[..., j+1] + ... + x[..., i] for j <= i, -inf above the diagonal.

    exp(segsum(log_a)) is the decay from step j to step i. Built from masked cumsums, not
    differences of one cumsum, so it stays exact when the sums get large.
    """
    T = x.size(-1)
    x = x.unsqueeze(-1).expand(*x.shape, T)                                   # [..., i, j] = x[i]
    below = torch.tril(torch.ones(T, T, dtype=torch.bool, device=x.device), -1)
    x = x.masked_fill(~below, 0).cumsum(-2)
    return x.masked_fill(~torch.tril(torch.ones_like(below), 0), float("-inf"))


def ssd_scan(x: torch.Tensor, log_a: torch.Tensor, b: torch.Tensor, c: torch.Tensor,
             chunk: int = 64) -> torch.Tensor:
    """y_t = c_t . h_t with h_t = exp(log_a_t) * h_{t-1} + b_t x_t^T  (h_{-1} = 0), per head.

    x: (B, L, H, P) inputs (already times dt), log_a: (B, L, H) log decays (<= 0),
    b, c: (B, L, N), shared by all heads (Mamba-2 with ngroups = 1, so C B^T is computed once).
    Returns y: (B, L, H, P). Computed in chunks of `chunk` steps.
    """
    Bsz, L, H, P = x.shape
    pad = (-L) % chunk
    if pad:  # zero input and zero log-decay at the end change nothing before it
        x = F.pad(x, (0, 0, 0, 0, 0, pad))
        b, c, log_a = (F.pad(t, (0, 0, 0, pad)) for t in (b, c, log_a))
    n = x.shape[1] // chunk
    x = x.reshape(Bsz, n, chunk, H, P)                                       # (B, n, Q, H, P)
    b, c = b.reshape(Bsz, n, chunk, -1), c.reshape(Bsz, n, chunk, -1)        # (B, n, Q, N)
    a_cum = log_a.reshape(Bsz, n, chunk, H).permute(0, 3, 1, 2).cumsum(-1)   # (B, H, n, Q)

    # 1. inside each chunk: y = (C B^T * decay mask) X, like masked attention
    decay = torch.exp(segsum_from_cumsum(a_cum))                             # (B, H, n, Q, Q)
    scores = torch.einsum("bcln,bcsn->bcls", c, b).unsqueeze(1) * decay      # (B, H, n, Q, Q)
    y = torch.einsum("bhcls,bcshp->bclhp", scores, x)

    # 2. the state each chunk leaves behind, from its own inputs only
    to_end = torch.exp(a_cum[..., -1:] - a_cum).permute(0, 2, 3, 1)          # (B, n, Q, H)
    states = torch.einsum("bcln,bclhp->bchpn", b, x * to_end.unsqueeze(-1))  # (B, n, H, P, N)

    # 3. pass states from chunk to chunk (n is small: L / chunk)
    states = torch.cat([torch.zeros_like(states[:, :1]), states], 1)
    chunk_decay = torch.exp(segsum(F.pad(a_cum[..., -1], (1, 0))))          # (B, H, n+1, n+1)
    states = torch.einsum("bhzc,bchpn->bzhpn", chunk_decay, states)[:, :-1]  # state entering each chunk

    # 4. what the incoming state adds to every step of the chunk
    y_in = torch.einsum("bcln,bchpn->bclhp", c, states)
    y = y + y_in * torch.exp(a_cum).permute(0, 2, 3, 1).unsqueeze(-1)
    return y.reshape(Bsz, n * chunk, H, P)[:, :L]


def segsum_from_cumsum(a_cum: torch.Tensor) -> torch.Tensor:
    """Like segsum(a) inside one chunk, from its cumsum: a_cum[i] - a_cum[j] for j <= i, else -inf.

    Cheaper than segsum (no T x T cumsum). Safe here because a chunk is short (64 steps) and the
    decays are small, so the difference of two cumsums loses no precision in fp32.
    """
    T = a_cum.size(-1)
    diff = a_cum.unsqueeze(-1) - a_cum.unsqueeze(-2)
    mask = torch.tril(torch.ones(T, T, dtype=torch.bool, device=a_cum.device))
    return diff.masked_fill(~mask, float("-inf"))


class RMSNormGated(nn.Module):
    """RMSNorm(x * silu(z)) * weight, as in mamba_ssm.Mamba2 (norm_before_gate=False)."""

    def __init__(self, d: int, eps: float = 1e-5):
        super().__init__()
        self.eps, self.weight = eps, nn.Parameter(torch.ones(d))

    def forward(self, x: torch.Tensor, z: torch.Tensor) -> torch.Tensor:
        x = (x * F.silu(z)).float()
        return (x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + self.eps)).type_as(z) * self.weight


class Mamba2(nn.Module):
    """Mamba-2 block, input/output (B, L, d_model). Same constructor args as mamba_ssm.Mamba2 (ngroups=1)."""

    def __init__(self, d_model: int, d_state: int = 64, d_conv: int = 4, expand: int = 2,
                 headdim: int = 64, chunk_size: int = 64, dt_min: float = 1e-3, dt_max: float = 0.1,
                 dt_init_floor: float = 1e-4, A_init_range: tuple[float, float] = (1, 16),
                 conv_bias: bool = True, bias: bool = False):
        super().__init__()
        self.d_model, self.d_state, self.chunk_size = d_model, d_state, chunk_size
        self.d_inner = int(expand * d_model)
        if self.d_inner % headdim:
            raise ValueError(f"expand * d_model = {self.d_inner} must be a multiple of headdim = {headdim}")
        self.headdim, self.nheads = headdim, self.d_inner // headdim
        conv_dim = self.d_inner + 2 * d_state                       # x, B, C go through the conv

        self.in_proj = nn.Linear(d_model, 2 * self.d_inner + 2 * d_state + self.nheads, bias=bias)
        self.conv1d = nn.Conv1d(conv_dim, conv_dim, d_conv, groups=conv_dim, padding=d_conv - 1, bias=conv_bias)

        dt = torch.exp(torch.rand(self.nheads) * (math.log(dt_max) - math.log(dt_min)) + math.log(dt_min))
        dt = dt.clamp(min=dt_init_floor)
        self.dt_bias = nn.Parameter(dt + torch.log(-torch.expm1(-dt)))  # softplus^-1(dt)
        self.A_log = nn.Parameter(torch.log(torch.empty(self.nheads).uniform_(*A_init_range)))
        self.D = nn.Parameter(torch.ones(self.nheads))
        self.norm = RMSNormGated(self.d_inner)
        self.out_proj = nn.Linear(self.d_inner, d_model, bias=bias)

    def forward(self, u: torch.Tensor) -> torch.Tensor:
        return self.out_proj(self._mix(self.in_proj(u)))

    ORDERS = ("row", "col", "row_rev", "col_rev")

    def forward_cross(self, u: torch.Tensor, h: int, w: int, orders=ORDERS) -> torch.Tensor:
        """SS2D cross-scan of a (B, h*w, d_model) row-major map: several scan orders, one result.

        orders: any of "row", "col" (column-major), "row_rev", "col_rev". The default is VMamba's four;
        ("row", "row_rev") or ("col", "col_rev") halve the scan work and still see the whole map (a row-major
        sequence runs through every row, so forward + reversed reaches every token).
        in_proj and out_proj act on each token alone, so they run ONCE on the map (not once per order);
        only the conv + scan + gated norm see the orders. Equals summing forward() over the reordered
        sequences, because out_proj is linear without bias (checked in the tests).
        """
        Bsz, L, _ = u.shape
        proj = self.in_proj(u)

        def to_cols(t):   # row-major -> column-major order
            return t.reshape(Bsz, h, w, -1).transpose(1, 2).reshape(Bsz, L, -1)

        def from_cols(t):  # column-major -> row-major order
            return t.reshape(Bsz, w, h, -1).transpose(1, 2).reshape(Bsz, L, -1)

        cols = to_cols(proj) if any(o.startswith("col") for o in orders) else None
        seq = {"row": lambda: proj, "col": lambda: cols, "row_rev": lambda: proj.flip(1), "col_rev": lambda: cols.flip(1)}
        ys = self._mix(torch.cat([seq[o]() for o in orders], 0)).chunk(len(orders), 0)
        row_sum = col_sum = None
        for o, y in zip(orders, ys):
            y = y.flip(1) if o.endswith("_rev") else y
            if o.startswith("row"):
                row_sum = y if row_sum is None else row_sum + y
            else:
                col_sum = y if col_sum is None else col_sum + y
        out = row_sum if col_sum is None else from_cols(col_sum) if row_sum is None else row_sum + from_cols(col_sum)
        return self.out_proj(out)

    def _mix(self, proj: torch.Tensor) -> torch.Tensor:
        """Everything between in_proj and out_proj: causal conv, SSD scan, gated RMSNorm."""
        Bsz, L, _ = proj.shape
        z, xbc, dt = proj.split([self.d_inner, self.d_inner + 2 * self.d_state, self.nheads], -1)
        xbc = F.silu(self.conv1d(xbc.transpose(1, 2))[..., :L].transpose(1, 2))   # causal depthwise conv
        x, b, c = xbc.split([self.d_inner, self.d_state, self.d_state], -1)

        # the scan runs in fp32 (exp of sums of decays), the projections stay in the autocast dtype
        # clamp: an fp16 overflow in in_proj gives dt = inf, then log_a = -inf and the scan's differences of decays
        # become -inf - (-inf) = NaN; softplus(20) ~ 20 is already a far longer step than training ever uses
        dt = F.softplus((dt.float() + self.dt_bias.float()).clamp(-20.0, 20.0))    # (B, L, H)
        log_a = -torch.exp(self.A_log.float()) * dt
        xh = x.float().reshape(Bsz, L, self.nheads, self.headdim)
        y = ssd_scan(xh * dt.unsqueeze(-1), log_a, b.float(), c.float(), self.chunk_size)
        y = y + xh * self.D.float()[:, None]
        return self.norm(y.reshape(Bsz, L, self.d_inner).to(proj.dtype), z)


MAMBA2_BACKEND = "mamba_ssm Mamba2 (CUDA kernels)" if _FastMamba2 is not None else "pure PyTorch SSD"


def make_mamba2(d_model: int, d_state: int = 64, d_conv: int = 4, expand: int = 2, headdim: int = 64,
                prefer_fast: bool = True) -> nn.Module:
    """CUDA Mamba-2 if installed and a GPU exists, else the portable SSD implementation above."""
    if prefer_fast and _FastMamba2 is not None and torch.cuda.is_available():
        return _FastMamba2(d_model=d_model, d_state=d_state, d_conv=d_conv, expand=expand, headdim=headdim)
    return Mamba2(d_model=d_model, d_state=d_state, d_conv=d_conv, expand=expand, headdim=headdim)
