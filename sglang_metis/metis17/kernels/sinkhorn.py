# SPDX-License-Identifier: Apache-2.0
"""The mHC's Sinkhorn balancing in one kernel.

Per token, ``iterations`` sweeps over an n x n log-matrix, each normalizing its rows and then its
columns in log space, and the exponential at the end. Each normalization is the logsumexp PyTorch
computes (the maximum plus the log of the summed exponentials of the differences), in FP32. The
matrix stays in registers for the whole loop, so a call is one launch instead of about fourteen
per sweep; at two calls per layer per pass that is most of the kernels a decode step ran.
"""

from __future__ import annotations

import torch
import triton
import triton.language as tl

try:  # accurate exp and log, as PyTorch's CUDA kernels use
    from triton.language.extra import libdevice

    _exp, _log = libdevice.exp, libdevice.log
except ImportError:  # pragma: no cover
    _exp, _log = tl.exp, tl.log

_BLOCK_T = 64


@triton.jit
def _sinkhorn_kernel(X, Out, T, ITERS: tl.constexpr, N: tl.constexpr, BLOCK_T: tl.constexpr):
    t = tl.program_id(0) * BLOCK_T + tl.arange(0, BLOCK_T)
    i = tl.arange(0, N)
    offs = t[:, None, None] * (N * N) + i[None, :, None] * N + i[None, None, :]
    live = (t < T)[:, None, None]
    x = tl.load(X + offs, mask=live, other=0.0)
    for _ in tl.static_range(ITERS):
        m = tl.max(x, axis=2)  # rows: x[t, i, :]
        x = x - (m + _log(tl.sum(_exp(x - m[:, :, None]), axis=2)))[:, :, None]
        m = tl.max(x, axis=1)  # columns: x[t, :, j]
        x = x - (m + _log(tl.sum(_exp(x - m[:, None, :]), axis=1)))[:, None, :]
    tl.store(Out + offs, _exp(x), mask=live)


def fused_sinkhorn(log_m: torch.Tensor, iterations: int) -> torch.Tensor:
    """exp of ``log_m`` [T, n, n] (FP32, CUDA, n a power of two) after ``iterations`` row-then-column
    log-normalizations."""
    T, n, _ = log_m.shape
    x = log_m.contiguous()
    out = torch.empty_like(x)
    if T:
        grid = (triton.cdiv(T, _BLOCK_T),)
        _sinkhorn_kernel[grid](x, out, T, ITERS=iterations, N=n, BLOCK_T=_BLOCK_T)
    return out
