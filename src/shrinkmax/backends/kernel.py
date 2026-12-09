"""Flat-top compactly supported C^1 log-concave kernel and dtype helpers."""
from __future__ import annotations

import torch
from torch import Tensor

_LOW_PRECISION_DTYPES = {torch.float16, torch.bfloat16}


def compute_dtype(dtype: torch.dtype) -> torch.dtype:
    """Promote fp16/bf16 math to fp32; preserve fp32/fp64 for determinism."""
    return torch.float32 if dtype in _LOW_PRECISION_DTYPES else dtype


def flattop_kernel(u: Tensor) -> Tensor:
    """
    Evaluate the C^1 compactly supported flat-top log-concave kernel:
        K(u) = (1 - 4 (|u| - 1/2)_+^2)_+^2
             = 1,                      |u| <= 1/2
             = 16 u^2 (1 - |u|)^2,     1/2 < |u| < 1
             = 0,                      |u| >= 1.
    """
    au = u.abs()
    t = torch.clamp(au - 0.5, min=0.0, max=0.5)
    inner = torch.clamp(1.0 - 4.0 * t * t, min=0.0)
    return inner * inner


def flattop_kernel_and_grad(u: Tensor) -> tuple[Tensor, Tensor]:
    """
    Evaluate K(u) and its derivative K'(u) simultaneously.

    For 1/2 < |u| < 1:
        K'(u) = sign(u) * 32 * |u| * (1 - |u|) * (1 - 2*|u|).
    Zero elsewhere.
    """
    au = u.abs()
    wing = (au > 0.5) & (au < 1.0)
    k_val = flattop_kernel(u)
    au_w = torch.where(wing, au, torch.zeros_like(au))
    k_grad = torch.where(
        wing,
        torch.sign(u) * 32.0 * au_w * (1.0 - au_w) * (1.0 - 2.0 * au_w),
        torch.zeros_like(u),
    )
    return k_val, k_grad


__all__ = ["compute_dtype", "flattop_kernel", "flattop_kernel_and_grad"]
