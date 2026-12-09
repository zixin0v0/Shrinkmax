"""CUDA backend selector for Shrinkmax (Triton kernels with clean PyTorch fallback)."""
from __future__ import annotations

import os

import torch

_DEFAULT_IMPL = "triton" if torch.version.hip is None else "pytorch"
_IMPL_NAME = os.environ.get("SHRINKMAX_CUDA_IMPL", _DEFAULT_IMPL).lower()

_TRITON_AVAILABLE = False
if _IMPL_NAME == "triton":
    try:
        from .triton_impl import (
            DEFAULT_CUDA_N_ITER,
            FUSED_BWD_MAX_N,
            FUSED_FWD_MAX_N,
            MAX_TSALLIS_BLOCK_SIZE,
            resolve_alpha_mode,
            shrinkmax_fused_backward_triton,
            shrinkmax_fused_forward_triton,
            shrinkmax_scan_backward_triton,
            shrinkmax_scan_forward_triton,
            tsallis_backward_triton,
            tsallis_forward_triton,
        )

        _TRITON_AVAILABLE = True
    except ImportError:
        _IMPL_NAME = "pytorch"


def get_cuda_backend_name() -> str:
    """Return the active CUDA implementation name ('triton' or 'pytorch')."""
    return "triton" if _TRITON_AVAILABLE else "pytorch"


def is_triton_available() -> bool:
    return _TRITON_AVAILABLE


__all__ = [
    "get_cuda_backend_name",
    "is_triton_available",
]
if _TRITON_AVAILABLE:
    __all__ += [
        "DEFAULT_CUDA_N_ITER",
        "FUSED_BWD_MAX_N",
        "FUSED_FWD_MAX_N",
        "MAX_TSALLIS_BLOCK_SIZE",
        "resolve_alpha_mode",
        "shrinkmax_fused_backward_triton",
        "shrinkmax_fused_forward_triton",
        "shrinkmax_scan_backward_triton",
        "shrinkmax_scan_forward_triton",
        "tsallis_backward_triton",
        "tsallis_forward_triton",
    ]
