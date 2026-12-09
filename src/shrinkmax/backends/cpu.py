"""CPU / PyTorch reference and O(N log N) scan backend for Shrinkmax."""
from __future__ import annotations

from .kernel import compute_dtype, flattop_kernel, flattop_kernel_and_grad
from .reference import contraction_jacobian_reference, contraction_reference
from .scan import contraction_scan
from .tsallis import tsallis_backward_2d, tsallis_forward

__all__ = [
    "compute_dtype",
    "flattop_kernel",
    "flattop_kernel_and_grad",
    "contraction_reference",
    "contraction_scan",
    "contraction_jacobian_reference",
    "tsallis_forward",
    "tsallis_backward_2d",
]
