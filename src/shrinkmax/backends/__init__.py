"""Backend implementations for Shrinkmax."""
from __future__ import annotations

from . import cpu
from .kernel import compute_dtype, flattop_kernel, flattop_kernel_and_grad
from .reference import contraction_jacobian_reference, contraction_reference
from .scan import contraction_scan
from .tsallis import tsallis_backward_2d, tsallis_forward

__all__ = [
    "cpu",
    "compute_dtype",
    "flattop_kernel",
    "flattop_kernel_and_grad",
    "contraction_reference",
    "contraction_scan",
    "contraction_jacobian_reference",
    "tsallis_forward",
    "tsallis_backward_2d",
]
