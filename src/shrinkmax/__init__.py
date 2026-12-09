"""Shrinkmax: attention normalization breaking the Plateau-Tail Coupling."""
from __future__ import annotations

__version__ = "0.1.0"

from ._module import Shrinkmax, ShrinkmaxModule, ShrinkmaxMultiheadAttention
from ._ops import get_backend_info, shrinkmax, tsallis_normalize
from .helpers import AdmissibleShrinkmaxMap, ExpMap, HillMap, TanhMap

__all__ = [
    "__version__",
    "shrinkmax",
    "tsallis_normalize",
    "get_backend_info",
    "Shrinkmax",
    "ShrinkmaxModule",
    "ShrinkmaxMultiheadAttention",
    "AdmissibleShrinkmaxMap",
    "HillMap",
    "TanhMap",
    "ExpMap",
]
