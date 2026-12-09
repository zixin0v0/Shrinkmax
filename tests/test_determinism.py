"""Bitwise determinism regression tests across CPU and CUDA Triton paths."""
from __future__ import annotations

import pytest
import torch

from shrinkmax import get_backend_info, shrinkmax, tsallis_normalize


cuda_only = pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")


def test_cpu_scan_determinism() -> None:
    torch.manual_seed(0)
    s = torch.randn(4, 128, requires_grad=True)
    g = torch.randn_like(s)

    y1 = shrinkmax(s, beta=0.5, alpha=1.5, h=1.0, method="scan")
    g1 = torch.autograd.grad(y1, s, g)[0]

    y2 = shrinkmax(s, beta=0.5, alpha=1.5, h=1.0, method="scan")
    g2 = torch.autograd.grad(y2, s, g)[0]

    assert torch.equal(y1, y2)
    assert torch.equal(g1, g2)


@cuda_only
@pytest.mark.parametrize("N", [64, 256])
def test_cuda_triton_determinism(N: int) -> None:
    if not get_backend_info()["triton_available"]:
        pytest.skip("requires Triton")
    torch.manual_seed(1)
    s = torch.randn(8, N, N, device="cuda", requires_grad=True)
    g = torch.randn_like(s)

    y1 = shrinkmax(s, beta=0.5, alpha=2.0, h=1.0, is_causal=True, method="triton")
    g1 = torch.autograd.grad(y1, s, g)[0]

    y2 = shrinkmax(s, beta=0.5, alpha=2.0, h=1.0, is_causal=True, method="triton")
    g2 = torch.autograd.grad(y2, s, g)[0]

    assert torch.equal(y1, y2)
    assert torch.equal(g1, g2)

    t1 = tsallis_normalize(s, alpha=0.5, is_causal=True)
    t2 = tsallis_normalize(s, alpha=0.5, is_causal=True)
    assert torch.equal(t1, t2)
