"""CUDA AMP float16 and bfloat16 autocast compatibility tests."""
from __future__ import annotations

import pytest
import torch

from shrinkmax import shrinkmax


cuda_only = pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")


@cuda_only
@pytest.mark.parametrize("amp_dtype", [torch.float16, torch.bfloat16])
@pytest.mark.parametrize("alpha", [0.8, 1.0, 1.5, 2.0])
@pytest.mark.parametrize("method", ["triton", "scan"])
def test_cuda_amp_parity(amp_dtype: torch.dtype, alpha: float, method: str) -> None:
    torch.manual_seed(13)
    s_fp32 = torch.randn(4, 4, 32, 80, device="cuda", requires_grad=True)
    p_ref = shrinkmax(s_fp32, beta=0.6, alpha=alpha, h=1.0, method="reference")
    g_ref = torch.autograd.grad(p_ref.sum(), s_fp32)[0]

    s_amp = s_fp32.detach().clone().requires_grad_(True)
    with torch.autocast(device_type="cuda", dtype=amp_dtype):
        p_amp = shrinkmax(s_amp, beta=0.6, alpha=alpha, h=1.0, method=method)
    assert p_amp.dtype == amp_dtype
    g_amp = torch.autograd.grad(p_amp.sum(), s_amp)[0]

    atol_y = 2e-3 if amp_dtype == torch.float16 else 1e-2
    atol_g = 2e-2 if amp_dtype == torch.float16 else 5e-2
    assert (p_ref - p_amp.float()).abs().max().item() < atol_y
    assert (g_ref - g_amp.float()).abs().max().item() < atol_g
