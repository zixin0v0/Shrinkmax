"""Autograd, gradcheck, gradgradcheck, and module parameter gradient tests for Shrinkmax."""
from __future__ import annotations

import pytest
import torch
from torch.autograd import gradcheck, gradgradcheck

from shrinkmax import Shrinkmax, ShrinkmaxMultiheadAttention, shrinkmax
from shrinkmax.backends.cpu import contraction_jacobian_reference, contraction_scan


@pytest.mark.parametrize("alpha", [0.5, 0.8, 1.0, 1.5, 2.0, 2.5])
@pytest.mark.parametrize("beta", [0.0, 0.5, 1.0])
@pytest.mark.parametrize("method", ["reference", "scan"])
def test_gradcheck_scores(alpha: float, beta: float, method: str) -> None:
    if beta + alpha - 1.0 < 0.0:
        pytest.skip("inadmissible eta < 0")
    torch.manual_seed(42 + int(alpha * 10))
    s = torch.randn(2, 6, dtype=torch.float64, requires_grad=True)
    assert gradcheck(
        lambda x: shrinkmax(x, beta=beta, alpha=alpha, h=1.0, method=method, n_iter=120),
        (s,),
        eps=1e-6,
        atol=1e-4,
        rtol=1e-3,
    )


@pytest.mark.parametrize("alpha_val", [0.6, 1.0, 1.5, 2.0])
def test_gradcheck_learnable_beta_and_alpha(alpha_val: float) -> None:
    torch.manual_seed(7)
    s = torch.randn(2, 6, dtype=torch.float64, requires_grad=True)
    beta = torch.tensor(0.6, dtype=torch.float64, requires_grad=True)
    alpha = torch.tensor(alpha_val, dtype=torch.float64, requires_grad=True)
    assert gradcheck(
        lambda x, b, a: shrinkmax(x, beta=b, alpha=a, h=1.0, method="scan", n_iter=120),
        (s, beta, alpha),
        eps=1e-6,
        atol=1e-4,
        rtol=1e-3,
    )


def test_gradcheck_near_alpha_one_smooth_limit() -> None:
    torch.manual_seed(8)
    s = torch.randn(2, 6, dtype=torch.float64, requires_grad=True)
    alpha = torch.tensor(1.0002, dtype=torch.float64, requires_grad=True)
    beta = torch.tensor(0.5, dtype=torch.float64, requires_grad=True)
    assert gradcheck(
        lambda x, b, a: shrinkmax(x, beta=b, alpha=a, h=1.0, method="scan", n_iter=120),
        (s, beta, alpha),
        eps=1e-6,
        atol=1e-4,
        rtol=1e-3,
    )


def test_gradgradcheck_shrinkmax() -> None:
    torch.manual_seed(9)
    s = torch.randn(2, 5, dtype=torch.float64, requires_grad=True)
    assert gradgradcheck(
        lambda x: shrinkmax(x, beta=0.7, alpha=1.0, h=1.0, method="scan"),
        (s,),
        eps=1e-6,
        atol=1e-3,
        rtol=1e-2,
    )


def test_scan_vjp_matches_analytical_jacobian() -> None:
    torch.manual_seed(11)
    s = torch.randn(3, 14, dtype=torch.float64, requires_grad=True)
    JT = contraction_jacobian_reference(s.detach(), eta=1.8, h=1.1)
    v = torch.randn_like(s)
    y_scan, _, _ = contraction_scan(s, eta=1.8, h=1.1)
    g_scan = torch.autograd.grad((y_scan * v).sum(), s)[0]
    g_exact = torch.einsum("bij,bi->bj", JT, v)
    assert torch.allclose(g_scan, g_exact, atol=1e-12, rtol=1e-12)


def test_shrinkmax_module_and_mha() -> None:
    torch.manual_seed(12)
    mod = Shrinkmax(beta=0.5, alpha=2.0, h=1.0, learnable=True, num_heads=4)
    scores = torch.randn(2, 4, 10, 10)
    out = mod(scores, is_causal=True)
    loss = (out * scores).sum()
    loss.backward()
    assert mod.raw_eta.grad is not None and torch.isfinite(mod.raw_eta.grad).all()
    assert mod.raw_alpha.grad is not None and torch.isfinite(mod.raw_alpha.grad).all()

    mha = ShrinkmaxMultiheadAttention(embed_dim=32, num_heads=4, beta=0.5, alpha=2.0, learnable_norm=True, per_head_norm=True)
    x = torch.randn(2, 12, 32, requires_grad=True)
    y, sc, attn = mha(x, is_causal=True, return_scores=True)
    assert y.shape == (2, 12, 32)
    assert sc.shape == (2, 4, 12, 12)
    assert torch.allclose(attn.sum(dim=-1), torch.ones(2, 4, 12), atol=1e-5)
    y.pow(2).sum().backward()
    assert x.grad is not None and torch.isfinite(x.grad).all()
