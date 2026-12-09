"""Comprehensive CUDA Triton parity and edge-case tests vs PyTorch reference/scan."""
from __future__ import annotations

import pytest
import torch

from shrinkmax import get_backend_info, shrinkmax, tsallis_normalize


cuda_triton_only = pytest.mark.skipif(
    not (torch.cuda.is_available() and get_backend_info()["triton_available"]),
    reason="requires CUDA + Triton",
)


@cuda_triton_only
@pytest.mark.parametrize("N", [4, 16, 63, 64, 96, 128, 192, 255, 256, 512, 1024, 2048, 4096])
@pytest.mark.parametrize("alpha", [0.5, 1.0, 1.5, 2.0, 2.5])
def test_triton_forward_and_backward_parity_across_lengths(N: int, alpha: float) -> None:
    torch.manual_seed(100 + N + int(alpha * 10))
    B = 4 if N <= 512 else 2
    s_tri = (torch.randn(B, N, device="cuda", dtype=torch.float32) * 1.5).requires_grad_(True)
    s_ref = s_tri.detach().clone().requires_grad_(True)

    b_tri = torch.tensor(0.5, device="cuda", requires_grad=True)
    b_ref = torch.tensor(0.5, device="cuda", requires_grad=True)
    a_tri = torch.tensor(alpha, device="cuda", requires_grad=True)
    a_ref = torch.tensor(alpha, device="cuda", requires_grad=True)

    y_tri = shrinkmax(s_tri, beta=b_tri, alpha=a_tri, h=0.8, method="triton")
    y_ref = shrinkmax(s_ref, beta=b_ref, alpha=a_ref, h=0.8, method="scan")

    g = torch.randn_like(y_tri)
    y_tri.backward(g)
    y_ref.backward(g)

    assert (y_tri - y_ref).abs().max().item() < 5e-5
    assert (s_tri.grad - s_ref.grad).abs().max().item() < 1e-4
    assert (b_tri.grad - b_ref.grad).abs().max().item() < 1e-4
    assert (a_tri.grad - a_ref.grad).abs().max().item() < 2e-4


@cuda_triton_only
@pytest.mark.parametrize("N", [64, 192, 512])
@pytest.mark.parametrize("alpha", [0.6, 1.0, 1.5, 2.0])
def test_triton_causal_and_masks_and_all_masked(N: int, alpha: float) -> None:
    torch.manual_seed(202 + N)
    scores = torch.randn(2, 2, N, N, device="cuda", dtype=torch.float32)
    mask = torch.ones(2, 1, N, N, dtype=torch.bool, device="cuda")
    mask[0, 0, :, -3:] = False
    mask[1, 0, 0, :] = False  # all-masked row

    # 1. Causal + boolean mask (tests both fused N<=128 and tiled N>128)
    s1 = scores.clone().requires_grad_(True)
    s2 = scores.clone().requires_grad_(True)
    y1 = shrinkmax(s1, beta=0.6, alpha=alpha, h=1.0, mask=mask, is_causal=True, method="triton")
    y2 = shrinkmax(s2, beta=0.6, alpha=alpha, h=1.0, mask=mask, is_causal=True, method="scan")
    g = torch.randn_like(y1)
    y1.backward(g)
    y2.backward(g)

    assert (y1 - y2).abs().max().item() < 5e-5
    assert (s1.grad - s2.grad).abs().max().item() < 1e-4
    assert torch.all(y1[1, :, 0, :] == 0.0)
    upper = torch.triu(torch.ones(N, N, dtype=torch.bool, device="cuda"), diagonal=1)
    assert torch.all(y1[:, :, upper] == 0.0)

    # 2. Additive -inf mask without explicit mask arg
    scores_inf = torch.where(mask, scores, torch.full_like(scores, float("-inf")))
    s3 = scores_inf.clone().requires_grad_(True)
    s4 = scores_inf.clone().requires_grad_(True)
    y3 = shrinkmax(s3, beta=0.6, alpha=alpha, h=1.0, is_causal=False, method="triton")
    y4 = shrinkmax(s4, beta=0.6, alpha=alpha, h=1.0, is_causal=False, method="scan")
    y3.backward(g)
    y4.backward(g)
    assert (y3 - y4).abs().max().item() < 5e-5
    assert (s3.grad - s4.grad).abs().max().item() < 1e-4


@cuda_triton_only
def test_triton_per_head_learnable_compensated_and_eta_zero() -> None:
    torch.manual_seed(303)
    s = torch.randn(2, 4, 96, 96, device="cuda", requires_grad=True)
    s_ref = s.detach().clone().requires_grad_(True)

    beta = torch.tensor([[[[0.2]], [[0.5]], [[0.8]], [[1.0]]]], device="cuda", requires_grad=True)
    beta_ref = beta.detach().clone().requires_grad_(True)
    alpha = torch.tensor([[[[0.7]], [[1.0]], [[1.5]], [[2.0]]]], device="cuda", requires_grad=True)
    alpha_ref = alpha.detach().clone().requires_grad_(True)

    for comp in [True, False]:
        y_t = shrinkmax(s, beta=beta, alpha=alpha, h=0.75, compensated=comp, method="triton")
        y_r = shrinkmax(s_ref, beta=beta_ref, alpha=alpha_ref, h=0.75, compensated=comp, method="scan")
        g = torch.randn_like(y_t)
        s.grad = s_ref.grad = beta.grad = beta_ref.grad = alpha.grad = alpha_ref.grad = None
        y_t.backward(g)
        y_r.backward(g)
        assert (y_t - y_r).abs().max().item() < 5e-5
        assert (s.grad - s_ref.grad).abs().max().item() < 2e-4
        assert (beta.grad - beta_ref.grad).abs().max().item() < 1e-3
        assert (alpha.grad - alpha_ref.grad).abs().max().item() < 1e-3

    # Classical eta == 0 shortcut + extreme logit shift + non-last dim
    s_ext = torch.randn(3, 64, 5, device="cuda") + 1e4
    y_e0 = shrinkmax(s_ext, beta=-0.5, alpha=1.5, h=1.0, dim=1, method="triton")
    y_ts = tsallis_normalize(s_ext, alpha=1.5, dim=1)
    assert (y_e0 - y_ts).abs().max().item() < 1e-5


@cuda_triton_only
@pytest.mark.parametrize("N", [16, 64, 128, 192, 512, 2048, 4096])
@pytest.mark.parametrize("alpha", [0.3, 0.5, 1.0, 1.5, 2.0, 2.5])
def test_triton_float_alpha_modes_and_parity(N: int, alpha: float) -> None:
    """Exercise compile-time ALPHA_MODE=1..5 paths (Python float alpha)."""
    torch.manual_seed(500 + N + int(alpha * 10))
    B = 4 if N <= 512 else 2
    s_tri = (torch.randn(B, N, device="cuda", dtype=torch.float32) * 1.5).requires_grad_(True)
    s_ref = s_tri.detach().clone().requires_grad_(True)

    y_tri = shrinkmax(s_tri, beta=0.8, alpha=alpha, h=0.75, method="triton")
    y_ref = shrinkmax(s_ref, beta=0.8, alpha=alpha, h=0.75, method="scan")
    g = torch.randn_like(y_tri)
    y_tri.backward(g)
    y_ref.backward(g)

    assert (y_tri - y_ref).abs().max().item() < 2e-5
    assert (s_tri.grad - s_ref.grad).abs().max().item() < 1e-4


@cuda_triton_only
@pytest.mark.parametrize("alpha", [0.5, 1.0, 1.5, 2.0])
def test_triton_long_sequence_8192_and_giant_plateau(alpha: float) -> None:
    torch.manual_seed(606 + int(alpha * 10))
    # 1. N = 8192 (exceeds MAX_TSALLIS_BLOCK_SIZE=4096 -> Stage 1 Triton scan + Stage 2 reuse)
    s_long = (torch.randn(2, 8192, device="cuda", dtype=torch.float32) * 1.2).requires_grad_(True)
    s_long_ref = s_long.detach().clone().requires_grad_(True)
    y_l = shrinkmax(s_long, beta=0.5, alpha=alpha, h=1.0, method="triton")
    y_l_ref = shrinkmax(s_long_ref, beta=0.5, alpha=alpha, h=1.0, method="scan")
    g_l = torch.randn_like(y_l)
    y_l.backward(g_l)
    y_l_ref.backward(g_l)
    assert (y_l - y_l_ref).abs().max().item() < 2e-5
    assert (s_long.grad - s_long_ref.grad).abs().max().item() < 1e-4

    # 2. Giant plateau (N=1024 inside [-0.1, 0.1], h=1.0 -> zero catastrophic cancellation)
    s_plat = ((torch.rand(4, 1024, device="cuda", dtype=torch.float32) - 0.5) * 0.2).requires_grad_(True)
    s_plat_ref = s_plat.detach().clone().requires_grad_(True)
    y_p = shrinkmax(s_plat, beta=0.75, alpha=alpha, h=1.0, method="triton")
    y_p_ref = shrinkmax(s_plat_ref, beta=0.75, alpha=alpha, h=1.0, method="scan")
    g_p = torch.randn_like(y_p)
    y_p.backward(g_p)
    y_p_ref.backward(g_p)
    assert (y_p - y_p_ref).abs().max().item() < 1e-5
    assert (s_plat.grad - s_plat_ref.grad).abs().max().item() < 1e-4


@cuda_triton_only
@pytest.mark.parametrize("N", [64, 512])
@pytest.mark.parametrize("h", [0.37, 2.3])
def test_triton_extreme_shifts_and_single_valid(N: int, h: float) -> None:
    torch.manual_seed(707 + N)
    for shift in [1e4, -1e4]:
        s = (torch.randn(3, N, device="cuda", dtype=torch.float32) + shift).requires_grad_(True)
        s_ref = s.detach().clone().requires_grad_(True)
        y = shrinkmax(s, beta=0.6, alpha=2.0, h=h, method="triton")
        y_ref = shrinkmax(s_ref, beta=0.6, alpha=2.0, h=h, method="scan")
        g = torch.randn_like(y)
        y.backward(g)
        y_ref.backward(g)
        assert (y - y_ref).abs().max().item() < 5e-5
        assert (s.grad - s_ref.grad).abs().max().item() < 1e-4

    # Single-valid-element row + normal row
    mask = torch.ones(2, N, dtype=torch.bool, device="cuda")
    mask[0, 1:] = False
    s_m = torch.randn(2, N, device="cuda", dtype=torch.float32, requires_grad=True)
    y_m = shrinkmax(s_m, beta=0.5, alpha=1.5, h=h, mask=mask, method="triton")
    assert torch.allclose(y_m[0, 0], torch.ones((), device="cuda"))
    assert torch.all(y_m[0, 1:] == 0.0)
    y_m.pow(2).sum().backward()
    assert torch.isfinite(s_m.grad).all()


@cuda_triton_only
@pytest.mark.parametrize("N", [96, 512])
def test_triton_fp16_and_bf16_direct(N: int) -> None:
    torch.manual_seed(404 + N)
    for dt in [torch.float16, torch.bfloat16]:
        s = torch.randn(2, N, N, device="cuda", dtype=dt, requires_grad=True)
        y = shrinkmax(s, beta=0.5, alpha=2.0, h=1.0, is_causal=True, method="triton")
        assert y.dtype == dt
        assert torch.isfinite(y).all()
        y.pow(2).sum().backward()
        assert s.grad is not None and s.grad.dtype == dt and torch.isfinite(s.grad).all()


@cuda_triton_only
@pytest.mark.parametrize("per_row", [False, True])
def test_triton_multichunk_scan_parity(per_row: bool) -> None:
    """Verify forward & backward row-chunking parity when M > chunk_m (M=10000, N=512)."""
    torch.manual_seed(808 + int(per_row))
    M, N = 10000, 512
    s_tri = (torch.randn(M, N, device="cuda", dtype=torch.float32) * 1.2).requires_grad_(True)
    s_ref = s_tri.detach().clone().requires_grad_(True)

    if per_row:
        b_tri = (0.4 + 0.4 * torch.rand(M, 1, device="cuda")).requires_grad_(True)
        a_tri = (0.6 + 1.4 * torch.rand(M, 1, device="cuda")).requires_grad_(True)
    else:
        b_tri = torch.tensor(0.6, device="cuda", requires_grad=True)
        a_tri = torch.tensor(1.5, device="cuda", requires_grad=True)
    b_ref = b_tri.detach().clone().requires_grad_(True)
    a_ref = a_tri.detach().clone().requires_grad_(True)

    y_tri = shrinkmax(s_tri, beta=b_tri, alpha=a_tri, h=0.75, method="triton")
    y_ref = shrinkmax(s_ref, beta=b_ref, alpha=a_ref, h=0.75, method="scan")
    g = torch.randn_like(y_tri)
    y_tri.backward(g)
    y_ref.backward(g)

    assert (y_tri - y_ref).abs().max().item() < 3e-5
    assert (s_tri.grad - s_ref.grad).abs().max().item() < 1e-4
    assert (b_tri.grad - b_ref.grad).abs().max().item() < 2e-4
    if per_row:
        assert (a_tri.grad - a_ref.grad).abs().median().item() < 1e-5
        assert (a_tri.grad - a_ref.grad).abs().max().item() < 1e-2
    else:
        assert (a_tri.grad - a_ref.grad).abs().max().item() < 2e-4


@cuda_triton_only
@pytest.mark.parametrize("N", [1, 12, 18, 22, 32, 64])
@pytest.mark.parametrize("alpha", [0.5, 1.0, 1.5, 2.0])
def test_triton_small_n_single_tile_parity(N: int, alpha: float) -> None:
    """Verify SINGLE_TILE fused fwd/bwd fast paths across small N, causal/mask, and dtypes."""
    torch.manual_seed(909 + N + int(alpha * 10))
    B = 8
    mask = None
    if N >= 4:
        mask = torch.ones(B, N, dtype=torch.bool, device="cuda")
        mask[0, -1] = False

    for is_causal in [False, True]:
        for dt in [torch.float32, torch.float16, torch.bfloat16]:
            s_tri = (torch.randn(B, N, device="cuda", dtype=dt) * 1.1).requires_grad_(True)
            s_ref = s_tri.detach().float().clone().requires_grad_(True)
            y_tri = shrinkmax(
                s_tri, beta=0.75 if alpha == 0.5 else 0.5, alpha=alpha, h=0.5,
                mask=mask, is_causal=is_causal, method="triton",
            )
            y_ref = shrinkmax(
                s_ref, beta=0.75 if alpha == 0.5 else 0.5, alpha=alpha, h=0.5,
                mask=mask, is_causal=is_causal, method="scan",
            )
            g = torch.randn_like(y_tri)
            y_tri.backward(g)
            y_ref.backward(g.float())

            fwd_tol = 2e-5 if dt == torch.float32 else (5e-3 if dt == torch.float16 else 2e-2)
            grad_tol = 1e-4 if dt == torch.float32 else (2e-2 if dt == torch.float16 else 5e-2)
            assert (y_tri.float() - y_ref).abs().max().item() < fwd_tol
            assert (s_tri.grad.float() - s_ref.grad).abs().max().item() < grad_tol
