"""Mathematical correctness tests for Shrinkmax and unified Tsallis normalization."""
from __future__ import annotations

import pytest
import torch

from shrinkmax import shrinkmax, tsallis_normalize
from shrinkmax.backends.cpu import contraction_jacobian_reference, contraction_reference
from shrinkmax.backends.tsallis import _tsallis_bisect_forward_2d


@pytest.mark.parametrize("alpha", [0.5, 0.8, 1.0, 1.5, 2.0, 2.5])
@pytest.mark.parametrize("beta", [0.0, 0.5, 1.0])
def test_simplex_and_order_preservation(alpha: float, beta: float) -> None:
    if beta + alpha - 1.0 < 0.0:
        with pytest.raises(ValueError, match="eta"):
            shrinkmax(torch.randn(2, 5), beta=beta, alpha=alpha)
        return
    torch.manual_seed(0)
    s = torch.randn(6, 17, dtype=torch.float64) * 1.5
    p = shrinkmax(s, beta=beta, alpha=alpha, h=1.0)

    assert torch.all(p >= 0.0)
    assert torch.allclose(p.sum(dim=-1), torch.ones(6, dtype=torch.float64), atol=1e-12)

    s_sorted, idx = torch.sort(s, dim=-1, descending=False)
    p_sorted = torch.gather(p, -1, idx)
    diffs_s = s_sorted[:, 1:] - s_sorted[:, :-1]
    diffs_p = p_sorted[:, 1:] - p_sorted[:, :-1]
    assert torch.all(diffs_p >= -1e-13)
    both_active = (p_sorted[:, 1:] > 1e-12) & (diffs_s > 1e-12)
    assert torch.all(diffs_p[both_active] > 0.0)


@pytest.mark.parametrize("alpha", [0.6, 1.0, 1.5, 2.0])
@pytest.mark.parametrize("beta", [0.4, 0.9])
def test_shift_invariance_and_permutation_equivariance(alpha: float, beta: float) -> None:
    torch.manual_seed(1)
    s = torch.randn(4, 19, dtype=torch.float64)
    p_base = shrinkmax(s, beta=beta, alpha=alpha, h=1.0)

    for shift in [-50.0, 0.0, 123.45]:
        p_shifted = shrinkmax(s + shift, beta=beta, alpha=alpha, h=1.0)
        assert torch.allclose(p_base, p_shifted, atol=1e-11, rtol=1e-11)

    perm = torch.randperm(19)
    p_perm = shrinkmax(s[:, perm], beta=beta, alpha=alpha, h=1.0)
    assert torch.allclose(p_perm, p_base[:, perm], atol=1e-12)


@pytest.mark.parametrize(
    "alpha,expected_fn",
    [
        (1.0, lambda x: torch.softmax(x, dim=-1)),
        (0.5, lambda x: tsallis_normalize(x, alpha=0.5, dim=-1, n_iter=120)),
        (1.5, lambda x: tsallis_normalize(x, alpha=1.5, dim=-1)),
        (2.0, lambda x: tsallis_normalize(x, alpha=2.0, dim=-1)),
    ],
)
def test_classical_tsallis_reduction(alpha: float, expected_fn) -> None:
    """Along beta = 1 - alpha (eta = 0), Shrinkmax exactly recovers Tsallis/Softmax/Sparsemax."""
    torch.manual_seed(2)
    s = torch.randn(5, 25, dtype=torch.float64)
    p = shrinkmax(s, beta=1.0 - alpha, alpha=alpha, h=1.0)
    expected = expected_fn(s)
    assert torch.allclose(p, expected, atol=1e-11, rtol=1e-11)


def test_entmax15_scan_matches_bisection() -> None:
    torch.manual_seed(3)
    s = torch.randn(8, 33, dtype=torch.float64) * 3.0
    s[0, :5] = s[0, 0]
    s[1, 0] = 1e4
    s[1, 1:] = -1e4
    p_scan = tsallis_normalize(s, alpha=1.5, dim=-1)
    p_bisect = _tsallis_bisect_forward_2d(
        s, torch.full((8, 1), 1.5, dtype=torch.float64), None, n_iter=120, ensure_sum_one=True
    )
    assert torch.allclose(p_scan, p_bisect, atol=1e-11, rtol=1e-11)


@pytest.mark.parametrize("N", [2, 7, 32, 128, 512, 2048])
@pytest.mark.parametrize("alpha", [0.6, 1.0, 1.5, 2.0])
def test_scan_vs_reference_equivalence_across_lengths(N: int, alpha: float) -> None:
    torch.manual_seed(10 + N)
    s = torch.randn(2, N, dtype=torch.float64) * 2.0
    if N >= 7:
        s[0, 1] = s[0, 0]
        s[0, 2] = s[0, 0] + 0.65
    p_ref = shrinkmax(s, beta=0.6, alpha=alpha, h=1.0, method="reference")
    p_scan = shrinkmax(s, beta=0.6, alpha=alpha, h=1.0, method="scan")
    assert torch.allclose(p_ref, p_scan, atol=1e-11, rtol=1e-11)


def test_extreme_scores_ties_support_switching_and_masks() -> None:
    s = torch.tensor(
        [
            [1e5, 0.0, 0.01, -0.01, -1e4, -1e4],
            [0.49, 0.0, -0.49, -0.75, -1.2, -5.0],
            [3.0, 3.0, 3.0, 3.0, 3.0, 3.0],
        ],
        dtype=torch.float64,
    )
    for alpha in [0.5, 1.0, 1.5, 2.0]:
        p_ref = shrinkmax(s, beta=0.7, alpha=alpha, h=1.0, method="reference")
        p_scan = shrinkmax(s, beta=0.7, alpha=alpha, h=1.0, method="scan")
        assert torch.allclose(p_ref, p_scan, atol=1e-10, rtol=1e-10)
        assert torch.allclose(p_scan[2], torch.full((6,), 1.0 / 6.0, dtype=torch.float64), atol=1e-12)

    torch.manual_seed(7)
    scores = torch.randn(2, 3, 6, 8, dtype=torch.float64)
    keep_mask = torch.ones(2, 1, 6, 8, dtype=torch.bool)
    keep_mask[0, 0, :, -2:] = False
    keep_mask[1, 0, 0, :] = False

    p_ref = shrinkmax(scores, beta=0.5, alpha=2.0, h=1.0, dim=-1, mask=keep_mask, method="reference")
    p_scan = shrinkmax(scores, beta=0.5, alpha=2.0, h=1.0, dim=-1, mask=keep_mask, method="scan")
    assert torch.allclose(p_ref, p_scan, atol=1e-12)
    assert torch.all(p_scan[1, :, 0, :] == 0.0)
    assert torch.all(p_scan[0, :, :, -2:] == 0.0)
    assert torch.allclose(p_scan[0, :, :, :6].sum(dim=-1), torch.ones(2, 3, 6, dtype=torch.float64), atol=1e-12)

    add_mask = torch.where(keep_mask, torch.zeros_like(scores), torch.full_like(scores, float("-inf")))
    p_add = shrinkmax(scores, beta=0.5, alpha=2.0, h=1.0, dim=-1, mask=add_mask, method="scan")
    assert torch.allclose(p_scan, p_add, atol=1e-12)

    sq = torch.randn(2, 3, 7, 7, dtype=torch.float64)
    p_c_ref = shrinkmax(sq, beta=0.6, alpha=1.5, h=1.0, is_causal=True, method="reference")
    p_c_scan = shrinkmax(sq, beta=0.6, alpha=1.5, h=1.0, is_causal=True, method="scan")
    assert torch.allclose(p_c_ref, p_c_scan, atol=1e-12)
    upper = torch.triu(torch.ones(7, 7, dtype=torch.bool), diagonal=1)
    assert torch.all(p_c_scan[:, :, upper] == 0.0)

    scores_perm = scores.movedim(-1, 1)
    keep_perm = keep_mask.movedim(-1, 1)
    p_dim1_ref = shrinkmax(scores_perm, beta=0.6, alpha=1.0, h=1.0, dim=1, mask=keep_perm, method="reference")
    p_dim1_scan = shrinkmax(scores_perm, beta=0.6, alpha=1.0, h=1.0, dim=1, mask=keep_perm, method="scan")
    assert torch.allclose(p_dim1_ref, p_dim1_scan, atol=1e-12)


def test_separated_jacobian_and_transition_wing_counterexample() -> None:
    """
    Verify Theorem 5.1:
      1) On D_sep(h), J_T is symmetric PD with ||J_T||_2 = 1 and dp_i/ds_i > 0;
      2) Explicit 4-point transition-wing example at eta=2, alpha=1, h=1 has d(s_tilde_0)/ds_0 > 0
         and strict order preservation, yet dp_0/ds_0 < 0.
    """
    s_sep = torch.tensor([0.08, -0.05, -0.03, -2.10, -2.02, -5.0], dtype=torch.float64, requires_grad=True)
    JT_sep = contraction_jacobian_reference(s_sep.detach(), eta=3.0, h=1.0)
    assert torch.allclose(JT_sep, JT_sep.T, atol=1e-12)
    eigs = torch.linalg.eigvalsh(JT_sep)
    assert eigs.min().item() > 0.0
    assert abs(eigs.max().item() - 1.0) < 1e-12

    p_sep = shrinkmax(s_sep, beta=2.0, alpha=2.0, h=1.0)
    for i in range(s_sep.numel()):
        if p_sep[i] > 0:
            g_i = torch.autograd.grad(p_sep[i], s_sep, retain_graph=True)[0][i].item()
            assert g_i > 0.0

    s_ce = torch.tensor([-0.07, -0.54, -0.53, 0.44], dtype=torch.float64, requires_grad=True)
    st_ce = contraction_reference(s_ce, eta=2.0, h=1.0)
    dst0 = torch.autograd.grad(st_ce[0], s_ce, retain_graph=True)[0][0].item()
    assert abs(dst0 - 0.303404) < 1e-4 and dst0 > 0.0

    p_ce = shrinkmax(s_ce, beta=2.0, alpha=1.0, h=1.0, method="scan")
    assert p_ce[3] > p_ce[0] > p_ce[2] > p_ce[1]
    dp0 = torch.autograd.grad(p_ce[0], s_ce)[0][0].item()
    assert dp0 < 0.0 and abs(dp0 - (-0.0110706)) < 1e-4
