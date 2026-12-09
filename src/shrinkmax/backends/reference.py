"""O(N^2) high-precision reference implementation for local score contraction T_{beta,alpha}."""
from __future__ import annotations

import torch
from torch import Tensor

from .kernel import compute_dtype, flattop_kernel, flattop_kernel_and_grad


def _normalize_valid_mask(scores: Tensor, valid_mask: Tensor | None) -> Tensor | None:
    if valid_mask is None:
        return None
    if valid_mask.dtype != torch.bool:
        valid_mask = valid_mask.bool()
    return valid_mask.expand_as(scores)


def contraction_reference(
    scores: Tensor,
    eta: Tensor | float,
    h: Tensor | float,
    valid_mask: Tensor | None = None,
) -> Tensor:
    """
    Compute T(s)_i = mu_h(s_i; s) + (1 + n_h(s_i; s))^{-eta} (s_i - mu_h(s_i; s))
    along the last dimension using an explicit O(N^2) pairwise kernel matrix.

    Fully differentiable through standard PyTorch autograd (supports higher-order derivatives
    and gradients w.r.t. scores, eta, and h).
    """
    orig_dtype = scores.dtype
    cdtype = compute_dtype(orig_dtype)
    s = scores.to(dtype=cdtype)

    eta_t = eta if isinstance(eta, Tensor) else torch.as_tensor(eta, dtype=cdtype, device=s.device)
    eta_t = eta_t.to(dtype=cdtype, device=s.device)
    h_t = h if isinstance(h, Tensor) else torch.as_tensor(h, dtype=cdtype, device=s.device)
    h_t = h_t.to(dtype=cdtype, device=s.device)

    vmask = _normalize_valid_mask(s, valid_mask)

    if isinstance(eta, (int, float)) and eta == 0.0 and not (isinstance(h, Tensor) and h.requires_grad):
        if vmask is None:
            return scores
        return torch.where(vmask, scores, torch.zeros_like(scores))

    # Avoid NaN from (inf - inf) or (-inf - (-inf)) on masked positions by filling
    # invalid coordinates with a harmless finite value (0.0) before pairwise differences.
    s_safe = torch.where(vmask, s, torch.zeros_like(s)) if vmask is not None else s

    diff = s_safe.unsqueeze(-1) - s_safe.unsqueeze(-2)  # (..., N, N): s_i - s_j
    K = flattop_kernel(diff / h_t)

    if vmask is not None:
        pair_mask = vmask.unsqueeze(-1) & vmask.unsqueeze(-2)
        K = torch.where(pair_mask, K, torch.zeros_like(K))

    nh = K.sum(dim=-1)  # (..., N)
    # Masked rows have nh == 0; clamp denominator to 1.0 safely.
    nh_safe = torch.clamp(nh, min=1.0)
    mu = (K * s_safe.unsqueeze(-2)).sum(dim=-1) / nh_safe

    gam = torch.pow(1.0 + nh, -eta_t)
    out = mu + gam * (s_safe - mu)

    if vmask is not None:
        out = torch.where(vmask, out, torch.zeros_like(out))

    return out.to(dtype=orig_dtype)


def contraction_jacobian_reference(
    scores: Tensor,
    eta: Tensor | float,
    h: float,
    valid_mask: Tensor | None = None,
) -> Tensor:
    """
    Compute the exact analytical O(N^2) Jacobian J_T(s) = d(T(s))/d(s) of shape (..., N, N)
    per Theorem 5.1. Useful for diagnostics and exact unit verification.
    """
    cdtype = compute_dtype(scores.dtype)
    s = scores.to(dtype=cdtype)
    eta_t = eta if isinstance(eta, Tensor) else torch.as_tensor(eta, dtype=cdtype, device=s.device)
    eta_t = eta_t.to(dtype=cdtype, device=s.device)
    N = s.shape[-1]

    vmask = _normalize_valid_mask(s, valid_mask)
    s_safe = torch.where(vmask, s, torch.zeros_like(s)) if vmask is not None else s

    diff = s_safe.unsqueeze(-1) - s_safe.unsqueeze(-2)  # s_i - s_j
    K, Kp = flattop_kernel_and_grad(diff / h)
    D = Kp / h  # D_{ij} = (1/h) K'((s_i - s_j)/h)

    if vmask is not None:
        pair_mask = vmask.unsqueeze(-1) & vmask.unsqueeze(-2)
        K = torch.where(pair_mask, K, torch.zeros_like(K))
        D = torch.where(pair_mask, D, torch.zeros_like(D))

    nh = K.sum(dim=-1)
    nh_safe = torch.clamp(nh, min=1.0)
    mu = (K * s_safe.unsqueeze(-2)).sum(dim=-1) / nh_safe

    gam = torch.pow(1.0 + nh, -eta_t)
    gamp = -eta_t * torch.pow(1.0 + nh, -eta_t - 1.0)
    c1 = (1.0 - gam) / nh_safe
    c2 = gamp * (s_safe - mu)

    # Term inside bracket for (i, k): c1_i * (s_k - mu_i) + c2_i
    bracket = c1.unsqueeze(-1) * (s_safe.unsqueeze(-2) - mu.unsqueeze(-1)) + c2.unsqueeze(-1)
    off = c1.unsqueeze(-1) * K - D * bracket

    diag_shift = (D * bracket).sum(dim=-1)
    diag_vals = gam + c1 + diag_shift
    if vmask is not None:
        diag_vals = torch.where(vmask, diag_vals, torch.zeros_like(diag_vals))

    eye = torch.eye(N, dtype=cdtype, device=s.device)
    JT = off * (1.0 - eye) + torch.diag_embed(diag_vals)
    if vmask is not None:
        pair_mask = vmask.unsqueeze(-1) & vmask.unsqueeze(-2)
        JT = torch.where(pair_mask, JT, torch.zeros_like(JT))
    return JT


__all__ = ["contraction_reference", "contraction_jacobian_reference"]
