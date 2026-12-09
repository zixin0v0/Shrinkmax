"""Unified Tsallis normalization across all alpha > 0 with exact finite-step scans and implicit gradients."""
from __future__ import annotations

import math

import torch
from torch import Tensor

from .kernel import compute_dtype


def _default_n_iter(dtype: torch.dtype) -> int:
    return 100 if dtype == torch.float64 else 64


def _ascending_to_descending_order(asc_order: Tensor, n_valid: Tensor) -> Tensor:
    """Convert ascending valid-first sort permutation (B, N) to descending valid-first permutation in O(N)."""
    B, N = asc_order.shape
    idx = torch.arange(N, device=asc_order.device, dtype=torch.long).unsqueeze(0).expand(B, N)
    valid_idx = idx < n_valid
    desc_idx = torch.where(valid_idx, n_valid - 1 - idx, idx)
    return torch.gather(asc_order, 1, desc_idx)


def _sparsemax_forward_2d(
    z_2d: Tensor,
    vmask_2d: Tensor | None,
    desc_order_2d: Tensor | None,
    n_valid_2d: Tensor | None,
) -> Tensor:
    """Exact O(N) prefix-scan Sparsemax (alpha = 2) on (B, N) tensor."""
    B, N = z_2d.shape
    device = z_2d.device
    cdtype = z_2d.dtype

    if vmask_2d is None:
        n_valid = torch.full((B, 1), N, dtype=torch.long, device=device)
        has_valid = torch.ones((B, 1), dtype=torch.bool, device=device)
    else:
        n_valid = n_valid_2d if n_valid_2d is not None else vmask_2d.sum(dim=-1, keepdim=True).to(dtype=torch.long)
        has_valid = n_valid > 0

    if desc_order_2d is None:
        z_key = torch.where(vmask_2d, z_2d, torch.full_like(z_2d, float("-inf"))) if vmask_2d is not None else z_2d
        z_sorted, _ = torch.sort(z_key, dim=-1, descending=True)
    else:
        z_sorted = torch.gather(z_2d, 1, desc_order_2d)

    idx = torch.arange(N, device=device, dtype=torch.long).unsqueeze(0)
    valid_sorted = idx < n_valid

    # Shift by row maximum (first valid entry) for catastrophic-cancellation-free sums
    z_max = torch.where(has_valid, z_sorted[:, :1], torch.zeros((B, 1), dtype=cdtype, device=device))
    u = torch.where(valid_sorted, z_sorted - z_max, torch.zeros_like(z_sorted))

    k_range = (idx + 1).to(dtype=cdtype)
    cumsum = torch.cumsum(u, dim=-1)
    cond = valid_sorted & ((1.0 + k_range * u) > cumsum)

    k_star = torch.where(cond, idx + 1, torch.zeros_like(idx)).max(dim=-1, keepdim=True).values
    k_star_safe = torch.clamp(k_star, min=1)
    S_k = torch.gather(cumsum, 1, k_star_safe - 1)
    tau_shifted = (S_k - 1.0) / k_star_safe.to(dtype=cdtype)
    tau = z_max + tau_shifted

    z_safe = torch.where(vmask_2d, z_2d, torch.zeros_like(z_2d)) if vmask_2d is not None else z_2d
    out = torch.clamp(z_safe - tau, min=0.0)
    if vmask_2d is not None:
        out = torch.where(vmask_2d & has_valid, out, torch.zeros_like(out))
    return out


def _entmax15_forward_2d(
    z_2d: Tensor,
    vmask_2d: Tensor | None,
    desc_order_2d: Tensor | None,
    n_valid_2d: Tensor | None,
) -> Tensor:
    """Exact O(N) quadratic prefix-scan 1.5-Entmax (alpha = 1.5) on (B, N) tensor."""
    B, N = z_2d.shape
    device = z_2d.device
    cdtype = z_2d.dtype

    if vmask_2d is None:
        n_valid = torch.full((B, 1), N, dtype=torch.long, device=device)
        has_valid = torch.ones((B, 1), dtype=torch.bool, device=device)
    else:
        n_valid = n_valid_2d if n_valid_2d is not None else vmask_2d.sum(dim=-1, keepdim=True).to(dtype=torch.long)
        has_valid = n_valid > 0

    if desc_order_2d is None:
        z_key = torch.where(vmask_2d, z_2d, torch.full_like(z_2d, float("-inf"))) if vmask_2d is not None else z_2d
        z_sorted, _ = torch.sort(z_key, dim=-1, descending=True)
    else:
        z_sorted = torch.gather(z_2d, 1, desc_order_2d)

    idx = torch.arange(N, device=device, dtype=torch.long).unsqueeze(0)
    valid_sorted = idx < n_valid

    # Work in u = (z - z_max) / 2 so p_i = [u_i - tau]_+^2
    z_max = torch.where(has_valid, z_sorted[:, :1], torch.zeros((B, 1), dtype=cdtype, device=device))
    u_sorted = torch.where(valid_sorted, 0.5 * (z_sorted - z_max), torch.zeros_like(z_sorted))

    k_range = (idx + 1).to(dtype=cdtype)
    S1 = torch.cumsum(u_sorted, dim=-1)
    S2 = torch.cumsum(u_sorted * u_sorted, dim=-1)
    mu_k = S1 / k_range
    # SS_k = sum_{j=1}^k (u_j - mu_k)^2 = S2 - S1^2 / k >= 0
    SS_k = torch.clamp(S2 - (S1 * S1) / k_range, min=0.0)
    delta_k = torch.sqrt(torch.clamp(1.0 - SS_k, min=0.0) / k_range)
    tau_k = mu_k - delta_k

    cond = valid_sorted & (SS_k <= 1.0) & (u_sorted > tau_k)
    k_star = torch.where(cond, idx + 1, torch.zeros_like(idx)).max(dim=-1, keepdim=True).values
    k_star_safe = torch.clamp(k_star, min=1)
    tau_shifted = torch.gather(tau_k, 1, k_star_safe - 1)

    z_safe = torch.where(vmask_2d, z_2d, torch.zeros_like(z_2d)) if vmask_2d is not None else z_2d
    u_all = 0.5 * (z_safe - z_max)
    root = torch.clamp(u_all - tau_shifted, min=0.0)
    out = root * root
    if vmask_2d is not None:
        out = torch.where(vmask_2d & has_valid, out, torch.zeros_like(out))
    return out


def _softmax_forward_2d(z_2d: Tensor, vmask_2d: Tensor | None) -> Tensor:
    if vmask_2d is None:
        return torch.softmax(z_2d, dim=-1)
    has_valid = vmask_2d.any(dim=-1, keepdim=True)
    z_masked = torch.where(vmask_2d, z_2d, torch.full_like(z_2d, float("-inf")))
    # Avoid NaN on all-masked rows by temporarily placing 0 at index 0
    z_safe = torch.where(has_valid, z_masked, torch.zeros_like(z_masked))
    out = torch.softmax(z_safe, dim=-1)
    return torch.where(vmask_2d & has_valid, out, torch.zeros_like(out))


def _tsallis_bisect_forward_2d(
    z_2d: Tensor,
    alpha_2d: Tensor,
    vmask_2d: Tensor | None,
    n_iter: int,
    ensure_sum_one: bool,
) -> Tensor:
    """
    log1p-stabilized bisection for general Tsallis normalization across all alpha > 0, alpha != 1.

    On shifted z_shift = z - z_max <= 0:
        p_i(theta) = [1 + (alpha - 1)(z_shift_i - theta)]_+^(1 / (alpha - 1))
    with unified analytic bracket theta in [0, (1 - M^(1 - alpha)) / (alpha - 1)].
    Near alpha == 1 (|alpha - 1| < 1e-6), smoothly blends to Softmax.
    """
    B, N = z_2d.shape
    cdtype = z_2d.dtype
    device = z_2d.device

    if vmask_2d is None:
        M = torch.full((B, 1), float(N), dtype=cdtype, device=device)
        has_valid = torch.ones((B, 1), dtype=torch.bool, device=device)
        z_safe = z_2d
    else:
        n_val = vmask_2d.sum(dim=-1, keepdim=True)
        has_valid = n_val > 0
        M = torch.clamp(n_val.to(dtype=cdtype), min=1.0)
        z_safe = torch.where(vmask_2d, z_2d, torch.full_like(z_2d, float("-inf")))

    z_max = torch.where(
        has_valid,
        z_safe.max(dim=-1, keepdim=True).values,
        torch.zeros((B, 1), dtype=cdtype, device=device),
    )
    z_shift = torch.where(vmask_2d, z_2d - z_max, torch.zeros_like(z_2d)) if vmask_2d is not None else (z_2d - z_max)

    alpha_exp = alpha_2d.expand(B, 1)
    am1 = alpha_exp - 1.0
    near_one_tol = 1e-12 if cdtype == torch.float64 else 1e-6
    near_one = am1.abs() < near_one_tol
    # Safe non-zero am1 for vectorized math on near-one entries
    am1_safe = torch.where(near_one, torch.ones_like(am1), am1)
    inv_am1 = 1.0 / am1_safe

    theta_lo = torch.zeros((B, 1), dtype=cdtype, device=device)
    # Upper bound (1 - M^(1 - alpha)) / (alpha - 1) = (1 - exp((1 - alpha)*log M)) / (alpha - 1)
    # Note: -expm1((1 - alpha)*log M) / (alpha - 1) avoids cancellation near alpha = 1
    log_M = torch.log(M)
    theta_hi = -torch.expm1(-am1_safe * log_M) * inv_am1
    # Guard against M == 1 where theta_lo == theta_hi == 0
    theta_hi = torch.maximum(theta_hi, theta_lo)

    for _ in range(n_iter):
        theta_mid = 0.5 * (theta_lo + theta_hi)
        arg = am1_safe * (z_shift - theta_mid)
        active = (arg > -1.0) & (vmask_2d if vmask_2d is not None else True)
        arg_safe = torch.where(active, arg, torch.zeros_like(arg))
        p_mid = torch.where(active, torch.exp(torch.log1p(arg_safe) * inv_am1), torch.zeros_like(arg))
        s_mid = p_mid.sum(dim=-1, keepdim=True)
        go_right = s_mid > 1.0
        theta_lo = torch.where(go_right, theta_mid, theta_lo)
        theta_hi = torch.where(go_right, theta_hi, theta_mid)

    theta_star = 0.5 * (theta_lo + theta_hi)
    arg = am1_safe * (z_shift - theta_star)
    active = (arg > -1.0) & (vmask_2d if vmask_2d is not None else True)
    arg_safe = torch.where(active, arg, torch.zeros_like(arg))
    out = torch.where(active, torch.exp(torch.log1p(arg_safe) * inv_am1), torch.zeros_like(arg))

    if ensure_sum_one:
        denom = torch.clamp(out.sum(dim=-1, keepdim=True), min=1e-30)
        out = out / denom

    if near_one.any():
        sm = _softmax_forward_2d(z_2d, vmask_2d)
        out = torch.where(near_one, sm, out)

    if vmask_2d is not None:
        out = torch.where(vmask_2d & has_valid, out, torch.zeros_like(out))
    return out


def tsallis_backward_2d(
    Y_2d: Tensor,
    dY_2d: Tensor,
    alpha_2d: Tensor,
    vmask_2d: Tensor | None,
    needs_z_grad: bool,
    needs_alpha_grad: bool,
) -> tuple[Tensor | None, Tensor | None]:
    """
    Exact implicit differentiation of unified Tsallis normalization for all alpha > 0.
    Supports higher-order autograd when called with grad enabled.
    """
    alpha_exp = alpha_2d.expand_as(Y_2d)
    active = Y_2d > 0.0
    if vmask_2d is not None:
        active = active & vmask_2d

    Y_safe = torch.where(active, Y_2d, torch.ones_like(Y_2d))
    g = torch.where(active, torch.pow(Y_safe, 2.0 - alpha_exp), torch.zeros_like(Y_2d))
    Z = g.sum(dim=-1, keepdim=True)
    Z_safe = torch.clamp(Z, min=1e-30)
    has_mass = Z > 0.0

    grad_z: Tensor | None = None
    if needs_z_grad:
        q = (dY_2d * g).sum(dim=-1, keepdim=True) / Z_safe
        grad_z = torch.where(active & has_mass, g * (dY_2d - q), torch.zeros_like(Y_2d))

    grad_alpha: Tensor | None = None
    if needs_alpha_grad:
        # dp_i / d_alpha = g_i * ( (sum_j g_j A_j)/Z - A_i ),
        # where A_i = [ (alpha - 1) p_i^(alpha - 1) log p_i - (p_i^(alpha - 1) - 1) ] / (alpha - 1)^2
        # and A_i -> 1/2 (log p_i)^2 + (alpha - 1)/3 (log p_i)^3 + (alpha - 1)^2/8 (log p_i)^4 as alpha -> 1.
        logY = torch.where(active, torch.log(Y_safe), torch.zeros_like(Y_2d))
        am1 = alpha_exp - 1.0
        near_one = am1.abs() < 1e-3
        am1_safe = torch.where(near_one, torch.ones_like(am1), am1)
        p_am1 = torch.where(active, torch.pow(Y_safe, am1_safe), torch.ones_like(Y_2d))

        A_general = (am1_safe * p_am1 * logY - (p_am1 - 1.0)) / (am1_safe * am1_safe)
        logY2 = logY * logY
        A_taylor = 0.5 * logY2 + (am1 / 3.0) * logY2 * logY + (am1 * am1 / 8.0) * logY2 * logY2
        A = torch.where(active, torch.where(near_one, A_taylor, A_general), torch.zeros_like(Y_2d))

        A_bar = (g * A).sum(dim=-1, keepdim=True) / Z_safe
        dp_dalpha = torch.where(active & has_mass, g * (A_bar - A), torch.zeros_like(Y_2d))
        grad_alpha = (dY_2d * dp_dalpha).sum(dim=-1, keepdim=True)

    return grad_z, grad_alpha


class _TsallisNormalizeFn(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx,
        z_2d: Tensor,
        alpha_2d: Tensor,
        vmask_2d: Tensor | None,
        desc_order_2d: Tensor | None,
        n_valid_2d: Tensor | None,
        n_iter: int,
        ensure_sum_one: bool,
        scalar_alpha: float | None,
    ) -> Tensor:
        if scalar_alpha is not None and not alpha_2d.requires_grad:
            if abs(scalar_alpha - 1.0) < 1e-12:
                out = _softmax_forward_2d(z_2d, vmask_2d)
            elif abs(scalar_alpha - 2.0) < 1e-12:
                out = _sparsemax_forward_2d(z_2d, vmask_2d, desc_order_2d, n_valid_2d)
            elif abs(scalar_alpha - 1.5) < 1e-12:
                out = _entmax15_forward_2d(z_2d, vmask_2d, desc_order_2d, n_valid_2d)
            else:
                out = _tsallis_bisect_forward_2d(z_2d, alpha_2d, vmask_2d, n_iter, ensure_sum_one)
        else:
            # Handle uniform scalar tensor alpha fast paths when all entries agree
            if alpha_2d.numel() == 1:
                aval = float(alpha_2d.item())
                if abs(aval - 1.0) < 1e-12:
                    out = _softmax_forward_2d(z_2d, vmask_2d)
                elif abs(aval - 2.0) < 1e-12:
                    out = _sparsemax_forward_2d(z_2d, vmask_2d, desc_order_2d, n_valid_2d)
                elif abs(aval - 1.5) < 1e-12:
                    out = _entmax15_forward_2d(z_2d, vmask_2d, desc_order_2d, n_valid_2d)
                else:
                    out = _tsallis_bisect_forward_2d(z_2d, alpha_2d, vmask_2d, n_iter, ensure_sum_one)
            else:
                out = _tsallis_bisect_forward_2d(z_2d, alpha_2d, vmask_2d, n_iter, ensure_sum_one)

        ctx.save_for_backward(out, alpha_2d)
        ctx.vmask_2d = vmask_2d
        return out

    @staticmethod
    def backward(ctx, grad_out_2d: Tensor):
        Y_2d, alpha_2d = ctx.saved_tensors
        vmask_2d = ctx.vmask_2d
        needs_z, needs_alpha = ctx.needs_input_grad[0], ctx.needs_input_grad[1]
        grad_z, grad_alpha = tsallis_backward_2d(
            Y_2d, grad_out_2d, alpha_2d, vmask_2d, needs_z, needs_alpha
        )
        return grad_z, grad_alpha, None, None, None, None, None, None


def tsallis_forward(
    z: Tensor,
    alpha: Tensor | float,
    valid_mask: Tensor | None = None,
    asc_order: Tensor | None = None,
    n_valid: Tensor | None = None,
    n_iter: int | None = None,
    ensure_sum_one: bool = True,
) -> Tensor:
    """
    Unified Tsallis normalization along the last dimension of `z`.

    Supports all alpha > 0, with exact finite-step scans for alpha in {1, 1.5, 2}
    (reusing `asc_order` from Stage 1 when provided) and log1p-stabilized bisection
    otherwise.
    """
    orig_dtype = z.dtype
    cdtype = compute_dtype(orig_dtype)
    orig_shape = z.shape
    N = orig_shape[-1]
    iters = n_iter if n_iter is not None else _default_n_iter(cdtype)

    z_2d = z.to(dtype=cdtype).reshape(-1, N)
    B = z_2d.shape[0]
    vmask_2d = valid_mask.bool().expand(orig_shape).reshape(B, N) if valid_mask is not None else None

    scalar_alpha: float | None = None
    if isinstance(alpha, Tensor):
        a_val = alpha.to(dtype=cdtype, device=z_2d.device)
        if a_val.ndim == 0 or a_val.numel() == 1:
            alpha_2d = a_val.reshape(1, 1)
            scalar_alpha = float(a_val.detach().item())
        else:
            alpha_2d = a_val.expand(orig_shape[:-1] + (1,)).reshape(B, 1)
    else:
        scalar_alpha = float(alpha)
        alpha_2d = torch.full((1, 1), scalar_alpha, dtype=cdtype, device=z_2d.device)

    desc_order_2d: Tensor | None = None
    n_valid_2d: Tensor | None = None
    if asc_order is not None and n_valid is not None:
        n_valid_2d = n_valid.reshape(B, 1)
        asc_2d = asc_order.reshape(B, N)
        desc_order_2d = _ascending_to_descending_order(asc_2d, n_valid_2d)

    out_2d = _TsallisNormalizeFn.apply(
        z_2d, alpha_2d, vmask_2d, desc_order_2d, n_valid_2d, iters, ensure_sum_one, scalar_alpha
    )
    return out_2d.reshape(orig_shape).to(dtype=orig_dtype)


__all__ = ["tsallis_forward", "tsallis_backward_2d"]
