"""Exact O(N log N) integer-tile 6-moment forward and O(N) 5-moment backward scan for T_{beta,alpha}."""
from __future__ import annotations

import torch
from torch import Tensor

from .kernel import compute_dtype
from .reference import contraction_reference


def _central_moments_range(
    P: list[Tensor],
    a: Tensor,
    b: Tensor,
    q: Tensor,
    max_order: int,
) -> list[Tensor]:
    """
    Compute sum_{j in [a, b)} (r_j - q)^p for p = 0..max_order from prefix sums P[0..max_order]
    of r_j^p (all entries in [0, 1), zero catastrophic cancellation).
    Shapes: P[p] is (B, N+1); a, b are int64 (B, N); q is float (B, N).
    """
    M = [torch.gather(P[p], 1, b) - torch.gather(P[p], 1, a) for p in range(max_order + 1)]
    out = [M[0]]
    if max_order >= 1:
        out.append(M[1] - q * M[0])
    if max_order >= 2:
        q2 = q * q
        out.append(M[2] - 2.0 * q * M[1] + q2 * M[0])
    if max_order >= 3:
        q2 = q * q
        q3 = q2 * q
        out.append(M[3] - 3.0 * q * M[2] + 3.0 * q2 * M[1] - q3 * M[0])
    if max_order >= 4:
        q2 = q * q
        q3 = q2 * q
        q4 = q2 * q2
        out.append(M[4] - 4.0 * q * M[3] + 6.0 * q2 * M[2] - 4.0 * q3 * M[1] + q4 * M[0])
    if max_order >= 5:
        q2 = q * q
        q3 = q2 * q
        q4 = q2 * q2
        q5 = q4 * q
        out.append(
            M[5] - 5.0 * q * M[4] + 10.0 * q2 * M[3] - 10.0 * q3 * M[2] + 5.0 * q4 * M[1] - q5 * M[0]
        )
    return out


def _wing_fwd_tile(P: list[Tensor], a: Tensor, b: Tensor, q: Tensor, sgn_d: float) -> tuple[Tensor, Tensor]:
    """
    Contribution of a single-tile wing [a, b) with d = z_j - z_i = r_j - q to:
        (sum K(d), sum K(d) * d).
    sgn_d = -1.0 for left wing (d < 0, |d| = -d), +1.0 for right wing (d > 0, |d| = d).
    """
    D = _central_moments_range(P, a, b, q, 5)
    w_sum = 16.0 * (D[2] - 2.0 * sgn_d * D[3] + D[4])
    wd_sum = 16.0 * (D[3] - 2.0 * sgn_d * D[4] + D[5])
    non_empty = b > a
    w_sum = torch.where(non_empty, w_sum, torch.zeros_like(w_sum))
    wd_sum = torch.where(non_empty, wd_sum, torch.zeros_like(wd_sum))
    return w_sum, wd_sum


def _core_fwd_tile(P: list[Tensor], a: Tensor, b: Tensor, q: Tensor) -> tuple[Tensor, Tensor]:
    """Contribution of a single-tile core [a, b) (K = 1) to (count, sum (z_j - z_i))."""
    cnt = (b - a).to(dtype=q.dtype)
    d_sum = (torch.gather(P[1], 1, b) - torch.gather(P[1], 1, a)) - q * cnt
    non_empty = b > a
    cnt = torch.where(non_empty, cnt, torch.zeros_like(cnt))
    d_sum = torch.where(non_empty, d_sum, torch.zeros_like(d_sum))
    return cnt, d_sum


def _diag_wing_bwd_tile(
    P: list[Tensor],
    a: Tensor,
    b: Tensor,
    q: Tensor,
    sgn_d: float,
    c1: Tensor,
    c2_tilde: Tensor,
    mu_minus_z: Tensor,
) -> Tensor:
    """
    Compute sum_{j in [a, b)} K'(z_k - z_j) * [c1_k * d + c1_k * (z_k - mu_z_k) + c2_tilde_k]
    using K'(z_k - z_j) = -32 * (d - 3 * sgn_d * d^2 + 2 * d^3), d = z_j - z_k = r_j - q.
    """
    D = _central_moments_range(P, a, b, q, 4)
    sum_Kp = -32.0 * (D[1] - 3.0 * sgn_d * D[2] + 2.0 * D[3])
    sum_Kp_d = -32.0 * (D[2] - 3.0 * sgn_d * D[3] + 2.0 * D[4])
    res = c1 * sum_Kp_d + (c2_tilde - c1 * mu_minus_z) * sum_Kp
    return torch.where(b > a, res, torch.zeros_like(res))


def _off_wing_bwd_tile(
    QA: list[Tensor],
    QB: list[Tensor],
    a: Tensor,
    b: Tensor,
    q: Tensor,
    sgn_d: float,
) -> Tensor:
    """
    Compute sum_{i in [a, b)} [A_i * K(d) - (A_i * q + B_loc_i) * K'(z_i - z_k)]
    where d = z_i - z_k = r_i - q, K'(z_i - z_k) = +32 * (d - 3 * sgn_d * d^2 + 2 * d^3).
    """
    DA = _central_moments_range(QA, a, b, q, 4)
    DB = _central_moments_range(QB, a, b, q, 3)
    sum_AK = 16.0 * (DA[2] - 2.0 * sgn_d * DA[3] + DA[4])

    DC = [q * DA[p] + DB[p] for p in range(4)]
    sum_CD = 32.0 * (DC[1] - 3.0 * sgn_d * DC[2] + 2.0 * DC[3])
    return torch.where(b > a, sum_AK - sum_CD, torch.zeros_like(sum_AK))


def _compute_tile_pointers(
    z_search: Tensor,
    z_valid: Tensor,
    n_valid: Tensor,
) -> tuple[Tensor, Tensor, Tensor, Tensor, Tensor, Tensor, Tensor, Tensor, Tensor]:
    """Compute sorted window and tile-boundary indices clamped to [0, n_valid]."""
    b_i = torch.floor(z_valid)

    L1 = torch.searchsorted(z_search, z_valid - 1.0, right=True)
    L2 = torch.searchsorted(z_search, z_valid - 0.5, right=False)
    R2 = torch.searchsorted(z_search, z_valid + 0.5, right=True)
    R1 = torch.searchsorted(z_search, z_valid + 1.0, right=False)

    T0 = torch.searchsorted(z_search, b_i, right=False)
    T1 = torch.searchsorted(z_search, b_i + 1.0, right=False)

    L1 = torch.minimum(L1, n_valid)
    L2 = torch.minimum(L2, n_valid)
    R2 = torch.minimum(R2, n_valid)
    R1 = torch.minimum(R1, n_valid)
    T0 = torch.minimum(T0, n_valid)
    T1 = torch.minimum(T1, n_valid)

    # Split intervals per tile:
    # Left wing [L1, L2) -> [L1, M_L) (tile b_i - 1) and [M_L, L2) (tile b_i)
    M_L = torch.clamp(T0, min=L1)
    M_L = torch.minimum(M_L, L2)
    # Core [L2, R2) -> [L2, C1) (tile b_i - 1), [C1, C2) (tile b_i), [C2, R2) (tile b_i + 1)
    C1 = torch.minimum(torch.maximum(T0, L2), R2)
    C2 = torch.minimum(torch.maximum(T1, L2), R2)
    # Right wing [R2, R1) -> [R2, M_R) (tile b_i) and [M_R, R1) (tile b_i + 1)
    M_R = torch.minimum(torch.maximum(T1, R2), R1)

    return L1, M_L, L2, C1, C2, R2, M_R, R1, b_i


def _contraction_scan_forward_impl(
    s_2d: Tensor,
    eta_2d: Tensor,
    h: float,
    vmask_2d: Tensor | None,
) -> tuple[Tensor, Tensor, Tensor, tuple[Tensor, ...]]:
    """Forward O(N log N) scan on (B, N) float32/float64 tensor."""
    B, N = s_2d.shape
    cdtype = s_2d.dtype
    device = s_2d.device

    if vmask_2d is not None:
        sort_key = torch.where(vmask_2d, s_2d, torch.full_like(s_2d, float("inf")))
        n_valid = vmask_2d.sum(dim=-1, keepdim=True).to(dtype=torch.long)
    else:
        sort_key = s_2d
        n_valid = torch.full((B, 1), N, dtype=torch.long, device=device)

    x_sorted, asc_order = torch.sort(sort_key, dim=-1, descending=False)
    idx_arange = torch.arange(N, device=device, dtype=torch.long).unsqueeze(0)
    valid_sorted = idx_arange < n_valid

    z_search = torch.where(valid_sorted, x_sorted / h, torch.full_like(x_sorted, float("inf")))
    z_valid = torch.where(valid_sorted, x_sorted / h, torch.zeros_like(x_sorted))

    L1, M_L, L2, C1, C2, R2, M_R, R1, b_i = _compute_tile_pointers(z_search, z_valid, n_valid)
    r_i = torch.where(valid_sorted, z_valid - b_i, torch.zeros_like(z_valid))

    # Build global prefix moments P[0..5] of r_i^p in [0, 1)
    P: list[Tensor] = []
    zeros_col = torch.zeros((B, 1), dtype=cdtype, device=device)
    pow_r = torch.where(valid_sorted, torch.ones_like(r_i), torch.zeros_like(r_i))
    for _ in range(6):
        P.append(torch.cat([zeros_col, torch.cumsum(pow_r, dim=-1)], dim=-1))
        pow_r = pow_r * r_i

    q_m1 = r_i + 1.0
    q_0 = r_i
    q_p1 = r_i - 1.0

    # Core [L2, R2)
    c_a, d_a = _core_fwd_tile(P, L2, C1, q_m1)
    c_b, d_b = _core_fwd_tile(P, C1, C2, q_0)
    c_c, d_c = _core_fwd_tile(P, C2, R2, q_p1)

    # Wings
    wl_a, wdl_a = _wing_fwd_tile(P, L1, M_L, q_m1, -1.0)
    wl_b, wdl_b = _wing_fwd_tile(P, M_L, L2, q_0, -1.0)
    wr_a, wdr_a = _wing_fwd_tile(P, R2, M_R, q_0, +1.0)
    wr_b, wdr_b = _wing_fwd_tile(P, M_R, R1, q_p1, +1.0)

    nh = c_a + c_b + c_c + wl_a + wl_b + wr_a + wr_b
    nh_safe = torch.where(valid_sorted, torch.clamp(nh, min=1.0), torch.ones_like(nh))
    sum_wd = d_a + d_b + d_c + wdl_a + wdl_b + wdr_a + wdr_b
    mu_minus_z = torch.where(valid_sorted, sum_wd / nh_safe, torch.zeros_like(sum_wd))

    eta_sorted = torch.gather(eta_2d.expand(B, N), 1, asc_order) if eta_2d.shape[-1] > 1 else eta_2d.expand(B, N)
    gam = torch.pow(1.0 + nh, -eta_sorted)
    gam = torch.where(valid_sorted, gam, torch.ones_like(gam))

    # stilde_sorted = x_sorted + h * (1 - gam) * mu_minus_z (zero cancellation!)
    stilde_sorted = torch.where(
        valid_sorted,
        x_sorted + h * (1.0 - gam) * mu_minus_z,
        torch.zeros_like(x_sorted),
    )

    out = torch.empty_like(s_2d)
    out.scatter_(1, asc_order, stilde_sorted)

    saved = (
        z_valid,
        b_i,
        r_i,
        asc_order,
        n_valid,
        valid_sorted,
        L1,
        M_L,
        L2,
        C1,
        C2,
        R2,
        M_R,
        R1,
        nh_safe,
        mu_minus_z,
        gam,
        eta_sorted,
        *P,
    )
    return out, asc_order, n_valid, saved


def _contraction_scan_backward_impl(
    grad_out_2d: Tensor,
    saved: tuple[Tensor, ...],
    h: float,
    needs_s_grad: bool,
    needs_eta_grad: bool,
) -> tuple[Tensor | None, Tensor | None]:
    """Exact O(N) integer-tile 5-moment weighted adjoint J_T^T @ u (no re-sort!)."""
    (
        z_valid,
        b_i,
        r_i,
        asc_order,
        _n_valid,
        valid_sorted,
        L1,
        M_L,
        L2,
        C1,
        C2,
        R2,
        M_R,
        R1,
        nh_safe,
        mu_minus_z,
        gam,
        eta_sorted,
        *P,
    ) = saved
    B, N = z_valid.shape
    cdtype = z_valid.dtype
    device = z_valid.device

    u_sorted = torch.gather(grad_out_2d, 1, asc_order)
    u_sorted = torch.where(valid_sorted, u_sorted, torch.zeros_like(u_sorted))

    d_eta_sorted: Tensor | None = None
    if needs_eta_grad:
        # d(stilde_i)/d(eta) = -log(1 + nh_i) * gam_i * (s_i - mu_i) = log(1 + nh_i) * gam_i * h * mu_minus_z_i
        d_eta_sorted = u_sorted * (torch.log1p(nh_safe) * gam * h * mu_minus_z)
        d_eta_sorted = torch.where(valid_sorted, d_eta_sorted, torch.zeros_like(d_eta_sorted))

    grad_s: Tensor | None = None
    if needs_s_grad:
        c1 = (1.0 - gam) / nh_safe
        gamp = -eta_sorted * torch.pow(1.0 + nh_safe, -eta_sorted - 1.0)
        # c2_tilde = gamp * (z_i - mu_z_i) = -gamp * mu_minus_z_i
        c2_tilde = -gamp * mu_minus_z
        # mu_hat_r = (mu_z_i - b_i) = r_i + mu_minus_z_i  (strictly O(1)!)
        mu_hat_r = r_i + mu_minus_z

        A_i = torch.where(valid_sorted, u_sorted * c1, torch.zeros_like(u_sorted))
        B_loc_i = torch.where(valid_sorted, u_sorted * (c2_tilde - c1 * mu_hat_r), torch.zeros_like(u_sorted))

        zeros_col = torch.zeros((B, 1), dtype=cdtype, device=device)
        QA: list[Tensor] = []
        QB: list[Tensor] = []
        pow_r = torch.ones_like(r_i)
        for p in range(5):
            QA.append(torch.cat([zeros_col, torch.cumsum(A_i * pow_r, dim=-1)], dim=-1))
            if p < 4:
                QB.append(torch.cat([zeros_col, torch.cumsum(B_loc_i * pow_r, dim=-1)], dim=-1))
            pow_r = pow_r * r_i

        q_m1 = r_i + 1.0
        q_0 = r_i
        q_p1 = r_i - 1.0

        diag_shift = (
            _diag_wing_bwd_tile(P, L1, M_L, q_m1, -1.0, c1, c2_tilde, mu_minus_z)
            + _diag_wing_bwd_tile(P, M_L, L2, q_0, -1.0, c1, c2_tilde, mu_minus_z)
            + _diag_wing_bwd_tile(P, R2, M_R, q_0, +1.0, c1, c2_tilde, mu_minus_z)
            + _diag_wing_bwd_tile(P, M_R, R1, q_p1, +1.0, c1, c2_tilde, mu_minus_z)
        )
        JT_kk = gam + c1 + diag_shift

        off_core = (torch.gather(QA[0], 1, R2) - torch.gather(QA[0], 1, L2)) - A_i
        off_wings = (
            _off_wing_bwd_tile(QA, QB, L1, M_L, q_m1, -1.0)
            + _off_wing_bwd_tile(QA, QB, M_L, L2, q_0, -1.0)
            + _off_wing_bwd_tile(QA, QB, R2, M_R, q_0, +1.0)
            + _off_wing_bwd_tile(QA, QB, M_R, R1, q_p1, +1.0)
        )

        grad_sorted = torch.where(
            valid_sorted,
            JT_kk * u_sorted + off_core + off_wings,
            torch.zeros_like(u_sorted),
        )
        grad_s = torch.empty_like(grad_out_2d)
        grad_s.scatter_(1, asc_order, grad_sorted)

    grad_eta: Tensor | None = None
    if needs_eta_grad and d_eta_sorted is not None:
        grad_eta = torch.empty_like(grad_out_2d)
        grad_eta.scatter_(1, asc_order, d_eta_sorted)

    return grad_s, grad_eta


class _ContractionScanFn(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx,
        s_2d: Tensor,
        eta_2d: Tensor,
        h: float,
        vmask_2d: Tensor | None,
    ) -> tuple[Tensor, Tensor, Tensor]:
        out, asc_order, n_valid, saved = _contraction_scan_forward_impl(s_2d, eta_2d, h, vmask_2d)
        ctx.save_for_backward(s_2d, eta_2d, *saved)
        ctx.h = h
        ctx.vmask_2d = vmask_2d
        # Mark integer auxiliary outputs non-differentiable
        ctx.mark_non_differentiable(asc_order, n_valid)
        return out, asc_order, n_valid

    @staticmethod
    def backward(ctx, grad_out_2d: Tensor, _grad_order: Tensor | None, _grad_nvalid: Tensor | None):
        s_2d, eta_2d, *saved = ctx.saved_tensors
        h = ctx.h
        vmask_2d = ctx.vmask_2d
        needs_s, needs_eta = ctx.needs_input_grad[0], ctx.needs_input_grad[1]

        if torch.is_grad_enabled() and (needs_s or needs_eta):
            # Higher-order autograd path (keep graph connected to s_2d, eta_2d, grad_out_2d)
            with torch.enable_grad():
                y_ref = contraction_reference(s_2d, eta_2d, h, valid_mask=vmask_2d)
                targets = []
                if needs_s:
                    targets.append(s_2d)
                if needs_eta:
                    targets.append(eta_2d)
                grads = torch.autograd.grad(
                    y_ref,
                    targets,
                    grad_outputs=grad_out_2d,
                    create_graph=True,
                )
            it = iter(grads)
            gs = next(it) if needs_s else None
            ge = next(it) if needs_eta else None
            return gs, ge, None, None

        gs, ge = _contraction_scan_backward_impl(grad_out_2d, tuple(saved), h, needs_s, needs_eta)
        return gs, ge, None, None


def contraction_scan(
    scores: Tensor,
    eta: Tensor | float,
    h: float,
    valid_mask: Tensor | None = None,
) -> tuple[Tensor, Tensor | None, Tensor | None]:
    """
    O(N log N) forward / O(N) backward exact integer-tile contraction along last dim.

    Returns (s_tilde, asc_order, n_valid) where asc_order has shape (*batch, N)
    and n_valid has shape (*batch, 1) when scan is executed (or (None, None) on eta==0 shortcut).
    """
    orig_dtype = scores.dtype
    orig_shape = scores.shape
    N = orig_shape[-1]

    vmask = valid_mask.bool().expand_as(scores) if valid_mask is not None else None

    if isinstance(eta, (int, float)) and eta == 0.0:
        out = torch.where(vmask, scores, torch.zeros_like(scores)) if vmask is not None else scores
        return out, None, None

    # Use float64 internally for 5th/6th-order polynomial moment accumulation to eliminate
    # catastrophic cancellation in float32/amp modes while preserving exact autograd casts.
    scan_dtype = torch.float64
    s_2d = scores.to(dtype=scan_dtype).reshape(-1, N)
    B = s_2d.shape[0]

    if isinstance(eta, Tensor):
        eta_expanded = eta.to(dtype=scan_dtype, device=s_2d.device).expand(orig_shape[:-1] + (1,))
        eta_2d = eta_expanded.reshape(B, 1)
    else:
        eta_2d = torch.full((B, 1), float(eta), dtype=scan_dtype, device=s_2d.device)

    vmask_2d = vmask.reshape(B, N) if vmask is not None else None

    out_2d, asc_order_2d, n_valid_2d = _ContractionScanFn.apply(s_2d, eta_2d, float(h), vmask_2d)

    out = out_2d.reshape(orig_shape).to(dtype=orig_dtype)
    asc_order = asc_order_2d.reshape(orig_shape)
    n_valid = n_valid_2d.reshape(orig_shape[:-1] + (1,))
    return out, asc_order, n_valid


__all__ = ["contraction_scan"]
