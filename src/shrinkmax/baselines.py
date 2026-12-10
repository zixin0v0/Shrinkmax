"""Reference and differentiable baseline attention normalizers."""
from __future__ import annotations

import math

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch import Tensor

from ._ops import (
    _autocast_output_dtype,
    _prepare_mask_from_arg,
    _prepare_valid_mask_pytorch,
    shrinkmax,
    tsallis_normalize,
)
from .backends.kernel import compute_dtype, flattop_kernel
from .backends.scan import (
    _compute_tile_pointers,
    _core_fwd_tile,
    _diag_wing_bwd_tile,
    _off_wing_bwd_tile,
    _wing_fwd_tile,
)

try:
    import triton
    import triton.language as tl

    _TRITON_AVAILABLE = True
except ImportError:
    triton = None  # type: ignore[assignment]
    tl = None  # type: ignore[assignment]
    _TRITON_AVAILABLE = False


# ---------------------------------------------------------------------------
# Basic Functional Baselines
# ---------------------------------------------------------------------------


def softmax_norm(scores: Tensor, dim: int = -1, mask: Tensor | None = None, is_causal: bool = False) -> Tensor:
    return tsallis_normalize(scores, alpha=1.0, dim=dim, mask=mask, is_causal=is_causal)


def diffmax_norm(
    scores: Tensor,
    alpha: float = 0.5,
    dim: int = -1,
    mask: Tensor | None = None,
    is_causal: bool = False,
    n_iter: int | None = None,
) -> Tensor:
    if not (0.0 < alpha < 1.0):
        raise ValueError(f"alpha-Diffmax requires 0 < alpha < 1, got {alpha!r}")
    return tsallis_normalize(scores, alpha=alpha, dim=dim, mask=mask, is_causal=is_causal, n_iter=n_iter)


def entmax_norm(
    scores: Tensor,
    alpha: float = 1.5,
    dim: int = -1,
    mask: Tensor | None = None,
    is_causal: bool = False,
    n_iter: int | None = None,
) -> Tensor:
    if alpha <= 1.0:
        raise ValueError(f"sparse entmax requires alpha > 1, got {alpha!r}")
    return tsallis_normalize(scores, alpha=alpha, dim=dim, mask=mask, is_causal=is_causal, n_iter=n_iter)


def sparsemax_norm(scores: Tensor, dim: int = -1, mask: Tensor | None = None, is_causal: bool = False) -> Tensor:
    return tsallis_normalize(scores, alpha=2.0, dim=dim, mask=mask, is_causal=is_causal)


def asentmax_norm(
    scores: Tensor,
    alpha: float = 1.5,
    delta: float = 1.0,
    beta_scale: float = 0.5,
    gamma: float = 1.0,
    dim: int = -1,
    mask: Tensor | None = None,
    is_causal: bool = False,
) -> Tensor:
    """
    Adaptive-Scalable Entmax (ASEntmax, arXiv:2506.16640):
        rho_alpha((delta + beta_scale * (log N)^gamma) * s).
    """
    real_dim = dim if dim >= 0 else scores.ndim + dim
    N = scores.shape[real_dim]
    temp = delta + beta_scale * (math.log(max(N, 2)) ** gamma)
    return tsallis_normalize(scores * temp, alpha=alpha, dim=dim, mask=mask, is_causal=is_causal)


# ---------------------------------------------------------------------------
# GPU-Differentiable Harmonic OWL / Sparse-OWL via PAV Duality (Lemma 3.2)
# ---------------------------------------------------------------------------

if _TRITON_AVAILABLE:

    @triton.jit
    def _pav_decreasing_fwd_kernel(
        Z_ptr,
        Nvalid_ptr,
        U_ptr,
        Bid_ptr,
        Blen_ptr,
        Ssum_ptr,
        Scnt_ptr,
        Sstart_ptr,
        stride_m: tl.constexpr,
        N: tl.constexpr,
    ):
        """O(N) exact decreasing Pool-Adjacent-Violators per row (supports fp32 & fp64)."""
        m = tl.program_id(0)
        nv = tl.load(Nvalid_ptr + m)
        row_off = m * stride_m

        top = -1
        for j in range(0, N):
            if j < nv:
                val = tl.load(Z_ptr + row_off + j)
                top += 1
                tl.store(Ssum_ptr + row_off + top, val)
                tl.store(Scnt_ptr + row_off + top, 1)
                tl.store(Sstart_ptr + row_off + top, j)

                merging = 1
                while (top > 0) & (merging == 1):
                    s_prev = tl.load(Ssum_ptr + row_off + (top - 1))
                    c_prev = tl.load(Scnt_ptr + row_off + (top - 1))
                    s_cur = tl.load(Ssum_ptr + row_off + top)
                    c_cur = tl.load(Scnt_ptr + row_off + top)
                    if s_prev * c_cur <= s_cur * c_prev:
                        tl.store(Ssum_ptr + row_off + (top - 1), s_prev + s_cur)
                        tl.store(Scnt_ptr + row_off + (top - 1), c_prev + c_cur)
                        top -= 1
                    else:
                        merging = 0

        n_blocks = top + 1
        b = 0
        c_b = 0
        end_b = 0
        mean_b = tl.load(Z_ptr + row_off) * 0.0
        if n_blocks > 0:
            c_b = tl.load(Scnt_ptr + row_off)
            end_b = tl.load(Sstart_ptr + row_off) + c_b
            mean_b = tl.load(Ssum_ptr + row_off) / c_b

        for k in range(0, N):
            if k < nv:
                if (k >= end_b) & (b + 1 < n_blocks):
                    b += 1
                    c_b = tl.load(Scnt_ptr + row_off + b)
                    end_b = tl.load(Sstart_ptr + row_off + b) + c_b
                    mean_b = tl.load(Ssum_ptr + row_off + b) / c_b
                tl.store(U_ptr + row_off + k, mean_b)
                tl.store(Bid_ptr + row_off + k, b)
                tl.store(Blen_ptr + row_off + k, c_b)
            else:
                tl.store(U_ptr + row_off + k, 0.0)
                tl.store(Bid_ptr + row_off + k, k)
                tl.store(Blen_ptr + row_off + k, 1)


def _pav_decreasing_cpu(z_2d: Tensor, n_valid: Tensor) -> tuple[Tensor, Tensor, Tensor]:
    """Exact O(N) decreasing PAV on CPU returning (u_2d, block_id, block_len)."""
    M, N = z_2d.shape
    u_out = torch.zeros_like(z_2d)
    bid_out = torch.arange(N, dtype=torch.int32).unsqueeze(0).expand(M, N).clone()
    blen_out = torch.ones((M, N), dtype=torch.int32)

    z_list = z_2d.detach().cpu().tolist()
    nv_list = n_valid.detach().cpu().tolist()
    for m in range(M):
        nv = int(nv_list[m])
        if nv <= 0:
            continue
        row = z_list[m]
        blocks: list[list[float]] = []  # [sum, cnt, start]
        for j in range(nv):
            blocks.append([float(row[j]), 1, j])
            while len(blocks) >= 2 and blocks[-2][0] * blocks[-1][1] <= blocks[-1][0] * blocks[-2][1]:
                blocks[-2][0] += blocks[-1][0]
                blocks[-2][1] += blocks[-1][1]
                blocks.pop()
        for b_idx, (s_val, cnt, start) in enumerate(blocks):
            c_int = int(cnt)
            st_int = int(start)
            mean_val = s_val / c_int
            u_out[m, st_int : st_int + c_int] = mean_val
            bid_out[m, st_int : st_int + c_int] = b_idx
            blen_out[m, st_int : st_int + c_int] = c_int

    return u_out, bid_out.to(device=z_2d.device), blen_out.to(device=z_2d.device)


def _pav_decreasing_forward(z_2d: Tensor, n_valid: Tensor) -> tuple[Tensor, Tensor, Tensor]:
    if z_2d.is_cuda and _TRITON_AVAILABLE:
        M, N = z_2d.shape
        z_c = z_2d.contiguous()
        nv_i32 = n_valid.to(dtype=torch.int32, device=z_c.device).contiguous()
        u_2d = torch.empty_like(z_c)
        bid = torch.empty((M, N), dtype=torch.int32, device=z_c.device)
        blen = torch.empty((M, N), dtype=torch.int32, device=z_c.device)
        ssum = torch.empty_like(z_c)
        scnt = torch.empty((M, N), dtype=torch.int32, device=z_c.device)
        sstart = torch.empty((M, N), dtype=torch.int32, device=z_c.device)
        _pav_decreasing_fwd_kernel[(M,)](
            z_c,
            nv_i32,
            u_2d,
            bid,
            blen,
            ssum,
            scnt,
            sstart,
            stride_m=N,
            N=N,
            num_warps=1,
        )
        return u_2d, bid, blen
    return _pav_decreasing_cpu(z_2d, n_valid)


class _PAVDecreasingFn(torch.autograd.Function):
    @staticmethod
    def forward(ctx, z_2d: Tensor, n_valid: Tensor) -> Tensor:
        u_2d, block_id, block_len = _pav_decreasing_forward(z_2d, n_valid)
        ctx.save_for_backward(block_id, block_len, n_valid)
        ctx.N = z_2d.shape[1]
        return u_2d

    @staticmethod
    def backward(ctx, grad_u: Tensor):
        block_id, block_len, n_valid = ctx.saved_tensors
        N = ctx.N
        idx = torch.arange(N, device=grad_u.device).unsqueeze(0)
        valid = idx < n_valid.unsqueeze(1)
        g_valid = torch.where(valid, grad_u, torch.zeros_like(grad_u))
        bid_l = block_id.long()
        block_sum = torch.zeros_like(g_valid).scatter_add_(1, bid_l, g_valid)
        g_z = torch.gather(block_sum, 1, bid_l) / block_len.to(dtype=grad_u.dtype).clamp(min=1)
        g_z = torch.where(valid, g_z, torch.zeros_like(g_z))
        return g_z, None


def harmonic_owl_norm(
    scores: Tensor,
    lam: float = 1.0,
    alpha: float = 1.0,
    dim: int = -1,
    mask: Tensor | None = None,
    is_causal: bool = False,
) -> Tensor:
    """
    GPU-differentiable Harmonic OWL / Sparse-OWL variational normalizer via Lemma 3.2 PAV duality:
        rho_{alpha, w}(s) = Pi^{-1} rho_alpha(PAV_desc(s_desc - w)),
    where w_r = lam * sum_{q=r+1}^K (1/q) over K = n_valid entries in each row.
    """
    if lam < 0.0:
        raise ValueError(f"Harmonic OWL requires lam >= 0, got {lam!r}")
    out_dtype = _autocast_output_dtype(scores)
    cdtype = compute_dtype(scores.dtype)
    real_dim = dim if dim >= 0 else scores.ndim + dim
    s_moved = scores.movedim(real_dim, -1).to(dtype=cdtype)
    orig_shape = s_moved.shape
    N = orig_shape[-1]
    M = s_moved[..., 0].numel()
    s_2d = s_moved.reshape(M, N)

    vmask = _prepare_valid_mask_pytorch(s_moved, mask, real_dim, is_causal)
    if vmask is not None:
        vmask_2d = vmask.reshape(M, N)
        n_valid = vmask_2d.sum(dim=-1, dtype=torch.int32)
        s_sort_in = torch.where(vmask_2d, s_2d, torch.full_like(s_2d, float("-inf")))
    else:
        n_valid = torch.full((M,), N, dtype=torch.int32, device=s_2d.device)
        s_sort_in = s_2d

    s_desc, order = torch.sort(s_sort_in, dim=-1, descending=True)
    idx_arange = torch.arange(N, device=s_2d.device).unsqueeze(0)
    valid_sorted = idx_arange < n_valid.unsqueeze(1)

    # Harmonic weights w_{m, r} = lam * (H_{K_m} - H_r)
    inv_r = 1.0 / torch.arange(1, N + 1, dtype=cdtype, device=s_2d.device)
    H = torch.cat([torch.zeros((1,), dtype=cdtype, device=s_2d.device), torch.cumsum(inv_r, dim=0)], dim=0)
    H_K = H[n_valid.long()].unsqueeze(1)
    H_r = H[:N].unsqueeze(0)
    w = lam * torch.where(valid_sorted, H_K - H_r, torch.zeros_like(s_desc))

    # Avoid inf - inf on invalid slots
    z_in = torch.where(valid_sorted, s_desc - w, torch.zeros_like(s_desc))
    z_pav = _PAVDecreasingFn.apply(z_in, n_valid)
    p_desc = tsallis_normalize(z_pav, alpha=alpha, dim=-1, mask=valid_sorted if vmask is not None else None)

    p_2d = torch.zeros_like(p_desc).scatter(1, order, p_desc)
    return p_2d.reshape(orig_shape).movedim(-1, real_dim).to(dtype=out_dtype)


class HarmonicOWLModule(nn.Module):
    """Differentiable nn.Module wrapper for Harmonic OWL (alpha=1) and Sparse-OWL (alpha=2)."""

    def __init__(self, lam: float = 1.0, alpha: float = 1.0, dim: int = -1) -> None:
        super().__init__()
        if lam < 0.0:
            raise ValueError(f"lam must be >= 0, got {lam!r}")
        if alpha <= 0.0:
            raise ValueError(f"alpha must be > 0, got {alpha!r}")
        self.lam = float(lam)
        self.alpha = float(alpha)
        self.dim = int(dim)

    def forward(self, scores: Tensor, mask: Tensor | None = None, is_causal: bool = False) -> Tensor:
        return harmonic_owl_norm(scores, lam=self.lam, alpha=self.alpha, dim=self.dim, mask=mask, is_causal=is_causal)

    def extra_repr(self) -> str:
        return f"lam={self.lam}, alpha={self.alpha}, dim={self.dim}"


# ---------------------------------------------------------------------------
# Learnable 1D / Adaptive-Scalable / Ablation Modules
# ---------------------------------------------------------------------------


def _inv_softplus_scalar(y: float) -> float:
    y_clamped = max(float(y), 1e-6)
    return y_clamped if y_clamped > 20.0 else math.log(math.expm1(y_clamped))


def _align_head_param(param: Tensor, scores_moved: Tensor) -> Tensor:
    """Broadcast (1, num_heads, 1, 1) parameter cleanly onto 3D/4D+ scores_moved."""
    if param.ndim == 0:
        return param
    if scores_moved.ndim == param.ndim:
        return param
    if scores_moved.ndim == 3 and param.ndim == 4 and param.shape[-1] == 1:
        return param.squeeze(-1)
    return param


class ASSMaxModule(nn.Module):
    """
    Adaptive-Scalable Tsallis attention (Vasylenko et al., ICLR 2026):
        z |-> rho_alpha((delta_h + beta_h * (log N_valid)^{gamma_h}) * z).
    """

    def __init__(
        self,
        num_heads: int | None = None,
        alpha: float = 1.0,
        dim: int = -1,
        delta_init: float = 1.0,
        beta_init: float = 0.1,
        gamma_init: float = 1.0,
    ) -> None:
        super().__init__()
        if alpha <= 0.0:
            raise ValueError(f"alpha must be > 0, got {alpha!r}")
        self.num_heads = num_heads
        self.alpha = float(alpha)
        self.dim = int(dim)
        shape = (1, num_heads, 1, 1) if num_heads is not None else ()
        self.delta = nn.Parameter(torch.full(shape, float(delta_init), dtype=torch.float32))
        self.beta = nn.Parameter(torch.full(shape, float(beta_init), dtype=torch.float32))
        self.raw_gamma = nn.Parameter(torch.full(shape, _inv_softplus_scalar(gamma_init), dtype=torch.float32))

    def forward(self, scores: Tensor, mask: Tensor | None = None, is_causal: bool = False) -> Tensor:
        out_dtype = _autocast_output_dtype(scores)
        cdtype = compute_dtype(scores.dtype)
        real_dim = self.dim if self.dim >= 0 else scores.ndim + self.dim
        scores_moved = scores.movedim(real_dim, -1)
        N = scores_moved.shape[-1]

        if mask is None and is_causal:
            if scores_moved.ndim < 2:
                raise ValueError(f"is_causal=True requires scores.ndim >= 2, got {scores_moved.ndim}")
            L_q = scores_moved.shape[-2]
            n_valid = torch.arange(1, L_q + 1, device=scores_moved.device, dtype=torch.long).clamp(max=N)
            n_valid = n_valid.view(*([1] * (scores_moved.ndim - 2)), L_q, 1)
            vmask = None
        else:
            vmask = _prepare_valid_mask_pytorch(scores_moved, mask, real_dim, is_causal)
            n_valid = vmask.sum(dim=-1, keepdim=True) if vmask is not None else torch.full(
                (1,) * scores_moved.ndim, N, device=scores_moved.device, dtype=torch.long
            )

        n_valid_f = n_valid.to(dtype=cdtype)
        # Guard N_valid <= 1 to prevent log(1)^gamma gradient singularity
        safe_log_n = torch.log(n_valid_f.clamp(min=2.0))
        delta = _align_head_param(self.delta.to(dtype=cdtype), scores_moved)
        beta = _align_head_param(self.beta.to(dtype=cdtype), scores_moved)
        gamma = F.softplus(_align_head_param(self.raw_gamma.to(dtype=cdtype), scores_moved))
        log_pow = torch.where(n_valid > 1, safe_log_n.pow(gamma), torch.zeros_like(safe_log_n))
        scale = delta + beta * log_pow

        if vmask is not None:
            s_fin = torch.where(vmask, scores_moved.to(dtype=cdtype), torch.zeros_like(scores_moved, dtype=cdtype))
            scaled_scores = torch.where(vmask, s_fin * scale, torch.full_like(s_fin, float("-inf")))
        else:
            scaled_scores = scores_moved.to(dtype=cdtype) * scale
        out_moved = tsallis_normalize(
            scaled_scores,
            alpha=self.alpha,
            dim=-1,
            mask=vmask,
            is_causal=(is_causal and mask is None),
        )
        return out_moved.movedim(-1, real_dim).to(dtype=out_dtype)

    def extra_repr(self) -> str:
        return f"num_heads={self.num_heads}, alpha={self.alpha}, dim={self.dim}"


class ASEntmaxModule(ASSMaxModule):
    """Adaptive-Scalable Entmax (default alpha=1.5)."""

    def __init__(
        self,
        num_heads: int | None = None,
        alpha: float = 1.5,
        dim: int = -1,
        delta_init: float = 1.0,
        beta_init: float = 0.1,
        gamma_init: float = 1.0,
    ) -> None:
        super().__init__(
            num_heads=num_heads,
            alpha=alpha,
            dim=dim,
            delta_init=delta_init,
            beta_init=beta_init,
            gamma_init=gamma_init,
        )


class LearnableTsallis1DModule(nn.Module):
    """
    1D learnable Tsallis baseline (1p/head or 2p/head with per-head inverse temperature tau_h).
    Calls the exact same Tsallis CUDA kernel path as Shrinkmax(eta=0) for zero implementation bias.
    """

    def __init__(
        self,
        num_heads: int | None = None,
        alpha_init: float = 1.25,
        learnable_temp: bool = True,
        tau_init: float = 1.0,
        dim: int = -1,
        alpha_min: float = 1e-3,
    ) -> None:
        super().__init__()
        if alpha_init <= alpha_min:
            raise ValueError(f"alpha_init ({alpha_init}) must exceed alpha_min ({alpha_min})")
        if tau_init <= 0.0:
            raise ValueError(f"tau_init must be > 0, got {tau_init!r}")
        self.num_heads = num_heads
        self.learnable_temp = bool(learnable_temp)
        self.dim = int(dim)
        self.alpha_min = float(alpha_min)

        shape = (1, num_heads, 1, 1) if num_heads is not None else ()
        self.raw_alpha = nn.Parameter(torch.full(shape, _inv_softplus_scalar(alpha_init - alpha_min), dtype=torch.float32))
        if self.learnable_temp:
            self.raw_tau = nn.Parameter(torch.full(shape, _inv_softplus_scalar(tau_init), dtype=torch.float32))
        else:
            self.register_parameter("raw_tau", None)

    def current_params(self) -> tuple[Tensor, Tensor | None]:
        alpha = self.alpha_min + F.softplus(self.raw_alpha)
        tau = F.softplus(self.raw_tau) if self.raw_tau is not None else None
        return alpha, tau

    def forward(self, scores: Tensor, mask: Tensor | None = None, is_causal: bool = False) -> Tensor:
        out_dtype = _autocast_output_dtype(scores)
        cdtype = compute_dtype(scores.dtype)
        real_dim = self.dim if self.dim >= 0 else scores.ndim + self.dim
        scores_moved = scores.movedim(real_dim, -1)
        alpha, tau = self.current_params()
        alpha_b = _align_head_param(alpha.to(dtype=cdtype), scores_moved)
        mask_bool = _prepare_mask_from_arg(scores_moved, mask, real_dim)
        if tau is not None:
            tau_b = _align_head_param(tau.to(dtype=cdtype), scores_moved)
            s_c = scores_moved.to(dtype=cdtype)
            finite_mask = s_c > -1e30
            if mask_bool is not None:
                finite_mask = finite_mask & mask_bool
            s_fin = torch.where(finite_mask, s_c, torch.zeros_like(s_c))
            scaled_moved = torch.where(finite_mask, s_fin * tau_b, torch.full_like(s_fin, float("-inf")))
        else:
            scaled_moved = scores_moved.to(dtype=cdtype)
        out_moved = tsallis_normalize(scaled_moved, alpha=alpha_b, dim=-1, mask=mask_bool, is_causal=is_causal)
        return out_moved.movedim(-1, real_dim).to(dtype=out_dtype)

    def extra_repr(self) -> str:
        return f"num_heads={self.num_heads}, learnable_temp={self.learnable_temp}, dim={self.dim}"


# ---------------------------------------------------------------------------
# Fixed-Contraction Ablation (Constant gamma_h without n_h scale adaptation)
# ---------------------------------------------------------------------------


def _fixed_contraction_reference(
    scores: Tensor, gamma: Tensor | float, h: float, valid_mask: Tensor | None = None
) -> Tensor:
    out_dtype = _autocast_output_dtype(scores)
    cdtype = compute_dtype(scores.dtype)
    s = scores.to(dtype=cdtype)
    diff = s.unsqueeze(-1) - s.unsqueeze(-2)
    K = flattop_kernel(diff / h)
    if valid_mask is not None:
        vm = valid_mask.bool().expand_as(s)
        K = torch.where(vm.unsqueeze(-2), K, torch.zeros_like(K))
        K = torch.where(vm.unsqueeze(-1), K, torch.zeros_like(K))
    n_h = K.sum(dim=-1)
    s_fin = torch.where(vm, s, torch.zeros_like(s)) if valid_mask is not None else s
    mu_h = (K @ s_fin.unsqueeze(-1)).squeeze(-1) / torch.clamp(n_h, min=1.0)
    gam = gamma.to(dtype=cdtype) if isinstance(gamma, Tensor) else float(gamma)
    out = mu_h + gam * (s_fin - mu_h)
    if valid_mask is not None:
        out = torch.where(vm, out, torch.zeros_like(out))
    return out.to(dtype=out_dtype)


def _fixed_contraction_scan_fwd(
    s_2d: Tensor, gamma_2d: Tensor, h: float, vmask_2d: Tensor | None
) -> tuple[Tensor, tuple[Tensor, ...]]:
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

    P: list[Tensor] = []
    zeros_col = torch.zeros((B, 1), dtype=cdtype, device=device)
    pow_r = torch.where(valid_sorted, torch.ones_like(r_i), torch.zeros_like(r_i))
    for _ in range(6):
        P.append(torch.cat([zeros_col, torch.cumsum(pow_r, dim=-1)], dim=-1))
        pow_r = pow_r * r_i

    q_m1 = r_i + 1.0
    q_0 = r_i
    q_p1 = r_i - 1.0

    c_a, d_a = _core_fwd_tile(P, L2, C1, q_m1)
    c_b, d_b = _core_fwd_tile(P, C1, C2, q_0)
    c_c, d_c = _core_fwd_tile(P, C2, R2, q_p1)

    wl_a, wdl_a = _wing_fwd_tile(P, L1, M_L, q_m1, -1.0)
    wl_b, wdl_b = _wing_fwd_tile(P, M_L, L2, q_0, -1.0)
    wr_a, wdr_a = _wing_fwd_tile(P, R2, M_R, q_0, +1.0)
    wr_b, wdr_b = _wing_fwd_tile(P, M_R, R1, q_p1, +1.0)

    nh = c_a + c_b + c_c + wl_a + wl_b + wr_a + wr_b
    nh_safe = torch.where(valid_sorted, torch.clamp(nh, min=1.0), torch.ones_like(nh))
    sum_wd = d_a + d_b + d_c + wdl_a + wdl_b + wdr_a + wdr_b
    mu_minus_z = torch.where(valid_sorted, sum_wd / nh_safe, torch.zeros_like(sum_wd))

    gam = torch.where(valid_sorted, gamma_2d.expand(B, N), torch.ones_like(nh))
    stilde_sorted = torch.where(
        valid_sorted,
        x_sorted + h * (1.0 - gam) * mu_minus_z,
        torch.zeros_like(x_sorted),
    )
    out = torch.empty_like(s_2d)
    out.scatter_(1, asc_order, stilde_sorted)

    saved = (
        r_i,
        asc_order,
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
        *P,
    )
    return out, saved


def _fixed_contraction_scan_bwd(
    grad_out_2d: Tensor,
    saved: tuple[Tensor, ...],
    h: float,
    needs_s_grad: bool,
    needs_gamma_grad: bool,
) -> tuple[Tensor | None, Tensor | None]:
    (
        r_i,
        asc_order,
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
        *P,
    ) = saved
    B, _ = r_i.shape
    cdtype = r_i.dtype
    device = r_i.device

    u_sorted = torch.where(valid_sorted, torch.gather(grad_out_2d, 1, asc_order), torch.zeros_like(r_i))

    grad_gamma: Tensor | None = None
    if needs_gamma_grad:
        # s_i - mu_h(s_i) = -h * mu_minus_z_i
        d_gam = torch.where(valid_sorted, -u_sorted * h * mu_minus_z, torch.zeros_like(u_sorted))
        grad_gamma = d_gam.sum(dim=-1, keepdim=True)

    grad_s: Tensor | None = None
    if needs_s_grad:
        c1 = (1.0 - gam) / nh_safe
        c2_tilde = torch.zeros_like(c1)
        mu_hat_r = r_i + mu_minus_z

        A_i = torch.where(valid_sorted, u_sorted * c1, torch.zeros_like(u_sorted))
        B_loc_i = torch.where(valid_sorted, -u_sorted * (c1 * mu_hat_r), torch.zeros_like(u_sorted))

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

    return grad_s, grad_gamma


class _FixedContractionScanFn(torch.autograd.Function):
    @staticmethod
    def forward(ctx, s_2d: Tensor, gamma_2d: Tensor, h: float, vmask_2d: Tensor | None) -> Tensor:
        out, saved = _fixed_contraction_scan_fwd(s_2d, gamma_2d, h, vmask_2d)
        ctx.save_for_backward(s_2d, gamma_2d, *saved)
        ctx.h = h
        ctx.vmask_2d = vmask_2d
        return out

    @staticmethod
    def backward(ctx, grad_out_2d: Tensor):
        s_2d, gamma_2d, *saved = ctx.saved_tensors
        needs_s, needs_g = ctx.needs_input_grad[0], ctx.needs_input_grad[1]
        if torch.is_grad_enabled() and (needs_s or needs_g):
            with torch.enable_grad():
                y_ref = _fixed_contraction_reference(s_2d, gamma_2d, ctx.h, valid_mask=ctx.vmask_2d)
                targets = []
                if needs_s:
                    targets.append(s_2d)
                if needs_g:
                    targets.append(gamma_2d)
                grads = torch.autograd.grad(y_ref, targets, grad_outputs=grad_out_2d, create_graph=True)
            it = iter(grads)
            return (next(it) if needs_s else None), (next(it) if needs_g else None), None, None
        gs, gg = _fixed_contraction_scan_bwd(grad_out_2d, tuple(saved), ctx.h, needs_s, needs_g)
        return gs, gg, None, None


class FixedContractionModule(nn.Module):
    """
    Non-scale-adaptive contraction ablation (2 params/head):
        s_tilde_i = mu_h(s_i; s) + gamma_h * (s_i - mu_h(s_i; s)), gamma_h in (0, 1)
        p = rho_{alpha_h}(s_tilde).
    """

    def __init__(
        self,
        num_heads: int | None = None,
        alpha_init: float = 1.25,
        gamma_init: float = 0.5,
        h: float = 0.5,
        dim: int = -1,
        alpha_min: float = 1e-3,
        learnable_gamma: bool = True,
    ) -> None:
        super().__init__()
        if alpha_init <= alpha_min:
            raise ValueError(f"alpha_init ({alpha_init}) must exceed alpha_min ({alpha_min})")
        if not (0.0 < gamma_init < 1.0):
            raise ValueError(f"gamma_init must be in (0, 1), got {gamma_init!r}")
        if h <= 0.0:
            raise ValueError(f"h must be > 0, got {h!r}")
        self.num_heads = num_heads
        self.h = float(h)
        self.dim = int(dim)
        self.alpha_min = float(alpha_min)
        self.learnable_gamma = bool(learnable_gamma)

        shape = (1, num_heads, 1, 1) if num_heads is not None else ()
        self.raw_alpha = nn.Parameter(torch.full(shape, _inv_softplus_scalar(alpha_init - alpha_min), dtype=torch.float32))
        if self.learnable_gamma:
            self.raw_gamma = nn.Parameter(torch.full(shape, math.log(gamma_init / (1.0 - gamma_init)), dtype=torch.float32))
            self.register_buffer("_fixed_gamma", None)
        else:
            self.register_parameter("raw_gamma", None)
            self.register_buffer("_fixed_gamma", torch.full(shape, float(gamma_init), dtype=torch.float32))

    def current_params(self) -> tuple[Tensor, Tensor]:
        alpha = self.alpha_min + F.softplus(self.raw_alpha)
        gamma = torch.sigmoid(self.raw_gamma) if self.raw_gamma is not None else self._fixed_gamma
        return gamma, alpha

    def forward(self, scores: Tensor, mask: Tensor | None = None, is_causal: bool = False) -> Tensor:
        out_dtype = _autocast_output_dtype(scores)
        cdtype = compute_dtype(scores.dtype)
        real_dim = self.dim if self.dim >= 0 else scores.ndim + self.dim
        scores_moved = scores.movedim(real_dim, -1)
        orig_shape = scores_moved.shape
        N = orig_shape[-1]
        M = scores_moved[..., 0].numel()

        gamma, alpha = self.current_params()
        gamma_b = _align_head_param(gamma, scores_moved)
        alpha_b = _align_head_param(alpha.to(dtype=cdtype), scores_moved)

        vmask = _prepare_valid_mask_pytorch(scores_moved, mask, real_dim, is_causal)
        s_comp = scores_moved.to(dtype=torch.float64)
        if vmask is None:
            s_max = s_comp.detach().max(dim=-1, keepdim=True).values
            s_centered = s_comp - s_max
            vmask_2d = None
        else:
            has_valid = vmask.any(dim=-1, keepdim=True)
            s_det = torch.where(vmask, s_comp.detach(), torch.full_like(s_comp, float("-inf")))
            s_max = torch.where(has_valid, s_det.max(dim=-1, keepdim=True).values, torch.zeros_like(s_comp[..., :1]))
            s_centered = torch.where(vmask, s_comp - s_max, torch.zeros_like(s_comp))
            vmask_2d = vmask.reshape(M, N)

        s_2d = s_centered.reshape(M, N)
        if gamma_b.ndim == 0:
            gamma_2d = gamma_b.to(dtype=torch.float64, device=s_2d.device).reshape(1, 1).expand(M, 1)
        else:
            gamma_2d = gamma_b.to(dtype=torch.float64, device=s_2d.device).expand(*orig_shape[:-1], 1).reshape(M, 1)

        s_tilde_2d = _FixedContractionScanFn.apply(s_2d, gamma_2d, self.h, vmask_2d)
        s_tilde = s_tilde_2d.reshape(orig_shape).to(dtype=cdtype)

        mask_bool = _prepare_mask_from_arg(scores_moved, mask, real_dim)
        out_moved = tsallis_normalize(s_tilde, alpha=alpha_b, dim=-1, mask=mask_bool, is_causal=is_causal)
        return out_moved.movedim(-1, real_dim).to(dtype=out_dtype)

    def extra_repr(self) -> str:
        return f"num_heads={self.num_heads}, h={self.h}, dim={self.dim}, learnable_gamma={self.learnable_gamma}"


class Shrinkmax2DTempModule(nn.Module):
    """
    Shrinkmax-2D + Per-Head Inverse Temperature (3 params/head ablation for A2):
        scores -> tau_h * scores -> Shrinkmax(beta_h, alpha_h, h),
    strictly nesting both Tsallis + Temperature (eta_h=0) and Shrinkmax-2D (tau_h=1).
    """

    def __init__(
        self,
        num_heads: int | None = None,
        beta_init: float = 0.5,
        alpha_init: float = 1.25,
        tau_init: float = 1.0,
        h: float = 0.5,
        dim: int = -1,
        compensated: bool = True,
    ) -> None:
        super().__init__()
        if tau_init <= 0.0:
            raise ValueError(f"tau_init must be > 0, got {tau_init!r}")
        from ._module import Shrinkmax

        self.num_heads = num_heads
        self.dim = int(dim)
        self.h = float(h)
        shape = (1, num_heads, 1, 1) if num_heads is not None else ()
        self.raw_tau = nn.Parameter(torch.full(shape, _inv_softplus_scalar(tau_init), dtype=torch.float32))
        self.shrinkmax_op = Shrinkmax(
            beta=beta_init,
            alpha=alpha_init,
            h=h,
            dim=-1,
            learnable=True,
            num_heads=num_heads,
            compensated=compensated,
        )

    def current_params(self) -> tuple[Tensor | float, Tensor | float, Tensor]:
        beta, alpha = self.shrinkmax_op.current_params()
        tau = F.softplus(self.raw_tau)
        return beta, alpha, tau

    def forward(self, scores: Tensor, mask: Tensor | None = None, is_causal: bool = False) -> Tensor:
        out_dtype = _autocast_output_dtype(scores)
        cdtype = compute_dtype(scores.dtype)
        real_dim = self.dim if self.dim >= 0 else scores.ndim + self.dim
        scores_moved = scores.movedim(real_dim, -1)
        tau = F.softplus(self.raw_tau)
        tau_b = _align_head_param(tau.to(dtype=cdtype), scores_moved)
        mask_bool = _prepare_mask_from_arg(scores_moved, mask, real_dim)
        s_c = scores_moved.to(dtype=cdtype)
        finite_mask = s_c > -1e30
        if mask_bool is not None:
            finite_mask = finite_mask & mask_bool
        s_fin = torch.where(finite_mask, s_c, torch.zeros_like(s_c))
        scaled_moved = torch.where(finite_mask, s_fin * tau_b, torch.full_like(s_fin, float("-inf")))
        out_moved = self.shrinkmax_op(scaled_moved, mask=mask_bool, is_causal=is_causal)
        return out_moved.movedim(-1, real_dim).to(dtype=out_dtype)

    def extra_repr(self) -> str:
        return f"num_heads={self.num_heads}, h={self.h}, dim={self.dim}"


# ---------------------------------------------------------------------------
# Softpick & Remaining Legacy Baselines
# ---------------------------------------------------------------------------


def softpick_norm(
    scores: Tensor,
    dim: int = -1,
    mask: Tensor | None = None,
    is_causal: bool = False,
    eps: float = 1e-6,
) -> Tensor:
    """
    Softpick non-simplex rectified attention normalizer (Zuhri et al., arXiv:2504.20966):
        p_i = ReLU(exp(s_i - m) - exp(-m)) / (sum_j |exp(s_j - m) - exp(-m)| + eps),
    where m = max(0, max_{valid j} s_j) keeps all exponentials in (0, 1].
    """
    out_dtype = _autocast_output_dtype(scores)
    cdtype = compute_dtype(scores.dtype)
    real_dim = dim if dim >= 0 else scores.ndim + dim
    s_m = scores.movedim(real_dim, -1).to(dtype=cdtype)

    vmask = _prepare_valid_mask_pytorch(s_m, mask, real_dim, is_causal)
    if vmask is not None:
        has_valid = vmask.any(dim=-1, keepdim=True)
        s_masked = torch.where(vmask, s_m, torch.full_like(s_m, float("-inf")))
        s_max = torch.where(has_valid, s_masked.max(dim=-1, keepdim=True).values, torch.zeros_like(s_m[..., :1]))
    else:
        s_max = s_m.max(dim=-1, keepdim=True).values

    m = torch.clamp(s_max.detach(), min=0.0)
    s_safe = torch.where(vmask, s_m, torch.full_like(s_m, float("-inf"))) if vmask is not None else s_m
    diff = torch.exp(s_safe - m) - torch.exp(-m)
    if vmask is not None:
        diff = torch.where(vmask, diff, torch.zeros_like(diff))
    num = torch.relu(diff)
    den = diff.abs().sum(dim=-1, keepdim=True) + eps * torch.exp(-m)
    out = num / den
    if vmask is not None:
        out = torch.where(vmask, out, torch.zeros_like(out))
    return out.movedim(-1, real_dim).to(dtype=out_dtype)


class SoftpickModule(nn.Module):
    """Differentiable nn.Module wrapper for Softpick."""

    def __init__(self, dim: int = -1, eps: float = 1e-6) -> None:
        super().__init__()
        self.dim = int(dim)
        self.eps = float(eps)

    def forward(self, scores: Tensor, mask: Tensor | None = None, is_causal: bool = False) -> Tensor:
        return softpick_norm(scores, dim=self.dim, mask=mask, is_causal=is_causal, eps=self.eps)


def uncompensated_shrinkmax(
    scores: Tensor,
    beta: float = 0.5,
    alpha: float = 2.0,
    h: float = 1.0,
    dim: int = -1,
    mask: Tensor | None = None,
    is_causal: bool = False,
) -> Tensor:
    """Ablation: Shrinkmax without the (alpha - 1) Tsallis compensation exponent (eta = beta)."""
    return shrinkmax(
        scores,
        beta=beta,
        alpha=alpha,
        h=h,
        dim=dim,
        mask=mask,
        is_causal=is_causal,
        compensated=False,
    )


def cbas_norm(
    scores: Tensor,
    beta: float = 0.5,
    kappa: float = 1.0,
    w: float = 0.5,
    dim: int = -1,
    mask: Tensor | None = None,
    is_causal: bool = False,
) -> Tensor:
    """
    Centered Band-Attenuated Softmax (C-BAS):
    top-band anchored at s_max - kappa with transition band width w.
    """
    real_dim = dim if dim >= 0 else scores.ndim + dim
    out_dtype = _autocast_output_dtype(scores)
    cdtype = compute_dtype(scores.dtype)
    s_m = scores.movedim(real_dim, -1).to(dtype=cdtype)

    if mask is not None or is_causal:
        vmask = _prepare_valid_mask_pytorch(s_m, mask, real_dim, is_causal)
    else:
        vmask = None

    s_safe = torch.where(vmask, s_m, torch.full_like(s_m, float("-inf"))) if vmask is not None else s_m
    has_valid = vmask.any(dim=-1, keepdim=True) if vmask is not None else torch.ones_like(s_m[..., :1], dtype=torch.bool)
    s_max = torch.where(has_valid, s_safe.max(dim=-1, keepdim=True).values, torch.zeros_like(s_m[..., :1]))

    tau2 = s_max - kappa
    tau1 = tau2 - w
    t = torch.clamp((s_safe - tau1) / w, min=0.0, max=1.0)
    omega = 3.0 * t * t - 2.0 * t * t * t
    if vmask is not None:
        omega = torch.where(vmask, omega, torch.zeros_like(omega))

    m_hat = torch.clamp(omega.sum(dim=-1, keepdim=True), min=1.0)
    s_fin = torch.where(vmask, s_m, torch.zeros_like(s_m)) if vmask is not None else s_m
    mu_hat = (omega * s_fin).sum(dim=-1, keepdim=True) / m_hat
    gamma = torch.pow(m_hat, -beta)
    F2 = mu_hat + gamma * (tau2 - mu_hat)
    S_slope = (F2 - tau1) / w

    F_val = torch.where(
        s_fin <= tau1,
        s_fin,
        torch.where(
            s_fin >= tau2,
            mu_hat + gamma * (s_fin - mu_hat),
            tau1 + S_slope * (s_fin - tau1),
        ),
    )
    out = softmax_norm(F_val, dim=-1, mask=vmask)
    return out.movedim(-1, real_dim).to(dtype=out_dtype)


def dasw_norm(
    scores: Tensor,
    beta: float = 0.5,
    h: float = 1.0,
    c0: float = 1.0,
    dim: int = -1,
) -> Tensor:
    """
    Density-Attenuated Score Warping (DASW) tent-kernel exact closed-form scan baseline
    for continuous-spectrum comparison.
    """
    out_dtype = _autocast_output_dtype(scores)
    cdtype = compute_dtype(scores.dtype)
    real_dim = dim if dim >= 0 else scores.ndim + dim
    s_m = scores.movedim(real_dim, -1).to(dtype=cdtype)
    orig_shape = s_m.shape
    N = orig_shape[-1]
    s_2d = s_m.reshape(-1, N)

    rows = []
    for row in s_2d.detach().cpu().tolist():
        order = sorted(range(N), key=lambda i: row[i])
        xs = [row[i] for i in order]
        events = sorted(set([x - h for x in xs] + xs + [x + h for x in xs]))

        def density_at(t: float) -> float:
            return sum(max(0.0, 1.0 - abs(t - x) / h) for x in xs)

        F_events = [0.0] * len(events)
        for k in range(len(events) - 1):
            a, b = events[k], events[k + 1]
            dx = b - a
            if dx <= 0.0:
                F_events[k + 1] = F_events[k]
                continue
            u0 = 1.0 + c0 * density_at(a)
            u1 = 1.0 + c0 * density_at(b)
            if abs(u1 - u0) < 1e-12:
                inc = dx * (u0 ** (-beta))
            elif abs(beta - 1.0) < 1e-12:
                inc = dx * (math.log(u1) - math.log(u0)) / (u1 - u0)
            else:
                inc = dx * ((u1 ** (1.0 - beta)) - (u0 ** (1.0 - beta))) / ((1.0 - beta) * (u1 - u0))
            F_events[k + 1] = F_events[k] + inc

        ev_map = {v: F_events[idx] for idx, v in enumerate(events)}
        F_row = [0.0] * N
        for i in range(N):
            F_row[i] = ev_map[row[i]]
        rows.append(F_row)

    F_tensor = torch.tensor(rows, dtype=cdtype, device=s_2d.device).reshape(orig_shape)
    out = torch.softmax(F_tensor, dim=-1)
    return out.movedim(-1, real_dim).to(dtype=out_dtype)


__all__ = [
    "softmax_norm",
    "diffmax_norm",
    "entmax_norm",
    "sparsemax_norm",
    "asentmax_norm",
    "harmonic_owl_norm",
    "HarmonicOWLModule",
    "ASSMaxModule",
    "ASEntmaxModule",
    "LearnableTsallis1DModule",
    "FixedContractionModule",
    "Shrinkmax2DTempModule",
    "softpick_norm",
    "SoftpickModule",
    "uncompensated_shrinkmax",
    "cbas_norm",
    "dasw_norm",
]
