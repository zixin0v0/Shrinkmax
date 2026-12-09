"""Functional API and PyTorch dispatcher registration for Shrinkmax."""
from __future__ import annotations

from typing import Callable, Literal

import torch
from torch import Tensor
from torch.library import custom_op, register_fake

from .backends import cpu as cpu_backend


ParamInput = "float | Tensor | Callable[[], float | Tensor]"
_SCALAR_CACHE: dict[tuple[float, torch.dtype, torch.device], Tensor] = {}


def _scalar_to_tensor_1d(value: float, dtype: torch.dtype, device: torch.device) -> Tensor:
    """Cached 1-element tensor for scalar parameters on hot CUDA call sites."""
    key = (value, dtype, device)
    cached = _SCALAR_CACHE.get(key)
    if cached is None:
        cached = torch.tensor([value], dtype=dtype, device=device)
        _SCALAR_CACHE[key] = cached
    return cached


def _autocast_output_dtype(scores: Tensor) -> torch.dtype:
    """Return active AMP autocast dtype if enabled, otherwise input dtype."""
    if scores.is_cuda and torch.is_autocast_enabled("cuda"):
        return torch.get_autocast_dtype("cuda")
    if scores.device.type == "cpu" and torch.is_autocast_enabled("cpu"):
        return torch.get_autocast_dtype("cpu")
    return scores.dtype


def _resolve_param(val: ParamInput, ref: Tensor) -> float | Tensor:
    if callable(val) and not isinstance(val, Tensor):
        val = val()
    if isinstance(val, Tensor):
        return val.to(device=ref.device)
    return float(val)


def _causal_bool_mask_2d(M: int, L_q: int, N: int, device: torch.device) -> Tensor:
    causal = torch.tril(torch.ones((L_q, N), dtype=torch.bool, device=device), diagonal=0)
    rep = M // L_q
    return causal.unsqueeze(0).expand(rep, L_q, N).reshape(M, N)


def _combine_mask_2d(
    valid_mask_2d: Tensor | None, is_causal: bool, M: int, L_q: int, N: int, device: torch.device
) -> Tensor | None:
    out = valid_mask_2d.bool() if valid_mask_2d is not None else None
    if is_causal:
        c = _causal_bool_mask_2d(M, L_q, N, device)
        out = c if out is None else (out & c)
    return out


# ---------------------------------------------------------------------------
# PyTorch Dispatcher Custom Ops (CPU defaults + Fake meta + CUDA kernels)
# ---------------------------------------------------------------------------

@custom_op("shrinkmax::fused_forward", mutates_args=())
def fused_forward_op(
    scores_2d: Tensor,
    eta_1d: Tensor,
    alpha_1d: Tensor,
    h: float,
    valid_mask_2d: Tensor | None,
    is_causal: bool,
    L_q: int,
    n_iter: int,
    ensure_sum_one: bool,
    save_stats: bool,
    alpha_mode: int,
) -> tuple[Tensor, Tensor, Tensor]:
    M, N = scores_2d.shape
    vmask = _combine_mask_2d(valid_mask_2d, is_causal, M, L_q, N, scores_2d.device)
    eta_2d = eta_1d.reshape(-1, 1) if eta_1d.numel() > 1 else eta_1d.reshape(1, 1)
    alpha_2d = alpha_1d.reshape(-1, 1) if alpha_1d.numel() > 1 else alpha_1d.reshape(1, 1)
    st = cpu_backend.contraction_reference(scores_2d, eta_2d, h, valid_mask=vmask)
    y = cpu_backend.tsallis_forward(st, alpha_2d, valid_mask=vmask, n_iter=n_iter, ensure_sum_one=ensure_sum_one)
    dummy = torch.empty((1,), dtype=torch.float32, device=scores_2d.device)
    return y, dummy, dummy


@register_fake("shrinkmax::fused_forward")
def _fused_forward_fake(
    scores_2d: Tensor,
    eta_1d: Tensor,
    alpha_1d: Tensor,
    h: float,
    valid_mask_2d: Tensor | None,
    is_causal: bool,
    L_q: int,
    n_iter: int,
    ensure_sum_one: bool,
    save_stats: bool,
    alpha_mode: int,
) -> tuple[Tensor, Tensor, Tensor]:
    y = torch.empty_like(scores_2d)
    if save_stats:
        ns = torch.empty_like(scores_2d, dtype=torch.float32)
        dd = torch.empty_like(scores_2d, dtype=torch.float32)
    else:
        ns = scores_2d.new_empty(1, dtype=torch.float32)
        dd = scores_2d.new_empty(1, dtype=torch.float32)
    return y, ns, dd


@custom_op("shrinkmax::fused_backward", mutates_args=())
def fused_backward_op(
    dY_2d: Tensor,
    Y_2d: Tensor,
    scores_2d: Tensor,
    n_safe_2d: Tensor,
    d_diff_2d: Tensor,
    eta_1d: Tensor,
    alpha_1d: Tensor,
    h: float,
    valid_mask_2d: Tensor | None,
    is_causal: bool,
    L_q: int,
    needs_s_grad: bool,
    needs_eta_grad: bool,
    needs_alpha_grad: bool,
    alpha_mode: int,
) -> tuple[Tensor, Tensor, Tensor]:
    raise RuntimeError("shrinkmax::fused_backward CPU path should use reference/scan autograd.")


@register_fake("shrinkmax::fused_backward")
def _fused_backward_fake(
    dY_2d: Tensor,
    Y_2d: Tensor,
    scores_2d: Tensor,
    n_safe_2d: Tensor,
    d_diff_2d: Tensor,
    eta_1d: Tensor,
    alpha_1d: Tensor,
    h: float,
    valid_mask_2d: Tensor | None,
    is_causal: bool,
    L_q: int,
    needs_s_grad: bool,
    needs_eta_grad: bool,
    needs_alpha_grad: bool,
    alpha_mode: int,
) -> tuple[Tensor, Tensor, Tensor]:
    M = scores_2d.shape[0]
    ds = torch.empty_like(scores_2d) if needs_s_grad else scores_2d.new_empty(0)
    de = scores_2d.new_empty(M, dtype=torch.float32) if needs_eta_grad else scores_2d.new_empty(0, dtype=torch.float32)
    da = scores_2d.new_empty(M, dtype=torch.float32) if needs_alpha_grad else scores_2d.new_empty(0, dtype=torch.float32)
    return ds, de, da


@custom_op("shrinkmax::scan_forward", mutates_args=())
def scan_forward_op(
    scores_2d: Tensor,
    eta_1d: Tensor,
    alpha_1d: Tensor,
    h: float,
    valid_mask_2d: Tensor | None,
    is_causal: bool,
    L_q: int,
    n_iter: int,
    ensure_sum_one: bool,
    save_stats: bool,
    alpha_mode: int,
) -> tuple[Tensor, Tensor, Tensor, Tensor, Tensor, Tensor, Tensor]:
    M, N = scores_2d.shape
    vmask = _combine_mask_2d(valid_mask_2d, is_causal, M, L_q, N, scores_2d.device)
    eta_2d = eta_1d.reshape(-1, 1) if eta_1d.numel() > 1 else eta_1d.reshape(1, 1)
    alpha_2d = alpha_1d.reshape(-1, 1) if alpha_1d.numel() > 1 else alpha_1d.reshape(1, 1)
    st, asc, nv = cpu_backend.contraction_scan(scores_2d, eta_2d, h, valid_mask=vmask)
    y = cpu_backend.tsallis_forward(
        st, alpha_2d, valid_mask=vmask, asc_order=asc, n_valid=nv, n_iter=n_iter, ensure_sum_one=ensure_sum_one
    )
    dummy_f = torch.empty((1,), dtype=torch.float32, device=scores_2d.device)
    dummy_i = torch.empty((1,), dtype=torch.int32, device=scores_2d.device)
    return y, dummy_f, dummy_i, dummy_i, dummy_i, dummy_f, dummy_f


@register_fake("shrinkmax::scan_forward")
def _scan_forward_fake(
    scores_2d: Tensor,
    eta_1d: Tensor,
    alpha_1d: Tensor,
    h: float,
    valid_mask_2d: Tensor | None,
    is_causal: bool,
    L_q: int,
    n_iter: int,
    ensure_sum_one: bool,
    save_stats: bool,
    alpha_mode: int,
) -> tuple[Tensor, Tensor, Tensor, Tensor, Tensor, Tensor, Tensor]:
    M, _ = scores_2d.shape
    y = torch.empty_like(scores_2d)
    if save_stats:
        xs = torch.empty_like(scores_2d, dtype=torch.float32)
        asc = torch.empty_like(scores_2d, dtype=torch.int32)
        nv = scores_2d.new_empty(M, dtype=torch.int32)
        bs = torch.empty_like(scores_2d, dtype=torch.int32)
        ns = torch.empty_like(scores_2d, dtype=torch.float32)
        mz = torch.empty_like(scores_2d, dtype=torch.float32)
    else:
        xs = scores_2d.new_empty(1, dtype=torch.float32)
        asc = scores_2d.new_empty(1, dtype=torch.int32)
        nv = scores_2d.new_empty(1, dtype=torch.int32)
        bs = scores_2d.new_empty(1, dtype=torch.int32)
        ns = scores_2d.new_empty(1, dtype=torch.float32)
        mz = scores_2d.new_empty(1, dtype=torch.float32)
    return y, xs, asc, nv, bs, ns, mz


@custom_op("shrinkmax::scan_backward", mutates_args=())
def scan_backward_op(
    dY_2d: Tensor,
    Y_2d: Tensor,
    x_sorted: Tensor,
    asc_i32: Tensor,
    n_valid: Tensor,
    b_sorted: Tensor,
    n_safe_sorted: Tensor,
    mu_mz_sorted: Tensor,
    eta_1d: Tensor,
    alpha_1d: Tensor,
    h: float,
    needs_s_grad: bool,
    needs_eta_grad: bool,
    needs_alpha_grad: bool,
    alpha_mode: int,
) -> tuple[Tensor, Tensor, Tensor]:
    raise RuntimeError("shrinkmax::scan_backward CPU path should use scan autograd.")


@register_fake("shrinkmax::scan_backward")
def _scan_backward_fake(
    dY_2d: Tensor,
    Y_2d: Tensor,
    x_sorted: Tensor,
    asc_i32: Tensor,
    n_valid: Tensor,
    b_sorted: Tensor,
    n_safe_sorted: Tensor,
    mu_mz_sorted: Tensor,
    eta_1d: Tensor,
    alpha_1d: Tensor,
    h: float,
    needs_s_grad: bool,
    needs_eta_grad: bool,
    needs_alpha_grad: bool,
    alpha_mode: int,
) -> tuple[Tensor, Tensor, Tensor]:
    M = Y_2d.shape[0]
    ds = torch.empty_like(Y_2d) if needs_s_grad else Y_2d.new_empty(0)
    de = Y_2d.new_empty(M, dtype=torch.float32) if needs_eta_grad else Y_2d.new_empty(0, dtype=torch.float32)
    da = Y_2d.new_empty(M, dtype=torch.float32) if needs_alpha_grad else Y_2d.new_empty(0, dtype=torch.float32)
    return ds, de, da


@custom_op("shrinkmax::tsallis_forward", mutates_args=())
def tsallis_forward_op(
    z_2d: Tensor,
    alpha_1d: Tensor,
    valid_mask_2d: Tensor | None,
    is_causal: bool,
    L_q: int,
    n_iter: int,
    ensure_sum_one: bool,
    alpha_mode: int,
) -> Tensor:
    M, N = z_2d.shape
    vmask = _combine_mask_2d(valid_mask_2d, is_causal, M, L_q, N, z_2d.device)
    alpha_2d = alpha_1d.reshape(-1, 1) if alpha_1d.numel() > 1 else alpha_1d.reshape(1, 1)
    return cpu_backend.tsallis_forward(z_2d, alpha_2d, valid_mask=vmask, n_iter=n_iter, ensure_sum_one=ensure_sum_one)


@register_fake("shrinkmax::tsallis_forward")
def _tsallis_forward_fake(
    z_2d: Tensor,
    alpha_1d: Tensor,
    valid_mask_2d: Tensor | None,
    is_causal: bool,
    L_q: int,
    n_iter: int,
    ensure_sum_one: bool,
    alpha_mode: int,
) -> Tensor:
    return torch.empty_like(z_2d)


@custom_op("shrinkmax::tsallis_backward", mutates_args=())
def tsallis_backward_op(
    Y_2d: Tensor,
    dY_2d: Tensor,
    alpha_1d: Tensor,
    valid_mask_2d: Tensor | None,
    is_causal: bool,
    L_q: int,
    needs_alpha_grad: bool,
    alpha_mode: int,
) -> tuple[Tensor, Tensor]:
    M, N = Y_2d.shape
    vmask = _combine_mask_2d(valid_mask_2d, is_causal, M, L_q, N, Y_2d.device)
    alpha_2d = alpha_1d.reshape(-1, 1) if alpha_1d.numel() > 1 else alpha_1d.reshape(1, 1)
    gz, ga = cpu_backend.tsallis_backward_2d(Y_2d, dY_2d, alpha_2d, vmask, True, needs_alpha_grad)
    if ga is None:
        ga = torch.empty((0,), dtype=Y_2d.dtype, device=Y_2d.device)
    else:
        ga = ga.squeeze(-1)
    return gz, ga


@register_fake("shrinkmax::tsallis_backward")
def _tsallis_backward_fake(
    Y_2d: Tensor,
    dY_2d: Tensor,
    alpha_1d: Tensor,
    valid_mask_2d: Tensor | None,
    is_causal: bool,
    L_q: int,
    needs_alpha_grad: bool,
    alpha_mode: int,
) -> tuple[Tensor, Tensor]:
    M = Y_2d.shape[0]
    dz = torch.empty_like(Y_2d)
    da = Y_2d.new_empty(M, dtype=torch.float32) if needs_alpha_grad else Y_2d.new_empty(0, dtype=torch.float32)
    return dz, da


# Optional CUDA Triton registration
_CUDA_AVAILABLE = False
try:
    from .backends import cuda as _cuda_backend

    if _cuda_backend.is_triton_available():
        _CUDA_AVAILABLE = True

        @fused_forward_op.register_kernel("cuda")
        def _fused_forward_cuda(
            scores_2d: Tensor,
            eta_1d: Tensor,
            alpha_1d: Tensor,
            h: float,
            valid_mask_2d: Tensor | None,
            is_causal: bool,
            L_q: int,
            n_iter: int,
            ensure_sum_one: bool,
            save_stats: bool,
            alpha_mode: int,
        ) -> tuple[Tensor, Tensor, Tensor]:
            return _cuda_backend.shrinkmax_fused_forward_triton(
                scores_2d, eta_1d, alpha_1d, h, valid_mask_2d, is_causal, L_q, n_iter, ensure_sum_one, save_stats, alpha_mode
            )

        @fused_backward_op.register_kernel("cuda")
        def _fused_backward_cuda(
            dY_2d: Tensor,
            Y_2d: Tensor,
            scores_2d: Tensor,
            n_safe_2d: Tensor,
            d_diff_2d: Tensor,
            eta_1d: Tensor,
            alpha_1d: Tensor,
            h: float,
            valid_mask_2d: Tensor | None,
            is_causal: bool,
            L_q: int,
            needs_s_grad: bool,
            needs_eta_grad: bool,
            needs_alpha_grad: bool,
            alpha_mode: int,
        ) -> tuple[Tensor, Tensor, Tensor]:
            return _cuda_backend.shrinkmax_fused_backward_triton(
                dY_2d,
                Y_2d,
                scores_2d,
                n_safe_2d,
                d_diff_2d,
                eta_1d,
                alpha_1d,
                h,
                valid_mask_2d,
                is_causal,
                L_q,
                needs_s_grad,
                needs_eta_grad,
                needs_alpha_grad,
                alpha_mode,
            )

        @scan_forward_op.register_kernel("cuda")
        def _scan_forward_cuda(
            scores_2d: Tensor,
            eta_1d: Tensor,
            alpha_1d: Tensor,
            h: float,
            valid_mask_2d: Tensor | None,
            is_causal: bool,
            L_q: int,
            n_iter: int,
            ensure_sum_one: bool,
            save_stats: bool,
            alpha_mode: int,
        ) -> tuple[Tensor, Tensor, Tensor, Tensor, Tensor, Tensor, Tensor]:
            return _cuda_backend.shrinkmax_scan_forward_triton(
                scores_2d, eta_1d, alpha_1d, h, valid_mask_2d, is_causal, L_q, n_iter, ensure_sum_one, save_stats, alpha_mode
            )

        @scan_backward_op.register_kernel("cuda")
        def _scan_backward_cuda(
            dY_2d: Tensor,
            Y_2d: Tensor,
            x_sorted: Tensor,
            asc_i32: Tensor,
            n_valid: Tensor,
            b_sorted: Tensor,
            n_safe_sorted: Tensor,
            mu_mz_sorted: Tensor,
            eta_1d: Tensor,
            alpha_1d: Tensor,
            h: float,
            needs_s_grad: bool,
            needs_eta_grad: bool,
            needs_alpha_grad: bool,
            alpha_mode: int,
        ) -> tuple[Tensor, Tensor, Tensor]:
            return _cuda_backend.shrinkmax_scan_backward_triton(
                dY_2d,
                Y_2d,
                x_sorted,
                asc_i32,
                n_valid,
                b_sorted,
                n_safe_sorted,
                mu_mz_sorted,
                eta_1d,
                alpha_1d,
                h,
                needs_s_grad,
                needs_eta_grad,
                needs_alpha_grad,
                alpha_mode,
            )

        @tsallis_forward_op.register_kernel("cuda")
        def _tsallis_forward_cuda(
            z_2d: Tensor,
            alpha_1d: Tensor,
            valid_mask_2d: Tensor | None,
            is_causal: bool,
            L_q: int,
            n_iter: int,
            ensure_sum_one: bool,
            alpha_mode: int,
        ) -> Tensor:
            return _cuda_backend.tsallis_forward_triton(
                z_2d, alpha_1d, valid_mask_2d, is_causal, L_q, n_iter, ensure_sum_one, alpha_mode
            )

        @tsallis_backward_op.register_kernel("cuda")
        def _tsallis_backward_cuda(
            Y_2d: Tensor,
            dY_2d: Tensor,
            alpha_1d: Tensor,
            valid_mask_2d: Tensor | None,
            is_causal: bool,
            L_q: int,
            needs_alpha_grad: bool,
            alpha_mode: int,
        ) -> tuple[Tensor, Tensor]:
            return _cuda_backend.tsallis_backward_triton(
                Y_2d, dY_2d, alpha_1d, valid_mask_2d, is_causal, L_q, needs_alpha_grad, alpha_mode
            )
except ImportError:
    _cuda_backend = None  # type: ignore[assignment]


from . import _autograd  # noqa: F401, E402 -- register autograd handlers


# ---------------------------------------------------------------------------
# Input / Mask Helpers & Public API
# ---------------------------------------------------------------------------

def _prepare_mask_from_arg(
    scores_moved: Tensor,
    mask: Tensor | None,
    dim: int,
) -> Tensor | None:
    """Convert user-provided `mask` (bool or additive float) into a boolean keep-mask aligned with `scores_moved`."""
    if mask is None:
        return None
    m = mask.to(device=scores_moved.device)
    if m.ndim == scores_moved.ndim:
        m = m.movedim(dim, -1)
    elif m.ndim < scores_moved.ndim:
        m = m.expand_as(scores_moved)
    else:
        raise ValueError(f"mask ndim ({m.ndim}) exceeds scores ndim ({scores_moved.ndim})")

    if m.dtype == torch.bool:
        return m.expand_as(scores_moved)
    return (torch.isfinite(m) & (m > -1e4)).expand_as(scores_moved)


def _prepare_valid_mask_pytorch(
    scores_moved: Tensor,
    mask: Tensor | None,
    dim: int,
    is_causal: bool,
) -> Tensor | None:
    """Build full boolean keep-mask for CPU / reference / scan backends (including causal and -inf entries)."""
    valid = _prepare_mask_from_arg(scores_moved, mask, dim)

    if is_causal:
        if scores_moved.ndim < 2:
            raise ValueError(f"is_causal=True requires scores.ndim >= 2, got {scores_moved.ndim}")
        L_q, L_k = scores_moved.shape[-2], scores_moved.shape[-1]
        causal = torch.tril(
            torch.ones((L_q, L_k), dtype=torch.bool, device=scores_moved.device),
            diagonal=0,
        )
        valid = causal.expand_as(scores_moved) if valid is None else (valid & causal)

    finite_keep = scores_moved > -1e30
    if not scores_moved.is_cuda:
        if not torch.all(finite_keep):
            valid = finite_keep if valid is None else (valid & finite_keep)
    else:
        valid = finite_keep if valid is None else (valid & finite_keep)

    return valid


def _broadcast_param_moved(
    param: float | Tensor,
    scores_moved: Tensor,
    dim: int,
) -> float | Tensor:
    if not isinstance(param, Tensor):
        return param
    if param.ndim == 0 or param.numel() == 1:
        return param
    if param.ndim == scores_moved.ndim:
        p_moved = param.movedim(dim, -1)
        target = list(scores_moved.shape[:-1]) + [1]
        return p_moved.expand(*target)
    target = list(scores_moved.shape[:-1]) + [1]
    return param.expand(*target)


def _param_to_1d(param: float | Tensor, scores_moved: Tensor, dtype: torch.dtype) -> Tensor:
    if isinstance(param, Tensor):
        p = param.to(dtype=dtype, device=scores_moved.device)
        if p.ndim == 0 or p.numel() == 1:
            return p.reshape(1)
        M = scores_moved[..., 0].numel()
        return p.expand(*scores_moved.shape[:-1], 1).reshape(M)
    return _scalar_to_tensor_1d(float(param), dtype, scores_moved.device)


def tsallis_normalize(
    scores: Tensor,
    alpha: ParamInput = 1.0,
    dim: int = -1,
    mask: Tensor | None = None,
    is_causal: bool = False,
    n_iter: int | None = None,
    ensure_sum_one: bool = True,
) -> Tensor:
    """
    Unified Tsallis normalization over the probability simplex for any alpha > 0.
    Recovers Softmax (alpha=1), 1.5-Entmax (alpha=1.5), Sparsemax (alpha=2),
    and alpha-Diffmax (0 < alpha < 1).
    """
    out_dtype = _autocast_output_dtype(scores)
    real_dim = dim if dim >= 0 else scores.ndim + dim
    scores_moved = scores.movedim(real_dim, -1)
    N = scores_moved.shape[-1]

    a_val = _resolve_param(alpha, scores_moved)
    if isinstance(a_val, Tensor):
        if not a_val.is_cuda and torch.any(a_val <= 0):
            raise ValueError(f"alpha must be > 0, got min={a_val.detach().min().item():.4g}")
        a_moved: float | Tensor = _broadcast_param_moved(a_val, scores_moved, real_dim)
    else:
        if a_val <= 0.0:
            raise ValueError(f"alpha must be > 0, got {a_val!r}")
        a_moved = a_val

    can_triton = (
        _CUDA_AVAILABLE
        and scores_moved.is_cuda
        and cpu_backend.compute_dtype(scores_moved.dtype) == torch.float32
        and N <= _cuda_backend.MAX_TSALLIS_BLOCK_SIZE
        and not (isinstance(a_moved, Tensor) and a_moved.requires_grad and torch.is_grad_enabled() and scores_moved.dtype == torch.float64)
    )
    if can_triton:
        if is_causal and scores_moved.ndim < 2:
            raise ValueError(f"is_causal=True requires scores.ndim >= 2, got {scores_moved.ndim}")
        L_q = scores_moved.shape[-2] if is_causal else 1
        orig_moved_shape = scores_moved.shape
        M = scores_moved[..., 0].numel()
        s_2d = scores_moved.reshape(M, N)
        mask_bool = _prepare_mask_from_arg(scores_moved, mask, real_dim)
        mask_2d = mask_bool.reshape(M, N) if mask_bool is not None else None
        a_1d = _param_to_1d(a_moved, scores_moved, torch.float32)
        iters = n_iter if n_iter is not None else _cuda_backend.DEFAULT_CUDA_N_ITER
        alpha_mode = _cuda_backend.resolve_alpha_mode(a_moved if isinstance(a_moved, float) else None)
        y_2d = torch.ops.shrinkmax.tsallis_forward(
            s_2d, a_1d, mask_2d, is_causal, L_q, iters, ensure_sum_one, alpha_mode
        )
        out = y_2d.reshape(orig_moved_shape).movedim(-1, real_dim)
        return out if out.dtype == out_dtype else out.to(dtype=out_dtype)

    valid_mask = _prepare_valid_mask_pytorch(scores_moved, mask, real_dim, is_causal)
    out_moved = cpu_backend.tsallis_forward(
        scores_moved,
        a_moved,
        valid_mask=valid_mask,
        n_iter=n_iter,
        ensure_sum_one=ensure_sum_one,
    )
    return out_moved.movedim(-1, real_dim).to(dtype=out_dtype)


def shrinkmax(
    scores: Tensor,
    beta: ParamInput = 0.5,
    alpha: ParamInput = 2.0,
    h: float = 1.0,
    dim: int = -1,
    mask: Tensor | None = None,
    is_causal: bool = False,
    method: Literal["auto", "triton", "scan", "reference"] = "auto",
    n_iter: int | None = None,
    ensure_sum_one: bool = True,
    compensated: bool = True,
) -> Tensor:
    """
    Shrinkmax attention normalizer:
        T_{beta,alpha}(s)_i = mu_h(s_i; s) + (1 + n_h(s_i; s))^{-eta} (s_i - mu_h(s_i; s))
        p = rho_alpha(T_{beta,alpha}(s))
    with flat-top compactly supported C^1 log-concave kernel K(u) = (1 - 4(|u| - 1/2)_+^2)_+^2
    and Tsallis compensation exponent eta = beta + alpha - 1 >= 0 (if compensated=True)
    or eta = beta >= 0 (if compensated=False, for ablation).
    """
    if h <= 0.0:
        raise ValueError(f"bandwidth h must be > 0, got {h!r}")
    if method not in ("auto", "triton", "scan", "reference"):
        raise ValueError(f"method must be 'auto', 'triton', 'scan', or 'reference', got {method!r}")

    out_dtype = _autocast_output_dtype(scores)
    real_dim = dim if dim >= 0 else scores.ndim + dim
    scores_moved = scores.movedim(real_dim, -1)
    N = scores_moved.shape[-1]

    b_val = _resolve_param(beta, scores_moved)
    a_val = _resolve_param(alpha, scores_moved)

    if isinstance(a_val, Tensor):
        if not a_val.is_cuda and torch.any(a_val <= 0):
            raise ValueError(f"alpha must be > 0, got min={a_val.detach().min().item():.4g}")
        a_moved: float | Tensor = _broadcast_param_moved(a_val, scores_moved, real_dim)
    else:
        if a_val <= 0.0:
            raise ValueError(f"alpha must be > 0, got {a_val!r}")
        a_moved = a_val

    if isinstance(b_val, Tensor):
        b_moved: float | Tensor = _broadcast_param_moved(b_val, scores_moved, real_dim)
    else:
        b_moved = b_val

    cdtype = cpu_backend.compute_dtype(scores_moved.dtype)
    if isinstance(b_moved, Tensor) or isinstance(a_moved, Tensor):
        b_t = b_moved.to(dtype=cdtype) if isinstance(b_moved, Tensor) else _scalar_to_tensor_1d(float(b_moved), cdtype, scores_moved.device)
        a_t = a_moved.to(dtype=cdtype) if isinstance(a_moved, Tensor) else _scalar_to_tensor_1d(float(a_moved), cdtype, scores_moved.device)
        eta: float | Tensor = (b_t + a_t - 1.0) if compensated else b_t
        if not eta.is_cuda and torch.any(eta < -1e-12):
            raise ValueError(
                f"Admissible Shrinkmax requires eta >= 0, got min={eta.detach().min().item():.4g}"
            )
        eta = torch.clamp(eta, min=0.0)
    else:
        eta_val = (b_moved + a_moved - 1.0) if compensated else b_moved
        if eta_val < -1e-12:
            raise ValueError(
                f"Admissible Shrinkmax requires eta = beta + alpha - 1 >= 0, got eta={eta_val:.4g}"
            )
        eta = 0.0 if eta_val <= 0.0 else eta_val

    use_triton = (
        method in ("auto", "triton")
        and _CUDA_AVAILABLE
        and scores_moved.is_cuda
        and cdtype == torch.float32
    )
    if method == "triton" and not use_triton:
        raise RuntimeError(
            "method='triton' requires a CUDA tensor in float16/bfloat16/float32 with Triton available."
        )

    if use_triton:
        if is_causal and scores_moved.ndim < 2:
            raise ValueError(f"is_causal=True requires scores.ndim >= 2, got {scores_moved.ndim}")
        L_q = scores_moved.shape[-2] if is_causal else 1
        orig_moved_shape = scores_moved.shape
        M = scores_moved[..., 0].numel()
        s_2d = scores_moved.reshape(M, N)

        mask_bool = _prepare_mask_from_arg(scores_moved, mask, real_dim)
        mask_2d = mask_bool.reshape(M, N) if mask_bool is not None else None

        eta_1d = _param_to_1d(eta, scores_moved, torch.float32)
        alpha_1d = _param_to_1d(a_moved, scores_moved, torch.float32)
        iters = n_iter if n_iter is not None else _cuda_backend.DEFAULT_CUDA_N_ITER
        alpha_mode = _cuda_backend.resolve_alpha_mode(a_moved if isinstance(a_moved, float) else None)
        save_stats = torch.is_grad_enabled() and any(
            isinstance(t, Tensor) and t.requires_grad for t in (s_2d, eta_1d, alpha_1d)
        )

        # Fast shortcut when scalar eta == 0: classical Tsallis projection
        if isinstance(eta, float) and eta == 0.0:
            if N <= _cuda_backend.MAX_TSALLIS_BLOCK_SIZE:
                y_2d = torch.ops.shrinkmax.tsallis_forward(
                    s_2d, alpha_1d, mask_2d, is_causal, L_q, iters, ensure_sum_one, alpha_mode
                )
            else:
                vmask = _prepare_valid_mask_pytorch(scores_moved, mask, real_dim, is_causal)
                y_2d = cpu_backend.tsallis_forward(
                    s_2d,
                    alpha_1d.reshape(-1, 1) if alpha_1d.numel() > 1 else alpha_1d.reshape(1, 1),
                    valid_mask=vmask.reshape(M, N) if vmask is not None else None,
                    n_iter=n_iter,
                    ensure_sum_one=ensure_sum_one,
                ).to(dtype=s_2d.dtype)
        elif N <= _cuda_backend.FUSED_FWD_MAX_N:
            y_2d, _, _ = torch.ops.shrinkmax.fused_forward(
                s_2d, eta_1d, alpha_1d, float(h), mask_2d, is_causal, L_q, iters, ensure_sum_one, save_stats, alpha_mode
            )
        else:
            y_2d, _, _, _, _, _, _ = torch.ops.shrinkmax.scan_forward(
                s_2d, eta_1d, alpha_1d, float(h), mask_2d, is_causal, L_q, iters, ensure_sum_one, save_stats, alpha_mode
            )

        out = y_2d.reshape(orig_moved_shape).movedim(-1, real_dim)
        return out if out.dtype == out_dtype else out.to(dtype=out_dtype)

    # PyTorch CPU / float64 / reference / scan fallback
    valid_mask = _prepare_valid_mask_pytorch(scores_moved, mask, real_dim, is_causal)
    use_scan = (method == "scan") or (method == "auto" and not (scores_moved.is_cuda and N <= 64))

    scores_comp = scores_moved if scores_moved.dtype == cdtype else scores_moved.to(dtype=cdtype)
    if valid_mask is None:
        s_max = scores_comp.detach().max(dim=-1, keepdim=True).values
        scores_centered = scores_comp - s_max
    else:
        has_valid = valid_mask.any(dim=-1, keepdim=True)
        s_masked_det = torch.where(
            valid_mask, scores_comp.detach(), torch.full_like(scores_comp, float("-inf"))
        )
        s_max = torch.where(
            has_valid,
            s_masked_det.max(dim=-1, keepdim=True).values,
            torch.zeros_like(scores_comp[..., :1]),
        )
        scores_centered = torch.where(valid_mask, scores_comp - s_max, torch.zeros_like(scores_comp))

    asc_order: Tensor | None = None
    n_valid: Tensor | None = None
    if use_scan:
        s_tilde, asc_order, n_valid = cpu_backend.contraction_scan(scores_centered, eta, float(h), valid_mask=valid_mask)
    else:
        s_tilde = cpu_backend.contraction_reference(scores_centered, eta, float(h), valid_mask=valid_mask)

    out_moved = cpu_backend.tsallis_forward(
        s_tilde,
        a_moved,
        valid_mask=valid_mask,
        asc_order=asc_order,
        n_valid=n_valid,
        n_iter=n_iter,
        ensure_sum_one=ensure_sum_one,
    )
    return out_moved.movedim(-1, real_dim).to(dtype=out_dtype)


def get_backend_info() -> dict[str, object]:
    """Return active Shrinkmax backend details."""
    cuda_impl = _cuda_backend.get_cuda_backend_name() if _cuda_backend is not None else "unavailable"
    return {
        "cpu_backend": "pytorch_scan_reference",
        "cuda_backend": cuda_impl,
        "cuda_available": torch.cuda.is_available(),
        "triton_available": _CUDA_AVAILABLE,
    }


__all__ = ["get_backend_info", "shrinkmax", "tsallis_normalize"]
