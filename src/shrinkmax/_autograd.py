"""Register autograd rules for Shrinkmax custom dispatcher operators."""
from __future__ import annotations

import torch
from torch import Tensor

from .backends import cpu as cpu_backend


_LOW_PRECISION_DTYPES = {torch.float16, torch.bfloat16}


def _match_param_grad_shape(grad_m: Tensor, target: Tensor) -> Tensor:
    """Reduce per-row (M,) gradient to (1,) when `target` was broadcast from scalar."""
    if target.numel() == 1 and grad_m.numel() > 1:
        return grad_m.sum().reshape_as(target)
    return grad_m.reshape_as(target)


def _rebuild_vmask(valid_mask_2d: Tensor | None, is_causal: bool, M: int, L_q: int, N: int, device: torch.device) -> Tensor | None:
    vmask = valid_mask_2d.bool() if valid_mask_2d is not None else None
    if is_causal:
        causal = torch.tril(torch.ones((L_q, N), dtype=torch.bool, device=device), diagonal=0)
        repeat_rows = M // L_q
        causal_2d = causal.unsqueeze(0).expand(repeat_rows, L_q, N).reshape(M, N)
        vmask = causal_2d if vmask is None else (vmask & causal_2d)
    return vmask


# ---------------------------------------------------------------------------
# 1. Fused Shrinkmax (Stage 1 + Stage 2, N <= FUSED_FWD_MAX_N) Autograd
# ---------------------------------------------------------------------------

def _fused_setup_context(ctx, inputs, output) -> None:
    scores_2d, eta_1d, alpha_1d, h, valid_mask_2d, is_causal, L_q, _, _, _, alpha_mode = inputs
    Y_2d, n_safe_2d, d_diff_2d = output
    ctx.save_for_backward(Y_2d, scores_2d, n_safe_2d, d_diff_2d, eta_1d, alpha_1d)
    ctx.valid_mask_2d = valid_mask_2d
    ctx.h = float(h)
    ctx.is_causal = bool(is_causal)
    ctx.L_q = int(L_q)
    ctx.alpha_mode = int(alpha_mode)


def _fused_backward(ctx, grad_Y_2d: Tensor, _grad_n: Tensor | None, _grad_d: Tensor | None):
    Y_2d, scores_2d, n_safe_2d, d_diff_2d, eta_1d, alpha_1d = ctx.saved_tensors
    needs_s, needs_eta, needs_alpha = (
        bool(ctx.needs_input_grad[0]),
        bool(ctx.needs_input_grad[1]),
        bool(ctx.needs_input_grad[2]),
    )
    if not (needs_s or needs_eta or needs_alpha):
        return None, None, None, None, None, None, None, None, None, None, None

    if torch.is_grad_enabled():
        grad_dtype = grad_Y_2d.dtype
        dY_f = grad_Y_2d.to(dtype=torch.float32) if grad_Y_2d.dtype in _LOW_PRECISION_DTYPES else grad_Y_2d
        s_f = scores_2d.to(dtype=torch.float32) if scores_2d.dtype in _LOW_PRECISION_DTYPES else scores_2d
        eta_f = eta_1d.to(dtype=torch.float32) if eta_1d.dtype in _LOW_PRECISION_DTYPES else eta_1d
        alpha_f = alpha_1d.to(dtype=torch.float32) if alpha_1d.dtype in _LOW_PRECISION_DTYPES else alpha_1d
        with torch.enable_grad():
            vmask = _rebuild_vmask(ctx.valid_mask_2d, ctx.is_causal, s_f.shape[0], ctx.L_q, s_f.shape[-1], s_f.device)
            st = cpu_backend.contraction_reference(
                s_f, eta_f.reshape(-1, 1) if eta_f.numel() > 1 else eta_f.reshape(1, 1), ctx.h, valid_mask=vmask
            )
            p_ref = cpu_backend.tsallis_forward(
                st, alpha_f.reshape(-1, 1) if alpha_f.numel() > 1 else alpha_f.reshape(1, 1), valid_mask=vmask
            )
            all_targets = []
            if needs_s:
                all_targets.append(scores_2d)
            if needs_eta:
                all_targets.append(eta_1d)
            if needs_alpha:
                all_targets.append(alpha_1d)
            grads = torch.autograd.grad(p_ref, all_targets, grad_outputs=dY_f, create_graph=True)
            it = iter(grads)
            d_s = next(it).to(dtype=grad_dtype) if needs_s else None
            d_eta = next(it).to(dtype=eta_1d.dtype) if needs_eta else None
            d_alpha = next(it).to(dtype=alpha_1d.dtype) if needs_alpha else None
        return d_s, d_eta, d_alpha, None, None, None, None, None, None, None, None

    d_s_raw, d_eta_raw, d_alpha_raw = torch.ops.shrinkmax.fused_backward(
        grad_Y_2d,
        Y_2d,
        scores_2d,
        n_safe_2d,
        d_diff_2d,
        eta_1d,
        alpha_1d,
        ctx.h,
        ctx.valid_mask_2d,
        ctx.is_causal,
        ctx.L_q,
        needs_s,
        needs_eta,
        needs_alpha,
        ctx.alpha_mode,
    )
    d_s = d_s_raw if needs_s else None
    d_eta = _match_param_grad_shape(d_eta_raw, eta_1d).to(dtype=eta_1d.dtype) if needs_eta else None
    d_alpha = _match_param_grad_shape(d_alpha_raw, alpha_1d).to(dtype=alpha_1d.dtype) if needs_alpha else None
    return d_s, d_eta, d_alpha, None, None, None, None, None, None, None, None


torch.library.register_autograd(
    "shrinkmax::fused_forward",
    _fused_backward,
    setup_context=_fused_setup_context,
)


# ---------------------------------------------------------------------------
# 2. Scan Shrinkmax (O(N log N) Forward / O(N) Backward, N > FUSED_FWD_MAX_N)
# ---------------------------------------------------------------------------

def _scan_setup_context(ctx, inputs, output) -> None:
    scores_2d, eta_1d, alpha_1d, h, valid_mask_2d, is_causal, L_q, _, _, _, alpha_mode = inputs
    Y_2d, x_sorted, asc_i32, n_valid, b_sorted, n_safe_sorted, mu_mz_sorted = output
    ctx.save_for_backward(Y_2d, scores_2d, x_sorted, asc_i32, n_valid, b_sorted, n_safe_sorted, mu_mz_sorted, eta_1d, alpha_1d)
    ctx.valid_mask_2d = valid_mask_2d
    ctx.h = float(h)
    ctx.is_causal = bool(is_causal)
    ctx.L_q = int(L_q)
    ctx.alpha_mode = int(alpha_mode)


def _scan_backward(ctx, grad_Y_2d: Tensor, *_unused):
    Y_2d, scores_2d, x_sorted, asc_i32, n_valid, b_sorted, n_safe_sorted, mu_mz_sorted, eta_1d, alpha_1d = ctx.saved_tensors
    needs_s, needs_eta, needs_alpha = (
        bool(ctx.needs_input_grad[0]),
        bool(ctx.needs_input_grad[1]),
        bool(ctx.needs_input_grad[2]),
    )
    if not (needs_s or needs_eta or needs_alpha):
        return None, None, None, None, None, None, None, None, None, None, None

    if torch.is_grad_enabled():
        grad_dtype = grad_Y_2d.dtype
        dY_f = grad_Y_2d.to(dtype=torch.float32) if grad_Y_2d.dtype in _LOW_PRECISION_DTYPES else grad_Y_2d
        s_f = scores_2d.to(dtype=torch.float32) if scores_2d.dtype in _LOW_PRECISION_DTYPES else scores_2d
        eta_f = eta_1d.to(dtype=torch.float32) if eta_1d.dtype in _LOW_PRECISION_DTYPES else eta_1d
        alpha_f = alpha_1d.to(dtype=torch.float32) if alpha_1d.dtype in _LOW_PRECISION_DTYPES else alpha_1d
        with torch.enable_grad():
            vmask = _rebuild_vmask(ctx.valid_mask_2d, ctx.is_causal, s_f.shape[0], ctx.L_q, s_f.shape[-1], s_f.device)
            st = cpu_backend.contraction_reference(
                s_f, eta_f.reshape(-1, 1) if eta_f.numel() > 1 else eta_f.reshape(1, 1), ctx.h, valid_mask=vmask
            )
            p_ref = cpu_backend.tsallis_forward(
                st, alpha_f.reshape(-1, 1) if alpha_f.numel() > 1 else alpha_f.reshape(1, 1), valid_mask=vmask
            )
            all_targets = []
            if needs_s:
                all_targets.append(scores_2d)
            if needs_eta:
                all_targets.append(eta_1d)
            if needs_alpha:
                all_targets.append(alpha_1d)
            grads = torch.autograd.grad(p_ref, all_targets, grad_outputs=dY_f, create_graph=True)
            it = iter(grads)
            d_s = next(it).to(dtype=grad_dtype) if needs_s else None
            d_eta = next(it).to(dtype=eta_1d.dtype) if needs_eta else None
            d_alpha = next(it).to(dtype=alpha_1d.dtype) if needs_alpha else None
        return d_s, d_eta, d_alpha, None, None, None, None, None, None, None, None

    d_s_raw, d_eta_raw, d_alpha_raw = torch.ops.shrinkmax.scan_backward(
        grad_Y_2d,
        Y_2d,
        x_sorted,
        asc_i32,
        n_valid,
        b_sorted,
        n_safe_sorted,
        mu_mz_sorted,
        eta_1d,
        alpha_1d,
        ctx.h,
        needs_s,
        needs_eta,
        needs_alpha,
        ctx.alpha_mode,
    )
    d_s = d_s_raw if needs_s else None
    d_eta = _match_param_grad_shape(d_eta_raw, eta_1d).to(dtype=eta_1d.dtype) if needs_eta else None
    d_alpha = _match_param_grad_shape(d_alpha_raw, alpha_1d).to(dtype=alpha_1d.dtype) if needs_alpha else None
    return d_s, d_eta, d_alpha, None, None, None, None, None, None, None, None


torch.library.register_autograd(
    "shrinkmax::scan_forward",
    _scan_backward,
    setup_context=_scan_setup_context,
)


# ---------------------------------------------------------------------------
# 3. Unified Tsallis (Stage 2) Autograd
# ---------------------------------------------------------------------------

def _tsallis_setup_context(ctx, inputs, output) -> None:
    _, alpha_1d, valid_mask_2d, is_causal, L_q, _, _, alpha_mode = inputs
    ctx.save_for_backward(output, alpha_1d)
    ctx.valid_mask_2d = valid_mask_2d
    ctx.is_causal = bool(is_causal)
    ctx.L_q = int(L_q)
    ctx.alpha_mode = int(alpha_mode)


def _tsallis_backward(ctx, grad_out_2d: Tensor):
    Y_2d, alpha_1d = ctx.saved_tensors
    needs_z = bool(ctx.needs_input_grad[0])
    needs_alpha = bool(ctx.needs_input_grad[1])
    if not (needs_z or needs_alpha):
        return None, None, None, None, None, None, None, None

    if torch.is_grad_enabled():
        Y_f = Y_2d.to(dtype=torch.float32) if Y_2d.dtype in _LOW_PRECISION_DTYPES else Y_2d
        dY_f = grad_out_2d.to(dtype=torch.float32) if grad_out_2d.dtype in _LOW_PRECISION_DTYPES else grad_out_2d
        alpha_f = alpha_1d.to(dtype=torch.float32) if alpha_1d.dtype in _LOW_PRECISION_DTYPES else alpha_1d
        a_2d = alpha_f.reshape(-1, 1) if alpha_f.numel() > 1 else alpha_f.reshape(1, 1)
        vmask = _rebuild_vmask(ctx.valid_mask_2d, ctx.is_causal, Y_f.shape[0], ctx.L_q, Y_f.shape[-1], Y_f.device)
        gz, ga = cpu_backend.tsallis_backward_2d(Y_f, dY_f, a_2d, vmask, needs_z, needs_alpha)
        d_z = gz.to(dtype=grad_out_2d.dtype) if needs_z else None
        d_alpha = _match_param_grad_shape(ga.squeeze(-1), alpha_1d).to(dtype=alpha_1d.dtype) if needs_alpha else None
        return d_z, d_alpha, None, None, None, None, None, None

    d_z_raw, d_alpha_raw = torch.ops.shrinkmax.tsallis_backward(
        Y_2d,
        grad_out_2d,
        alpha_1d,
        ctx.valid_mask_2d,
        ctx.is_causal,
        ctx.L_q,
        needs_alpha,
        ctx.alpha_mode,
    )
    d_z = d_z_raw if needs_z else None
    d_alpha = _match_param_grad_shape(d_alpha_raw, alpha_1d).to(dtype=alpha_1d.dtype) if needs_alpha else None
    return d_z, d_alpha, None, None, None, None, None, None


torch.library.register_autograd(
    "shrinkmax::tsallis_forward",
    _tsallis_backward,
    setup_context=_tsallis_setup_context,
)
