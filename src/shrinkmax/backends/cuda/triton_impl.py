"""
High-performance Triton CUDA kernels for Shrinkmax.

Architecture:
  - Small sequences (N <= FUSED_FWD_MAX_N / FUSED_BWD_MAX_N):
      Single-kernel register-resident forward & tiled-K backward with zero
      intermediate global memory allocations.
  - Medium & large sequences (N > FUSED_FWD_MAX_N, arbitrary N):
      Exact O(N log N) integer-tile 6-moment prefix scan forward and O(N)
      5-moment weighted adjoint backward (reusing Stage 1 sort order with
      zero re-sorting), accelerated on consumer & datacenter GPUs via
      pure-FP32 IEEE-754 DoubleFloat (hi, lo) arithmetic (48-bit mantissa,
      zero FP64 throughput bottleneck) and O(N) HBM footprint.
  - Stage 2 Unified Tsallis normalization:
      Compile-time ALPHA_MODE specialization:
        1: Softmax (alpha = 1.0)
        2: Exact O(N) Sparsemax scan (alpha = 2.0)
        3: Exact O(N) 1.5-Entmax quadratic scan (alpha = 1.5)
        4/5/0: Safeguarded Newton-Bisection for general alpha > 0 (O(1) steps).
  - Native fp16 / bf16 / fp32 global I/O with fp32 in-register math and
    zero-allocation stride-0 parameter pointers.
"""
from __future__ import annotations

import os
import shutil

import torch
import triton
import triton.language as tl
from torch import Tensor
from triton.language.extra.cuda import libdevice


def _configure_triton_runtime() -> None:
    """Configure user-space C compiler and writable cache directory if needed."""
    if not os.environ.get("CC"):
        if not any(shutil.which(cmd) for cmd in ("gcc", "clang")):
            user_cc = os.path.expanduser("~/.local/bin/cc")
            if os.path.isfile(user_cc) and os.access(user_cc, os.X_OK):
                os.environ["CC"] = user_cc
    if not os.environ.get("TRITON_CACHE_DIR"):
        home_dir = os.path.expanduser("~")
        if not os.access(home_dir, os.W_OK):
            os.environ["TRITON_CACHE_DIR"] = "/tmp/triton-cache"


_configure_triton_runtime()

MAX_TSALLIS_BLOCK_SIZE = 4096
FUSED_FWD_MAX_N = 128
FUSED_BWD_MAX_N = 128
DEFAULT_CUDA_N_ITER = 20
_LOW_PRECISION_DTYPES = {torch.float16, torch.bfloat16}
_DUMMY_CACHE: dict[tuple[torch.device, torch.dtype, int], Tensor] = {}


def _get_dummy(device: torch.device, dtype: torch.dtype, slot: int = 0) -> Tensor:
    key = (device, dtype, slot)
    buf = _DUMMY_CACHE.get(key)
    if buf is None:
        buf = torch.empty((1,), dtype=dtype, device=device)
        _DUMMY_CACHE[key] = buf
    return buf


def _next_pow2(n: int) -> int:
    return max(16, triton.next_power_of_2(n))


def _row_num_warps(block_size: int) -> int:
    if block_size <= 32:
        return 2
    if block_size <= 512:
        return 4
    return 8


def _fused_num_warps(block_n: int) -> int:
    if block_n <= 32:
        return 2
    return 4


def resolve_alpha_mode(alpha_scalar: float | None) -> int:
    """Map scalar Python float alpha to compile-time ALPHA_MODE (0 = dynamic tensor)."""
    if alpha_scalar is None:
        return 0
    if abs(alpha_scalar - 1.0) < 1e-12:
        return 1
    if abs(alpha_scalar - 2.0) < 1e-12:
        return 2
    if abs(alpha_scalar - 1.5) < 1e-12:
        return 3
    if alpha_scalar < 1.0:
        return 4
    return 5


# ---------------------------------------------------------------------------
# DoubleFloat (hi, lo) IEEE-754 Primitives & Tsallis Helpers
# ---------------------------------------------------------------------------

@triton.jit
def _two_sum(a, b):
    s = libdevice.add_rn(a, b)
    v = libdevice.sub_rn(s, a)
    e = libdevice.add_rn(libdevice.sub_rn(a, libdevice.sub_rn(s, v)), libdevice.sub_rn(b, v))
    return s, e


@triton.jit
def _df_add(ah, al, bh, bl):
    sh, sl = _two_sum(ah, bh)
    th, tl_ = _two_sum(al, bl)
    c = libdevice.add_rn(sl, th)
    vh, vl = _two_sum(sh, c)
    wh = libdevice.add_rn(vl, tl_)
    return _two_sum(vh, wh)


@triton.jit
def _df_sub(ah, al, bh, bl):
    return _df_add(ah, al, -bh, -bl)


@triton.jit
def _two_prod(a, b):
    p = libdevice.mul_rn(a, b)
    e = libdevice.fma_rn(a, b, -p)
    return p, e


@triton.jit
def _df_mul(ah, al, bh, bl):
    ph, pl = _two_prod(ah, bh)
    pl = libdevice.add_rn(pl, libdevice.add_rn(libdevice.mul_rn(ah, bl), libdevice.mul_rn(al, bh)))
    return _two_sum(ph, pl)


@triton.jit
def _twosum_combine(ahi, alo, bhi, blo):
    s = libdevice.add_rn(ahi, bhi)
    v = libdevice.sub_rn(s, ahi)
    e = libdevice.add_rn(libdevice.sub_rn(ahi, libdevice.sub_rn(s, v)), libdevice.sub_rn(bhi, v))
    return _two_sum(s, libdevice.add_rn(libdevice.add_rn(alo, blo), e))


@triton.jit
def _tsallis_newton_gt1(z, valid, tau_lo, tau_hi, am1, N_ITER: tl.constexpr):
    inv_am1 = 1.0 / am1
    tau = 0.5 * (tau_lo + tau_hi)
    for _ in range(N_ITER):
        base = tl.where(valid, tl.maximum(1.0 + am1 * (z - tau), 0.0), 0.0)
        safe_b = tl.where(base > 0.0, base, 1.0)
        p = tl.where(base > 0.0, tl.exp(tl.log(safe_b) * inv_am1), 0.0)
        neg_dp = tl.where(base > 1e-12, p / tl.maximum(base, 1e-12), 0.0)
        f = tl.sum(p, axis=0)
        neg_df = tl.sum(neg_dp, axis=0)
        converged = tl.abs(f - 1.0) <= 1e-6
        tau_lo = tl.where(f > 1.0, tau, tau_lo)
        tau_hi = tl.where(f > 1.0, tau_hi, tau)
        tau_n = tau + (f - 1.0) / tl.maximum(neg_df, 1e-30)
        in_bracket = (tau_n > tau_lo) & (tau_n < tau_hi)
        tau_next = tl.where(in_bracket, tau_n, 0.5 * (tau_lo + tau_hi))
        tau = tl.where(converged, tau, tau_next)
    base = tl.where(valid, tl.maximum(1.0 + am1 * (z - tau), 0.0), 0.0)
    safe_b = tl.where(base > 0.0, base, 1.0)
    return tl.where(base > 0.0, tl.exp(tl.log(safe_b) * inv_am1), 0.0)


@triton.jit
def _tsallis_newton_lt1(z, valid, tau_lo, tau_hi, oma, N_ITER: tl.constexpr):
    neg_inv_oma = -1.0 / oma
    tau = 0.5 * (tau_lo + tau_hi)
    for _ in range(N_ITER):
        u_t = tl.where(valid, tl.maximum(oma * (tau - z), 0.0), 0.0)
        p = tl.where(valid, tl.exp(neg_inv_oma * libdevice.log1p(u_t)), 0.0)
        neg_dp = p / (1.0 + u_t)
        f = tl.sum(p, axis=0)
        neg_df = tl.sum(neg_dp, axis=0)
        converged = tl.abs(f - 1.0) <= 1e-6
        tau_lo = tl.where(f > 1.0, tau, tau_lo)
        tau_hi = tl.where(f > 1.0, tau_hi, tau)
        tau_n = tau + (f - 1.0) / tl.maximum(neg_df, 1e-30)
        in_bracket = (tau_n > tau_lo) & (tau_n < tau_hi)
        tau_next = tl.where(in_bracket, tau_n, 0.5 * (tau_lo + tau_hi))
        tau = tl.where(converged, tau, tau_next)
    u_t = tl.where(valid, tl.maximum(oma * (tau - z), 0.0), 0.0)
    return tl.where(valid, tl.exp(neg_inv_oma * libdevice.log1p(u_t)), 0.0)


@triton.jit
def _tsallis_stage2_unsorted(
    s_tilde,
    valid,
    m_valid,
    offs,
    alpha,
    N_ITER: tl.constexpr,
    ENSURE_SUM_ONE: tl.constexpr,
    ALPHA_MODE: tl.constexpr,
    USE_DF_SCAN: tl.constexpr,
):
    """In-register Stage 2 Tsallis normalization when s_tilde is unsorted."""
    z_masked = tl.where(valid, s_tilde, -float("inf"))
    z_max = tl.max(z_masked, axis=0)
    z = tl.where(valid, s_tilde - z_max, 0.0)

    if ALPHA_MODE == 1:
        p = tl.where(valid, tl.exp(z), 0.0)
        return p / tl.maximum(tl.sum(p, axis=0), 1e-30)

    if ALPHA_MODE == 2:
        m_int = m_valid.to(tl.int32)
        z_for_sort = tl.where(valid, z, -3.0e38)
        z_desc = tl.sort(z_for_sort, descending=True)
        valid_desc = offs < m_int
        u_desc = tl.where(valid_desc, z_desc, 0.0)
        k_range = (offs + 1).to(tl.float32)
        if USE_DF_SCAN:
            zeros = tl.zeros_like(u_desc)
            S1h, S1l = tl.associative_scan((u_desc, zeros), axis=0, combine_fn=_twosum_combine)
            S1_val = S1h + S1l
        else:
            S1_val = tl.cumsum(u_desc, axis=0)
        cond = valid_desc & ((1.0 + k_range * u_desc) > S1_val)
        k_star = tl.maximum(tl.max(tl.where(cond, offs + 1, 0), axis=0), 1)
        S_k = tl.sum(tl.where((offs + 1) == k_star, S1_val, 0.0), axis=0)
        tau = (S_k - 1.0) / k_star.to(tl.float32)
        y = tl.where(valid, tl.maximum(z - tau, 0.0), 0.0)
        if ENSURE_SUM_ONE:
            y_sum = tl.sum(y, axis=0)
            y = tl.where(y_sum > 0.0, y / tl.maximum(y_sum, 1e-30), 0.0)
        return y

    if ALPHA_MODE == 3:
        m_int = m_valid.to(tl.int32)
        z_for_sort = tl.where(valid, z, -3.0e38)
        z_desc = tl.sort(z_for_sort, descending=True)
        valid_desc = offs < m_int
        u_desc = tl.where(valid_desc, 0.5 * z_desc, 0.0)
        k_range = (offs + 1).to(tl.float32)
        if USE_DF_SCAN:
            zeros = tl.zeros_like(u_desc)
            S1h, S1l = tl.associative_scan((u_desc, zeros), axis=0, combine_fn=_twosum_combine)
            u2h, u2l = _two_prod(u_desc, u_desc)
            S2h, S2l = tl.associative_scan((u2h, u2l), axis=0, combine_fn=_twosum_combine)
            S1_val = S1h + S1l
            S1sq_h, S1sq_l = _df_mul(S1h, S1l, S1h, S1l)
            mean_sq_h = libdevice.div_rn(S1sq_h, k_range)
            p_h, p_l = _two_prod(mean_sq_h, k_range)
            rem_h, rem_l = _df_sub(S1sq_h, S1sq_l, p_h, p_l)
            mean_sq_l = libdevice.div_rn(libdevice.add_rn(rem_h, rem_l), k_range)
            ss_h, ss_l = _df_sub(S2h, S2l, mean_sq_h, mean_sq_l)
            SS_k = tl.maximum(ss_h + ss_l, 0.0)
        else:
            S1_val = tl.cumsum(u_desc, axis=0)
            S2_val = tl.cumsum(u_desc * u_desc, axis=0)
            SS_k = tl.maximum(S2_val - (S1_val * S1_val) / k_range, 0.0)
        mu_k = S1_val / k_range
        delta_k = tl.sqrt(tl.maximum(1.0 - SS_k, 0.0) / k_range)
        tau_k = mu_k - delta_k
        cond = valid_desc & (SS_k <= 1.0) & (u_desc > tau_k)
        k_star = tl.maximum(tl.max(tl.where(cond, offs + 1, 0), axis=0), 1)
        tau_star = tl.sum(tl.where((offs + 1) == k_star, tau_k, 0.0), axis=0)
        root = tl.where(valid, tl.maximum(0.5 * z - tau_star, 0.0), 0.0)
        y = root * root
        if ENSURE_SUM_ONE:
            y_sum = tl.sum(y, axis=0)
            y = tl.where(y_sum > 0.0, y / tl.maximum(y_sum, 1e-30), 0.0)
        return y

    am1 = alpha - 1.0
    if ALPHA_MODE == 0 and tl.abs(am1) < 1e-5:
        p = tl.where(valid, tl.exp(z), 0.0)
        y = p / tl.maximum(tl.sum(p, axis=0), 1e-30)
    else:
        log_m = tl.log(m_valid)
        tau_lo = 0.0
        tau_hi = -libdevice.expm1(-am1 * log_m) / am1

        if ALPHA_MODE == 5:
            y = _tsallis_newton_gt1(z, valid, tau_lo, tau_hi, am1, N_ITER)
        elif ALPHA_MODE == 4:
            y = _tsallis_newton_lt1(z, valid, tau_lo, tau_hi, 1.0 - alpha, N_ITER)
        else:
            if alpha > 1.0:
                y = _tsallis_newton_gt1(z, valid, tau_lo, tau_hi, am1, N_ITER)
            else:
                y = _tsallis_newton_lt1(z, valid, tau_lo, tau_hi, 1.0 - alpha, N_ITER)

        if ENSURE_SUM_ONE:
            y_sum = tl.sum(y, axis=0)
            y = tl.where(y_sum > 0.0, y / tl.maximum(y_sum, 1e-30), 0.0)
    return y


@triton.jit
def _compute_g_vjp(y, active, alpha, ALPHA_MODE: tl.constexpr):
    """Compute Tsallis VJP diagonal weight g = y^(2 - alpha) with compile-time specialization."""
    if ALPHA_MODE == 1:
        return tl.where(active, y, 0.0)
    if ALPHA_MODE == 2:
        return tl.where(active, 1.0, 0.0)
    if ALPHA_MODE == 3:
        return tl.where(active, tl.sqrt(tl.where(active, y, 0.0)), 0.0)
    y_safe = tl.where(active, y, 1.0)
    log_y = tl.where(active, tl.log(y_safe), 0.0)
    return tl.where(active, tl.exp((2.0 - alpha) * log_y), 0.0)


@triton.jit
def _bs_left_x(x_row_ptr, n_v, target_x, BLOCK_Q: tl.constexpr, MAX_LOG_N: tl.constexpr):
    lo = tl.zeros((BLOCK_Q,), dtype=tl.int32)
    hi = tl.full((BLOCK_Q,), n_v, dtype=tl.int32)
    for _ in range(MAX_LOG_N):
        mid = (lo + hi) >> 1
        in_v = mid < n_v
        val = tl.load(x_row_ptr + tl.where(in_v, mid, 0), mask=in_v, other=0.0)
        go = in_v & (val < target_x)
        lo = tl.where(go, mid + 1, lo)
        hi = tl.where(go, hi, mid)
    return lo


@triton.jit
def _bs_right_x(x_row_ptr, n_v, target_x, BLOCK_Q: tl.constexpr, MAX_LOG_N: tl.constexpr):
    lo = tl.zeros((BLOCK_Q,), dtype=tl.int32)
    hi = tl.full((BLOCK_Q,), n_v, dtype=tl.int32)
    for _ in range(MAX_LOG_N):
        mid = (lo + hi) >> 1
        in_v = mid < n_v
        val = tl.load(x_row_ptr + tl.where(in_v, mid, 0), mask=in_v, other=0.0)
        go = in_v & (val <= target_x)
        lo = tl.where(go, mid + 1, lo)
        hi = tl.where(go, hi, mid)
    return lo


@triton.jit
def _bs_left_b(b_row_ptr, n_v, target_b, BLOCK_Q: tl.constexpr, MAX_LOG_N: tl.constexpr):
    lo = tl.zeros((BLOCK_Q,), dtype=tl.int32)
    hi = tl.full((BLOCK_Q,), n_v, dtype=tl.int32)
    for _ in range(MAX_LOG_N):
        mid = (lo + hi) >> 1
        in_v = mid < n_v
        val = tl.load(b_row_ptr + tl.where(in_v, mid, 0), mask=in_v, other=0)
        go = in_v & (val < target_b)
        lo = tl.where(go, mid + 1, lo)
        hi = tl.where(go, hi, mid)
    return lo


@triton.jit
def _core_fwd_tile_df(ph1, pl1, a, b, qh, ql):
    ne = b > a
    sa = tl.where(ne, a, 0)
    sb = tl.where(ne, b, 0)
    cnt = (sb - sa).to(tl.float32)
    m1h, m1l = _df_sub(
        tl.load(ph1 + sb, mask=ne, other=0.0),
        tl.load(pl1 + sb, mask=ne, other=0.0),
        tl.load(ph1 + sa, mask=ne, other=0.0),
        tl.load(pl1 + sa, mask=ne, other=0.0),
    )
    qch, qcl = _df_mul(qh, ql, cnt, 0.0)
    dh, dl = _df_sub(m1h, m1l, qch, qcl)
    return tl.where(ne, cnt, 0.0), tl.where(ne, libdevice.add_rn(dh, dl), 0.0)


@triton.jit
def _wing_fwd_tile_df(ph1, pl1, ph2, pl2, ph3, pl3, ph4, pl4, ph5, pl5, a, b, qh, ql, sgn: tl.constexpr):
    ne = b > a
    sa = tl.where(ne, a, 0)
    sb = tl.where(ne, b, 0)
    m0h = (sb - sa).to(tl.float32)
    m0l = tl.zeros_like(m0h)
    m1h, m1l = _df_sub(tl.load(ph1 + sb, mask=ne, other=0.0), tl.load(pl1 + sb, mask=ne, other=0.0), tl.load(ph1 + sa, mask=ne, other=0.0), tl.load(pl1 + sa, mask=ne, other=0.0))
    m2h, m2l = _df_sub(tl.load(ph2 + sb, mask=ne, other=0.0), tl.load(pl2 + sb, mask=ne, other=0.0), tl.load(ph2 + sa, mask=ne, other=0.0), tl.load(pl2 + sa, mask=ne, other=0.0))
    m3h, m3l = _df_sub(tl.load(ph3 + sb, mask=ne, other=0.0), tl.load(pl3 + sb, mask=ne, other=0.0), tl.load(ph3 + sa, mask=ne, other=0.0), tl.load(pl3 + sa, mask=ne, other=0.0))
    m4h, m4l = _df_sub(tl.load(ph4 + sb, mask=ne, other=0.0), tl.load(pl4 + sb, mask=ne, other=0.0), tl.load(ph4 + sa, mask=ne, other=0.0), tl.load(pl4 + sa, mask=ne, other=0.0))
    m5h, m5l = _df_sub(tl.load(ph5 + sb, mask=ne, other=0.0), tl.load(pl5 + sb, mask=ne, other=0.0), tl.load(ph5 + sa, mask=ne, other=0.0), tl.load(pl5 + sa, mask=ne, other=0.0))

    q2h, q2l = _df_mul(qh, ql, qh, ql)
    q3h, q3l = _df_mul(q2h, q2l, qh, ql)
    q4h, q4l = _df_mul(q2h, q2l, q2h, q2l)
    q5h, q5l = _df_mul(q4h, q4l, qh, ql)

    t1h, t1l = _df_mul(libdevice.mul_rn(2.0, qh), libdevice.mul_rn(2.0, ql), m1h, m1l)
    t2h, t2l = _df_mul(q2h, q2l, m0h, m0l)
    d2h, d2l = _df_sub(m2h, m2l, t1h, t1l)
    d2h, d2l = _df_add(d2h, d2l, t2h, t2l)

    c3qh, c3ql = _df_mul(3.0, 0.0, qh, ql)
    c3q2h, c3q2l = _df_mul(3.0, 0.0, q2h, q2l)
    u1h, u1l = _df_mul(c3qh, c3ql, m2h, m2l)
    u2h, u2l = _df_mul(c3q2h, c3q2l, m1h, m1l)
    u3h, u3l = _df_mul(q3h, q3l, m0h, m0l)
    d3h, d3l = _df_sub(m3h, m3l, u1h, u1l)
    d3h, d3l = _df_add(d3h, d3l, u2h, u2l)
    d3h, d3l = _df_sub(d3h, d3l, u3h, u3l)

    c6q2h, c6q2l = _df_mul(6.0, 0.0, q2h, q2l)
    v1h, v1l = _df_mul(libdevice.mul_rn(4.0, qh), libdevice.mul_rn(4.0, ql), m3h, m3l)
    v2h, v2l = _df_mul(c6q2h, c6q2l, m2h, m2l)
    v3h, v3l = _df_mul(libdevice.mul_rn(4.0, q3h), libdevice.mul_rn(4.0, q3l), m1h, m1l)
    v4h, v4l = _df_mul(q4h, q4l, m0h, m0l)
    d4h, d4l = _df_sub(m4h, m4l, v1h, v1l)
    d4h, d4l = _df_add(d4h, d4l, v2h, v2l)
    d4h, d4l = _df_sub(d4h, d4l, v3h, v3l)
    d4h, d4l = _df_add(d4h, d4l, v4h, v4l)

    c5qh, c5ql = _df_mul(5.0, 0.0, qh, ql)
    c10q2h, c10q2l = _df_mul(10.0, 0.0, q2h, q2l)
    c10q3h, c10q3l = _df_mul(10.0, 0.0, q3h, q3l)
    c5q4h, c5q4l = _df_mul(5.0, 0.0, q4h, q4l)
    w1h, w1l = _df_mul(c5qh, c5ql, m4h, m4l)
    w2h, w2l = _df_mul(c10q2h, c10q2l, m3h, m3l)
    w3h, w3l = _df_mul(c10q3h, c10q3l, m2h, m2l)
    w4h, w4l = _df_mul(c5q4h, c5q4l, m1h, m1l)
    w5h, w5l = _df_mul(q5h, q5l, m0h, m0l)
    d5h, d5l = _df_sub(m5h, m5l, w1h, w1l)
    d5h, d5l = _df_add(d5h, d5l, w2h, w2l)
    d5h, d5l = _df_sub(d5h, d5l, w3h, w3l)
    d5h, d5l = _df_add(d5h, d5l, w4h, w4l)
    d5h, d5l = _df_sub(d5h, d5l, w5h, w5l)

    k1h, k1l = _df_add(d2h, d2l, libdevice.mul_rn(-2.0 * sgn, d3h), libdevice.mul_rn(-2.0 * sgn, d3l))
    k1h, k1l = _df_add(k1h, k1l, d4h, d4l)
    k2h, k2l = _df_add(d3h, d3l, libdevice.mul_rn(-2.0 * sgn, d4h), libdevice.mul_rn(-2.0 * sgn, d4l))
    k2h, k2l = _df_add(k2h, k2l, d5h, d5l)
    return tl.where(ne, 16.0 * (k1h + k1l), 0.0), tl.where(ne, 16.0 * (k2h + k2l), 0.0)


@triton.jit
def _diag_wing_bwd_tile_df(
    ph1, pl1, ph2, pl2, ph3, pl3, ph4, pl4,
    a, b, qh, ql, sgn_d: tl.constexpr, c1, c2_tilde, mu_mz,
):
    ne = b > a
    sa = tl.where(ne, a, 0)
    sb = tl.where(ne, b, 0)
    m0h = (sb - sa).to(tl.float32)
    m0l = tl.zeros_like(m0h)
    m1h, m1l = _df_sub(tl.load(ph1 + sb, mask=ne, other=0.0), tl.load(pl1 + sb, mask=ne, other=0.0), tl.load(ph1 + sa, mask=ne, other=0.0), tl.load(pl1 + sa, mask=ne, other=0.0))
    m2h, m2l = _df_sub(tl.load(ph2 + sb, mask=ne, other=0.0), tl.load(pl2 + sb, mask=ne, other=0.0), tl.load(ph2 + sa, mask=ne, other=0.0), tl.load(pl2 + sa, mask=ne, other=0.0))
    m3h, m3l = _df_sub(tl.load(ph3 + sb, mask=ne, other=0.0), tl.load(pl3 + sb, mask=ne, other=0.0), tl.load(ph3 + sa, mask=ne, other=0.0), tl.load(pl3 + sa, mask=ne, other=0.0))
    m4h, m4l = _df_sub(tl.load(ph4 + sb, mask=ne, other=0.0), tl.load(pl4 + sb, mask=ne, other=0.0), tl.load(ph4 + sa, mask=ne, other=0.0), tl.load(pl4 + sa, mask=ne, other=0.0))

    q2h, q2l = _df_mul(qh, ql, qh, ql)
    q3h, q3l = _df_mul(q2h, q2l, qh, ql)
    q4h, q4l = _df_mul(q2h, q2l, q2h, q2l)

    s1h, s1l = _df_mul(qh, ql, m0h, m0l)
    d1h, d1l = _df_sub(m1h, m1l, s1h, s1l)

    t1h, t1l = _df_mul(libdevice.mul_rn(2.0, qh), libdevice.mul_rn(2.0, ql), m1h, m1l)
    t2h, t2l = _df_mul(q2h, q2l, m0h, m0l)
    d2h, d2l = _df_sub(m2h, m2l, t1h, t1l)
    d2h, d2l = _df_add(d2h, d2l, t2h, t2l)

    c3qh, c3ql = _df_mul(3.0, 0.0, qh, ql)
    c3q2h, c3q2l = _df_mul(3.0, 0.0, q2h, q2l)
    u1h, u1l = _df_mul(c3qh, c3ql, m2h, m2l)
    u2h, u2l = _df_mul(c3q2h, c3q2l, m1h, m1l)
    u3h, u3l = _df_mul(q3h, q3l, m0h, m0l)
    d3h, d3l = _df_sub(m3h, m3l, u1h, u1l)
    d3h, d3l = _df_add(d3h, d3l, u2h, u2l)
    d3h, d3l = _df_sub(d3h, d3l, u3h, u3l)

    c6q2h, c6q2l = _df_mul(6.0, 0.0, q2h, q2l)
    v1h, v1l = _df_mul(libdevice.mul_rn(4.0, qh), libdevice.mul_rn(4.0, ql), m3h, m3l)
    v2h, v2l = _df_mul(c6q2h, c6q2l, m2h, m2l)
    v3h, v3l = _df_mul(libdevice.mul_rn(4.0, q3h), libdevice.mul_rn(4.0, q3l), m1h, m1l)
    v4h, v4l = _df_mul(q4h, q4l, m0h, m0l)
    d4h, d4l = _df_sub(m4h, m4l, v1h, v1l)
    d4h, d4l = _df_add(d4h, d4l, v2h, v2l)
    d4h, d4l = _df_sub(d4h, d4l, v3h, v3l)
    d4h, d4l = _df_add(d4h, d4l, v4h, v4l)

    c3d2h, c3d2l = _df_mul(-3.0 * sgn_d, 0.0, d2h, d2l)
    kp1h, kp1l = _df_add(d1h, d1l, c3d2h, c3d2l)
    kp1h, kp1l = _df_add(kp1h, kp1l, libdevice.mul_rn(2.0, d3h), libdevice.mul_rn(2.0, d3l))
    sum_Kp = -32.0 * (kp1h + kp1l)

    c3d3h, c3d3l = _df_mul(-3.0 * sgn_d, 0.0, d3h, d3l)
    kp2h, kp2l = _df_add(d2h, d2l, c3d3h, c3d3l)
    kp2h, kp2l = _df_add(kp2h, kp2l, libdevice.mul_rn(2.0, d4h), libdevice.mul_rn(2.0, d4l))
    sum_Kp_d = -32.0 * (kp2h + kp2l)

    res = c1 * sum_Kp_d + (c2_tilde - c1 * mu_mz) * sum_Kp
    return tl.where(ne, res, 0.0)


@triton.jit
def _off_wing_bwd_tile_df(
    qah0, qal0, qah1, qal1, qah2, qal2, qah3, qal3, qah4, qal4,
    qbh0, qbl0, qbh1, qbl1, qbh2, qbl2, qbh3, qbl3,
    a, b, qh, ql, sgn_d: tl.constexpr,
):
    ne = b > a
    sa = tl.where(ne, a, 0)
    sb = tl.where(ne, b, 0)

    ma0h, ma0l = _df_sub(tl.load(qah0 + sb, mask=ne, other=0.0), tl.load(qal0 + sb, mask=ne, other=0.0), tl.load(qah0 + sa, mask=ne, other=0.0), tl.load(qal0 + sa, mask=ne, other=0.0))
    ma1h, ma1l = _df_sub(tl.load(qah1 + sb, mask=ne, other=0.0), tl.load(qal1 + sb, mask=ne, other=0.0), tl.load(qah1 + sa, mask=ne, other=0.0), tl.load(qal1 + sa, mask=ne, other=0.0))
    ma2h, ma2l = _df_sub(tl.load(qah2 + sb, mask=ne, other=0.0), tl.load(qal2 + sb, mask=ne, other=0.0), tl.load(qah2 + sa, mask=ne, other=0.0), tl.load(qal2 + sa, mask=ne, other=0.0))
    ma3h, ma3l = _df_sub(tl.load(qah3 + sb, mask=ne, other=0.0), tl.load(qal3 + sb, mask=ne, other=0.0), tl.load(qah3 + sa, mask=ne, other=0.0), tl.load(qal3 + sa, mask=ne, other=0.0))
    ma4h, ma4l = _df_sub(tl.load(qah4 + sb, mask=ne, other=0.0), tl.load(qal4 + sb, mask=ne, other=0.0), tl.load(qah4 + sa, mask=ne, other=0.0), tl.load(qal4 + sa, mask=ne, other=0.0))

    mb0h, mb0l = _df_sub(tl.load(qbh0 + sb, mask=ne, other=0.0), tl.load(qbl0 + sb, mask=ne, other=0.0), tl.load(qbh0 + sa, mask=ne, other=0.0), tl.load(qbl0 + sa, mask=ne, other=0.0))
    mb1h, mb1l = _df_sub(tl.load(qbh1 + sb, mask=ne, other=0.0), tl.load(qbl1 + sb, mask=ne, other=0.0), tl.load(qbh1 + sa, mask=ne, other=0.0), tl.load(qbl1 + sa, mask=ne, other=0.0))
    mb2h, mb2l = _df_sub(tl.load(qbh2 + sb, mask=ne, other=0.0), tl.load(qbl2 + sb, mask=ne, other=0.0), tl.load(qbh2 + sa, mask=ne, other=0.0), tl.load(qbl2 + sa, mask=ne, other=0.0))
    mb3h, mb3l = _df_sub(tl.load(qbh3 + sb, mask=ne, other=0.0), tl.load(qbl3 + sb, mask=ne, other=0.0), tl.load(qbh3 + sa, mask=ne, other=0.0), tl.load(qbl3 + sa, mask=ne, other=0.0))

    q2h, q2l = _df_mul(qh, ql, qh, ql)
    q3h, q3l = _df_mul(q2h, q2l, qh, ql)
    q4h, q4l = _df_mul(q2h, q2l, q2h, q2l)

    s1h, s1l = _df_mul(qh, ql, ma0h, ma0l)
    da1h, da1l = _df_sub(ma1h, ma1l, s1h, s1l)

    t1h, t1l = _df_mul(libdevice.mul_rn(2.0, qh), libdevice.mul_rn(2.0, ql), ma1h, ma1l)
    t2h, t2l = _df_mul(q2h, q2l, ma0h, ma0l)
    da2h, da2l = _df_sub(ma2h, ma2l, t1h, t1l)
    da2h, da2l = _df_add(da2h, da2l, t2h, t2l)

    c3qh, c3ql = _df_mul(3.0, 0.0, qh, ql)
    c3q2h, c3q2l = _df_mul(3.0, 0.0, q2h, q2l)
    u1h, u1l = _df_mul(c3qh, c3ql, ma2h, ma2l)
    u2h, u2l = _df_mul(c3q2h, c3q2l, ma1h, ma1l)
    u3h, u3l = _df_mul(q3h, q3l, ma0h, ma0l)
    da3h, da3l = _df_sub(ma3h, ma3l, u1h, u1l)
    da3h, da3l = _df_add(da3h, da3l, u2h, u2l)
    da3h, da3l = _df_sub(da3h, da3l, u3h, u3l)

    c6q2h, c6q2l = _df_mul(6.0, 0.0, q2h, q2l)
    v1h, v1l = _df_mul(libdevice.mul_rn(4.0, qh), libdevice.mul_rn(4.0, ql), ma3h, ma3l)
    v2h, v2l = _df_mul(c6q2h, c6q2l, ma2h, ma2l)
    v3h, v3l = _df_mul(libdevice.mul_rn(4.0, q3h), libdevice.mul_rn(4.0, q3l), ma1h, ma1l)
    v4h, v4l = _df_mul(q4h, q4l, ma0h, ma0l)
    da4h, da4l = _df_sub(ma4h, ma4l, v1h, v1l)
    da4h, da4l = _df_add(da4h, da4l, v2h, v2l)
    da4h, da4l = _df_sub(da4h, da4l, v3h, v3l)
    da4h, da4l = _df_add(da4h, da4l, v4h, v4l)

    sb1h, sb1l = _df_mul(qh, ql, mb0h, mb0l)
    db1h, db1l = _df_sub(mb1h, mb1l, sb1h, sb1l)

    tb1h, tb1l = _df_mul(libdevice.mul_rn(2.0, qh), libdevice.mul_rn(2.0, ql), mb1h, mb1l)
    tb2h, tb2l = _df_mul(q2h, q2l, mb0h, mb0l)
    db2h, db2l = _df_sub(mb2h, mb2l, tb1h, tb1l)
    db2h, db2l = _df_add(db2h, db2l, tb2h, tb2l)

    ub1h, ub1l = _df_mul(c3qh, c3ql, mb2h, mb2l)
    ub2h, ub2l = _df_mul(c3q2h, c3q2l, mb1h, mb1l)
    ub3h, ub3l = _df_mul(q3h, q3l, mb0h, mb0l)
    db3h, db3l = _df_sub(mb3h, mb3l, ub1h, ub1l)
    db3h, db3l = _df_add(db3h, db3l, ub2h, ub2l)
    db3h, db3l = _df_sub(db3h, db3l, ub3h, ub3l)

    ak_h, ak_l = _df_add(da2h, da2l, libdevice.mul_rn(-2.0 * sgn_d, da3h), libdevice.mul_rn(-2.0 * sgn_d, da3l))
    ak_h, ak_l = _df_add(ak_h, ak_l, da4h, da4l)
    sum_AK = 16.0 * (ak_h + ak_l)

    qda1h, qda1l = _df_mul(qh, ql, da1h, da1l)
    dc1h, dc1l = _df_add(qda1h, qda1l, db1h, db1l)
    qda2h, qda2l = _df_mul(qh, ql, da2h, da2l)
    dc2h, dc2l = _df_add(qda2h, qda2l, db2h, db2l)
    qda3h, qda3l = _df_mul(qh, ql, da3h, da3l)
    dc3h, dc3l = _df_add(qda3h, qda3l, db3h, db3l)

    c3dc2h, c3dc2l = _df_mul(-3.0 * sgn_d, 0.0, dc2h, dc2l)
    cd_h, cd_l = _df_add(dc1h, dc1l, c3dc2h, c3dc2l)
    cd_h, cd_l = _df_add(cd_h, cd_l, libdevice.mul_rn(2.0, dc3h), libdevice.mul_rn(2.0, dc3l))
    sum_CD = 32.0 * (cd_h + cd_l)

    return tl.where(ne, sum_AK - sum_CD, 0.0)


# ---------------------------------------------------------------------------
# 1. Fused Single-Kernel Forward & Backward (N <= 128, zero HBM intermediates)
# ---------------------------------------------------------------------------

@triton.jit
def _shrinkmax_fused_fwd_kernel(
    S_ptr,
    Eta_ptr,
    Alpha_ptr,
    Mask_ptr,
    Y_ptr,
    N_ptr,
    D_ptr,
    M,
    N,
    L_q,
    stride_sm,
    stride_sn,
    stride_mm,
    stride_mn,
    stride_ym,
    stride_yn,
    stride_eta,
    stride_alpha,
    inv_h,
    N_ITER: tl.constexpr,
    ENSURE_SUM_ONE: tl.constexpr,
    HAS_MASK: tl.constexpr,
    IS_CAUSAL: tl.constexpr,
    SAVE_STATS: tl.constexpr,
    ALPHA_MODE: tl.constexpr,
    SINGLE_TILE: tl.constexpr,
    BLOCK_N: tl.constexpr,
    BLOCK_K: tl.constexpr,
):
    row = tl.program_id(axis=0)
    offs = tl.arange(0, BLOCK_N)
    in_b = offs < N
    valid = in_b

    if IS_CAUSAL:
        q_idx = row % L_q
        k_limit = tl.minimum(q_idx + 1, N)
        valid = valid & (offs <= q_idx)
    else:
        q_idx = N
        k_limit = N

    if HAS_MASK:
        mv = tl.load(Mask_ptr + row * stride_mm + offs * stride_mn, mask=in_b, other=0)
        valid = valid & (mv != 0)

    s_raw = tl.load(S_ptr + row * stride_sm + offs * stride_sn, mask=valid, other=-float("inf")).to(tl.float32)
    valid = valid & (s_raw > -1e30)
    m_valid = tl.sum(valid.to(tl.float32), axis=0)
    y_ptrs = Y_ptr + row * stride_ym + offs * stride_yn

    if m_valid <= 0.0:
        tl.store(y_ptrs, tl.zeros((BLOCK_N,), dtype=tl.float32).to(Y_ptr.dtype.element_ty), mask=in_b)
        if SAVE_STATS:
            tl.store(N_ptr + row * N + offs, tl.full((BLOCK_N,), 1.0, dtype=tl.float32), mask=in_b)
            tl.store(D_ptr + row * N + offs, tl.zeros((BLOCK_N,), dtype=tl.float32), mask=in_b)
        return

    s_max = tl.max(tl.where(valid, s_raw, -float("inf")), axis=0)
    s_q = tl.where(valid, s_raw - s_max, 0.0)

    eta = tl.maximum(tl.load(Eta_ptr + row * stride_eta).to(tl.float32), 0.0)
    alpha = tl.maximum(tl.load(Alpha_ptr + row * stride_alpha).to(tl.float32), 1e-4)

    if SINGLE_TILE:
        diff = s_q[:, None] - s_q[None, :]
        u = tl.abs(diff) * inv_h
        t = tl.maximum(u - 0.5, 0.0)
        w = tl.maximum(1.0 - 4.0 * t * t, 0.0)
        K = tl.where(valid[:, None] & valid[None, :], w * w, 0.0)
        n_acc = tl.sum(K, axis=1)
        num_acc = tl.sum(K * (-diff), axis=1)
    else:
        n_acc = tl.zeros((BLOCK_N,), dtype=tl.float32)
        num_acc = tl.zeros((BLOCK_N,), dtype=tl.float32)

        for k_start in range(0, k_limit, BLOCK_K):
            offs_k = k_start + tl.arange(0, BLOCK_K)
            k_in = offs_k < k_limit
            valid_k = k_in
            if HAS_MASK:
                mk = tl.load(Mask_ptr + row * stride_mm + offs_k * stride_mn, mask=k_in, other=0)
                valid_k = valid_k & (mk != 0)
            sk_raw = tl.load(S_ptr + row * stride_sm + offs_k * stride_sn, mask=valid_k, other=-float("inf")).to(tl.float32)
            valid_k = valid_k & (sk_raw > -1e30)
            s_k = tl.where(valid_k, sk_raw - s_max, 0.0)

            diff = s_q[:, None] - s_k[None, :]
            u = tl.abs(diff) * inv_h
            t = tl.maximum(u - 0.5, 0.0)
            w = tl.maximum(1.0 - 4.0 * t * t, 0.0)
            K = tl.where(valid[:, None] & valid_k[None, :], w * w, 0.0)

            n_acc += tl.sum(K, axis=1)
            num_acc += tl.sum(K * (-diff), axis=1)

    n_safe = tl.maximum(n_acc, 1.0)
    d_q = tl.where(valid, num_acc / n_safe, 0.0)
    gamma = tl.exp(-eta * tl.log(1.0 + n_safe))
    s_tilde = tl.where(valid, s_q + (1.0 - gamma) * d_q, 0.0)

    if SAVE_STATS:
        tl.store(N_ptr + row * N + offs, n_safe, mask=in_b)
        tl.store(D_ptr + row * N + offs, d_q, mask=in_b)

    y = _tsallis_stage2_unsorted(s_tilde, valid, m_valid, offs, alpha, N_ITER, ENSURE_SUM_ONE, ALPHA_MODE, False)
    tl.store(y_ptrs, y.to(Y_ptr.dtype.element_ty), mask=in_b)


@triton.jit
def _shrinkmax_fused_bwd_kernel(
    Y_ptr,
    DY_ptr,
    S_ptr,
    N_ptr,
    D_ptr,
    Eta_ptr,
    Alpha_ptr,
    Mask_ptr,
    DS_ptr,
    DEta_ptr,
    DAlpha_ptr,
    M,
    N,
    L_q,
    stride_ym,
    stride_yn,
    stride_dym,
    stride_dyn,
    stride_sm,
    stride_sn,
    stride_mm,
    stride_mn,
    stride_dsm,
    stride_dsn,
    stride_eta,
    stride_alpha,
    inv_h,
    HAS_MASK: tl.constexpr,
    IS_CAUSAL: tl.constexpr,
    NEEDS_S_GRAD: tl.constexpr,
    NEEDS_ETA_GRAD: tl.constexpr,
    NEEDS_ALPHA_GRAD: tl.constexpr,
    ALPHA_MODE: tl.constexpr,
    SINGLE_TILE: tl.constexpr,
    BLOCK_N: tl.constexpr,
    BLOCK_K: tl.constexpr,
):
    row = tl.program_id(axis=0)
    offs = tl.arange(0, BLOCK_N)
    in_b = offs < N
    valid = in_b

    if IS_CAUSAL:
        q_idx = row % L_q
        k_limit = tl.minimum(q_idx + 1, N)
        valid = valid & (offs <= q_idx)
    else:
        q_idx = N
        k_limit = N

    if HAS_MASK:
        mv = tl.load(Mask_ptr + row * stride_mm + offs * stride_mn, mask=in_b, other=0)
        valid = valid & (mv != 0)

    s_raw = tl.load(S_ptr + row * stride_sm + offs * stride_sn, mask=valid, other=-float("inf")).to(tl.float32)
    valid = valid & (s_raw > -1e30)
    has_valid = tl.sum(valid.to(tl.int32), axis=0) > 0
    s_max = tl.where(has_valid, tl.max(tl.where(valid, s_raw, -float("inf")), axis=0), 0.0)
    s = tl.where(valid, s_raw - s_max, 0.0)

    y = tl.load(Y_ptr + row * stride_ym + offs * stride_yn, mask=valid, other=0.0).to(tl.float32)
    dy = tl.load(DY_ptr + row * stride_dym + offs * stride_dyn, mask=valid, other=0.0).to(tl.float32)
    n_safe = tl.load(N_ptr + row * N + offs, mask=valid, other=1.0).to(tl.float32)
    d_diff = tl.load(D_ptr + row * N + offs, mask=valid, other=0.0).to(tl.float32)

    eta = tl.maximum(tl.load(Eta_ptr + row * stride_eta).to(tl.float32), 0.0)
    alpha = tl.maximum(tl.load(Alpha_ptr + row * stride_alpha).to(tl.float32), 1e-4)

    active = valid & (y > 0.0)
    g = _compute_g_vjp(y, active, alpha, ALPHA_MODE)
    Z = tl.sum(g, axis=0)
    has_mass = Z > 0.0
    Z_safe = tl.where(has_mass, Z, 1.0)
    gbar = tl.sum(g * dy, axis=0) / Z_safe
    u = tl.where(active & has_mass, g * (dy - gbar), 0.0)

    if NEEDS_ALPHA_GRAD:
        y_safe = tl.where(active, y, 1.0)
        log_y = tl.where(active, tl.log(y_safe), 0.0)
        am1 = alpha - 1.0
        if tl.abs(am1) < 1e-3:
            log_y2 = log_y * log_y
            A = 0.5 * log_y2 + (am1 / 3.0) * log_y2 * log_y + (am1 * am1 / 8.0) * log_y2 * log_y2
        else:
            p_am1 = tl.where(active, tl.exp(am1 * log_y), 1.0)
            A = (am1 * p_am1 * log_y - (p_am1 - 1.0)) / (am1 * am1)
        A = tl.where(active, A, 0.0)
        A_bar = tl.sum(g * A, axis=0) / Z_safe
        dp_dalpha = tl.where(active & has_mass, g * (A_bar - A), 0.0)
        tl.store(DAlpha_ptr + row, tl.sum(dy * dp_dalpha, axis=0))

    log1p_n = tl.log(1.0 + n_safe)
    gamma = tl.exp(-eta * log1p_n)

    if NEEDS_ETA_GRAD:
        d_eta = tl.sum(tl.where(valid, u * gamma * log1p_n * d_diff, 0.0), axis=0)
        tl.store(DEta_ptr + row, d_eta)

    if NEEDS_S_GRAD:
        one_m_g = 1.0 - gamma
        b = tl.where(valid, u * one_m_g / n_safe, 0.0)
        c = tl.where(valid, u * d_diff * (eta * gamma / (1.0 + n_safe) - one_m_g / n_safe), 0.0)

        if SINGLE_TILE:
            diff = s[:, None] - s[None, :]
            abs_u = tl.abs(diff) * inv_h
            t = tl.maximum(abs_u - 0.5, 0.0)
            w = tl.maximum(1.0 - 4.0 * t * t, 0.0)
            K = w * w
            sgn = tl.where(diff > 0.0, 1.0, tl.where(diff < 0.0, -1.0, 0.0))
            Kp = -16.0 * t * w * sgn * inv_h
            pair_valid = valid[:, None] & valid[None, :]
            K = tl.where(pair_valid, K, 0.0)
            Kp = tl.where(pair_valid, Kp, 0.0)
            b_diff = b[:, None] - b[None, :]
            c_sum = c[:, None] + c[None, :]
            g_acc = tl.sum(Kp * (c_sum + b_diff * (-diff)) - b_diff * K, axis=1)
        else:
            g_acc = tl.zeros((BLOCK_N,), dtype=tl.float32)
            for k_start in range(0, k_limit, BLOCK_K):
                offs_k = k_start + tl.arange(0, BLOCK_K)
                k_in = offs_k < k_limit
                valid_k = k_in
                if HAS_MASK:
                    mk = tl.load(Mask_ptr + row * stride_mm + offs_k * stride_mn, mask=k_in, other=0)
                    valid_k = valid_k & (mk != 0)
                sk_raw = tl.load(S_ptr + row * stride_sm + offs_k * stride_sn, mask=valid_k, other=-float("inf")).to(tl.float32)
                valid_k = valid_k & (sk_raw > -1e30)
                s_k = tl.where(valid_k, sk_raw - s_max, 0.0)

                y_k = tl.load(Y_ptr + row * stride_ym + offs_k * stride_yn, mask=valid_k, other=0.0).to(tl.float32)
                dy_k = tl.load(DY_ptr + row * stride_dym + offs_k * stride_dyn, mask=valid_k, other=0.0).to(tl.float32)
                nk = tl.load(N_ptr + row * N + offs_k, mask=valid_k, other=1.0).to(tl.float32)
                dk = tl.load(D_ptr + row * N + offs_k, mask=valid_k, other=0.0).to(tl.float32)

                act_k = valid_k & (y_k > 0.0)
                gk = _compute_g_vjp(y_k, act_k, alpha, ALPHA_MODE)
                uk = tl.where(act_k & has_mass, gk * (dy_k - gbar), 0.0)
                gam_k = tl.exp(-eta * tl.log(1.0 + nk))
                omg_k = 1.0 - gam_k
                bk = tl.where(valid_k, uk * omg_k / nk, 0.0)
                ck = tl.where(valid_k, uk * dk * (eta * gam_k / (1.0 + nk) - omg_k / nk), 0.0)

                diff = s[:, None] - s_k[None, :]
                abs_u = tl.abs(diff) * inv_h
                t = tl.maximum(abs_u - 0.5, 0.0)
                w = tl.maximum(1.0 - 4.0 * t * t, 0.0)
                K = w * w
                sgn = tl.where(diff > 0.0, 1.0, tl.where(diff < 0.0, -1.0, 0.0))
                Kp = -16.0 * t * w * sgn * inv_h

                pair_valid = valid[:, None] & valid_k[None, :]
                K = tl.where(pair_valid, K, 0.0)
                Kp = tl.where(pair_valid, Kp, 0.0)

                b_diff = b[:, None] - bk[None, :]
                c_sum = c[:, None] + ck[None, :]
                term = Kp * (c_sum + b_diff * (-diff)) - b_diff * K
                g_acc += tl.sum(term, axis=1)

        g_s = tl.where(valid, u + g_acc, 0.0)
        tl.store(DS_ptr + row * stride_dsm + offs * stride_dsn, g_s.to(DS_ptr.dtype.element_ty), mask=in_b)


# ---------------------------------------------------------------------------
# 2. O(N log N) DoubleFloat Integer-Tile 6-Moment Scan Forward (N > 128)
# ---------------------------------------------------------------------------

@triton.jit
def _prepare_sort_key_kernel(
    S_ptr,
    Mask_ptr,
    Key_ptr,
    NValid_ptr,
    M,
    N,
    L_q,
    stride_sm,
    stride_sn,
    stride_mm,
    stride_mn,
    HAS_MASK: tl.constexpr,
    IS_CAUSAL: tl.constexpr,
    BLOCK_C: tl.constexpr,
):
    row = tl.program_id(axis=0)
    if IS_CAUSAL:
        q_idx = row % L_q
        k_limit = tl.minimum(q_idx + 1, N)
    else:
        k_limit = N

    cnt = tl.zeros((), dtype=tl.int32)
    for c_start in range(0, N, BLOCK_C):
        offs = c_start + tl.arange(0, BLOCK_C)
        in_b = offs < N
        valid = in_b & (offs < k_limit)
        if HAS_MASK:
            mv = tl.load(Mask_ptr + row * stride_mm + offs * stride_mn, mask=in_b, other=0)
            valid = valid & (mv != 0)
        s_raw = tl.load(S_ptr + row * stride_sm + offs * stride_sn, mask=valid, other=-float("inf")).to(tl.float32)
        valid = valid & (s_raw > -1e30)
        cnt += tl.sum(valid.to(tl.int32), axis=0)
        key = tl.where(valid, s_raw, float("inf"))
        tl.store(Key_ptr + row * N + offs, key, mask=in_b)

    tl.store(NValid_ptr + row, cnt)


@triton.jit
def _scan_prefix_fwd_kernel(
    X_sorted_ptr,
    NValid_ptr,
    B_sorted_ptr,
    PH_ptr,
    PL_ptr,
    M,
    N,
    stride_p_plane,
    inv_h_f64,
    BLOCK_C: tl.constexpr,
):
    row = tl.program_id(axis=0)
    n_v = tl.load(NValid_ptr + row)
    np1 = N + 1
    row_off = row * np1

    p1h = PH_ptr + 0 * stride_p_plane + row_off; p1l = PL_ptr + 0 * stride_p_plane + row_off
    p2h = PH_ptr + 1 * stride_p_plane + row_off; p2l = PL_ptr + 1 * stride_p_plane + row_off
    p3h = PH_ptr + 2 * stride_p_plane + row_off; p3l = PL_ptr + 2 * stride_p_plane + row_off
    p4h = PH_ptr + 3 * stride_p_plane + row_off; p4l = PL_ptr + 3 * stride_p_plane + row_off
    p5h = PH_ptr + 4 * stride_p_plane + row_off; p5l = PL_ptr + 4 * stride_p_plane + row_off

    tl.store(p1h, 0.0); tl.store(p1l, 0.0)
    tl.store(p2h, 0.0); tl.store(p2l, 0.0)
    tl.store(p3h, 0.0); tl.store(p3l, 0.0)
    tl.store(p4h, 0.0); tl.store(p4l, 0.0)
    tl.store(p5h, 0.0); tl.store(p5l, 0.0)

    a1h = 0.0; a1l = 0.0
    a2h = 0.0; a2l = 0.0
    a3h = 0.0; a3l = 0.0
    a4h = 0.0; a4l = 0.0
    a5h = 0.0; a5l = 0.0

    for c_start in range(0, n_v, BLOCK_C):
        offs = c_start + tl.arange(0, BLOCK_C)
        in_v = offs < n_v
        x = tl.load(X_sorted_ptr + row * N + offs, mask=in_v, other=0.0).to(tl.float64)
        z = x * inv_h_f64
        b_fl = tl.floor(z)
        tl.store(B_sorted_ptr + row * N + offs, b_fl.to(tl.int32), mask=in_v)

        r_f64 = tl.where(in_v, z - b_fl, 0.0)
        r = r_f64.to(tl.float32)
        rl = (r_f64 - r.to(tl.float64)).to(tl.float32)

        r2h, r2l = _df_mul(r, rl, r, rl)
        r3h, r3l = _df_mul(r2h, r2l, r, rl)
        r4h, r4l = _df_mul(r2h, r2l, r2h, r2l)
        r5h, r5l = _df_mul(r4h, r4l, r, rl)

        h1, l1 = tl.associative_scan((r, rl), axis=0, combine_fn=_twosum_combine)
        h2, l2 = tl.associative_scan((r2h, r2l), axis=0, combine_fn=_twosum_combine)
        h3, l3 = tl.associative_scan((r3h, r3l), axis=0, combine_fn=_twosum_combine)
        h4, l4 = tl.associative_scan((r4h, r4l), axis=0, combine_fn=_twosum_combine)
        h5, l5 = tl.associative_scan((r5h, r5l), axis=0, combine_fn=_twosum_combine)

        s1h, s1l = _twosum_combine(h1, l1, a1h, a1l)
        s2h, s2l = _twosum_combine(h2, l2, a2h, a2l)
        s3h, s3l = _twosum_combine(h3, l3, a3h, a3l)
        s4h, s4l = _twosum_combine(h4, l4, a4h, a4l)
        s5h, s5l = _twosum_combine(h5, l5, a5h, a5l)

        tl.store(p1h + offs + 1, s1h, mask=in_v); tl.store(p1l + offs + 1, s1l, mask=in_v)
        tl.store(p2h + offs + 1, s2h, mask=in_v); tl.store(p2l + offs + 1, s2l, mask=in_v)
        tl.store(p3h + offs + 1, s3h, mask=in_v); tl.store(p3l + offs + 1, s3l, mask=in_v)
        tl.store(p4h + offs + 1, s4h, mask=in_v); tl.store(p4l + offs + 1, s4l, mask=in_v)
        tl.store(p5h + offs + 1, s5h, mask=in_v); tl.store(p5l + offs + 1, s5l, mask=in_v)

        last = offs == (tl.minimum(c_start + BLOCK_C, n_v) - 1)
        a1h = tl.sum(tl.where(last, s1h, 0.0), axis=0); a1l = tl.sum(tl.where(last, s1l, 0.0), axis=0)
        a2h = tl.sum(tl.where(last, s2h, 0.0), axis=0); a2l = tl.sum(tl.where(last, s2l, 0.0), axis=0)
        a3h = tl.sum(tl.where(last, s3h, 0.0), axis=0); a3l = tl.sum(tl.where(last, s3l, 0.0), axis=0)
        a4h = tl.sum(tl.where(last, s4h, 0.0), axis=0); a4l = tl.sum(tl.where(last, s4l, 0.0), axis=0)
        a5h = tl.sum(tl.where(last, s5h, 0.0), axis=0); a5l = tl.sum(tl.where(last, s5l, 0.0), axis=0)


@triton.jit
def _scan_query_fwd_kernel(
    X_sorted_ptr,
    NValid_ptr,
    B_sorted_ptr,
    PH_ptr,
    PL_ptr,
    Eta_ptr,
    Stilde_sorted_ptr,
    NSafe_sorted_ptr,
    MuMinusZ_sorted_ptr,
    M,
    N,
    stride_p_plane,
    stride_eta,
    h_f64,
    inv_h_f64,
    SAVE_STATS: tl.constexpr,
    BLOCK_Q: tl.constexpr,
    MAX_LOG_N: tl.constexpr,
):
    row = tl.program_id(axis=0)
    q_block = tl.program_id(axis=1)
    q_start = q_block * BLOCK_Q
    offs_q = q_start + tl.arange(0, BLOCK_Q)
    q_in = offs_q < N

    n_v = tl.load(NValid_ptr + row)
    st_ptrs = Stilde_sorted_ptr + row * N + offs_q

    if q_start >= n_v:
        tl.store(st_ptrs, tl.full((BLOCK_Q,), -float("inf"), dtype=tl.float32), mask=q_in)
        if SAVE_STATS:
            tl.store(NSafe_sorted_ptr + row * N + offs_q, tl.full((BLOCK_Q,), 1.0, dtype=tl.float32), mask=q_in)
            tl.store(MuMinusZ_sorted_ptr + row * N + offs_q, tl.zeros((BLOCK_Q,), dtype=tl.float32), mask=q_in)
        return

    valid_q = q_in & (offs_q < n_v)
    x_row_ptr = X_sorted_ptr + row * N
    b_row_ptr = B_sorted_ptr + row * N
    x_q_f32 = tl.load(x_row_ptr + offs_q, mask=valid_q, other=0.0)
    b_q = tl.load(b_row_ptr + offs_q, mask=valid_q, other=0)

    r_f64 = x_q_f32.to(tl.float64) * inv_h_f64 - b_q.to(tl.float64)
    rqh = r_f64.to(tl.float32)
    rql = (r_f64 - rqh.to(tl.float64)).to(tl.float32)

    h32 = tl.full((), h_f64, tl.float32)
    L1 = _bs_right_x(x_row_ptr, n_v, x_q_f32 - h32, BLOCK_Q, MAX_LOG_N)
    L2 = _bs_left_x(x_row_ptr, n_v, x_q_f32 - 0.5 * h32, BLOCK_Q, MAX_LOG_N)
    R2 = _bs_right_x(x_row_ptr, n_v, x_q_f32 + 0.5 * h32, BLOCK_Q, MAX_LOG_N)
    R1 = _bs_left_x(x_row_ptr, n_v, x_q_f32 + h32, BLOCK_Q, MAX_LOG_N)
    T0 = _bs_left_b(b_row_ptr, n_v, b_q, BLOCK_Q, MAX_LOG_N)
    T1 = _bs_left_b(b_row_ptr, n_v, b_q + 1, BLOCK_Q, MAX_LOG_N)

    M_L = tl.minimum(tl.maximum(T0, L1), L2)
    C1 = tl.minimum(tl.maximum(T0, L2), R2)
    C2 = tl.minimum(tl.maximum(T1, L2), R2)
    M_R = tl.minimum(tl.maximum(T1, R2), R1)

    np1 = N + 1
    row_off = row * np1
    ph1 = PH_ptr + 0 * stride_p_plane + row_off; pl1 = PL_ptr + 0 * stride_p_plane + row_off
    ph2 = PH_ptr + 1 * stride_p_plane + row_off; pl2 = PL_ptr + 1 * stride_p_plane + row_off
    ph3 = PH_ptr + 2 * stride_p_plane + row_off; pl3 = PL_ptr + 2 * stride_p_plane + row_off
    ph4 = PH_ptr + 3 * stride_p_plane + row_off; pl4 = PL_ptr + 3 * stride_p_plane + row_off
    ph5 = PH_ptr + 4 * stride_p_plane + row_off; pl5 = PL_ptr + 4 * stride_p_plane + row_off

    qm1h, qm1l = _df_add(rqh, rql, 1.0, 0.0)
    qp1h, qp1l = _df_add(rqh, rql, -1.0, 0.0)

    ca, da = _core_fwd_tile_df(ph1, pl1, L2, C1, qm1h, qm1l)
    cb, db = _core_fwd_tile_df(ph1, pl1, C1, C2, rqh, rql)
    cc, dc = _core_fwd_tile_df(ph1, pl1, C2, R2, qp1h, qp1l)

    wla, wdla = _wing_fwd_tile_df(ph1, pl1, ph2, pl2, ph3, pl3, ph4, pl4, ph5, pl5, L1, M_L, qm1h, qm1l, -1.0)
    wlb, wdlb = _wing_fwd_tile_df(ph1, pl1, ph2, pl2, ph3, pl3, ph4, pl4, ph5, pl5, M_L, L2, rqh, rql, -1.0)
    wra, wdra = _wing_fwd_tile_df(ph1, pl1, ph2, pl2, ph3, pl3, ph4, pl4, ph5, pl5, R2, M_R, rqh, rql, +1.0)
    wrb, wdrb = _wing_fwd_tile_df(ph1, pl1, ph2, pl2, ph3, pl3, ph4, pl4, ph5, pl5, M_R, R1, qp1h, qp1l, +1.0)

    nh = ca + cb + cc + wla + wlb + wra + wrb
    nh_safe = tl.maximum(nh, 1.0)
    sum_wd = da + db + dc + wdla + wdlb + wdra + wdrb
    mu_minus_z = tl.where(valid_q, sum_wd / nh_safe, 0.0)

    eta = tl.maximum(tl.load(Eta_ptr + row * stride_eta).to(tl.float32), 0.0)
    gam = tl.exp(-eta * tl.log(1.0 + nh_safe))
    x_max = tl.load(x_row_ptr + (n_v - 1))
    s_tilde = tl.where(valid_q, (x_q_f32 - x_max) + h32 * (1.0 - gam) * mu_minus_z, -float("inf"))

    tl.store(st_ptrs, s_tilde, mask=q_in)
    if SAVE_STATS:
        tl.store(NSafe_sorted_ptr + row * N + offs_q, tl.where(valid_q, nh_safe, 1.0), mask=q_in)
        tl.store(MuMinusZ_sorted_ptr + row * N + offs_q, mu_minus_z, mask=q_in)


@triton.jit
def _tsallis_sorted_fwd_scatter_kernel(
    Stilde_sorted_ptr,
    Asc_ptr,
    NValid_ptr,
    Alpha_ptr,
    Y_ptr,
    M,
    N,
    stride_ym,
    stride_yn,
    stride_alpha,
    N_ITER: tl.constexpr,
    ENSURE_SUM_ONE: tl.constexpr,
    ALPHA_MODE: tl.constexpr,
    BLOCK_N: tl.constexpr,
):
    """Stage 2 on ascending-sorted stilde_sorted[0..n_v-1] + direct scatter to Y."""
    row = tl.program_id(axis=0)
    offs = tl.arange(0, BLOCK_N)
    in_b = offs < N
    n_v = tl.load(NValid_ptr + row)

    if n_v <= 0:
        tl.store(Y_ptr + row * stride_ym + offs * stride_yn, tl.zeros((BLOCK_N,), dtype=tl.float32).to(Y_ptr.dtype.element_ty), mask=in_b)
        return

    in_v = offs < n_v
    mapped_idx = tl.where(in_v, n_v - 1 - offs, offs)
    safe_idx = tl.where(in_b, mapped_idx, 0)
    col_idx = tl.load(Asc_ptr + row * N + safe_idx, mask=in_b, other=0).to(tl.int32)
    z_max = tl.load(Stilde_sorted_ptr + row * N + (n_v - 1)).to(tl.float32)
    z_raw = tl.load(Stilde_sorted_ptr + row * N + safe_idx, mask=in_v, other=0.0).to(tl.float32)
    z = tl.where(in_v, z_raw - z_max, 0.0)

    if ALPHA_MODE == 1:
        p = tl.where(in_v, tl.exp(z), 0.0)
        y = p / tl.maximum(tl.sum(p, axis=0), 1e-30)
    elif ALPHA_MODE == 2:
        u_desc = tl.where(in_v, z, 0.0)
        zeros = tl.zeros_like(u_desc)
        S1h, S1l = tl.associative_scan((u_desc, zeros), axis=0, combine_fn=_twosum_combine)
        S1_val = S1h + S1l
        k_range = (offs + 1).to(tl.float32)
        cond = in_v & ((1.0 + k_range * u_desc) > S1_val)
        k_star = tl.maximum(tl.max(tl.where(cond, offs + 1, 0), axis=0), 1)
        S_k = tl.sum(tl.where((offs + 1) == k_star, S1_val, 0.0), axis=0)
        tau = (S_k - 1.0) / k_star.to(tl.float32)
        y = tl.where(in_v, tl.maximum(z - tau, 0.0), 0.0)
        if ENSURE_SUM_ONE:
            y_sum = tl.sum(y, axis=0)
            y = tl.where(y_sum > 0.0, y / tl.maximum(y_sum, 1e-30), 0.0)
    elif ALPHA_MODE == 3:
        u_desc = tl.where(in_v, 0.5 * z, 0.0)
        zeros = tl.zeros_like(u_desc)
        S1h, S1l = tl.associative_scan((u_desc, zeros), axis=0, combine_fn=_twosum_combine)
        u2h, u2l = _two_prod(u_desc, u_desc)
        S2h, S2l = tl.associative_scan((u2h, u2l), axis=0, combine_fn=_twosum_combine)
        k_range = (offs + 1).to(tl.float32)
        S1_val = S1h + S1l
        mu_k = S1_val / k_range
        S1sq_h, S1sq_l = _df_mul(S1h, S1l, S1h, S1l)
        mean_sq_h = libdevice.div_rn(S1sq_h, k_range)
        p_h, p_l = _two_prod(mean_sq_h, k_range)
        rem_h, rem_l = _df_sub(S1sq_h, S1sq_l, p_h, p_l)
        mean_sq_l = libdevice.div_rn(libdevice.add_rn(rem_h, rem_l), k_range)
        ss_h, ss_l = _df_sub(S2h, S2l, mean_sq_h, mean_sq_l)
        SS_k = tl.maximum(ss_h + ss_l, 0.0)
        delta_k = tl.sqrt(tl.maximum(1.0 - SS_k, 0.0) / k_range)
        tau_k = mu_k - delta_k
        cond = in_v & (SS_k <= 1.0) & (u_desc > tau_k)
        k_star = tl.maximum(tl.max(tl.where(cond, offs + 1, 0), axis=0), 1)
        tau_star = tl.sum(tl.where((offs + 1) == k_star, tau_k, 0.0), axis=0)
        root = tl.where(in_v, tl.maximum(0.5 * z - tau_star, 0.0), 0.0)
        y = root * root
        if ENSURE_SUM_ONE:
            y_sum = tl.sum(y, axis=0)
            y = tl.where(y_sum > 0.0, y / tl.maximum(y_sum, 1e-30), 0.0)
    else:
        alpha = tl.maximum(tl.load(Alpha_ptr + row * stride_alpha).to(tl.float32), 1e-4)
        am1 = alpha - 1.0
        m_valid = n_v.to(tl.float32)
        if tl.abs(am1) < 1e-5:
            p = tl.where(in_v, tl.exp(z), 0.0)
            y = p / tl.maximum(tl.sum(p, axis=0), 1e-30)
        else:
            log_m = tl.log(m_valid)
            tau_lo = 0.0
            tau_hi = -libdevice.expm1(-am1 * log_m) / am1
            if ALPHA_MODE == 5:
                y = _tsallis_newton_gt1(z, in_v, tau_lo, tau_hi, am1, N_ITER)
            elif ALPHA_MODE == 4:
                y = _tsallis_newton_lt1(z, in_v, tau_lo, tau_hi, 1.0 - alpha, N_ITER)
            else:
                if alpha > 1.0:
                    y = _tsallis_newton_gt1(z, in_v, tau_lo, tau_hi, am1, N_ITER)
                else:
                    y = _tsallis_newton_lt1(z, in_v, tau_lo, tau_hi, 1.0 - alpha, N_ITER)
            if ENSURE_SUM_ONE:
                y_sum = tl.sum(y, axis=0)
                y = tl.where(y_sum > 0.0, y / tl.maximum(y_sum, 1e-30), 0.0)

    tl.store(Y_ptr + row * stride_ym + col_idx * stride_yn, y.to(Y_ptr.dtype.element_ty), mask=in_b)


@triton.jit
def _scatter_sorted_to_2d_kernel(
    Src_sorted_ptr,
    Asc_ptr,
    NValid_ptr,
    Dst_ptr,
    M,
    N,
    stride_dm,
    stride_dn,
    FILL_INVALID_NEG_INF: tl.constexpr,
    BLOCK_C: tl.constexpr,
):
    row = tl.program_id(axis=0)
    n_v = tl.load(NValid_ptr + row)
    for c_start in range(0, N, BLOCK_C):
        offs = c_start + tl.arange(0, BLOCK_C)
        in_b = offs < N
        in_v = offs < n_v
        col = tl.load(Asc_ptr + row * N + offs, mask=in_b, other=0).to(tl.int32)
        val = tl.load(Src_sorted_ptr + row * N + offs, mask=in_v, other=0.0).to(tl.float32)
        if FILL_INVALID_NEG_INF:
            val = tl.where(in_v, val, -float("inf"))
        else:
            val = tl.where(in_v, val, 0.0)
        tl.store(Dst_ptr + row * stride_dm + col * stride_dn, val.to(Dst_ptr.dtype.element_ty), mask=in_b)


# ---------------------------------------------------------------------------
# 3. O(N) DoubleFloat Exact Scan Backward (ZERO re-sorting, arbitrary N)
# ---------------------------------------------------------------------------

@triton.jit
def _scan_bwd_prep_prefix_kernel(
    Y_ptr,
    DY_ptr,
    X_sorted_ptr,
    Asc_ptr,
    NValid_ptr,
    B_sorted_ptr,
    NSafe_sorted_ptr,
    MuMinusZ_sorted_ptr,
    Eta_ptr,
    Alpha_ptr,
    U_sorted_ptr,
    C1_sorted_ptr,
    C2_sorted_ptr,
    QH_ptr,
    QL_ptr,
    DEta_ptr,
    DAlpha_ptr,
    M,
    N,
    stride_ym,
    stride_yn,
    stride_dym,
    stride_dyn,
    stride_q_plane,
    stride_eta,
    stride_alpha,
    h_f32,
    inv_h_f64,
    NEEDS_S_GRAD: tl.constexpr,
    NEEDS_ETA_GRAD: tl.constexpr,
    NEEDS_ALPHA_GRAD: tl.constexpr,
    ALPHA_MODE: tl.constexpr,
    BLOCK_C: tl.constexpr,
):
    """
    Chunked 1D DoubleFloat backward prep in sorted order (ZERO re-sort):
      Pass A: compute Tsallis row scalars (Z, gbar, and A_bar if NEEDS_ALPHA_GRAD).
      Pass B: compute u_sorted, c1, c2_tilde, d_eta, and 13 DoubleFloat prefix sums (P1..4, QA0..4, QB0..3).
    """
    row = tl.program_id(axis=0)
    n_v = tl.load(NValid_ptr + row)

    if n_v <= 0:
        if NEEDS_ETA_GRAD:
            tl.store(DEta_ptr + row, 0.0)
        if NEEDS_ALPHA_GRAD:
            tl.store(DAlpha_ptr + row, 0.0)
        return

    eta = tl.maximum(tl.load(Eta_ptr + row * stride_eta).to(tl.float32), 0.0)
    alpha = tl.maximum(tl.load(Alpha_ptr + row * stride_alpha).to(tl.float32), 1e-4)
    am1 = alpha - 1.0

    # Pass A: accumulate row scalars
    Z_acc = tl.zeros((), dtype=tl.float32)
    gdy_acc = tl.zeros((), dtype=tl.float32)
    gA_acc = tl.zeros((), dtype=tl.float32)
    dyg_acc = tl.zeros((), dtype=tl.float32)
    dygA_acc = tl.zeros((), dtype=tl.float32)

    for c_start in range(0, n_v, BLOCK_C):
        offs = c_start + tl.arange(0, BLOCK_C)
        in_v = offs < n_v
        col = tl.load(Asc_ptr + row * N + offs, mask=in_v, other=0).to(tl.int32)
        y = tl.load(Y_ptr + row * stride_ym + col * stride_yn, mask=in_v, other=0.0).to(tl.float32)
        dy = tl.load(DY_ptr + row * stride_dym + col * stride_dyn, mask=in_v, other=0.0).to(tl.float32)
        active = in_v & (y > 0.0)
        g = _compute_g_vjp(y, active, alpha, ALPHA_MODE)
        Z_acc += tl.sum(g, axis=0)
        gdy_acc += tl.sum(g * dy, axis=0)

        if NEEDS_ALPHA_GRAD:
            y_safe = tl.where(active, y, 1.0)
            log_y = tl.where(active, tl.log(y_safe), 0.0)
            if tl.abs(am1) < 1e-3:
                log_y2 = log_y * log_y
                A = 0.5 * log_y2 + (am1 / 3.0) * log_y2 * log_y + (am1 * am1 / 8.0) * log_y2 * log_y2
            else:
                p_am1 = tl.where(active, tl.exp(am1 * log_y), 1.0)
                A = (am1 * p_am1 * log_y - (p_am1 - 1.0)) / (am1 * am1)
            A = tl.where(active, A, 0.0)
            gA = g * A
            gA_acc += tl.sum(gA, axis=0)
            dyg_acc += tl.sum(dy * g, axis=0)
            dygA_acc += tl.sum(dy * gA, axis=0)

    has_mass = Z_acc > 0.0
    Z_safe = tl.where(has_mass, Z_acc, 1.0)
    gbar = gdy_acc / Z_safe

    if NEEDS_ALPHA_GRAD:
        A_bar = gA_acc / Z_safe
        d_alpha = tl.where(has_mass, A_bar * dyg_acc - dygA_acc, 0.0)
        tl.store(DAlpha_ptr + row, d_alpha)

    d_eta_acc = tl.zeros((), dtype=tl.float32)

    if NEEDS_S_GRAD:
        np1 = N + 1
        row_off = row * np1
        p1h = QH_ptr + 0 * stride_q_plane + row_off; p1l = QL_ptr + 0 * stride_q_plane + row_off
        p2h = QH_ptr + 1 * stride_q_plane + row_off; p2l = QL_ptr + 1 * stride_q_plane + row_off
        p3h = QH_ptr + 2 * stride_q_plane + row_off; p3l = QL_ptr + 2 * stride_q_plane + row_off
        p4h = QH_ptr + 3 * stride_q_plane + row_off; p4l = QL_ptr + 3 * stride_q_plane + row_off
        qa0h = QH_ptr + 4 * stride_q_plane + row_off; qa0l = QL_ptr + 4 * stride_q_plane + row_off
        qa1h = QH_ptr + 5 * stride_q_plane + row_off; qa1l = QL_ptr + 5 * stride_q_plane + row_off
        qa2h = QH_ptr + 6 * stride_q_plane + row_off; qa2l = QL_ptr + 6 * stride_q_plane + row_off
        qa3h = QH_ptr + 7 * stride_q_plane + row_off; qa3l = QL_ptr + 7 * stride_q_plane + row_off
        qa4h = QH_ptr + 8 * stride_q_plane + row_off; qa4l = QL_ptr + 8 * stride_q_plane + row_off
        qb0h = QH_ptr + 9 * stride_q_plane + row_off; qb0l = QL_ptr + 9 * stride_q_plane + row_off
        qb1h = QH_ptr + 10 * stride_q_plane + row_off; qb1l = QL_ptr + 10 * stride_q_plane + row_off
        qb2h = QH_ptr + 11 * stride_q_plane + row_off; qb2l = QL_ptr + 11 * stride_q_plane + row_off
        qb3h = QH_ptr + 12 * stride_q_plane + row_off; qb3l = QL_ptr + 12 * stride_q_plane + row_off

        tl.store(p1h, 0.0); tl.store(p1l, 0.0); tl.store(p2h, 0.0); tl.store(p2l, 0.0)
        tl.store(p3h, 0.0); tl.store(p3l, 0.0); tl.store(p4h, 0.0); tl.store(p4l, 0.0)
        tl.store(qa0h, 0.0); tl.store(qa0l, 0.0); tl.store(qa1h, 0.0); tl.store(qa1l, 0.0)
        tl.store(qa2h, 0.0); tl.store(qa2l, 0.0); tl.store(qa3h, 0.0); tl.store(qa3l, 0.0); tl.store(qa4h, 0.0); tl.store(qa4l, 0.0)
        tl.store(qb0h, 0.0); tl.store(qb0l, 0.0); tl.store(qb1h, 0.0); tl.store(qb1l, 0.0)
        tl.store(qb2h, 0.0); tl.store(qb2l, 0.0); tl.store(qb3h, 0.0); tl.store(qb3l, 0.0)

        ap1h = 0.0; ap1l = 0.0; ap2h = 0.0; ap2l = 0.0; ap3h = 0.0; ap3l = 0.0; ap4h = 0.0; ap4l = 0.0
        aqa0h = 0.0; aqa0l = 0.0; aqa1h = 0.0; aqa1l = 0.0; aqa2h = 0.0; aqa2l = 0.0; aqa3h = 0.0; aqa3l = 0.0; aqa4h = 0.0; aqa4l = 0.0
        aqb0h = 0.0; aqb0l = 0.0; aqb1h = 0.0; aqb1l = 0.0; aqb2h = 0.0; aqb2l = 0.0; aqb3h = 0.0; aqb3l = 0.0

        for c_start in range(0, n_v, BLOCK_C):
            offs = c_start + tl.arange(0, BLOCK_C)
            in_v = offs < n_v
            col = tl.load(Asc_ptr + row * N + offs, mask=in_v, other=0).to(tl.int32)
            y = tl.load(Y_ptr + row * stride_ym + col * stride_yn, mask=in_v, other=0.0).to(tl.float32)
            dy = tl.load(DY_ptr + row * stride_dym + col * stride_dyn, mask=in_v, other=0.0).to(tl.float32)
            active = in_v & (y > 0.0)
            g = _compute_g_vjp(y, active, alpha, ALPHA_MODE)
            u = tl.where(active & has_mass, g * (dy - gbar), 0.0)

            nh_safe = tl.load(NSafe_sorted_ptr + row * N + offs, mask=in_v, other=1.0).to(tl.float32)
            mu_mz = tl.load(MuMinusZ_sorted_ptr + row * N + offs, mask=in_v, other=0.0).to(tl.float32)
            log1p_n = tl.log(1.0 + nh_safe)
            gam = tl.exp(-eta * log1p_n)

            if NEEDS_ETA_GRAD:
                d_eta_acc += tl.sum(tl.where(in_v, u * log1p_n * gam * h_f32 * mu_mz, 0.0), axis=0)

            c1 = (1.0 - gam) / nh_safe
            gamp = -eta * tl.exp((-eta - 1.0) * log1p_n)
            c2_tilde = -gamp * mu_mz

            tl.store(U_sorted_ptr + row * N + offs, u, mask=in_v)
            tl.store(C1_sorted_ptr + row * N + offs, c1, mask=in_v)
            tl.store(C2_sorted_ptr + row * N + offs, c2_tilde, mask=in_v)

            x = tl.load(X_sorted_ptr + row * N + offs, mask=in_v, other=0.0).to(tl.float64)
            b_q = tl.load(B_sorted_ptr + row * N + offs, mask=in_v, other=0).to(tl.float64)
            r_f64 = tl.where(in_v, x * inv_h_f64 - b_q, 0.0)
            r = r_f64.to(tl.float32)
            rl = (r_f64 - r.to(tl.float64)).to(tl.float32)

            r2h, r2l = _df_mul(r, rl, r, rl)
            r3h, r3l = _df_mul(r2h, r2l, r, rl)
            r4h, r4l = _df_mul(r2h, r2l, r2h, r2l)

            A_i = tl.where(in_v, u * c1, 0.0)
            mu_hat_r = r + mu_mz
            B_loc_i = tl.where(in_v, u * (c2_tilde - c1 * mu_hat_r), 0.0)
            zeros = tl.zeros_like(A_i)

            # P1..P4
            h1, l1 = tl.associative_scan((r, rl), axis=0, combine_fn=_twosum_combine)
            h2, l2 = tl.associative_scan((r2h, r2l), axis=0, combine_fn=_twosum_combine)
            h3, l3 = tl.associative_scan((r3h, r3l), axis=0, combine_fn=_twosum_combine)
            h4, l4 = tl.associative_scan((r4h, r4l), axis=0, combine_fn=_twosum_combine)
            s1h, s1l = _twosum_combine(h1, l1, ap1h, ap1l)
            s2h, s2l = _twosum_combine(h2, l2, ap2h, ap2l)
            s3h, s3l = _twosum_combine(h3, l3, ap3h, ap3l)
            s4h, s4l = _twosum_combine(h4, l4, ap4h, ap4l)
            tl.store(p1h + offs + 1, s1h, mask=in_v); tl.store(p1l + offs + 1, s1l, mask=in_v)
            tl.store(p2h + offs + 1, s2h, mask=in_v); tl.store(p2l + offs + 1, s2l, mask=in_v)
            tl.store(p3h + offs + 1, s3h, mask=in_v); tl.store(p3l + offs + 1, s3l, mask=in_v)
            tl.store(p4h + offs + 1, s4h, mask=in_v); tl.store(p4l + offs + 1, s4l, mask=in_v)

            # QA0..QA4
            ar1h, ar1l = _df_mul(A_i, zeros, r, rl)
            ar2h, ar2l = _df_mul(A_i, zeros, r2h, r2l)
            ar3h, ar3l = _df_mul(A_i, zeros, r3h, r3l)
            ar4h, ar4l = _df_mul(A_i, zeros, r4h, r4l)
            ha0, la0 = tl.associative_scan((A_i, zeros), axis=0, combine_fn=_twosum_combine)
            ha1, la1 = tl.associative_scan((ar1h, ar1l), axis=0, combine_fn=_twosum_combine)
            ha2, la2 = tl.associative_scan((ar2h, ar2l), axis=0, combine_fn=_twosum_combine)
            ha3, la3 = tl.associative_scan((ar3h, ar3l), axis=0, combine_fn=_twosum_combine)
            ha4, la4 = tl.associative_scan((ar4h, ar4l), axis=0, combine_fn=_twosum_combine)
            sa0h, sa0l = _twosum_combine(ha0, la0, aqa0h, aqa0l)
            sa1h, sa1l = _twosum_combine(ha1, la1, aqa1h, aqa1l)
            sa2h, sa2l = _twosum_combine(ha2, la2, aqa2h, aqa2l)
            sa3h, sa3l = _twosum_combine(ha3, la3, aqa3h, aqa3l)
            sa4h, sa4l = _twosum_combine(ha4, la4, aqa4h, aqa4l)
            tl.store(qa0h + offs + 1, sa0h, mask=in_v); tl.store(qa0l + offs + 1, sa0l, mask=in_v)
            tl.store(qa1h + offs + 1, sa1h, mask=in_v); tl.store(qa1l + offs + 1, sa1l, mask=in_v)
            tl.store(qa2h + offs + 1, sa2h, mask=in_v); tl.store(qa2l + offs + 1, sa2l, mask=in_v)
            tl.store(qa3h + offs + 1, sa3h, mask=in_v); tl.store(qa3l + offs + 1, sa3l, mask=in_v)
            tl.store(qa4h + offs + 1, sa4h, mask=in_v); tl.store(qa4l + offs + 1, sa4l, mask=in_v)

            # QB0..QB3
            br1h, br1l = _df_mul(B_loc_i, zeros, r, rl)
            br2h, br2l = _df_mul(B_loc_i, zeros, r2h, r2l)
            br3h, br3l = _df_mul(B_loc_i, zeros, r3h, r3l)
            hb0, lb0 = tl.associative_scan((B_loc_i, zeros), axis=0, combine_fn=_twosum_combine)
            hb1, lb1 = tl.associative_scan((br1h, br1l), axis=0, combine_fn=_twosum_combine)
            hb2, lb2 = tl.associative_scan((br2h, br2l), axis=0, combine_fn=_twosum_combine)
            hb3, lb3 = tl.associative_scan((br3h, br3l), axis=0, combine_fn=_twosum_combine)
            sb0h, sb0l = _twosum_combine(hb0, lb0, aqb0h, aqb0l)
            sb1h, sb1l = _twosum_combine(hb1, lb1, aqb1h, aqb1l)
            sb2h, sb2l = _twosum_combine(hb2, lb2, aqb2h, aqb2l)
            sb3h, sb3l = _twosum_combine(hb3, lb3, aqb3h, aqb3l)
            tl.store(qb0h + offs + 1, sb0h, mask=in_v); tl.store(qb0l + offs + 1, sb0l, mask=in_v)
            tl.store(qb1h + offs + 1, sb1h, mask=in_v); tl.store(qb1l + offs + 1, sb1l, mask=in_v)
            tl.store(qb2h + offs + 1, sb2h, mask=in_v); tl.store(qb2l + offs + 1, sb2l, mask=in_v)
            tl.store(qb3h + offs + 1, sb3h, mask=in_v); tl.store(qb3l + offs + 1, sb3l, mask=in_v)

            last = offs == (tl.minimum(c_start + BLOCK_C, n_v) - 1)
            ap1h = tl.sum(tl.where(last, s1h, 0.0), axis=0); ap1l = tl.sum(tl.where(last, s1l, 0.0), axis=0)
            ap2h = tl.sum(tl.where(last, s2h, 0.0), axis=0); ap2l = tl.sum(tl.where(last, s2l, 0.0), axis=0)
            ap3h = tl.sum(tl.where(last, s3h, 0.0), axis=0); ap3l = tl.sum(tl.where(last, s3l, 0.0), axis=0)
            ap4h = tl.sum(tl.where(last, s4h, 0.0), axis=0); ap4l = tl.sum(tl.where(last, s4l, 0.0), axis=0)
            aqa0h = tl.sum(tl.where(last, sa0h, 0.0), axis=0); aqa0l = tl.sum(tl.where(last, sa0l, 0.0), axis=0)
            aqa1h = tl.sum(tl.where(last, sa1h, 0.0), axis=0); aqa1l = tl.sum(tl.where(last, sa1l, 0.0), axis=0)
            aqa2h = tl.sum(tl.where(last, sa2h, 0.0), axis=0); aqa2l = tl.sum(tl.where(last, sa2l, 0.0), axis=0)
            aqa3h = tl.sum(tl.where(last, sa3h, 0.0), axis=0); aqa3l = tl.sum(tl.where(last, sa3l, 0.0), axis=0)
            aqa4h = tl.sum(tl.where(last, sa4h, 0.0), axis=0); aqa4l = tl.sum(tl.where(last, sa4l, 0.0), axis=0)
            aqb0h = tl.sum(tl.where(last, sb0h, 0.0), axis=0); aqb0l = tl.sum(tl.where(last, sb0l, 0.0), axis=0)
            aqb1h = tl.sum(tl.where(last, sb1h, 0.0), axis=0); aqb1l = tl.sum(tl.where(last, sb1l, 0.0), axis=0)
            aqb2h = tl.sum(tl.where(last, sb2h, 0.0), axis=0); aqb2l = tl.sum(tl.where(last, sb2l, 0.0), axis=0)
            aqb3h = tl.sum(tl.where(last, sb3h, 0.0), axis=0); aqb3l = tl.sum(tl.where(last, sb3l, 0.0), axis=0)

        if NEEDS_ETA_GRAD:
            tl.store(DEta_ptr + row, d_eta_acc)
    else:
        if NEEDS_ETA_GRAD:
            for c_start in range(0, n_v, BLOCK_C):
                offs = c_start + tl.arange(0, BLOCK_C)
                in_v = offs < n_v
                col = tl.load(Asc_ptr + row * N + offs, mask=in_v, other=0).to(tl.int32)
                y = tl.load(Y_ptr + row * stride_ym + col * stride_yn, mask=in_v, other=0.0).to(tl.float32)
                dy = tl.load(DY_ptr + row * stride_dym + col * stride_dyn, mask=in_v, other=0.0).to(tl.float32)
                active = in_v & (y > 0.0)
                g = _compute_g_vjp(y, active, alpha, ALPHA_MODE)
                u = tl.where(active & has_mass, g * (dy - gbar), 0.0)
                nh_safe = tl.load(NSafe_sorted_ptr + row * N + offs, mask=in_v, other=1.0).to(tl.float32)
                mu_mz = tl.load(MuMinusZ_sorted_ptr + row * N + offs, mask=in_v, other=0.0).to(tl.float32)
                log1p_n = tl.log(1.0 + nh_safe)
                gam = tl.exp(-eta * log1p_n)
                d_eta_acc += tl.sum(tl.where(in_v, u * log1p_n * gam * h_f32 * mu_mz, 0.0), axis=0)
            tl.store(DEta_ptr + row, d_eta_acc)


@triton.jit
def _scan_bwd_query_scatter_kernel(
    X_sorted_ptr,
    Asc_ptr,
    NValid_ptr,
    B_sorted_ptr,
    NSafe_sorted_ptr,
    MuMinusZ_sorted_ptr,
    U_sorted_ptr,
    C1_sorted_ptr,
    C2_sorted_ptr,
    QH_ptr,
    QL_ptr,
    Eta_ptr,
    DS_ptr,
    M,
    N,
    stride_q_plane,
    stride_dsm,
    stride_dsn,
    stride_eta,
    h_f32,
    inv_h_f64,
    BLOCK_Q: tl.constexpr,
    MAX_LOG_N: tl.constexpr,
):
    row = tl.program_id(axis=0)
    q_block = tl.program_id(axis=1)
    q_start = q_block * BLOCK_Q
    offs_q = q_start + tl.arange(0, BLOCK_Q)
    q_in = offs_q < N

    n_v = tl.load(NValid_ptr + row)
    col_idx = tl.load(Asc_ptr + row * N + offs_q, mask=q_in, other=0).to(tl.int32)
    ds_ptrs = DS_ptr + row * stride_dsm + col_idx * stride_dsn

    if q_start >= n_v:
        tl.store(ds_ptrs, tl.zeros((BLOCK_Q,), dtype=tl.float32).to(DS_ptr.dtype.element_ty), mask=q_in)
        return

    valid_q = q_in & (offs_q < n_v)
    x_row_ptr = X_sorted_ptr + row * N
    b_row_ptr = B_sorted_ptr + row * N
    x_q_f32 = tl.load(x_row_ptr + offs_q, mask=valid_q, other=0.0)
    b_q = tl.load(b_row_ptr + offs_q, mask=valid_q, other=0)

    r_f64 = x_q_f32.to(tl.float64) * inv_h_f64 - b_q.to(tl.float64)
    rqh = r_f64.to(tl.float32)
    rql = (r_f64 - rqh.to(tl.float64)).to(tl.float32)

    L1 = _bs_right_x(x_row_ptr, n_v, x_q_f32 - h_f32, BLOCK_Q, MAX_LOG_N)
    L2 = _bs_left_x(x_row_ptr, n_v, x_q_f32 - 0.5 * h_f32, BLOCK_Q, MAX_LOG_N)
    R2 = _bs_right_x(x_row_ptr, n_v, x_q_f32 + 0.5 * h_f32, BLOCK_Q, MAX_LOG_N)
    R1 = _bs_left_x(x_row_ptr, n_v, x_q_f32 + h_f32, BLOCK_Q, MAX_LOG_N)
    T0 = _bs_left_b(b_row_ptr, n_v, b_q, BLOCK_Q, MAX_LOG_N)
    T1 = _bs_left_b(b_row_ptr, n_v, b_q + 1, BLOCK_Q, MAX_LOG_N)

    M_L = tl.minimum(tl.maximum(T0, L1), L2)
    M_R = tl.minimum(tl.maximum(T1, R2), R1)

    np1 = N + 1
    row_off = row * np1
    p1h = QH_ptr + 0 * stride_q_plane + row_off; p1l = QL_ptr + 0 * stride_q_plane + row_off
    p2h = QH_ptr + 1 * stride_q_plane + row_off; p2l = QL_ptr + 1 * stride_q_plane + row_off
    p3h = QH_ptr + 2 * stride_q_plane + row_off; p3l = QL_ptr + 2 * stride_q_plane + row_off
    p4h = QH_ptr + 3 * stride_q_plane + row_off; p4l = QL_ptr + 3 * stride_q_plane + row_off
    qa0h = QH_ptr + 4 * stride_q_plane + row_off; qa0l = QL_ptr + 4 * stride_q_plane + row_off
    qa1h = QH_ptr + 5 * stride_q_plane + row_off; qa1l = QL_ptr + 5 * stride_q_plane + row_off
    qa2h = QH_ptr + 6 * stride_q_plane + row_off; qa2l = QL_ptr + 6 * stride_q_plane + row_off
    qa3h = QH_ptr + 7 * stride_q_plane + row_off; qa3l = QL_ptr + 7 * stride_q_plane + row_off
    qa4h = QH_ptr + 8 * stride_q_plane + row_off; qa4l = QL_ptr + 8 * stride_q_plane + row_off
    qb0h = QH_ptr + 9 * stride_q_plane + row_off; qb0l = QL_ptr + 9 * stride_q_plane + row_off
    qb1h = QH_ptr + 10 * stride_q_plane + row_off; qb1l = QL_ptr + 10 * stride_q_plane + row_off
    qb2h = QH_ptr + 11 * stride_q_plane + row_off; qb2l = QL_ptr + 11 * stride_q_plane + row_off
    qb3h = QH_ptr + 12 * stride_q_plane + row_off; qb3l = QL_ptr + 12 * stride_q_plane + row_off

    nh_safe = tl.load(NSafe_sorted_ptr + row * N + offs_q, mask=valid_q, other=1.0).to(tl.float32)
    mu_mz = tl.load(MuMinusZ_sorted_ptr + row * N + offs_q, mask=valid_q, other=0.0).to(tl.float32)
    u_q = tl.load(U_sorted_ptr + row * N + offs_q, mask=valid_q, other=0.0).to(tl.float32)
    c1 = tl.load(C1_sorted_ptr + row * N + offs_q, mask=valid_q, other=0.0).to(tl.float32)
    c2_tilde = tl.load(C2_sorted_ptr + row * N + offs_q, mask=valid_q, other=0.0).to(tl.float32)

    eta = tl.maximum(tl.load(Eta_ptr + row * stride_eta).to(tl.float32), 0.0)
    gam = tl.exp(-eta * tl.log(1.0 + nh_safe))

    qm1h, qm1l = _df_add(rqh, rql, 1.0, 0.0)
    qp1h, qp1l = _df_add(rqh, rql, -1.0, 0.0)

    diag_shift = (
        _diag_wing_bwd_tile_df(p1h, p1l, p2h, p2l, p3h, p3l, p4h, p4l, L1, M_L, qm1h, qm1l, -1.0, c1, c2_tilde, mu_mz)
        + _diag_wing_bwd_tile_df(p1h, p1l, p2h, p2l, p3h, p3l, p4h, p4l, M_L, L2, rqh, rql, -1.0, c1, c2_tilde, mu_mz)
        + _diag_wing_bwd_tile_df(p1h, p1l, p2h, p2l, p3h, p3l, p4h, p4l, R2, M_R, rqh, rql, +1.0, c1, c2_tilde, mu_mz)
        + _diag_wing_bwd_tile_df(p1h, p1l, p2h, p2l, p3h, p3l, p4h, p4l, M_R, R1, qp1h, qp1l, +1.0, c1, c2_tilde, mu_mz)
    )
    JT_kk = gam + c1 + diag_shift

    A_i = u_q * c1
    sR2 = tl.where(valid_q, R2, 0)
    sL2 = tl.where(valid_q, L2, 0)
    core_h, core_l = _df_sub(
        tl.load(qa0h + sR2, mask=valid_q, other=0.0),
        tl.load(qa0l + sR2, mask=valid_q, other=0.0),
        tl.load(qa0h + sL2, mask=valid_q, other=0.0),
        tl.load(qa0l + sL2, mask=valid_q, other=0.0),
    )
    off_core = (core_h + core_l) - A_i

    off_wings = (
        _off_wing_bwd_tile_df(qa0h, qa0l, qa1h, qa1l, qa2h, qa2l, qa3h, qa3l, qa4h, qa4l, qb0h, qb0l, qb1h, qb1l, qb2h, qb2l, qb3h, qb3l, L1, M_L, qm1h, qm1l, -1.0)
        + _off_wing_bwd_tile_df(qa0h, qa0l, qa1h, qa1l, qa2h, qa2l, qa3h, qa3l, qa4h, qa4l, qb0h, qb0l, qb1h, qb1l, qb2h, qb2l, qb3h, qb3l, M_L, L2, rqh, rql, -1.0)
        + _off_wing_bwd_tile_df(qa0h, qa0l, qa1h, qa1l, qa2h, qa2l, qa3h, qa3l, qa4h, qa4l, qb0h, qb0l, qb1h, qb1l, qb2h, qb2l, qb3h, qb3l, R2, M_R, rqh, rql, +1.0)
        + _off_wing_bwd_tile_df(qa0h, qa0l, qa1h, qa1l, qa2h, qa2l, qa3h, qa3l, qa4h, qa4l, qb0h, qb0l, qb1h, qb1l, qb2h, qb2l, qb3h, qb3l, M_R, R1, qp1h, qp1l, +1.0)
    )

    grad_sorted = tl.where(valid_q, JT_kk * u_q + off_core + off_wings, 0.0)
    tl.store(ds_ptrs, grad_sorted.to(DS_ptr.dtype.element_ty), mask=q_in)


# ---------------------------------------------------------------------------
# 4. Stage 2 Unified Tsallis Kernels (standalone, N <= 4096)
# ---------------------------------------------------------------------------

@triton.jit
def _tsallis_fwd_kernel(
    Z_ptr,
    Alpha_ptr,
    Mask_ptr,
    Y_ptr,
    M,
    N,
    L_q,
    stride_zm,
    stride_zn,
    stride_mm,
    stride_mn,
    stride_ym,
    stride_yn,
    stride_alpha,
    N_ITER: tl.constexpr,
    ENSURE_SUM_ONE: tl.constexpr,
    HAS_MASK: tl.constexpr,
    IS_CAUSAL: tl.constexpr,
    ALPHA_MODE: tl.constexpr,
    USE_SORT_EXACT: tl.constexpr,
    USE_DF_SCAN: tl.constexpr,
    BLOCK_N: tl.constexpr,
):
    row = tl.program_id(axis=0)
    offs = tl.arange(0, BLOCK_N)
    in_b = offs < N
    valid = in_b

    if IS_CAUSAL:
        q_idx = row % L_q
        valid = valid & (offs <= q_idx)
    if HAS_MASK:
        mv = tl.load(Mask_ptr + row * stride_mm + offs * stride_mn, mask=in_b, other=0)
        valid = valid & (mv != 0)

    z_raw = tl.load(Z_ptr + row * stride_zm + offs * stride_zn, mask=valid, other=-float("inf")).to(tl.float32)
    valid = valid & (z_raw > -1e30)
    m_valid = tl.sum(valid.to(tl.float32), axis=0)
    y_ptrs = Y_ptr + row * stride_ym + offs * stride_yn

    if m_valid <= 0.0:
        tl.store(y_ptrs, tl.zeros((BLOCK_N,), dtype=tl.float32).to(Y_ptr.dtype.element_ty), mask=in_b)
        return

    z_masked = tl.where(valid, z_raw, -float("inf"))
    z_max = tl.max(z_masked, axis=0)
    z = tl.where(valid, z_raw - z_max, 0.0)
    alpha = tl.maximum(tl.load(Alpha_ptr + row * stride_alpha).to(tl.float32), 1e-4)

    if USE_SORT_EXACT:
        y = _tsallis_stage2_unsorted(z, valid, m_valid, offs, alpha, N_ITER, ENSURE_SUM_ONE, ALPHA_MODE, USE_DF_SCAN)
    else:
        if ALPHA_MODE == 1:
            p = tl.where(valid, tl.exp(z), 0.0)
            y = p / tl.maximum(tl.sum(p, axis=0), 1e-30)
        else:
            am1 = alpha - 1.0
            if tl.abs(am1) < 1e-5:
                p = tl.where(valid, tl.exp(z), 0.0)
                y = p / tl.maximum(tl.sum(p, axis=0), 1e-30)
            else:
                log_m = tl.log(m_valid)
                tau_lo = 0.0
                tau_hi = -libdevice.expm1(-am1 * log_m) / am1
                if alpha > 1.0:
                    y = _tsallis_newton_gt1(z, valid, tau_lo, tau_hi, am1, N_ITER)
                else:
                    y = _tsallis_newton_lt1(z, valid, tau_lo, tau_hi, 1.0 - alpha, N_ITER)
                if ENSURE_SUM_ONE:
                    y_sum = tl.sum(y, axis=0)
                    y = tl.where(y_sum > 0.0, y / tl.maximum(y_sum, 1e-30), 0.0)

    tl.store(y_ptrs, y.to(Y_ptr.dtype.element_ty), mask=in_b)


@triton.jit
def _tsallis_bwd_kernel(
    Y_ptr,
    DY_ptr,
    Alpha_ptr,
    Mask_ptr,
    DZ_ptr,
    DAlpha_ptr,
    M,
    N,
    L_q,
    stride_ym,
    stride_yn,
    stride_dym,
    stride_dyn,
    stride_mm,
    stride_mn,
    stride_dzm,
    stride_dzn,
    stride_alpha,
    HAS_MASK: tl.constexpr,
    IS_CAUSAL: tl.constexpr,
    NEEDS_ALPHA_GRAD: tl.constexpr,
    ALPHA_MODE: tl.constexpr,
    BLOCK_N: tl.constexpr,
):
    row = tl.program_id(axis=0)
    offs = tl.arange(0, BLOCK_N)
    in_b = offs < N
    valid = in_b

    if IS_CAUSAL:
        q_idx = row % L_q
        valid = valid & (offs <= q_idx)
    if HAS_MASK:
        mv = tl.load(Mask_ptr + row * stride_mm + offs * stride_mn, mask=in_b, other=0)
        valid = valid & (mv != 0)

    y = tl.load(Y_ptr + row * stride_ym + offs * stride_yn, mask=valid, other=0.0).to(tl.float32)
    dy = tl.load(DY_ptr + row * stride_dym + offs * stride_dyn, mask=valid, other=0.0).to(tl.float32)
    alpha = tl.maximum(tl.load(Alpha_ptr + row * stride_alpha).to(tl.float32), 1e-4)

    active = valid & (y > 0.0)
    g = _compute_g_vjp(y, active, alpha, ALPHA_MODE)
    Z = tl.sum(g, axis=0)
    has_mass = Z > 0.0
    Z_safe = tl.where(has_mass, Z, 1.0)
    gbar = tl.sum(g * dy, axis=0) / Z_safe

    dz = tl.where(active & has_mass, g * (dy - gbar), 0.0)
    tl.store(DZ_ptr + row * stride_dzm + offs * stride_dzn, dz.to(DZ_ptr.dtype.element_ty), mask=in_b)

    if NEEDS_ALPHA_GRAD:
        y_safe = tl.where(active, y, 1.0)
        log_y = tl.where(active, tl.log(y_safe), 0.0)
        am1 = alpha - 1.0
        if tl.abs(am1) < 1e-3:
            log_y2 = log_y * log_y
            A = 0.5 * log_y2 + (am1 / 3.0) * log_y2 * log_y + (am1 * am1 / 8.0) * log_y2 * log_y2
        else:
            p_am1 = tl.where(active, tl.exp(am1 * log_y), 1.0)
            A = (am1 * p_am1 * log_y - (p_am1 - 1.0)) / (am1 * am1)
        A = tl.where(active, A, 0.0)
        A_bar = tl.sum(g * A, axis=0) / Z_safe
        dp_dalpha = tl.where(active & has_mass, g * (A_bar - A), 0.0)
        tl.store(DAlpha_ptr + row, tl.sum(dy * dp_dalpha, axis=0))


# ---------------------------------------------------------------------------
# Host Launch Helpers & Public Entry Points
# ---------------------------------------------------------------------------

def _param_ptr_and_stride(param: Tensor, M: int, device: torch.device) -> tuple[Tensor, int]:
    p = param if (param.device == device and param.dtype == torch.float32) else param.to(device=device, dtype=torch.float32)
    if p.ndim == 0 or p.numel() == 1:
        return (p.reshape(1) if p.is_contiguous() else p.contiguous().reshape(1)), 0
    return (p.reshape(M) if p.is_contiguous() else p.reshape(M).contiguous()), 1


def _prepare_mask_u8(
    mask_bool: Tensor | None, M: int, N: int, device: torch.device
) -> tuple[Tensor, int, int, bool]:
    if mask_bool is not None and mask_bool.numel() > 0:
        m = mask_bool.reshape(M, N)
        if m.device != device or m.dtype != torch.uint8 or not m.is_contiguous():
            m = m.to(device=device, dtype=torch.uint8).contiguous()
        return m, m.stride(0), m.stride(1), True
    dummy = _get_dummy(device, torch.uint8, slot=0)
    return dummy, 0, 0, False


def _ensure_2d_contig(x: Tensor, M: int, N: int) -> Tensor:
    x2 = x.reshape(M, N)
    return x2 if x2.is_contiguous() else x2.contiguous()


def shrinkmax_fused_forward_triton(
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
    alpha_mode: int = 0,
) -> tuple[Tensor, Tensor, Tensor]:
    """Single-kernel Shrinkmax forward for N <= FUSED_FWD_MAX_N."""
    M, N = scores_2d.shape
    s = _ensure_2d_contig(scores_2d, M, N)
    eta_f, eta_s = _param_ptr_and_stride(eta_1d, M, s.device)
    alpha_f, alpha_s = _param_ptr_and_stride(alpha_1d, M, s.device)
    m_buf, sm0, sm1, has_mask = _prepare_mask_u8(valid_mask_2d, M, N, s.device)

    y = torch.empty((M, N), dtype=s.dtype, device=s.device)
    if save_stats:
        n_safe = torch.empty((M, N), dtype=torch.float32, device=s.device)
        d_diff = torch.empty((M, N), dtype=torch.float32, device=s.device)
    else:
        n_safe = _get_dummy(s.device, torch.float32, slot=0)
        d_diff = _get_dummy(s.device, torch.float32, slot=1)

    BLOCK_N = _next_pow2(N)
    SINGLE_TILE = BLOCK_N <= 64
    BLOCK_K = BLOCK_N if SINGLE_TILE else 32

    _shrinkmax_fused_fwd_kernel[(M,)](
        s,
        eta_f,
        alpha_f,
        m_buf,
        y,
        n_safe,
        d_diff,
        M,
        N,
        L_q if is_causal else N,
        s.stride(0),
        s.stride(1),
        sm0,
        sm1,
        y.stride(0),
        y.stride(1),
        eta_s,
        alpha_s,
        float(1.0 / h),
        N_ITER=n_iter,
        ENSURE_SUM_ONE=ensure_sum_one,
        HAS_MASK=has_mask,
        IS_CAUSAL=is_causal,
        SAVE_STATS=save_stats,
        ALPHA_MODE=alpha_mode,
        SINGLE_TILE=SINGLE_TILE,
        BLOCK_N=BLOCK_N,
        BLOCK_K=BLOCK_K,
        num_warps=_fused_num_warps(BLOCK_N),
    )
    return y, n_safe, d_diff


def shrinkmax_fused_backward_triton(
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
    alpha_mode: int = 0,
) -> tuple[Tensor, Tensor, Tensor]:
    """Single-kernel Shrinkmax backward for N <= FUSED_BWD_MAX_N (zero HBM intermediates)."""
    M, N = scores_2d.shape
    dy = _ensure_2d_contig(dY_2d, M, N)
    y = _ensure_2d_contig(Y_2d, M, N)
    s = _ensure_2d_contig(scores_2d, M, N)
    n_safe = n_safe_2d.contiguous()
    d_diff = d_diff_2d.contiguous()

    eta_f, eta_s = _param_ptr_and_stride(eta_1d, M, s.device)
    alpha_f, alpha_s = _param_ptr_and_stride(alpha_1d, M, s.device)
    m_buf, sm0, sm1, has_mask = _prepare_mask_u8(valid_mask_2d, M, N, s.device)

    d_s = torch.empty((M, N), dtype=s.dtype, device=s.device) if needs_s_grad else _get_dummy(s.device, s.dtype, slot=0)
    d_eta = torch.empty((M,), dtype=torch.float32, device=s.device) if needs_eta_grad else _get_dummy(s.device, torch.float32, slot=1)
    d_alpha = torch.empty((M,), dtype=torch.float32, device=s.device) if needs_alpha_grad else _get_dummy(s.device, torch.float32, slot=2)

    BLOCK_N = _next_pow2(N)
    SINGLE_TILE = BLOCK_N <= 32
    BLOCK_K = BLOCK_N if SINGLE_TILE else (32 if BLOCK_N <= 64 else 16)
    _shrinkmax_fused_bwd_kernel[(M,)](
        y,
        dy,
        s,
        n_safe,
        d_diff,
        eta_f,
        alpha_f,
        m_buf,
        d_s,
        d_eta,
        d_alpha,
        M,
        N,
        L_q if is_causal else N,
        y.stride(0),
        y.stride(1),
        dy.stride(0),
        dy.stride(1),
        s.stride(0),
        s.stride(1),
        sm0,
        sm1,
        d_s.stride(0) if needs_s_grad else 0,
        d_s.stride(1) if needs_s_grad else 0,
        eta_s,
        alpha_s,
        float(1.0 / h),
        HAS_MASK=has_mask,
        IS_CAUSAL=is_causal,
        NEEDS_S_GRAD=needs_s_grad,
        NEEDS_ETA_GRAD=needs_eta_grad,
        NEEDS_ALPHA_GRAD=needs_alpha_grad,
        ALPHA_MODE=alpha_mode,
        SINGLE_TILE=SINGLE_TILE,
        BLOCK_N=BLOCK_N,
        BLOCK_K=BLOCK_K,
        num_warps=_fused_num_warps(BLOCK_N),
    )

    if not needs_s_grad:
        d_s = torch.empty((0,), dtype=s.dtype, device=s.device)
    if not needs_eta_grad:
        d_eta = torch.empty((0,), dtype=torch.float32, device=s.device)
    if not needs_alpha_grad:
        d_alpha = torch.empty((0,), dtype=torch.float32, device=s.device)
    return d_s, d_eta, d_alpha


def shrinkmax_scan_forward_triton(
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
    alpha_mode: int = 0,
) -> tuple[Tensor, Tensor, Tensor, Tensor, Tensor, Tensor, Tensor]:
    """
    Exact O(N log N) Triton DoubleFloat 6-moment scan forward + Stage 2 Tsallis.
    Returns (Y, x_sorted, asc_order_i32, n_valid_i32, b_sorted_i32, n_safe_sorted, mu_minus_z_sorted).
    """
    M, N = scores_2d.shape
    s = _ensure_2d_contig(scores_2d, M, N)
    device = s.device
    eta_f, eta_s = _param_ptr_and_stride(eta_1d, M, device)
    alpha_f, alpha_s = _param_ptr_and_stride(alpha_1d, M, device)
    m_buf, sm0, sm1, has_mask = _prepare_mask_u8(valid_mask_2d, M, N, device)

    sort_key = torch.empty((M, N), dtype=torch.float32, device=device)
    n_valid = torch.empty((M,), dtype=torch.int32, device=device)
    _prepare_sort_key_kernel[(M,)](
        s, m_buf, sort_key, n_valid, M, N, L_q if is_causal else N,
        s.stride(0), s.stride(1), sm0, sm1,
        HAS_MASK=has_mask, IS_CAUSAL=is_causal, BLOCK_C=256, num_warps=4,
    )

    x_sorted, asc_i64 = torch.sort(sort_key, dim=-1, descending=False)
    del sort_key
    asc_i32 = asc_i64.to(torch.int32)
    if N <= MAX_TSALLIS_BLOCK_SIZE:
        del asc_i64
    b_sorted = torch.empty((M, N), dtype=torch.int32, device=device)

    stilde_sorted = torch.empty((M, N), dtype=torch.float32, device=device)
    if save_stats:
        n_safe_sorted = torch.empty((M, N), dtype=torch.float32, device=device)
        mu_mz_sorted = torch.empty((M, N), dtype=torch.float32, device=device)
    else:
        n_safe_sorted = _get_dummy(device, torch.float32, slot=0)
        mu_mz_sorted = _get_dummy(device, torch.float32, slot=1)

    inv_h_f64 = 1.0 / float(h)
    BLOCK_Q = 128
    MAX_LOG_N = max(1, N.bit_length() + 1)

    if M > 0:
        # Row-chunk 5-plane DoubleFloat scan buffers (caps PH + PL at ~160 MiB regardless of M)
        chunk_m = min(M, max(256, 4_194_304 // (N + 1)))
        PH = torch.empty((5, chunk_m, N + 1), dtype=torch.float32, device=device)
        PL = torch.empty((5, chunk_m, N + 1), dtype=torch.float32, device=device)
        p_plane = PH.stride(0)

        for r0 in range(0, M, chunk_m):
            r1 = min(r0 + chunk_m, M)
            mc = r1 - r0
            x_c = x_sorted[r0:r1]
            nv_c = n_valid[r0:r1]
            b_c = b_sorted[r0:r1]
            st_c = stilde_sorted[r0:r1]
            eta_c = eta_f if eta_s == 0 else eta_f[r0:r1]
            ns_c = n_safe_sorted[r0:r1] if save_stats else n_safe_sorted
            mm_c = mu_mz_sorted[r0:r1] if save_stats else mu_mz_sorted

            _scan_prefix_fwd_kernel[(mc,)](
                x_c, nv_c, b_c, PH, PL, mc, N, p_plane, inv_h_f64,
                BLOCK_C=256, num_warps=4,
            )
            _scan_query_fwd_kernel[(mc, triton.cdiv(N, BLOCK_Q))](
                x_c, nv_c, b_c, PH, PL, eta_c, st_c, ns_c, mm_c,
                mc, N, p_plane, eta_s, float(h), inv_h_f64,
                SAVE_STATS=save_stats, BLOCK_Q=BLOCK_Q, MAX_LOG_N=MAX_LOG_N, num_warps=4,
            )
        del PH, PL

    if N <= MAX_TSALLIS_BLOCK_SIZE:
        y = torch.empty((M, N), dtype=s.dtype, device=device)
        BLOCK_N = _next_pow2(N)
        if M > 0:
            _tsallis_sorted_fwd_scatter_kernel[(M,)](
                stilde_sorted, asc_i32, n_valid, alpha_f, y,
                M, N, y.stride(0), y.stride(1), alpha_s,
                N_ITER=n_iter, ENSURE_SUM_ONE=ensure_sum_one,
                ALPHA_MODE=alpha_mode, BLOCK_N=BLOCK_N,
                num_warps=_row_num_warps(BLOCK_N),
            )
    else:
        from .. import cpu as cpu_backend

        st_2d = torch.empty((M, N), dtype=torch.float32, device=device)
        if M > 0:
            _scatter_sorted_to_2d_kernel[(M,)](
                stilde_sorted, asc_i32, n_valid, st_2d, M, N, st_2d.stride(0), st_2d.stride(1),
                FILL_INVALID_NEG_INF=True, BLOCK_C=256, num_warps=4,
            )
        vmask = st_2d > -1e30
        a_arg = alpha_1d.reshape(-1, 1) if alpha_1d.numel() > 1 else alpha_1d.reshape(1, 1)
        y = cpu_backend.tsallis_forward(
            st_2d, a_arg, valid_mask=vmask, asc_order=asc_i64, n_valid=n_valid.reshape(M, 1).long(),
            n_iter=None, ensure_sum_one=ensure_sum_one,
        ).to(dtype=s.dtype)
        del asc_i64, st_2d, vmask

    del stilde_sorted

    if not save_stats:
        x_sorted = _get_dummy(device, torch.float32, slot=2)
        asc_i32 = _get_dummy(device, torch.int32, slot=3)
        n_valid = _get_dummy(device, torch.int32, slot=4)
        b_sorted = _get_dummy(device, torch.int32, slot=5)
    return y, x_sorted, asc_i32, n_valid, b_sorted, n_safe_sorted, mu_mz_sorted


def shrinkmax_scan_backward_triton(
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
    alpha_mode: int = 0,
) -> tuple[Tensor, Tensor, Tensor]:
    """O(N) exact DoubleFloat scan backward (zero re-sort) for arbitrary N."""
    M, N = Y_2d.shape
    device = Y_2d.device
    dy = _ensure_2d_contig(dY_2d, M, N)
    y = _ensure_2d_contig(Y_2d, M, N)
    eta_f, eta_s = _param_ptr_and_stride(eta_1d, M, device)
    alpha_f, alpha_s = _param_ptr_and_stride(alpha_1d, M, device)

    d_eta = torch.empty((M,), dtype=torch.float32, device=device) if needs_eta_grad else _get_dummy(device, torch.float32, slot=0)
    d_alpha = torch.empty((M,), dtype=torch.float32, device=device) if needs_alpha_grad else _get_dummy(device, torch.float32, slot=1)

    inv_h_f64 = 1.0 / float(h)
    if needs_s_grad:
        d_s = torch.empty((M, N), dtype=y.dtype, device=device)
        if M > 0:
            # Row-chunk 13-plane DoubleFloat scan buffers (caps QH + QL + intermediates at ~286 MiB)
            chunk_m = min(M, max(256, 2_580_000 // (N + 1)))
            u_sorted = torch.empty((chunk_m, N), dtype=torch.float32, device=device)
            c1_sorted = torch.empty((chunk_m, N), dtype=torch.float32, device=device)
            c2_sorted = torch.empty((chunk_m, N), dtype=torch.float32, device=device)
            QH = torch.empty((13, chunk_m, N + 1), dtype=torch.float32, device=device)
            QL = torch.empty((13, chunk_m, N + 1), dtype=torch.float32, device=device)
            q_plane = QH.stride(0)
            BLOCK_Q = 128
            MAX_LOG_N = max(1, N.bit_length() + 1)

            for r0 in range(0, M, chunk_m):
                r1 = min(r0 + chunk_m, M)
                mc = r1 - r0
                y_c = y[r0:r1]
                dy_c = dy[r0:r1]
                x_c = x_sorted[r0:r1]
                asc_c = asc_i32[r0:r1]
                nv_c = n_valid[r0:r1]
                b_c = b_sorted[r0:r1]
                ns_c = n_safe_sorted[r0:r1]
                mm_c = mu_mz_sorted[r0:r1]
                d_s_c = d_s[r0:r1]
                eta_c = eta_f if eta_s == 0 else eta_f[r0:r1]
                alpha_c = alpha_f if alpha_s == 0 else alpha_f[r0:r1]
                d_eta_c = d_eta[r0:r1] if needs_eta_grad else d_eta
                d_alpha_c = d_alpha[r0:r1] if needs_alpha_grad else d_alpha

                _scan_bwd_prep_prefix_kernel[(mc,)](
                    y_c, dy_c, x_c, asc_c, nv_c, b_c, ns_c, mm_c,
                    eta_c, alpha_c, u_sorted, c1_sorted, c2_sorted, QH, QL, d_eta_c, d_alpha_c,
                    mc, N, y_c.stride(0), y_c.stride(1), dy_c.stride(0), dy_c.stride(1),
                    q_plane, eta_s, alpha_s, float(h), inv_h_f64,
                    NEEDS_S_GRAD=True,
                    NEEDS_ETA_GRAD=needs_eta_grad,
                    NEEDS_ALPHA_GRAD=needs_alpha_grad,
                    ALPHA_MODE=alpha_mode,
                    BLOCK_C=256,
                    num_warps=4,
                )
                _scan_bwd_query_scatter_kernel[(mc, triton.cdiv(N, BLOCK_Q))](
                    x_c, asc_c, nv_c, b_c, ns_c, mm_c,
                    u_sorted, c1_sorted, c2_sorted, QH, QL, eta_c, d_s_c,
                    mc, N, q_plane, d_s_c.stride(0), d_s_c.stride(1), eta_s, float(h), inv_h_f64,
                    BLOCK_Q=BLOCK_Q, MAX_LOG_N=MAX_LOG_N, num_warps=4,
                )
            del u_sorted, c1_sorted, c2_sorted, QH, QL
    else:
        u_sorted = _get_dummy(device, torch.float32, slot=2)
        c1_sorted = _get_dummy(device, torch.float32, slot=3)
        c2_sorted = _get_dummy(device, torch.float32, slot=4)
        QH = _get_dummy(device, torch.float32, slot=5)
        QL = _get_dummy(device, torch.float32, slot=6)
        if M > 0:
            _scan_bwd_prep_prefix_kernel[(M,)](
                y, dy, x_sorted, asc_i32, n_valid, b_sorted, n_safe_sorted, mu_mz_sorted,
                eta_f, alpha_f, u_sorted, c1_sorted, c2_sorted, QH, QL, d_eta, d_alpha,
                M, N, y.stride(0), y.stride(1), dy.stride(0), dy.stride(1),
                0, eta_s, alpha_s, float(h), inv_h_f64,
                NEEDS_S_GRAD=False,
                NEEDS_ETA_GRAD=needs_eta_grad,
                NEEDS_ALPHA_GRAD=needs_alpha_grad,
                ALPHA_MODE=alpha_mode,
                BLOCK_C=256,
                num_warps=4,
            )
        d_s = torch.empty((0,), dtype=y.dtype, device=device)

    if not needs_eta_grad:
        d_eta = torch.empty((0,), dtype=torch.float32, device=device)
    if not needs_alpha_grad:
        d_alpha = torch.empty((0,), dtype=torch.float32, device=device)
    return d_s, d_eta, d_alpha


# ---------------------------------------------------------------------------
# 5. Standalone Stage 2 Unified Tsallis Entry Points (N <= 4096)
# ---------------------------------------------------------------------------

def tsallis_forward_triton(
    z_2d: Tensor,
    alpha_1d: Tensor,
    valid_mask_2d: Tensor | None,
    is_causal: bool,
    L_q: int,
    n_iter: int,
    ensure_sum_one: bool,
    alpha_mode: int = 0,
) -> Tensor:
    """Register-resident Triton unified Tsallis forward pass (N <= MAX_TSALLIS_BLOCK_SIZE)."""
    M, N = z_2d.shape
    z = _ensure_2d_contig(z_2d, M, N)
    alpha_f, alpha_s = _param_ptr_and_stride(alpha_1d, M, z.device)
    m_buf, sm0, sm1, has_mask = _prepare_mask_u8(valid_mask_2d, M, N, z.device)

    y = torch.empty((M, N), dtype=z.dtype, device=z.device)
    BLOCK_N = _next_pow2(N)
    use_sort_exact = N <= 1024
    use_df_scan = N > 128

    _tsallis_fwd_kernel[(M,)](
        z, alpha_f, m_buf, y,
        M, N, L_q if is_causal else N,
        z.stride(0), z.stride(1), sm0, sm1, y.stride(0), y.stride(1), alpha_s,
        N_ITER=n_iter,
        ENSURE_SUM_ONE=ensure_sum_one,
        HAS_MASK=has_mask,
        IS_CAUSAL=is_causal,
        ALPHA_MODE=alpha_mode,
        USE_SORT_EXACT=use_sort_exact,
        USE_DF_SCAN=use_df_scan,
        BLOCK_N=BLOCK_N,
        num_warps=_row_num_warps(BLOCK_N),
    )
    return y


def tsallis_backward_triton(
    Y_2d: Tensor,
    dY_2d: Tensor,
    alpha_1d: Tensor,
    valid_mask_2d: Tensor | None,
    is_causal: bool,
    L_q: int,
    needs_alpha_grad: bool,
    alpha_mode: int = 0,
) -> tuple[Tensor, Tensor]:
    """Register-resident Triton unified Tsallis backward pass (N <= MAX_TSALLIS_BLOCK_SIZE)."""
    M, N = Y_2d.shape
    y = _ensure_2d_contig(Y_2d, M, N)
    dy = _ensure_2d_contig(dY_2d, M, N)
    alpha_f, alpha_s = _param_ptr_and_stride(alpha_1d, M, y.device)
    m_buf, sm0, sm1, has_mask = _prepare_mask_u8(valid_mask_2d, M, N, y.device)

    d_z = torch.empty((M, N), dtype=y.dtype, device=y.device)
    d_alpha = torch.empty((M,), dtype=torch.float32, device=y.device) if needs_alpha_grad else _get_dummy(y.device, torch.float32, slot=0)
    BLOCK_N = _next_pow2(N)

    _tsallis_bwd_kernel[(M,)](
        y, dy, alpha_f, m_buf, d_z, d_alpha,
        M, N, L_q if is_causal else N,
        y.stride(0), y.stride(1), dy.stride(0), dy.stride(1), sm0, sm1, d_z.stride(0), d_z.stride(1), alpha_s,
        HAS_MASK=has_mask,
        IS_CAUSAL=is_causal,
        NEEDS_ALPHA_GRAD=needs_alpha_grad,
        ALPHA_MODE=alpha_mode,
        BLOCK_N=BLOCK_N,
        num_warps=_row_num_warps(BLOCK_N),
    )
    if not needs_alpha_grad:
        d_alpha = torch.empty((0,), dtype=torch.float32, device=y.device)
    return d_z, d_alpha


__all__ = [
    "DEFAULT_CUDA_N_ITER",
    "FUSED_BWD_MAX_N",
    "FUSED_FWD_MAX_N",
    "MAX_TSALLIS_BLOCK_SIZE",
    "resolve_alpha_mode",
    "shrinkmax_fused_backward_triton",
    "shrinkmax_fused_forward_triton",
    "shrinkmax_scan_backward_triton",
    "shrinkmax_scan_forward_triton",
    "tsallis_backward_triton",
    "tsallis_forward_triton",
]
