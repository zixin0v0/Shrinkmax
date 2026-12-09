"""Standalone forward, backward, end-to-end total latency, and peak memory of Shrinkmax on CUDA.

Providers (all receive identical CUDA tensors x and upstream gradient dy):
  softmax            torch.softmax / torch._softmax_backward_data
  tsallis_sparsemax  standalone Stage 2 Tsallis (alpha=2.0, Triton)
  tsallis_diffmax    standalone Stage 2 Tsallis (alpha=0.5, Triton)
  shrinkmax_triton_a2   Shrinkmax (beta=0.5,  alpha=2.0, eta=1.5,  Triton)
  shrinkmax_triton_a1   Shrinkmax (beta=0.5,  alpha=1.0, eta=0.5,  Triton)
  shrinkmax_triton_a05  Shrinkmax (beta=0.75, alpha=0.5, eta=0.25, Triton)
  shrinkmax_scan_a2     Shrinkmax (beta=0.5,  alpha=2.0, eta=1.5,  PyTorch O(N log N) scan)
  shrinkmax_ref_a2      Shrinkmax (beta=0.5,  alpha=2.0, eta=1.5,  PyTorch O(N^2) reference)

Timing: triton.testing.do_bench(..., quantiles=[0.5, 0.2, 0.8]). OOM is recorded, not hidden.
"""
from __future__ import annotations

import argparse
import csv
import math
import sys
import time
from pathlib import Path

import torch
import triton.testing

from shrinkmax import shrinkmax, tsallis_normalize
from shrinkmax.backends.cuda import triton_impl as tri


PROVIDERS = [
    "softmax",
    "tsallis_sparsemax",
    "tsallis_diffmax",
    "shrinkmax_triton_a2",
    "shrinkmax_triton_a1",
    "shrinkmax_triton_a05",
    "shrinkmax_scan_a2",
    "shrinkmax_ref_a2",
]

SHRINKMAX_SPECS: dict[str, tuple[float, float]] = {
    "shrinkmax_triton_a2": (0.5, 2.0),
    "shrinkmax_triton_a1": (0.5, 1.0),
    "shrinkmax_triton_a05": (0.75, 0.5),
    "shrinkmax_scan_a2": (0.5, 2.0),
    "shrinkmax_ref_a2": (0.5, 2.0),
}


def _bench(fn, warmup_ms: int, rep_ms: int) -> tuple[float, float, float]:
    p50, p20, p80 = triton.testing.do_bench(
        fn, warmup=warmup_ms, rep=rep_ms, quantiles=[0.5, 0.2, 0.8]
    )
    return float(p50), float(p20), float(p80)


def _peak_mib(step) -> float:
    torch.cuda.empty_cache()
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    base = torch.cuda.memory_allocated()
    step()
    torch.cuda.synchronize()
    return (torch.cuda.max_memory_allocated() - base) / (1024.0 * 1024.0)


def _build_scan_reference(x: torch.Tensor, dy: torch.Tensor, beta: float, alpha: float, h: float):
    xg = x.detach().clone().requires_grad_(True)
    y = shrinkmax(xg, beta=beta, alpha=alpha, h=h, method="scan")
    (gx,) = torch.autograd.grad(y, xg, dy)
    return y.detach(), gx.detach()


def run(args: argparse.Namespace) -> None:
    dev = "cuda"
    dt = {"fp32": torch.float32, "fp16": torch.float16, "bf16": torch.bfloat16}[args.dtype]
    tol_fwd = 5e-5 if args.dtype == "fp32" else 2e-2

    out_path = Path(args.csv)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    write_header = not (args.append and out_path.exists() and out_path.stat().st_size > 0)
    out_f = out_path.open("a" if args.append else "w", newline="")
    fieldnames = [
        "metric",
        "provider",
        "rows",
        "N",
        "beta",
        "alpha",
        "eta",
        "h",
        "dtype",
        "p50",
        "p20",
        "p80",
        "unit",
        "status",
        "max_abs_diff_vs_scan",
        "grad_max_abs_diff_vs_scan",
        "timestamp",
    ]
    writer = csv.DictWriter(out_f, fieldnames=fieldnames)
    if write_header:
        writer.writeheader()

    def emit(**rec) -> None:
        rec.update(dtype=args.dtype, h=args.h, timestamp=time.strftime("%Y-%m-%dT%H:%M:%S"))
        writer.writerow(rec)
        out_f.flush()
        print(
            f"{rec['metric']:<5} {rec['provider']:<20} rows={rec['rows']:<5} N={rec['N']:<4} "
            f"p50={rec['p50']:.4f} {rec['unit']:<3} {rec['status']}",
            flush=True,
        )

    for rows in args.rows:
        for n in args.cols:
            torch.manual_seed(args.seed)
            x = torch.randn(rows, n, dtype=dt, device=dev)
            g = torch.Generator(device=dev).manual_seed(args.seed + 1)
            dy = torch.randn(rows, n, dtype=dt, device=dev, generator=g)

            scan_cache: dict[tuple[float, float], tuple[torch.Tensor, torch.Tensor]] = {}
            for prov in PROVIDERS:
                if prov in SHRINKMAX_SPECS:
                    beta, alpha = SHRINKMAX_SPECS[prov]
                    eta = beta + alpha - 1.0
                    assert eta > 0.0, f"Invalid eta={eta} for {prov}"
                elif prov == "tsallis_sparsemax":
                    beta, alpha, eta = "", 2.0, 0.0
                elif prov == "tsallis_diffmax":
                    beta, alpha, eta = "", 0.5, 0.0
                else:
                    beta, alpha, eta = "", "", ""

                common = dict(
                    provider=prov,
                    rows=rows,
                    N=n,
                    beta=beta,
                    alpha=alpha,
                    eta=eta,
                    max_abs_diff_vs_scan="",
                    grad_max_abs_diff_vs_scan="",
                )

                try:
                    # Parity check vs PyTorch scan for Shrinkmax Triton providers
                    if prov.startswith("shrinkmax_triton_"):
                        if (beta, alpha) not in scan_cache:
                            scan_cache[(beta, alpha)] = _build_scan_reference(x, dy, beta, alpha, args.h)
                        y_ref, gx_ref = scan_cache[(beta, alpha)]
                        xg_chk = x.detach().clone().requires_grad_(True)
                        y_tri_chk = shrinkmax(xg_chk, beta=beta, alpha=alpha, h=args.h, method="triton")
                        (gx_tri_chk,) = torch.autograd.grad(y_tri_chk, xg_chk, dy)
                        fdiff = float((y_tri_chk.detach() - y_ref).abs().max().item())
                        gdiff = float((gx_tri_chk.detach() - gx_ref).abs().max().item())
                        common["max_abs_diff_vs_scan"] = fdiff
                        common["grad_max_abs_diff_vs_scan"] = gdiff
                        if fdiff > tol_fwd:
                            print(
                                f"WARNING {prov} rows={rows} N={n} {args.dtype} fwd diff {fdiff:.2e} > {tol_fwd:.2e}",
                                flush=True,
                            )
                        del xg_chk, y_tri_chk, gx_tri_chk

                    # Build standalone fwd, standalone bwd, and e2e total closures
                    if prov == "softmax":
                        with torch.no_grad():
                            y_sm = torch.softmax(x, dim=-1)
                        fwd_fn = lambda: torch.softmax(x, dim=-1)
                        bwd_fn = lambda: torch._softmax_backward_data(dy, y_sm, -1, dt)

                        def total_fn():
                            xg = x.detach().requires_grad_(True)
                            y = torch.softmax(xg, dim=-1)
                            return torch.autograd.grad(y, xg, dy)

                    elif prov in ("tsallis_sparsemax", "tsallis_diffmax"):
                        a_val = 2.0 if prov == "tsallis_sparsemax" else 0.5
                        a_mode = tri.resolve_alpha_mode(a_val)
                        a_1d = torch.tensor([a_val], dtype=torch.float32, device=dev)
                        with torch.no_grad():
                            y_ts = tsallis_normalize(x, alpha=a_val, dim=-1)
                        fwd_fn = lambda a_val=a_val: tsallis_normalize(x, alpha=a_val, dim=-1)
                        bwd_fn = lambda y_ts=y_ts, a_1d=a_1d, a_mode=a_mode: tri.tsallis_backward_triton(
                            y_ts, dy, a_1d, None, False, 1, False, a_mode
                        )

                        def total_fn(a_val=a_val):
                            xg = x.detach().requires_grad_(True)
                            y = tsallis_normalize(xg, alpha=a_val, dim=-1)
                            return torch.autograd.grad(y, xg, dy)

                    elif prov.startswith("shrinkmax_triton_"):
                        b_val, a_val = SHRINKMAX_SPECS[prov]
                        eta_val = b_val + a_val - 1.0
                        a_mode = tri.resolve_alpha_mode(a_val)
                        eta_1d = torch.tensor([eta_val], dtype=torch.float32, device=dev)
                        a_1d = torch.tensor([a_val], dtype=torch.float32, device=dev)

                        fwd_fn = lambda b_val=b_val, a_val=a_val: shrinkmax(
                            x, beta=b_val, alpha=a_val, h=args.h, method="triton"
                        )
                        with torch.no_grad():
                            if n <= tri.FUSED_FWD_MAX_N:
                                y_pre, ns_pre, dd_pre = tri.shrinkmax_fused_forward_triton(
                                    x, eta_1d, a_1d, args.h, None, False, 1, tri.DEFAULT_CUDA_N_ITER, True, True, a_mode
                                )
                                bwd_fn = lambda y_pre=y_pre, ns_pre=ns_pre, dd_pre=dd_pre, eta_1d=eta_1d, a_1d=a_1d, a_mode=a_mode: tri.shrinkmax_fused_backward_triton(
                                    dy, y_pre, x, ns_pre, dd_pre, eta_1d, a_1d, args.h, None, False, 1, True, False, False, a_mode
                                )
                            else:
                                y_pre, xs_pre, asc_pre, nv_pre, bs_pre, ns_pre, mz_pre = tri.shrinkmax_scan_forward_triton(
                                    x, eta_1d, a_1d, args.h, None, False, 1, tri.DEFAULT_CUDA_N_ITER, True, True, a_mode
                                )
                                bwd_fn = lambda y_pre=y_pre, xs_pre=xs_pre, asc_pre=asc_pre, nv_pre=nv_pre, bs_pre=bs_pre, ns_pre=ns_pre, mz_pre=mz_pre, eta_1d=eta_1d, a_1d=a_1d, a_mode=a_mode: tri.shrinkmax_scan_backward_triton(
                                    dy, y_pre, xs_pre, asc_pre, nv_pre, bs_pre, ns_pre, mz_pre, eta_1d, a_1d, args.h, True, False, False, a_mode
                                )

                        def total_fn(b_val=b_val, a_val=a_val):
                            xg = x.detach().requires_grad_(True)
                            y = shrinkmax(xg, beta=b_val, alpha=a_val, h=args.h, method="triton")
                            return torch.autograd.grad(y, xg, dy)

                    else:
                        b_val, a_val = SHRINKMAX_SPECS[prov]
                        meth = "scan" if prov == "shrinkmax_scan_a2" else "reference"
                        fwd_fn = lambda b_val=b_val, a_val=a_val, meth=meth: shrinkmax(
                            x, beta=b_val, alpha=a_val, h=args.h, method=meth
                        )
                        xg_bwd = x.detach().clone().requires_grad_(True)
                        y_graph = shrinkmax(xg_bwd, beta=b_val, alpha=a_val, h=args.h, method=meth)
                        bwd_fn = lambda y_graph=y_graph, xg_bwd=xg_bwd: torch.autograd.grad(
                            y_graph, xg_bwd, dy, retain_graph=True
                        )

                        def total_fn(b_val=b_val, a_val=a_val, meth=meth):
                            xg = x.detach().requires_grad_(True)
                            y = shrinkmax(xg, beta=b_val, alpha=a_val, h=args.h, method=meth)
                            return torch.autograd.grad(y, xg, dy)

                    with torch.no_grad():
                        p50, p20, p80 = _bench(fwd_fn, args.warmup_ms, args.rep_ms)
                    emit(metric="fwd", p50=p50, p20=p20, p80=p80, unit="ms", status="ok", **common)

                    with torch.no_grad() if not prov.startswith(("shrinkmax_scan_", "shrinkmax_ref_")) else torch.enable_grad():
                        p50, p20, p80 = _bench(bwd_fn, args.warmup_ms, args.rep_ms)
                    emit(metric="bwd", p50=p50, p20=p20, p80=p80, unit="ms", status="ok", **common)

                    p50, p20, p80 = _bench(total_fn, args.warmup_ms, args.rep_ms)
                    emit(metric="total", p50=p50, p20=p20, p80=p80, unit="ms", status="ok", **common)

                    # Free pre-allocated graph tensors before measuring peak memory
                    if prov in ("shrinkmax_scan_a2", "shrinkmax_ref_a2"):
                        del xg_bwd, y_graph
                    elif prov == "softmax":
                        del y_sm
                    elif prov in ("tsallis_sparsemax", "tsallis_diffmax"):
                        del y_ts
                    elif prov.startswith("shrinkmax_triton_"):
                        del y_pre

                    mib = _peak_mib(total_fn)
                    emit(metric="mem", p50=mib, p20=mib, p80=mib, unit="MiB", status="ok", **common)

                except torch.cuda.OutOfMemoryError:
                    torch.cuda.empty_cache()
                    for m in ("fwd", "bwd", "total", "mem"):
                        emit(
                            metric=m,
                            p50=math.nan,
                            p20=math.nan,
                            p80=math.nan,
                            unit="MiB" if m == "mem" else "ms",
                            status="oom",
                            **common,
                        )
                torch.cuda.empty_cache()

            del x, dy, scan_cache
            torch.cuda.empty_cache()

    out_f.close()
    print(f"wrote {args.csv}")


if __name__ == "__main__":
    p = argparse.ArgumentParser(formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    p.add_argument("--dtype", type=str, default="fp32", choices=["fp32", "fp16", "bf16"])
    p.add_argument("--rows", type=int, nargs="+", default=[4096])
    p.add_argument("--cols", type=int, nargs="+", default=[64, 96, 128, 192, 336, 512, 720, 1024, 2048, 4096])
    p.add_argument("--h", type=float, default=1.0)
    p.add_argument("--warmup-ms", type=int, default=50)
    p.add_argument("--rep-ms", type=int, default=200)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--append", action="store_true")
    p.add_argument("--csv", required=True)
    args = p.parse_args()
    if not torch.cuda.is_available():
        sys.exit("CUDA is required.")
    run(args)
