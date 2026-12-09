"""GPU performance benchmark for Shrinkmax (Triton vs PyTorch scan/reference vs Softmax/Tsallis)."""
from __future__ import annotations

import argparse
import csv
import json
import os
from pathlib import Path
from typing import Callable

os.environ.setdefault("MPLCONFIGDIR", "/tmp/matplotlib-shrinkmax")

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import torch
import triton

from shrinkmax import get_backend_info, shrinkmax, tsallis_normalize


def _bench_ms(fn: Callable[[], object], warmup: int = 25, rep: int = 100) -> tuple[float, float, float]:
    """Return (p50, p20, p80) kernel execution time in milliseconds using triton.testing.do_bench."""
    p50, p20, p80 = triton.testing.do_bench(fn, warmup=warmup, rep=rep, quantiles=[0.5, 0.2, 0.8])
    return float(p50), float(p20), float(p80)


def _peak_mem_mb(fn: Callable[[], object]) -> float:
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()
    fn()
    torch.cuda.synchronize()
    return torch.cuda.max_memory_allocated() / (1024.0 * 1024.0)


def main() -> None:
    parser = argparse.ArgumentParser(description="Benchmark Shrinkmax CUDA kernels.")
    parser.add_argument("--out-dir", type=str, default="benchmarks/results/operator")
    parser.add_argument("--dtype", type=str, default="fp32", choices=["fp32", "fp16", "bf16"])
    args = parser.parse_args()

    if not torch.cuda.is_available():
        raise RuntimeError("CUDA GPU required for operator benchmark.")

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    dtype = {"fp32": torch.float32, "fp16": torch.float16, "bf16": torch.bfloat16}[args.dtype]

    info = get_backend_info()
    gpu_name = torch.cuda.get_device_name(0)
    print(f"Benchmarking on {gpu_name} | dtype={args.dtype} | backend={info}")

    # Scale batch M to represent attention (B * H * L_q) safely inside GPU memory:
    # Keep M * N <= 8,388,608 elements per benchmark call (~32 MB tensor) while for square causal
    # attention choose (B, L) cleanly so L_q = L_k = N.
    configs = [
        (64, 512),
        (96, 512),
        (128, 512),
        (256, 256),
        (512, 128),
        (1024, 64),
        (2048, 32),
        (4096, 16),
    ]

    rows: list[dict[str, object]] = []

    for N, M in configs:
        # For causal benchmark, reshape as (B_heads, L_q, L_k) with L_q = min(64, M), L_k = N if causal square isn't huge,
        # or true square attention shapes for N <= 1024. Let's use L_q = N when M >= N or B_heads = max(1, M // N) for true square attention!
        x = torch.randn(M, N, device="cuda", dtype=dtype)
        x_grad = x.detach().clone().requires_grad_(True)
        grad_out = torch.randn(M, N, device="cuda", dtype=dtype)

        # True causal shape (B_heads, L, L) for L = N keeping batch under ~32M elements
        L_causal = N
        B_causal = max(1, min(16, 4096 // N))
        if N >= 1024:
            B_causal = 1 if N >= 2048 else 2
        x_causal = torch.randn(B_causal, 1, L_causal, L_causal, device="cuda", dtype=dtype)
        x_causal_g = x_causal.detach().clone().requires_grad_(True)
        g_causal = torch.randn_like(x_causal)

        operators: list[tuple[str, bool, Callable[[], torch.Tensor], Callable[[], torch.Tensor]]] = [
            (
                "Softmax",
                False,
                lambda: torch.softmax(x, dim=-1),
                lambda: torch.softmax(x_grad, dim=-1),
            ),
            (
                "a-Diffmax (Triton a=0.5)",
                False,
                lambda: tsallis_normalize(x, alpha=0.5, dim=-1),
                lambda: tsallis_normalize(x_grad, alpha=0.5, dim=-1),
            ),
            (
                "Sparsemax (Triton a=2.0)",
                False,
                lambda: tsallis_normalize(x, alpha=2.0, dim=-1),
                lambda: tsallis_normalize(x_grad, alpha=2.0, dim=-1),
            ),
            (
                "Shrinkmax (Triton a=1.0)",
                False,
                lambda: shrinkmax(x, beta=0.5, alpha=1.0, h=1.0, method="triton"),
                lambda: shrinkmax(x_grad, beta=0.5, alpha=1.0, h=1.0, method="triton"),
            ),
            (
                "Shrinkmax (Triton b=0.75, a=0.5)",
                False,
                lambda: shrinkmax(x, beta=0.75, alpha=0.5, h=1.0, method="triton"),
                lambda: shrinkmax(x_grad, beta=0.75, alpha=0.5, h=1.0, method="triton"),
            ),
            (
                "Shrinkmax (Triton a=2.0)",
                False,
                lambda: shrinkmax(x, beta=0.5, alpha=2.0, h=1.0, method="triton"),
                lambda: shrinkmax(x_grad, beta=0.5, alpha=2.0, h=1.0, method="triton"),
            ),
            (
                "Shrinkmax (Triton Causal a=2.0)",
                True,
                lambda: shrinkmax(x_causal, beta=0.5, alpha=2.0, h=1.0, is_causal=True, method="triton"),
                lambda: shrinkmax(x_causal_g, beta=0.5, alpha=2.0, h=1.0, is_causal=True, method="triton"),
            ),
            (
                "Shrinkmax (PyTorch Scan a=2.0)",
                False,
                lambda: shrinkmax(x, beta=0.5, alpha=2.0, h=1.0, method="scan"),
                lambda: shrinkmax(x_grad, beta=0.5, alpha=2.0, h=1.0, method="scan"),
            ),
        ]
        if N <= 512:
            operators.append(
                (
                    "Shrinkmax (PyTorch Ref a=2.0)",
                    False,
                    lambda: shrinkmax(x, beta=0.5, alpha=2.0, h=1.0, method="reference"),
                    lambda: shrinkmax(x_grad, beta=0.5, alpha=2.0, h=1.0, method="reference"),
                )
            )

        for op_name, is_causal_shape, fwd_only_fn, fwd_bwd_fn in operators:
            with torch.no_grad():
                fwd_ms, fwd_p20, fwd_p80 = _bench_ms(fwd_only_fn)

            target_x = x_causal_g if is_causal_shape else x_grad
            target_g = g_causal if is_causal_shape else grad_out

            def _fwdbwd():
                if target_x.grad is not None:
                    target_x.grad = None
                out = fwd_bwd_fn()
                out.backward(target_g)

            total_ms, total_p20, total_p80 = _bench_ms(_fwdbwd)
            bwd_ms = max(0.0, total_ms - fwd_ms)
            peak_mb = _peak_mem_mb(_fwdbwd)

            eff_rows = B_causal * L_causal if is_causal_shape else M
            row = {
                "N": N,
                "M": eff_rows,
                "operator": op_name,
                "is_causal": is_causal_shape,
                "fwd_ms": round(fwd_ms, 5),
                "fwd_p20_ms": round(fwd_p20, 5),
                "fwd_p80_ms": round(fwd_p80, 5),
                "bwd_ms": round(bwd_ms, 5),
                "total_ms": round(total_ms, 5),
                "total_p20_ms": round(total_p20, 5),
                "total_p80_ms": round(total_p80, 5),
                "peak_mem_mb": round(peak_mb, 3),
            }
            rows.append(row)
            print(
                f"N={N:4d} M={eff_rows:4d} | {op_name:30s} | fwd={fwd_ms:7.3f}ms | bwd={bwd_ms:7.3f}ms | total={total_ms:7.3f}ms | mem={peak_mb:6.1f}MB"
            )

    # Compute speedups vs Scan and Reference for Shrinkmax (Triton a=2.0)
    by_n_op = {(r["N"], r["operator"]): r for r in rows}
    speedups: list[dict[str, object]] = []
    for N, M in configs:
        tri = by_n_op[(N, "Shrinkmax (Triton a=2.0)")]
        scan = by_n_op[(N, "Shrinkmax (PyTorch Scan a=2.0)")]
        soft = by_n_op[(N, "Softmax")]
        ref = by_n_op.get((N, "Shrinkmax (PyTorch Ref a=2.0)"))
        item = {
            "N": N,
            "M": M,
            "triton_fwd_ms": tri["fwd_ms"],
            "triton_total_ms": tri["total_ms"],
            "scan_fwd_ms": scan["fwd_ms"],
            "scan_total_ms": scan["total_ms"],
            "softmax_total_ms": soft["total_ms"],
            "speedup_vs_scan_fwd": round(scan["fwd_ms"] / tri["fwd_ms"], 2),
            "speedup_vs_scan_total": round(scan["total_ms"] / tri["total_ms"], 2),
        }
        if ref is not None:
            item["ref_total_ms"] = ref["total_ms"]
            item["speedup_vs_ref_total"] = round(ref["total_ms"] / tri["total_ms"], 2)
            item["mem_saving_vs_ref"] = round(ref["peak_mem_mb"] / max(tri["peak_mem_mb"], 1e-6), 2)
        speedups.append(item)

    csv_path = out_dir / "operator_benchmark.csv"
    with csv_path.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)

    metrics = {
        "gpu_name": gpu_name,
        "dtype": args.dtype,
        "backend": info,
        "speedups": speedups,
        "rows": rows,
    }
    with (out_dir / "metrics.json").open("w") as f:
        json.dump(metrics, f, indent=2)

    # Plot latency & memory comparison
    fig, axes = plt.subplots(1, 3, figsize=(15.5, 4.6))
    ns = [N for N, _ in configs]

    plot_specs = [
        ("Softmax", "#4c566a", "--", "o"),
        ("Sparsemax (Triton a=2.0)", "#88c0d0", "-.", "s"),
        ("Shrinkmax (Triton a=1.0)", "#2e7d32", "-", "^"),
        ("Shrinkmax (Triton a=2.0)", "#d81b60", "-", "D"),
        ("Shrinkmax (PyTorch Scan a=2.0)", "#fb8c00", ":", "v"),
        ("Shrinkmax (PyTorch Ref a=2.0)", "#6a1b9a", ":", "x"),
    ]

    for op, color, ls, marker in plot_specs:
        xs = [N for N in ns if (N, op) in by_n_op]
        fwds = [by_n_op[(N, op)]["fwd_ms"] for N in xs]
        tots = [by_n_op[(N, op)]["total_ms"] for N in xs]
        mems = [by_n_op[(N, op)]["peak_mem_mb"] for N in xs]
        axes[0].plot(xs, fwds, label=op, color=color, linestyle=ls, marker=marker, linewidth=2)
        axes[1].plot(xs, tots, label=op, color=color, linestyle=ls, marker=marker, linewidth=2)
        axes[2].plot(xs, mems, label=op, color=color, linestyle=ls, marker=marker, linewidth=2)

    for ax, title, ylab in zip(
        axes,
        ["Forward Latency (ms)", "Forward + Backward Latency (ms)", "Peak Allocated VRAM (MiB)"],
        ["Latency (ms)", "Latency (ms)", "Peak Memory (MiB)"],
    ):
        ax.set_xscale("log", base=2)
        ax.set_yscale("log")
        ax.set_xticks(ns)
        ax.set_xticklabels([str(n) for n in ns], rotation=35)
        ax.set_xlabel("Sequence / Context Length N")
        ax.set_ylabel(ylab)
        ax.set_title(title)
        ax.grid(True, alpha=0.3, which="both")

    axes[1].legend(loc="best", fontsize=7.5)
    fig.suptitle(f"Shrinkmax GPU Performance on {gpu_name} ({args.dtype})", fontsize=12)
    fig.tight_layout()
    fig.savefig(out_dir / "operator_benchmark.png", dpi=180)
    plt.close(fig)
    print(f"Saved benchmarks to {out_dir}")


if __name__ == "__main__":
    main()
