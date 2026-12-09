"""GPU peak memory scaling benchmark comparing Shrinkmax Triton, PyTorch Scan, and O(N^2) Reference."""
from __future__ import annotations

import argparse
import csv
from pathlib import Path

import torch

from shrinkmax import shrinkmax


def _peak_mb(fn) -> float:
    torch.cuda.empty_cache()
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    base = torch.cuda.memory_allocated()
    fn()
    torch.cuda.synchronize()
    return (torch.cuda.max_memory_allocated() - base) / (1024.0 * 1024.0)


def main() -> None:
    parser = argparse.ArgumentParser(description="Benchmark Shrinkmax peak CUDA memory.")
    parser.add_argument("--out-csv", type=str, default="benchmarks/results/memory_scaling.csv")
    args = parser.parse_args()

    if not torch.cuda.is_available():
        raise RuntimeError("CUDA GPU required.")

    rows = []
    M = 256
    for N in [128, 256, 512, 1024, 2048, 4096]:
        x = torch.randn(M, N, device="cuda", dtype=torch.float32, requires_grad=True)
        g = torch.randn_like(x)

        def run_method(meth: str) -> str | float:
            try:
                def _step() -> None:
                    x.grad = None
                    y = shrinkmax(x, beta=0.5, alpha=2.0, h=1.0, method=meth)
                    y.backward(g)

                return round(_peak_mb(_step), 3)
            except torch.cuda.OutOfMemoryError:
                torch.cuda.empty_cache()
                return "OOM"

        tri_mb = run_method("triton")
        scan_mb = run_method("scan")
        ref_mb = run_method("reference")

        rows.append(
            {
                "M": M,
                "N": N,
                "triton_peak_mb": tri_mb,
                "scan_peak_mb": scan_mb,
                "reference_peak_mb": ref_mb,
            }
        )
        print(f"M={M} N={N:4d} | Triton={tri_mb} MiB | Scan={scan_mb} MiB | Reference={ref_mb} MiB")

    out_path = Path(args.out_csv)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)


if __name__ == "__main__":
    main()
