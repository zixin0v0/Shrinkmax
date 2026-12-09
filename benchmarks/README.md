# Shrinkmax Benchmark Suite

GPU latency, memory scaling, and parity benchmarks for Shrinkmax's Triton CUDA kernels against PyTorch's `O(N log N)` scan, `O(N^2)` reference, standalone Tsallis normalization, and native PyTorch Softmax.

## Primary Suite (`benchmarks/gpu_perf/`)

Runs full `fp32` and `fp16` latency (`fwd`, `bwd`, `total`) and peak memory (`mem`) sweeps across `N in {64, 96, 128, 192, 336, 512, 720, 1024, 2048, 4096}` at `rows = 4096` (plus `rows = 16384` for `N <= 512`), exports `benchmarks/results/gpu_perf/rtx3090/`, and updates `assets/shrinkmax_latency.{svg,png}`:

```bash
PYTHON_BIN=.venv/bin/python bash benchmarks/gpu_perf/run_all.sh
```

See [`benchmarks/gpu_perf/README.md`](gpu_perf/README.md) for details.

## Quick Standalone Scripts

```bash
MPLCONFIGDIR=/tmp/matplotlib-shrinkmax .venv/bin/python benchmarks/bench_operator.py --dtype fp32
.venv/bin/python benchmarks/bench_memory.py
```

Outputs are written to `benchmarks/results/`.
