# GPU Latency and Memory Benchmark (`benchmarks/gpu_perf/`)

Produces the 1x3 GPU benchmark figure comparing Shrinkmax's Triton CUDA kernels against PyTorch's `O(N log N)` scan, `O(N^2)` reference, standalone Tsallis normalization, and native PyTorch Softmax across `N in {64, 96, 128, 192, 336, 512, 720, 1024, 2048, 4096}` at `rows = 4096` (plus `rows = 16384` for `N <= 512`) in both `fp32` and `fp16`.

## Measured Configurations

- **Shrinkmax sparse tail**: `beta = 0.5, alpha = 2.0` (`eta = 1.5 > 0`, 1-pass exact Sparsemax scan)
- **Shrinkmax exponential tail**: `beta = 0.5, alpha = 1.0` (`eta = 0.5 > 0`, Softmax Stage 2)
- **Shrinkmax diffuse tail**: `beta = 0.75, alpha = 0.5` (`eta = 0.25 > 0`, safeguarded Newton-bisection Stage 2; avoids the `eta = 0` shortcut)

## Usage

```bash
PYTHON_BIN=.venv/bin/python bash benchmarks/gpu_perf/run_all.sh
```

Set `ALLOW_SHARED=1` to run when another process shares the GPU (recorded in `gpu_processes_before.txt` and `gpu_processes_after.txt`).

## Outputs (`benchmarks/results/gpu_perf/rtx3090/`)

- `env.json`, `config.env`, `gpu_processes_before.txt`, `gpu_processes_after.txt`, `run.log`
- `latency_fp32.csv`, `latency_fp16.csv` (`fwd`, `bwd`, `total`, `mem`, `p20/p50/p80`, `max_abs_diff_vs_scan`)
- `shrinkmax_latency.{pdf,svg,png}` (also copied to `assets/shrinkmax_latency.{svg,png}`)
