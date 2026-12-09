#!/usr/bin/env bash
# End-to-end GPU latency & memory suite for Shrinkmax (RTX 3090, fp32 & fp16).
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
cd "${ROOT}"
PYTHON_BIN="${PYTHON_BIN:-.venv/bin/python}"
export CUDA_DEVICE_ORDER=PCI_BUS_ID
export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0}"
export MPLCONFIGDIR="${MPLCONFIGDIR:-/tmp/matplotlib-shrinkmax}"

source benchmarks/gpu_perf/config.env

OUT="${OUT:-benchmarks/results/gpu_perf/rtx3090}"
mkdir -p "${OUT}"
: > "${OUT}/run.log"
exec > >(tee -a "${OUT}/run.log") 2>&1

gpu_busy() {
    local uuids
    uuids=$(nvidia-smi -i "${CUDA_VISIBLE_DEVICES}" --query-gpu=uuid --format=csv,noheader)
    nvidia-smi --query-compute-apps=gpu_uuid,pid,process_name,used_memory --format=csv,noheader \
        | grep -F -f <(echo "${uuids}") || true
}

echo "== 1. Environment =="
"${PYTHON_BIN}" benchmarks/gpu_perf/collect_env.py "${OUT}/env.json" >/dev/null
cp benchmarks/gpu_perf/config.env "${OUT}/config.env"
BUSY=$(gpu_busy)
echo "CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES}; other compute processes: ${BUSY:-none}"
echo "${BUSY:-none}" > "${OUT}/gpu_processes_before.txt"
if [ -n "${BUSY}" ] && [ "${ALLOW_SHARED:-0}" != "1" ]; then
    echo "Selected GPU is busy; set ALLOW_SHARED=1 to proceed anyway."
    exit 1
fi

echo "== 2. Latency + Memory (fp32) =="
"${PYTHON_BIN}" benchmarks/gpu_perf/bench_latency.py \
    --dtype fp32 --rows ${MAIN_ROWS} --cols ${MAIN_COLS} --h ${H_BW} \
    --warmup-ms ${WARMUP_MS} --rep-ms ${REP_MS} --seed ${SEED} \
    --csv "${OUT}/latency_fp32.csv"

"${PYTHON_BIN}" benchmarks/gpu_perf/bench_latency.py \
    --dtype fp32 --rows ${HIGH_ROWS} --cols ${HIGH_COLS} --h ${H_BW} \
    --warmup-ms ${WARMUP_MS} --rep-ms ${REP_MS} --seed ${SEED} \
    --append --csv "${OUT}/latency_fp32.csv"

echo "== 3. Latency + Memory (fp16) =="
"${PYTHON_BIN}" benchmarks/gpu_perf/bench_latency.py \
    --dtype fp16 --rows ${MAIN_ROWS} --cols ${MAIN_COLS} --h ${H_BW} \
    --warmup-ms ${WARMUP_MS} --rep-ms ${REP_MS} --seed ${SEED} \
    --csv "${OUT}/latency_fp16.csv"

"${PYTHON_BIN}" benchmarks/gpu_perf/bench_latency.py \
    --dtype fp16 --rows ${HIGH_ROWS} --cols ${HIGH_COLS} --h ${H_BW} \
    --warmup-ms ${WARMUP_MS} --rep-ms ${REP_MS} --seed ${SEED} \
    --append --csv "${OUT}/latency_fp16.csv"

BUSY_AFTER=$(gpu_busy)
echo "${BUSY_AFTER:-none}" > "${OUT}/gpu_processes_after.txt"
echo "Other compute processes after timing: ${BUSY_AFTER:-none}"

echo "== 4. Plotting 1x3 Latency & Memory Figure =="
"${PYTHON_BIN}" benchmarks/gpu_perf/plot_latency.py \
    --csv "${OUT}/latency_fp32.csv" \
    --out "${OUT}/shrinkmax_latency" \
    --rows ${MAIN_ROWS}

mkdir -p assets
cp "${OUT}/shrinkmax_latency.svg" assets/shrinkmax_latency.svg
cp "${OUT}/shrinkmax_latency.png" assets/shrinkmax_latency.png

mkdir -p "${OUT}/scripts"
cp benchmarks/gpu_perf/*.py benchmarks/gpu_perf/run_all.sh benchmarks/gpu_perf/config.env "${OUT}/scripts/"
echo "done: ${OUT}"
