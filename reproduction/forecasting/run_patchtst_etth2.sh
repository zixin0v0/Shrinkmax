#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "$SCRIPT_DIR/../.." && pwd)"
DEFAULT_TSLIB_ROOT="$(cd "$REPO_ROOT/.." && pwd)/Time-Series-Library-shrinkmax"
if [[ ! -f "$DEFAULT_TSLIB_ROOT/run.py" && -f "$(cd "$REPO_ROOT/.." && pwd)/Time-Series-Library/run.py" ]]; then
  DEFAULT_TSLIB_ROOT="$(cd "$REPO_ROOT/.." && pwd)/Time-Series-Library"
fi
TSLIB_ROOT="${TSLIB_ROOT:-$DEFAULT_TSLIB_ROOT}"

if [[ ! -f "$TSLIB_ROOT/run.py" ]]; then
  echo "Error: run.py not found under TSLIB_ROOT='$TSLIB_ROOT'." >&2
  exit 1
fi

export OMP_NUM_THREADS=1
export MKL_NUM_THREADS=1
export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0}"
PYTHON_BIN="${PYTHON_BIN:-$REPO_ROOT/.venv/bin/python}"
LOG_DIR="${LOG_DIR:-$SCRIPT_DIR/logs}"
KEEP_CHECKPOINTS="${KEEP_CHECKPOINTS:-0}"
H_BW="${H_BW:-0.25}"

mkdir -p "$LOG_DIR"
LOG_FILE="$LOG_DIR/run_patchtst_etth2.log"
: > "$LOG_FILE"
exec > >(tee -a "$LOG_FILE") 2>&1

cd "$TSLIB_ROOT"

run_case() {
  local pred_len="$1"
  local lr="$2"
  local normalizer="$3"
  local p1="${4:-}"
  local p2="${5:-}"
  local p3="${6:-}"

  local args=(
    -u run.py
    --model PatchTST
    --data_path ETTh2.csv
    --task_name long_term_forecast
    --is_training 1
    --root_path ./dataset/ETT-small/
    --model_id "PatchTST_ETTh2_96_${pred_len}"
    --data ETTh2
    --features M
    --seq_len 96
    --label_len 48
    --pred_len "$pred_len"
    --e_layers 3
    --d_layers 1
    --factor 3
    --enc_in 7
    --dec_in 7
    --c_out 7
    --d_model 128
    --d_ff 256
    --n_heads 16
    --patch_len 16
    --batch_size 16
    --learning_rate "$lr"
    --num_workers 0
    --itr 1
    --normalizer "$normalizer"
    --seed 2021
    --des shrinkmax_bench
    --train_epochs 20
    --patience 3
  )

  local extra=""
  if [[ "$normalizer" == "diffmax" ]]; then
    args+=(--diffmax_alpha "$p1" --diffmax_n_iter 50)
    extra="alpha=${p1}"
  elif [[ "$normalizer" == "shrinkmax" ]]; then
    args+=(--shrinkmax_beta "$p1" --shrinkmax_alpha "$p2" --shrinkmax_h "$p3")
    extra="beta=${p1} alpha=${p2} h=${p3}"
  fi
  if [[ "$KEEP_CHECKPOINTS" == "1" ]]; then
    args+=(--keep_checkpoints)
  fi

  echo "=== Running PatchTST ETTh2 | pred_len=${pred_len} | normalizer=${normalizer} | lr=${lr}${extra:+ | ${extra}} ==="
  "$PYTHON_BIN" "${args[@]}"
}

run_horizon() {
  local H="$1"
  local lr="$2"
  local dm_a="$3"
  local sh_b="$4"
  run_case "$H" "$lr" softmax
  run_case "$H" "$lr" diffmax "$dm_a"
  run_case "$H" "$lr" sparsemax
  run_case "$H" "$lr" shrinkmax 0.5 1.0 "$H_BW"
  run_case "$H" "$lr" shrinkmax 0.5 2.0 "$H_BW"
  run_case "$H" "$lr" shrinkmax "$sh_b" "$dm_a" "$H_BW"
}

run_horizon 96  0.00012 0.25 1.0
run_horizon 192 0.0002  0.2  1.05
run_horizon 336 0.0002  0.2  1.05
run_horizon 720 0.00012 0.05 1.2

echo "=== Completed run_patchtst_etth2.sh ==="
