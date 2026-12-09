"""Resumable orchestrator for EXP-L1: 124M Causal LM pre-training on FineWeb-Edu (40M tokens)."""
from __future__ import annotations

import argparse
import os
import subprocess
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
LM_DIR = Path(__file__).resolve().parent
PYTHON_BIN = str(REPO_ROOT / ".venv" / "bin" / "python")

GROUP_L_METHODS = [
    "softmax",
    "entmax15",
    "diffmax",
    "assmax",
    "asentmax",
    "softpick",
    "tsallis1d_temp",
    "shrinkmax_learnable",
]


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--methods", type=str, nargs="*", default=GROUP_L_METHODS)
    p.add_argument("--seed", type=int, default=2021)
    p.add_argument("--steps", type=int, default=1221)
    p.add_argument("--warmup_steps", type=int, default=120)
    p.add_argument("--lr", type=float, default=8e-4)
    p.add_argument("--seq_len", type=int, default=512)
    p.add_argument("--micro_batch", type=int, default=8)
    p.add_argument("--grad_accum", type=int, default=8)
    p.add_argument("--h", type=float, default=0.5)
    p.add_argument("--train_tokens", type=int, default=60_000_000)
    p.add_argument("--val_tokens", type=int, default=5_000_000)
    p.add_argument("--val_eval_tokens", type=int, default=1_000_000)
    args = p.parse_args()

    log_dir = LM_DIR / "logs"
    runs_dir = REPO_ROOT / "results" / "lm" / "runs"
    ckpt_dir = LM_DIR / "checkpoints"
    log_dir.mkdir(parents=True, exist_ok=True)
    runs_dir.mkdir(parents=True, exist_ok=True)

    env = os.environ.copy()
    env["OMP_NUM_THREADS"] = "1"
    env["MKL_NUM_THREADS"] = "1"

    for norm in args.methods:
        meta_json = runs_dir / f"lm_124m_{norm}_seed{args.seed}.json"
        ckpt_pt = ckpt_dir / f"lm_124m_N{args.seq_len}_{norm}_seed{args.seed}.pt"
        if meta_json.exists() and ckpt_pt.exists():
            print(f"[SKIP] {norm} (seed={args.seed}) already complete: {meta_json}", flush=True)
            continue

        log_path = log_dir / f"lm_124m_{norm}_seed{args.seed}.log"
        cmd = [
            PYTHON_BIN,
            "-u",
            str(LM_DIR / "train_lm.py"),
            "--tier", "124m",
            "--normalizer", norm,
            "--seq_len", str(args.seq_len),
            "--h", str(args.h),
            "--micro_batch", str(args.micro_batch),
            "--grad_accum", str(args.grad_accum),
            "--lr", str(args.lr),
            "--steps", str(args.steps),
            "--warmup_steps", str(args.warmup_steps),
            "--seed", str(args.seed),
            "--val_tokens", str(args.val_tokens),
            "--train_tokens", str(args.train_tokens),
            "--val_eval_tokens", str(args.val_eval_tokens),
            "--save_ckpt",
            "--save_meta_json", str(meta_json),
        ]
        print(f"=== [EXP-L1 Main 124M] Running normalizer={norm} seed={args.seed} -> {log_path} ===", flush=True)
        with log_path.open("w") as lf:
            proc = subprocess.Popen(
                cmd,
                cwd=str(REPO_ROOT),
                env=env,
                stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT,
                text=True,
            )
            assert proc.stdout is not None
            for line in proc.stdout:
                lf.write(line)
                lf.flush()
                sys.stdout.write(line)
                sys.stdout.flush()
            rc = proc.wait()
        if rc != 0:
            raise RuntimeError(f"EXP-L1 run failed ({rc}) for {norm}; see {log_path}")


if __name__ == "__main__":
    main()
