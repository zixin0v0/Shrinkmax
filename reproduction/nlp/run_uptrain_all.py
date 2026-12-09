"""Resumable orchestrator for EXP-N1 Stage 1: ModernBERT-base equal-budget MLM uptraining."""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
NLP_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(NLP_DIR))
from patch_modernbert import GROUP_N_METHODS  # noqa: E402

PYTHON_BIN = str(REPO_ROOT / ".venv" / "bin" / "python")


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--methods", type=str, nargs="*", default=GROUP_N_METHODS)
    p.add_argument("--seed", type=int, default=2021)
    p.add_argument("--steps", type=int, default=1000)
    p.add_argument("--warmup_steps", type=int, default=100)
    p.add_argument("--lr", type=float, default=5e-5)
    p.add_argument("--seq_len", type=int, default=512)
    p.add_argument("--micro_batch", type=int, default=4)
    p.add_argument("--grad_accum", type=int, default=8)
    p.add_argument("--h", type=float, default=0.5)
    p.add_argument("--train_tokens", type=int, default=20_000_000)
    p.add_argument("--val_tokens", type=int, default=2_000_000)
    p.add_argument("--val_eval_batches", type=int, default=32)
    args = p.parse_args()

    log_dir = NLP_DIR / "logs"
    runs_dir = REPO_ROOT / "results" / "nlp" / "uptrain_runs"
    ckpt_dir = NLP_DIR / "checkpoints"
    log_dir.mkdir(parents=True, exist_ok=True)
    runs_dir.mkdir(parents=True, exist_ok=True)

    env = os.environ.copy()
    env["OMP_NUM_THREADS"] = "1"
    env["MKL_NUM_THREADS"] = "1"

    summaries = []
    for norm in args.methods:
        meta_json = runs_dir / f"uptrain_{norm}_seed{args.seed}.json"
        out_ckpt = ckpt_dir / f"modernbert_{norm}_seed{args.seed}"
        if meta_json.exists() and (out_ckpt / "norm_meta.json").exists():
            print(f"[SKIP] ModernBERT uptrain {norm} (seed={args.seed}) already complete.", flush=True)
            summaries.append(json.loads(meta_json.read_text()))
            continue

        log_path = log_dir / f"uptrain_{norm}_seed{args.seed}.log"
        cmd = [
            PYTHON_BIN,
            "-u",
            str(NLP_DIR / "uptrain_mlm.py"),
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
            "--val_eval_batches", str(args.val_eval_batches),
            "--save_ckpt",
            "--save_meta_json", str(meta_json),
        ]
        print(f"=== [EXP-N1 Stage 1] Uptraining ModernBERT normalizer={norm} -> {log_path} ===", flush=True)
        with log_path.open("w") as lf:
            proc = subprocess.Popen(
                cmd, cwd=str(REPO_ROOT), env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True
            )
            assert proc.stdout is not None
            for line in proc.stdout:
                lf.write(line)
                lf.flush()
                sys.stdout.write(line)
                sys.stdout.flush()
            rc = proc.wait()
        if rc != 0:
            raise RuntimeError(f"ModernBERT uptraining failed ({rc}) for {norm}; see {log_path}")
        summaries.append(json.loads(meta_json.read_text()))

    summary_path = REPO_ROOT / "results" / "nlp" / "uptrain_summary.json"
    summary_path.write_text(json.dumps({"runs": summaries}, indent=2))
    print(f"Saved ModernBERT uptraining summary -> {summary_path}")


if __name__ == "__main__":
    main()
