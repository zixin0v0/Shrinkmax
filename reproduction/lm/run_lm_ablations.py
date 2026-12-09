"""EXP-D2 LM 60M Ablation Runner (Core Attribution + Bandwidth/Init Sensitivity)."""
from __future__ import annotations

import argparse
import csv
import json
import math
import os
import subprocess
import sys
from pathlib import Path
from typing import Any

import numpy as np
import torch

REPO_ROOT = Path(__file__).resolve().parents[2]
LM_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(REPO_ROOT / "reproduction" / "algorithmic"))
sys.path.insert(0, str(LM_DIR))

from common import CSV_FIELDNAMES  # noqa: E402
from data import DEFAULT_DATA_DIR, prepare_wikitext103_test  # noqa: E402
from eval_lm import eval_shard_ppl, load_lm_checkpoint  # noqa: E402

PYTHON_BIN = str(REPO_ROOT / ".venv" / "bin" / "python")
RESULTS_DIR = REPO_ROOT / "results" / "lm"

CORE_METHODS = [
    "shrinkmax_learnable",
    "tsallis1d_temp",
    "tsallis1d",
    "shrinkmax_uncomp",
    "fixed_contraction",
]


def build_ablation_jobs() -> list[dict[str, Any]]:
    jobs: list[dict[str, Any]] = []
    for norm in CORE_METHODS:
        for seed in (2021, 2022, 2023):
            jobs.append(
                {
                    "group": "core",
                    "normalizer": norm,
                    "label": norm,
                    "h": 0.5,
                    "init_beta": None,
                    "init_alpha": None,
                    "seed": seed,
                    "tag": "",
                }
            )
    for h_val in (0.1, 0.25, 1.0, 2.0):
        jobs.append(
            {
                "group": "h_sweep",
                "normalizer": "shrinkmax_learnable",
                "label": f"shrinkmax_learnable_h{h_val}",
                "h": h_val,
                "init_beta": None,
                "init_alpha": None,
                "seed": 2021,
                "tag": f"h{h_val}",
            }
        )
    for ib, ia in ((0.05, 1.0), (0.5, 1.0), (0.5, 1.5)):
        jobs.append(
            {
                "group": "init_sweep",
                "normalizer": "shrinkmax_learnable",
                "label": f"shrinkmax_learnable_init_{ib}_{ia}",
                "h": 0.5,
                "init_beta": ib,
                "init_alpha": ia,
                "seed": 2021,
                "tag": f"init_{ib}_{ia}",
            }
        )
    return jobs


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--steps", type=int, default=366)
    p.add_argument("--warmup_steps", type=int, default=40)
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--seq_len", type=int, default=512)
    p.add_argument("--micro_batch", type=int, default=16)
    p.add_argument("--grad_accum", type=int, default=4)
    p.add_argument("--train_tokens", type=int, default=60_000_000)
    p.add_argument("--val_tokens", type=int, default=5_000_000)
    p.add_argument("--keep_ckpts", action="store_true")
    args = p.parse_args()

    runs_dir = RESULTS_DIR / "ablations_60m"
    log_dir = LM_DIR / "logs"
    runs_dir.mkdir(parents=True, exist_ok=True)
    log_dir.mkdir(parents=True, exist_ok=True)

    val_path = DEFAULT_DATA_DIR / "fineweb_val_5M.bin"
    wt_path = prepare_wikitext103_test(DEFAULT_DATA_DIR)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    env = os.environ.copy()
    env["OMP_NUM_THREADS"] = "1"
    env["MKL_NUM_THREADS"] = "1"

    jobs = build_ablation_jobs()
    rows: list[dict[str, object]] = []

    for idx, j in enumerate(jobs, 1):
        label = j["label"]
        seed = int(j["seed"])
        eval_json = runs_dir / f"eval_{label}_seed{seed}.json"
        meta_json = runs_dir / f"meta_{label}_seed{seed}.json"
        tag = j["tag"]
        ckpt_name = f"lm_60m_N{args.seq_len}_{j['normalizer']}{('_' + tag) if tag else ''}_seed{seed}.pt"
        ckpt_path = LM_DIR / "checkpoints" / ckpt_name

        if not eval_json.exists():
            if not (meta_json.exists() and ckpt_path.exists()):
                cmd = [
                    PYTHON_BIN,
                    "-u",
                    str(LM_DIR / "train_lm.py"),
                    "--tier", "60m",
                    "--normalizer", str(j["normalizer"]),
                    "--seq_len", str(args.seq_len),
                    "--h", str(j["h"]),
                    "--micro_batch", str(args.micro_batch),
                    "--grad_accum", str(args.grad_accum),
                    "--lr", str(args.lr),
                    "--steps", str(args.steps),
                    "--warmup_steps", str(args.warmup_steps),
                    "--seed", str(seed),
                    "--val_tokens", str(args.val_tokens),
                    "--train_tokens", str(args.train_tokens),
                    "--val_eval_tokens", "1000000",
                    "--save_ckpt",
                    "--save_meta_json", str(meta_json),
                ]
                if tag:
                    cmd.extend(["--ckpt_tag", tag])
                if j["init_beta"] is not None:
                    cmd.extend(["--init_beta", str(j["init_beta"])])
                if j["init_alpha"] is not None:
                    cmd.extend(["--init_alpha", str(j["init_alpha"])])

                log_path = log_dir / f"lm_60m_{label}_seed{seed}.log"
                print(f"[{idx}/{len(jobs)}] Running 60M ablation {label} seed={seed} -> {log_path}", flush=True)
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
                    raise RuntimeError(f"60M ablation failed ({rc}) for {label} seed={seed}")

            meta = json.loads(meta_json.read_text())
            model, _ = load_lm_checkpoint(ckpt_path, device)
            id_ppl, _ = eval_shard_ppl(model, val_path, seq_len=512, batch_size=16, max_tokens=1_000_000, device=device)
            wt_ppl, _ = eval_shard_ppl(model, wt_path, seq_len=512, batch_size=16, max_tokens=500_000, device=device)
            ex2_ppl, _ = eval_shard_ppl(model, val_path, seq_len=1024, batch_size=8, max_tokens=512_000, device=device)
            del model
            torch.cuda.empty_cache()

            payload = {
                **j,
                "param_count_per_head": meta["param_count_per_head"],
                "total_tokens": meta["total_tokens"],
                "tokens_per_sec": meta["tokens_per_sec_per_gpu"],
                "peak_vram_gib": meta["peak_vram_gib"],
                "fineweb_edu_val_ppl": id_ppl,
                "wikitext103_test_ppl": wt_ppl,
                "extrap_N1024_ppl": ex2_ppl,
            }
            eval_json.write_text(json.dumps(payload, indent=2))
            if not args.keep_ckpts and ckpt_path.exists():
                ckpt_path.unlink()
        else:
            payload = json.loads(eval_json.read_text())

        for subtask, mval in [
            ("fineweb_edu_val", payload["fineweb_edu_val_ppl"]),
            ("wikitext103_test", payload["wikitext103_test_ppl"]),
            ("extrap_N1024", payload["extrap_N1024_ppl"]),
        ]:
            val_f = float(mval)
            assert math.isfinite(val_f)
            rows.append(
                {
                    "exp_id": "EXP-D2",
                    "task": "lm_60m",
                    "subtask": subtask,
                    "backbone": "LM-60M",
                    "normalizer": payload["label"],
                    "param_count_per_head": payload["param_count_per_head"],
                    "seed": payload["seed"],
                    "metric_name": "ppl",
                    "metric_value": val_f,
                    "train_tokens_or_epochs": f"{int(payload['total_tokens'])//1_000_000}M_tok",
                    "tokens_per_sec": payload["tokens_per_sec"],
                    "peak_vram_gib": payload["peak_vram_gib"],
                    "checkpoint_path": "",
                }
            )

    out_csv = RESULTS_DIR / "lm_60m_ablations.csv"
    with out_csv.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=CSV_FIELDNAMES)
        w.writeheader()
        w.writerows(rows)
    (RESULTS_DIR / "lm_60m_ablations.json").write_text(json.dumps({"rows": rows}, indent=2))
    print(f"Saved {len(rows)} rows -> {out_csv}")


if __name__ == "__main__":
    main()
