"""Resumable orchestrator and Registry CSV/JSON exporter for EXP-T1 & TSF EXP-D2 ablations."""
from __future__ import annotations

import argparse
import csv
import fcntl
import json
import math
import os
import re
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[2]
FORECAST_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(REPO_ROOT / "reproduction" / "algorithmic"))
from common import CSV_FIELDNAMES  # noqa: E402

RESULTS_FORECAST_DIR = REPO_ROOT / "results" / "forecasting"
LOCAL_RESULTS_DIR = FORECAST_DIR / "results"
LEDGER_PATH = LOCAL_RESULTS_DIR / "tsf_runs.jsonl"
LEDGER_LOCK_PATH = LOCAL_RESULTS_DIR / "tsf_runs.lock"
CKPT_SAVE_DIR = FORECAST_DIR / "checkpoints"
LOG_DIR = FORECAST_DIR / "logs"

PYTHON_BIN = str(REPO_ROOT / ".venv" / "bin" / "python")

GROUP_T_METHODS = [
    "softmax",
    "diffmax",
    "sparsemax",
    "entmax15",
    "assmax",
    "asentmax",
    "tsallis1d_temp",
    "shrinkmax_exp",
    "shrinkmax_sparse",
    "shrinkmax_heavy",
    "shrinkmax_learnable",
]

PARAM_COUNT_MAP = {
    "softmax": 0,
    "diffmax": 0,
    "sparsemax": 0,
    "entmax15": 0,
    "assmax": 3,
    "asentmax": 3,
    "tsallis1d_temp": 2,
    "tsallis1d": 1,
    "shrinkmax_exp": 0,
    "shrinkmax_sparse": 0,
    "shrinkmax_heavy": 0,
    "shrinkmax_learnable": 2,
    "shrinkmax_uncomp": 2,
    "fixed_contraction": 2,
}

# Dataset configs & exact official hyperparameters from diffmax_scripts/exp1/1_table/
TSF_CONFIGS: dict[tuple[str, str], dict[str, Any]] = {
    ("Transformer", "ETTh1"): {
        "data": "ETTh1",
        "data_path": "ETTh1.csv",
        "root_path": "./dataset/ETT-small/",
        "enc_in": 7,
        "dec_in": 7,
        "c_out": 7,
        "h_bw": 0.25,
        "base_args": ["--e_layers", "2", "--d_layers", "1", "--factor", "3"],
        "horizons": {
            96: {"lr": "0.0005", "diffmax_alpha": "0.65"},
            192: {"lr": "5e-05", "diffmax_alpha": "0.8"},
            336: {"lr": "5e-05", "diffmax_alpha": "0.2"},
            720: {"lr": "0.0001", "diffmax_alpha": "0.95"},
        },
    },
    ("PatchTST", "ETTh1"): {
        "data": "ETTh1",
        "data_path": "ETTh1.csv",
        "root_path": "./dataset/ETT-small/",
        "enc_in": 7,
        "dec_in": 7,
        "c_out": 7,
        "h_bw": 0.25,
        "base_args": [
            "--e_layers", "3", "--d_layers", "1", "--factor", "3",
            "--d_model", "128", "--d_ff", "256", "--n_heads", "16",
            "--patch_len", "16", "--batch_size", "16",
        ],
        "horizons": {
            96: {"lr": "5e-05", "diffmax_alpha": "0.2"},
            192: {"lr": "0.0001", "diffmax_alpha": "0.2"},
            336: {"lr": "6e-05", "diffmax_alpha": "0.05"},
            720: {"lr": "0.0002", "diffmax_alpha": "0.2"},
        },
    },
    ("TimeBridge", "ETTh1"): {
        "data": "ETTh1",
        "data_path": "ETTh1.csv",
        "root_path": "./dataset/ETT-small/",
        "enc_in": 7,
        "dec_in": 7,
        "c_out": 7,
        "h_bw": 0.25,
        "base_args": [
            "--d_model", "128", "--d_ff", "128", "--batch_size", "64",
            "--period", "8", "--stable_len", "4", "--ca_layers", "0",
            "--attn_dropout", "0.15", "--alpha", "0.35",
        ],
        "horizons": {
            96: {"lr": "0.0005", "diffmax_alpha": "0.1", "extra": ["--n_heads", "8", "--ia_layers", "3", "--pd_layers", "1"]},
            192: {"lr": "0.0001", "diffmax_alpha": "0.65", "extra": ["--n_heads", "8", "--ia_layers", "3", "--pd_layers", "1"]},
            336: {"lr": "0.0001", "diffmax_alpha": "0.5", "extra": ["--n_heads", "8", "--ia_layers", "3", "--pd_layers", "1"]},
            720: {"lr": "8e-05", "diffmax_alpha": "0.8", "extra": ["--n_heads", "4", "--ia_layers", "1", "--pd_layers", "2"]},
        },
    },
    ("Transformer", "ETTh2"): {
        "data": "ETTh2",
        "data_path": "ETTh2.csv",
        "root_path": "./dataset/ETT-small/",
        "enc_in": 7,
        "dec_in": 7,
        "c_out": 7,
        "h_bw": 0.25,
        "base_args": ["--e_layers", "2", "--d_layers", "1", "--factor", "3"],
        "horizons": {
            96: {"lr": "5e-05", "diffmax_alpha": "0.2"},
            192: {"lr": "0.0001", "diffmax_alpha": "0.2"},
            336: {"lr": "0.0001", "diffmax_alpha": "0.2"},
            720: {"lr": "5e-05", "diffmax_alpha": "0.5"},
        },
    },
    ("PatchTST", "ETTh2"): {
        "data": "ETTh2",
        "data_path": "ETTh2.csv",
        "root_path": "./dataset/ETT-small/",
        "enc_in": 7,
        "dec_in": 7,
        "c_out": 7,
        "h_bw": 0.25,
        "base_args": [
            "--e_layers", "3", "--d_layers", "1", "--factor", "3",
            "--d_model", "128", "--d_ff", "256", "--n_heads", "16",
            "--patch_len", "16", "--batch_size", "16",
        ],
        "horizons": {
            96: {"lr": "0.00012", "diffmax_alpha": "0.25"},
            192: {"lr": "0.0002", "diffmax_alpha": "0.2"},
            336: {"lr": "0.0002", "diffmax_alpha": "0.2"},
            720: {"lr": "0.00012", "diffmax_alpha": "0.05"},
        },
    },
    ("Transformer", "Weather"): {
        "data": "custom",
        "data_path": "weather.csv",
        "root_path": "./dataset/weather/",
        "enc_in": 21,
        "dec_in": 21,
        "c_out": 21,
        "h_bw": 0.25,
        "base_args": ["--e_layers", "3", "--d_layers", "1", "--factor", "3"],
        "horizons": {
            96: {"lr": "0.0005", "diffmax_alpha": "0.5"},
            192: {"lr": "0.0005", "diffmax_alpha": "0.5"},
            336: {"lr": "0.001", "diffmax_alpha": "0.95"},
            720: {"lr": "5e-05", "diffmax_alpha": "0.95"},
        },
    },
    ("PatchTST", "Weather"): {
        "data": "custom",
        "data_path": "weather.csv",
        "root_path": "./dataset/weather/",
        "enc_in": 21,
        "dec_in": 21,
        "c_out": 21,
        "h_bw": 0.25,
        "base_args": [
            "--e_layers", "3", "--d_layers", "1", "--factor", "3",
            "--d_model", "128", "--d_ff", "256", "--n_heads", "16",
            "--patch_len", "16", "--batch_size", "16",
        ],
        "horizons": {
            96: {"lr": "0.002", "diffmax_alpha": "0.5"},
            192: {"lr": "0.002", "diffmax_alpha": "0.8"},
            336: {"lr": "0.001", "diffmax_alpha": "0.35"},
            720: {"lr": "0.002", "diffmax_alpha": "0.98"},
        },
    },
    ("TimeBridge", "Weather"): {
        "data": "custom",
        "data_path": "weather.csv",
        "root_path": "./dataset/weather/",
        "enc_in": 21,
        "dec_in": 21,
        "c_out": 21,
        "h_bw": 0.25,
        "base_args": [
            "--d_model", "128", "--d_ff", "128", "--n_heads", "8", "--batch_size", "32",
            "--period", "8", "--num_p", "12", "--stable_len", "4",
            "--ia_layers", "1", "--pd_layers", "1", "--ca_layers", "1",
            "--attn_dropout", "0.15", "--alpha", "0.1",
        ],
        "horizons": {
            96: {"lr": "0.0005", "diffmax_alpha": "0.2"},
            192: {"lr": "0.001", "diffmax_alpha": "0.1"},
            336: {"lr": "0.0001", "diffmax_alpha": "0.2"},
            720: {"lr": "5e-05", "diffmax_alpha": "0.2"},
        },
    },
    ("TimeBridge", "PEMS04"): {
        "data": "PEMS",
        "data_path": "PEMS04.npz",
        "root_path": "./dataset/PEMS/",
        "enc_in": 307,
        "dec_in": 307,
        "c_out": 307,
        "h_bw": 0.5,
        "base_args": [
            "--d_model", "512", "--d_ff", "512", "--n_heads", "32",
            "--ia_layers", "1", "--pd_layers", "1", "--ca_layers", "2",
            "--period", "8", "--num_p", "4", "--stable_len", "4",
            "--attn_dropout", "0.1", "--dropout", "0.0", "--batch_size", "16",
            "--lradj", "type1", "--optimizer", "adam", "--weight_decay", "0", "--clip_grad", "0",
        ],
        "horizons": {
            12: {"lr": "0.001", "diffmax_alpha": "0.8"},
            24: {"lr": "0.00065", "diffmax_alpha": "0.95"},
            48: {"lr": "0.001", "diffmax_alpha": "0.95"},
            96: {"lr": "0.00055", "diffmax_alpha": "0.925"},
        },
    },
}

# Checkpoints to keep for EXP-M3 & EXP-D1 analysis
RETAINED_CHECKPOINTS = {
    ("TimeBridge", "PEMS04", 12, "shrinkmax_learnable", 2021),
    ("TimeBridge", "PEMS04", 48, "softmax", 2021),
    ("TimeBridge", "PEMS04", 48, "shrinkmax_learnable", 2021),
    ("Transformer", "ETTh2", 96, "shrinkmax_learnable", 2021),
    ("Transformer", "ETTh2", 336, "shrinkmax_learnable", 2021),
    ("Transformer", "ETTh2", 96, "softmax", 2022),
    ("Transformer", "ETTh2", 336, "softmax", 2022),
    ("PatchTST", "ETTh2", 96, "shrinkmax_learnable", 2021),
    ("PatchTST", "ETTh2", 336, "shrinkmax_learnable", 2021),
    ("PatchTST", "ETTh2", 96, "softmax", 2022),
    ("TimeBridge", "ETTh1", 96, "shrinkmax_learnable", 2021),
    ("TimeBridge", "Weather", 96, "shrinkmax_learnable", 2021),
}

CASE_RE = re.compile(
    r"=== Running (?P<backbone>\S+) (?P<dataset>\S+) \| pred_len=(?P<pred_len>\d+) \| normalizer=(?P<normalizer>\S+) \| lr=(?P<lr>[^\s|]+)(?: \| (?P<extra>.+?))? ==="
)
METRIC_RE = re.compile(r"mse:([0-9eE.+\-]+),\s*mae:([0-9eE.+\-]+)")
EPOCH_COST_RE = re.compile(r"Epoch:\s*\d+\s*cost time:\s*([0-9.]+)")
SUMMARY_RE = re.compile(r"Train summary \| epochs=(\d+) \| avg_sec_per_epoch=([0-9.]+) \| peak_vram_gib=([0-9.]+)")
SETTING_RE = re.compile(r"start training : ([^\s>]+)")


def _default_tslib_root() -> Path:
    for name in ("Time-Series-Library-shrinkmax", "Time-Series-Library"):
        cand = REPO_ROOT.parent / name
        if (cand / "run.py").is_file():
            return cand
    raise FileNotFoundError("Could not locate Time-Series-Library-shrinkmax directory.")


def _canonical_normalizer_from_log(norm: str, extra: str) -> str:
    if norm == "shrinkmax":
        if "alpha=1.0" in extra:
            return "shrinkmax_exp"
        if "alpha=2.0" in extra:
            return "shrinkmax_sparse"
        return "shrinkmax_heavy"
    return norm


def append_ledger(rec: dict[str, Any]) -> None:
    LOCAL_RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    with LEDGER_LOCK_PATH.open("w") as lf:
        fcntl.flock(lf.fileno(), fcntl.LOCK_EX)
        try:
            with LEDGER_PATH.open("a") as f:
                f.write(json.dumps(rec) + "\n")
        finally:
            fcntl.flock(lf.fileno(), fcntl.LOCK_UN)


def load_ledger() -> dict[tuple[str, str, int, str, int], dict[str, Any]]:
    records: dict[tuple[str, str, int, str, int], dict[str, Any]] = {}
    if not LEDGER_PATH.exists():
        return records
    LOCAL_RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    with LEDGER_LOCK_PATH.open("w") as lf:
        fcntl.flock(lf.fileno(), fcntl.LOCK_SH)
        try:
            for line in LEDGER_PATH.read_text().splitlines():
                line = line.strip()
                if not line:
                    continue
                rec = json.loads(line)
                key = (
                    str(rec["backbone"]),
                    str(rec["dataset"]),
                    int(rec["pred_len"]),
                    str(rec["normalizer_label"]),
                    int(rec["seed"]),
                )
                records[key] = rec
        finally:
            fcntl.flock(lf.fileno(), fcntl.LOCK_UN)
    return records


def import_existing_logs() -> int:
    """Import all completed runs from existing forecasting logs without overwriting."""
    existing = load_ledger()
    imported = 0
    for log_name in ("run_transformer_etth2.log", "run_patchtst_etth2.log", "run_timebridge_pems04.log"):
        p = LOG_DIR / log_name
        if not p.exists():
            continue
        blocks = p.read_text(errors="replace").split("=== Running ")
        for blk in blocks[1:]:
            lines = blk.splitlines()
            m_case = CASE_RE.search("=== Running " + lines[0])
            m_met = METRIC_RE.search(blk)
            if not m_case or not m_met:
                continue
            bb = m_case.group("backbone")
            ds = m_case.group("dataset")
            pl = int(m_case.group("pred_len"))
            norm = m_case.group("normalizer")
            lr = m_case.group("lr")
            extra = (m_case.group("extra") or "").strip()
            norm_label = _canonical_normalizer_from_log(norm, extra)
            seed = 2021
            key = (bb, ds, pl, norm_label, seed)
            if key in existing:
                continue
            costs = [float(x) for x in EPOCH_COST_RE.findall(blk)]
            m_sum = SUMMARY_RE.search(blk)
            epochs = int(m_sum.group(1)) if m_sum else len(costs)
            avg_ep = float(m_sum.group(2)) if m_sum else (float(np.mean(costs)) if costs else 0.0)
            vram = float(m_sum.group(3)) if m_sum else None
            rec = {
                "domain": "main",
                "backbone": bb,
                "dataset": ds,
                "pred_len": pl,
                "normalizer": norm,
                "normalizer_label": norm_label,
                "param_count_per_head": PARAM_COUNT_MAP.get(norm_label, 2),
                "lr": lr,
                "params": extra,
                "seed": seed,
                "mse": float(m_met.group(1)),
                "mae": float(m_met.group(2)),
                "epochs": epochs,
                "avg_sec_per_epoch": round(avg_ep, 3),
                "peak_vram_gib": vram,
                "checkpoint_path": "",
                "source_log": f"reproduction/forecasting/logs/{log_name}",
            }
            append_ledger(rec)
            existing[key] = rec
            imported += 1
    return imported


def _build_method_cli(
    method_label: str,
    tslib_norm: str,
    diffmax_alpha: str,
    h_bw: float,
    init_beta: float = 0.5,
    init_alpha: float = 1.25,
) -> tuple[list[str], str]:
    if tslib_norm == "diffmax":
        return ["--normalizer", "diffmax", "--diffmax_alpha", diffmax_alpha, "--diffmax_n_iter", "50"], f"alpha={diffmax_alpha}"
    if tslib_norm == "shrinkmax":
        if method_label == "shrinkmax_exp":
            b, a = "0.5", "1.0"
        elif method_label == "shrinkmax_sparse":
            b, a = "0.5", "2.0"
        else:
            b, a = "0.75", "0.5"
        return [
            "--normalizer", "shrinkmax",
            "--shrinkmax_beta", b,
            "--shrinkmax_alpha", a,
            "--shrinkmax_h", str(h_bw),
        ], f"beta={b} alpha={a} h={h_bw}"
    if tslib_norm in ("shrinkmax_learnable", "shrinkmax_uncomp"):
        return [
            "--normalizer", tslib_norm,
            "--shrinkmax_h", str(h_bw),
            "--shrinkmax_init_beta", str(init_beta),
            "--shrinkmax_init_alpha", str(init_alpha),
        ], f"init_beta={init_beta} init_alpha={init_alpha} h={h_bw}"
    if tslib_norm in ("tsallis1d_temp", "tsallis1d", "fixed_contraction"):
        return [
            "--normalizer", tslib_norm,
            "--shrinkmax_h", str(h_bw),
            "--shrinkmax_init_alpha", str(init_alpha),
        ], f"init_alpha={init_alpha} h={h_bw}"
    return ["--normalizer", tslib_norm], ""


def build_jobs_for_stage(stage: str) -> list[dict[str, Any]]:
    jobs: list[dict[str, Any]] = []

    def _add_main(bb: str, ds: str, seeds: list[int], methods: list[str] | None = None):
        cfg = TSF_CONFIGS[(bb, ds)]
        m_list = methods or GROUP_T_METHODS
        for pl, hcfg in cfg["horizons"].items():
            for m_label in m_list:
                tslib_norm = (
                    "shrinkmax"
                    if m_label in ("shrinkmax_exp", "shrinkmax_sparse", "shrinkmax_heavy")
                    else m_label
                )
                for seed in seeds:
                    jobs.append(
                        {
                            "domain": "main",
                            "backbone": bb,
                            "dataset": ds,
                            "pred_len": pl,
                            "normalizer_label": m_label,
                            "tslib_norm": tslib_norm,
                            "seed": seed,
                            "h_bw": cfg["h_bw"],
                            "init_beta": 0.5,
                            "init_alpha": 1.25,
                        }
                    )

    if stage == "pems04":
        _add_main("TimeBridge", "PEMS04", [2021])
    elif stage == "etth2":
        _add_main("Transformer", "ETTh2", [2021, 2022, 2023])
        _add_main("PatchTST", "ETTh2", [2021, 2022, 2023])
    elif stage == "etth1":
        _add_main("Transformer", "ETTh1", [2021, 2022, 2023])
        _add_main("PatchTST", "ETTh1", [2021, 2022, 2023])
        _add_main("TimeBridge", "ETTh1", [2021, 2022, 2023])
    elif stage == "weather":
        _add_main("Transformer", "Weather", [2021, 2022, 2023])
        _add_main("PatchTST", "Weather", [2021, 2022, 2023])
        _add_main("TimeBridge", "Weather", [2021, 2022, 2023])
    elif stage == "d2_ablation":
        for bb in ("Transformer", "PatchTST"):
            ds = "ETTh2"
            cfg = TSF_CONFIGS[(bb, ds)]
            for pl in cfg["horizons"]:
                for m_label in ("tsallis1d", "shrinkmax_uncomp", "fixed_contraction"):
                    for seed in (2021, 2022, 2023):
                        jobs.append(
                            {
                                "domain": "d2_ablation",
                                "backbone": bb,
                                "dataset": ds,
                                "pred_len": pl,
                                "normalizer_label": m_label,
                                "tslib_norm": m_label,
                                "seed": seed,
                                "h_bw": cfg["h_bw"],
                                "init_beta": 0.5,
                                "init_alpha": 1.25,
                            }
                        )
                # Bandwidth sensitivity h in {0.1, 0.25, 0.5, 1.0, 2.0} (skip 0.25 if already in main)
                for h_val in (0.1, 0.5, 1.0, 2.0):
                    for seed in (2021, 2022, 2023):
                        jobs.append(
                            {
                                "domain": "d2_h_sweep",
                                "backbone": bb,
                                "dataset": ds,
                                "pred_len": pl,
                                "normalizer_label": f"shrinkmax_learnable_h{h_val}",
                                "tslib_norm": "shrinkmax_learnable",
                                "seed": seed,
                                "h_bw": h_val,
                                "init_beta": 0.5,
                                "init_alpha": 1.25,
                            }
                        )
                # Init sensitivity {(0.05, 1.0), (0.5, 1.0), (0.5, 1.5)}
                for ib, ia in ((0.05, 1.0), (0.5, 1.0), (0.5, 1.5)):
                    for seed in (2021, 2022, 2023):
                        jobs.append(
                            {
                                "domain": "d2_init_sweep",
                                "backbone": bb,
                                "dataset": ds,
                                "pred_len": pl,
                                "normalizer_label": f"shrinkmax_learnable_init_{ib}_{ia}",
                                "tslib_norm": "shrinkmax_learnable",
                                "seed": seed,
                                "h_bw": cfg["h_bw"],
                                "init_beta": ib,
                                "init_alpha": ia,
                            }
                        )
    else:
        raise ValueError(f"Unknown stage: {stage!r}")
    return jobs


def run_job(job: dict[str, Any], tslib_root: Path, log_fh, log_tag: str = "default") -> dict[str, Any]:
    bb = str(job["backbone"])
    ds = str(job["dataset"])
    pl = int(job["pred_len"])
    m_label = str(job["normalizer_label"])
    tslib_norm = str(job["tslib_norm"])
    seed = int(job["seed"])
    h_bw = float(job["h_bw"])
    ib = float(job["init_beta"])
    ia = float(job["init_alpha"])

    cfg = TSF_CONFIGS[(bb, ds)]
    hcfg = cfg["horizons"][pl]
    lr = str(hcfg["lr"])
    da = str(hcfg["diffmax_alpha"])

    keep_ckpt = (bb, ds, pl, m_label, seed) in RETAINED_CHECKPOINTS
    method_cli, extra_str = _build_method_cli(m_label, tslib_norm, da, h_bw, ib, ia)
    worker_tmp_ckpt = tslib_root / f"checkpoints_{log_tag}"

    cmd = [
        PYTHON_BIN,
        "-u",
        "run.py",
        "--model", bb,
        "--data_path", cfg["data_path"],
        "--task_name", "long_term_forecast",
        "--is_training", "1",
        "--root_path", cfg["root_path"],
        "--model_id", f"{bb}_{ds}_96_{pl}",
        "--data", cfg["data"],
        "--features", "M",
        "--seq_len", "96",
        "--label_len", "48",
        "--pred_len", str(pl),
        "--enc_in", str(cfg["enc_in"]),
        "--dec_in", str(cfg["dec_in"]),
        "--c_out", str(cfg["c_out"]),
        "--learning_rate", lr,
        "--num_workers", "0",
        "--itr", "1",
        "--seed", str(seed),
        "--des", "shrinkmax_bench",
        "--train_epochs", "20",
        "--patience", "3",
        "--checkpoints", str(CKPT_SAVE_DIR if keep_ckpt else worker_tmp_ckpt),
        *cfg["base_args"],
        *hcfg.get("extra", []),
        *method_cli,
    ]
    if keep_ckpt:
        cmd.append("--keep_checkpoints")

    hdr = f"=== Running {bb} {ds} | pred_len={pl} | normalizer={m_label} | seed={seed} | lr={lr}{(' | ' + extra_str) if extra_str else ''} ==="
    print(hdr, flush=True)
    log_fh.write(hdr + "\n")
    log_fh.flush()

    env = os.environ.copy()
    env["OMP_NUM_THREADS"] = "1"
    env["MKL_NUM_THREADS"] = "1"
    env.setdefault("CUDA_VISIBLE_DEVICES", "0")

    t0 = time.perf_counter()
    proc = subprocess.run(cmd, cwd=str(tslib_root), env=env, capture_output=True, text=True)
    elapsed = time.perf_counter() - t0
    out = proc.stdout + ("\n" + proc.stderr if proc.stderr else "")
    log_fh.write(out + "\n")
    log_fh.flush()

    if proc.returncode != 0:
        raise RuntimeError(f"TSLib failed ({proc.returncode}) on {hdr}:\n{out[-2000:]}")

    m_met = METRIC_RE.search(out)
    if not m_met:
        raise RuntimeError(f"Could not parse mse/mae for {hdr}:\n{out[-1500:]}")

    costs = [float(x) for x in EPOCH_COST_RE.findall(out)]
    m_sum = SUMMARY_RE.search(out)
    m_set = SETTING_RE.search(out)
    epochs = int(m_sum.group(1)) if m_sum else len(costs)
    avg_ep = float(m_sum.group(2)) if m_sum else (float(np.mean(costs)) if costs else round(elapsed, 3))
    vram = float(m_sum.group(3)) if m_sum else 0.0

    ckpt_rel = ""
    if keep_ckpt and m_set:
        ckpt_dir = CKPT_SAVE_DIR / m_set.group(1)
        if ckpt_dir.exists():
            ckpt_rel = str(ckpt_dir.relative_to(REPO_ROOT))

    pcnt = PARAM_COUNT_MAP.get(m_label, 2)
    rec = {
        "domain": job["domain"],
        "backbone": bb,
        "dataset": ds,
        "pred_len": pl,
        "normalizer": tslib_norm,
        "normalizer_label": m_label,
        "param_count_per_head": pcnt,
        "lr": lr,
        "params": extra_str,
        "seed": seed,
        "mse": float(m_met.group(1)),
        "mae": float(m_met.group(2)),
        "epochs": epochs,
        "avg_sec_per_epoch": round(avg_ep, 3),
        "peak_vram_gib": round(vram, 4),
        "checkpoint_path": ckpt_rel,
        "wall_sec": round(elapsed, 2),
        "source_log": "reproduction/forecasting/logs/run_tsf_suite.log",
    }
    print(f"  -> mse={rec['mse']:.5f}, mae={rec['mae']:.5f}, ep={epochs}, ep_s={rec['avg_sec_per_epoch']:.2f}s, vram={rec['peak_vram_gib']:.3f}GiB", flush=True)
    return rec


def export_registry_tables() -> None:
    ledger = list(load_ledger().values())
    main_recs = [r for r in ledger if r.get("domain", "main") == "main"]

    # 1. Registry-compliant results/forecasting/tsf_full.csv & summary
    RESULTS_FORECAST_DIR.mkdir(parents=True, exist_ok=True)
    raw_rows: list[dict[str, object]] = []
    for r in main_recs:
        subtask = f"{r['dataset']}_H{r['pred_len']}"
        for metric_name in ("mse", "mae"):
            val = float(r[metric_name])
            if not math.isfinite(val):
                raise ValueError(f"Non-finite {metric_name} in {r}")
            raw_rows.append(
                {
                    "exp_id": "EXP-T1",
                    "task": "forecasting",
                    "subtask": subtask,
                    "backbone": r["backbone"],
                    "normalizer": r["normalizer_label"],
                    "param_count_per_head": int(r["param_count_per_head"]),
                    "seed": int(r["seed"]),
                    "metric_name": metric_name,
                    "metric_value": val,
                    "train_tokens_or_epochs": f"{r['epochs']}ep",
                    "tokens_per_sec": r["avg_sec_per_epoch"],
                    "peak_vram_gib": r["peak_vram_gib"] if r["peak_vram_gib"] is not None else "",
                    "checkpoint_path": r.get("checkpoint_path", ""),
                }
            )

    tsf_full_csv = RESULTS_FORECAST_DIR / "tsf_full.csv"
    with tsf_full_csv.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=CSV_FIELDNAMES)
        w.writeheader()
        w.writerows(raw_rows)

    groups: dict[tuple[object, ...], list[float]] = {}
    for row in raw_rows:
        key = (
            row["exp_id"],
            row["task"],
            row["subtask"],
            row["backbone"],
            row["normalizer"],
            row["param_count_per_head"],
            row["metric_name"],
        )
        groups.setdefault(key, []).append(float(row["metric_value"]))

    summary_rows = []
    for key, vals in groups.items():
        arr = np.asarray(vals, dtype=np.float64)
        summary_rows.append(
            {
                "exp_id": key[0],
                "task": key[1],
                "subtask": key[2],
                "backbone": key[3],
                "normalizer": key[4],
                "param_count_per_head": key[5],
                "metric_name": key[6],
                "mean": float(arr.mean()),
                "std": float(arr.std(ddof=1)) if len(arr) > 1 else 0.0,
                "n_seeds": len(vals),
            }
        )

    summary_csv = RESULTS_FORECAST_DIR / "tsf_full_summary.csv"
    with summary_csv.open("w", newline="") as f:
        w = csv.DictWriter(
            f,
            fieldnames=["exp_id", "task", "subtask", "backbone", "normalizer", "param_count_per_head", "metric_name", "mean", "std", "n_seeds"],
        )
        w.writeheader()
        w.writerows(summary_rows)

    (RESULTS_FORECAST_DIR / "tsf_full.json").write_text(
        json.dumps({"runs": raw_rows, "summary": summary_rows, "ledger_runs": ledger}, indent=2)
    )

    # 2. Update reproduction/forecasting/results/summary.{csv,json} cleanly
    LOCAL_RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    local_csv = LOCAL_RESULTS_DIR / "summary.csv"
    local_fields = ["backbone", "dataset", "pred_len", "normalizer", "lr", "params", "seed", "mse", "mae", "family", "epochs", "avg_sec_per_epoch", "peak_vram_gib"]
    local_rows = []
    grouped_avg: dict[tuple[str, str, str], list[dict[str, Any]]] = {}
    for r in main_recs:
        fam = r["normalizer_label"]
        row = {
            "backbone": r["backbone"],
            "dataset": r["dataset"],
            "pred_len": r["pred_len"],
            "normalizer": r["normalizer"],
            "lr": r["lr"],
            "params": r["params"],
            "seed": r["seed"],
            "mse": r["mse"],
            "mae": r["mae"],
            "family": fam,
            "epochs": r["epochs"],
            "avg_sec_per_epoch": r["avg_sec_per_epoch"],
            "peak_vram_gib": r["peak_vram_gib"],
        }
        local_rows.append(row)
        grouped_avg.setdefault((r["backbone"], r["dataset"], fam), []).append(row)

    with local_csv.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=local_fields)
        w.writeheader()
        w.writerows(local_rows)

    averages = []
    for (bb, ds, fam), items in grouped_avg.items():
        averages.append(
            {
                "backbone": bb,
                "dataset": ds,
                "family": fam,
                "num_runs": len(items),
                "avg_mse": sum(float(x["mse"]) for x in items) / len(items),
                "avg_mae": sum(float(x["mae"]) for x in items) / len(items),
            }
        )
    (LOCAL_RESULTS_DIR / "summary.json").write_text(json.dumps({"runs": local_rows, "averages": averages}, indent=2))
    print(f"Exported {len(raw_rows)} Registry rows -> {tsf_full_csv}, {summary_csv}; {len(local_rows)} local rows -> {local_csv}")


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--stage", type=str, default="export", choices=["pems04", "etth2", "etth1", "weather", "d2_ablation", "export"])
    p.add_argument("--backbones", type=str, nargs="*", default=None)
    p.add_argument("--methods", type=str, nargs="*", default=None)
    p.add_argument("--seeds", type=int, nargs="*", default=None)
    p.add_argument("--horizons", type=int, nargs="*", default=None)
    p.add_argument("--dry_run", action="store_true")
    p.add_argument("--log_tag", type=str, default="default")
    p.add_argument("--no_export", action="store_true")
    args = p.parse_args()

    imported = import_existing_logs()
    if imported:
        print(f"Imported {imported} pre-existing completed runs into {LEDGER_PATH}")

    if args.stage == "export":
        export_registry_tables()
        return

    jobs = build_jobs_for_stage(args.stage)
    if args.backbones:
        jobs = [j for j in jobs if j["backbone"] in args.backbones]
    if args.methods:
        jobs = [j for j in jobs if j["normalizer_label"] in args.methods]
    if args.seeds:
        jobs = [j for j in jobs if j["seed"] in args.seeds]
    if args.horizons:
        jobs = [j for j in jobs if j["pred_len"] in args.horizons]

    existing = load_ledger()
    pending = [
        j
        for j in jobs
        if (j["backbone"], j["dataset"], int(j["pred_len"]), j["normalizer_label"], int(j["seed"])) not in existing
    ]
    print(f"Stage '{args.stage}' [{args.log_tag}]: {len(jobs)} total jobs, {len(jobs) - len(pending)} already done, {len(pending)} pending.")

    if args.dry_run:
        for j in pending[:20]:
            print("  PENDING:", j)
        if len(pending) > 20:
            print(f"  ... and {len(pending) - 20} more.")
        return

    tslib_root = _default_tslib_root()
    LOG_DIR.mkdir(parents=True, exist_ok=True)
    log_path = LOG_DIR / (f"run_tsf_suite_{args.log_tag}.log" if args.log_tag != "default" else "run_tsf_suite.log")
    with log_path.open("a") as log_fh:
        for idx, job in enumerate(pending, 1):
            print(f"[{args.log_tag} {idx}/{len(pending)}] ", end="", flush=True)
            rec = run_job(job, tslib_root, log_fh, log_tag=args.log_tag)
            append_ledger(rec)
            if not args.no_export and idx % 4 == 0:
                export_registry_tables()
    if not args.no_export:
        export_registry_tables()


if __name__ == "__main__":
    main()
