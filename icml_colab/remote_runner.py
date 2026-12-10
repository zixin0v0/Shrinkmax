"""Adaptive Single-GPU Multi-Process Concurrency Controller running on the Colab VM.

Implements Phase II Step 2:
- Stepwise concurrency ramp-up (K = 1 -> 2 -> 3 -> ...) using actual queued formal training runs.
- Live GPU VRAM, GPU SM utilization, host CPU/RAM telemetry.
- Stops ramping if projected VRAM > 82% of GPU VRAM, CPU/RAM thrashes, or aggregate
  throughput scaling V(K+1)/V(K) < 1.10; settles at optimal K*.
- Runs every job as an isolated OS subprocess with atomic result JSON + checkpoint output.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

REMOTE_REPO = Path("/content/workplace/a-Diffmax")
REMOTE_TSLIB = Path("/content/workplace/Time-Series-Library-shrinkmax")
REMOTE_RESULTS_DIR = REMOTE_REPO / "icml_colab" / "remote_runs"

VALI_LOSS_RE = re.compile(r"Vali Loss:\s*([0-9eE.+\-]+)")
TRAIN_LOSS_TSF_RE = re.compile(r"Epoch:\s*(\d+),\s*Steps:\s*\d+\s*\|\s*Train Loss:\s*([0-9eE.+\-]+)\s*Vali Loss:\s*([0-9eE.+\-]+)")
ITER_LOSS_TSF_RE = re.compile(r"iters:\s*(\d+),\s*epoch:\s*(\d+)\s*\|\s*loss:\s*([0-9eE.+\-]+)")
STEP_ALG_RE = re.compile(r"\[STEP\]\s+\S+\s+seed=\d+\s+step=(\d+)/(\d+)\s+loss=([0-9eE.+\-]+)\s+sps=([0-9.]+)\s+tps=([0-9.]+)")
STEP_LM_RE = re.compile(r"\[LM\s+[^\]]+\]\s+step\s+(\d+)/(\d+)\s*\|\s*loss=([0-9eE.+\-]+)\s*\|\s*gnorm=[^\s|]+\s*\|\s*tok/s/gpu=([0-9,]+)")
METRIC_RE = re.compile(r"mse:([0-9eE.+\-]+),\s*mae:([0-9eE.+\-]+)")
SUMMARY_RE = re.compile(r"Train summary \| epochs=(\d+) \| avg_sec_per_epoch=([0-9.]+) \| peak_vram_gib=([0-9.]+)")
SETTING_RE = re.compile(r"start training : ([^\s>]+)")
LIVE_TELEMETRY_PATH = REMOTE_REPO / "icml_colab" / "live_telemetry.json"


def query_gpu_telemetry() -> dict[str, Any]:
    """Query live GPU name, VRAM, SM util, temperature, and power draw via nvidia-smi."""
    try:
        out = subprocess.check_output(
            [
                "nvidia-smi",
                "--query-gpu=name,memory.used,memory.total,utilization.gpu,utilization.memory,temperature.gpu,power.draw,power.limit",
                "--format=csv,noheader,nounits",
            ],
            text=True,
            timeout=10,
        ).strip().splitlines()[0]
        parts = [x.strip() for x in out.split(",")]
        gpu_name = parts[0]
        used_gib = float(parts[1]) / 1024.0
        total_gib = float(parts[2]) / 1024.0
        gpu_util = float(parts[3])
        mem_util = float(parts[4])
        temp_c = float(parts[5]) if parts[5] not in ("N/A", "[N/A]", "") else None
        pwr_w = float(parts[6]) if parts[6] not in ("N/A", "[N/A]", "") else None
        pwr_lim = float(parts[7]) if parts[7] not in ("N/A", "[N/A]", "") else None
        return {
            "gpu_name": gpu_name,
            "vram_used_gib": round(used_gib, 3),
            "vram_total_gib": round(total_gib, 3),
            "vram_frac": round(used_gib / max(total_gib, 1e-6), 4),
            "gpu_util_pct": gpu_util,
            "mem_util_pct": mem_util,
            "temperature_c": temp_c,
            "power_draw_w": pwr_w,
            "power_limit_w": pwr_lim,
        }
    except Exception:
        return {
            "gpu_name": "UNKNOWN",
            "vram_used_gib": 0.0,
            "vram_total_gib": 24.0,
            "vram_frac": 0.0,
            "gpu_util_pct": 0.0,
            "mem_util_pct": 0.0,
            "temperature_c": None,
            "power_draw_w": None,
            "power_limit_w": None,
        }


def parse_live_process_log(log_path: Path, kind: str, wall_sec: float) -> dict[str, Any]:
    """Extract live progress, loss curve points, throughput, and ETA from an active subprocess log."""
    info: dict[str, Any] = {
        "progress_pct": 0.0,
        "step": 0,
        "total_steps": 0,
        "latest_loss": None,
        "throughput": None,
        "throughput_unit": "",
        "eta_sec": None,
        "loss_curve": [],
    }
    if not log_path.exists():
        return info
    try:
        txt = log_path.read_text(errors="replace")
    except Exception:
        return info
    if len(txt) > 64000:
        txt = txt[-64000:]

    if kind in ("counting", "trigger"):
        matches = STEP_ALG_RE.findall(txt)
        if matches:
            curve = []
            for st_s, tot_s, loss_s, sps_s, tps_s in matches[-40:]:
                curve.append([int(st_s), float(loss_s)])
            st, tot, loss_v, sps_v, tps_v = int(matches[-1][0]), int(matches[-1][1]), float(matches[-1][2]), float(matches[-1][3]), float(matches[-1][4])
            info["step"] = st
            info["total_steps"] = tot
            info["progress_pct"] = round(100.0 * st / max(tot, 1), 1)
            info["latest_loss"] = loss_v
            info["throughput"] = round(tps_v, 0)
            info["throughput_unit"] = "tok/s"
            if sps_v > 0 and tot > st:
                info["eta_sec"] = round((tot - st) / sps_v, 1)
            info["loss_curve"] = curve
    elif kind == "tsf":
        ep_matches = TRAIN_LOSS_TSF_RE.findall(txt)
        it_matches = ITER_LOSS_TSF_RE.findall(txt)
        curve = []
        if ep_matches:
            for ep_s, tr_l, val_l in ep_matches[-25:]:
                curve.append([int(ep_s), float(tr_l), float(val_l)])
            ep = int(ep_matches[-1][0])
            info["step"] = ep
            info["total_steps"] = 20
            info["progress_pct"] = round(min(99.0, 100.0 * ep / 20.0), 1)
            info["latest_loss"] = float(ep_matches[-1][1])
            info["latest_val_loss"] = float(ep_matches[-1][2])
            if ep > 0 and wall_sec > 0:
                sec_per_ep = wall_sec / ep
                info["throughput"] = round(1.0 / max(sec_per_ep, 1e-6), 3)
                info["throughput_unit"] = "ep/s"
                info["eta_sec"] = round(max(0, 10 - ep) * sec_per_ep, 1)
        elif it_matches:
            for idx_m, (it_s, ep_s, l_s) in enumerate(it_matches[-25:], 1):
                curve.append([idx_m, float(l_s)])
            info["step"] = int(it_matches[-1][1])
            info["total_steps"] = 20
            info["progress_pct"] = round(min(95.0, 5.0 * info["step"]), 1)
            info["latest_loss"] = float(it_matches[-1][2])
        info["loss_curve"] = curve
    elif kind == "lm":
        matches = STEP_LM_RE.findall(txt)
        if matches:
            curve = []
            for st_s, tot_s, l_s, tps_s in matches[-60:]:
                curve.append([int(st_s), float(l_s)])
            st = int(matches[-1][0])
            tot = int(matches[-1][1])
            loss_v = float(matches[-1][2])
            tps_v = float(matches[-1][3].replace(",", ""))
            info["step"] = st
            info["total_steps"] = tot
            info["progress_pct"] = round(100.0 * st / max(tot, 1), 1)
            info["latest_loss"] = loss_v
            info["throughput"] = round(tps_v, 0)
            info["throughput_unit"] = "tok/s"
            if st > 0 and wall_sec > 0:
                sps = st / wall_sec
                info["eta_sec"] = round((tot - st) / max(sps, 1e-6), 1)
            info["loss_curve"] = curve
    return info


def write_live_telemetry(
    batch_name: str,
    cur_k: int,
    max_k: int,
    total_tasks: int,
    completed_cnt: int,
    failed_cnt: int,
    pending_cnt: int,
    active: dict[str, dict[str, Any]],
    recent_done: list[dict[str, Any]],
    batch_t0: float,
    cu_rate_per_hr: float,
) -> None:
    """Atomically write live telemetry JSON on VM for non-blocking colab download polling."""
    now = time.perf_counter()
    tel = query_gpu_telemetry()
    ram_frac = query_host_ram_frac()
    active_list = []
    for rid, info in active.items():
        wall = now - info["t0"]
        parsed = parse_live_process_log(info["log_path"], info["task"]["kind"], wall)
        active_list.append({
            "run_id": rid,
            "workstream": info["task"].get("workstream", ""),
            "kind": info["task"]["kind"],
            "label": info["task"].get("label", info["task"].get("normalizer", "")),
            "seed": info["task"].get("seed"),
            "pid": info["proc"].pid,
            "wall_sec": round(wall, 1),
            "k_launch": info["k_launch"],
            **parsed,
        })
    elapsed = now - batch_t0
    jobs_per_hr = round(completed_cnt * 3600.0 / max(elapsed, 1.0), 2) if completed_cnt > 0 else 0.0
    eta_batch_sec = round((pending_cnt + len(active)) * 3600.0 / jobs_per_hr, 1) if jobs_per_hr > 0 else None
    payload = {
        "updated_epoch": round(time.time(), 2),
        "updated_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "batch_name": batch_name,
        "gpu": tel,
        "host": {
            "cpu_count": os.cpu_count(),
            "ram_frac": ram_frac,
        },
        "concurrency": {
            "current_k": cur_k,
            "max_k": max_k,
            "active_workers": len(active),
        },
        "batch_progress": {
            "total": total_tasks,
            "completed": completed_cnt,
            "failed": failed_cnt,
            "running": len(active),
            "pending": pending_cnt,
            "elapsed_sec": round(elapsed, 1),
            "jobs_per_hr": jobs_per_hr,
            "jobs_per_cu_est": round(jobs_per_hr / max(cu_rate_per_hr, 0.1), 2) if jobs_per_hr > 0 else 0.0,
            "eta_sec": eta_batch_sec,
        },
        "active_processes": active_list,
        "recent_completed": recent_done[-15:],
    }
    LIVE_TELEMETRY_PATH.parent.mkdir(parents=True, exist_ok=True)
    tmp = LIVE_TELEMETRY_PATH.with_suffix(".tmp")
    tmp.write_text(json.dumps(payload, indent=2))
    tmp.replace(LIVE_TELEMETRY_PATH)


def query_host_ram_frac() -> float:
    tot = avail = 1
    with open("/proc/meminfo") as f:
        for line in f:
            if line.startswith("MemTotal:"):
                tot = int(line.split()[1])
            elif line.startswith("MemAvailable:"):
                avail = int(line.split()[1])
    return round(1.0 - avail / max(tot, 1), 4)


def build_task_command(task: dict[str, Any], out_dir: Path) -> tuple[list[str], Path, dict[str, str]]:
    """Build exact isolated subprocess command for algorithmic, TSF, or LM tasks."""
    env = os.environ.copy()
    env["OMP_NUM_THREADS"] = "1"
    env["MKL_NUM_THREADS"] = "1"
    env["OPENBLAS_NUM_THREADS"] = "1"
    env["PYTHONUNBUFFERED"] = "1"
    env["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True"

    kind = task["kind"]
    run_id = task["run_id"]
    py = sys.executable

    if kind == "counting":
        cmd = [
            py, "-u", str(REMOTE_REPO / "reproduction" / "algorithmic" / "run_histogram_counting.py"),
            "--methods", str(task["normalizer"]),
            "--seeds", str(task["seed"]),
            "--steps", str(task.get("steps", 12000)),
            "--h", str(task.get("h", 0.5)),
            "--label_override", str(task["label"]),
            "--ckpt_subdir", str(task.get("ckpt_subdir", "histogram_counting_12k")),
            "--out_prefix", f"icml_{run_id}",
        ]
        if task.get("init_beta") is not None:
            cmd.extend(["--init_beta", str(task["init_beta"])])
        if task.get("init_alpha") is not None:
            cmd.extend(["--init_alpha", str(task["init_alpha"])])
        if task.get("init_tau") is not None:
            cmd.extend(["--init_tau", str(task["init_tau"])])
        if task.get("val_only"):
            cmd.append("--val_only")
        if not task.get("save_ckpt", True):
            cmd.append("--no_save_ckpt")
        return cmd, REMOTE_REPO / "reproduction" / "algorithmic", env

    if kind == "trigger":
        cmd = [
            py, "-u", str(REMOTE_REPO / "reproduction" / "algorithmic" / "run_trigger_averaging.py"),
            "--methods", str(task["normalizer"]),
            "--seeds", str(task["seed"]),
            "--configs", str(task.get("config", "2L2H")),
            "--max_steps", str(task.get("max_steps", 10000)),
            "--eval_samples", str(task.get("eval_samples", 256)),
            "--h", str(task.get("h", 0.5)),
            "--label_override", str(task["label"]),
            "--out_prefix", f"icml_{run_id}",
        ]
        if task.get("init_beta") is not None:
            cmd.extend(["--init_beta", str(task["init_beta"])])
        if task.get("init_alpha") is not None:
            cmd.extend(["--init_alpha", str(task["init_alpha"])])
        if task.get("init_tau") is not None:
            cmd.extend(["--init_tau", str(task["init_tau"])])
        if task.get("val_only"):
            cmd.append("--val_only")
        if not task.get("save_ckpt", True):
            cmd.append("--no_save_ckpt")
        return cmd, REMOTE_REPO / "reproduction" / "algorithmic", env

    if kind == "tsf":
        tslib_norm = str(task["tslib_norm"])
        ckpt_dir = (
            REMOTE_REPO / "reproduction" / "forecasting" / "checkpoints"
            if task.get("keep_ckpt", False)
            else REMOTE_TSLIB / f"tmp_ckpts_{run_id}"
        )
        cmd = [
            py, "-u", "run.py",
            "--model", str(task["backbone"]),
            "--data_path", str(task["data_path"]),
            "--task_name", "long_term_forecast",
            "--is_training", "1",
            "--root_path", str(task["root_path"]),
            "--model_id", f"{task['backbone']}_{task['dataset']}_96_{task['pred_len']}",
            "--data", str(task["data"]),
            "--features", "M",
            "--seq_len", "96",
            "--label_len", "48",
            "--pred_len", str(task["pred_len"]),
            "--enc_in", str(task["enc_in"]),
            "--dec_in", str(task["dec_in"]),
            "--c_out", str(task["c_out"]),
            "--learning_rate", str(task["lr"]),
            "--num_workers", "0",
            "--itr", "1",
            "--seed", str(task["seed"]),
            "--des", f"icml_{hashlib.md5(run_id.encode()).hexdigest()[:8]}",
            "--train_epochs", "20",
            "--patience", "3",
            "--checkpoints", str(ckpt_dir),
            *[str(x) for x in task.get("base_args", [])],
            *[str(x) for x in task.get("extra_args", [])],
            "--normalizer", tslib_norm,
        ]
        if tslib_norm == "diffmax":
            cmd.extend(["--diffmax_alpha", str(task["diffmax_alpha"]), "--diffmax_n_iter", "50"])
        elif tslib_norm in ("shrinkmax", "shrinkmax_fixed_uncomp"):
            cmd.extend([
                "--shrinkmax_beta", str(task["beta"]),
                "--shrinkmax_alpha", str(task["alpha"]),
                "--shrinkmax_h", str(task["h"]),
            ])
        elif tslib_norm in ("shrinkmax_learnable", "shrinkmax_uncomp", "shrinkmax_2d_temp"):
            cmd.extend([
                "--shrinkmax_h", str(task["h"]),
                "--shrinkmax_init_beta", str(task["init_beta"]),
                "--shrinkmax_init_alpha", str(task["init_alpha"]),
                "--shrinkmax_init_tau", str(task.get("init_tau", 1.0)),
            ])
        elif tslib_norm in ("tsallis1d_temp", "tsallis1d"):
            cmd.extend([
                "--shrinkmax_init_alpha", str(task.get("init_alpha", 1.25)),
                "--shrinkmax_init_tau", str(task.get("init_tau", 1.0)),
            ])
        elif tslib_norm in ("fixed_contraction", "fixed_contraction_const"):
            cmd.extend([
                "--shrinkmax_h", str(task["h"]),
                "--shrinkmax_init_alpha", str(task.get("init_alpha", 1.25)),
            ])
        if task.get("keep_ckpt", False):
            cmd.append("--keep_checkpoints")
        return cmd, REMOTE_TSLIB, env

    if kind == "lm":
        meta_json = out_dir / f"meta_{run_id}.json"
        resume_pt = REMOTE_REPO / "reproduction" / "lm" / "checkpoints" / f"resume_{run_id}.pt"
        cmd = [
            py, "-u", str(REMOTE_REPO / "reproduction" / "lm" / "train_lm.py"),
            "--tier", str(task["tier"]),
            "--normalizer", str(task["normalizer"]),
            "--seq_len", str(task.get("seq_len", 512)),
            "--h", str(task.get("h", 0.5)),
            "--micro_batch", str(task["micro_batch"]),
            "--grad_accum", str(task["grad_accum"]),
            "--lr", str(task["lr"]),
            "--steps", str(task["steps"]),
            "--warmup_steps", str(task.get("warmup_steps", 200)),
            "--seed", str(task["seed"]),
            "--data_dir", str(task.get("data_dir", "/content/lm_data")),
            "--val_tokens", str(task.get("val_tokens", 5_000_000)),
            "--train_tokens", str(task.get("train_tokens", 180_000_000)),
            "--val_eval_tokens", str(task.get("val_eval_tokens", 1_000_000)),
            "--eval_every", str(task.get("eval_every", 1000)),
            "--save_every_steps", str(task.get("save_every_steps", 500)),
            "--resume_state_path", str(resume_pt),
            "--save_meta_json", str(meta_json),
        ]
        if task.get("init_beta") is not None:
            cmd.extend(["--init_beta", str(task["init_beta"])])
        if task.get("init_alpha") is not None:
            cmd.extend(["--init_alpha", str(task["init_alpha"])])
        if task.get("init_tau") is not None:
            cmd.extend(["--init_tau", str(task["init_tau"])])
        if task.get("ckpt_tag"):
            cmd.extend(["--ckpt_tag", str(task["ckpt_tag"])])
        if task.get("save_ckpt", True):
            cmd.append("--save_ckpt")
        if task.get("eval_end", False):
            cmd.append("--eval_end")
        if task.get("grad_checkpoint", False):
            cmd.append("--grad_checkpoint")
        return cmd, REMOTE_REPO, env

    raise ValueError(f"Unknown task kind: {kind!r}")


def parse_task_result(task: dict[str, Any], out_dir: Path, log_text: str, wall_sec: float, k_used: int) -> dict[str, Any]:
    kind = task["kind"]
    run_id = task["run_id"]
    rec: dict[str, Any] = {
        "run_id": run_id,
        "workstream": task.get("workstream", ""),
        "kind": kind,
        "label": task.get("label", task.get("normalizer", "")),
        "seed": task["seed"],
        "wall_sec": round(wall_sec, 2),
        "concurrency_k": k_used,
        "task_spec": task,
        "status": "COMPLETED",
    }

    if kind in ("counting", "trigger"):
        res_json = REMOTE_REPO / "results" / "algorithmic" / f"icml_{run_id}.json"
        if not res_json.exists():
            raise RuntimeError(f"Missing algorithmic result JSON: {res_json}")
        data = json.loads(res_json.read_text())
        rec["rows"] = data["runs"]
        # Extract val metric cleanly
        for r in data["runs"]:
            if r["metric_name"] in ("val_count_acc_pct", "val_total_mse"):
                rec["val_metric_name"] = r["metric_name"]
                rec["val_metric_value"] = float(r["metric_value"])
            if r.get("checkpoint_path"):
                rec["checkpoint_path"] = r["checkpoint_path"]
        # Copy individual json into out_dir & clean up temporary prefix clutter in results/algorithmic
        (out_dir / f"alg_{run_id}.json").write_text(res_json.read_text())
        for suf in (".json", ".csv", "_summary.csv", "_config.json"):
            p = REMOTE_REPO / "results" / "algorithmic" / f"icml_{run_id}{suf}"
            if p.exists():
                p.unlink()
        return rec

    if kind == "tsf":
        m_met = METRIC_RE.search(log_text)
        if not m_met:
            raise RuntimeError(f"Could not parse TSF mse/mae for {run_id}:\n{log_text[-1500:]}")
        val_losses = [float(x) for x in VALI_LOSS_RE.findall(log_text)]
        if not val_losses:
            raise RuntimeError(f"Could not parse TSF Vali Loss for {run_id}:\n{log_text[-1500:]}")
        m_sum = SUMMARY_RE.search(log_text)
        m_set = SETTING_RE.search(log_text)
        ckpt_rel = ""
        if task.get("keep_ckpt", False) and m_set:
            cdir = REMOTE_REPO / "reproduction" / "forecasting" / "checkpoints" / m_set.group(1)
            if cdir.exists():
                ckpt_rel = str(cdir.relative_to(REMOTE_REPO))
        # Clean up tmp checkpoint directory if not keeping
        tmp_dir = REMOTE_TSLIB / f"tmp_ckpts_{run_id}"
        if tmp_dir.exists():
            import shutil
            shutil.rmtree(tmp_dir, ignore_errors=True)
        rec.update({
            "backbone": task["backbone"],
            "dataset": task["dataset"],
            "pred_len": int(task["pred_len"]),
            "normalizer": task["tslib_norm"],
            "normalizer_label": task["label"],
            "param_count_per_head": int(task.get("param_count_per_head", 2)),
            "best_vali_loss": round(min(val_losses), 7),
            "val_metric_name": "best_vali_loss",
            "val_metric_value": round(min(val_losses), 7),
            "mse": float(m_met.group(1)),
            "mae": float(m_met.group(2)),
            "epochs": int(m_sum.group(1)) if m_sum else len(val_losses),
            "avg_sec_per_epoch": float(m_sum.group(2)) if m_sum else round(wall_sec / max(len(val_losses), 1), 3),
            "peak_vram_gib": float(m_sum.group(3)) if m_sum else 0.0,
            "checkpoint_path": ckpt_rel,
        })
        return rec

    if kind == "lm":
        meta_json = out_dir / f"meta_{run_id}.json"
        if not meta_json.exists():
            raise RuntimeError(f"Missing LM meta JSON: {meta_json}")
        meta = json.loads(meta_json.read_text())
        rec.update(meta)
        rec["val_metric_name"] = "val_ppl"
        rec["val_metric_value"] = float(meta["val_ppl"])
        return rec

    return rec


def run_batch(
    batch_file: Path,
    out_dir: Path,
    start_k: int = 10,
    max_k: int = 16,
    fixed_k: int = 0,
    ramp_probe_sec: float = 45.0,
    cu_rate_per_hr: float = 2.73,
) -> dict[str, Any]:
    """Execute a batch of formal training jobs with high-utilization dynamic concurrency.

    Starts directly at `start_k` (default 10) to saturate GPU immediately without slow ramp-up,
    keeps worker slots continuously filled, and dynamically adapts K up to `max_k` or backs off
    based on actual aggregate throughput, VRAM/RAM headroom, and runtime stability (OOM/failures).
    """
    tasks: list[dict[str, Any]] = json.loads(batch_file.read_text())
    out_dir.mkdir(parents=True, exist_ok=True)
    log_dir = out_dir / "logs"
    log_dir.mkdir(parents=True, exist_ok=True)
    done_jsonl = out_dir / "completed.jsonl"
    stop_file = out_dir / "STOP"
    target_k_file = out_dir / "TARGET_K"
    if stop_file.exists():
        stop_file.unlink()

    done_ids: set[str] = set()
    if done_jsonl.exists():
        for line in done_jsonl.read_text().splitlines():
            if line.strip():
                try:
                    done_ids.add(json.loads(line)["run_id"])
                except Exception:
                    pass

    queue = [t for t in tasks if t["run_id"] not in done_ids]
    initial_pending = len(queue)
    print(f"[RUNNER] Batch {batch_file.name}: total={len(tasks)}, skipped_done={len(tasks)-initial_pending}, pending={initial_pending}", flush=True)
    if not queue:
        return {"completed": 0, "failed": 0, "k_star": fixed_k or start_k, "ramp_log": []}

    # Start directly at high target concurrency, respecting TARGET_K override if already present
    init_k = fixed_k if fixed_k > 0 else max(1, min(start_k, max_k, len(queue)))
    if target_k_file.exists():
        try:
            ov_k = int(target_k_file.read_text().strip())
            if 1 <= ov_k <= 32:
                init_k = min(ov_k, len(queue))
                print(f"[OVERRIDE] Using initial TARGET_K={init_k}", flush=True)
        except Exception:
            pass
    cur_k = init_k
    best_k = cur_k
    best_jph = 0.0
    adapt_enabled = (fixed_k <= 0) and (max_k > 1)
    ramp_log: list[dict[str, Any]] = []
    last_adapt_ts = time.perf_counter()
    window_start_ts = time.perf_counter()
    window_done = 0
    window_oom_or_fail = 0
    prev_window_jph: float | None = None

    active: dict[str, dict[str, Any]] = {}
    recent_done: list[dict[str, Any]] = []
    completed_cnt = 0
    failed_cnt = 0
    failures: list[dict[str, Any]] = []
    batch_t0 = time.perf_counter()
    last_tel_ts = 0.0

    def _launch_one(task: dict[str, Any], k_now: int) -> None:
        cmd, cwd, env = build_task_command(task, out_dir)
        log_path = log_dir / f"{task['run_id']}.log"
        lf = log_path.open("w")
        proc = subprocess.Popen(cmd, cwd=str(cwd), env=env, stdout=lf, stderr=subprocess.STDOUT)
        active[task["run_id"]] = {
            "task": task,
            "proc": proc,
            "log_fh": lf,
            "log_path": log_path,
            "t0": time.perf_counter(),
            "k_launch": k_now,
        }
        print(f"[LAUNCH K={k_now} active={len(active)} pending={len(queue)}] {task['run_id']}", flush=True)

    # Immediately launch initial K processes (staggered by 0.6s to avoid simultaneous Python import spike)
    while len(active) < cur_k and queue and not stop_file.exists():
        _launch_one(queue.pop(0), cur_k)
        if len(active) < cur_k and queue:
            time.sleep(0.6)

    while queue or active:
        # Check live manual/external override file TARGET_K if present
        if target_k_file.exists():
            try:
                ov_k = int(target_k_file.read_text().strip())
                if 1 <= ov_k <= 32 and ov_k != cur_k:
                    print(f"[OVERRIDE] TARGET_K updated cur_k: {cur_k} -> {ov_k}", flush=True)
                    cur_k = ov_k
            except Exception:
                pass

        # 1. Reap finished subprocesses
        finished_ids = []
        for rid, info in list(active.items()):
            rc = info["proc"].poll()
            if rc is not None:
                finished_ids.append((rid, rc))

        for rid, rc in finished_ids:
            info = active.pop(rid)
            info["log_fh"].close()
            wall = time.perf_counter() - info["t0"]
            log_text = info["log_path"].read_text(errors="replace")
            if rc == 0:
                try:
                    rec = parse_task_result(info["task"], out_dir, log_text, wall, info["k_launch"])
                    with done_jsonl.open("a") as f:
                        f.write(json.dumps(rec) + "\n")
                    completed_cnt += 1
                    window_done += 1
                    recent_done.append({
                        "run_id": rid,
                        "workstream": info["task"].get("workstream", ""),
                        "kind": info["task"]["kind"],
                        "label": info["task"].get("label", ""),
                        "seed": info["task"].get("seed"),
                        "wall_sec": round(wall, 1),
                        "val_metric_name": rec.get("val_metric_name"),
                        "val_metric_value": rec.get("val_metric_value"),
                        "k": info["k_launch"],
                    })
                    print(
                        f"[DONE {completed_cnt}/{initial_pending}] {rid} | "
                        f"wall={wall:.1f}s | val={rec.get('val_metric_value')} | K={info['k_launch']}",
                        flush=True,
                    )
                except Exception as e:
                    failed_cnt += 1
                    window_oom_or_fail += 1
                    failures.append({"run_id": rid, "error": str(e), "tail": log_text[-1000:]})
                    print(f"[PARSE_FAIL] {rid}: {e}", flush=True)
            else:
                is_oom = ("out of memory" in log_text.lower()) or ("cuda error" in log_text.lower()) or (rc == -9)
                retries_done = int(info["task"].get("_retries", 0))
                if is_oom and retries_done < 4:
                    # Auto back-off concurrency and re-queue task on transient OOM
                    new_k = max(1, cur_k - 1 if cur_k <= 3 else cur_k - 2)
                    print(f"[OOM BACKOFF] {rid} hit OOM/kill (rc={rc}); reducing K: {cur_k} -> {new_k} and re-queuing", flush=True)
                    cur_k = new_k
                    window_oom_or_fail += 1
                    t_retry = dict(info["task"])
                    t_retry["_retries"] = retries_done + 1
                    queue.append(t_retry)
                else:
                    failed_cnt += 1
                    window_oom_or_fail += 1
                    failures.append({"run_id": rid, "rc": rc, "tail": log_text[-1500:]})
                    print(f"[FAIL rc={rc}] {rid} (wall={wall:.1f}s)\n{log_text[-600:]}", flush=True)

        # 2. Dynamic throughput & stability adaptation (no gpu_util false ceiling!)
        now = time.perf_counter()
        if adapt_enabled and queue and not stop_file.exists() and (now - last_adapt_ts >= ramp_probe_sec):
            tel = query_gpu_telemetry()
            ram_frac = query_host_ram_frac()
            win_sec = max(now - window_start_ts, 1.0)
            win_jph = round(window_done * 3600.0 / win_sec, 2) if window_done > 0 else 0.0
            per_proc_vram = tel["vram_used_gib"] / max(len(active), 1)
            proj_next_frac = ((cur_k + 2) * max(per_proc_vram, 0.25)) / max(tel["vram_total_gib"], 1.0)

            action = "HOLD"
            if tel["vram_frac"] > 0.86 or ram_frac > 0.88 or window_oom_or_fail > 0:
                if cur_k > 2:
                    cur_k = max(2, cur_k - 1)
                    action = f"BACKOFF->{cur_k}"
                # Always reset window_oom_or_fail after handling backoff so it never cascades down to K=2!
                window_oom_or_fail = 0
                window_start_ts = now
                window_done = 0
            elif cur_k < max_k and tel["vram_frac"] < 0.62 and proj_next_frac <= 0.80 and ram_frac <= 0.80 and len(active) >= cur_k:
                # Immediately widen when VRAM headroom is abundant (no need to wait for 4 slow jobs to finish)
                cur_k = min(max_k, cur_k + 2)
                action = f"WIDEN_VRAM->{cur_k}"
            elif window_done >= max(4, cur_k // 2):
                if win_jph > best_jph:
                    best_jph = win_jph
                    best_k = cur_k
                if prev_window_jph is not None and win_jph < prev_window_jph * 0.92 and cur_k > best_k:
                    # Aggregate throughput dropped; settle back to best_k
                    cur_k = best_k
                    adapt_enabled = False
                    action = f"SETTLE_BEST->{cur_k}"
                elif cur_k < max_k and proj_next_frac <= 0.80 and ram_frac <= 0.80:
                    prev_window_jph = win_jph
                    cur_k = min(max_k, cur_k + 2)
                    action = f"WIDEN->{cur_k}"
                else:
                    prev_window_jph = win_jph
                window_start_ts = now
                window_done = 0
                window_oom_or_fail = 0

            ramp_log.append({
                "k": cur_k,
                "telemetry": tel,
                "ram_frac": ram_frac,
                "window_jph": win_jph,
                "jobs_per_cu_est": round(win_jph / max(cu_rate_per_hr, 0.1), 2) if win_jph > 0 else None,
                "action": action,
            })
            print(
                f"[ADAPT K={cur_k}] vram={tel['vram_used_gib']:.2f}/{tel['vram_total_gib']:.1f}GiB "
                f"({tel['vram_frac']*100:.1f}%), util={tel['gpu_util_pct']:.0f}%, pwr={tel.get('power_draw_w')}W, "
                f"ram={ram_frac*100:.1f}%, win_jph={win_jph} -> {action}",
                flush=True,
            )
            last_adapt_ts = now

        # 3. Keep worker slots continuously filled up to cur_k
        while len(active) < cur_k and queue and not stop_file.exists():
            _launch_one(queue.pop(0), cur_k)
            if len(active) < cur_k and queue:
                time.sleep(0.3)

        if stop_file.exists() and not active:
            print("[RUNNER] STOP signal detected and all in-flight jobs finished cleanly.", flush=True)
            break

        now_tel = time.perf_counter()
        if now_tel - last_tel_ts >= 10.0:
            try:
                write_live_telemetry(
                    batch_file.name,
                    cur_k,
                    max_k,
                    initial_pending,
                    completed_cnt,
                    failed_cnt,
                    len(queue),
                    active,
                    recent_done,
                    batch_t0,
                    cu_rate_per_hr,
                )
            except Exception:
                pass
            last_tel_ts = now_tel

        time.sleep(1.5)

    try:
        write_live_telemetry(
            batch_file.name, cur_k, max_k, initial_pending,
            completed_cnt, failed_cnt, len(queue), active, recent_done, batch_t0, cu_rate_per_hr,
        )
    except Exception:
        pass

    total_wall = time.perf_counter() - batch_t0
    summary = {
        "batch_file": str(batch_file),
        "completed": completed_cnt,
        "failed": failed_cnt,
        "k_star": cur_k,
        "best_k": best_k,
        "total_wall_sec": round(total_wall, 2),
        "jobs_per_hr": round(completed_cnt * 3600.0 / max(total_wall, 1.0), 2),
        "jobs_per_cu_est": round((completed_cnt * 3600.0 / max(total_wall, 1.0)) / max(cu_rate_per_hr, 0.1), 2),
        "ramp_log": ramp_log,
        "failures": failures,
    }
    (out_dir / "batch_summary.json").write_text(json.dumps(summary, indent=2))
    print(f"[RUNNER] Batch complete: {json.dumps({k: v for k, v in summary.items() if k != 'failures'})}", flush=True)
    return summary


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--batch_file", type=Path, required=True)
    p.add_argument("--out_dir", type=Path, required=True)
    p.add_argument("--start_k", type=int, default=10)
    p.add_argument("--max_k", type=int, default=16)
    p.add_argument("--fixed_k", type=int, default=0)
    p.add_argument("--ramp_probe_sec", type=float, default=45.0)
    p.add_argument("--cu_rate_per_hr", type=float, default=2.73)
    args = p.parse_args()
    run_batch(
        args.batch_file,
        args.out_dir,
        start_k=args.start_k,
        max_k=args.max_k,
        fixed_k=args.fixed_k,
        ramp_probe_sec=args.ramp_probe_sec,
        cu_rate_per_hr=args.cu_rate_per_hr,
    )


if __name__ == "__main__":
    main()
