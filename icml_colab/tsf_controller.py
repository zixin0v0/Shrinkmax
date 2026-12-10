"""Detached, VRAM-Aware Autonomous TSF Controller for Shrinkmax ICML (WS3-TSF, WS4, WS7-TSF, WS8-TSF, PEMS04).

Uses detached remote_runner.py launches so the Colab Jupyter kernel stays IDLE (zero exec timeout/disconnect deadlocks),
groups TSF tasks by backbone/VRAM profile to saturate 75-82% VRAM without OOM, syncs incrementally, recovers from VM
reclamation, and releases the Colab runtime automatically when done or when the CU cap is reached.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
import traceback
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[1]
ICML_DIR = REPO_ROOT / "icml_colab"
LOGS_DIR = ICML_DIR / "logs"
STATE_FILE = ICML_DIR / "scheduler_state.json"
EXITCODE_FILE = ICML_DIR / "scheduler.exitcode"

sys.path.insert(0, str(ICML_DIR))
import colab_ops  # noqa: E402
import cu_ledger  # noqa: E402
import lm_scheduler  # noqa: E402
import orchestrator  # noqa: E402


def write_state(payload: dict[str, Any]) -> None:
    ICML_DIR.mkdir(parents=True, exist_ok=True)
    payload["updated_at"] = cu_ledger.utc_now()
    payload["updated_epoch"] = round(time.time(), 2)
    payload["pid"] = os.getpid()
    tmp = STATE_FILE.with_suffix(".tmp")
    tmp.write_text(json.dumps(payload, indent=2))
    tmp.replace(STATE_FILE)


def ensure_tsf_session(session_name: str, gpu_preference: list[str]) -> tuple[str, dict[str, Any]]:
    try:
        hw = colab_ops.probe_remote_hw(session_name)
        if not hw.get("workspace_ready") or not hw.get("tslib_ready"):
            print(f"[TSF-SETUP] Session '{session_name}' alive but workspace/TSLib missing; running setup_remote_env...", flush=True)
            backend = colab_ops.setup_remote_env(session_name, include_tsf_data=True)
            colab_ops.save_phase1_status(session_name, hw.get("gpu_name", gpu_preference[0]), hw, backend)
        return hw.get("gpu_name", gpu_preference[0]), hw
    except Exception as e:
        print(f"[TSF-RECOVERY] Probe failed on '{session_name}' ({e}); re-acquiring GPU {gpu_preference}...", flush=True)
        gpu_tier, hw = colab_ops.acquire_gpu_session(session_name, gpu_preference, high_mem=False)
        backend = colab_ops.setup_remote_env(session_name, include_tsf_data=True)
        colab_ops.save_phase1_status(session_name, gpu_tier, hw, backend)
        return gpu_tier, hw


def scale_k_for_gpu(base_l4_start_k: int, base_l4_max_k: int, vram_gib: float, cpu_count: int, is_heavy_vram: bool) -> tuple[int, int]:
    """Scale concurrency K to maximize VRAM utilization (~75-82%) and CPU headroom on any acquired GPU."""
    vram_ratio = max(1.0, vram_gib / 22.0)
    if is_heavy_vram:
        # Transformer (~2.95 GiB/proc) or PEMS04 (~3.5 GiB/proc): VRAM-bounded!
        # Target ~78-82% VRAM (e.g. 6 on 22GiB L4 -> 17.7GiB; 10-11 on 40GiB A100; 20+ on 96GiB G4)
        start_k = min(int(round(base_l4_start_k * vram_ratio)), max(base_l4_start_k, cpu_count * 2))
        max_k = min(int(round(base_l4_max_k * vram_ratio)), max(base_l4_max_k, cpu_count * 2))
    else:
        # PatchTST (~0.15 GiB) / TimeBridge (~0.31 GiB): CPU/SM-bounded, pack generously!
        start_k = min(max(base_l4_start_k, int(cpu_count * 1.15)), 20)
        max_k = min(max(base_l4_max_k, int(cpu_count * 1.6)), 24)
    return max(1, start_k), max(start_k, max_k)


def run_detached_group_with_recovery(
    state: dict[str, Any],
    session_name: str,
    gpu_preference: list[str],
    wave_name: str,
    tasks: list[dict[str, Any]],
    base_l4_start_k: int,
    base_l4_max_k: int,
    is_heavy_vram: bool,
    workstream_tag: str,
    sync_checkpoints: bool,
    chunk_size: int,
    fixed_k: int = 0,
    max_retries: int = 4,
) -> dict[str, Any]:
    state["current_wave"] = wave_name
    state["active_session"] = session_name
    state["status"] = "RUNNING"
    write_state(state)

    last_err = ""
    for attempt in range(1, max_retries + 1):
        allowed, led = cu_ledger.can_claim_new_work(estimated_cu=1.0, allow_elastic=False)
        if not allowed:
            print(f"[TSF-BUDGET] Primary cap reached ({led['cumulative_spent_cu']} CU). Stopping gracefully.", flush=True)
            state["status"] = "BUDGET_STOP"
            write_state(state)
            return {"wave": wave_name, "stopped_for_budget": True}
        try:
            gpu_name, hw = ensure_tsf_session(session_name, gpu_preference)
            vram = float(hw.get("vram_gib", 22.0))
            cpus = int(hw.get("cpu_count", 12) or 12)
            start_k, max_k = scale_k_for_gpu(base_l4_start_k, base_l4_max_k, vram, cpus, is_heavy_vram)
            if fixed_k > 0:
                start_k = max_k = fixed_k
            print(f"[TSF-GROUP {wave_name}] GPU={gpu_name} ({vram:.1f}GiB, {cpus}CPU) -> start_k={start_k}, max_k={max_k}", flush=True)
            res = orchestrator.execute_wave_detached(
                session_name=session_name,
                wave_name=wave_name,
                tasks=tasks,
                start_k=start_k,
                max_k=max_k,
                fixed_k=fixed_k,
                ramp_probe_sec=60.0,
                workstream_tag=workstream_tag,
                sync_checkpoints=sync_checkpoints,
                chunk_size=chunk_size,
                poll_interval_sec=45,
                incremental_sync_sec=480,
                sync_lm_resume=False,
                allow_elastic=False,
                min_estimated_cu=1.0,
            )
            # Check if any failed tasks remain in this group and do 1 clean retry pass if needed
            done_now = orchestrator.load_all_completed_runs()
            rem = [t for t in tasks if t["run_id"] not in done_now]
            if rem and not res.get("budget_stopped"):
                print(f"[TSF-GROUP {wave_name}] {len(rem)} tasks still pending (prior transient failure); retrying at safer K={max(1, start_k - 1)}...", flush=True)
                res2 = orchestrator.execute_wave_detached(
                    session_name=session_name,
                    wave_name=wave_name,
                    tasks=rem,
                    start_k=max(1, start_k - 1),
                    max_k=max(1, start_k),
                    fixed_k=0,
                    ramp_probe_sec=60.0,
                    workstream_tag=workstream_tag,
                    sync_checkpoints=sync_checkpoints,
                    chunk_size=chunk_size,
                    poll_interval_sec=45,
                    incremental_sync_sec=480,
                    allow_elastic=False,
                    min_estimated_cu=1.0,
                )
                res["completed_new"] = int(res.get("completed_new", 0)) + int(res2.get("completed_new", 0))
            state.setdefault("completed_waves", []).append({
                "wave": wave_name,
                "finished_at": cu_ledger.utc_now(),
                "result": res,
            })
            write_state(state)
            return res
        except Exception as e:
            last_err = f"{e}\n{traceback.format_exc()[-1000:]}"
            print(f"[TSF RETRY {attempt}/{max_retries}] {wave_name} failed: {e}", flush=True)
            state["last_error"] = str(e)
            write_state(state)
            time.sleep(20 * attempt)

    raise RuntimeError(f"TSF wave {wave_name} failed after {max_retries} attempts:\n{last_err}")


def wait_for_inflight_wave3(session_name: str) -> None:
    """If our detached wave3_tsf_val final-3 batch is currently running, wait cleanly for it and sync."""
    remote_dir = "/content/workplace/a-Diffmax/icml_colab/runs/wave3_tsf_val"
    while True:
        poll = colab_ops.poll_remote_batch(session_name, remote_dir)
        if not poll["vm_alive"]:
            break
        tel = poll.get("telemetry") or {}
        bp = tel.get("batch_progress") or {}
        running = int(bp.get("running", 0) or 0)
        pending = int(bp.get("pending", 0) or 0)
        batch_name = tel.get("batch_name", "")
        if "wave3_tsf_val" in batch_name and (running > 0 or pending > 0):
            print(f"[WAIT-W3] Waiting for in-flight {batch_name}: done={bp.get('completed')}/{bp.get('total')} run={running}", flush=True)
            colab_ops.merge_remote_completed(session_name, "wave3_tsf_val")
            time.sleep(30)
            continue
        break
    n_new = colab_ops.merge_remote_completed(session_name, "wave3_tsf_val")
    print(f"[WAIT-W3] In-flight wave3_tsf_val done (merged {n_new} new records).", flush=True)


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--session", default="shrinkmax-alg")
    p.add_argument("--gpus", nargs="+", default=["L4"])
    p.add_argument("--include_pems04", action="store_true", default=False)
    p.add_argument("--stop_when_done", action="store_true", default=True)
    args = p.parse_args()

    LOGS_DIR.mkdir(parents=True, exist_ok=True)
    if EXITCODE_FILE.exists():
        EXITCODE_FILE.unlink()

    state: dict[str, Any] = {
        "status": "STARTING",
        "started_at": cu_ledger.utc_now(),
        "active_session": args.session,
        "planned_waves": ["wave3_tsf_val", "wave4_timebridge_etth1", "wave4_ws7_ws8_patchtst", "wave4_ws4_patchtst", "wave4_ws7_ws8_transformer", "wave4_ws4_transformer"],
        "current_wave": None,
        "completed_waves": [],
        "gpu_preference": args.gpus,
        "last_error": None,
        "log_file": "icml_colab/logs/tsf_controller.log",
        "tmux_session": "shrinkmax-train",
    }
    write_state(state)

    rc = 0
    try:
        # 1. Finish wave3_tsf_val (90/90) and lock zero-test-leakage val winners!
        wait_for_inflight_wave3(args.session)
        w3_tasks = orchestrator.build_wave3_ws3_tsf_val()
        done = orchestrator.load_all_completed_runs()
        w3_rem = [t for t in w3_tasks if t["run_id"] not in done]
        if w3_rem:
            run_detached_group_with_recovery(
                state, args.session, args.gpus, "wave3_tsf_val", w3_rem,
                base_l4_start_k=5, base_l4_max_k=6, is_heavy_vram=True,
                workstream_tag="WS3_tsf", sync_checkpoints=False, chunk_size=30,
            )
            colab_ops.sync_results_from_remote(args.session, ["icml_colab/runs/wave3_tsf_val"], REPO_ROOT)
            tsf_sel = orchestrator.select_val_winners("tsf_", higher_is_better=False)
            print("[WS3-TSF] Locked all val winners (zero test leakage):", json.dumps({k: v["selected_params"] for k, v in tsf_sel.items()}, indent=2), flush=True)
            orchestrator.git_checkpoint_push("feat(icml-colab): complete WS3 90/90 time-series validation tuning (zero test leakage)")

        # 2. Run all backbone-grouped Wave 4 TSF groups (WS4 + WS7-TSF + WS8-TSF)
        groups = orchestrator.build_wave4_grouped_specs()
        for g in groups:
            allowed, led = cu_ledger.can_claim_new_work(estimated_cu=1.0, allow_elastic=False)
            if not allowed:
                print(f"[TSF-SCHED] Budget cap reached ({led['cumulative_spent_cu']} CU). Ending cleanly.", flush=True)
                state["status"] = "BUDGET_REACHED"
                break
            gname = g["group_name"]
            is_heavy = ("transformer" in gname) or ("a3_fp64" in gname)
            run_detached_group_with_recovery(
                state, args.session, args.gpus, "wave4_tsf_formal", g["tasks"],
                base_l4_start_k=g["l4_start_k"], base_l4_max_k=g["l4_max_k"],
                is_heavy_vram=is_heavy, workstream_tag=g["workstream_tag"],
                sync_checkpoints=g["sync_checkpoints"], chunk_size=g["chunk_size"],
            )
            orchestrator.git_checkpoint_push(f"feat(icml-colab): sync {gname} ({g['workstream_tag']})")

        # 3. Run WS4 TimeBridge PEMS04 (H12 & H48)
        if args.include_pems04 and state["status"] == "RUNNING":
            allowed, led = cu_ledger.can_claim_new_work(estimated_cu=2.0, allow_elastic=False)
            if allowed:
                pems_tasks = lm_scheduler.build_pems04_tasks()
                run_detached_group_with_recovery(
                    state, args.session, args.gpus, "wave4b_pems04", pems_tasks,
                    base_l4_start_k=4, base_l4_max_k=6, is_heavy_vram=True,
                    workstream_tag="WS4_PEMS04", sync_checkpoints=True, chunk_size=24,
                )
                orchestrator.git_checkpoint_push("feat(icml-colab): complete WS4 TimeBridge PEMS04 H12 & H48")

        if state["status"] == "RUNNING":
            state["status"] = "ALL_TSF_COMPLETE"
        write_state(state)

        if args.stop_when_done:
            colab_ops.stop_gpu_session(args.session)
            state["active_session"] = None
            write_state(state)
    except Exception as e:
        rc = 1
        state["status"] = "ERROR"
        state["last_error"] = f"{e}\n{traceback.format_exc()[-1500:]}"
        write_state(state)
        print(f"[TSF-FATAL] {state['last_error']}", flush=True)
    finally:
        EXITCODE_FILE.write_text(f"{rc}\n")
        print(f"[TSF-EXIT] rc={rc}", flush=True)
    sys.exit(rc)


if __name__ == "__main__":
    main()
