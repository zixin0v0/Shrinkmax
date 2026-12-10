"""Autonomous Non-Blocking Background Scheduler for Shrinkmax ICML Colab Training.

Designed to run inside an independent tmux session (`shrinkmax-train`) so neither SSH disconnect
nor Pi exit interrupts training. Persists full state, logs, exit code, checkpoints, and GitHub sync.
"""
from __future__ import annotations

import argparse
import json
import os
import subprocess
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
import orchestrator  # noqa: E402


def write_state(payload: dict[str, Any]) -> None:
    ICML_DIR.mkdir(parents=True, exist_ok=True)
    payload["updated_at"] = cu_ledger.utc_now()
    payload["updated_epoch"] = round(time.time(), 2)
    payload["pid"] = os.getpid()
    tmp = STATE_FILE.with_suffix(".tmp")
    tmp.write_text(json.dumps(payload, indent=2))
    tmp.replace(STATE_FILE)


def ensure_session_alive(session_name: str, gpu_preference: list[str]) -> tuple[str, dict[str, Any]]:
    """Verify active Colab session health; re-acquire & re-stage seamlessly if pruned."""
    try:
        hw = colab_ops.probe_remote_hw(session_name)
        return hw.get("gpu_name", gpu_preference[0]), hw
    except Exception as e:
        print(f"[RECOVERY] Session '{session_name}' probe failed ({e}); re-acquiring GPU {gpu_preference}...", flush=True)
        gpu_tier, hw = colab_ops.acquire_gpu_session(session_name, gpu_preference, high_mem=True)
        backend = colab_ops.setup_remote_env(session_name, include_tsf_data=True)
        colab_ops.save_phase1_status(session_name, gpu_tier, hw, backend)
        return gpu_tier, hw


def run_wave_with_recovery(
    state: dict[str, Any],
    session_name: str,
    gpu_preference: list[str],
    wave_name: str,
    tasks: list[dict[str, Any]],
    start_k: int,
    max_k: int,
    fixed_k: int,
    ramp_probe_sec: float,
    workstream_tag: str,
    sync_checkpoints: bool,
    chunk_size: int,
    max_retries: int = 3,
) -> dict[str, Any]:
    """Run a wave with automatic Colab preemption recovery and state tracking."""
    state["current_wave"] = wave_name
    state["active_session"] = session_name
    state["status"] = "RUNNING"
    write_state(state)

    last_err = ""
    for attempt in range(1, max_retries + 1):
        allowed, led = cu_ledger.can_claim_new_work(estimated_cu=1.0, allow_elastic=False)
        if not allowed:
            print(f"[BUDGET] Primary budget cap reached ({led['cumulative_spent_cu']} CU). Stopping gracefully.", flush=True)
            state["status"] = "BUDGET_STOP"
            write_state(state)
            return {"wave": wave_name, "stopped_for_budget": True}
        try:
            ensure_session_alive(session_name, gpu_preference)
            res = orchestrator.execute_wave_on_colab(
                session_name=session_name,
                wave_name=wave_name,
                tasks=tasks,
                start_k=start_k,
                max_k=max_k,
                fixed_k=fixed_k,
                ramp_probe_sec=ramp_probe_sec,
                workstream_tag=workstream_tag,
                sync_checkpoints=sync_checkpoints,
                chunk_size=chunk_size,
            )
            state.setdefault("completed_waves", []).append({
                "wave": wave_name,
                "finished_at": cu_ledger.utc_now(),
                "result": res,
            })
            write_state(state)
            return res
        except Exception as e:
            last_err = f"{e}\n{traceback.format_exc()[-1000:]}"
            print(f"[WAVE RETRY {attempt}/{max_retries}] {wave_name} hit error: {e}", flush=True)
            state["last_error"] = str(e)
            write_state(state)
            time.sleep(15 * attempt)

    raise RuntimeError(f"Wave {wave_name} failed after {max_retries} recovery attempts:\n{last_err}")


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--session", default="shrinkmax-alg")
    p.add_argument("--waves", nargs="+", default=["wave2_alg_formal", "wave3_tsf_val", "wave4_tsf_formal"])
    p.add_argument("--gpus", nargs="+", default=["L4", "A100", "G4", "H100", "T4"])
    p.add_argument("--stop_when_done", action="store_true")
    args = p.parse_args()

    LOGS_DIR.mkdir(parents=True, exist_ok=True)
    if EXITCODE_FILE.exists():
        EXITCODE_FILE.unlink()

    state: dict[str, Any] = {
        "status": "STARTING",
        "started_at": cu_ledger.utc_now(),
        "active_session": args.session,
        "planned_waves": args.waves,
        "current_wave": None,
        "completed_waves": [],
        "gpu_preference": args.gpus,
        "last_error": None,
        "log_file": str((LOGS_DIR / "daemon_scheduler.log").relative_to(REPO_ROOT)),
        "tmux_session": "shrinkmax-train",
    }
    write_state(state)

    rc = 0
    try:
        for wname in args.waves:
            allowed, led = cu_ledger.can_claim_new_work(estimated_cu=1.0, allow_elastic=False)
            if not allowed:
                print(f"[SCHEDULER] Budget threshold reached ({led['cumulative_spent_cu']} CU). Ending cleanly.", flush=True)
                state["status"] = "BUDGET_REACHED"
                break

            if wname == "wave2_alg_formal":
                tasks = orchestrator.build_wave2_alg_formal_and_ablations()
                # Direct high concurrency (K=10 start, widen up to 16) with continuous single-queue fill
                run_wave_with_recovery(
                    state, args.session, args.gpus, wname, tasks,
                    start_k=10, max_k=16, fixed_k=0, ramp_probe_sec=45.0,
                    workstream_tag="WS1_WS2_WS7_WS8_alg",
                    sync_checkpoints=True, chunk_size=130,
                )
                orchestrator.git_checkpoint_push(
                    "feat(icml-colab): complete Wave 2 (WS1 Counting 12k, WS2 Trigger 3-seed, WS7/WS8 alg ablations)"
                )

            elif wname == "wave3_tsf_val":
                tasks = orchestrator.build_wave3_ws3_tsf_val()
                for _pass in range(3):
                    rem = [t for t in tasks if t["run_id"] not in orchestrator.load_all_completed_runs()]
                    if not rem:
                        break
                    run_wave_with_recovery(
                        state, args.session, args.gpus, wname, rem,
                        start_k=5, max_k=10, fixed_k=0, ramp_probe_sec=60.0,
                        workstream_tag="WS3_tsf",
                        sync_checkpoints=False, chunk_size=90,
                    )
                tsf_sel = orchestrator.select_val_winners("tsf_", higher_is_better=False)
                print("[WS3-TSF] Val winners locked (zero test leakage):", json.dumps({k: v["selected_params"] for k, v in tsf_sel.items()}, indent=2), flush=True)
                orchestrator.git_checkpoint_push(
                    "feat(icml-colab): complete Wave 3 (WS3 time-series validation tuning, zero test leakage)"
                )

            elif wname == "wave4_tsf_formal":
                tasks = orchestrator.build_wave4_tsf_formal_and_ablations()
                run_wave_with_recovery(
                    state, args.session, args.gpus, wname, tasks,
                    start_k=6, max_k=12, fixed_k=0, ramp_probe_sec=60.0,
                    workstream_tag="WS4_WS7_WS8_tsf",
                    sync_checkpoints=True, chunk_size=120,
                )
                orchestrator.git_checkpoint_push(
                    "feat(icml-colab): complete Wave 4 (WS4 core 3-seed TSF + WS7/WS8 ETTh2 H336 ablations)"
                )

            else:
                raise ValueError(f"Unsupported wave in daemon_scheduler: {wname!r}")

        if state["status"] == "RUNNING":
            state["status"] = "STAGE_COMPLETE_READY_FOR_LM"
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
        print(f"[SCHEDULER FATAL] {state['last_error']}", flush=True)
    finally:
        EXITCODE_FILE.write_text(f"{rc}\n")
        print(f"[SCHEDULER EXIT] rc={rc}", flush=True)
    sys.exit(rc)


if __name__ == "__main__":
    main()
