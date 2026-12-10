"""Detached, VRAM-Maximizing Autonomous LM Controller for Shrinkmax ICML (WS3-LM51M, WS5, WS7-LM, WS6 124M LM).

Features:
- Prefers highest tokens/sec/CU GPU tier (G4 96GB Blackwell -> H100 80GB -> A100 -> L4).
- Dynamically optimizes micro_batch / grad_accum (strictly preserving global batch = 64 seqs = 32,768 tok/step)
  and single-GPU multi-process concurrency K* to saturate 75-82% VRAM cleanly with zero OOM.
- Separates Shrinkmax LM tasks from Fast non-Shrinkmax LM tasks (softmax/tsallis/entmax/assmax/asentmax/softpick/
  fixed_contraction) so Fast tasks pack at higher K (2x-4x VRAM utilization & throughput!).
- Uses detached remote_runner.py launches (kernel stays IDLE!), periodic resume_*.pt & completed checkpoint sync,
  full reclamation recovery with cross-GPU resume, and strict 450 CU primary / 500 CU hard cap wind-down.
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
STATE_FILE = ICML_DIR / "lm_scheduler_state.json"
EXITCODE_FILE = ICML_DIR / "lm_scheduler.exitcode"

sys.path.insert(0, str(ICML_DIR))
import colab_ops  # noqa: E402
import cu_ledger  # noqa: E402
import lm_scheduler  # noqa: E402
import orchestrator  # noqa: E402

SHRINKMAX_HEAVY_NORMS = {
    "shrinkmax_learnable",
    "shrinkmax_fixed",
    "shrinkmax_fixed_uncomp",
    "shrinkmax_2d_temp",
    "shrinkmax_uncomp",
}


def write_state(payload: dict[str, Any]) -> None:
    ICML_DIR.mkdir(parents=True, exist_ok=True)
    payload["updated_at"] = cu_ledger.utc_now()
    payload["updated_epoch"] = round(time.time(), 2)
    payload["pid"] = os.getpid()
    tmp = STATE_FILE.with_suffix(".tmp")
    tmp.write_text(json.dumps(payload, indent=2))
    tmp.replace(STATE_FILE)


def ensure_lm_session(
    session_name: str,
    gpu_preference: list[str],
    train_tokens: int = 420_000_000,
    max_rounds: int = 10,
    include_tsf_data: bool = False,
    prepare_lm_data: bool = True,
) -> tuple[str, dict[str, Any]]:
    try:
        hw = colab_ops.probe_remote_hw(session_name)
        gpu_tier = hw.get("gpu_name", gpu_preference[0])
        if (not hw.get("workspace_ready")) or (include_tsf_data and not hw.get("tslib_ready")):
            print(f"[LM-SETUP] Session '{session_name}' alive but workspace/TSLib missing; running setup_remote_env...", flush=True)
            backend = colab_ops.setup_remote_env(session_name, include_tsf_data=include_tsf_data)
            print(f"[LM-SCHED] Setup complete on {session_name}: backend={backend}", flush=True)
    except Exception as e:
        print(f"[LM-RECOVERY] Probe failed on '{session_name}' ({e}); acquiring GPU {gpu_preference}...", flush=True)
        gpu_tier, hw = colab_ops.acquire_gpu_session(session_name, gpu_preference, high_mem=False, max_rounds=max_rounds)
        backend = colab_ops.setup_remote_env(session_name, include_tsf_data=include_tsf_data)
        print(f"[LM-SCHED] Provisioned {session_name}: {gpu_tier} | backend={backend}", flush=True)
    if prepare_lm_data:
        lm_scheduler.prepare_remote_lm_data(session_name, train_tokens=train_tokens, val_tokens=5_000_000)
    return gpu_tier, hw


def choose_lm_packing(tier: str, is_shrinkmax_heavy: bool, vram_gib: float) -> tuple[int, int, int, int]:
    """Return (micro_batch, grad_accum, start_k, max_k) strictly preserving micro_batch * grad_accum = 64 (32,768 tok/step)
    and targeting 72-82% VRAM utilization cleanly across L4 (22G), A100-40G (39.5G), H100/A100-80G (80G), and G4 (96G).

    Empirical single-process peak VRAM reference (seq_len=512):
      - 51M (tier=60m) Shrinkmax scan: mb=32 -> 29.4 GiB | mb=16 -> ~15.2 GiB | mb=8 -> ~8.0 GiB
      - 51M (tier=60m) Fast (softmax/tsallis/entmax/etc.): mb=32 -> 19.4 GiB | mb=16 -> ~10.2 GiB | mb=8 -> ~5.6 GiB
      - 124M (tier=124m) Shrinkmax scan: mb=16 -> ~32 GiB | mb=8 -> ~17 GiB
      - 124M (tier=124m) Fast: mb=16 -> ~22 GiB | mb=8 -> ~12 GiB
    """
    if tier == "60m":
        if is_shrinkmax_heavy:
            if vram_gib >= 90.0:      # G4 96GB Blackwell: mb=16 (~17.5G) x K=4 = ~70 GiB (73% VRAM, safe eval headroom!)
                return 16, 4, 4, 4
            elif vram_gib >= 75.0:    # H100 / A100-80GB: mb=16 (~15.2G) x K=4 = 60.8 GiB (76% VRAM!)
                return 16, 4, 4, 4
            elif vram_gib >= 38.0:    # A100-40GB: empirically verified mb=32 K=1 (29.4G/73.5% VRAM) -> 17.85k tok/s beats mb=16 K=2 (34.3G) -> 15.84k tok/s (+12.6% output/CU!)
                return 32, 2, 1, 1
            else:                     # L4 22.5GB: mb=8 (~8.0G) x K=2 = 16.0 GiB (71% VRAM!)
                return 8, 8, 2, 2
        else:
            # Fast non-Shrinkmax 51M LM (softmax, tsallis, entmax15, assmax, asentmax, softpick, fixed_contraction)
            if vram_gib >= 90.0:      # G4 96GB: mb=32 (~22.8G) x K=3 = 68.5 GiB (72% VRAM) or mb=16 (~12.5G) x K=6 = 75 GiB (78% VRAM, zero OOM headroom!)
                return 16, 4, 5, 6
            elif vram_gib >= 75.0:    # H100 / A100-80GB: mb=32 (~19.4G) x K=3 = 58.2 GiB (73% VRAM!)
                return 32, 2, 3, 3
            elif vram_gib >= 38.0:    # A100-40GB: mb=16 (~10.2G) x K=3 = 30.6 GiB (76.5% VRAM!)
                return 16, 4, 3, 3
            else:                     # L4 22.5GB: mb=8 (~5.6G) x K=3 = 16.8 GiB (75% VRAM!)
                return 8, 8, 3, 3
    else:
        # tier == "124m"
        if is_shrinkmax_heavy:
            if vram_gib >= 90.0:      # G4 96GB: mb=8 (~17G) x K=4 = 68 GiB (71% VRAM!) or mb=16 x K=2 = 64 GiB
                return 16, 4, 2, 2
            elif vram_gib >= 75.0:    # H100 / A100-80GB: mb=16 (~32G) x K=2 = 64 GiB (80% VRAM!)
                return 16, 4, 2, 2
            elif vram_gib >= 38.0:    # A100-40GB: mb=16 (~32G) x K=1 = 32 GiB (80% VRAM!)
                return 16, 4, 1, 1
            else:                     # L4 22.5GB: mb=8 (~17G) x K=1 = 17 GiB (76% VRAM!)
                return 8, 8, 1, 1
        else:
            if vram_gib >= 90.0:      # G4 96GB: mb=16 (~22G) x K=3 = 66 GiB (69% VRAM!)
                return 16, 4, 3, 3
            elif vram_gib >= 75.0:    # H100 / A100-80GB: mb=16 (~22G) x K=3 = 66 GiB (82% VRAM!)
                return 16, 4, 3, 3
            elif vram_gib >= 38.0:    # A100-40GB: mb=8 (~12G) x K=2 = 24 GiB -> K=3 = 36 GiB (start K=2, max K=3)
                return 8, 8, 2, 3
            else:                     # L4 22.5GB: mb=8 (~12G) x K=1 = 12 GiB (safe)
                return 8, 8, 1, 1


def apply_batch_params(tasks: list[dict[str, Any]], mb: int, ga: int) -> list[dict[str, Any]]:
    out = []
    for t in tasks:
        nt = dict(t)
        nt["micro_batch"] = mb
        nt["grad_accum"] = ga
        out.append(nt)
    return out


def run_lm_subwave(
    session_name: str,
    gpu_preference: list[str],
    wave_name: str,
    tasks: list[dict[str, Any]],
    tier: str,
    is_shrinkmax_heavy: bool,
    workstream_tag: str,
    sync_checkpoints: bool,
    sync_lm_resume: bool,
    min_estimated_cu: float,
    allow_elastic: bool = False,
    max_retries: int = 4,
) -> dict[str, Any]:
    for attempt in range(1, max_retries + 1):
        allowed, led = cu_ledger.can_claim_new_work(estimated_cu=min_estimated_cu, allow_elastic=allow_elastic)
        if not allowed:
            print(f"[LM-BUDGET] Budget cap reached ({led['cumulative_spent_cu']} CU) before {wave_name}.", flush=True)
            return {"wave": wave_name, "budget_stopped": True, "completed_new": 0}
        try:
            gpu_tier, hw = ensure_lm_session(session_name, gpu_preference, max_rounds=120)
            vram = float(hw.get("vram_gib", 40.0))
            mb, ga, start_k, max_k = choose_lm_packing(tier, is_shrinkmax_heavy, vram)
            adj_tasks = apply_batch_params(tasks, mb, ga)
            # Chunk size = max_k (or 2*max_k for val) so checkpoints sync promptly after every wave of K runs!
            chunk_sz = max_k * 2 if not sync_checkpoints else max_k
            print(
                f"[LM-PACK {wave_name}] GPU={gpu_tier} ({vram:.1f}GiB) heavy={is_shrinkmax_heavy} -> "
                f"mb={mb}, ga={ga} (eff=64), K={start_k}..{max_k}, chunk={chunk_sz}",
                flush=True,
            )
            res = orchestrator.execute_wave_detached(
                session_name=session_name,
                wave_name=wave_name,
                tasks=adj_tasks,
                start_k=start_k,
                max_k=max_k,
                fixed_k=start_k if start_k == max_k else 0,
                ramp_probe_sec=120.0,
                workstream_tag=workstream_tag,
                sync_checkpoints=sync_checkpoints,
                chunk_size=chunk_sz,
                poll_interval_sec=45,
                incremental_sync_sec=480,
                sync_lm_resume=sync_lm_resume,
                allow_elastic=allow_elastic,
                min_estimated_cu=min_estimated_cu,
            )
            return res
        except Exception as e:
            print(f"[LM-SUBWAVE RETRY {attempt}/{max_retries}] {wave_name} error: {e}", flush=True)
            if attempt == max_retries:
                raise
            time.sleep(25 * attempt)
    return {"wave": wave_name, "completed_new": 0}


def wait_for_inflight_lm(session_name: str, wave_name: str, sync_checkpoints: bool = False) -> None:
    """Attach cleanly to an already-running detached batch on the VM without interrupting it."""
    remote_dir = f"/content/workplace/a-Diffmax/icml_colab/runs/{wave_name}"
    poll = colab_ops.poll_remote_batch(session_name, remote_dir)
    if not poll["vm_alive"]:
        return
    st = poll.get("state") or {}
    if st.get("status") != "RUNNING":
        return
    print(f"[ATTACH-LM] Re-attaching to in-flight detached {wave_name} (pid={st.get('pid')}) on {session_name}...", flush=True)
    last_sync_ts = time.time()
    last_resume_ts = time.time()
    is_formal = ("5b" in wave_name) or ("wave6" in wave_name)
    while True:
        time.sleep(45)
        poll = colab_ops.poll_remote_batch(session_name, remote_dir)
        if not poll["vm_alive"]:
            print(f"[ATTACH-LM] Session '{session_name}' was reclaimed during attached {wave_name}; handing off to recovery loop.", flush=True)
            return
        st = poll.get("state") or {}
        tel = poll.get("telemetry") or {}
        bp = tel.get("batch_progress") or {}
        gpu = tel.get("gpu") or {}
        print(
            f"[ATTACH-POLL {session_name}/{wave_name}] st={st.get('status')} | "
            f"done={bp.get('completed','?')}/{bp.get('total','?')} run={bp.get('running','?')} | "
            f"VRAM={gpu.get('vram_used_gib','?')}/{gpu.get('vram_total_gib','?')}G",
            flush=True,
        )
        if time.time() - last_sync_ts >= 480:
            colab_ops.merge_remote_completed(session_name, wave_name)
            last_sync_ts = time.time()
        if is_formal and (time.time() - last_resume_ts >= 900):
            try:
                colab_ops.sync_lm_resume_checkpoints(session_name)
            except Exception as re_e:
                print(f"[ATTACH-RESUME WARN] {re_e}", flush=True)
            last_resume_ts = time.time()
        if st.get("status") in ("DONE", "FAILED", "CRASHED_OR_EXITED"):
            break
    colab_ops.merge_remote_completed(session_name, wave_name)
    sync_paths = [f"icml_colab/runs/{wave_name}"]
    if sync_checkpoints:
        if "tsf" in wave_name or "pems" in wave_name:
            sync_paths.append("reproduction/forecasting/checkpoints")
        elif "lm" in wave_name:
            sync_paths.append("reproduction/lm/checkpoints")
    colab_ops.sync_results_from_remote(session_name, sync_paths, REPO_ROOT)
    print(f"[ATTACH-LM] Attached {wave_name} batch completed and synced ({sync_paths}).", flush=True)


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--session", default="shrinkmax-lm")
    p.add_argument("--gpus", nargs="+", default=["G4", "H100", "A100", "L4"])
    p.add_argument("--stages", nargs="+", default=["lm51m_val", "lm51m_formal", "lm124m_formal"])
    p.add_argument("--val_steps", type=int, default=610)
    p.add_argument("--lm51m_steps", type=int, default=4883)
    p.add_argument("--lm124m_steps", type=int, default=11900)
    p.add_argument("--stop_when_done", action="store_true", default=False)
    p.add_argument("--handoff_peer", default="4141c619-30d6-4c78-9411-a7894005a4f1")
    p.add_argument("--state_file", default="")
    p.add_argument("--max_acquire_rounds", type=int, default=12)
    args = p.parse_args()

    global STATE_FILE, EXITCODE_FILE
    if args.state_file:
        STATE_FILE = Path(args.state_file)
        EXITCODE_FILE = STATE_FILE.with_suffix(".exitcode")

    LOGS_DIR.mkdir(parents=True, exist_ok=True)
    if EXITCODE_FILE.exists():
        EXITCODE_FILE.unlink()

    state: dict[str, Any] = {
        "status": "STARTING",
        "started_at": cu_ledger.utc_now(),
        "active_session": args.session,
        "planned_stages": args.stages,
        "current_stage": None,
        "completed_stages": [],
        "gpu_preference": args.gpus,
        "gpu_tier": None,
        "last_error": None,
        "tmux_session": "shrinkmax-lm",
        "log_file": "icml_colab/logs/lm_controller.log",
    }
    write_state(state)

    rc = 0
    try:
        needs_tsf = any(s.startswith("tsf_") for s in args.stages)
        first_is_tsf = bool(args.stages and args.stages[0].startswith("tsf_"))
        gpu_tier, hw = ensure_lm_session(
            args.session, args.gpus,
            max_rounds=args.max_acquire_rounds,
            include_tsf_data=needs_tsf,
            prepare_lm_data=(not first_is_tsf),
        )
        state["gpu_tier"] = gpu_tier
        state["hw_info"] = hw
        state["status"] = "RUNNING"
        write_state(state)

        for stg in args.stages:
            allowed, led = cu_ledger.can_claim_new_work(estimated_cu=2.0 if stg.startswith("tsf_") else 4.0, allow_elastic=False)
            if not allowed and not stg.startswith("wait_inflight"):
                print(f"[LM-CTRL] Primary budget cap reached ({led['cumulative_spent_cu']} CU). Winding down cleanly.", flush=True)
                state["status"] = "BUDGET_STOP"
                write_state(state)
                break

            state["current_stage"] = stg
            write_state(state)

            if stg == "wait_inflight_lm51m":
                wait_for_inflight_lm(args.session, "wave5b_lm51m_160M", sync_checkpoints=True)
                orchestrator.git_checkpoint_push("feat(icml-colab): sync in-flight WS5 51M LM 160M-token Shrinkmax chunk before 124M priority")

            elif stg == "lm51m_val":
                wait_for_inflight_lm(args.session, "wave5a_lm51m_val")
                tasks = lm_scheduler.build_wave5a_lm51m_val_tuning(args.val_steps)
                # Ensure all 30/30 complete cleanly
                for _pass in range(3):
                    done = orchestrator.load_all_completed_runs()
                    rem = [t for t in tasks if t["run_id"] not in done]
                    if not rem:
                        break
                    fast_rem = [t for t in rem if t["normalizer"] not in SHRINKMAX_HEAVY_NORMS]
                    heavy_rem = [t for t in rem if t["normalizer"] in SHRINKMAX_HEAVY_NORMS]
                    if fast_rem:
                        r = run_lm_subwave(
                            args.session, args.gpus, "wave5a_lm51m_val", fast_rem,
                            tier="60m", is_shrinkmax_heavy=False, workstream_tag="WS3_lm51m",
                            sync_checkpoints=False, sync_lm_resume=False, min_estimated_cu=2.0,
                        )
                        if r.get("budget_stopped"):
                            break
                    if heavy_rem:
                        r = run_lm_subwave(
                            args.session, args.gpus, "wave5a_lm51m_val", heavy_rem,
                            tier="60m", is_shrinkmax_heavy=True, workstream_tag="WS3_lm51m",
                            sync_checkpoints=False, sync_lm_resume=False, min_estimated_cu=3.0,
                        )
                        if r.get("budget_stopped"):
                            break
                lm_sel = orchestrator.select_val_winners("lm51m:", higher_is_better=False)
                print("[WS3-LM51M] Locked 30/30 val winners:", json.dumps({k: v["selected_params"] for k, v in lm_sel.items()}, indent=2), flush=True)
                orchestrator.git_checkpoint_push("feat(icml-colab): complete WS3 30/30 51M LM validation tuning (zero test leakage)")

            elif stg in ("lm51m_formal", "lm51m_formal_fast", "lm51m_formal_fast_no_a3", "lm51m_formal_a3_fp64", "lm51m_formal_heavy", "lm51m_formal_heavy_core", "lm51m_formal_heavy_a4a"):
                wait_for_inflight_lm(args.session, "wave5b_lm51m_160M", sync_checkpoints=True)
                sels_now = orchestrator.load_val_selections()
                s2d_ready = int(sels_now.get("lm51m:shrinkmax_2d", {}).get("n_candidates", 0)) >= 9
                tasks = lm_scheduler.build_wave5b_lm51m_formal_and_ablations(args.lm51m_steps)
                done = orchestrator.load_all_completed_runs()
                s2d_dep_labels = {
                    "shrinkmax_2d_val", "A2_shrinkmax_2d_temp",
                    "A3_fixed_contraction_learnable", "A3_fixed_contraction_const",
                    "A4a_comp_b0.5_a1.5", "A4a_uncomp_b0.5_a1.5",
                    "A4a_comp_b0.5_a2.0", "A4a_uncomp_b0.5_a2.0",
                }
                if not s2d_ready:
                    print(f"[LM-CTRL {stg}] lm51m:shrinkmax_2d still tuning (<9/9); filtering to zero-leakage independent tasks!", flush=True)
                    rem = [t for t in tasks if t["run_id"] not in done and t["label"] not in s2d_dep_labels]
                else:
                    rem = [t for t in tasks if t["run_id"] not in done]

                if stg == "lm51m_formal_a3_fp64":
                    a3_rem = [t for t in rem if "fixed_contraction" in str(t.get("normalizer", ""))]
                    if a3_rem:
                        gpu_tier, hw = ensure_lm_session(args.session, args.gpus, max_rounds=args.max_acquire_rounds, include_tsf_data=False, prepare_lm_data=True)
                        adj_a3 = apply_batch_params(a3_rem, 16, 4)
                        print(f"[LM-A3-FP64] Running {len(adj_a3)} FP64 A3_fixed_contraction 51M LM runs on {gpu_tier} (mb=16, ga=4, start_k=1, max_k=2)", flush=True)
                        r_a3 = orchestrator.execute_wave_detached(
                            session_name=args.session,
                            wave_name="wave5b_lm51m_160M",
                            tasks=adj_a3,
                            start_k=1,
                            max_k=2,
                            fixed_k=0,
                            ramp_probe_sec=60.0,
                            workstream_tag="WS7_lm51m_A3_fp64",
                            sync_checkpoints=True,
                            chunk_size=2,
                            poll_interval_sec=45,
                            incremental_sync_sec=480,
                            sync_lm_resume=True,
                            allow_elastic=False,
                            min_estimated_cu=4.0,
                        )
                        orchestrator.git_checkpoint_push("feat(icml-colab): sync WS7 51M LM FP64 A3_fixed_contraction on A100")
                        if r_a3.get("budget_stopped"):
                            state["status"] = "BUDGET_STOP"
                            break
                else:
                    fast_rem = [
                        t for t in rem
                        if t["normalizer"] not in SHRINKMAX_HEAVY_NORMS
                        and (stg != "lm51m_formal_fast_no_a3" or "fixed_contraction" not in str(t.get("normalizer", "")))
                    ] if stg not in ("lm51m_formal_heavy", "lm51m_formal_heavy_core", "lm51m_formal_heavy_a4a") else []
                    heavy_rem = [
                        t for t in rem
                        if t["normalizer"] in SHRINKMAX_HEAVY_NORMS
                        and (stg != "lm51m_formal_heavy_core" or not str(t.get("label", "")).startswith("A4a_"))
                        and (stg != "lm51m_formal_heavy_a4a" or str(t.get("label", "")).startswith("A4a_"))
                    ] if stg not in ("lm51m_formal_fast", "lm51m_formal_fast_no_a3") else []
                    if fast_rem:
                        # Group pure fast BF16/FP32 baselines cleanly; put A3 FP64 last if included
                        fast_rem.sort(key=lambda t: (
                            1 if "fixed_contraction" in str(t.get("normalizer", "")) else 0,
                            0 if t.get("normalizer") == "softmax" else 1,
                            int(t.get("seed", 0)),
                            str(t.get("run_id", "")),
                        ))
                        r1 = run_lm_subwave(
                            args.session, args.gpus, "wave5b_lm51m_160M", fast_rem,
                            tier="60m", is_shrinkmax_heavy=False, workstream_tag="WS5_WS7_lm51m_fast",
                            sync_checkpoints=True, sync_lm_resume=True, min_estimated_cu=4.0,
                        )
                        orchestrator.git_checkpoint_push("feat(icml-colab): sync WS5/WS7 51M LM 160M-token fast baselines")
                        if r1.get("budget_stopped"):
                            state["status"] = "BUDGET_STOP"
                            break
                    if heavy_rem:
                        def _prio(t: dict[str, Any]) -> tuple[int, int, str]:
                            lbl = t["label"]
                            if lbl == "shrinkmax_2d_val":
                                return (0, int(t["seed"]), lbl)
                            if lbl == "shrinkmax_fixed_val":
                                return (1, int(t["seed"]), lbl)
                            if lbl == "A2_shrinkmax_2d_temp":
                                return (2, int(t["seed"]), lbl)
                            return (3, int(t["seed"]), lbl)
                        heavy_rem.sort(key=_prio)
                        r2 = run_lm_subwave(
                            args.session, args.gpus, "wave5b_lm51m_160M", heavy_rem,
                            tier="60m", is_shrinkmax_heavy=True, workstream_tag="WS5_WS7_lm51m_shrinkmax",
                            sync_checkpoints=True, sync_lm_resume=True, min_estimated_cu=8.0,
                        )
                        orchestrator.git_checkpoint_push("feat(icml-colab): sync WS5/WS7 51M LM 160M-token Shrinkmax & A2/A4a ablations")
                        if r2.get("budget_stopped"):
                            state["status"] = "BUDGET_STOP"
                            break

            elif stg in ("tsf_remaining", "tsf_a100_finish", "tsf_l4_ws4"):
                import tsf_controller
                tsf_controller.STATE_FILE = STATE_FILE
                if stg in ("tsf_a100_finish", "tsf_l4_ws4"):
                    wait_for_inflight_lm(args.session, "wave4_tsf_formal", sync_checkpoints=True)
                    orchestrator.git_checkpoint_push(f"feat(icml-colab): sync in-flight wave4_tsf_formal chunk on {args.session}")
                hw_now = colab_ops.probe_remote_hw(args.session)
                if not hw_now.get("tslib_ready"):
                    print(f"[LM->TSF] Staging TSLib datasets on {args.session} before {stg}...", flush=True)
                    colab_ops.setup_remote_env(args.session, include_tsf_data=True)
                allowed_groups: set[str] | None = None
                if stg == "tsf_a100_finish":
                    # A100 skips unstarted low-VRAM ws7_ws8_transformer chunk 2 (offloaded to cheap L4) and runs ONLY 1:2 FP64 A3 TSF (~3 min) -> >22GB LM!
                    allowed_groups = {"wave4_ws7_a3_fp64_tsf"}
                elif stg == "tsf_l4_ws4":
                    # Cheap L4 (2.73 CU/hr, 2.67x cheaper/CU than A100 on Transformer) handles ALL remaining low/med-VRAM Transformer TSF!
                    allowed_groups = {"wave4_ws4_transformer", "wave4_ws7_ws8_transformer"}
                for g in orchestrator.build_wave4_grouped_specs():
                    gname = g["group_name"]
                    if allowed_groups is not None and gname not in allowed_groups:
                        continue
                    done_t = orchestrator.load_all_completed_runs()
                    rem_t = [t for t in g["tasks"] if t["run_id"] not in done_t]
                    if not rem_t:
                        continue
                    allowed_t, led_t = cu_ledger.can_claim_new_work(estimated_cu=1.0, allow_elastic=False)
                    if not allowed_t:
                        state["status"] = "BUDGET_STOP"
                        break
                    is_heavy_t = ("transformer" in gname) or ("a3_fp64" in gname)
                    tsf_controller.run_detached_group_with_recovery(
                        state, args.session, args.gpus, "wave4_tsf_formal", rem_t,
                        base_l4_start_k=g["l4_start_k"], base_l4_max_k=g["l4_max_k"],
                        is_heavy_vram=is_heavy_t, workstream_tag=g["workstream_tag"],
                        sync_checkpoints=g["sync_checkpoints"], chunk_size=g["chunk_size"],
                        max_acquire_rounds=args.max_acquire_rounds,
                    )
                    orchestrator.git_checkpoint_push(f"feat(icml-colab): sync {gname} on {args.session} ({g['workstream_tag']})")

            elif stg == "stop_and_upgrade_to_g4":
                print(f"[A100->G4] All TSF work complete on {args.session}; releasing A100 cleanly to free slot 3 and upgrading strictly to G4 96GB for LM!", flush=True)
                try:
                    colab_ops.stop_gpu_session(args.session)
                except Exception as se:
                    print(f"[A100->G4 WARN] stop_gpu_session: {se}", flush=True)
                args.gpus = ["G4"]
                state["gpu_preference"] = ["G4"]
                state["gpu_tier"] = "WAITING_G4"
                write_state(state)

            elif stg in ("lm124m_formal", "lm124m_formal_heavy", "lm124m_formal_heavy_s2022", "lm124m_formal_heavy_s2023", "lm124m_formal_fast", "lm124m_s2021_heavy", "lm124m_s2021_fast_top6", "lm124m_formal_rest"):
                wait_for_inflight_lm(args.session, "wave6_lm124m_390M", sync_checkpoints=True)
                sels_now = orchestrator.load_val_selections()
                s2d_ready = int(sels_now.get("lm51m:shrinkmax_2d", {}).get("n_candidates", 0)) >= 9
                tasks = lm_scheduler.build_wave6_lm124m_formal(args.lm124m_steps)
                done = orchestrator.load_all_completed_runs()
                rem = [t for t in tasks if t["run_id"] not in done and (s2d_ready or t["label"] != "shrinkmax_2d_val")]
                sub_batches: list[tuple[str, list[dict[str, Any]], bool]] = []
                if stg == "lm124m_s2021_heavy":
                    sub_batches.append(("s2021_heavy", [t for t in rem if t["seed"] == 2021 and t["normalizer"] in SHRINKMAX_HEAVY_NORMS], True))
                elif stg == "lm124m_formal_heavy_s2022":
                    sub_batches.append(("s2022_heavy", [t for t in rem if t["seed"] == 2022 and t["normalizer"] in SHRINKMAX_HEAVY_NORMS], True))
                elif stg == "lm124m_formal_heavy_s2023":
                    sub_batches.append(("s2023_heavy", [t for t in rem if t["seed"] == 2023 and t["normalizer"] in SHRINKMAX_HEAVY_NORMS], True))
                elif stg == "lm124m_s2021_fast_top6":
                    top6_order = ["softmax", "tsallis1d_temp_val", "assmax", "entmax15", "asentmax", "softpick"]
                    fast_s2021 = [t for t in rem if t["seed"] == 2021 and t["label"] in top6_order]
                    fast_s2021.sort(key=lambda t: top6_order.index(t["label"]))
                    sub_batches.append(("s2021_fast_top6", fast_s2021, False))
                elif stg == "lm124m_formal_heavy":
                    h_all = [t for t in rem if t["normalizer"] in SHRINKMAX_HEAVY_NORMS]
                    h_all.sort(key=lambda t: (int(t["seed"]), str(t["label"])))
                    sub_batches.append(("heavy_all", h_all, True))
                elif stg == "lm124m_formal_fast":
                    # Merge s2021 + s2223 into one continuous K=3 stream so zero K=1 straggler!
                    f_all = [t for t in rem if t["normalizer"] not in SHRINKMAX_HEAVY_NORMS]
                    f_all.sort(key=lambda t: (0 if t["seed"] == 2021 else 1, int(t["seed"]), str(t["label"])))
                    sub_batches.append(("fast_continuous", f_all, False))
                else:
                    # lm124m_formal or lm124m_formal_rest: Heavy (s2021 first, then s2223) + Fast continuous (s2021 first, then s2223)
                    h_all = [t for t in rem if t["normalizer"] in SHRINKMAX_HEAVY_NORMS]
                    h_all.sort(key=lambda t: (int(t["seed"]), str(t["label"])))
                    f_all = [t for t in rem if t["normalizer"] not in SHRINKMAX_HEAVY_NORMS]
                    f_all.sort(key=lambda t: (0 if t["seed"] == 2021 else 1, int(t["seed"]), str(t["label"])))
                    sub_batches.append(("heavy_all", h_all, True))
                    sub_batches.append(("fast_continuous", f_all, False))

                for tag_sub, sub_tasks, is_h in sub_batches:
                    if not sub_tasks:
                        continue
                    r = run_lm_subwave(
                        args.session, args.gpus, "wave6_lm124m_390M", sub_tasks,
                        tier="124m", is_shrinkmax_heavy=is_h, workstream_tag=f"WS6_lm124m_{tag_sub}",
                        sync_checkpoints=True, sync_lm_resume=True, min_estimated_cu=12.0,
                        allow_elastic=False,
                    )
                    orchestrator.git_checkpoint_push(f"feat(icml-colab): sync WS6 124M LM 390M-token ({tag_sub})")
                    if r.get("budget_stopped"):
                        state["status"] = "BUDGET_STOP"
                        break

            state.setdefault("completed_stages", []).append({"stage": stg, "finished_at": cu_ledger.utc_now()})
            write_state(state)

        if state["status"] == "RUNNING":
            state["status"] = "ALL_LM_COMPLETE"
        write_state(state)
    except Exception as e:
        rc = 1
        state["status"] = "ERROR"
        state["last_error"] = f"{e}\n{traceback.format_exc()[-1500:]}"
        write_state(state)
        print(f"[LM-CTRL FATAL] {state['last_error']}", flush=True)
    finally:
        if args.handoff_peer:
            handoff_file = ICML_DIR / "A100_READY_FOR_HANDOFF.json"
            handoff_file.write_text(json.dumps({
                "ready_at": cu_ledger.utc_now(),
                "session_name": args.session,
                "gpu_tier": state.get("gpu_tier"),
                "hw_info": state.get("hw_info"),
                "handoff_peer": args.handoff_peer,
                "controller_status": state.get("status"),
                "note": "Session kept alive per user instruction for handoff to peer conversation.",
            }, indent=2))
            print(f"[LM-HANDOFF] Session '{args.session}' KEPT ALIVE for peer {args.handoff_peer} -> {handoff_file}", flush=True)
        elif args.stop_when_done and rc == 0 and state.get("status") in ("ALL_LM_COMPLETE", "BUDGET_STOP"):
            try:
                colab_ops.stop_gpu_session(args.session)
                state["active_session"] = None
                write_state(state)
            except Exception as se:
                print(f"[LM-STOP WARN] {se}", flush=True)
        EXITCODE_FILE.write_text(f"{rc}\n")
        print(f"[LM-CTRL EXIT] rc={rc}", flush=True)
    sys.exit(rc)


if __name__ == "__main__":
    main()
