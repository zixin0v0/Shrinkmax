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


def _peer_is_running_stage(stage_name: str) -> bool:
    """Return True if another ACTIVE controller (with a genuinely ACTIVE session in cu_ledger) is already executing stage_name."""
    try:
        active_sessions = {
            s.get("session_name")
            for s in (cu_ledger.load_ledger().get("sessions") or [])
            if s.get("status") == "ACTIVE"
        }
    except Exception:
        active_sessions = set()
    for _sf in (ICML_DIR / "lm_scheduler_state.json", ICML_DIR / "lm_hi_scheduler_state.json", ICML_DIR / "scheduler_state.json"):
        if _sf.resolve() == STATE_FILE.resolve() or not _sf.exists():
            continue
        try:
            _ps = json.loads(_sf.read_text())
            _sess = _ps.get("active_session")
            if (
                _ps.get("status") == "RUNNING"
                and _ps.get("current_stage") == stage_name
                and str(_ps.get("gpu_tier", "")) not in ("", "None", "WAITING_G4", "WAITING_A100")
                and (_sess in active_sessions)
            ):
                return True
        except Exception:
            pass
    return False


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
            if vram_gib >= 90.0:      # G4 96GB: mb=16 (~11.8G/proc) x K=6..7 = 71-83 GiB (74-86% VRAM saturation!)
                return 16, 4, 6, 7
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
    is_formal = "wave6" in wave_name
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
        needs_tsf = any(s.startswith(("tsf_", "p0_2_")) for s in args.stages)
        first_is_tsf = bool(args.stages and args.stages[0].startswith(("tsf_", "p0_1_", "p0_2_")))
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
            allowed, led = cu_ledger.can_claim_new_work(
                estimated_cu=1.0 if stg.startswith(("tsf_", "p0_1", "p0_2", "eval_")) else 4.0,
                allow_elastic=True,
            )
            if not allowed and not stg.startswith("wait_inflight"):
                print(f"[LM-CTRL] Reserve-gated budget cap reached ({led['cumulative_spent_cu']} CU / 485 CU active ceiling). Winding down cleanly.", flush=True)
                state["status"] = "BUDGET_STOP"
                write_state(state)
                break

            state["current_stage"] = stg
            write_state(state)

            if stg == "wait_inflight_lm51m":
                wait_for_inflight_lm(args.session, "wave5b_lm51m_160M", sync_checkpoints=True)
                orchestrator.git_checkpoint_push("feat(icml-colab): sync in-flight WS5 51M LM 160M-token Shrinkmax chunk before 124M priority")

            elif stg == "wait_inflight_lm124m":
                wait_for_inflight_lm(args.session, "wave6_lm124m_390M", sync_checkpoints=True)
                orchestrator.git_checkpoint_push("feat(icml-colab): sync completed WS6 124M Shrinkmax 2D s2021 (Wave 6A core #1)")

            elif stg == "p0_1_ws8_counting_unified":
                # P0-1: Protocol-unified 6-point WS8 Counting 12k bandwidth sweep under fixed WS3 init (0.5, 1.5) (<0.8 CU on L4)
                wait_for_inflight_lm(args.session, "wave4_tsf_formal", sync_checkpoints=True)
                tasks_u = orchestrator.build_p0_1_ws8_counting_unified()
                done_u = orchestrator.load_all_completed_runs()
                rem_u = [t for t in tasks_u if t["run_id"] not in done_u]
                if rem_u:
                    orchestrator.execute_wave_detached(
                        session_name=args.session,
                        wave_name="wave2_alg_formal",
                        tasks=rem_u,
                        start_k=8,
                        max_k=10,
                        fixed_k=0,
                        ramp_probe_sec=45.0,
                        workstream_tag="WS8_counting_unified_h",
                        sync_checkpoints=True,
                        chunk_size=15,
                        poll_interval_sec=30,
                        incremental_sync_sec=180,
                        sync_lm_resume=False,
                        allow_elastic=True,
                        min_estimated_cu=1.0,
                    )
                    orchestrator.git_checkpoint_push("feat(icml-colab): P0-1 unified WS8 Counting 12k bandwidth curve under init=(0.5, 1.5)")

            elif stg == "p0_2_ws4_etth2_core":
                import tsf_controller
                tsf_controller.STATE_FILE = STATE_FILE
                wait_for_inflight_lm(args.session, "wave4_tsf_formal", sync_checkpoints=True)
                hw_now = colab_ops.probe_remote_hw(args.session)
                if not hw_now.get("tslib_ready"):
                    colab_ops.setup_remote_env(args.session, include_tsf_data=True)
                rem_e2 = [t for t in orchestrator.build_p0_2_ws4_etth2_core() if t["run_id"] not in orchestrator.load_all_completed_runs()]
                if rem_e2:
                    tsf_controller.run_detached_group_with_recovery(
                        state, args.session, args.gpus, "wave4_tsf_formal", rem_e2,
                        base_l4_start_k=6, base_l4_max_k=8,
                        is_heavy_vram=True, workstream_tag="P0_2_WS4_Transformer_ETTh2_Core",
                        sync_checkpoints=True, chunk_size=35,
                        max_acquire_rounds=args.max_acquire_rounds,
                    )
                    orchestrator.git_checkpoint_push("feat(icml-colab): P0-2 close WS4 Vanilla Transformer ETTh2 H=192/336/720 core 3-seed matrix")

            elif stg == "p0_3_ws5_fast_3seed":
                if _peer_is_running_stage(stg):
                    print(f"[STAGE GUARD] Peer active GPU already executing {stg}; skipping on {args.session}.", flush=True)
                    state.setdefault("completed_stages", []).append({"stage": stg, "finished_at": cu_ledger.utc_now(), "note": "delegated_to_peer"})
                    write_state(state)
                    continue
                # P0-3: Close ALL 11 remaining non-Shrinkmax 51M baselines in ONE high-VRAM continuous stream on G4 (K=6..7, 74-86% VRAM, ~17 CU):
                #   Softmax/Tsallis+Temp/AS-Smax/Entmax15 (s2022 & s2023) + A1_tsallis1d (s2021) + AS-Entmax/Softpick (s2021)
                wait_for_inflight_lm(args.session, "wave5b_lm51m_160M", sync_checkpoints=True)
                all_5 = {t["run_id"]: t for t in lm_scheduler.build_wave5b_lm51m_formal_and_ablations(args.lm51m_steps)}
                ordered_ids = [
                    "ws5_lm51m_160M_softmax_s2022", "ws5_lm51m_160M_softmax_s2023",
                    "ws5_lm51m_160M_tsallis1d_temp_val_s2022", "ws5_lm51m_160M_tsallis1d_temp_val_s2023",
                    "ws5_lm51m_160M_assmax_s2022", "ws5_lm51m_160M_assmax_s2023",
                    "ws5_lm51m_160M_entmax15_s2022", "ws5_lm51m_160M_entmax15_s2023",
                    "ws7_lm51m_160M_A1_tsallis1d_s2021",
                    "ws5_lm51m_160M_asentmax_s2021",
                    "ws5_lm51m_160M_softpick_s2021",
                ]
                done_5 = orchestrator.load_all_completed_runs()
                tasks_5 = [all_5[rid] for rid in ordered_ids if rid in all_5 and rid not in done_5]
                if tasks_5:
                    est_cu = max(6.0, 1.7 * len(tasks_5))
                    ok_adm, adm_info = cu_ledger.can_admit_group(est_cu, exclude_session=args.session, margin=1.10)
                    print(f"[P0-3 ADMISSION] all_non_shrinkmax_51m: pending={len(tasks_5)} est={est_cu:.1f} CU spendable={adm_info['spendable_after_reserve_cu']:.1f} CU -> ok={ok_adm}", flush=True)
                    if ok_adm:
                        gpu_tier, hw = ensure_lm_session(args.session, args.gpus, max_rounds=120, include_tsf_data=False, prepare_lm_data=True)
                        state["gpu_tier"] = gpu_tier
                        state["hw_info"] = hw
                        write_state(state)
                        colab_ops.setup_remote_env(args.session, include_tsf_data=False)
                        vram = float(hw.get("vram_gib", 95.0))
                        mb_5, ga_5, sk_5, mk_5 = choose_lm_packing("60m", False, vram)
                        adj_5 = apply_batch_params(tasks_5, mb_5, ga_5)
                        print(f"[P0-3 PACK] GPU={gpu_tier} ({vram:.1f}GiB) -> mb={mb_5}, ga={ga_5}, K={sk_5}..{mk_5}, chunk={sk_5} (fast sync)", flush=True)
                        r_p03 = orchestrator.execute_wave_detached(
                            session_name=args.session,
                            wave_name="wave5b_lm51m_160M",
                            tasks=adj_5,
                            start_k=sk_5, max_k=mk_5, fixed_k=0,
                            ramp_probe_sec=90.0,
                            workstream_tag="P0_3_WS5_51M_non_shrinkmax_all",
                            sync_checkpoints=True, chunk_size=sk_5,
                            poll_interval_sec=45, incremental_sync_sec=300,
                            sync_lm_resume=False, allow_elastic=True, min_estimated_cu=4.0,
                        )
                        orchestrator.git_checkpoint_push("feat(icml-colab): P0-3 complete ALL non-Shrinkmax WS5 51M 3-seed baselines & A1 ablation")
                        if r_p03.get("budget_stopped"):
                            state["status"] = "BUDGET_STOP"
                            break

            elif stg == "p0_3_ws7_51m_a3_only":
                if _peer_is_running_stage(stg):
                    print(f"[STAGE GUARD] Peer active GPU already executing {stg}; skipping on {args.session}.", flush=True)
                    state.setdefault("completed_stages", []).append({"stage": stg, "finished_at": cu_ledger.utc_now(), "note": "delegated_to_peer"})
                    write_state(state)
                    continue
                # Non-Shrinkmax WS7 51M A3_fixed_contraction FP64 ablations (2 runs at mb=8, ga=8, K=2 on G4 -> zero OOM, ~10 CU)
                wait_for_inflight_lm(args.session, "wave5b_lm51m_160M", sync_checkpoints=True)
                target_a3 = [
                    "ws7_lm51m_160M_A3_fixed_contraction_learnable_s2021",
                    "ws7_lm51m_160M_A3_fixed_contraction_const_s2021",
                ]
                done_a3 = orchestrator.load_all_completed_runs()
                all_5 = {t["run_id"]: t for t in lm_scheduler.build_wave5b_lm51m_formal_and_ablations(args.lm51m_steps)}
                rem_a3 = [all_5[r] for r in target_a3 if r in all_5 and r not in done_a3]
                if rem_a3:
                    est_cu = 6.0 * len(rem_a3)
                    ok_adm, adm_info = cu_ledger.can_admit_group(est_cu, exclude_session=args.session, margin=1.10)
                    print(f"[WS7-A3 ADMISSION] pending={len(rem_a3)} est={est_cu:.1f} CU spendable={adm_info['spendable_after_reserve_cu']:.1f} CU -> ok={ok_adm}", flush=True)
                    if ok_adm:
                        gpu_tier, hw = ensure_lm_session(args.session, args.gpus, max_rounds=120, include_tsf_data=False, prepare_lm_data=True)
                        colab_ops.setup_remote_env(args.session, include_tsf_data=False)
                        adj_a3 = apply_batch_params(rem_a3, 8, 8)
                        k_a3 = 2 if float(hw.get("vram_gib", 40.0)) >= 75.0 else 1
                        r_a3 = orchestrator.execute_wave_detached(
                            session_name=args.session, wave_name="wave5b_lm51m_160M", tasks=adj_a3,
                            start_k=k_a3, max_k=k_a3, fixed_k=k_a3, ramp_probe_sec=90.0,
                            workstream_tag="P0_3_WS7_51M_A3_non_shrinkmax",
                            sync_checkpoints=True, chunk_size=2, poll_interval_sec=45,
                            incremental_sync_sec=300, sync_lm_resume=False, allow_elastic=True, min_estimated_cu=4.0,
                        )
                        orchestrator.git_checkpoint_push("feat(icml-colab): P0-3 complete WS7 51M non-Shrinkmax A3 fixed-contraction ablations")
                        if r_a3.get("budget_stopped"):
                            state["status"] = "BUDGET_STOP"
                            break

            elif stg == "p0_3_ws7_51m_a2_a3":
                if _peer_is_running_stage(stg):
                    print(f"[STAGE GUARD] Peer active GPU already executing {stg}; skipping on {args.session}.", flush=True)
                    state.setdefault("completed_stages", []).append({"stage": stg, "finished_at": cu_ledger.utc_now(), "note": "delegated_to_peer"})
                    write_state(state)
                    continue
                # P0-3: WS7 51M core ablations A2 (Shrinkmax 2D + Temp) & A3 (Fixed Contraction learnable/const) at mb=8 ga=8 (zero OOM on G4!)
                wait_for_inflight_lm(args.session, "wave5b_lm51m_160M", sync_checkpoints=True)
                target_a = {
                    "ws7_lm51m_160M_A2_shrinkmax_2d_temp_s2021",
                    "ws7_lm51m_160M_A3_fixed_contraction_learnable_s2021",
                    "ws7_lm51m_160M_A3_fixed_contraction_const_s2021",
                }
                done_a = orchestrator.load_all_completed_runs()
                rem_a = [t for t in lm_scheduler.build_wave5b_lm51m_formal_and_ablations(args.lm51m_steps) if t["run_id"] in target_a and t["run_id"] not in done_a]
                if rem_a:
                    est_cu = 10.0 * len(rem_a)
                    ok_adm, adm_info = cu_ledger.can_admit_group(est_cu, exclude_session=args.session, margin=1.10)
                    if not ok_adm:
                        print(f"[ADMISSION GATE] Skipping p0_3_ws7_51m_a2_a3 (est={est_cu} CU, spendable={adm_info['spendable_after_reserve_cu']} CU)", flush=True)
                    else:
                        gpu_tier, hw = ensure_lm_session(args.session, args.gpus, max_rounds=120, include_tsf_data=False, prepare_lm_data=True)
                        # Refresh remote repo code so fixed model.py health metrics are active
                        colab_ops.setup_remote_env(args.session, include_tsf_data=False)
                        adj_a = apply_batch_params(rem_a, 8, 8)
                        r_a = orchestrator.execute_wave_detached(
                            session_name=args.session,
                            wave_name="wave5b_lm51m_160M",
                            tasks=adj_a,
                            start_k=2,
                            max_k=3 if float(hw.get("vram_gib", 40.0)) >= 90.0 else 2,
                            fixed_k=0,
                            ramp_probe_sec=90.0,
                            workstream_tag="P0_3_WS7_51M_A2_A3",
                            sync_checkpoints=True,
                            chunk_size=3,
                            poll_interval_sec=45,
                            incremental_sync_sec=480,
                            sync_lm_resume=True,
                            allow_elastic=True,
                            min_estimated_cu=6.0,
                        )
                        orchestrator.git_checkpoint_push("feat(icml-colab): P0-3 complete WS7 51M A2 & A3 core ablations")
                        if r_a.get("budget_stopped"):
                            state["status"] = "BUDGET_STOP"
                            break

            elif stg == "p1_wave6a_fast4":
                if _peer_is_running_stage(stg):
                    print(f"[WAVE 6A GUARD] Peer active GPU already executing p1_wave6a_fast4; skipping on {args.session} to prevent duplicate runs.", flush=True)
                    state.setdefault("completed_stages", []).append({"stage": stg, "finished_at": cu_ledger.utc_now(), "note": "delegated_to_peer"})
                    write_state(state)
                    continue
                # P1 Wave 6A: Strictly the 4 remaining core 124M seed=2021 baselines (Softmax, Tsallis+Temp, AS-Smax, Entmax15)
                wait_for_inflight_lm(args.session, "wave6_lm124m_390M", sync_checkpoints=True)
                w6a_ids = [
                    "ws6_lm124m_390M_softmax_s2021",
                    "ws6_lm124m_390M_tsallis1d_temp_val_s2021",
                    "ws6_lm124m_390M_assmax_s2021",
                    "ws6_lm124m_390M_entmax15_s2021",
                ]
                done_6 = orchestrator.load_all_completed_runs()
                all_6 = {t["run_id"]: t for t in lm_scheduler.build_wave6_lm124m_formal(args.lm124m_steps)}
                rem_6a = [all_6[rid] for rid in w6a_ids if rid in all_6 and rid not in done_6]
                if rem_6a:
                    est_6a = 11.0 * len(rem_6a)
                    ok_adm, adm_info = cu_ledger.can_admit_group(est_6a, exclude_session=args.session, margin=1.10)
                    print(f"[WAVE 6A ADMISSION] pending={len(rem_6a)} est={est_6a:.1f} CU spendable={adm_info['spendable_after_reserve_cu']:.1f} CU -> ok={ok_adm}", flush=True)
                    if not ok_adm:
                        state["status"] = "BUDGET_STOP"
                        break
                    gpu_tier, hw = ensure_lm_session(args.session, args.gpus, max_rounds=120, include_tsf_data=False, prepare_lm_data=True)
                    # Stage latest model.py (with unmasked_zero_frac & normalized m_eff) onto remote VM!
                    colab_ops.setup_remote_env(args.session, include_tsf_data=False)
                    # Pack all 4 Wave 6A fast baselines cleanly in ONE batch at mb=8, ga=8, K=4 (~50 GiB / 95.6 GiB on G4, zero OOM, 99% SM!)
                    vram = float(hw.get("vram_gib", 95.0))
                    mb_w6, ga_w6, k_w6 = (8, 8, min(4, len(rem_6a))) if vram >= 75.0 else (8, 8, min(2, len(rem_6a)))
                    adj_6a = apply_batch_params(rem_6a, mb_w6, ga_w6)
                    print(f"[WAVE 6A PACK] GPU={gpu_tier} ({vram:.1f}GiB) -> mb={mb_w6}, ga={ga_w6}, K={k_w6}, tasks={len(adj_6a)}", flush=True)
                    r_6a = orchestrator.execute_wave_detached(
                        session_name=args.session,
                        wave_name="wave6_lm124m_390M",
                        tasks=adj_6a,
                        start_k=k_w6,
                        max_k=k_w6,
                        fixed_k=k_w6,
                        ramp_probe_sec=120.0,
                        workstream_tag="P1_Wave6A_124M_s2021_fast4",
                        sync_checkpoints=True,
                        chunk_size=4,
                        poll_interval_sec=45,
                        incremental_sync_sec=480,
                        sync_lm_resume=True,
                        allow_elastic=True,
                        min_estimated_cu=8.0,
                    )
                    orchestrator.git_checkpoint_push("feat(icml-colab): P1 Wave 6A complete 124M 390M-tok core 5-method seed=2021 closure")
                    if r_6a.get("budget_stopped"):
                        state["status"] = "BUDGET_STOP"
                        break

            elif stg == "p0_2_pems04_core_gated":
                # P0-2 PEMS04: Strictly gated by live CU admission control (requires ~12 CU on L4)
                import tsf_controller
                tsf_controller.STATE_FILE = STATE_FILE
                rem_pems = [t for t in orchestrator.build_p0_2_pems04_core() if t["run_id"] not in orchestrator.load_all_completed_runs()]
                if rem_pems:
                    est_pems = 0.85 * len(rem_pems)  # ~0.85 CU/run at K=3-4 on L4 (2.73 CU/hr)
                    ok_adm, adm_info = cu_ledger.can_admit_group(est_pems, exclude_session=args.session, margin=1.15)
                    print(f"[PEMS04 ADMISSION] pending={len(rem_pems)} est={est_pems:.1f} CU spendable={adm_info['spendable_after_reserve_cu']:.1f} CU -> ok={ok_adm}", flush=True)
                    if ok_adm:
                        # Upload PEMS04.npz (32MB) directly onto remote TSLib dataset/PEMS/
                        local_pems = REPO_ROOT.parent / "Time-Series-Library-shrinkmax" / "dataset" / "PEMS" / "PEMS04.npz"
                        if local_pems.exists():
                            colab_ops.colab_cmd(["exec", "-s", args.session, "--timeout", "30", "import os; os.makedirs('/content/workplace/Time-Series-Library-shrinkmax/dataset/PEMS', exist_ok=True)"], check=False)
                            colab_ops.colab_cmd(["upload", "-s", args.session, str(local_pems), "/content/workplace/Time-Series-Library-shrinkmax/dataset/PEMS/PEMS04.npz"], timeout=180, check=True)
                            tsf_controller.run_detached_group_with_recovery(
                                state, args.session, args.gpus, "wave4_tsf_formal", rem_pems,
                                base_l4_start_k=3, base_l4_max_k=4,
                                is_heavy_vram=True, workstream_tag="P0_2_WS4_PEMS04_TimeBridge_H12",
                                sync_checkpoints=True, chunk_size=15,
                                max_acquire_rounds=args.max_acquire_rounds,
                            )
                            orchestrator.git_checkpoint_push("feat(icml-colab): P0-2 close TimeBridge PEMS04 H=12 3-seed matrix")

            elif stg in ("p1_wave6b_gated", "p1_wave6b_fast_gated", "p1_wave6b_shrinkmax_gated"):
                if _peer_is_running_stage(stg):
                    print(f"[STAGE GUARD] Peer active GPU already executing {stg}; skipping on {args.session}.", flush=True)
                    state.setdefault("completed_stages", []).append({"stage": stg, "finished_at": cu_ledger.utc_now(), "note": "delegated_to_peer"})
                    write_state(state)
                    continue
                # P1 Wave 6B: Live-CU-gated multi-seed reinforcement (remaining_cu - 15.0 >= 1.15 * est_cu)
                # Strictly prioritizes ALL non-Shrinkmax baselines first before Shrinkmax runs!
                done_6b = orchestrator.load_all_completed_runs()
                all_6 = {t["run_id"]: t for t in lm_scheduler.build_wave6_lm124m_formal(args.lm124m_steps)}
                fast_6b_groups = [
                    ("s2022_fast_core", ["ws6_lm124m_390M_softmax_s2022", "ws6_lm124m_390M_tsallis1d_temp_val_s2022", "ws6_lm124m_390M_assmax_s2022", "ws6_lm124m_390M_entmax15_s2022"], False, 40.0),
                    ("s2023_fast_core", ["ws6_lm124m_390M_softmax_s2023", "ws6_lm124m_390M_tsallis1d_temp_val_s2023", "ws6_lm124m_390M_assmax_s2023", "ws6_lm124m_390M_entmax15_s2023"], False, 40.0),
                ]
                shrinkmax_6b_groups = [
                    ("s2022_heavy_s2d", ["ws6_lm124m_390M_shrinkmax_2d_val_s2022"], True, 62.0),
                    ("s2023_heavy_s2d", ["ws6_lm124m_390M_shrinkmax_2d_val_s2023"], True, 62.0),
                    ("s2021_sfix_resume", ["ws6_lm124m_390M_shrinkmax_fixed_val_s2021"], True, 50.0),
                ]
                if stg == "p1_wave6b_fast_gated":
                    wave6b_groups = fast_6b_groups
                elif stg == "p1_wave6b_shrinkmax_gated":
                    wave6b_groups = shrinkmax_6b_groups
                else:
                    wave6b_groups = fast_6b_groups + shrinkmax_6b_groups
                for g_tag, rids, is_h, est_cu in wave6b_groups:
                    sub = [all_6[r] for r in rids if r in all_6 and r not in done_6b]
                    if not sub:
                        continue
                    ok_adm, adm_info = cu_ledger.can_admit_group(est_cu, exclude_session=args.session, margin=1.10)
                    print(f"[WAVE 6B GATE] {g_tag}: est={est_cu:.1f} CU, spendable={adm_info['spendable_after_reserve_cu']:.1f} CU -> ok={ok_adm}", flush=True)
                    if not ok_adm:
                        continue
                    if (not is_h) and len(sub) == 4:
                        gpu_tier, hw = ensure_lm_session(args.session, args.gpus, max_rounds=120, include_tsf_data=False, prepare_lm_data=True)
                        colab_ops.setup_remote_env(args.session, include_tsf_data=False)
                        vram = float(hw.get("vram_gib", 95.0))
                        # G4 96GB: empirically verified mb=8 peaks 8.5-11.5G -> mb=16, ga=4, K=4 packs ~72 GiB (75% VRAM, 2x larger GEMMs!)
                        mb_w6, ga_w6, k_w6 = (16, 4, 4) if vram >= 90.0 else ((8, 8, 4) if vram >= 75.0 else (8, 8, 2))
                        adj_sub = apply_batch_params(sub, mb_w6, ga_w6)
                        print(f"[WAVE 6B PACK] {g_tag} GPU={gpu_tier} ({vram:.1f}GiB) -> mb={mb_w6}, ga={ga_w6}, K={k_w6} (~75% VRAM)", flush=True)
                        r_6b = orchestrator.execute_wave_detached(
                            session_name=args.session,
                            wave_name="wave6_lm124m_390M",
                            tasks=adj_sub,
                            start_k=k_w6, max_k=k_w6, fixed_k=k_w6,
                            ramp_probe_sec=120.0, workstream_tag=f"P1_Wave6B_{g_tag}",
                            sync_checkpoints=True, chunk_size=4, poll_interval_sec=45,
                            incremental_sync_sec=480, sync_lm_resume=True, allow_elastic=True, min_estimated_cu=12.0,
                        )
                    else:
                        r_6b = run_lm_subwave(
                            args.session, args.gpus, "wave6_lm124m_390M", sub,
                            tier="124m", is_shrinkmax_heavy=is_h, workstream_tag=f"P1_Wave6B_{g_tag}",
                            sync_checkpoints=True, sync_lm_resume=True, min_estimated_cu=12.0, allow_elastic=True,
                        )
                    orchestrator.git_checkpoint_push(f"feat(icml-colab): P1 Wave 6B {g_tag}")
                    if r_6b.get("budget_stopped"):
                        state["status"] = "BUDGET_STOP"
                        break

            elif stg == "eval_lm_zeroshot":
                # Piggybacked <5 min (<1 CU) 6-task zero-shot + corrected attention health eval on warm GPU before shutdown
                gpu_tier, hw = ensure_lm_session(args.session, args.gpus, max_rounds=10, include_tsf_data=False, prepare_lm_data=True)
                colab_ops.setup_remote_env(args.session, include_tsf_data=False)
                # Ensure all locally synced 390M and core 160M checkpoints exist on remote VM
                local_ckpts = sorted((REPO_ROOT / "reproduction" / "lm" / "checkpoints").glob("lm_*_390M_*.pt"))
                local_ckpts += sorted((REPO_ROOT / "reproduction" / "lm" / "checkpoints").glob("lm_*_160M_*.pt"))
                if local_ckpts:
                    colab_ops.colab_cmd(["exec", "-s", args.session, "--timeout", "30"], input_text="import os; os.makedirs('/content/workplace/a-Diffmax/reproduction/lm/checkpoints', exist_ok=True)\n", check=False)
                    for cp in local_ckpts:
                        rpath = f"/content/workplace/a-Diffmax/reproduction/lm/checkpoints/{cp.name}"
                        chk = colab_ops.colab_cmd(["exec", "-s", args.session, "--timeout", "20"], input_text=f"import os; print('YES' if os.path.exists({rpath!r}) else 'NO')\n", check=False).stdout
                        if "YES" not in chk:
                            colab_ops.colab_cmd(["upload", "-s", args.session, str(cp), rpath], timeout=300, check=False)
                eval_cmd = (
                    "import subprocess, sys\n"
                    "for pat in ('lm_*_390M_*.pt', 'lm_*_160M_*.pt'):\n"
                    "    r = subprocess.run([sys.executable, '-u', '/content/workplace/a-Diffmax/icml_colab/eval_lm_zeroshot_batch.py', '--ckpt_glob', pat], text=True)\n"
                    "    print(f'[EVAL_BATCH {pat}] rc={r.returncode}', flush=True)\n"
                )
                ev_res = colab_ops.colab_cmd(["exec", "-s", args.session, "--timeout", "900"], input_text=eval_cmd, timeout=960, check=False)
                print(f"[EVAL-LM-ZS] rc={ev_res.returncode}\n{(ev_res.stdout or '')[-1500:]}\n{(ev_res.stderr or '')[-800:]}", flush=True)
                colab_ops.sync_results_from_remote(args.session, ["icml_colab/deliverables/lm_zeroshot_and_health.json"], REPO_ROOT)
                orchestrator.git_checkpoint_push("feat(icml-colab): sync 6-task zero-shot & corrected attention health eval for WS5/WS6 LM")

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

            elif stg == "stop_and_upgrade_to_a100":
                print(f"[L4->A100] All TSF work complete on {args.session}; releasing L4 cleanly and upgrading to A100 for WS5 51M fast 3-seed!", flush=True)
                try:
                    colab_ops.stop_gpu_session(args.session)
                except Exception as se:
                    print(f"[L4->A100 WARN] stop_gpu_session: {se}", flush=True)
                args.gpus = ["A100"]
                state["gpu_preference"] = ["A100"]
                state["gpu_tier"] = "WAITING_A100"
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
            handoff_file = ICML_DIR / "G4_READY_FOR_HANDOFF.json"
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
