"""Wave 5 & Wave 6 Scheduler: 51M LM (WS3/WS5/WS7), 124M LM (WS6, 380-400M tok), and TimeBridge PEMS04 (WS4).

Includes:
- Remote FineWeb-Edu uint16 memmap materialization (val=5M, train=420M tokens) + WikiText-103 test.
- Strict iso-budget zero-test-leakage validation tuning for 51M LM (val_ppl on fineweb_val_5M ONLY).
- Mid-run atomic resume checkpointing (every 500 steps) + continuous local checkpoint sync + GitHub push.
- Strict 450 CU primary / 500 CU hard cap enforcement with graceful wind-down and runtime release.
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
import orchestrator  # noqa: E402


def prepare_remote_lm_data(session_name: str, train_tokens: int = 420_000_000, val_tokens: int = 5_000_000) -> None:
    """Materialize FineWeb-Edu memmap and WikiText-103 test shard directly on Colab VM."""
    code = f"""
import sys, time
from pathlib import Path
sys.path.insert(0, "/content/workplace/a-Diffmax/reproduction/lm")
from data import prepare_fineweb_edu_memmap, prepare_wikitext103_test
t0 = time.time()
out = Path("/content/lm_data")
val_p, tr_p = prepare_fineweb_edu_memmap(out_dir=out, val_tokens={val_tokens}, train_tokens={train_tokens})
wt_p = prepare_wikitext103_test(out_dir=out)
print(f"LM_DATA_READY in {{time.time()-t0:.1f}}s: val={{val_p}} ({{val_p.stat().st_size/1e6:.1f}}MB), train={{tr_p}} ({{tr_p.stat().st_size/1e6:.1f}}MB), wt={{wt_p}}")
"""
    print(f"[LM-DATA] Ensuring FineWeb-Edu ({train_tokens//1_000_000}M train, {val_tokens//1_000_000}M val) on '{session_name}'...", flush=True)
    proc = colab_ops.colab_cmd(["exec", "-s", session_name, "--timeout", "1800"], input_text=code, timeout=3600)
    print(proc.stdout[-1500:], flush=True)


def build_wave5a_lm51m_val_tuning(
    steps_per_cand: int = 610,
    micro_batch: int = 16,
    grad_accum: int = 4,
    train_tokens: int = 420_000_000,
) -> list[dict[str, Any]]:
    """WS3-LM Iso-Budget Validation Tuning on 51M LM (tier='60m', seq=512, 32,768 tok/step).

    Default 610 steps = 20.0M tokens per candidate across all 3 matched grids:
      - Shrinkmax-Fixed: 4 archetypes x 3 h = 12 candidates
      - Shrinkmax-2D: 3 straddling inits x 3 h = 9 candidates
      - Tsallis + Temperature: 3 alpha0 x 3 tau0 = 9 candidates
    Strictly evaluated ONLY on fineweb_val_5M.bin (zero test leakage!).
    """
    tasks: list[dict[str, Any]] = []
    common_kw = {
        "workstream": "WS3",
        "kind": "lm",
        "tier": "60m",
        "seq_len": 512,
        "micro_batch": micro_batch,
        "grad_accum": grad_accum,
        "lr": 1e-3,
        "steps": steps_per_cand,
        "warmup_steps": min(80, max(20, steps_per_cand // 10)),
        "seed": 2021,
        "data_dir": "/content/lm_data",
        "val_tokens": 5_000_000,
        "train_tokens": train_tokens,
        "val_eval_tokens": 1_000_000,
        "eval_every": 0,
        "save_every_steps": 300,
        "save_ckpt": False,
        "eval_end": False,
    }
    for b, a in orchestrator.FIXED_ARCHETYPES:
        for h in orchestrator.H_TASK_GRID:
            rid = f"ws3_lm51m_sfix_b{b}_a{a}_h{h}_s2021"
            tasks.append({
                **common_kw,
                "run_id": rid,
                "tune_group": "lm51m:shrinkmax_fixed",
                "normalizer": "shrinkmax_fixed",
                "label": rid,
                "init_beta": b,
                "init_alpha": a,
                "h": h,
            })
    for b, a in orchestrator.STRADDLING_INITS:
        for h in orchestrator.H_TASK_GRID:
            rid = f"ws3_lm51m_s2d_b{b}_a{a}_h{h}_s2021"
            tasks.append({
                **common_kw,
                "run_id": rid,
                "tune_group": "lm51m:shrinkmax_2d",
                "normalizer": "shrinkmax_learnable",
                "label": rid,
                "init_beta": b,
                "init_alpha": a,
                "h": h,
            })
    for a0 in orchestrator.TSALLIS_ALPHA_GRID:
        for t0 in orchestrator.TSALLIS_TAU_GRID:
            rid = f"ws3_lm51m_tsallis_a{a0}_t{t0}_s2021"
            tasks.append({
                **common_kw,
                "run_id": rid,
                "tune_group": "lm51m:tsallis1d_temp",
                "normalizer": "tsallis1d_temp",
                "label": rid,
                "init_alpha": a0,
                "init_tau": t0,
                "h": 0.5,
            })
    return tasks


def build_wave5b_lm51m_formal_and_ablations(
    steps: int = 4883,
    micro_batch: int = 16,
    grad_accum: int = 4,
    train_tokens: int = 420_000_000,
) -> list[dict[str, Any]]:
    """WS5 + WS7-LM: 51M Causal LM at unified ~160M-token budget (4,883 steps x 32,768 tok = 160.0M tok)."""
    sels = orchestrator.load_val_selections()
    s_fix = sels["lm51m:shrinkmax_fixed"]["selected_params"]
    s_2d = sels.get("lm51m:shrinkmax_2d", {}).get("selected_params", {"h": 0.5, "init_beta": 0.5, "init_alpha": 1.5})
    s_ts = sels["lm51m:tsallis1d_temp"]["selected_params"]

    common = {
        "kind": "lm",
        "tier": "60m",
        "seq_len": 512,
        "micro_batch": micro_batch,
        "grad_accum": grad_accum,
        "lr": 1e-3,
        "steps": steps,
        "warmup_steps": 250,
        "data_dir": "/content/lm_data",
        "val_tokens": 5_000_000,
        "train_tokens": train_tokens,
        "val_eval_tokens": 1_000_000,
        "eval_every": 1220,
        "save_every_steps": 600,
        "save_ckpt": True,
        "eval_end": True,
    }
    tasks: list[dict[str, Any]] = []

    # 1. Core WS5 baselines & val-tuned contenders (seed 2021 first, then seeds 2022/2023 on core contenders)
    core_specs = [
        ("WS5", "softmax", "softmax", 0.5, None, None, None),
        ("WS5", "shrinkmax_learnable", "shrinkmax_2d_val", s_2d["h"] or 0.5, s_2d["init_beta"], s_2d["init_alpha"], None),
        ("WS5", "shrinkmax_fixed", "shrinkmax_fixed_val", s_fix["h"] or 0.5, s_fix["init_beta"], s_fix["init_alpha"], None),
        ("WS5", "tsallis1d_temp", "tsallis1d_temp_val", 0.5, None, s_ts["init_alpha"], s_ts["init_tau"]),
        ("WS5", "entmax15", "entmax15", 0.5, None, None, None),
        ("WS5", "assmax", "assmax", 0.5, None, None, None),
        ("WS5", "asentmax", "asentmax", 0.5, None, None, None),
        ("WS5", "softpick", "softpick", 0.5, None, None, None),
        # WS7-LM Orthogonal Ablations A1-A4 at 160M tokens
        ("WS7", "tsallis1d", "A1_tsallis1d", 0.5, None, s_ts["init_alpha"], None),
        ("WS7", "shrinkmax_2d_temp", "A2_shrinkmax_2d_temp", s_2d["h"] or 0.5, s_2d["init_beta"], s_2d["init_alpha"], s_ts["init_tau"]),
        ("WS7", "fixed_contraction", "A3_fixed_contraction_learnable", s_2d["h"] or 0.5, None, s_2d["init_alpha"], None),
        ("WS7", "fixed_contraction_const", "A3_fixed_contraction_const", s_2d["h"] or 0.5, None, s_2d["init_alpha"], None),
        ("WS7", "shrinkmax_fixed", "A4a_comp_b0.5_a1.5", s_2d["h"] or 0.5, 0.50, 1.50, None),
        ("WS7", "shrinkmax_fixed_uncomp", "A4a_uncomp_b0.5_a1.5", s_2d["h"] or 0.5, 0.50, 1.50, None),
        ("WS7", "shrinkmax_fixed", "A4a_comp_b0.5_a2.0", s_2d["h"] or 0.5, 0.50, 2.00, None),
        ("WS7", "shrinkmax_fixed_uncomp", "A4a_uncomp_b0.5_a2.0", s_2d["h"] or 0.5, 0.50, 2.00, None),
    ]
    for ws, norm, lbl, h_v, ib, ia, it in core_specs:
        rid = f"{ws.lower()}_lm51m_160M_{lbl}_s2021"
        tasks.append({
            **common,
            "run_id": rid,
            "workstream": ws,
            "normalizer": norm,
            "label": lbl,
            "ckpt_tag": f"160M_{lbl}",
            "h": h_v,
            "init_beta": ib,
            "init_alpha": ia,
            "init_tau": it,
            "seed": 2021,
        })

    # Seeds 2022 & 2023 on the top 6 core contenders (Softmax, Shrinkmax 2D, Shrinkmax Fixed, Tsallis+Temp, Entmax15, AS-Smax)
    for seed in (2022, 2023):
        for ws, norm, lbl, h_v, ib, ia, it in core_specs[:6]:
            rid = f"{ws.lower()}_lm51m_160M_{lbl}_s{seed}"
            tasks.append({
                **common,
                "run_id": rid,
                "workstream": ws,
                "normalizer": norm,
                "label": lbl,
                "ckpt_tag": f"160M_{lbl}",
                "h": h_v,
                "init_beta": ib,
                "init_alpha": ia,
                "init_tau": it,
                "seed": seed,
            })
    return tasks


def build_wave6_lm124m_formal(
    steps: int = 11900,
    micro_batch: int = 16,
    grad_accum: int = 4,
    train_tokens: int = 420_000_000,
) -> list[dict[str, Any]]:
    """WS6: 124M Causal LM scaled to ~390M tokens (11,900 steps x 32,768 = 389.94M tok).

    Ordered so we first complete all 9 methods on seed 2021, then close 3-seed cells on core contenders
    (softmax, shrinkmax_2d_val, shrinkmax_fixed_val, tsallis1d_temp_val, assmax).
    """
    sels = orchestrator.load_val_selections()
    s_fix = sels.get("lm51m:shrinkmax_fixed", {}).get("selected_params", {"h": 0.5, "init_beta": 0.5, "init_alpha": 1.5})
    s_2d = sels.get("lm51m:shrinkmax_2d", {}).get("selected_params", {"h": 0.5, "init_beta": 0.5, "init_alpha": 1.5})
    s_ts = sels.get("lm51m:tsallis1d_temp", {}).get("selected_params", {"init_alpha": 1.0, "init_tau": 1.0})

    common = {
        "workstream": "WS6",
        "kind": "lm",
        "tier": "124m",
        "seq_len": 512,
        "micro_batch": micro_batch,
        "grad_accum": grad_accum,
        "lr": 6e-4,
        "steps": steps,
        "warmup_steps": 400,
        "data_dir": "/content/lm_data",
        "val_tokens": 5_000_000,
        "train_tokens": train_tokens,
        "val_eval_tokens": 1_000_000,
        "eval_every": 2000,
        "save_every_steps": 1000,
        "save_ckpt": True,
        "eval_end": True,
    }
    methods_9 = [
        ("softmax", "softmax", 0.5, None, None, None),
        ("shrinkmax_learnable", "shrinkmax_2d_val", s_2d.get("h") or 0.5, s_2d.get("init_beta", 0.5), s_2d.get("init_alpha", 1.5), None),
        ("shrinkmax_fixed", "shrinkmax_fixed_val", s_fix.get("h") or 0.5, s_fix.get("init_beta", 0.5), s_fix.get("init_alpha", 1.5), None),
        ("tsallis1d_temp", "tsallis1d_temp_val", 0.5, None, s_ts.get("init_alpha", 1.0), s_ts.get("init_tau", 1.0)),
        ("assmax", "assmax", 0.5, None, None, None),
        ("entmax15", "entmax15", 0.5, None, None, None),
        ("asentmax", "asentmax", 0.5, None, None, None),
        ("softpick", "softpick", 0.5, None, None, None),
        ("diffmax", "diffmax", 0.5, None, None, None),
    ]
    tasks: list[dict[str, Any]] = []
    # Seed 2021 full 9-method table
    for norm, lbl, h_v, ib, ia, it in methods_9:
        rid = f"ws6_lm124m_390M_{lbl}_s2021"
        tasks.append({
            **common,
            "run_id": rid,
            "normalizer": norm,
            "label": lbl,
            "ckpt_tag": f"390M_{lbl}",
            "h": h_v,
            "init_beta": ib,
            "init_alpha": ia,
            "init_tau": it,
            "seed": 2021,
        })
    # Close 3-seed cells on top 5 core contenders (seed 2022 then 2023 per contender so cells close cleanly!)
    for norm, lbl, h_v, ib, ia, it in methods_9[:5]:
        for seed in (2022, 2023):
            rid = f"ws6_lm124m_390M_{lbl}_s{seed}"
            tasks.append({
                **common,
                "run_id": rid,
                "normalizer": norm,
                "label": lbl,
                "ckpt_tag": f"390M_{lbl}",
                "h": h_v,
                "init_beta": ib,
                "init_alpha": ia,
                "init_tau": it,
                "seed": seed,
            })
    return tasks


def build_pems04_tasks() -> list[dict[str, Any]]:
    """WS4 TimeBridge PEMS04 core horizons (H12 & H48, 3 seeds on core contenders, reusing existing 5 seed-2021 runs)."""
    sels = orchestrator.load_val_selections()
    tb_fix = sels.get("tsf_TimeBridge_ETTh1_H96:shrinkmax_fixed", {}).get("selected_params", {"h": 0.5, "init_beta": 0.5, "init_alpha": 1.5})
    tb_2d = sels.get("tsf_TimeBridge_ETTh1_H96:shrinkmax_2d", {}).get("selected_params", {"h": 0.5, "init_beta": 0.5, "init_alpha": 1.5})
    tb_ts = sels.get("tsf_TimeBridge_ETTh1_H96:tsallis1d_temp", {}).get("selected_params", {"init_alpha": 1.0, "init_tau": 1.0})
    local_keys = orchestrator.load_local_tsf_keys()

    tasks: list[dict[str, Any]] = []
    for pl in (12, 48):
        # Contenders + key baselines
        specs = [
            ("shrinkmax_learnable", "shrinkmax_2d_val", tb_2d.get("h") or 0.5, tb_2d.get("init_beta", 0.5), tb_2d.get("init_alpha", 1.5), 1.0),
            ("shrinkmax", "shrinkmax_fixed_val", tb_fix.get("h") or 0.5, tb_fix.get("init_beta", 0.5), tb_fix.get("init_alpha", 1.5), 1.0),
            ("tsallis1d_temp", "tsallis1d_temp_val", 0.5, 0.5, tb_ts.get("init_alpha", 1.0), tb_ts.get("init_tau", 1.0)),
            ("softmax", "softmax", 0.5, 0.5, 1.0, 1.0),
            ("entmax15", "entmax15", 0.5, 0.5, 1.5, 1.0),
            ("assmax", "assmax", 0.5, 0.5, 1.0, 1.0),
            ("asentmax", "asentmax", 0.5, 0.5, 1.5, 1.0),
            ("sparsemax", "sparsemax", 0.5, 0.5, 2.0, 1.0),
            ("diffmax", "diffmax", 0.5, 0.5, 0.8, 1.0),
        ]
        for tnorm, lbl, hv, ib, ia, it in specs:
            for seed in (2021, 2022, 2023):
                if ( "TimeBridge", "PEMS04", pl, lbl, seed ) in local_keys:
                    continue
                keep = (seed == 2021 and lbl in ("shrinkmax_2d_val", "shrinkmax_fixed_val", "softmax", "tsallis1d_temp_val"))
                tasks.append(orchestrator._make_tsf_task(
                    f"ws4_TimeBridge_PEMS04_H{pl}_{lbl}_s{seed}",
                    "WS4", "TimeBridge", "PEMS04", pl, tnorm, lbl, seed,
                    h=hv, beta=ib, alpha=ia, init_beta=ib, init_alpha=ia, init_tau=it,
                    keep_ckpt=keep,
                ))
    return tasks


def _write_lm_state(state: dict[str, Any]) -> None:
    state["updated_at"] = cu_ledger.utc_now()
    state["pid"] = os.getpid()
    tmp = STATE_FILE.with_suffix(".tmp")
    tmp.write_text(json.dumps(state, indent=2))
    tmp.replace(STATE_FILE)


def _ensure_lm_session(session_name: str, gpus: list[str], train_tokens: int = 420_000_000) -> tuple[str, dict[str, Any]]:
    try:
        hw = colab_ops.probe_remote_hw(session_name)
        gpu_tier = hw.get("gpu_name", gpus[0])
    except Exception:
        gpu_tier, hw = colab_ops.acquire_gpu_session(session_name, gpus, high_mem=True)
        backend = colab_ops.setup_remote_env(session_name, include_tsf_data=True)
        print(f"[LM-SCHED] Provisioned {session_name}: {gpu_tier} | backend={backend}", flush=True)
    prepare_remote_lm_data(session_name, train_tokens=train_tokens, val_tokens=5_000_000)
    return gpu_tier, hw


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--session", default="shrinkmax-lm")
    p.add_argument("--gpus", nargs="+", default=["A100", "H100", "G4", "L4"])
    p.add_argument("--stages", nargs="+", default=["lm51m_val", "lm51m_formal", "pems04", "lm124m_formal"])
    p.add_argument("--lm51m_k", type=int, default=2)
    p.add_argument("--lm124m_k", type=int, default=1)
    p.add_argument("--pems_k", type=int, default=4)
    p.add_argument("--val_steps", type=int, default=610)
    p.add_argument("--lm51m_steps", type=int, default=4883)
    p.add_argument("--lm124m_steps", type=int, default=11900)
    p.add_argument("--stop_when_done", action="store_true")
    args = p.parse_args()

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
        "gpu_tier": None,
        "last_error": None,
        "tmux_session": "shrinkmax-lm",
        "log_file": "icml_colab/logs/lm_scheduler.log",
    }
    _write_lm_state(state)

    rc = 0
    try:
        gpu_tier, hw = _ensure_lm_session(args.session, args.gpus)
        state["gpu_tier"] = gpu_tier
        state["hw_info"] = hw
        state["status"] = "RUNNING"
        _write_lm_state(state)

        for stg in args.stages:
            allowed, led = cu_ledger.can_claim_new_work(estimated_cu=6.0, allow_elastic=False)
            if not allowed:
                print(f"[LM-SCHED] Budget cap reached ({led['cumulative_spent_cu']} CU). Winding down cleanly.", flush=True)
                state["status"] = "BUDGET_STOP"
                _write_lm_state(state)
                break

            state["current_stage"] = stg
            _write_lm_state(state)

            for attempt in range(1, 4):
                try:
                    gpu_tier, hw = _ensure_lm_session(args.session, args.gpus)
                    vram = float(hw.get("vram_gib", 24.0))
                    # Preserve exact effective batch = 64 seqs = 32,768 tok/step
                    mb_51m = 32 if vram >= 38.0 else 16
                    ga_51m = 64 // mb_51m
                    mb_124m = 16 if vram >= 38.0 else 8
                    ga_124m = 64 // mb_124m
                    # On 80GB A100/H100, run K=2 for 51M LM (mb=32 takes ~30 GiB); on 40GB A100 or L4, K=1 avoids OOM and already hits 100% GPU util!
                    if vram >= 75.0:
                        k_51m = max(args.lm51m_k, 2)
                    else:
                        k_51m = 1

                    if stg == "lm51m_val":
                        tasks = build_wave5a_lm51m_val_tuning(args.val_steps, mb_51m, ga_51m)
                        # Ensure all 30 candidates complete (retrying any prior OOM'd tasks cleanly at K=1)
                        for _pass in range(3):
                            done_now = orchestrator.load_all_completed_runs()
                            rem = [t for t in tasks if t["run_id"] not in done_now]
                            if not rem:
                                break
                            orchestrator.execute_wave_on_colab(
                                args.session, "wave5a_lm51m_val", rem,
                                start_k=k_51m, max_k=k_51m, fixed_k=k_51m,
                                workstream_tag="WS3_lm51m", sync_checkpoints=False, chunk_size=10,
                            )
                        lm_sel = orchestrator.select_val_winners("lm51m:", higher_is_better=False)
                        print("[WS3-LM51M] Locked val winners:", json.dumps({k: v["selected_params"] for k, v in lm_sel.items()}, indent=2), flush=True)
                        orchestrator.git_checkpoint_push("feat(icml-colab): complete WS3 51M LM iso-budget validation tuning")

                    elif stg == "lm51m_formal":
                        tasks = build_wave5b_lm51m_formal_and_ablations(args.lm51m_steps, mb_51m, ga_51m)
                        orchestrator.execute_wave_on_colab(
                            args.session, "wave5b_lm51m_160M", tasks,
                            start_k=k_51m, max_k=k_51m, fixed_k=k_51m,
                            workstream_tag="WS5_WS7_lm51m", sync_checkpoints=True, chunk_size=1,
                        )
                        orchestrator.git_checkpoint_push("feat(icml-colab): complete WS5/WS7 51M LM 160M-token runs and ablations")

                    elif stg == "pems04":
                        tasks = build_pems04_tasks()
                        k_p = 6 if vram >= 75.0 else (args.pems_k if vram >= 38.0 else 2)
                        orchestrator.execute_wave_on_colab(
                            args.session, "wave4b_pems04", tasks,
                            start_k=k_p, max_k=max(k_p, 8), fixed_k=0,
                            workstream_tag="WS4_pems04", sync_checkpoints=True, chunk_size=12,
                        )
                        orchestrator.git_checkpoint_push("feat(icml-colab): complete WS4 TimeBridge PEMS04 core horizons")

                    elif stg == "lm124m_formal":
                        tasks = build_wave6_lm124m_formal(args.lm124m_steps, mb_124m, ga_124m)
                        k_124 = 2 if vram >= 75.0 else args.lm124m_k
                        # Sync checkpoint + push GitHub after every 1-2 completed 124M LM runs!
                        orchestrator.execute_wave_on_colab(
                            args.session, "wave6_lm124m_390M", tasks,
                            start_k=k_124, max_k=k_124, fixed_k=k_124,
                            workstream_tag="WS6_lm124m", sync_checkpoints=True, chunk_size=k_124,
                        )
                        orchestrator.git_checkpoint_push("feat(icml-colab): sync WS6 124M LM 390M-token formal training runs")

                    state.setdefault("completed_stages", []).append({"stage": stg, "finished_at": cu_ledger.utc_now()})
                    _write_lm_state(state)
                    break
                except Exception as e:
                    state["last_error"] = str(e)
                    _write_lm_state(state)
                    print(f"[LM-SCHED RETRY {attempt}/3] {stg} failed: {e}", flush=True)
                    if attempt == 3:
                        raise
                    time.sleep(20 * attempt)

        if args.stop_when_done:
            colab_ops.stop_gpu_session(args.session)
            state["active_session"] = None
        if state["status"] == "RUNNING":
            state["status"] = "ALL_COMPLETE"
        _write_lm_state(state)
    except Exception as e:
        rc = 1
        state["status"] = "ERROR"
        state["last_error"] = f"{e}\n{traceback.format_exc()[-1500:]}"
        _write_lm_state(state)
        print(f"[LM-SCHED FATAL] {state['last_error']}", flush=True)
        # Always release VM on fatal error so idle A100/H100 never leaks CUs!
        try:
            colab_ops.stop_gpu_session(args.session)
            state["active_session"] = None
            _write_lm_state(state)
        except Exception:
            pass
    finally:
        EXITCODE_FILE.write_text(f"{rc}\n")
        print(f"[LM-SCHED EXIT] rc={rc}", flush=True)
    sys.exit(rc)


if __name__ == "__main__":
    main()
