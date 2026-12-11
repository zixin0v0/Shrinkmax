"""Master DAG Builder, Zero-Test-Leakage Validator, and Colab Wave Orchestrator for Shrinkmax ICML."""
from __future__ import annotations

import argparse
import csv
import fcntl
import json
import math
import subprocess
import sys
import threading
import time
from collections import defaultdict
from pathlib import Path
from typing import Any

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
ICML_DIR = REPO_ROOT / "icml_colab"
WAVES_DIR = ICML_DIR / "waves"
RUNS_DIR = ICML_DIR / "runs"
DELIV_DIR = ICML_DIR / "deliverables"
VAL_SEL_FILE = ICML_DIR / "val_selections.json"

sys.path.insert(0, str(ICML_DIR))
sys.path.insert(0, str(REPO_ROOT / "reproduction" / "forecasting"))
import colab_ops  # noqa: E402
import cu_ledger  # noqa: E402
from run_tsf_suite import TSF_CONFIGS, PARAM_COUNT_MAP, GROUP_T_METHODS  # noqa: E402

# Scientific Protocol Grids (prompts/phase2.md Section 1)
STRADDLING_INITS = [
    (0.50, 0.75),  # eta0 = 0.25
    (0.50, 1.00),  # eta0 = 0.50
    (0.50, 1.50),  # eta0 = 1.00
]
FIXED_ARCHETYPES = [
    (0.50, 0.75),
    (0.50, 1.00),
    (0.50, 1.50),
    (0.75, 2.00),
]
H_TASK_GRID = [0.25, 0.50, 1.00]
TSALLIS_ALPHA_GRID = [0.75, 1.00, 1.50]
TSALLIS_TAU_GRID = [0.5, 1.0, 2.0]
H_STABILITY_GRID = [0.05, 0.1, 0.25, 0.5, 1.0, 2.0]
INIT_STABILITY_2D = [
    (b, a)
    for b in (0.25, 0.50, 0.75)
    for a in (0.75, 1.00, 1.50)
    if (b + a - 1.0) >= -1e-9
]
SEEDS_3 = [2021, 2022, 2023]


def load_all_completed_runs() -> dict[str, dict[str, Any]]:
    """Load every completed Colab run record across all synced waves."""
    done: dict[str, dict[str, Any]] = {}
    if not RUNS_DIR.exists():
        return done
    for jf in sorted(RUNS_DIR.rglob("completed.jsonl")):
        for line in jf.read_text().splitlines():
            if line.strip():
                try:
                    rec = json.loads(line)
                    done[rec["run_id"]] = rec
                except Exception:
                    pass
    return done


def load_local_tsf_keys() -> set[tuple[str, str, int, str, int]]:
    """Load existing local TSF runs (287+ runs) for strict reuse."""
    keys: set[tuple[str, str, int, str, int]] = set()
    lp = REPO_ROOT / "reproduction" / "forecasting" / "results" / "tsf_runs.jsonl"
    if lp.exists():
        for line in lp.read_text().splitlines():
            if not line.strip():
                continue
            r = json.loads(line)
            keys.add((str(r["backbone"]), str(r["dataset"]), int(r["pred_len"]), str(r["normalizer_label"]), int(r["seed"])))
    return keys


def load_val_selections() -> dict[str, Any]:
    if VAL_SEL_FILE.exists():
        return json.loads(VAL_SEL_FILE.read_text())
    return {}


def save_val_selections(data: dict[str, Any]) -> None:
    ICML_DIR.mkdir(parents=True, exist_ok=True)
    VAL_SEL_FILE.write_text(json.dumps(data, indent=2))


# ---------------------------------------------------------------------------
# Wave Builders (Strict DAG Dependency Order)
# ---------------------------------------------------------------------------

def build_wave1_ws3_alg_val() -> list[dict[str, Any]]:
    """Wave 1: WS3 Iso-Budget Validation Tuning on Counting 12k & Trigger Averaging 2L2H (val_only=True -> ZERO test leakage!)."""
    tasks: list[dict[str, Any]] = []

    for task_kind, steps_kw in [
        ("counting", {"steps": 12000}),
        ("trigger", {"config": "2L2H", "max_steps": 10000, "eval_samples": 256}),
    ]:
        # 1. Shrinkmax-Fixed: 4 archetypes x 3 h = 12
        for b, a in FIXED_ARCHETYPES:
            for h in H_TASK_GRID:
                rid = f"ws3_{task_kind}_sfix_b{b}_a{a}_h{h}_s2021"
                tasks.append({
                    "run_id": rid,
                    "workstream": "WS3",
                    "kind": task_kind,
                    "tune_group": f"{task_kind}:shrinkmax_fixed",
                    "normalizer": "shrinkmax_fixed",
                    "label": rid,
                    "init_beta": b,
                    "init_alpha": a,
                    "h": h,
                    "seed": 2021,
                    "val_only": True,
                    "save_ckpt": False,
                    **steps_kw,
                })
        # 2. Shrinkmax-2D: 3 straddling inits x 3 h = 9
        for b, a in STRADDLING_INITS:
            for h in H_TASK_GRID:
                rid = f"ws3_{task_kind}_s2d_b{b}_a{a}_h{h}_s2021"
                tasks.append({
                    "run_id": rid,
                    "workstream": "WS3",
                    "kind": task_kind,
                    "tune_group": f"{task_kind}:shrinkmax_2d",
                    "normalizer": "shrinkmax_learnable",
                    "label": rid,
                    "init_beta": b,
                    "init_alpha": a,
                    "h": h,
                    "seed": 2021,
                    "val_only": True,
                    "save_ckpt": False,
                    **steps_kw,
                })
        # 3. Matched Tsallis + Temp: 3 alpha0 x 3 tau0 = 9
        for a0 in TSALLIS_ALPHA_GRID:
            for t0 in TSALLIS_TAU_GRID:
                rid = f"ws3_{task_kind}_tsallis_a{a0}_t{t0}_s2021"
                tasks.append({
                    "run_id": rid,
                    "workstream": "WS3",
                    "kind": task_kind,
                    "tune_group": f"{task_kind}:tsallis1d_temp",
                    "normalizer": "tsallis1d_temp",
                    "label": rid,
                    "init_alpha": a0,
                    "init_tau": t0,
                    "h": 0.5,
                    "seed": 2021,
                    "val_only": True,
                    "save_ckpt": False,
                    **steps_kw,
                })
    return tasks


def select_val_winners(group_prefix: str, higher_is_better: bool) -> dict[str, Any]:
    """Select best hyperparameters strictly from disjoint validation metric (zero test leakage)."""
    done = load_all_completed_runs()
    selections = load_val_selections()
    grouped: dict[str, list[dict[str, Any]]] = defaultdict(list)

    for rec in done.values():
        tg = rec.get("task_spec", {}).get("tune_group", "")
        if tg.startswith(group_prefix):
            val_v = rec.get("val_metric_value")
            if val_v is not None and math.isfinite(float(val_v)):
                grouped[tg].append(rec)

    out: dict[str, Any] = {}
    for tg, items in sorted(grouped.items()):
        items_sorted = sorted(items, key=lambda r: float(r["val_metric_value"]), reverse=higher_is_better)
        best = items_sorted[0]
        sp = best["task_spec"]
        # Verify zero test leakage: confirm val_only or val_metric_name is purely validation
        val_mname = best.get("val_metric_name", "")
        assert val_mname in ("val_count_acc_pct", "val_total_mse", "best_vali_loss", "val_ppl"), f"Unexpected val metric: {val_mname}"
        is_tsf_fixed = sp.get("tslib_norm") in ("shrinkmax", "shrinkmax_fixed_uncomp")
        sel_beta = sp.get("beta") if is_tsf_fixed else sp.get("init_beta", sp.get("beta"))
        sel_alpha = sp.get("alpha") if is_tsf_fixed else sp.get("init_alpha", sp.get("alpha"))
        sel = {
            "tune_group": tg,
            "n_candidates": len(items),
            "val_metric_name": val_mname,
            "higher_is_better": higher_is_better,
            "best_val_metric": float(best["val_metric_value"]),
            "winner_run_id": best["run_id"],
            "selected_params": {
                "normalizer": sp.get("normalizer", sp.get("tslib_norm")),
                "init_beta": sel_beta,
                "init_alpha": sel_alpha,
                "init_tau": sp.get("init_tau"),
                "h": sp.get("h"),
            },
            "zero_test_leakage_verified": True,
            "all_candidates": [
                {
                    "run_id": r["run_id"],
                    "val_metric": float(r["val_metric_value"]),
                    "init_beta": (r["task_spec"].get("beta") if r["task_spec"].get("tslib_norm") in ("shrinkmax", "shrinkmax_fixed_uncomp") else r["task_spec"].get("init_beta", r["task_spec"].get("beta"))),
                    "init_alpha": (r["task_spec"].get("alpha") if r["task_spec"].get("tslib_norm") in ("shrinkmax", "shrinkmax_fixed_uncomp") else r["task_spec"].get("init_alpha", r["task_spec"].get("alpha"))),
                    "init_tau": r["task_spec"].get("init_tau"),
                    "h": r["task_spec"].get("h"),
                }
                for r in items_sorted
            ],
        }
        selections[tg] = sel
        out[tg] = sel
    save_val_selections(selections)
    return out


def build_wave2_alg_formal_and_ablations() -> list[dict[str, Any]]:
    """Wave 2: WS1 Counting 12k Parity + WS2 Trigger Averaging 3-Seed + WS7-Alg (A1-A4) + WS8-Alg (h/init grids)."""
    sels = load_val_selections()
    tasks: list[dict[str, Any]] = []

    # Helper to grab val winners
    c_fix = sels["counting:shrinkmax_fixed"]["selected_params"]
    c_2d = sels["counting:shrinkmax_2d"]["selected_params"]
    c_ts = sels["counting:tsallis1d_temp"]["selected_params"]

    t_fix = sels["trigger:shrinkmax_fixed"]["selected_params"]
    t_2d = sels["trigger:shrinkmax_2d"]["selected_params"]
    t_ts = sels["trigger:tsallis1d_temp"]["selected_params"]

    # --- WS1: Histogram Counting 12k Parity (ALL 11 methods x 3 seeds, saving checkpoints!) ---
    c_baselines = [
        "softmax", "entmax15", "sparsemax", "diffmax",
        "assmax", "asentmax", "harmonic_owl", "sparse_owl",
    ]
    for m in c_baselines:
        for seed in SEEDS_3:
            tasks.append({
                "run_id": f"ws1_counting12k_{m}_s{seed}",
                "workstream": "WS1",
                "kind": "counting",
                "normalizer": m,
                "label": m,
                "steps": 12000,
                "h": 0.5,
                "seed": seed,
                "save_ckpt": True,
                "ckpt_subdir": "histogram_counting_12k",
            })
    for label, norm, sp in [
        ("tsallis1d_temp_val", "tsallis1d_temp", c_ts),
        ("shrinkmax_fixed_val", "shrinkmax_fixed", c_fix),
        ("shrinkmax_2d_val", "shrinkmax_learnable", c_2d),
    ]:
        for seed in SEEDS_3:
            tasks.append({
                "run_id": f"ws1_counting12k_{label}_s{seed}",
                "workstream": "WS1",
                "kind": "counting",
                "normalizer": norm,
                "label": label,
                "steps": 12000,
                "h": sp["h"] or 0.5,
                "init_beta": sp["init_beta"],
                "init_alpha": sp["init_alpha"],
                "init_tau": sp["init_tau"],
                "seed": seed,
                "save_ckpt": True,
                "ckpt_subdir": "histogram_counting_12k",
            })

    # --- WS2: Trigger Averaging 2L2H Val-Tuned Contenders (3 seeds, save ckpts; reuse 10 existing baselines!) ---
    for label, norm, sp in [
        ("tsallis1d_temp_val", "tsallis1d_temp", t_ts),
        ("shrinkmax_fixed_val", "shrinkmax_fixed", t_fix),
        ("shrinkmax_2d_val", "shrinkmax_learnable", t_2d),
    ]:
        for seed in SEEDS_3:
            tasks.append({
                "run_id": f"ws2_trigger2L2H_{label}_s{seed}",
                "workstream": "WS2",
                "kind": "trigger",
                "config": "2L2H",
                "normalizer": norm,
                "label": label,
                "max_steps": 10000,
                "eval_samples": 256,
                "h": sp["h"] or 0.5,
                "init_beta": sp["init_beta"],
                "init_alpha": sp["init_alpha"],
                "init_tau": sp["init_tau"],
                "seed": seed,
                "save_ckpt": True,
            })

    # --- WS7-Alg: A1-A4 Orthogonal Ablations on Counting 12k & Trigger Averaging 2L2H ---
    for task_kind, best_2d, best_ts, extra_kw in [
        ("counting", c_2d, c_ts, {"steps": 12000, "ckpt_subdir": "histogram_counting_12k_abl"}),
        ("trigger", t_2d, t_ts, {"config": "2L2H", "max_steps": 10000, "eval_samples": 256}),
    ]:
        h_star = best_2d["h"] or 0.5
        a_star = best_2d["init_alpha"] or 1.0
        # A1: Learnable Tsallis (eta=0, 1 scalar/head)
        for seed in SEEDS_3:
            tasks.append({
                "run_id": f"ws7_{task_kind}_A1_tsallis1d_s{seed}",
                "workstream": "WS7",
                "ablation": "A1",
                "kind": task_kind,
                "normalizer": "tsallis1d",
                "label": "A1_tsallis1d",
                "init_alpha": best_ts["init_alpha"] or 1.0,
                "h": h_star,
                "seed": seed,
                "save_ckpt": (seed == 2021),
                **extra_kw,
            })
        # A3: Fixed Contraction (learnable c AND constant c=0.5)
        for norm, lbl in [("fixed_contraction", "A3_fixed_contraction_learnable"), ("fixed_contraction_const", "A3_fixed_contraction_const")]:
            for seed in SEEDS_3:
                tasks.append({
                    "run_id": f"ws7_{task_kind}_{lbl}_s{seed}",
                    "workstream": "WS7",
                    "ablation": "A3",
                    "kind": task_kind,
                    "normalizer": norm,
                    "label": lbl,
                    "init_alpha": a_star,
                    "h": h_star,
                    "seed": seed,
                    "save_ckpt": (seed == 2021),
                    **extra_kw,
                })
        # A4-a: Compensated vs Uncompensated at fixed target beta=0.50 across alpha in {1.0, 1.5, 2.0}
        for alpha_v in (1.0, 1.5, 2.0):
            for norm, tag in [("shrinkmax_fixed", "comp"), ("shrinkmax_fixed_uncomp", "uncomp")]:
                for seed in SEEDS_3:
                    lbl = f"A4a_{tag}_b0.5_a{alpha_v}"
                    tasks.append({
                        "run_id": f"ws7_{task_kind}_{lbl}_s{seed}",
                        "workstream": "WS7",
                        "ablation": "A4-a",
                        "kind": task_kind,
                        "normalizer": norm,
                        "label": lbl,
                        "init_beta": 0.50,
                        "init_alpha": alpha_v,
                        "h": h_star,
                        "seed": seed,
                        "save_ckpt": False,
                        **extra_kw,
                    })

    # --- WS8-Alg: Bandwidth h & 2D (beta0, alpha0) Stability Grids on Counting 12k ---
    # Reuse existing 12k sweeps: h in {0.1, 0.25, 1.0, 2.0} (init=(0.5,1.25)), and init in {(0.05,1.0), (0.5,1.0), (0.5,1.5)} (h=0.5)
    for h_val in (0.05, 0.5):
        for seed in SEEDS_3:
            tasks.append({
                "run_id": f"ws8_counting12k_h{h_val}_s{seed}",
                "workstream": "WS8",
                "kind": "counting",
                "normalizer": "shrinkmax_learnable",
                "label": f"ws8_h{h_val}",
                "steps": 12000,
                "h": h_val,
                "init_beta": 0.5,
                "init_alpha": 1.25,
                "seed": seed,
                "save_ckpt": False,
            })
    existing_inits_12k = {(0.5, 1.0), (0.5, 1.5)}
    for b0, a0 in INIT_STABILITY_2D:
        if (b0, a0) in existing_inits_12k:
            continue
        for seed in SEEDS_3:
            tasks.append({
                "run_id": f"ws8_counting12k_init_b{b0}_a{a0}_s{seed}",
                "workstream": "WS8",
                "kind": "counting",
                "normalizer": "shrinkmax_learnable",
                "label": f"ws8_init_{b0}_{a0}",
                "steps": 12000,
                "h": 0.5,
                "init_beta": b0,
                "init_alpha": a0,
                "seed": seed,
                "save_ckpt": False,
            })
    return tasks


def _make_tsf_task(
    run_id: str,
    ws: str,
    bb: str,
    ds: str,
    pl: int,
    tslib_norm: str,
    label: str,
    seed: int,
    h: float | None = None,
    beta: float = 0.5,
    alpha: float = 1.5,
    init_beta: float = 0.5,
    init_alpha: float = 1.25,
    init_tau: float = 1.0,
    keep_ckpt: bool = False,
    tune_group: str = "",
    ablation: str = "",
) -> dict[str, Any]:
    cfg = TSF_CONFIGS[(bb, ds)]
    hcfg = cfg["horizons"][pl]
    pcnt_map = {
        **PARAM_COUNT_MAP,
        "shrinkmax_fixed_val": 0,
        "shrinkmax_2d_val": 2,
        "tsallis1d_temp_val": 2,
        "shrinkmax_2d_temp": 3,
        "fixed_contraction_const": 1,
        "shrinkmax_fixed_uncomp": 0,
        "shrinkmax": 0,
    }
    return {
        "run_id": run_id,
        "workstream": ws,
        "tune_group": tune_group,
        "ablation": ablation,
        "kind": "tsf",
        "backbone": bb,
        "dataset": ds,
        "data": cfg["data"],
        "data_path": cfg["data_path"],
        "root_path": cfg["root_path"],
        "enc_in": cfg["enc_in"],
        "dec_in": cfg["dec_in"],
        "c_out": cfg["c_out"],
        "pred_len": pl,
        "lr": hcfg["lr"],
        "diffmax_alpha": hcfg["diffmax_alpha"],
        "base_args": cfg["base_args"],
        "extra_args": hcfg.get("extra", []),
        "tslib_norm": tslib_norm,
        "label": label,
        "param_count_per_head": pcnt_map.get(tslib_norm, pcnt_map.get(label, 2)),
        "h": float(cfg["h_bw"] if h is None else h),
        "beta": float(beta),
        "alpha": float(alpha),
        "init_beta": float(init_beta),
        "init_alpha": float(init_alpha),
        "init_tau": float(init_tau),
        "seed": int(seed),
        "keep_ckpt": keep_ckpt,
    }


def build_wave3_ws3_tsf_val() -> list[dict[str, Any]]:
    """Wave 3: WS3 Iso-Budget Validation Tuning on Core Time-Series (Transformer ETTh2 H336, PatchTST ETTh2 H336, TimeBridge ETTh1 H96)."""
    tasks: list[dict[str, Any]] = []
    anchors = [
        ("Transformer", "ETTh2", 336),
        ("PatchTST", "ETTh2", 336),
        ("TimeBridge", "ETTh1", 96),
    ]
    for bb, ds, pl in anchors:
        tag = f"tsf_{bb}_{ds}_H{pl}"
        for b, a in FIXED_ARCHETYPES:
            for h in H_TASK_GRID:
                rid = f"ws3_{tag}_sfix_b{b}_a{a}_h{h}_s2021"
                tasks.append(_make_tsf_task(
                    rid, "WS3", bb, ds, pl, "shrinkmax", rid, 2021,
                    h=h, beta=b, alpha=a, tune_group=f"{tag}:shrinkmax_fixed",
                ))
        for b, a in STRADDLING_INITS:
            for h in H_TASK_GRID:
                rid = f"ws3_{tag}_s2d_b{b}_a{a}_h{h}_s2021"
                tasks.append(_make_tsf_task(
                    rid, "WS3", bb, ds, pl, "shrinkmax_learnable", rid, 2021,
                    h=h, init_beta=b, init_alpha=a, tune_group=f"{tag}:shrinkmax_2d",
                ))
        for a0 in TSALLIS_ALPHA_GRID:
            for t0 in TSALLIS_TAU_GRID:
                rid = f"ws3_{tag}_tsallis_a{a0}_t{t0}_s2021"
                tasks.append(_make_tsf_task(
                    rid, "WS3", bb, ds, pl, "tsallis1d_temp", rid, 2021,
                    h=0.25, init_alpha=a0, init_tau=t0, tune_group=f"{tag}:tsallis1d_temp",
                ))
    return tasks


def build_wave4_tsf_formal_and_ablations() -> list[dict[str, Any]]:
    """Wave 4: WS4 Core 3-Seed Time-Series (ETTh2, ETTh1) + WS7-TSF (A1-A4 on ETTh2 H336) + WS8-TSF (h/init grids on ETTh2 H336)."""
    sels = load_val_selections()
    local_keys = load_local_tsf_keys()
    tasks: list[dict[str, Any]] = []

    def _get_sel(bb: str, ds_anchor: str, pl_anchor: int):
        tag = f"tsf_{bb}_{ds_anchor}_H{pl_anchor}"
        return (
            sels[f"{tag}:shrinkmax_fixed"]["selected_params"],
            sels[f"{tag}:shrinkmax_2d"]["selected_params"],
            sels[f"{tag}:tsallis1d_temp"]["selected_params"],
        )

    tr_fix, tr_2d, tr_ts = _get_sel("Transformer", "ETTh2", 336)
    pt_fix, pt_2d, pt_ts = _get_sel("PatchTST", "ETTh2", 336)
    tb_fix, tb_2d, tb_ts = _get_sel("TimeBridge", "ETTh1", 96)

    # 1. Core 3-seed baselines + Val-tuned contenders on ETTh2 (Transformer & PatchTST, all 4 horizons)
    #    and ETTh1 (TimeBridge val-tuned across 4 horizons + PatchTST core horizons + Transformer H96/H336)
    #    Note: untuned tsallis1d_temp is superseded by iso-budget val-tuned tsallis1d_temp_val below.
    base_6 = ["softmax", "diffmax", "sparsemax", "entmax15", "assmax", "asentmax"]

    def _add_tsf_cell(bb: str, ds: str, horizons: list[int], sel_fix, sel_2d, sel_ts, include_baselines: bool = True):
        for pl in horizons:
            if include_baselines:
                for m in base_6:
                    for seed in SEEDS_3:
                        if (bb, ds, pl, m, seed) in local_keys:
                            continue
                        keep = (ds == "ETTh2" and pl == 336 and m == "softmax" and seed == 2021)
                        tasks.append(_make_tsf_task(
                            f"ws4_{bb}_{ds}_H{pl}_{m}_s{seed}", "WS4", bb, ds, pl, m, m, seed, keep_ckpt=keep
                        ))
            # Always add Val-tuned Shrinkmax-Fixed, Shrinkmax-2D, and Tsallis+Temp (Val)
            for lbl, tnorm, sp in [
                ("shrinkmax_fixed_val", "shrinkmax", sel_fix),
                ("shrinkmax_2d_val", "shrinkmax_learnable", sel_2d),
                ("tsallis1d_temp_val", "tsallis1d_temp", sel_ts),
            ]:
                for seed in SEEDS_3:
                    keep = (ds == "ETTh2" and pl == 336 and seed == 2021) or (bb == "TimeBridge" and ds == "ETTh1" and pl == 96 and seed == 2021)
                    tasks.append(_make_tsf_task(
                        f"ws4_{bb}_{ds}_H{pl}_{lbl}_s{seed}", "WS4", bb, ds, pl, tnorm, lbl, seed,
                        h=sp["h"],
                        beta=sp["init_beta"] or 0.5,
                        alpha=sp["init_alpha"] or 1.5,
                        init_beta=sp["init_beta"] or 0.5,
                        init_alpha=sp["init_alpha"] or 1.25,
                        init_tau=sp["init_tau"] or 1.0,
                        keep_ckpt=keep,
                    ))

    # Priority A: ETTh2 complete 4 horizons (PatchTST + Transformer)
    _add_tsf_cell("PatchTST", "ETTh2", [96, 192, 336, 720], pt_fix, pt_2d, pt_ts, include_baselines=True)
    _add_tsf_cell("Transformer", "ETTh2", [96, 192, 336, 720], tr_fix, tr_2d, tr_ts, include_baselines=True)
    # Priority B: TimeBridge ETTh1 (132 baseline runs already done! Only add Val-tuned cells across 4 horizons!)
    _add_tsf_cell("TimeBridge", "ETTh1", [96, 192, 336, 720], tb_fix, tb_2d, tb_ts, include_baselines=False)
    # Priority C: PatchTST ETTh1 (H96 baselines done; finish H192/H336/H720 baselines + Val-tuned on all 4 horizons!)
    _add_tsf_cell("PatchTST", "ETTh1", [96, 192, 336, 720], pt_fix, pt_2d, pt_ts, include_baselines=True)
    # Priority D: Transformer ETTh1 (core horizons H96, H336)
    _add_tsf_cell("Transformer", "ETTh1", [96, 336], tr_fix, tr_2d, tr_ts, include_baselines=True)

    # 2. WS7-TSF: A1-A4 Orthogonal Ablations on ETTh2 H336 (Transformer & PatchTST, 3 seeds each)
    for bb, s2d, sts in [("Transformer", tr_2d, tr_ts), ("PatchTST", pt_2d, pt_ts)]:
        h_s = s2d["h"] or 0.25
        a_s = s2d["init_alpha"] or 1.0
        b_s = s2d["init_beta"] or 0.5
        # A1: tsallis1d
        for seed in SEEDS_3:
            tasks.append(_make_tsf_task(
                f"ws7_tsf_{bb}_ETTh2_H336_A1_tsallis1d_s{seed}", "WS7", bb, "ETTh2", 336,
                "tsallis1d", "A1_tsallis1d", seed, h=h_s, init_alpha=sts["init_alpha"] or 1.0, ablation="A1",
            ))
        # A2: Shrinkmax-2D + Per-Head Temp (3 scalars/head!)
        for seed in SEEDS_3:
            tasks.append(_make_tsf_task(
                f"ws7_tsf_{bb}_ETTh2_H336_A2_shrinkmax_2d_temp_s{seed}", "WS7", bb, "ETTh2", 336,
                "shrinkmax_2d_temp", "A2_shrinkmax_2d_temp", seed,
                h=h_s, init_beta=b_s, init_alpha=a_s, init_tau=sts["init_tau"] or 1.0,
                keep_ckpt=(seed == 2021), ablation="A2",
            ))
        # A3: Fixed Contraction (learnable c & constant c)
        for tnorm, lbl in [("fixed_contraction", "A3_fixed_contraction_learnable"), ("fixed_contraction_const", "A3_fixed_contraction_const")]:
            for seed in SEEDS_3:
                tasks.append(_make_tsf_task(
                    f"ws7_tsf_{bb}_ETTh2_H336_{lbl}_s{seed}", "WS7", bb, "ETTh2", 336,
                    tnorm, lbl, seed, h=h_s, init_alpha=a_s, ablation="A3",
                ))
        # A4-a: Compensated vs Uncompensated at fixed beta=0.50 across alpha in {1.0, 1.5, 2.0}
        for av in (1.0, 1.5, 2.0):
            for tnorm, tag in [("shrinkmax", "comp"), ("shrinkmax_fixed_uncomp", "uncomp")]:
                for seed in SEEDS_3:
                    lbl = f"A4a_{tag}_b0.5_a{av}"
                    tasks.append(_make_tsf_task(
                        f"ws7_tsf_{bb}_ETTh2_H336_{lbl}_s{seed}", "WS7", bb, "ETTh2", 336,
                        tnorm, lbl, seed, h=h_s, beta=0.50, alpha=av, ablation="A4-a",
                    ))

    # 3. WS8-TSF: Bandwidth h (6 values) & 2D (beta0, alpha0) Stability Grid on ETTh2 H336 (Transformer & PatchTST, 3 seeds)
    for bb, s2d in [("Transformer", tr_2d), ("PatchTST", pt_2d)]:
        b_s = s2d["init_beta"] or 0.5
        a_s = s2d["init_alpha"] or 1.0
        h_s = s2d["h"] or 0.25
        for hv in H_STABILITY_GRID:
            for seed in SEEDS_3:
                tasks.append(_make_tsf_task(
                    f"ws8_tsf_{bb}_ETTh2_H336_h{hv}_s{seed}", "WS8", bb, "ETTh2", 336,
                    "shrinkmax_learnable", f"ws8_h{hv}", seed, h=hv, init_beta=b_s, init_alpha=a_s,
                ))
        for b0, a0 in INIT_STABILITY_2D:
            for seed in SEEDS_3:
                tasks.append(_make_tsf_task(
                    f"ws8_tsf_{bb}_ETTh2_H336_init_b{b0}_a{a0}_s{seed}", "WS8", bb, "ETTh2", 336,
                    "shrinkmax_learnable", f"ws8_init_{b0}_{a0}", seed, h=h_s, init_beta=b0, init_alpha=a0,
                ))
    return tasks


def build_wave4_grouped_specs() -> list[dict[str, Any]]:
    """Split Wave 4 TSF into homogeneous VRAM/backbone groups in ICML scientific priority order.

    Prevents mixing 3.0 GiB Transformer jobs with 0.15 GiB PatchTST / 0.31 GiB TimeBridge jobs so
    each group packs at its exact OOM-free K* on L4 (22 GiB) or higher GPUs.
    """
    all_w4 = build_wave4_tsf_formal_and_ablations()
    # Separate A3_fixed_contraction (FP64 PyTorch scan, 1:64 on L4) into its own dedicated group
    # so it never throttles the 400+ fast PatchTST/Transformer FP32/Triton runs!
    is_a3 = lambda t: "A3_fixed_contraction" in t.get("label", "")
    groups = [
        {
            "group_name": "wave4_timebridge_etth1",
            "workstream_tag": "WS4_TimeBridge_ETTh1",
            "tasks": [t for t in all_w4 if t["backbone"] == "TimeBridge"],
            "l4_start_k": 12,
            "l4_max_k": 16,
            "sync_checkpoints": True,
            "chunk_size": 40,
        },
        {
            "group_name": "wave4_ws7_ws8_patchtst",
            "workstream_tag": "WS7_WS8_PatchTST",
            "tasks": [t for t in all_w4 if t["backbone"] == "PatchTST" and t["workstream"] in ("WS7", "WS8") and not is_a3(t)],
            "l4_start_k": 14,
            "l4_max_k": 20,
            "sync_checkpoints": True,
            "chunk_size": 80,
        },
        {
            "group_name": "wave4_ws4_patchtst",
            "workstream_tag": "WS4_PatchTST",
            "tasks": [t for t in all_w4 if t["backbone"] == "PatchTST" and t["workstream"] == "WS4"],
            "l4_start_k": 14,
            "l4_max_k": 20,
            "sync_checkpoints": True,
            "chunk_size": 80,
        },
        {
            "group_name": "wave4_ws7_ws8_transformer",
            "workstream_tag": "WS7_WS8_Transformer",
            "tasks": [t for t in all_w4 if t["backbone"] == "Transformer" and t["workstream"] in ("WS7", "WS8") and not is_a3(t)],
            "l4_start_k": 5,
            "l4_max_k": 5,
            "sync_checkpoints": True,
            "chunk_size": 40,
        },
        {
            "group_name": "wave4_ws4_transformer",
            "workstream_tag": "WS4_Transformer",
            "tasks": [t for t in all_w4 if t["backbone"] == "Transformer" and t["workstream"] == "WS4"],
            "l4_start_k": 6,
            "l4_max_k": 10,
            "sync_checkpoints": True,
            "chunk_size": 45,
        },
        {
            "group_name": "wave4_ws7_a3_fp64_tsf",
            "workstream_tag": "WS7_A3_FixedContraction_TSF",
            "tasks": [t for t in all_w4 if is_a3(t)],
            "l4_start_k": 3,
            "l4_max_k": 4,
            "sync_checkpoints": True,
            "chunk_size": 12,
        },
    ]
    return [g for g in groups if g["tasks"]]


def build_p0_1_ws8_counting_unified() -> list[dict[str, Any]]:
    """P0-1: Protocol-unified 6-point WS8 Counting 12k bandwidth sweep under fixed formal WS3 init (beta0=0.5, alpha0=1.5).

    Reuses completed WS1 `shrinkmax_2d_val` (beta0=0.5, alpha0=1.5, h=0.5, 3 seeds) for h=0.50,
    and runs the 5 other bandwidths h in {0.05, 0.10, 0.25, 1.00, 2.00} x 3 seeds = 15 tiny runs (<0.8 CU on L4).
    """
    tasks: list[dict[str, Any]] = []
    for h_val in (0.05, 0.1, 0.25, 1.0, 2.0):
        for seed in SEEDS_3:
            tasks.append({
                "run_id": f"ws8_counting12k_unified_h{h_val}_s{seed}",
                "workstream": "WS8",
                "kind": "counting",
                "normalizer": "shrinkmax_learnable",
                "label": f"ws8_unified_h{h_val}",
                "steps": 12000,
                "h": h_val,
                "init_beta": 0.5,
                "init_alpha": 1.5,
                "seed": seed,
                "save_ckpt": True,
                "ckpt_subdir": "histogram_counting_12k_ws8_unified",
            })
    return tasks


def build_p0_2_ws4_etth2_core() -> list[dict[str, Any]]:
    """P0-2: Core Vanilla Transformer ETTh2 closure (H=192 Tsallis+Temp + H=336 & H=720 core 6 methods x 3 seeds).

    Saves formal checkpoints on H=336 seed=2021 core methods for Panel B/C counterfactual and parameter audits.
    """
    core_labels = {
        "softmax",
        "sparsemax",
        "asentmax",
        "tsallis1d_temp_val",
        "shrinkmax_fixed_val",
        "shrinkmax_2d_val",
    }
    ckpt_labels = {"softmax", "tsallis1d_temp_val", "shrinkmax_fixed_val", "shrinkmax_2d_val"}
    all_w4 = build_wave4_tsf_formal_and_ablations()
    out: list[dict[str, Any]] = []
    for t in all_w4:
        if t.get("backbone") == "Transformer" and t.get("dataset") == "ETTh2" and t.get("workstream") == "WS4":
            if t.get("pred_len") in (192, 336, 720) and t.get("label") in core_labels:
                nt = dict(t)
                if nt.get("pred_len") == 336 and int(nt.get("seed", 0)) == 2021 and nt.get("label") in ckpt_labels:
                    nt["keep_ckpt"] = True
                out.append(nt)
    out.sort(key=lambda t: (int(t["pred_len"]), str(t["label"]), int(t["seed"])))
    return out


def build_p0_2_pems04_core() -> list[dict[str, Any]]:
    """P0-2: Core 3-seed TimeBridge PEMS04 H=12 matrix (6 methods x 3 seeds; reuses 3 local seed=2021 baselines)."""
    sels = load_val_selections()
    s_tb_2d = sels.get("tsf_TimeBridge_ETTh1_H96:shrinkmax_2d", {}).get("selected_params", {"init_beta": 0.5, "init_alpha": 1.25, "h": 0.5})
    s_tb_fix = sels.get("tsf_TimeBridge_ETTh1_H96:shrinkmax_fixed", {}).get("selected_params", {"init_beta": 0.5, "init_alpha": 1.5, "h": 0.5})
    s_tb_ts = sels.get("tsf_TimeBridge_ETTh1_H96:tsallis1d_temp", {}).get("selected_params", {"init_alpha": 1.0, "init_tau": 1.0})
    local_done = load_local_tsf_keys()
    base_args = [
        "--d_model", "512", "--d_ff", "512", "--n_heads", "32",
        "--ia_layers", "1", "--pd_layers", "1", "--ca_layers", "2",
        "--period", "8", "--num_p", "4", "--stable_len", "4",
        "--attn_dropout", "0.1", "--dropout", "0.0", "--batch_size", "16",
        "--lradj", "type1", "--optimizer", "adam", "--weight_decay", "0", "--clip_grad", "0",
    ]
    specs = [
        ("softmax", "softmax", 0.5, 0.5, 1.5, 0.5, 1.25, 1.0),
        ("diffmax", "diffmax", 0.5, 0.5, 1.5, 0.5, 1.25, 1.0),
        ("sparsemax", "sparsemax", 0.5, 0.5, 1.5, 0.5, 1.25, 1.0),
        ("tsallis1d_temp", "tsallis1d_temp_val", 0.5, 0.5, 1.5, 0.5, s_tb_ts.get("init_alpha", 1.0), s_tb_ts.get("init_tau", 1.0)),
        ("shrinkmax", "shrinkmax_fixed_val", s_tb_fix.get("h") or 0.5, s_tb_fix.get("init_beta", 0.5), s_tb_fix.get("init_alpha", 1.5), 0.5, 1.25, 1.0),
        ("shrinkmax_learnable", "shrinkmax_2d_val", s_tb_2d.get("h") or 0.5, 0.5, 1.5, s_tb_2d.get("init_beta", 0.5), s_tb_2d.get("init_alpha", 1.25), 1.0),
    ]
    tasks: list[dict[str, Any]] = []
    for norm, lbl, h_v, b, a, ib, ia, it in specs:
        for seed in SEEDS_3:
            if seed == 2021 and ("TimeBridge", "PEMS04", 12, norm, 2021) in local_done and norm in ("softmax", "diffmax", "sparsemax"):
                continue
            rid = f"ws4_TimeBridge_PEMS04_H12_{lbl}_s{seed}"
            tasks.append({
                "run_id": rid,
                "workstream": "WS4",
                "tune_group": "",
                "ablation": "",
                "kind": "tsf",
                "backbone": "TimeBridge",
                "dataset": "PEMS04",
                "data": "PEMS",
                "data_path": "PEMS04.npz",
                "root_path": "./dataset/PEMS/",
                "enc_in": 307,
                "dec_in": 307,
                "c_out": 307,
                "pred_len": 12,
                "lr": 0.001,
                "diffmax_alpha": 1.0,
                "base_args": base_args,
                "extra_args": [],
                "tslib_norm": norm,
                "label": lbl,
                "param_count_per_head": PARAM_COUNT_MAP.get(norm, 2),
                "h": float(h_v),
                "beta": float(b),
                "alpha": float(a),
                "init_beta": float(ib),
                "init_alpha": float(ia),
                "init_tau": float(it),
                "seed": int(seed),
                "keep_ckpt": (seed == 2021 and lbl == "shrinkmax_2d_val"),
            })
    return tasks


def execute_wave_detached(
    session_name: str,
    wave_name: str,
    tasks: list[dict[str, Any]],
    start_k: int = 10,
    max_k: int = 16,
    fixed_k: int = 0,
    ramp_probe_sec: float = 45.0,
    workstream_tag: str = "WS",
    sync_checkpoints: bool = True,
    chunk_size: int = 80,
    poll_interval_sec: int = 45,
    incremental_sync_sec: int = 600,
    sync_lm_resume: bool = False,
    allow_elastic: bool = False,
    min_estimated_cu: float = 1.0,
    stop_after_first_chunk: bool = False,
) -> dict[str, Any]:
    """Execute a wave using DETACHED remote_runner.py so the Jupyter kernel stays IDLE & disconnect-safe."""
    done = load_all_completed_runs()
    pending = [t for t in tasks if t["run_id"] not in done]
    print(f"\n========== DETACHED WAVE {wave_name}: total={len(tasks)}, already_done={len(tasks)-len(pending)}, pending={len(pending)} ==========", flush=True)
    if not pending:
        return {"wave": wave_name, "completed_new": 0, "skipped": len(tasks), "budget_stopped": False}

    WAVES_DIR.mkdir(parents=True, exist_ok=True)
    wave_out_local = RUNS_DIR / wave_name
    wave_out_local.mkdir(parents=True, exist_ok=True)
    remote_wave_dir = f"/content/workplace/a-Diffmax/icml_colab/runs/{wave_name}"

    total_new = 0
    k_used = start_k
    budget_stopped = False

    for c_idx in range(0, len(pending), chunk_size):
        # Re-check local completed runs in case another chunk/pass finished some
        done_now = load_all_completed_runs()
        chunk = [t for t in pending[c_idx : c_idx + chunk_size] if t["run_id"] not in done_now]
        if not chunk:
            continue

        allowed, led = cu_ledger.can_claim_new_work(estimated_cu=min_estimated_cu, allow_elastic=allow_elastic)
        if not allowed:
            print(f"[BUDGET STOP] Stopping detached wave {wave_name} before chunk {c_idx}: spent={led['cumulative_spent_cu']} CU", flush=True)
            budget_stopped = True
            break

        rate = max(float(led.get("current_rate_cu_per_hr", 2.73)), 1.0)
        chunk_file = WAVES_DIR / f"{wave_name}_chunk{c_idx}.json"
        chunk_file.write_text(json.dumps(chunk, indent=2))
        remote_chunk_json = f"/content/chunk_{wave_name}_{c_idx}.json"

        # Upload any local LM resume checkpoints for tasks in this chunk
        if sync_lm_resume:
            colab_ops.upload_lm_resume_checkpoints(session_name, chunk)

        print(
            f"[DETACHED {wave_name}] Launching chunk {c_idx // chunk_size + 1}/"
            f"{(len(pending) + chunk_size - 1) // chunk_size} ({len(chunk)} tasks, start_k={k_used}, max_k={max_k}, fixed_k={fixed_k})...",
            flush=True,
        )
        launch_st = colab_ops.launch_remote_batch_detached(
            session_name=session_name,
            local_chunk_file=chunk_file,
            remote_chunk_json=remote_chunk_json,
            remote_wave_dir=remote_wave_dir,
            start_k=k_used,
            max_k=max_k,
            fixed_k=fixed_k,
            ramp_probe_sec=ramp_probe_sec,
            cu_rate_per_hr=rate,
        )
        print(f"[DETACHED {wave_name}] Launched: {launch_st}", flush=True)

        last_sync_ts = time.time()
        last_resume_sync_ts = time.time()
        stop_sent = False

        while True:
            time.sleep(poll_interval_sec)
            poll = colab_ops.poll_remote_batch(session_name, remote_wave_dir)
            if not poll["vm_alive"]:
                raise RuntimeError(f"VM_RECLAIMED: Colab session '{session_name}' disappeared during {wave_name} chunk {c_idx}")

            st = poll.get("state") or {}
            tel = poll.get("telemetry") or {}
            bp = tel.get("batch_progress") or {}
            gpu = tel.get("gpu") or {}
            status = st.get("status", "UNKNOWN")
            print(
                f"[POLL {session_name}/{wave_name}] st={status} | "
                f"done={bp.get('completed','?')}/{bp.get('total','?')} run={bp.get('running','?')} "
                f"fail={bp.get('failed','?')} | K={tel.get('concurrency',{}).get('current_k','?')} | "
                f"GPU={gpu.get('gpu_util_pct','?')}% VRAM={gpu.get('vram_used_gib','?')}/{gpu.get('vram_total_gib','?')}G",
                flush=True,
            )

            # Live budget check while batch is running -> send graceful STOP if approaching cap!
            if not stop_sent:
                try:
                    ok_mid, led_mid = cu_ledger.can_claim_new_work(estimated_cu=min_estimated_cu, allow_elastic=allow_elastic)
                    if not ok_mid:
                        print(
                            f"[BUDGET WIND-DOWN] Spent={led_mid['cumulative_spent_cu']:.2f} CU -> sending graceful STOP to {session_name}/{wave_name}!",
                            flush=True,
                        )
                        colab_ops.signal_remote_stop(session_name, remote_wave_dir)
                        stop_sent = True
                        budget_stopped = True
                except Exception as be:
                    print(f"[BUDGET-CHECK WARN {session_name}] transient usage query error (continuing poll): {be}", flush=True)

            # Periodic incremental sync of completed.jsonl (and LM resume checkpoints)
            now_ts = time.time()
            if now_ts - last_sync_ts >= incremental_sync_sec:
                n_merged = colab_ops.merge_remote_completed(session_name, wave_name)
                if n_merged > 0:
                    print(f"[INCR-SYNC {session_name}/{wave_name}] Merged {n_merged} newly completed records locally.", flush=True)
                last_sync_ts = now_ts

            if sync_lm_resume and (now_ts - last_resume_sync_ts >= 900):
                try:
                    colab_ops.sync_lm_resume_checkpoints(session_name)
                except Exception as e:
                    print(f"[RESUME-SYNC WARN] {e}", flush=True)
                last_resume_sync_ts = now_ts

            if status in ("DONE", "FAILED", "CRASHED_OR_EXITED"):
                print(f"[DETACHED {wave_name}] Chunk finished with state: {st}", flush=True)
                break

        # Final fast JSONL merge first; offload heavy tar/checkpoint download to background thread so GPU has ZERO idle gap!
        colab_ops.merge_remote_completed(session_name, wave_name)
        sync_paths = [f"icml_colab/runs/{wave_name}"]
        if sync_checkpoints:
            if "tsf" in wave_name or "pems" in wave_name:
                sync_paths.append("reproduction/forecasting/checkpoints")
            elif "lm" in wave_name:
                sync_paths.append("reproduction/lm/checkpoints")
            else:
                sync_paths.append("reproduction/algorithmic/checkpoints")
        if sync_checkpoints and not budget_stopped and not stop_after_first_chunk and (c_idx + chunk_size < len(pending)):
            def _bg_sync(sess=session_name, spaths=list(sync_paths)):
                try:
                    colab_ops.sync_results_from_remote(sess, spaths, REPO_ROOT)
                except Exception as exc:
                    print(f"[BG-SYNC WARN {sess}] {exc}", flush=True)
            threading.Thread(target=_bg_sync, daemon=True).start()
            print(f"[SYNC] Started async background checkpoint sync for {session_name} so GPU launches next chunk with zero idle gap.", flush=True)
        else:
            colab_ops.sync_results_from_remote(session_name, sync_paths, REPO_ROOT)

        led_after = cu_ledger.record_snapshot(note=f"detached_wave:{wave_name}:chunk{c_idx}", workstream=workstream_tag)
        bs_path = wave_out_local / "batch_summary.json"
        if bs_path.exists():
            try:
                bs = json.loads(bs_path.read_text())
                total_new += int(bs.get("completed", 0))
                if bs.get("k_star", 0) > 0 and fixed_k <= 0:
                    k_used = int(bs["k_star"])
                if bs.get("ramp_log"):
                    cu_ledger.record_concurrency_benchmark({
                        "wave": wave_name,
                        "chunk": c_idx,
                        "k_star": k_used,
                        "jobs_per_hr": bs.get("jobs_per_hr"),
                        "jobs_per_cu_est": bs.get("jobs_per_cu_est"),
                        "ramp_log": bs["ramp_log"],
                    })
            except Exception:
                pass
        print(
            f"[CU LEDGER] Balance={led_after['current_balance_cu']:.2f} CU | "
            f"Spent={led_after['cumulative_spent_cu']:.2f} / 500.00 CU | "
            f"RemPrimary={led_after['remaining_primary_cu']:.2f} CU | "
            f"Rate={led_after.get('current_rate_cu_per_hr', 0):.2f} CU/hr",
            flush=True,
        )
        if budget_stopped:
            break
        if stop_after_first_chunk:
            print(f"[UPGRADE HANDOFF] First chunk of {wave_name} completed & synced; returning cleanly for L4 -> G4 upgrade!", flush=True)
            return {"wave": wave_name, "completed_new": total_new, "k_star": k_used, "budget_stopped": False, "upgrade_handoff": True}

    return {"wave": wave_name, "completed_new": total_new, "k_star": k_used, "budget_stopped": budget_stopped}


def execute_wave_on_colab(
    session_name: str,
    wave_name: str,
    tasks: list[dict[str, Any]],
    start_k: int = 10,
    max_k: int = 16,
    fixed_k: int = 0,
    ramp_probe_sec: float = 45.0,
    workstream_tag: str = "WS",
    sync_checkpoints: bool = True,
    chunk_size: int = 120,
) -> dict[str, Any]:
    """Execute a wave in large high-concurrency chunks with continuous local sync and CU guard."""
    done = load_all_completed_runs()
    pending = [t for t in tasks if t["run_id"] not in done]
    print(f"\n========== WAVE {wave_name}: total={len(tasks)}, already_done={len(tasks)-len(pending)}, pending={len(pending)} ==========", flush=True)
    if not pending:
        return {"wave": wave_name, "completed_new": 0, "skipped": len(tasks)}

    WAVES_DIR.mkdir(parents=True, exist_ok=True)
    wave_out_local = RUNS_DIR / wave_name
    wave_out_local.mkdir(parents=True, exist_ok=True)
    remote_wave_dir = f"/content/workplace/a-Diffmax/icml_colab/runs/{wave_name}"

    total_new = 0
    k_used = start_k

    # Large chunks keep worker pool continuously filled without tail-idle stalls
    for c_idx in range(0, len(pending), chunk_size):
        chunk = pending[c_idx : c_idx + chunk_size]
        allowed, led = cu_ledger.can_claim_new_work(estimated_cu=1.0, allow_elastic=False)
        if not allowed:
            print(f"[BUDGET STOP] Stopping wave {wave_name} before chunk {c_idx}: spent={led['cumulative_spent_cu']} CU", flush=True)
            break

        rate = max(float(led.get("current_rate_cu_per_hr", 2.73)), 1.0)
        chunk_file = WAVES_DIR / f"{wave_name}_chunk{c_idx}.json"
        chunk_file.write_text(json.dumps(chunk, indent=2))

        remote_chunk_json = f"/content/chunk_{wave_name}_{c_idx}.json"
        colab_ops.colab_cmd(["upload", "-s", session_name, str(chunk_file), remote_chunk_json], timeout=180)

        run_py = f"""
import subprocess, sys
cmd = [
    sys.executable, "-u", "/content/workplace/a-Diffmax/icml_colab/remote_runner.py",
    "--batch_file", {remote_chunk_json!r},
    "--out_dir", {remote_wave_dir!r},
    "--start_k", "{k_used}",
    "--max_k", "{max_k}",
    "--fixed_k", "{fixed_k}",
    "--ramp_probe_sec", "{ramp_probe_sec}",
    "--cu_rate_per_hr", "{rate}",
]
rc = subprocess.run(cmd).returncode
if rc != 0:
    sys.exit(rc)
"""
        print(f"[WAVE {wave_name}] Running chunk {c_idx // chunk_size + 1}/{(len(pending) + chunk_size - 1) // chunk_size} ({len(chunk)} tasks, start_k={k_used}, max_k={max_k})...", flush=True)
        # Allow generous timeout (4 hours) since runner prints live stdout continuously
        proc = colab_ops.colab_cmd(
            ["exec", "-s", session_name, "--timeout", "1800"],
            input_text=run_py,
            timeout=14400,
        )
        print(proc.stdout[-3000:], flush=True)

        # Continuously sync results, logs, and checkpoints back to local disk!
        sync_paths = [f"icml_colab/runs/{wave_name}"]
        if sync_checkpoints:
            if "tsf" in wave_name or "pems" in wave_name:
                sync_paths.append("reproduction/forecasting/checkpoints")
            elif "lm" in wave_name:
                sync_paths.append("reproduction/lm/checkpoints")
            else:
                sync_paths.append("reproduction/algorithmic/checkpoints")
        colab_ops.sync_results_from_remote(session_name, sync_paths, REPO_ROOT)

        # Record CU snapshot & concurrency benchmark
        led_after = cu_ledger.record_snapshot(note=f"wave:{wave_name}:chunk{c_idx}", workstream=workstream_tag)
        bs_path = wave_out_local / "batch_summary.json"
        if bs_path.exists():
            bs = json.loads(bs_path.read_text())
            total_new += int(bs.get("completed", 0))
            if bs.get("k_star", 0) > 0:
                k_used = int(bs["k_star"])
            if bs.get("ramp_log"):
                cu_ledger.record_concurrency_benchmark({
                    "wave": wave_name,
                    "chunk": c_idx,
                    "k_star": k_used,
                    "jobs_per_hr": bs.get("jobs_per_hr"),
                    "jobs_per_cu_est": bs.get("jobs_per_cu_est"),
                    "ramp_log": bs["ramp_log"],
                })
        print(
            f"[CU LEDGER] Balance={led_after['current_balance_cu']:.2f} CU | "
            f"Spent={led_after['cumulative_spent_cu']:.2f} / 500.00 CU | "
            f"Rate={led_after.get('current_rate_cu_per_hr', 0):.2f} CU/hr",
            flush=True,
        )

    return {"wave": wave_name, "completed_new": total_new, "k_star": k_used}


def git_checkpoint_push(commit_msg: str) -> None:
    """Safely rebuild deliverables, stage results/icml_colab metadata, and push to shrinkmax/main under a cross-process lock."""
    lock_path = ICML_DIR / "git_sync.lock"
    ICML_DIR.mkdir(parents=True, exist_ok=True)
    with lock_path.open("a+") as lf:
        fcntl.flock(lf.fileno(), fcntl.LOCK_EX)
        try:
            try:
                import build_deliverables
                build_deliverables.build_all_deliverables()
            except Exception as e:
                print(f"[DELIV WARN] {e}", flush=True)
            subprocess.run(["git", "add", "icml_colab", "results", "src", "reproduction", ".gitignore"], cwd=str(REPO_ROOT), check=False)
            st = subprocess.run(["git", "status", "--porcelain"], cwd=str(REPO_ROOT), capture_output=True, text=True).stdout.strip()
            if not st:
                print("[GIT] Nothing new to commit.", flush=True)
                return
            subprocess.run(["git", "commit", "-m", commit_msg], cwd=str(REPO_ROOT), check=False)
            p = subprocess.run(["git", "push", "shrinkmax", "main"], cwd=str(REPO_ROOT), capture_output=True, text=True)
            if p.returncode == 0:
                print(f"[GIT] Pushed cleanly to shrinkmax/main: {commit_msg}", flush=True)
            else:
                print(f"[GIT WARN] Push failed: {p.stderr[-500:]}", flush=True)
        finally:
            fcntl.flock(lf.fileno(), fcntl.LOCK_UN)


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--session", default="shrinkmax-icml")
    p.add_argument("--wave", required=True, choices=["wave1_alg_val", "wave2_alg_formal", "wave3_tsf_val", "wave4_tsf_formal"])
    p.add_argument("--max_k", type=int, default=8)
    p.add_argument("--fixed_k", type=int, default=0)
    p.add_argument("--chunk_size", type=int, default=36)
    p.add_argument("--ramp_probe_sec", type=float, default=20.0)
    p.add_argument("--push", action="store_true")
    args = p.parse_args()

    if args.wave == "wave1_alg_val":
        tasks = build_wave1_ws3_alg_val()
        execute_wave_on_colab(args.session, "wave1_alg_val", tasks, max_k=args.max_k, fixed_k=args.fixed_k, ramp_probe_sec=args.ramp_probe_sec, workstream_tag="WS3_alg", sync_checkpoints=False, chunk_size=args.chunk_size)
        c_sel = select_val_winners("counting:", higher_is_better=True)
        t_sel = select_val_winners("trigger:", higher_is_better=False)
        print("SELECTED COUNTING VAL WINNERS:", json.dumps({k: v["selected_params"] for k, v in c_sel.items()}, indent=2))
        print("SELECTED TRIGGER VAL WINNERS:", json.dumps({k: v["selected_params"] for k, v in t_sel.items()}, indent=2))
        if args.push:
            git_checkpoint_push("feat(icml-colab): complete WS3 algorithmic validation tuning (zero test leakage)")

    elif args.wave == "wave2_alg_formal":
        tasks = build_wave2_alg_formal_and_ablations()
        execute_wave_on_colab(args.session, "wave2_alg_formal", tasks, max_k=args.max_k, fixed_k=args.fixed_k, ramp_probe_sec=args.ramp_probe_sec, workstream_tag="WS1_WS2_WS7_WS8_alg", sync_checkpoints=True, chunk_size=args.chunk_size)
        if args.push:
            git_checkpoint_push("feat(icml-colab): complete WS1 Counting 12k, WS2 Trigger 3-seed, WS7/WS8 alg ablations")

    elif args.wave == "wave3_tsf_val":
        tasks = build_wave3_ws3_tsf_val()
        execute_wave_on_colab(args.session, "wave3_tsf_val", tasks, max_k=args.max_k, fixed_k=args.fixed_k, ramp_probe_sec=args.ramp_probe_sec, workstream_tag="WS3_tsf", sync_checkpoints=False, chunk_size=args.chunk_size)
        tsf_sel = select_val_winners("tsf_", higher_is_better=False)
        print("SELECTED TSF VAL WINNERS:", json.dumps({k: v["selected_params"] for k, v in tsf_sel.items()}, indent=2))
        if args.push:
            git_checkpoint_push("feat(icml-colab): complete WS3 time-series validation tuning (zero test leakage)")

    elif args.wave == "wave4_tsf_formal":
        tasks = build_wave4_tsf_formal_and_ablations()
        execute_wave_on_colab(args.session, "wave4_tsf_formal", tasks, max_k=args.max_k, fixed_k=args.fixed_k, ramp_probe_sec=args.ramp_probe_sec, workstream_tag="WS4_WS7_WS8_tsf", sync_checkpoints=True, chunk_size=args.chunk_size)
        if args.push:
            git_checkpoint_push("feat(icml-colab): complete WS4 core 3-seed TSF and WS7/WS8 ETTh2 H336 ablations")


if __name__ == "__main__":
    main()
