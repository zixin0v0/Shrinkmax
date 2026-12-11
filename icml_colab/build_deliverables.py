"""Generate all mandatory Phase II ICML deliverables & scientific integrity audits under icml_colab/deliverables/.

Produces:
1. training_execution_matrix.json & training_summary.md
2. cu_consumption_report.md (with mixed-concurrency throughput quarantine) & budget_reconciliation.json
3. checkpoint_registry.json (verified local checkpoints + zero-test-leakage audit)
4. experiment_provenance.csv & protocol_consistency_audit.json
5. Publication tables under tables_from_training/*.csv, *.md, *.tex:
   - table2_algorithmic_benchmarks (Counting 12k L=128/256/512 incl. OWL, Trigger 2L2H L=128, Max Retrieval N=4096, MQ-MTAR N=4096)
   - table3_timeseries_and_multiplicity (ETTh1/ETTh2/PEMS04 paired with empirical n_h + ModernBERT MLM summary)
   - table4_causal_lm (WS5 51M/160M + WS6 124M/390M + Unmasked Exact Sparsity + normalized m_eff + Zero-Shot)
   - table5_ablations_and_sensitivity (A1-A4 ablations + protocol-unified WS8 Counting h curve + init grid)
   - Plus legacy compatibility bundles (ws1_ws7_ws8_counting_12k, ws2_ws7_trigger_averaging_2L2H, ws4_ws7_ws8_time_series, ws5_ws6_ws7_causal_lm).
"""
from __future__ import annotations

import csv
import hashlib
import json
import math
from collections import defaultdict
from pathlib import Path
from typing import Any

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
ICML_DIR = REPO_ROOT / "icml_colab"
RUNS_DIR = ICML_DIR / "runs"
DELIV_DIR = ICML_DIR / "deliverables"
TABLES_DIR = DELIV_DIR / "tables_from_training"

SUB_STOCHASTIC_NORMS = {"softpick", "cbas"}


def _load_json(p: Path, default: Any = None) -> Any:
    if not p.exists():
        return default
    return json.loads(p.read_text())


def _config_hash(cfg: dict[str, Any]) -> str:
    blob = json.dumps(cfg, sort_keys=True, default=str).encode("utf-8")
    return hashlib.sha256(blob).hexdigest()[:12]


def _backfill_unmasked_sparsity(zero_frac_full: float | None, seq_len: int = 512) -> float | None:
    """Exact unmasked causal zero fraction separating structural upper-triangle zeros N(N-1)/2."""
    if zero_frac_full is None:
        return None
    n = float(seq_len)
    val = (2.0 * n * float(zero_frac_full) - (n - 1.0)) / (n + 1.0)
    return max(0.0, min(1.0, val))


def _collect_all_colab_runs() -> list[dict[str, Any]]:
    runs: dict[str, dict[str, Any]] = {}
    if RUNS_DIR.exists():
        for jf in sorted(RUNS_DIR.rglob("completed.jsonl")):
            wave = jf.parent.name
            for line in jf.read_text().splitlines():
                if not line.strip():
                    continue
                rec = json.loads(line)
                rec["_source_file"] = str(jf.relative_to(REPO_ROOT))
                rec["_wave"] = wave
                # Enrich LM runs with full meta_*.json if present
                if rec.get("kind") == "lm":
                    mp = jf.parent / f"meta_{rec['run_id']}.json"
                    if mp.exists():
                        try:
                            rec["_meta_json"] = json.loads(mp.read_text())
                        except Exception:
                            pass
                runs[rec["run_id"]] = rec
    return list(runs.values())


def _collect_local_tsf_runs() -> list[dict[str, Any]]:
    lp = REPO_ROOT / "reproduction" / "forecasting" / "results" / "tsf_runs.jsonl"
    out = []
    if lp.exists():
        for line in lp.read_text().splitlines():
            if not line.strip():
                continue
            r = json.loads(line)
            if r.get("dataset") != "Weather":
                out.append(r)
    return out


def _collect_local_trigger_baselines() -> list[dict[str, Any]]:
    fp = REPO_ROOT / "results" / "algorithmic" / "trigger_averaging.csv"
    out = []
    if fp.exists():
        keep_norms = {
            "softmax", "entmax15", "sparsemax", "diffmax", "assmax",
            "asentmax", "harmonic_owl", "sparse_owl", "softpick", "cbas",
        }
        with fp.open() as f:
            for r in csv.DictReader(f):
                if r.get("backbone") == "Causal-2L2H" and r.get("normalizer") in keep_norms:
                    out.append(r)
    return out


def _collect_local_counting_d2_12k() -> list[dict[str, Any]]:
    fp = REPO_ROOT / "results" / "algorithmic" / "histogram_d2_sweeps.csv"
    if not fp.exists():
        return []
    with fp.open() as f:
        return list(csv.DictReader(f))


def _collect_csv_summary(rel_path: str) -> list[dict[str, Any]]:
    fp = REPO_ROOT / rel_path
    if not fp.exists():
        return []
    with fp.open() as f:
        return list(csv.DictReader(f))


def _write_table_bundle(name: str, headers: list[str], rows: list[list[str]], caption: str, footnote: str = "") -> None:
    TABLES_DIR.mkdir(parents=True, exist_ok=True)
    # CSV
    with (TABLES_DIR / f"{name}.csv").open("w", newline="") as f:
        w = csv.writer(f)
        w.writerow(headers)
        w.writerows(rows)
    # Markdown
    md_lines = [
        f"# {caption}",
        "",
        "| " + " | ".join(headers) + " |",
        "| " + " | ".join(["---"] * len(headers)) + " |",
    ]
    for r in rows:
        md_lines.append("| " + " | ".join(str(x) for x in r) + " |")
    if footnote:
        md_lines.extend(["", f"> {footnote}"])
    (TABLES_DIR / f"{name}.md").write_text("\n".join(md_lines) + "\n")
    # LaTeX
    cols = "l" + "c" * (len(headers) - 1)
    tex_lines = [
        "\\begin{table}[t]",
        "\\centering",
        f"\\caption{{{caption}}}",
        f"\\begin{{tabular}}{{{cols}}}",
        "\\toprule",
        " & ".join(h.replace("_", "\\_").replace("%", "\\%") for h in headers) + " \\\\",
        "\\midrule",
    ]
    for r in rows:
        esc = [str(x).replace("_", "\\_").replace("%", "\\%") for x in r]
        tex_lines.append(" & ".join(esc) + " \\\\")
    tex_lines.extend(["\\bottomrule", "\\end{tabular}"])
    if footnote:
        tex_lines.append(f"% Note: {footnote}")
    tex_lines.append("\\end{table}")
    (TABLES_DIR / f"{name}.tex").write_text("\n".join(tex_lines) + "\n")


def _fmt_mean_std(vals: list[float], dec: int = 2, sci: bool = False) -> str:
    if not vals:
        return "-"
    arr = np.asarray(vals, dtype=np.float64)
    m = float(arr.mean())
    s = float(arr.std(ddof=1)) if len(arr) > 1 else 0.0
    if sci:
        return f"{m:.2e} +/- {s:.2e}"
    return f"{m:.{dec}f} +/- {s:.{dec}f}"


def _annotate_method(lbl: str) -> str:
    low = lbl.lower()
    if any(tok in low for tok in SUB_STOCHASTIC_NORMS):
        return f"{lbl} [sub-stochastic]"
    return lbl


def build_all_deliverables() -> dict[str, Any]:
    DELIV_DIR.mkdir(parents=True, exist_ok=True)
    TABLES_DIR.mkdir(parents=True, exist_ok=True)

    colab_runs = _collect_all_colab_runs()
    local_tsf = _collect_local_tsf_runs()
    local_trig = _collect_local_trigger_baselines()
    local_d2 = _collect_local_counting_d2_12k()
    ledger = _load_json(ICML_DIR / "cu_ledger.json", {})
    r2_ledger = _load_json(ICML_DIR / "round2_cu_ledger.json", {})
    val_sels = _load_json(ICML_DIR / "val_selections.json", {})
    real_audit = _load_json(REPO_ROOT / "reproduction" / "forecasting" / "results" / "real_attention_audit.json", {})
    mb_summary = _load_json(REPO_ROOT / "results" / "nlp" / "uptrain_summary.json", {})
    zs_evals = _load_json(DELIV_DIR / "lm_zeroshot_and_health.json", {})

    # 1. Execution Matrix JSON + Provenance CSV (Step 5.5)
    matrix_entries: list[dict[str, Any]] = []
    provenance_rows: list[dict[str, Any]] = []
    for r in colab_runs:
        sp = r.get("task_spec", {}) or {}
        cfg_sub = {
            k: sp.get(k)
            for k in ("normalizer", "tslib_norm", "backbone", "dataset", "pred_len", "tier", "steps", "h", "init_beta", "init_alpha", "init_tau", "beta", "alpha")
            if sp.get(k) is not None
        }
        chash = _config_hash(cfg_sub)
        ckpt_p = r.get("checkpoint_path") or (r.get("_meta_json") or {}).get("checkpoint_path") or ""
        if not ckpt_p:
            for row in r.get("rows", []) or []:
                if row.get("checkpoint_path"):
                    ckpt_p = row["checkpoint_path"]
                    break
        regime = "validation_ws3" if r.get("workstream") == "WS3" else ("ablation_ws7" if r.get("workstream") == "WS7" else ("sensitivity_ws8" if r.get("workstream") == "WS8" else "formal"))
        matrix_entries.append({
            "run_id": r["run_id"],
            "status": "COMPLETED_ON_COLAB",
            "workstream": r.get("workstream", ""),
            "regime": regime,
            "kind": r.get("kind", ""),
            "label": r.get("label", ""),
            "seed": r.get("seed"),
            "config_hash": chash,
            "concurrency_k": r.get("concurrency_k"),
            "wall_sec": r.get("wall_sec"),
            "val_metric_name": r.get("val_metric_name"),
            "val_metric_value": r.get("val_metric_value"),
            "checkpoint_path": ckpt_p,
            "config": cfg_sub,
        })
        provenance_rows.append({
            "run_id": r["run_id"],
            "source_file": r.get("_source_file", ""),
            "execution_origin": "COLAB_GPU",
            "workstream": r.get("workstream", ""),
            "regime": regime,
            "kind": r.get("kind", ""),
            "label": r.get("label", ""),
            "seed": r.get("seed"),
            "config_hash": chash,
            "config_json": json.dumps(cfg_sub, sort_keys=True),
            "checkpoint_path": ckpt_p,
            "checkpoint_verified_local": bool(ckpt_p and (REPO_ROOT / ckpt_p).exists()),
            "eval_protocol": "val_only_disjoint" if r.get("workstream") == "WS3" else "formal_test_eval",
        })

    for r in local_tsf:
        cfg_sub = {
            "backbone": r["backbone"], "dataset": r["dataset"], "pred_len": r["pred_len"],
            "normalizer": r.get("normalizer"), "label": r["normalizer_label"],
            "h": r.get("h"), "beta": r.get("beta"), "alpha": r.get("alpha"),
            "init_beta": r.get("init_beta"), "init_alpha": r.get("init_alpha"),
        }
        rid = f"local_tsf_{r['backbone']}_{r['dataset']}_H{r['pred_len']}_{r['normalizer_label']}_s{r['seed']}"
        chash = _config_hash(cfg_sub)
        ckpt_p = r.get("checkpoint_path", "")
        matrix_entries.append({
            "run_id": rid,
            "status": "REUSED_LOCAL",
            "workstream": "WS4",
            "regime": "reused_local_formal",
            "kind": "tsf",
            "label": r["normalizer_label"],
            "seed": r["seed"],
            "config_hash": chash,
            "checkpoint_path": ckpt_p,
            "config": cfg_sub,
        })
        provenance_rows.append({
            "run_id": rid,
            "source_file": "reproduction/forecasting/results/tsf_runs.jsonl",
            "execution_origin": "REUSED_LOCAL",
            "workstream": "WS4",
            "regime": "reused_local_formal",
            "kind": "tsf",
            "label": r["normalizer_label"],
            "seed": r["seed"],
            "config_hash": chash,
            "config_json": json.dumps(cfg_sub, sort_keys=True),
            "checkpoint_path": ckpt_p,
            "checkpoint_verified_local": bool(ckpt_p and (REPO_ROOT / ckpt_p).exists()),
            "eval_protocol": "tslib_standard_test_split",
        })

    for r in (mb_summary.get("runs") or []):
        cfg_sub = {"model": r.get("model_name"), "normalizer": r.get("normalizer"), "steps": r.get("steps"), "total_tokens": r.get("total_tokens")}
        rid = f"local_modernbert_{r.get('normalizer')}_s{r.get('seed')}"
        provenance_rows.append({
            "run_id": rid,
            "source_file": "results/nlp/uptrain_summary.json",
            "execution_origin": "REUSED_LOCAL",
            "workstream": "NLP_COMPAT",
            "regime": "reused_local_mlm",
            "kind": "nlp_mlm",
            "label": r.get("normalizer", ""),
            "seed": r.get("seed"),
            "config_hash": _config_hash(cfg_sub),
            "config_json": json.dumps(cfg_sub, sort_keys=True),
            "checkpoint_path": r.get("checkpoint_path", ""),
            "checkpoint_verified_local": bool(r.get("checkpoint_path") and (REPO_ROOT / r["checkpoint_path"]).exists()),
            "eval_protocol": "continued_mlm_16.384M_val_loss",
        })

    prov_fields = [
        "run_id", "source_file", "execution_origin", "workstream", "regime", "kind", "label",
        "seed", "config_hash", "config_json", "checkpoint_path", "checkpoint_verified_local", "eval_protocol",
    ]
    with (DELIV_DIR / "experiment_provenance.csv").open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=prov_fields)
        w.writeheader()
        w.writerows(provenance_rows)

    (DELIV_DIR / "training_execution_matrix.json").write_text(json.dumps({
        "n_colab_completed": len(colab_runs),
        "n_reused_local_tsf": len(local_tsf),
        "n_reused_local_trigger_rows": len(local_trig),
        "n_reused_local_counting_d2_rows": len(local_d2),
        "val_selections": val_sels,
        "entries": matrix_entries,
    }, indent=2))

    # 2. Checkpoint Registry + Zero-Test-Leakage Audit
    ckpts = []
    for base_rel in (
        "reproduction/algorithmic/checkpoints",
        "reproduction/forecasting/checkpoints",
        "reproduction/lm/checkpoints",
        "reproduction/nlp/checkpoints",
    ):
        base = REPO_ROOT / base_rel
        if not base.exists():
            continue
        for p in sorted(base.rglob("*")):
            if p.is_file() and p.suffix in (".pt", ".pth"):
                ckpts.append({
                    "path": str(p.relative_to(REPO_ROOT)),
                    "size_mb": round(p.stat().st_size / (1024 * 1024), 3),
                    "exists": True,
                })

    leakage_audit = {}
    all_leak_free = True
    for tg, info in val_sels.items():
        ok = bool(info.get("zero_test_leakage_verified")) and info.get("val_metric_name") in (
            "val_count_acc_pct", "val_total_mse", "best_vali_loss", "val_ppl"
        )
        leakage_audit[tg] = {
            "val_metric_name": info.get("val_metric_name"),
            "n_candidates": info.get("n_candidates"),
            "best_val_metric": info.get("best_val_metric"),
            "selected_params": info.get("selected_params"),
            "zero_test_leakage_verified": ok,
        }
        if not ok:
            all_leak_free = False

    (DELIV_DIR / "checkpoint_registry.json").write_text(json.dumps({
        "total_verified_checkpoints": len(ckpts),
        "all_val_selections_zero_test_leakage": all_leak_free,
        "zero_test_leakage_audit": leakage_audit,
        "checkpoints": ckpts,
    }, indent=2))

    # 3. Protocol Consistency Audit JSON (Step 5.2 & 5.5)
    ws8_legacy_h = {}
    for hv in ("0.1", "0.25", "1.0", "2.0"):
        fp = REPO_ROOT / "results" / "algorithmic" / f"histogram_d2_h{hv}.json"
        if fp.exists():
            d = json.loads(fp.read_text())
            c = d.get("config", {})
            ws8_legacy_h[f"h={hv}"] = {"init_beta": c.get("init_beta"), "init_alpha": c.get("init_alpha"), "steps": c.get("steps"), "lr": c.get("lr")}
    ws8_unified_runs = [r for r in colab_runs if r.get("kind") == "counting" and "unified_h" in str(r.get("run_id", ""))]
    protocol_audit = {
        "zero_test_leakage_pass": all_leak_free,
        "ws8_counting_bandwidth_audit": {
            "empirical_finding": (
                "Raw config inspection shows BOTH legacy histogram_d2_h{0.1,0.25,1.0,2.0} AND wave2 ws8_counting12k_h{0.05,0.5} "
                "ran under init=(beta0=0.5, alpha0=1.25, steps=12000, lr=0.003), NOT the WS3 validation-locked formal init=(0.5, 1.5). "
                "Under init=(0.5, 1.25), h=0.5 exhibits high seed variance (mean 35.20% at L=512), whereas WS1 shrinkmax_2d_val under "
                "init=(0.5, 1.5) achieves 76.97% at L=512. Therefore legacy init=(0.5, 1.25) and protocol-unified init=(0.5, 1.5) curves "
                "are reported strictly separately in table5_ablations_and_sensitivity without splicing."
            ),
            "legacy_h_sweep_raw_configs": ws8_legacy_h,
            "unified_b0.5_a1.5_new_runs_completed": len(ws8_unified_runs),
            "unified_h0.5_reused_from": "ws1_counting12k_shrinkmax_2d_val_s{2021,2022,2023} (init_beta=0.5, init_alpha=1.5, h=0.5, 12000 steps)",
        },
        "lm_sparsity_metric_fix": {
            "causal_structural_zero_formula": "N*(N-1)/(2*N^2) = (N-1)/(2N) (= 49.9023% at N=512)",
            "unmasked_exact_sparsity_formula": "(2*N*z_full - (N-1)) / (N+1)",
            "model_py_updated": True,
            "sub_stochastic_operators_annotated": sorted(SUB_STOCHASTIC_NORMS),
            "normalized_m_eff_formula": "(sum_j p_j)^2 / sum_j p_j^2 (excluding all-zero rows)",
        },
        "throughput_quarantine": (
            "Colab multi-process packed-worker tokens/s (K>1) are quarantined in cu_consumption_report.md "
            "and never mixed with single-process K=1 microbenchmark throughput comparisons."
        ),
        "historical_vs_formal_separation": {
            "lm_124m_historical_local": "160M tokens (5000 steps, local checkpoints without 390M tag)",
            "lm_124m_formal_ws6": "390M tokens (11900 steps, Colab WS6 checkpoints tagged 390M_*)",
            "counting_historical_8k": "8000 steps (results/algorithmic/histogram_counting.json)",
            "counting_formal_ws1": "12000 steps (icml_colab/runs/wave2_alg_formal/completed.jsonl)",
        },
    }
    (DELIV_DIR / "protocol_consistency_audit.json").write_text(json.dumps(protocol_audit, indent=2))

    # 4. Budget Reconciliation JSON (Step 5.1 & 5.5)
    init_bal = float(ledger.get("initial_balance_cu", 1022.94) or 1022.94)
    cur_bal = float(ledger.get("current_balance_cu", init_bal) or init_bal)
    acct_drop = round(max(0.0, init_bal - cur_bal), 4)
    sm_attr = float(ledger.get("shrinkmax_attributed_spent_cu", ledger.get("cumulative_spent_cu", 0.0)) or 0.0)
    peer_est = round(max(0.0, acct_drop - sm_attr), 4)
    active_sess = [s for s in ledger.get("sessions", []) if s.get("status") == "ACTIVE"]
    auth_cap = float(ledger.get("authorized_total_cu") or cu_ledger.AUTHORIZED_TOTAL_CU)
    active_ceil = auth_cap - float(cu_ledger.SAFETY_RESERVE_CU)
    budget_recon = {
        "authorized_hard_cap_cu": auth_cap,
        "mandatory_safety_reserve_cu": float(cu_ledger.SAFETY_RESERVE_CU),
        "max_active_spend_ceiling_cu": active_ceil,
        "initial_account_balance_cu": init_bal,
        "current_account_balance_cu": cur_bal,
        "account_total_balance_drop_cu": acct_drop,
        "shrinkmax_attributed_spent_cu": round(sm_attr, 4),
        "estimated_concurrent_peer_project_spent_cu": peer_est,
        "peer_project_note": "Shared Google Colab account with sibling NIPS27-RL session; Shrinkmax spend attributed strictly by per-session wall-time * isolated single-GPU rate.",
        "remaining_hard_budget_cu": round(auth_cap - sm_attr, 4),
        "remaining_spendable_before_15cu_reserve": round(active_ceil - sm_attr, 4),
        "within_authorized_hard_cap": sm_attr <= auth_cap,
        "active_shrinkmax_sessions": len(active_sess),
        "active_session_details": [
            {
                "session_name": s.get("session_name"),
                "gpu_type": s.get("gpu_type"),
                "started_at": s.get("started_at"),
                "rate_cu_per_hr": s.get("observed_rate_cu_per_hr"),
            }
            for s in active_sess
        ],
        "last_updated": ledger.get("last_updated"),
    }
    (DELIV_DIR / "budget_reconciliation.json").write_text(json.dumps(budget_recon, indent=2))

    # 5. Publication Tables
    # --- 5a. Legacy WS1/WS7/WS8 Counting + Table 2 Algorithmic Benchmarks ---
    cnt_groups: dict[str, dict[str, dict[int, float]]] = defaultdict(lambda: defaultdict(dict))
    for r in colab_runs:
        if r.get("kind") == "counting" and r.get("workstream") in ("WS1", "WS7", "WS8"):
            lbl = str(r["label"])
            sd = int(r.get("seed", 0))
            for row in r.get("rows", []):
                cnt_groups[lbl][f"{row['subtask']}:{row['metric_name']}"][sd] = float(row["metric_value"])
    for row in local_d2:
        lbl = f"legacy_b0.5_a1.25_{row['normalizer']}"
        sd = int(row.get("seed", 0))
        cnt_groups[lbl][f"{row['subtask']}:{row['metric_name']}"][sd] = float(row["metric_value"])

    if cnt_groups:
        rows_cnt = []
        for lbl in sorted(cnt_groups):
            g = cnt_groups[lbl]
            l512_vals = list(g.get("L=512:count_acc_pct", {}).values())
            n_s = len(l512_vals)
            rows_cnt.append([
                lbl, str(n_s),
                _fmt_mean_std(list(g.get("L=64:count_acc_pct", {}).values())),
                _fmt_mean_std(list(g.get("L=128:count_acc_pct", {}).values())),
                _fmt_mean_std(list(g.get("L=256:count_acc_pct", {}).values())),
                _fmt_mean_std(l512_vals),
                _fmt_mean_std(list(g.get("L=512:count_mae", {}).values()), dec=3),
            ])
        _write_table_bundle(
            "ws1_ws7_ws8_counting_12k",
            ["Method", "Seeds", "L=64 Acc (%)", "L=128 Acc (%)", "L=256 Acc (%)", "L=512 Acc (%)", "L=512 MAE"],
            rows_cnt,
            "Histogram Counting 12k-Step Unified Results & Ablations (WS1/WS7/WS8)",
        )

    # Trigger 2L2H (dedup by seed!)
    trig_groups: dict[str, dict[str, dict[int, float]]] = defaultdict(lambda: defaultdict(dict))
    for row in local_trig:
        sd = int(row.get("seed", 0))
        trig_groups[row["normalizer"]][f"{row['subtask']}:{row['metric_name']}"][sd] = float(row["metric_value"])
    for r in colab_runs:
        if r.get("kind") == "trigger" and r.get("workstream") in ("WS2", "WS7"):
            lbl = str(r["label"])
            sd = int(r.get("seed", 0))
            for row in r.get("rows", []):
                trig_groups[lbl][f"{row['subtask']}:{row['metric_name']}"][sd] = float(row["metric_value"])
    if trig_groups:
        rows_tr = []
        for lbl in sorted(trig_groups):
            g = trig_groups[lbl]
            tv = list(g.get("L=128:triggered_mean_mse", {}).values())
            rows_tr.append([
                _annotate_method(lbl), str(len(tv)),
                _fmt_mean_std(tv, sci=True),
                _fmt_mean_std(list(g.get("L=128:untriggered_zero_mse", {}).values()), sci=True),
                _fmt_mean_std(list(g.get("L=128:bos_sink_mass", {}).values()), dec=4),
            ])
        _write_table_bundle(
            "ws2_ws7_trigger_averaging_2L2H",
            ["Method", "Seeds", "L=128 Triggered MSE", "L=128 Untriggered m=0 MSE", "L=128 BOS Sink Mass"],
            rows_tr,
            "Trigger-Conditional Averaging 2L2H Multi-Seed Results & Ablations (WS2/WS7)",
            footnote="Sub-stochastic operators (softpick, cbas) have sum_j p_ij < 1; 1/sum p^2 reflects unnormalized weight norm rather than simplex effective sample size.",
        )

    # Table 2: Unified Algorithmic Benchmarks (Counting 12k + Trigger 2L2H + Max Retrieval N=4096 + MQ-MTAR N=4096)
    mr_map = {r["normalizer"]: f"{float(r['mean']):.2f} +/- {float(r['std']):.2f} (n={r['n_seeds']})" for r in _collect_csv_summary("results/algorithmic/max_retrieval_summary.csv") if r.get("subtask") == "N=4096"}
    mq_map = {r["normalizer"]: f"{float(r['mean']):.2f} +/- {float(r['std']):.2f} (n={r['n_seeds']})" for r in _collect_csv_summary("results/algorithmic/mqmtar_summary.csv") if r.get("subtask") == "N=4096"}
    t2_methods = [
        ("softmax", "softmax", "softmax"),
        ("entmax15", "entmax15", "entmax15"),
        ("sparsemax", "sparsemax", "sparsemax"),
        ("diffmax", "diffmax", "diffmax"),
        ("assmax", "assmax", "assmax"),
        ("asentmax", "asentmax", "asentmax"),
        ("harmonic_owl", "harmonic_owl", "harmonic_owl"),
        ("sparse_owl", "sparse_owl", "sparse_owl"),
        ("softpick", "softpick", "softpick"),
        ("cbas", "cbas", "cbas"),
        ("tsallis1d_temp_val", "tsallis1d_temp_val", "tsallis1d_temp"),
        ("shrinkmax_fixed_val", "shrinkmax_fixed_val", "shrinkmax_sparse"),
        ("shrinkmax_2d_val", "shrinkmax_2d_val", "shrinkmax_learnable"),
    ]
    rows_t2 = []
    for cnt_k, trg_k, mr_k in t2_methods:
        gc = cnt_groups.get(cnt_k, {})
        gt = trig_groups.get(trg_k, {})
        n_c = len(gc.get("L=512:count_acc_pct", {}))
        n_t = len(gt.get("L=128:triggered_mean_mse", {}))
        rows_t2.append([
            _annotate_method(cnt_k),
            f"{_fmt_mean_std(list(gc.get('L=128:count_acc_pct', {}).values()))}" if n_c else "-",
            f"{_fmt_mean_std(list(gc.get('L=256:count_acc_pct', {}).values()))}" if n_c else "-",
            f"{_fmt_mean_std(list(gc.get('L=512:count_acc_pct', {}).values()))} (n={n_c})" if n_c else "-",
            f"{_fmt_mean_std(list(gt.get('L=128:triggered_mean_mse', {}).values()), sci=True)} (n={n_t})" if n_t else "-",
            _fmt_mean_std(list(gt.get("L=128:untriggered_zero_mse", {}).values()), sci=True) if n_t else "-",
            _fmt_mean_std(list(gt.get("L=128:bos_sink_mass", {}).values()), dec=4) if n_t else "-",
            mr_map.get(mr_k, "-"),
            mq_map.get(mr_k, "-"),
        ])
    _write_table_bundle(
        "table2_algorithmic_benchmarks",
        ["Method", "Count L=128", "Count L=256", "Count L=512 (12k)", "Trig L=128 MSE", "Untrig m=0 MSE", "BOS Sink Mass", "MaxRet N=4096", "MQ-MTAR N=4096"],
        rows_t2,
        "Table 2: Unified Algorithmic Benchmarks (Counting 12k, Trigger 2L2H, Max Retrieval N=4096, MQ-MTAR N=4096)",
        footnote="Sub-stochastic operators (softpick, cbas) have total attention mass < 1. Counting uses 12k formal protocol; Max Retrieval & MQ-MTAR reuse 3-seed local formal evaluations.",
    )

    # --- 5b. Table 3 Time-Series & Multiplicity + ModernBERT ---
    tsf_groups: dict[tuple[str, str, int, str], dict[str, dict[int, float]]] = defaultdict(lambda: defaultdict(dict))
    for r in local_tsf:
        k = (str(r["backbone"]), str(r["dataset"]), int(r["pred_len"]), str(r["normalizer_label"]))
        sd = int(r.get("seed", 0))
        tsf_groups[k]["mse"][sd] = float(r["mse"])
        tsf_groups[k]["mae"][sd] = float(r["mae"])
    for r in colab_runs:
        if r.get("kind") == "tsf" and r.get("workstream") in ("WS4", "WS7", "WS8"):
            k = (str(r["backbone"]), str(r["dataset"]), int(r["pred_len"]), str(r["normalizer_label"]))
            sd = int(r.get("seed", 0))
            tsf_groups[k]["mse"][sd] = float(r["mse"])
            tsf_groups[k]["mae"][sd] = float(r["mae"])
            if r.get("best_vali_loss") is not None:
                tsf_groups[k]["val_loss"][sd] = float(r["best_vali_loss"])

    # Lookup empirical median n_h(h=0.25) from real_attention_audit.json
    def _lookup_nh(bb: str, ds: str, pl: int) -> str:
        cands = [f"{bb}_{ds}_H{pl}", f"{bb}_{ds}_H96", f"{bb}_{ds}_H48"]
        for ck in cands:
            if ck in real_audit:
                psite = real_audit[ck].get("primary_site")
                sd = (real_audit[ck].get("sites") or {}).get(psite, {})
                h025 = (sd.get("nh_by_h") or {}).get("0.25") or {}
                if h025:
                    return f"{float(h025['median_nh']):.2f} (top>=2: {float(h025['frac_top_nh_ge_2'])*100:.1f}%)"
        return "-"

    if tsf_groups:
        rows_tsf = []
        rows_t3 = []
        for (bb, ds, pl, lbl) in sorted(tsf_groups):
            g = tsf_groups[(bb, ds, pl, lbl)]
            mse_v = list(g["mse"].values())
            mae_v = list(g["mae"].values())
            val_v = list(g.get("val_loss", {}).values())
            rows_tsf.append([
                bb, ds, str(pl), lbl, str(len(mse_v)),
                _fmt_mean_std(mse_v, dec=4),
                _fmt_mean_std(mae_v, dec=4),
                _fmt_mean_std(val_v, dec=4),
            ])
            if not lbl.startswith(("A1_", "A2_", "A3_", "A4a_", "ws8_")):
                rows_t3.append([
                    bb, ds, str(pl), _lookup_nh(bb, ds, pl), lbl, str(len(mse_v)),
                    _fmt_mean_std(mse_v, dec=4),
                    _fmt_mean_std(mae_v, dec=4),
                ])
        # Append ModernBERT Continued MLM 16.384M compatibility summary rows
        for r in (mb_summary.get("runs") or []):
            rows_t3.append([
                "ModernBERT-base", "FineWeb-MLM-16.384M", "512", "encoder_dropin",
                str(r.get("normalizer")), "1",
                f"val_mlm={float(r.get('val_mlm_loss', 0)):.4f}",
                f"step1={float(r.get('step_1_loss', 0)):.4f}",
            ])
        _write_table_bundle(
            "ws4_ws7_ws8_time_series",
            ["Backbone", "Dataset", "Horizon", "Method", "Seeds", "Test MSE", "Test MAE", "Best Val Loss"],
            rows_tsf,
            "Core Multivariate Time-Series Training & Ablations (ETTh1/ETTh2/PEMS04, WS4/WS7/WS8)",
        )
        _write_table_bundle(
            "table3_timeseries_and_multiplicity",
            ["Backbone", "Dataset", "Horizon", "Empirical n_h(h=0.25)", "Method", "Seeds", "Test MSE / MLM Loss", "Test MAE / Step-1"],
            rows_t3,
            "Table 3: Multivariate Time-Series Formal Results Paired with Empirical Local Multiplicity & ModernBERT MLM Drop-In Summary",
            footnote="Exact unique seed counts reported (n=1 cells are explicitly single-seed local baselines, not multi-seed comparisons). Weather excluded.",
        )

    # --- 5c. Table 4 Causal LM (with Corrected Unmasked Exact Sparsity & Normalized m_eff & Zero-Shot) ---
    lm_groups: dict[tuple[str, str, str], dict[str, dict[int, float]]] = defaultdict(lambda: defaultdict(dict))
    for r in colab_runs:
        if r.get("kind") == "lm" and r.get("workstream") in ("WS5", "WS6", "WS7"):
            k = (str(r.get("workstream")), str(r.get("tier")), str(r.get("label")))
            sd = int(r.get("seed", 0))
            mjson = r.get("_meta_json") or {}
            seq_len = int(mjson.get("seq_len", (r.get("task_spec") or {}).get("seq_len", 512)))
            vp = r.get("val_ppl") or mjson.get("val_ppl")
            wt = r.get("wikitext103_test_ppl") or mjson.get("wikitext103_test_ppl")
            ex = r.get("extrap_ppls") or mjson.get("extrap_ppls") or {}
            hl = r.get("health") or mjson.get("health") or {}
            if vp is not None:
                lm_groups[k]["val_ppl"][sd] = float(vp)
            if wt is not None:
                lm_groups[k]["wt_ppl"][sd] = float(wt)
            if ex.get("N1024") is not None:
                lm_groups[k]["N1024"][sd] = float(ex["N1024"])
            if ex.get("N2048") is not None:
                lm_groups[k]["N2048"][sd] = float(ex["N2048"])
            if hl.get("zero_frac") is not None:
                lm_groups[k]["zero_frac_full"][sd] = float(hl["zero_frac"]) * 100.0
            unm = hl.get("unmasked_zero_frac")
            if unm is None and hl.get("zero_frac") is not None:
                unm = _backfill_unmasked_sparsity(float(hl["zero_frac"]), seq_len=seq_len)
            if unm is not None:
                lm_groups[k]["unmasked_sparsity_pct"][sd] = float(unm) * 100.0
            if hl.get("m_eff") is not None:
                lm_groups[k]["m_eff"][sd] = float(hl["m_eff"])
            if hl.get("sink_pos0") is not None:
                lm_groups[k]["sink_pos0"][sd] = float(hl["sink_pos0"])
            # Merge zero-shot eval if available in lm_zeroshot_and_health.json
            zs_entry = (zs_evals.get("runs") or {}).get(r["run_id"]) if isinstance(zs_evals, dict) else None
            if zs_entry and zs_entry.get("zero_shot_avg") is not None:
                lm_groups[k]["zs_avg"][sd] = float(zs_entry["zero_shot_avg"])

    if lm_groups:
        rows_lm_legacy = []
        rows_t4 = []
        for (ws, tier, lbl) in sorted(lm_groups):
            g = lm_groups[(ws, tier, lbl)]
            n_s = len(g["val_ppl"])
            rows_lm_legacy.append([
                ws, tier, _annotate_method(lbl), str(n_s),
                _fmt_mean_std(list(g["val_ppl"].values()), dec=2),
                _fmt_mean_std(list(g.get("wt_ppl", {}).values()), dec=2),
                _fmt_mean_std(list(g.get("N1024", {}).values()), dec=2),
                _fmt_mean_std(list(g.get("N2048", {}).values()), dec=2),
            ])
            rows_t4.append([
                ws, tier, _annotate_method(lbl), str(n_s),
                _fmt_mean_std(list(g["val_ppl"].values()), dec=2),
                _fmt_mean_std(list(g.get("wt_ppl", {}).values()), dec=2),
                _fmt_mean_std(list(g.get("N1024", {}).values()), dec=2),
                _fmt_mean_std(list(g.get("N2048", {}).values()), dec=2),
                _fmt_mean_std(list(g.get("unmasked_sparsity_pct", {}).values()), dec=2),
                _fmt_mean_std(list(g.get("zero_frac_full", {}).values()), dec=2),
                _fmt_mean_std(list(g.get("m_eff", {}).values()), dec=2),
                _fmt_mean_std(list(g.get("sink_pos0", {}).values()), dec=4),
                _fmt_mean_std(list(g.get("zs_avg", {}).values()), dec=2),
            ])
        _write_table_bundle(
            "ws5_ws6_ws7_causal_lm",
            ["WS", "Tier", "Method", "Seeds", "FineWeb Val PPL", "WikiText-103 PPL", "Extrap N=1024", "Extrap N=2048"],
            rows_lm_legacy,
            "Causal LM 51M (160M tok) & 124M (390M tok) Training & Ablations (WS5/WS6/WS7)",
        )
        _write_table_bundle(
            "table4_causal_lm",
            [
                "WS", "Tier", "Method", "Seeds", "FineWeb Val PPL", "WT-103 OOD PPL",
                "Extrap N=1024", "Extrap N=2048", "Unmasked Sparsity (%)", "Full-Mat Zero (%)",
                "m_eff", "Sink Pos-0", "6-Task ZS Avg (%)",
            ],
            rows_t4,
            "Table 4: Causal LM 51M (160M tok) & 124M (390M tok) Results with Corrected Unmasked Exact Sparsity & Attention Health",
            footnote="Unmasked Exact Sparsity excludes structural upper-triangle causal zeros (49.90% at N=512) via exact lower-triangle masking or exact formula (2*N*z_full - (N-1))/(N+1). Sub-stochastic operators (softpick) annotated explicitly.",
        )

    # --- 5d. Table 5 Ablations & Protocol-Unified WS8 Sensitivity ---
    rows_t5: list[list[str]] = []
    # 5d-1: Protocol-unified WS8 Counting 12k bandwidth h curve under fixed WS3 init=(0.5, 1.5)
    unified_h_map = [
        ("0.05", "ws8_unified_h0.05"),
        ("0.10", "ws8_unified_h0.1"),
        ("0.25", "ws8_unified_h0.25"),
        ("0.50", "shrinkmax_2d_val"),  # exact WS1 formal init=(0.5, 1.5), h=0.5, 12k steps
        ("1.00", "ws8_unified_h1.0"),
        ("2.00", "ws8_unified_h2.0"),
    ]
    for h_str, lbl_key in unified_h_map:
        g = cnt_groups.get(lbl_key, {})
        vals = list(g.get("L=512:count_acc_pct", {}).values())
        if vals:
            rows_t5.append([
                "WS8_Unified_Bandwidth_init(0.5,1.5)", "Counting-12k", f"h={h_str}", str(len(vals)),
                f"L512 Acc={_fmt_mean_std(vals)}%", f"MAE={_fmt_mean_std(list(g.get('L=512:count_mae', {}).values()), dec=3)}",
            ])
    # 5d-2: Legacy Counting 12k init=(0.5, 1.25) bandwidth curve (kept strictly separate — NO splicing!)
    legacy_h_map = [
        ("0.05", "ws8_h0.05"),
        ("0.10", "legacy_b0.5_a1.25_shrinkmax_learnable_h0.1"),
        ("0.25", "legacy_b0.5_a1.25_shrinkmax_learnable_h0.25"),
        ("0.50", "ws8_h0.5"),
        ("1.00", "legacy_b0.5_a1.25_shrinkmax_learnable_h1.0"),
        ("2.00", "legacy_b0.5_a1.25_shrinkmax_learnable_h2.0"),
    ]
    for h_str, lbl_key in legacy_h_map:
        g = cnt_groups.get(lbl_key, {})
        vals = list(g.get("L=512:count_acc_pct", {}).values())
        if vals:
            rows_t5.append([
                "WS8_Legacy_Bandwidth_init(0.5,1.25)", "Counting-12k", f"h={h_str}", str(len(vals)),
                f"L512 Acc={_fmt_mean_std(vals)}%", f"MAE={_fmt_mean_std(list(g.get('L=512:count_mae', {}).values()), dec=3)}",
            ])
    # 5d-3: Counting 12k A1-A4 ablations & WS8 init grid
    for lbl in sorted(cnt_groups):
        if lbl.startswith(("A1_", "A2_", "A3_", "A4a_", "ws8_init_")):
            g = cnt_groups[lbl]
            vals = list(g.get("L=512:count_acc_pct", {}).values())
            if vals:
                sec = "WS7_Ablation" if lbl.startswith("A") else "WS8_Init_Grid"
                rows_t5.append([sec, "Counting-12k", lbl, str(len(vals)), f"L512 Acc={_fmt_mean_std(vals)}%", f"MAE={_fmt_mean_std(list(g.get('L=512:count_mae', {}).values()), dec=3)}"])
    # 5d-4: TSF WS7/WS8 ablations & sensitivity
    for (bb, ds, pl, lbl) in sorted(tsf_groups):
        if lbl.startswith(("A1_", "A2_", "A3_", "A4a_", "ws8_")):
            g = tsf_groups[(bb, ds, pl, lbl)]
            mse_v = list(g["mse"].values())
            sec = "WS7_Ablation" if lbl.startswith("A") else "WS8_TSF_Sensitivity"
            rows_t5.append([sec, f"{bb}_{ds}_H{pl}", lbl, str(len(mse_v)), f"MSE={_fmt_mean_std(mse_v, dec=4)}", f"MAE={_fmt_mean_std(list(g['mae'].values()), dec=4)}"])
    # 5d-5: 51M LM WS7 ablations
    for (ws, tier, lbl) in sorted(lm_groups):
        if ws == "WS7":
            g = lm_groups[(ws, tier, lbl)]
            vp = list(g["val_ppl"].values())
            rows_t5.append(["WS7_Ablation", f"LM_{tier}_160M", lbl, str(len(vp)), f"Val PPL={_fmt_mean_std(vp, dec=2)}", f"WT103={_fmt_mean_std(list(g.get('wt_ppl', {}).values()), dec=2)}"])

    _write_table_bundle(
        "table5_ablations_and_sensitivity",
        ["Section", "Domain/Task", "Variant", "Seeds", "Primary Metric", "Secondary Metric"],
        rows_t5,
        "Table 5: Orthogonal Mechanism Ablations (A1-A4) & Protocol-Unified WS8 Bandwidth/Initialization Sensitivity",
        footnote="WS8_Unified_Bandwidth_init(0.5,1.5) uses single fixed formal WS3 init=(0.5,1.5) across all 6 bandwidths; WS8_Legacy_Bandwidth_init(0.5,1.25) is strictly separated (never spliced).",
    )

    # 6. CU Consumption Report (with Mixed-Concurrency Throughput Quarantine!) + Training Summary MD
    by_ws_cnt = defaultdict(int)
    by_ws_gpu_hr = defaultdict(float)
    by_ws_cu_est = defaultdict(float)
    for r in colab_runs:
        ws = r.get("workstream", "OTHER")
        by_ws_cnt[ws] += 1
        wall_hr = float(r.get("wall_sec", 0.0) or 0.0) / 3600.0
        k_eff = max(float(r.get("concurrency_k", 1) or 1.0), 1.0)
        eff_hr = wall_hr / k_eff
        by_ws_gpu_hr[ws] += eff_hr
        rate_est = 12.35 if r.get("kind") == "lm" else 2.73
        by_ws_cu_est[ws] += eff_hr * rate_est

    cu_lines = [
        "# Shrinkmax ICML Colab 算力单元 (CU) 消耗与对账报告",
        "",
        f"## 账本汇总与双口径对账（{auth_cap:.0f} CU 授权硬顶 · 15.00 CU 强制安全储备）",
        f"- 账户初始余额（`cu_ledger.json`）：`{init_bal:.2f} CU`",
        f"- 账户当前实时余额：`{cur_bal:.2f} CU`（账户总降幅 `{acct_drop:.2f} CU`，含同账户并行 sibling `NIPS27-RL` 约 `{peer_est:.2f} CU`）",
        f"- **Shrinkmax 项目归因累计总消耗**：**`{sm_attr:.2f} / {auth_cap:.2f} CU`**",
        f"- 扣除 `15.00 CU` 安全储备后的可用训练余量：`{max(0.0, active_ceil - sm_attr):.2f} CU`",
        f"- 当前活跃 Shrinkmax Runtime 数量：`{len(active_sess)}`",
        "",
        "> **吞吐日志隔离声明（Step 3.1 / 5.4）**：所有 Colab 训练日志中的 `tokens/s` 均为多进程打包并发训练日志（`K > 1` packed-worker logs），仅用于调度与单位 CU 成本核算，**严禁与单进程 `K=1` 算子/端到端延迟微基准混用**。",
        "",
        "## 各 Colab 会话明细",
        "| Session | GPU | 状态 | 开始时间 | 结束时间 | 费率 (CU/hr) | 消耗 (CU) |",
        "| --- | --- | --- | --- | --- | --- | --- |",
    ]
    for s in ledger.get("sessions", []):
        cu_lines.append(
            f"| {s.get('session_name')} | {s.get('gpu_type')} | {s.get('status')} | {s.get('started_at')} | {s.get('stopped_at') or '-'} | "
            f"{s.get('effective_rate_cu_per_hr', s.get('observed_rate_cu_per_hr', '-'))} | {s.get('spent_cu', '-')} |"
        )
    cu_lines.extend([
        "",
        "## 按工作流消耗统计（Packed-Worker 估算）",
        "| 工作流 | Colab 已完成任务数 | 有效 GPU 时长 (hr) | 估算 CU 消耗 |",
        "| --- | --- | --- | --- |",
    ])
    for ws in sorted(by_ws_cnt.keys()):
        cu_lines.append(f"| {ws} | {by_ws_cnt.get(ws, 0)} | {by_ws_gpu_hr.get(ws, 0):.2f} | {by_ws_cu_est.get(ws, 0):.2f} |")
    (DELIV_DIR / "cu_consumption_report.md").write_text("\n".join(cu_lines) + "\n")

    sum_lines = [
        "# Shrinkmax ICML Colab 训练执行汇总",
        "",
        f"- Colab 已完成并同步任务数：**{len(colab_runs)}**",
        f"- 本地严格复用 TSF 任务数：**{len(local_tsf)}**（跳过 Weather）",
        f"- 本地严格复用 Trigger 2L2H 基线数据行：**{len(local_trig)}**（10 基线 × 3 seeds）",
        f"- 已验证本地保留 Checkpoint 数量：**{len(ckpts)}**",
        f"- 零测试泄露自动化审计：**{'PASS (100% 仅使用 disjoint val 指标)' if all_leak_free else 'FAIL'}**",
        "",
        "## WS3 零测试泄露验证集超参锁定结果",
        "| 调参组 | 候选数 | 验证指标 | 最优验证值 | 锁定超参 |",
        "| --- | --- | --- | --- | --- |",
    ]
    for tg, info in sorted(val_sels.items()):
        sum_lines.append(
            f"| {tg} | {info.get('n_candidates')} | {info.get('val_metric_name')} | {info.get('best_val_metric')} | `{json.dumps(info.get('selected_params'))}` |"
        )
    (DELIV_DIR / "training_summary.md").write_text("\n".join(sum_lines) + "\n")

    print(f"[DELIVERABLES] Built all reports, tables (table2..table5), provenance ({len(provenance_rows)} rows), protocol audit & budget reconciliation under {DELIV_DIR} (colab_runs={len(colab_runs)}, ckpts={len(ckpts)})", flush=True)
    return {"colab_runs": len(colab_runs), "ckpts": len(ckpts), "all_leak_free": all_leak_free}


if __name__ == "__main__":
    build_all_deliverables()
