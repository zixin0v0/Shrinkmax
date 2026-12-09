"""EXP-D2 Aggregation: Merge core attribution and h/init sensitivity across EXP-A3, EXP-L1 (60M), EXP-T1 (ETTh2)."""
from __future__ import annotations

import csv
import json
import math
import sys
from pathlib import Path
from typing import Any

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT / "reproduction" / "algorithmic"))
from common import CSV_FIELDNAMES  # noqa: E402

ANALYSIS_DIR = REPO_ROOT / "results" / "model_analysis"
CORE_METHODS = {"shrinkmax_learnable", "tsallis1d_temp", "tsallis1d", "shrinkmax_uncomp", "fixed_contraction"}


def _summarize(rows: list[dict[str, object]]) -> list[dict[str, object]]:
    groups: dict[tuple[object, ...], list[float]] = {}
    for r in rows:
        k = (r["exp_id"], r["task"], r["subtask"], r["backbone"], r["normalizer"], r["param_count_per_head"], r["metric_name"])
        groups.setdefault(k, []).append(float(r["metric_value"]))
    return [
        {
            "exp_id": k[0], "task": k[1], "subtask": k[2], "backbone": k[3],
            "normalizer": k[4], "param_count_per_head": k[5], "metric_name": k[6],
            "mean": float(np.mean(v)),
            "std": float(np.std(v, ddof=1)) if len(v) > 1 else 0.0,
            "n_seeds": len(v),
        }
        for k, v in groups.items()
    ]


def main() -> None:
    ANALYSIS_DIR.mkdir(parents=True, exist_ok=True)
    ablation_rows: list[dict[str, object]] = []
    sweep_rows: list[dict[str, object]] = []

    # 1. EXP-A3 Histogram Counting
    a3_csv = REPO_ROOT / "results" / "algorithmic" / "histogram_counting.csv"
    if a3_csv.exists():
        with a3_csv.open("r") as f:
            for r in csv.DictReader(f):
                norm = r["normalizer"]
                if norm in CORE_METHODS:
                    ablation_rows.append({**r, "exp_id": "EXP-D2"})
                if norm == "shrinkmax_learnable":
                    sweep_rows.append({**r, "exp_id": "EXP-D2", "normalizer": "shrinkmax_learnable_h0.5"})
                    sweep_rows.append({**r, "exp_id": "EXP-D2", "normalizer": "shrinkmax_learnable_init_0.5_1.25"})

    a3_sw_csv = REPO_ROOT / "results" / "algorithmic" / "histogram_d2_sweeps.csv"
    if a3_sw_csv.exists():
        with a3_sw_csv.open("r") as f:
            for r in csv.DictReader(f):
                sweep_rows.append({**r, "exp_id": "EXP-D2"})

    # 2. EXP-L1 60M LM
    lm60_csv = REPO_ROOT / "results" / "lm" / "lm_60m_ablations.csv"
    if lm60_csv.exists():
        with lm60_csv.open("r") as f:
            for r in csv.DictReader(f):
                norm = r["normalizer"]
                if norm in CORE_METHODS:
                    ablation_rows.append({**r, "exp_id": "EXP-D2"})
                    if norm == "shrinkmax_learnable":
                        sweep_rows.append({**r, "exp_id": "EXP-D2", "normalizer": "shrinkmax_learnable_h0.5"})
                        sweep_rows.append({**r, "exp_id": "EXP-D2", "normalizer": "shrinkmax_learnable_init_0.5_1.25"})
                elif "_h" in norm or "_init_" in norm:
                    sweep_rows.append({**r, "exp_id": "EXP-D2"})

    # 3. EXP-T1 ETTh2 (Transformer + PatchTST)
    tsf_ledger = REPO_ROOT / "reproduction" / "forecasting" / "results" / "tsf_runs.jsonl"
    if tsf_ledger.exists():
        for line in tsf_ledger.read_text().splitlines():
            if not line.strip():
                continue
            r: dict[str, Any] = json.loads(line)
            if r.get("dataset") != "ETTh2":
                continue
            bb = str(r["backbone"])
            pl = int(r["pred_len"])
            lbl = str(r["normalizer_label"])
            seed = int(r["seed"])
            # Core attribution methods on Transformer (H=96,336) and PatchTST (H=96..720)
            is_core = lbl in CORE_METHODS and (bb == "PatchTST" or (bb == "Transformer" and pl in (96, 336)))
            is_sweep = ("_h" in lbl or "_init_" in lbl or lbl == "shrinkmax_learnable") and (
                bb == "PatchTST" or (bb == "Transformer" and pl in (96, 336))
            )
            for mname in ("mse", "mae"):
                val = float(r[mname])
                assert math.isfinite(val)
                row = {
                    "exp_id": "EXP-D2",
                    "task": "forecasting_etth2",
                    "subtask": f"ETTh2_H{pl}",
                    "backbone": bb,
                    "normalizer": lbl,
                    "param_count_per_head": r["param_count_per_head"],
                    "seed": seed,
                    "metric_name": mname,
                    "metric_value": val,
                    "train_tokens_or_epochs": f"{r['epochs']}ep",
                    "tokens_per_sec": r["avg_sec_per_epoch"],
                    "peak_vram_gib": r["peak_vram_gib"] if r["peak_vram_gib"] is not None else "",
                    "checkpoint_path": "",
                }
                if is_core:
                    ablation_rows.append(row)
                if is_sweep:
                    if lbl == "shrinkmax_learnable":
                        sweep_rows.append({**row, "normalizer": "shrinkmax_learnable_h0.25"})
                        sweep_rows.append({**row, "normalizer": "shrinkmax_learnable_init_0.5_1.25"})
                    else:
                        sweep_rows.append(row)

    # Save CSVs
    with (ANALYSIS_DIR / "ablations.csv").open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=CSV_FIELDNAMES)
        w.writeheader()
        w.writerows(ablation_rows)

    ab_summary = _summarize(ablation_rows)
    with (ANALYSIS_DIR / "ablations_summary.csv").open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["exp_id", "task", "subtask", "backbone", "normalizer", "param_count_per_head", "metric_name", "mean", "std", "n_seeds"])
        w.writeheader()
        w.writerows(ab_summary)

    with (ANALYSIS_DIR / "h_sensitivity_e2e.csv").open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=CSV_FIELDNAMES)
        w.writeheader()
        w.writerows(sweep_rows)

    sw_summary = _summarize(sweep_rows)
    (ANALYSIS_DIR / "ablations.json").write_text(
        json.dumps({"ablations": ablation_rows, "ablations_summary": ab_summary, "sweeps": sweep_rows, "sweeps_summary": sw_summary}, indent=2)
    )
    print(f"Aggregated EXP-D2: {len(ablation_rows)} core rows, {len(sweep_rows)} sweep rows -> {ANALYSIS_DIR}")


if __name__ == "__main__":
    main()
