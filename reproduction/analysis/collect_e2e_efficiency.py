"""EXP-D3b: Aggregate end-to-end training throughput and peak VRAM across EXP-L1, EXP-N1, EXP-T1 & GPU microbenchmarks."""
from __future__ import annotations

import csv
import json
from pathlib import Path
from typing import Any

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[2]
ANALYSIS_DIR = REPO_ROOT / "results" / "model_analysis"


def main() -> None:
    ANALYSIS_DIR.mkdir(parents=True, exist_ok=True)
    rows: list[dict[str, Any]] = []

    # 1. EXP-L1 124M LM runs
    lm_runs_dir = REPO_ROOT / "results" / "lm" / "runs"
    if lm_runs_dir.exists():
        for p in sorted(lm_runs_dir.glob("lm_124m_*.json")):
            d = json.loads(p.read_text())
            rows.append(
                {
                    "exp_id": "EXP-D3",
                    "domain": "EXP-L1_LM_124M",
                    "backbone": "LM-124M (N=512)",
                    "normalizer": d["normalizer"],
                    "param_count_per_head": d.get("param_count_per_head", 0),
                    "seed": d.get("seed", 2021),
                    "throughput_value": d["tokens_per_sec_per_gpu"],
                    "throughput_unit": "tok/s",
                    "peak_vram_gib": d["peak_vram_gib"],
                    "budget": f"{int(d.get('total_tokens', 40000000))//1_000_000}M_tok",
                }
            )

    # 2. EXP-N1 ModernBERT Uptraining runs
    nlp_sum = REPO_ROOT / "results" / "nlp" / "uptrain_summary.json"
    if nlp_sum.exists():
        for d in json.loads(nlp_sum.read_text()).get("runs", []):
            rows.append(
                {
                    "exp_id": "EXP-D3",
                    "domain": "EXP-N1_ModernBERT_Uptrain",
                    "backbone": "ModernBERT-base (N=512)",
                    "normalizer": d["normalizer"],
                    "param_count_per_head": d.get("param_count_per_head", 0),
                    "seed": d.get("seed", 2021),
                    "throughput_value": d["tokens_per_sec_per_gpu"],
                    "throughput_unit": "tok/s",
                    "peak_vram_gib": d["peak_vram_gib"],
                    "budget": f"{int(d.get('total_tokens', 16000000))//1_000_000}M_tok",
                }
            )

    # 3. EXP-T1 Forecasting runs (aggregated per backbone x dataset x normalizer)
    tsf_ledger = REPO_ROOT / "reproduction" / "forecasting" / "results" / "tsf_runs.jsonl"
    if tsf_ledger.exists():
        grp: dict[tuple[str, str, str], list[dict[str, Any]]] = {}
        for line in tsf_ledger.read_text().splitlines():
            if not line.strip():
                continue
            r = json.loads(line)
            if r.get("domain", "main") != "main":
                continue
            grp.setdefault((r["backbone"], r["dataset"], r["normalizer_label"]), []).append(r)
        for (bb, ds, norm), items in sorted(grp.items()):
            ep_secs = [float(x["avg_sec_per_epoch"]) for x in items if x.get("avg_sec_per_epoch")]
            vrams = [float(x["peak_vram_gib"]) for x in items if x.get("peak_vram_gib") is not None]
            rows.append(
                {
                    "exp_id": "EXP-D3",
                    "domain": f"EXP-T1_{ds}",
                    "backbone": bb,
                    "normalizer": norm,
                    "param_count_per_head": items[0].get("param_count_per_head", 0),
                    "seed": "multi",
                    "throughput_value": round(float(np.mean(ep_secs)), 3) if ep_secs else 0.0,
                    "throughput_unit": "sec/epoch",
                    "peak_vram_gib": round(float(np.max(vrams)), 4) if vrams else "",
                    "budget": f"n_runs={len(items)}",
                }
            )

    # 4. Micro-benchmark summary reference from EXP-D3a
    micro_summary = {}
    gpu_perf_dir = REPO_ROOT / "benchmarks" / "results" / "gpu_perf" / "rtx3090"
    if not gpu_perf_dir.exists():
        gpu_perf_dir = REPO_ROOT / "benchmarks" / "results" / "gpu_perf"
    for p in sorted(gpu_perf_dir.rglob("*.csv")):
        micro_summary[str(p.relative_to(REPO_ROOT))] = True

    fieldnames = [
        "exp_id", "domain", "backbone", "normalizer", "param_count_per_head",
        "seed", "throughput_value", "throughput_unit", "peak_vram_gib", "budget",
    ]
    out_csv = ANALYSIS_DIR / "e2e_efficiency.csv"
    with out_csv.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fieldnames)
        w.writeheader()
        w.writerows(rows)

    (ANALYSIS_DIR / "e2e_efficiency.json").write_text(
        json.dumps({"e2e_runs": rows, "micro_benchmark_files": sorted(micro_summary.keys())}, indent=2)
    )
    print(f"Saved {len(rows)} E2E efficiency rows -> {out_csv}")


if __name__ == "__main__":
    main()
