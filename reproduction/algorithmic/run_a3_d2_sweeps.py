"""Run EXP-D2 bandwidth (h) and initialization sweeps on EXP-A3 (Histogram Counting)."""
from __future__ import annotations

import argparse
import csv
import json
import subprocess
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
ALG_DIR = Path(__file__).resolve().parent
PYTHON_BIN = str(REPO_ROOT / ".venv" / "bin" / "python")
RESULTS_DIR = REPO_ROOT / "results" / "algorithmic"


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--seeds", type=int, nargs="*", default=[2021, 2022, 2023])
    args = p.parse_args()

    sweeps = [
        ("h0.1", 0.1, 0.5, 1.25),
        ("h0.25", 0.25, 0.5, 1.25),
        ("h1.0", 1.0, 0.5, 1.25),
        ("h2.0", 2.0, 0.5, 1.25),
        ("init_0.05_1.0", 0.5, 0.05, 1.0),
        ("init_0.5_1.0", 0.5, 0.5, 1.0),
        ("init_0.5_1.5", 0.5, 0.5, 1.5),
    ]

    all_rows = []
    for tag, h_val, ib, ia in sweeps:
        prefix = f"histogram_d2_{tag}"
        csv_path = RESULTS_DIR / f"{prefix}.csv"
        if csv_path.exists():
            print(f"[SKIP] EXP-A3 sweep {tag} already complete: {csv_path}", flush=True)
        else:
            cmd = [
                PYTHON_BIN,
                "-u",
                str(ALG_DIR / "run_histogram_counting.py"),
                "--methods", "shrinkmax_learnable",
                "--seeds", *[str(s) for s in args.seeds],
                "--h", str(h_val),
                "--init_beta", str(ib),
                "--init_alpha", str(ia),
                "--label_override", f"shrinkmax_learnable_{tag}",
                "--no_save_ckpt",
                "--out_prefix", prefix,
            ]
            print(f"=== [EXP-D2 Histogram] Running {tag} (h={h_val}, init=({ib},{ia})) ===", flush=True)
            subprocess.run(cmd, cwd=str(ALG_DIR), check=True)
        with csv_path.open("r") as f:
            all_rows.extend(list(csv.DictReader(f)))

    merged_csv = RESULTS_DIR / "histogram_d2_sweeps.csv"
    if all_rows:
        with merged_csv.open("w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(all_rows[0].keys()))
            w.writeheader()
            w.writerows(all_rows)
        (RESULTS_DIR / "histogram_d2_sweeps.json").write_text(json.dumps({"rows": all_rows}, indent=2))
    print(f"Merged {len(all_rows)} rows -> {merged_csv}")


if __name__ == "__main__":
    main()
