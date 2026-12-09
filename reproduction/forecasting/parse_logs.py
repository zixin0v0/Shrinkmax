"""Parse Time-Series-Library forecasting logs into structured CSV and JSON summaries."""
from __future__ import annotations

import csv
import json
import re
from pathlib import Path


CASE_RE = re.compile(
    r"=== Running (?P<backbone>\S+) (?P<dataset>\S+) \| pred_len=(?P<pred_len>\d+) \| normalizer=(?P<normalizer>\S+) \| lr=(?P<lr>[^\s|]+)(?: \| (?P<extra>.+?))? ==="
)
METRIC_RE = re.compile(r"mse:([0-9eE.+\-]+),\s*mae:([0-9eE.+\-]+)")


def parse_log(path: Path) -> list[dict[str, object]]:
    rows: list[dict[str, object]] = []
    cur: dict[str, object] | None = None
    for line in path.read_text(errors="replace").splitlines():
        m_case = CASE_RE.search(line)
        if m_case:
            cur = {
                "backbone": m_case.group("backbone"),
                "dataset": m_case.group("dataset"),
                "pred_len": int(m_case.group("pred_len")),
                "normalizer": m_case.group("normalizer"),
                "lr": m_case.group("lr"),
                "params": (m_case.group("extra") or "").strip(),
            }
            continue
        if cur is not None:
            m_met = METRIC_RE.search(line)
            if m_met:
                rows.append(
                    {
                        **cur,
                        "mse": float(m_met.group(1)),
                        "mae": float(m_met.group(2)),
                    }
                )
                cur = None
    return rows


def main() -> None:
    root = Path(__file__).resolve().parent
    log_dir = root / "logs"
    out_dir = root / "results"
    out_dir.mkdir(parents=True, exist_ok=True)

    all_rows: list[dict[str, object]] = []
    for log_name in ("run_transformer_etth2.log", "run_patchtst_etth2.log", "run_timebridge_pems04.log"):
        p = log_dir / log_name
        if p.exists():
            all_rows.extend(parse_log(p))

    if not all_rows:
        print("No forecasting logs found.")
        return

    csv_path = out_dir / "summary.csv"
    with csv_path.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(all_rows[0].keys()))
        writer.writeheader()
        writer.writerows(all_rows)

    # Compute per-(backbone, dataset, normalizer_label) averages
    grouped: dict[tuple[str, str, str], list[dict[str, object]]] = {}
    for r in all_rows:
        label = f"{r['normalizer']}({r['params']})" if r["params"] else str(r["normalizer"])
        # Collapse horizon-specific diffmax alpha into family label for average comparison
        if r["normalizer"] == "diffmax":
            family = "diffmax"
        elif r["normalizer"] == "shrinkmax":
            if "alpha=1.0" in str(r["params"]):
                family = "shrinkmax_exp(a=1.0)"
            elif "alpha=2.0" in str(r["params"]):
                family = "shrinkmax_sparse(a=2.0)"
            else:
                family = "shrinkmax_diffuse"
        else:
            family = str(r["normalizer"])
        r["family"] = family
        grouped.setdefault((str(r["backbone"]), str(r["dataset"]), family), []).append(r)

    averages = []
    for (bb, ds, fam), items in grouped.items():
        averages.append(
            {
                "backbone": bb,
                "dataset": ds,
                "family": fam,
                "num_horizons": len(items),
                "avg_mse": sum(float(x["mse"]) for x in items) / len(items),
                "avg_mae": sum(float(x["mae"]) for x in items) / len(items),
            }
        )

    summary = {"runs": all_rows, "averages": averages}
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2))
    print(f"Parsed {len(all_rows)} runs -> {csv_path}")
    for avg in averages:
        print(
            f"  {avg['backbone']:10s} | {avg['dataset']:6s} | {avg['family']:22s} | "
            f"n={avg['num_horizons']} | avg_mse={avg['avg_mse']:.4f} | avg_mae={avg['avg_mae']:.4f}"
        )


if __name__ == "__main__":
    main()
