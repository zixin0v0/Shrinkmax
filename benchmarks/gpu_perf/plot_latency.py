"""Paper-style 1x3 latency & memory figure: (a) forward, (b) backward, (c) peak memory vs N."""
from __future__ import annotations

import argparse
import os

os.environ.setdefault("MPLCONFIGDIR", "/tmp/matplotlib-shrinkmax")

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

STYLE = {
    "softmax": ("Softmax (PyTorch)", "#4d4d4d", "s", "-"),
    "shrinkmax_triton_a2": (r"Shrinkmax $\alpha=2.0$ (Triton)", "#d81b60", "o", "-"),
    "shrinkmax_triton_a1": (r"Shrinkmax $\alpha=1.0$ (Triton)", "#1f5fbf", "D", "-"),
    "shrinkmax_triton_a05": (r"Shrinkmax $\alpha=0.5$ (Triton)", "#2e7d32", "^", "-"),
    "shrinkmax_scan_a2": (r"Shrinkmax $\alpha=2.0$ (PyTorch Scan)", "#e08214", "v", "--"),
    "shrinkmax_ref_a2": (r"Shrinkmax $\alpha=2.0$ (PyTorch Ref)", "#6a1b9a", "x", ":"),
}

PANELS = [
    ("fwd", "Forward latency (ms)", "(a) Forward"),
    ("bwd", "Backward latency (ms)", "(b) Backward"),
    ("mem", "Peak memory, fwd+bwd (MiB)", "(c) Memory"),
]


def setup_style() -> None:
    plt.rcParams.update(
        {
            "font.family": "serif",
            "font.serif": ["Times New Roman", "Nimbus Roman", "Times", "DejaVu Serif"],
            "mathtext.fontset": "stix",
            "font.size": 8,
            "axes.labelsize": 8,
            "axes.titlesize": 8.5,
            "xtick.labelsize": 7,
            "ytick.labelsize": 7,
            "legend.fontsize": 6.8,
            "axes.linewidth": 0.6,
            "lines.linewidth": 1.2,
            "lines.markersize": 3.5,
            "xtick.direction": "in",
            "ytick.direction": "in",
            "xtick.major.width": 0.6,
            "ytick.major.width": 0.6,
            "pdf.fonttype": 42,
            "svg.fonttype": "none",
        }
    )


def main(args: argparse.Namespace) -> None:
    setup_style()
    df = pd.read_csv(args.csv)
    sel = df[df["rows"] == args.rows]

    fig, axs = plt.subplots(1, 3, figsize=(args.width, args.height), constrained_layout=True)
    ns = sorted(sel["N"].unique())

    for ax, (metric, ylabel, tag) in zip(axs, PANELS):
        d = sel[sel["metric"] == metric]
        for prov, (label, color, marker, ls) in STYLE.items():
            g = d[d["provider"] == prov].sort_values("N")
            if g.empty:
                continue
            ok = g[g["status"] == "ok"]
            ax.plot(
                ok["N"],
                ok["p50"],
                ls,
                color=color,
                marker=marker,
                label=label,
                mfc="white" if not prov.startswith("shrinkmax_triton") else color,
                mew=0.9,
            )
            if metric != "mem":
                ax.fill_between(ok["N"], ok["p20"], ok["p80"], color=color, alpha=0.14, lw=0)
            oom = g[g["status"] == "oom"]
            if not oom.empty:
                first_oom_n = oom["N"].min()
                ax.annotate(
                    "OOM",
                    (first_oom_n, 0.94),
                    xycoords=("data", "axes fraction"),
                    ha="center",
                    va="top",
                    fontsize=6.2,
                    color=color,
                    fontweight="bold",
                )
        ax.set_xscale("log", base=2)
        ax.set_yscale("log")
        ax.set_xticks(ns, [str(int(n)) for n in ns], rotation=45)
        ax.minorticks_off()
        ax.set_xlabel("Row width $N$")
        ax.set_ylabel(ylabel)
        ax.set_title(tag, loc="left")
        ax.grid(alpha=0.25, lw=0.4, which="major")

    handles, labels = axs[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="outside upper center", ncol=3, frameon=False)
    for ext in ("pdf", "svg", "png"):
        fig.savefig(f"{args.out}.{ext}", dpi=300 if ext == "png" else None)
    plt.close(fig)
    print(f"wrote {args.out}.pdf/.svg/.png (rows={args.rows})")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--csv", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--rows", type=int, default=4096)
    p.add_argument("--width", type=float, default=7.6)
    p.add_argument("--height", type=float, default=2.7)
    main(p.parse_args())
