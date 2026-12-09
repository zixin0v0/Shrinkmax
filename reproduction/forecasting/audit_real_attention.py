"""Audit real pre-softmax attention logit geometry on trained Softmax baselines and calibrate Shrinkmax bandwidth h."""
from __future__ import annotations

import argparse
import json
import os
import re
import shutil
import subprocess
import sys
import time
from pathlib import Path

os.environ.setdefault("MPLCONFIGDIR", "/tmp/matplotlib-shrinkmax")

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch

from shrinkmax import shrinkmax, tsallis_normalize
from shrinkmax.backends.kernel import flattop_kernel


H_GRID = [0.1, 0.25, 0.5, 1.0, 2.0, 4.0]


def _default_tslib_root() -> Path:
    repo_parent = Path(__file__).resolve().parents[3]
    for name in ("Time-Series-Library-shrinkmax", "Time-Series-Library", "Time-Series-Library-diffmax"):
        cand = repo_parent / name
        if (cand / "run.py").is_file():
            return cand
    raise FileNotFoundError("Could not locate Time-Series-Library directory.")


def _train_softmax_baseline(
    tslib_root: Path,
    python_bin: str,
    ckpt_root: Path,
    cli_args: list[str],
) -> tuple[str, dict[str, float]]:
    cmd = [
        python_bin,
        "-u",
        "run.py",
        *cli_args,
        "--normalizer",
        "softmax",
        "--checkpoints",
        str(ckpt_root),
        "--keep_checkpoints",
    ]
    env = os.environ.copy()
    env.setdefault("OMP_NUM_THREADS", "1")
    env.setdefault("MKL_NUM_THREADS", "1")
    proc = subprocess.run(cmd, cwd=str(tslib_root), env=env, capture_output=True, text=True, check=True)
    out = proc.stdout + "\n" + proc.stderr
    m_set = re.search(r"start training : ([^\s>]+)", out)
    if not m_set:
        raise RuntimeError(f"Could not parse setting from run.py output:\n{out[-1500:]}")
    setting = m_set.group(1)
    m_res = re.findall(r"mse:([0-9eE.+\-]+),\s*mae:([0-9eE.+\-]+)", out)
    metrics = {"test_mse": float(m_res[-1][0]), "test_mae": float(m_res[-1][1])} if m_res else {}
    return setting, metrics


def _build_tslib_args(tslib_root: Path, cli_args: list[str]):
    """Parse exact run.py argparse defaults for a given CLI list."""
    run_src = (tslib_root / "run.py").read_text()
    # Extract the argparse block cleanly by executing parser setup up to parse_args()
    marker = "    args = parser.parse_args()"
    idx = run_src.index(marker)
    head = run_src[:idx] + "\n    return parser\n"
    # Wrap inside a function to extract parser without executing __main__ training
    lines = run_src[:idx].splitlines()
    # Strip `if __name__ == '__main__':` and unindent 4 spaces
    fn_lines = ["def _make_parser():"]
    in_main = False
    for line in lines:
        if line.startswith("if __name__ == '__main__':"):
            in_main = True
            continue
        if in_main:
            fn_lines.append(line)
        else:
            fn_lines.insert(len(fn_lines) - 1 if in_main else 0, line)
    ns: dict[str, object] = {}
    code = "\n".join([l for l in lines if not l.startswith("if __name__")] )
    # Simpler: replace `if __name__ == '__main__':` with `def _make_parser():` and indent-preserving return
    patched = run_src[:idx].replace("if __name__ == '__main__':", "def _make_parser():") + "\n    return parser\n"
    exec(compile(patched, str(tslib_root / "run.py"), "exec"), ns)
    parser = ns["_make_parser"]()
    args = parser.parse_args(cli_args)
    args.device = torch.device(f"cuda:{args.gpu}" if torch.cuda.is_available() and args.use_gpu else "cpu")
    return args


def _capture_val_logits(
    tslib_root: Path,
    ckpt_root: Path,
    setting: str,
    cli_args: list[str],
    max_batches: int = 32,
    max_rows_per_site: int = 6000,
) -> dict[str, list[torch.Tensor]]:
    orig_cwd = os.getcwd()
    if str(tslib_root) not in sys.path:
        sys.path.insert(0, str(tslib_root))
    os.chdir(str(tslib_root))
    try:
        from exp.exp_long_term_forecasting import Exp_Long_Term_Forecast
        from layers.SelfAttention_Family import FullAttention
        from layers.TimeBridge_layers import ResAttention

        args = _build_tslib_args(tslib_root, [*cli_args, "--normalizer", "softmax", "--checkpoints", str(ckpt_root)])
        exp = Exp_Long_Term_Forecast(args)
        ckpt_path = ckpt_root / setting / "checkpoint.pth"
        exp.model.load_state_dict(torch.load(ckpt_path, map_location=exp.device, weights_only=True))
        exp.model.eval()

        captured: dict[str, list[torch.Tensor]] = {}
        row_counts: dict[str, int] = {}
        orig_methods: list[tuple[object, object]] = []

        def wrap_module(mod: object, site_name: str) -> None:
            orig_fn = mod._normalize
            orig_methods.append((mod, orig_fn))

            def hooked(scores: torch.Tensor) -> torch.Tensor:
                if row_counts.get(site_name, 0) < max_rows_per_site:
                    s2 = scores.detach().reshape(-1, scores.shape[-1])
                    take = min(512, s2.shape[0], max_rows_per_site - row_counts.get(site_name, 0))
                    if take > 0:
                        idx = torch.linspace(0, s2.shape[0] - 1, take, dtype=torch.long, device=s2.device)
                        captured.setdefault(site_name, []).append(s2[idx].cpu())
                        row_counts[site_name] = row_counts.get(site_name, 0) + take
                return orig_fn(scores)

            mod._normalize = hooked

        for name, mod in exp.model.named_modules():
            if isinstance(mod, FullAttention):
                site = getattr(mod, "attention_site", "generic")
                wrap_module(mod, site if site != "generic" else "encoder")
            elif isinstance(mod, ResAttention):
                if "attn_layers." in name:
                    if "attn_layers.0." in name:
                        site = "int_attn"
                    elif "attn_layers.1." in name:
                        site = "patch_sampling"
                    else:
                        site = "coint_attn"
                    wrap_module(mod, site)

        _, val_loader = exp._get_data(flag="val")
        with torch.no_grad():
            for b_idx, (batch_x, batch_y, batch_x_mark, batch_y_mark) in enumerate(val_loader):
                if b_idx >= max_batches:
                    break
                batch_x = batch_x.float().to(exp.device)
                batch_y = batch_y.float()
                batch_x_mark = batch_x_mark.float().to(exp.device)
                batch_y_mark = batch_y_mark.float().to(exp.device)
                dec_inp = torch.zeros_like(batch_y[:, -args.pred_len :, :]).float()
                dec_inp = torch.cat([batch_y[:, : args.label_len, :], dec_inp], dim=1).float().to(exp.device)
                exp.model(batch_x, batch_x_mark, dec_inp, batch_y_mark)

        for mod, orig_fn in orig_methods:
            mod._normalize = orig_fn
        del exp
        torch.cuda.empty_cache()
        return captured
    finally:
        os.chdir(orig_cwd)


def _analyze_site_logits(rows_list: list[torch.Tensor], dm_alpha: float) -> dict[str, object]:
    device = "cuda" if torch.cuda.is_available() else "cpu"
    s_all = torch.cat(rows_list, dim=0).to(device=device, dtype=torch.float32)
    N = s_all.shape[-1]

    valid_mask = s_all > -1e30
    n_valid = valid_mask.sum(dim=-1)
    keep = n_valid >= 4
    s_all = s_all[keep]
    valid_mask = valid_mask[keep]
    n_valid = n_valid[keep]

    stds, iqrs, spans, top_gaps, adj_meds, sink_2iqr, sm_dom50 = [], [], [], [], [], [], []
    # Process row-wise accurately (fast vectorized on GPU when no masks, per-valid-count otherwise)
    s_cpu = s_all.cpu()
    vm_cpu = valid_mask.cpu()
    for i in range(s_cpu.shape[0]):
        row = s_cpu[i, vm_cpu[i]]
        rs, _ = torch.sort(row, descending=True)
        stds.append(float(row.std(unbiased=False).item()))
        q75, q25 = torch.quantile(row, torch.tensor([0.75, 0.25])).tolist()
        iqr = q75 - q25
        iqrs.append(iqr)
        spans.append(float((rs[0] - rs[-1]).item()))
        gap = float((rs[0] - rs[1]).item())
        top_gaps.append(gap)
        diffs = rs[:-1] - rs[1:]
        adj_meds.append(float(diffs.median().item()))
        sink_2iqr.append(1.0 if gap > 2.0 * max(iqr, 1e-8) else 0.0)
        p_sm = torch.softmax(row, dim=-1)
        sm_dom50.append(1.0 if float(p_sm.max().item()) > 0.5 else 0.0)

    # Local multiplicity n_h across H_GRID using flattop_kernel (chunked to stay O(chunk * N^2) memory)
    nh_stats: dict[str, dict[str, float]] = {}
    chunk_sz = 256
    for h_val in H_GRID:
        nh_valid_chunks = []
        nh_top_chunks = []
        for start in range(0, s_all.shape[0], chunk_sz):
            end = min(start + chunk_sz, s_all.shape[0])
            sc = s_all[start:end]
            vm = valid_mask[start:end]
            s_safe = torch.where(vm, sc, torch.zeros_like(sc))
            pair_mask = vm.unsqueeze(-1) & vm.unsqueeze(-2)
            diff = s_safe.unsqueeze(-1) - s_safe.unsqueeze(-2)
            K = torch.where(pair_mask, flattop_kernel(diff / h_val), torch.zeros_like(diff))
            nh = K.sum(dim=-1)
            nh_valid_chunks.append(nh[vm])
            s_max_idx = torch.where(vm, sc, torch.full_like(sc, float("-inf"))).argmax(dim=-1, keepdim=True)
            nh_top_chunks.append(torch.gather(nh, 1, s_max_idx).squeeze(-1))
        nh_valid = torch.cat(nh_valid_chunks, dim=0)
        nh_top = torch.cat(nh_top_chunks, dim=0)
        nh_stats[str(h_val)] = {
            "median_nh": float(nh_valid.median().item()),
            "mean_nh": float(nh_valid.mean().item()),
            "frac_nh_ge_2": float((nh_valid >= 2.0).float().mean().item()),
            "frac_top_nh_ge_2": float((nh_top >= 2.0).float().mean().item()),
            "frac_top_nh_ge_4": float((nh_top >= 4.0).float().mean().item()),
        }

    # Select calibrated h* from {0.25, 0.5, 1.0, 2.0}: target median_nh in [2.0, 0.4 * median_N]
    med_n = float(n_valid.float().median().item())
    cands = [0.25, 0.5, 1.0, 2.0]
    feasible = [
        hc for hc in cands if 2.0 <= nh_stats[str(hc)]["median_nh"] <= max(2.5, 0.4 * med_n)
    ]
    if feasible:
        target_nh = min(max(3.0, 0.2 * med_n), 6.0)
        h_star = min(feasible, key=lambda hc: abs(nh_stats[str(hc)]["median_nh"] - target_nh))
    else:
        h_star = min(cands, key=lambda hc: abs(nh_stats[str(hc)]["median_nh"] - min(4.0, 0.25 * med_n)))

    # Post-normalization operator comparison on real logits at h_star
    op_stats: dict[str, dict[str, float]] = {}
    with torch.no_grad():
        ops = {
            "Softmax": tsallis_normalize(s_all, alpha=1.0),
            f"Diffmax(a={dm_alpha})": tsallis_normalize(s_all, alpha=dm_alpha),
            "Sparsemax": tsallis_normalize(s_all, alpha=2.0),
            f"Shrinkmax(0.5,1.0,h={h_star})": shrinkmax(s_all, beta=0.5, alpha=1.0, h=h_star),
            f"Shrinkmax(0.5,2.0,h={h_star})": shrinkmax(s_all, beta=0.5, alpha=2.0, h=h_star),
        }
        for op_name, p in ops.items():
            p_v = torch.where(valid_mask, p, torch.zeros_like(p))
            meff = 1.0 / (p_v * p_v).sum(dim=-1).clamp(min=1e-12)
            meff_ratio = meff / n_valid.float()
            zero_frac = ((p_v == 0.0) & valid_mask).float().sum() / valid_mask.float().sum()
            top1 = p_v.max(dim=-1).values
            ent = -(torch.where(p_v > 1e-12, p_v * torch.log(p_v.clamp(min=1e-12)), torch.zeros_like(p_v))).sum(dim=-1)
            op_stats[op_name] = {
                "mean_m_eff": float(meff.mean().item()),
                "mean_m_eff_ratio": float(meff_ratio.mean().item()),
                "exact_zero_frac": float(zero_frac.item()),
                "mean_top1": float(top1.mean().item()),
                "mean_entropy": float(ent.mean().item()),
            }

    return {
        "num_rows_analyzed": int(s_all.shape[0]),
        "N_col": int(N),
        "median_valid_N": med_n,
        "median_std": float(np.median(stds)),
        "median_iqr": float(np.median(iqrs)),
        "median_span": float(np.median(spans)),
        "median_top1_top2_gap": float(np.median(top_gaps)),
        "p90_top1_top2_gap": float(np.percentile(top_gaps, 90)),
        "median_adj_spacing": float(np.median(adj_meds)),
        "sink_gap_gt_2iqr_rate": float(np.mean(sink_2iqr)),
        "softmax_top1_gt_05_rate": float(np.mean(sm_dom50)),
        "nh_by_h": nh_stats,
        "calibrated_h": float(h_star),
        "operators_at_calibrated_h": op_stats,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Audit real pre-softmax attention logits on TSLib Softmax baselines.")
    parser.add_argument("--tslib-root", type=str, default=None)
    parser.add_argument("--out-dir", type=str, default="reproduction/forecasting/results")
    parser.add_argument("--asset-path", type=str, default="assets/real_attention_audit.png")
    args = parser.parse_args()

    tslib_root = Path(args.tslib_root) if args.tslib_root else _default_tslib_root()
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    ckpt_root = Path("/tmp/tslib-audit-ckpt")
    if ckpt_root.exists():
        shutil.rmtree(ckpt_root)
    ckpt_root.mkdir(parents=True, exist_ok=True)

    python_bin = sys.executable
    t0 = time.perf_counter()

    specs = [
        (
            "Transformer_ETTh2_H96",
            0.2,
            [
                "--model", "Transformer", "--data_path", "ETTh2.csv", "--task_name", "long_term_forecast",
                "--is_training", "1", "--root_path", "./dataset/ETT-small/", "--model_id", "Audit_Transformer_ETTh2_96",
                "--data", "ETTh2", "--features", "M", "--seq_len", "96", "--label_len", "48", "--pred_len", "96",
                "--e_layers", "2", "--d_layers", "1", "--factor", "3", "--enc_in", "7", "--dec_in", "7", "--c_out", "7",
                "--learning_rate", "5e-5", "--num_workers", "0", "--itr", "1", "--seed", "2021",
                "--des", "audit", "--train_epochs", "20", "--patience", "3",
            ],
        ),
        (
            "Transformer_ETTh2_H336",
            0.2,
            [
                "--model", "Transformer", "--data_path", "ETTh2.csv", "--task_name", "long_term_forecast",
                "--is_training", "1", "--root_path", "./dataset/ETT-small/", "--model_id", "Audit_Transformer_ETTh2_336",
                "--data", "ETTh2", "--features", "M", "--seq_len", "96", "--label_len", "48", "--pred_len", "336",
                "--e_layers", "2", "--d_layers", "1", "--factor", "3", "--enc_in", "7", "--dec_in", "7", "--c_out", "7",
                "--learning_rate", "1e-4", "--num_workers", "0", "--itr", "1", "--seed", "2021",
                "--des", "audit", "--train_epochs", "20", "--patience", "3",
            ],
        ),
        (
            "PatchTST_ETTh2_H96",
            0.25,
            [
                "--model", "PatchTST", "--data_path", "ETTh2.csv", "--task_name", "long_term_forecast",
                "--is_training", "1", "--root_path", "./dataset/ETT-small/", "--model_id", "Audit_PatchTST_ETTh2_96",
                "--data", "ETTh2", "--features", "M", "--seq_len", "96", "--label_len", "48", "--pred_len", "96",
                "--e_layers", "3", "--d_layers", "1", "--factor", "3", "--enc_in", "7", "--dec_in", "7", "--c_out", "7",
                "--d_model", "128", "--d_ff", "256", "--n_heads", "16", "--patch_len", "16", "--batch_size", "16",
                "--learning_rate", "1.2e-4", "--num_workers", "0", "--itr", "1", "--seed", "2021",
                "--des", "audit", "--train_epochs", "20", "--patience", "3",
            ],
        ),
        (
            "TimeBridge_PEMS04_H48",
            0.95,
            [
                "--model", "TimeBridge", "--data_path", "PEMS04.npz", "--task_name", "long_term_forecast",
                "--is_training", "1", "--root_path", "./dataset/PEMS/", "--model_id", "Audit_TimeBridge_PEMS04_48",
                "--data", "PEMS", "--features", "M", "--seq_len", "96", "--label_len", "48", "--pred_len", "48",
                "--enc_in", "307", "--dec_in", "307", "--c_out", "307", "--des", "audit",
                "--d_model", "512", "--d_ff", "512", "--n_heads", "32", "--ia_layers", "1", "--pd_layers", "1",
                "--ca_layers", "2", "--period", "8", "--num_p", "4", "--stable_len", "4",
                "--attn_dropout", "0.1", "--dropout", "0.0", "--batch_size", "16",
                "--learning_rate", "1e-3", "--train_epochs", "20", "--patience", "3",
                "--lradj", "type1", "--seed", "2021", "--num_workers", "0", "--optimizer", "adam",
                "--weight_decay", "0", "--clip_grad", "0", "--itr", "1",
            ],
        ),
    ]

    results: dict[str, object] = {}
    try:
        for case_name, dm_alpha, cli in specs:
            print(f"=== Auditing {case_name} ===", flush=True)
            setting, train_metrics = _train_softmax_baseline(tslib_root, python_bin, ckpt_root, cli)
            captured = _capture_val_logits(tslib_root, ckpt_root, setting, cli)
            sites_res = {}
            all_rows = []
            for site_name, chunks in captured.items():
                sites_res[site_name] = _analyze_site_logits(chunks, dm_alpha=dm_alpha)
                # Keep primary site (encoder_self or int_attn) for combined summary
                if site_name in ("encoder_self", "encoder", "int_attn"):
                    all_rows.extend(chunks)
            if not all_rows:
                all_rows = next(iter(captured.values()))
            primary_site = "encoder_self" if "encoder_self" in sites_res else ("encoder" if "encoder" in sites_res else next(iter(sites_res)))
            results[case_name] = {
                "baseline_metrics": train_metrics,
                "primary_site": primary_site,
                "calibrated_h": sites_res[primary_site]["calibrated_h"],
                "sites": sites_res,
            }
            print(
                f"  {case_name} ({primary_site}): IQR={sites_res[primary_site]['median_iqr']:.3f}, "
                f"adj={sites_res[primary_site]['median_adj_spacing']:.4f}, "
                f"sink_2iqr={sites_res[primary_site]['sink_gap_gt_2iqr_rate']:.3f}, "
                f"calibrated_h={sites_res[primary_site]['calibrated_h']}",
                flush=True,
            )
    finally:
        if ckpt_root.exists():
            shutil.rmtree(ckpt_root)

    results["elapsed_sec"] = round(time.perf_counter() - t0, 2)
    json_path = out_dir / "real_attention_audit.json"
    json_path.write_text(json.dumps(results, indent=2))

    # Plot 1x3 Real Attention Geometry Audit figure
    plt.rcParams.update(
        {
            "font.family": "serif",
            "font.serif": ["Times New Roman", "Nimbus Roman", "Times", "DejaVu Serif"],
            "mathtext.fontset": "stix",
            "font.size": 8.5,
            "axes.labelsize": 8.5,
            "axes.titlesize": 9,
            "xtick.labelsize": 7.5,
            "ytick.labelsize": 7.5,
            "legend.fontsize": 6.8,
            "pdf.fonttype": 42,
        }
    )

    cases = ["Transformer_ETTh2_H96", "Transformer_ETTh2_H336", "PatchTST_ETTh2_H96", "TimeBridge_PEMS04_H48"]
    short_labels = ["Trans. ETTh2\n(H=96)", "Trans. ETTh2\n(H=336)", "PatchTST\n(H=96)", "TimeBridge\n(PEMS04 H=48)"]
    colors = ["#1f5fbf", "#6baed6", "#2e7d32", "#d81b60"]

    fig, axs = plt.subplots(1, 3, figsize=(12.6, 3.8), constrained_layout=True)

    # Panel (a): Real pre-softmax logit geometry scales
    x_pos = np.arange(len(cases))
    w = 0.25
    iqrs = [results[c]["sites"][results[c]["primary_site"]]["median_iqr"] for c in cases]
    gaps = [results[c]["sites"][results[c]["primary_site"]]["median_top1_top2_gap"] for c in cases]
    adjs = [results[c]["sites"][results[c]["primary_site"]]["median_adj_spacing"] for c in cases]
    axs[0].bar(x_pos - w, iqrs, width=w, color="#1f5fbf", label="Median IQR")
    axs[0].bar(x_pos, gaps, width=w, color="#e08214", label=r"Median $s_{(1)}-s_{(2)}$")
    axs[0].bar(x_pos + w, adjs, width=w, color="#2e7d32", label=r"Median $\Delta_{\mathrm{adj}}$")
    axs[0].set_yscale("log")
    axs[0].set_xticks(x_pos, short_labels)
    axs[0].set_ylabel("Logit scale (log)")
    axs[0].set_title("(a) Real Pre-Softmax Logit Scales", loc="left")
    axs[0].grid(True, axis="y", alpha=0.25)
    axs[0].legend(frameon=False)

    # Panel (b): Local multiplicity n_h and calibrated h*
    for c, lbl, col in zip(cases, ["Trans. H=96", "Trans. H=336", "PatchTST H=96", "TimeBridge H=48"], colors):
        psite = results[c]["sites"][results[c]["primary_site"]]
        hs = [float(h) for h in H_GRID]
        nhs = [psite["nh_by_h"][str(h)]["median_nh"] for h in H_GRID]
        h_cal = psite["calibrated_h"]
        nh_cal = psite["nh_by_h"][str(h_cal)]["median_nh"]
        axs[1].plot(hs, nhs, "o-", color=col, label=f"{lbl} ($h^*={h_cal:g}$)")
        axs[1].plot([h_cal], [nh_cal], marker="*", markersize=11, color=col, markeredgecolor="black", markeredgewidth=0.6)
    axs[1].set_xscale("log")
    axs[1].set_yscale("log")
    axs[1].axhline(2.0, color="gray", linestyle=":", linewidth=0.9, label=r"$n_h=2$ threshold")
    axs[1].set_xlabel(r"Bandwidth $h$")
    axs[1].set_ylabel(r"Median local multiplicity $n_h$")
    axs[1].set_title(r"(b) Local Multiplicity $n_h$ vs. $h$ ($\star = h^*$)", loc="left")
    axs[1].grid(True, alpha=0.25)
    axs[1].legend(frameon=False, fontsize=6.4)

    # Panel (c): Operator behavior on real logits (m_eff/N and exact zero sparsity) for Trans H=336 & TimeBridge H=48
    target_case = "Transformer_ETTh2_H336"
    psite = results[target_case]["sites"][results[target_case]["primary_site"]]
    ops_dict = psite["operators_at_calibrated_h"]
    op_names = list(ops_dict.keys())
    op_short = ["Softmax", "Diffmax", "Sparsemax", "Shrink\n(a=1.0)", "Shrink\n(a=2.0)"]
    meff_vals = [ops_dict[k]["mean_m_eff_ratio"] for k in op_names]
    zero_vals = [ops_dict[k]["exact_zero_frac"] for k in op_names]
    xo = np.arange(len(op_names))
    axs[2].bar(xo - 0.18, meff_vals, width=0.35, color="#1f5fbf", label=r"Mean $m_{\mathrm{eff}}/N$")
    axs[2].bar(xo + 0.18, zero_vals, width=0.35, color="#d81b60", label="Exact zero sparsity")
    axs[2].set_xticks(xo, op_short)
    axs[2].set_ylim(0, 1.05)
    axs[2].set_ylabel("Fraction")
    axs[2].set_title(r"(c) Real Logits: Transformer ETTh2 ($H=336$)", loc="left")
    axs[2].grid(True, axis="y", alpha=0.25)
    axs[2].legend(frameon=False)

    Path(args.asset_path).parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(args.asset_path, dpi=240)
    fig.savefig(out_dir / "real_attention_audit.png", dpi=240)
    plt.close(fig)
    print(f"Saved audit results to {json_path} and {args.asset_path}")


if __name__ == "__main__":
    main()
