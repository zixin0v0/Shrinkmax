"""Statistical Risk, Selection Bias Convergence, and Optimal-Tail Phase Diagram Audit."""
from __future__ import annotations

import json
import math
import os
import time
from pathlib import Path

os.environ.setdefault("MPLCONFIGDIR", "/tmp/matplotlib-shrinkmax")

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch

from shrinkmax import shrinkmax
from shrinkmax.baselines import diffmax_norm, softmax_norm, sparsemax_norm


def theoretical_optimal_R(VB: float, VG: float, B_bias: float, b_sel_norm: float) -> float:
    denom = VB + VG + (B_bias - b_sel_norm) ** 2
    if denom <= 1e-18:
        return 0.0
    raw = (VB + b_sel_norm ** 2 - b_sel_norm * B_bias) / denom
    return float(min(1.0, max(0.0, raw)))


def simulate_batch(
    m: int,
    N: int,
    Delta: float,
    tau: float,
    sig_B: float,
    rho_de: float,
    B_bias: float,
    sig_G: float,
    dist: str,
    trials: int,
    rng: np.random.Generator,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    if dist == "gaussian":
        z1 = rng.standard_normal((trials, m))
        z2 = rng.standard_normal((trials, m))
        deltas = tau * z1
        eps_B = sig_B * (rho_de * z1 + math.sqrt(max(0.0, 1.0 - rho_de ** 2)) * z2)
    elif dist == "uniform":
        u1 = rng.uniform(-math.sqrt(3.0), math.sqrt(3.0), size=(trials, m))
        z2 = rng.standard_normal((trials, m))
        deltas = tau * u1
        eps_B = sig_B * (rho_de * u1 + math.sqrt(max(0.0, 1.0 - rho_de ** 2)) * z2)
    else:
        raise ValueError(dist)

    bg_scores = np.full((trials, N - m), -Delta, dtype=np.float64)
    eps_G = B_bias + sig_G * rng.standard_normal((trials, N - m))

    scores = torch.tensor(np.concatenate([deltas, bg_scores], axis=1), dtype=torch.float64)
    vals = torch.tensor(np.concatenate([eps_B, eps_G], axis=1), dtype=torch.float64)
    return scores, vals, torch.tensor(deltas, dtype=torch.float64)


def eval_risk_stats(p: torch.Tensor, vals: torch.Tensor, deltas: torch.Tensor, m: int) -> dict[str, float]:
    v_hat = (p * vals).sum(dim=-1)
    mse = float((v_hat ** 2).mean().item())
    MB = p[:, :m].sum(dim=-1)
    R_mean = float((1.0 - MB).mean().item())
    q = p[:, :m] / MB.clamp(min=1e-12).unsqueeze(-1)
    meff_mean = float((1.0 / (q ** 2).sum(dim=-1).clamp(min=1e-12)).mean().item())
    sel_proxy = float(((q * deltas).sum(dim=-1) ** 2).mean().item())
    return {"mse": mse, "R_mean": R_mean, "m_eff_mean": meff_mean, "sel_score_bias_sq": sel_proxy}


def main() -> None:
    out_dir = Path("results/statistical_risk")
    fig_dir = out_dir / "figures"
    fig_dir.mkdir(parents=True, exist_ok=True)
    seed = 2026
    rng = np.random.default_rng(seed)
    torch.manual_seed(seed)
    t0 = time.perf_counter()

    config = {
        "seed": seed,
        "ms_conv": [8, 16, 32, 64, 128, 256, 512],
        "trials_conv": 300,
        "trials_phase": 250,
    }
    (out_dir / "config.json").write_text(json.dumps(config, indent=2))

    # 1. Convergence Rate & Fixed-h vs Scale-Matched h_m Audit
    conv_rows = []
    tau, sig_B, rho_de, Delta_conv = 0.35, 1.0, 0.8, 12.0
    for dist in ["uniform", "gaussian"]:
        for m in config["ms_conv"]:
            N = max(256, 2 * m + 64)
            scores, vals, deltas = simulate_batch(
                m=m,
                N=N,
                Delta=Delta_conv,
                tau=tau,
                sig_B=sig_B,
                rho_de=rho_de,
                B_bias=3.0,
                sig_G=1.0,
                dist=dist,
                trials=config["trials_conv"],
                rng=rng,
            )
            h_tight = 1.2
            eps_star = tau * math.sqrt(2.0 * math.log(2.0 * (m ** 2)))
            h_matched = max(3.5, 4.0 * eps_star) if dist == "gaussian" else 4.0 * math.sqrt(3.0) * tau

            ops = [
                ("Softmax", lambda x: softmax_norm(x)),
                ("Sparsemax", lambda x: sparsemax_norm(x)),
                ("Shrinkmax(b=0.25,a=2,h_match)", lambda x, hm=h_matched: shrinkmax(x, beta=0.25, alpha=2.0, h=hm)),
                ("Shrinkmax(b=0.50,a=2,h_match)", lambda x, hm=h_matched: shrinkmax(x, beta=0.50, alpha=2.0, h=hm)),
                ("Shrinkmax(b=0.80,a=2,h_match)", lambda x, hm=h_matched: shrinkmax(x, beta=0.80, alpha=2.0, h=hm)),
                ("Shrinkmax(b=0.80,a=2,h_tight=1.2)", lambda x: shrinkmax(x, beta=0.80, alpha=2.0, h=h_tight)),
            ]
            for name, fn in ops:
                p = fn(scores)
                st = eval_risk_stats(p, vals, deltas, m)
                conv_rows.append({"dist": dist, "m": m, "N": N, "operator": name, "h_matched": h_matched, **st})

    df_conv = pd.DataFrame(conv_rows)
    df_conv.to_csv(out_dir / "convergence_rates.csv", index=False)

    slope_rows = []
    for dist in ["uniform", "gaussian"]:
        for op in df_conv["operator"].unique():
            sub = df_conv[(df_conv["dist"] == dist) & (df_conv["operator"] == op) & (df_conv["m"] >= 32)]
            xs = np.log(sub["m"].to_numpy())
            ys = np.log(np.clip(sub["mse"].to_numpy(), 1e-12, None))
            sl, _ = np.polyfit(xs, ys, 1)
            slope_rows.append({"dist": dist, "operator": op, "mse_log_slope_m32_512": float(sl), "mse_512": float(sub["mse"].iloc[-1])})
    df_slopes = pd.DataFrame(slope_rows)
    df_slopes.to_csv(out_dir / "convergence_slopes.csv", index=False)

    # 2. (B_bias, sig_G, Delta) 3-Phase Diagram Sweep
    phase_rows = []
    m_p, N_p, tau_p, sig_B_p, rho_p = 32, 256, 0.35, 1.0, 0.8
    for Delta in [2.0, 4.0, 6.0]:
        h_p = min(2.4, 0.75 * Delta)
        for sig_G in [0.2, 1.0, 2.5]:
            for B_bias in [0.0, 0.1, 0.3, 0.8, 2.0, 4.0]:
                scores, vals, deltas = simulate_batch(
                    m=m_p,
                    N=N_p,
                    Delta=Delta,
                    tau=tau_p,
                    sig_B=sig_B_p,
                    rho_de=rho_p,
                    B_bias=B_bias,
                    sig_G=sig_G,
                    dist="gaussian",
                    trials=config["trials_phase"],
                    rng=rng,
                )
                VB = (sig_B_p ** 2) / m_p
                VG = (sig_G ** 2) / (N_p - m_p)
                R_star_pred = theoretical_optimal_R(VB, VG, B_bias, b_sel_norm=0.0)
                Gamma_bg = (B_bias ** 2 + VG) / VB

                candidates = {
                    "Softmax": softmax_norm(scores),
                    "Diffmax(0.5)": diffmax_norm(scores, alpha=0.5, n_iter=80),
                    "Sparsemax": sparsemax_norm(scores),
                    "Shrinkmax(0.8,0.5)": shrinkmax(scores, beta=0.8, alpha=0.5, h=h_p, n_iter=80),
                    "Shrinkmax(0.8,1.0)": shrinkmax(scores, beta=0.8, alpha=1.0, h=h_p),
                    "Shrinkmax(0.8,1.5)": shrinkmax(scores, beta=0.8, alpha=1.5, h=h_p),
                    "Shrinkmax(0.8,2.0)": shrinkmax(scores, beta=0.8, alpha=2.0, h=h_p),
                }
                res_dict = {cname: eval_risk_stats(p_cand, vals, deltas, m_p) for cname, p_cand in candidates.items()}
                best_op = min(res_dict.keys(), key=lambda k: res_dict[k]["mse"])
                best_shrink = min([k for k in candidates if k.startswith("Shrinkmax")], key=lambda k: res_dict[k]["mse"])
                phase_rows.append(
                    {
                        "Delta": Delta,
                        "h": h_p,
                        "sig_G": sig_G,
                        "B_bias": B_bias,
                        "Gamma_bg": Gamma_bg,
                        "R_star_pred": R_star_pred,
                        "max_order_preserving_R": (N_p - m_p) / N_p,
                        "best_overall_op": best_op,
                        "best_overall_mse": res_dict[best_op]["mse"],
                        "best_shrink_op": best_shrink,
                        "best_shrink_mse": res_dict[best_shrink]["mse"],
                        "best_shrink_R": res_dict[best_shrink]["R_mean"],
                        "mse_Softmax": res_dict["Softmax"]["mse"],
                        "mse_Diffmax05": res_dict["Diffmax(0.5)"]["mse"],
                        "mse_Sparsemax": res_dict["Sparsemax"]["mse"],
                        "mse_Sh05": res_dict["Shrinkmax(0.8,0.5)"]["mse"],
                        "mse_Sh10": res_dict["Shrinkmax(0.8,1.0)"]["mse"],
                        "mse_Sh15": res_dict["Shrinkmax(0.8,1.5)"]["mse"],
                        "mse_Sh20": res_dict["Shrinkmax(0.8,2.0)"]["mse"],
                    }
                )
    df_phase = pd.DataFrame(phase_rows)
    df_phase.to_csv(out_dir / "phase_sweep.csv", index=False)

    # 3. Theorem 5.5 Unreachable R* > (N-m)/N Diagnostic
    m_unr, N_unr = 64, 80
    scores_u, vals_u, deltas_u = simulate_batch(
        m=m_unr, N=N_unr, Delta=3.0, tau=0.25, sig_B=1.5, rho_de=0.5,
        B_bias=0.0, sig_G=0.2, dist="gaussian", trials=300, rng=rng,
    )
    VB_u = (1.5 ** 2) / m_unr
    VG_u = (0.2 ** 2) / (N_unr - m_unr)
    R_star_unr = theoretical_optimal_R(VB_u, VG_u, 0.0, 0.0)
    unr_stats = {}
    for cname, fn in [
        ("Shrinkmax(0.8,0.5)", lambda x: shrinkmax(x, beta=0.8, alpha=0.5, h=2.0, n_iter=80)),
        ("Shrinkmax(0.8,1.0)", lambda x: shrinkmax(x, beta=0.8, alpha=1.0, h=2.0)),
        ("Shrinkmax(0.8,2.0)", lambda x: shrinkmax(x, beta=0.8, alpha=2.0, h=2.0)),
        ("Oracle_Uniform_All", lambda x: torch.full_like(x, 1.0 / N_unr)),
    ]:
        unr_stats[cname] = eval_risk_stats(fn(scores_u), vals_u, deltas_u, m_unr)

    # Figures
    fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.3))
    for idx, dist in enumerate(["uniform", "gaussian"]):
        sub_d = df_conv[df_conv["dist"] == dist]
        for op in sub_d["operator"].unique():
            sub = sub_d[sub_d["operator"] == op]
            axes[idx].plot(sub["m"], sub["mse"], marker="o", label=op)
        ms_arr = np.array(config["ms_conv"], dtype=np.float64)
        axes[idx].plot(ms_arr, 1.0 / ms_arr, "k--", alpha=0.6, label=r"Oracle $\sigma_{\mathcal{B}}^2/m$")
        axes[idx].set_xscale("log", base=2)
        axes[idx].set_yscale("log")
        axes[idx].set_xlabel("Plateau size $m$")
        axes[idx].set_ylabel("Unconditional MSE")
        axes[idx].set_title(f"Risk Convergence ({dist.capitalize()} Residuals)")
        axes[idx].grid(True, alpha=0.3)
        axes[idx].legend(fontsize=7.2)
    plt.tight_layout()
    plt.savefig(fig_dir / "convergence_and_gaussian_boundary.png", dpi=180)
    plt.close(fig)

    fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.3))
    sub_p = df_phase[(df_phase["Delta"] == 4.0) & (df_phase["sig_G"] == 1.0)]
    for col, lbl in [
        ("mse_Softmax", "Softmax (0,1)"),
        ("mse_Diffmax05", "Diffmax (0.5,0.5)"),
        ("mse_Sparsemax", "Sparsemax (-1,2)"),
        ("mse_Sh05", "Shrinkmax (0.8, 0.5)"),
        ("mse_Sh10", "Shrinkmax (0.8, 1.0)"),
        ("mse_Sh20", "Shrinkmax (0.8, 2.0)"),
    ]:
        axes[0].plot(sub_p["B_bias"], sub_p[col], marker="o", label=lbl)
    axes[0].set_yscale("log")
    axes[0].set_xlabel(r"Background Bias $B$")
    axes[0].set_ylabel("Empirical MSE (log scale)")
    axes[0].set_title(r"Phase Transition vs Background Bias ($\Delta=4.0, \sigma_{\mathcal{G}}=1.0$)")
    axes[0].grid(True, alpha=0.3)
    axes[0].legend(fontsize=7.5)

    sub_d4 = df_phase[df_phase["Delta"] == 4.0].copy()
    alpha_map = {"Shrinkmax(0.8,0.5)": 0.5, "Shrinkmax(0.8,1.0)": 1.0, "Shrinkmax(0.8,1.5)": 1.5, "Shrinkmax(0.8,2.0)": 2.0}
    sub_d4["best_alpha"] = sub_d4["best_shrink_op"].map(alpha_map)
    piv_a = sub_d4.pivot(index="sig_G", columns="B_bias", values="best_alpha")
    im = axes[1].imshow(piv_a.values, origin="lower", aspect="auto", cmap="coolwarm", vmin=0.5, vmax=2.0)
    axes[1].set_xticks(range(len(piv_a.columns)), [f"{v:g}" for v in piv_a.columns])
    axes[1].set_yticks(range(len(piv_a.index)), [f"{v:g}" for v in piv_a.index])
    axes[1].set_xlabel(r"Background Bias $B$")
    axes[1].set_ylabel(r"Background Noise $\sigma_{\mathcal{G}}$")
    axes[1].set_title(r"Empirical Optimal $\alpha^\star$ in $(B, \sigma_{\mathcal{G}})$ Plane ($\Delta=4$)")
    for r in range(len(piv_a.index)):
        for c in range(len(piv_a.columns)):
            axes[1].text(c, r, f"{piv_a.values[r, c]:.1f}", ha="center", va="center", color="black", fontsize=9)
    plt.colorbar(im, ax=axes[1])
    plt.tight_layout()
    plt.savefig(fig_dir / "risk_phase_diagram.png", dpi=180)
    plt.close(fig)

    metrics = {
        "gaussian_slope_Softmax": float(df_slopes[(df_slopes["dist"] == "gaussian") & (df_slopes["operator"] == "Softmax")]["mse_log_slope_m32_512"].iloc[0]),
        "gaussian_slope_Shrinkmax_b08_h_match": float(df_slopes[(df_slopes["dist"] == "gaussian") & (df_slopes["operator"] == "Shrinkmax(b=0.80,a=2,h_match)")]["mse_log_slope_m32_512"].iloc[0]),
        "gaussian_slope_Shrinkmax_b08_h_tight": float(df_slopes[(df_slopes["dist"] == "gaussian") & (df_slopes["operator"] == "Shrinkmax(b=0.80,a=2,h_tight=1.2)")]["mse_log_slope_m32_512"].iloc[0]),
        "gaussian_mse_512_Softmax": float(df_slopes[(df_slopes["dist"] == "gaussian") & (df_slopes["operator"] == "Softmax")]["mse_512"].iloc[0]),
        "gaussian_mse_512_h_match": float(df_slopes[(df_slopes["dist"] == "gaussian") & (df_slopes["operator"] == "Shrinkmax(b=0.80,a=2,h_match)")]["mse_512"].iloc[0]),
        "gaussian_mse_512_h_tight": float(df_slopes[(df_slopes["dist"] == "gaussian") & (df_slopes["operator"] == "Shrinkmax(b=0.80,a=2,h_tight=1.2)")]["mse_512"].iloc[0]),
        "unreachable_R_star_pred": R_star_unr,
        "unreachable_max_R_order_preserving": (N_unr - m_unr) / N_unr,
        "unreachable_stats": unr_stats,
        "phase_best_shrink_wins_over_all_separable": int((df_phase["best_shrink_mse"] <= df_phase[["mse_Softmax", "mse_Diffmax05", "mse_Sparsemax"]].min(axis=1) + 1e-12).sum()),
        "phase_total_regimes": int(len(df_phase)),
        "elapsed_sec": round(time.perf_counter() - t0, 3),
    }
    (out_dir / "metrics.json").write_text(json.dumps(metrics, indent=2))
    (out_dir / "run.log").write_text(
        f"Statistical risk audit completed in {metrics['elapsed_sec']}s\n"
        + "=== Convergence Slopes ===\n"
        + df_slopes.to_string(index=False)
        + "\n=== Unreachable R* > (N-m)/N Audit ===\n"
        + json.dumps(unr_stats, indent=2)
        + "\n"
    )
    print(json.dumps(metrics, indent=2))


if __name__ == "__main__":
    main()
