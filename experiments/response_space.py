"""Systematic 2D Response Space, Decoupling, Control Matrix, and Robustness Audit for Shrinkmax."""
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
from shrinkmax.baselines import (
    asentmax_norm,
    cbas_norm,
    dasw_norm,
    diffmax_norm,
    entmax_norm,
    harmonic_owl_norm,
    softmax_norm,
    sparsemax_norm,
    uncompensated_shrinkmax,
)


def measure_G_and_R(op_fn, m: int, N: int, Delta: float, eps_pert: float = 1e-6) -> tuple[float, float]:
    s0 = torch.cat([torch.zeros(m, dtype=torch.float64), torch.full((N - m,), -Delta, dtype=torch.float64)])
    u = torch.cat(
        [
            torch.tensor([1.0], dtype=torch.float64),
            torch.full((m - 1,), -1.0 / (m - 1), dtype=torch.float64),
            torch.zeros(N - m, dtype=torch.float64),
        ]
    )
    p0 = op_fn(s0)
    p1 = op_fn(s0 + eps_pert * u)
    MB = float(p0[:m].sum().item())
    R = 1.0 - MB
    G = (m / MB) * float((p1[0] - p0[0]).item()) / eps_pert if MB > 1e-15 else float("nan")
    return G, R


def fit_beta_eff(op_fn, ms: list[int], N: int, Delta: float) -> tuple[float, float]:
    Gs = []
    for m in ms:
        G, _ = measure_G_and_R(op_fn, m=m, N=N, Delta=Delta)
        Gs.append(G)
    xs = np.log(np.array(ms, dtype=np.float64))
    ys = np.log(np.clip(np.array(Gs, dtype=np.float64), 1e-18, None))
    slope, _ = np.polyfit(xs, ys, 1)
    return float(-slope), float(Gs[-1])


def setup_pub_style() -> None:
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
            "legend.fontsize": 7.2,
            "axes.linewidth": 0.7,
            "pdf.fonttype": 42,
            "svg.fonttype": "none",
        }
    )


def main() -> None:
    out_dir = Path("results/response_space")
    fig_dir = out_dir / "figures"
    fig_dir.mkdir(parents=True, exist_ok=True)
    seed = 2026
    torch.manual_seed(seed)
    np.random.seed(seed)
    t0 = time.perf_counter()

    betas_grid = [-0.5, 0.0, 0.25, 0.5, 0.75, 1.0, 1.5]
    alphas_grid = [0.3, 0.5, 0.8, 1.0, 1.25, 1.5, 2.0, 2.5]
    ms_fit = [16, 32, 64, 128, 256]

    config = {
        "seed": seed,
        "betas_grid": betas_grid,
        "alphas_grid": alphas_grid,
        "ms_fit": ms_fit,
        "h": 1.0,
    }
    (out_dir / "config.json").write_text(json.dumps(config, indent=2))
    logs: list[str] = []

    # 1. 2D (beta, alpha) sweep: beta_eff & background mass R
    sweep_rows = []
    for beta in betas_grid:
        for alpha in alphas_grid:
            eta = beta + alpha - 1.0
            if eta < -1e-12:
                sweep_rows.append(
                    {
                        "beta": beta,
                        "alpha": alpha,
                        "eta": eta,
                        "admissible": False,
                        "beta_eff": float("nan"),
                        "G_256": float("nan"),
                        "R_Delta4": float("nan"),
                        "beta_eff_uncomp": float("nan"),
                    }
                )
                continue
            Delta_fit = 600.0 if alpha < 1.0 else 6.0
            beta_eff, G256 = fit_beta_eff(
                lambda x, b=beta, a=alpha: shrinkmax(x, beta=b, alpha=a, h=1.0, n_iter=140),
                ms=ms_fit,
                N=512,
                Delta=Delta_fit,
            )
            _, R_d4 = measure_G_and_R(
                lambda x, b=beta, a=alpha: shrinkmax(x, beta=b, alpha=a, h=1.0, n_iter=140),
                m=32,
                N=256,
                Delta=4.0,
            )
            beta_eff_uncomp = float("nan")
            if beta >= 0.0:
                beta_eff_uncomp, _ = fit_beta_eff(
                    lambda x, b=beta, a=alpha: uncompensated_shrinkmax(x, beta=b, alpha=a, h=1.0),
                    ms=ms_fit,
                    N=512,
                    Delta=Delta_fit,
                )
            sweep_rows.append(
                {
                    "beta": beta,
                    "alpha": alpha,
                    "eta": eta,
                    "admissible": True,
                    "beta_eff": beta_eff,
                    "G_256": G256,
                    "R_Delta4": R_d4,
                    "beta_eff_uncomp": beta_eff_uncomp,
                }
            )
    df_sweep = pd.DataFrame(sweep_rows)
    df_sweep.to_csv(out_dir / "sweep_2d.csv", index=False)

    # 1b. Baselines beta_eff comparison
    baseline_rows = []
    for name, fn, Df in [
        ("Softmax", softmax_norm, 6.0),
        ("Diffmax(0.5)", lambda x: diffmax_norm(x, alpha=0.5, n_iter=140), 600.0),
        ("Entmax(1.5)", lambda x: entmax_norm(x, alpha=1.5), 6.0),
        ("Sparsemax(2.0)", sparsemax_norm, 6.0),
        ("ASEntmax(1.5)", lambda x: asentmax_norm(x, alpha=1.5), 6.0),
        ("HarmonicOWL(1.0)", lambda x: harmonic_owl_norm(x, lam=1.0, alpha=1.0), 12.0),
        ("Shrinkmax(0.75,2.0)", lambda x: shrinkmax(x, beta=0.75, alpha=2.0, h=1.0), 6.0),
        ("UncompShrinkmax(0.75,2.0)", lambda x: uncompensated_shrinkmax(x, beta=0.75, alpha=2.0, h=1.0), 6.0),
    ]:
        try:
            beff, g256 = fit_beta_eff(fn, ms=ms_fit, N=512, Delta=Df)
            _, r_d4 = measure_G_and_R(fn, m=32, N=256, Delta=4.0)
        except Exception as exc:
            beff, g256, r_d4 = float("nan"), float("nan"), float("nan")
            logs.append(f"Baseline {name} note: {exc}")
        baseline_rows.append({"operator": name, "beta_eff": beff, "G_256": g256, "R_Delta4": r_d4})
    df_base = pd.DataFrame(baseline_rows)
    df_base.to_csv(out_dir / "baselines_beta_eff.csv", index=False)

    # 2. Tail gap complexity Delta_req(N) across N in [64, 256, 1024, 4096]
    gap_rows = []
    m_fix, r_target = 8, 0.1
    Ns = [64, 256, 1024, 4096]
    tail_ops = [
        ("Softmax", softmax_norm, 20.0),
        ("Diffmax(0.5)", lambda x: diffmax_norm(x, alpha=0.5, n_iter=140), 2000.0),
        ("HarmonicOWL(1.0)", lambda x: harmonic_owl_norm(x, lam=1.0, alpha=1.0), 40.0),
        ("Shrinkmax(0.75,0.5)", lambda x: shrinkmax(x, beta=0.75, alpha=0.5, h=1.0, n_iter=140), 2000.0),
        ("Shrinkmax(0.75,1.0)", lambda x: shrinkmax(x, beta=0.75, alpha=1.0, h=1.0), 20.0),
        ("Shrinkmax(0.75,2.0)", lambda x: shrinkmax(x, beta=0.75, alpha=2.0, h=1.0), 10.0),
    ]
    for N in Ns:
        for name, fn, hi_bound in tail_ops:
            lo, hi = 0.0, hi_bound
            for _ in range(45):
                mid = 0.5 * (lo + hi)
                _, R_mid = measure_G_and_R(fn, m=m_fix, N=N, Delta=mid)
                if R_mid / max(1.0 - R_mid, 1e-15) > r_target:
                    lo = mid
                else:
                    hi = mid
            gap_rows.append({"N": N, "operator": name, "Delta_req": hi})
    df_gaps = pd.DataFrame(gap_rows)
    df_gaps.to_csv(out_dir / "tail_gap_complexity.csv", index=False)

    # 3. Control Matrix C & Theorem 5.2 active-background (R > 0) sign-flip verification
    ctrl_rows = []
    m_c, N_c, beta_c = 4, 64, 0.6
    base_d = torch.tensor([-1.0, -0.35, 0.45, 0.90], dtype=torch.float64)
    base_d = base_d - base_d.mean()
    base_d = base_d / base_d.abs().max()

    # For alpha > 1, Delta_trunc(m=4, alpha) = m^(1-alpha) / (alpha - 1):
    #   alpha=2.0 -> 0.25 (use Delta0=0.16 < 0.25 with h=0.08, eps=0.015)
    #   alpha=2.5 -> 1/12=0.0833 (use Delta0=0.055 < 0.0833 with h=0.03, eps=0.006)
    ctrl_specs = [
        (0.5, 0.20, 0.040, 6.000),
        (1.0, 0.20, 0.040, 2.500),
        (1.5, 0.20, 0.040, 0.700),
        (2.0, 0.08, 0.015, 0.160),
        (2.5, 0.03, 0.006, 0.055),
    ]
    for alpha0, h_c, eps_c, Delta0 in ctrl_specs:
        d_noisy = eps_c * base_d
        var_d = float((d_noisy ** 2).mean().item())
        for mode, dvec in [("flat", torch.zeros(m_c, dtype=torch.float64)), ("noisy", d_noisy)]:
            def eval_gr(b: float, a: float) -> tuple[float, float]:
                s0 = torch.cat([dvec, torch.full((N_c - m_c,), -Delta0, dtype=torch.float64)])
                u = torch.cat(
                    [
                        torch.tensor([1.0], dtype=torch.float64),
                        torch.full((m_c - 1,), -1.0 / (m_c - 1), dtype=torch.float64),
                        torch.zeros(N_c - m_c, dtype=torch.float64),
                    ]
                )
                eps_p = 1e-6
                p0 = shrinkmax(s0, beta=b, alpha=a, h=h_c, n_iter=150)
                p1 = shrinkmax(s0 + eps_p * u, beta=b, alpha=a, h=h_c, n_iter=150)
                MB = float(p0[:m_c].sum().item())
                return (m_c / MB) * float((p1[0] - p0[0]).item()) / eps_p, 1.0 - MB

            G0, R0 = eval_gr(beta_c, alpha0)
            db = da = 1e-5
            db_r = 1e-3
            Gb_p, _ = eval_gr(beta_c + db, alpha0)
            Gb_m, _ = eval_gr(beta_c - db, alpha0)
            _, Rb_p = eval_gr(beta_c + db_r, alpha0)
            _, Rb_m = eval_gr(beta_c - db_r, alpha0)
            Ga_p, Ra_p = eval_gr(beta_c, alpha0 + da)
            Ga_m, Ra_m = eval_gr(beta_c, alpha0 - da)
            C11 = (Gb_p - Gb_m) / (2.0 * db)
            C12 = (Ga_p - Ga_m) / (2.0 * da)
            C21 = (Rb_p - Rb_m) / (2.0 * db_r)
            C22 = (Ra_p - Ra_m) / (2.0 * da)
            detC = C11 * C22 - C12 * C21

            s_base = torch.cat([dvec, torch.full((N_c - m_c,), -Delta0, dtype=torch.float64)])
            p_base = shrinkmax(s_base, beta=beta_c, alpha=alpha0, h=h_c, n_iter=150)
            act_B = p_base[:m_c] > 0
            act_G = p_base[m_c:] > 0
            GB = float((p_base[:m_c][act_B] ** (2.0 - alpha0)).sum().item())
            GG = float((p_base[m_c:][act_G] ** (2.0 - alpha0)).sum().item()) if act_G.any() else 0.0
            GS = GB + GG
            MB0 = 1.0 - R0
            gam_m = (1.0 + m_c) ** (-(beta_c + alpha0 - 1.0))
            Gbar = (MB0 ** (1.0 - alpha0)) * ((m_c / (1.0 + m_c)) ** (alpha0 - 1.0)) * ((1.0 + m_c) ** (-beta_c))
            thm52_pred = (
                (2.0 - alpha0) * (GB * GG / max(GS, 1e-30)) * math.log(1.0 + m_c) * Gbar * gam_m * var_d
                if mode == "noisy"
                else 0.0
            )
            rel_err = abs(C21 - thm52_pred) / max(abs(C21), 1e-15) if abs(thm52_pred) > 1e-12 else 0.0

            ctrl_rows.append(
                {
                    "mode": mode,
                    "alpha": alpha0,
                    "h": h_c,
                    "eps": eps_c,
                    "Delta": Delta0,
                    "G": G0,
                    "R": R0,
                    "C11_dG_db": C11,
                    "C12_dG_da": C12,
                    "C21_dR_db": C21,
                    "C21_thm52_pred": thm52_pred,
                    "rel_err_thm52": rel_err,
                    "C22_dR_da": C22,
                    "detC": detC,
                }
            )
    df_ctrl = pd.DataFrame(ctrl_rows)
    df_ctrl.to_csv(out_dir / "control_matrix.csv", index=False)

    # Strict Theorem 5.2 verification assertions
    noisy_ctrl = df_ctrl[df_ctrl["mode"] == "noisy"].set_index("alpha")
    assert bool((noisy_ctrl["R"] > 1e-4).all()), f"Expected active background R > 0:\n{noisy_ctrl}"
    for a_pos in [0.5, 1.0, 1.5]:
        row = noisy_ctrl.loc[a_pos]
        assert row["C21_dR_db"] > 0.0, f"Expected dR/dbeta > 0 at alpha={a_pos}, got {row['C21_dR_db']}"
        assert row["rel_err_thm52"] < 0.03, f"Theorem 5.2 rel_err >= 3% at alpha={a_pos}: {row['rel_err_thm52']}"
    row_a2 = noisy_ctrl.loc[2.0]
    assert abs(row_a2["C21_dR_db"]) < 1e-12, f"Expected |dR/dbeta| < 1e-12 at alpha=2.0, got {row_a2['C21_dR_db']}"
    row_a25 = noisy_ctrl.loc[2.5]
    assert row_a25["C21_dR_db"] < 0.0, f"Expected sign flip dR/dbeta < 0 at alpha=2.5, got {row_a25['C21_dR_db']}"
    assert row_a25["rel_err_thm52"] < 0.03, f"Theorem 5.2 rel_err >= 3% at alpha=2.5: {row_a25['rel_err_thm52']}"

    # 4. (beta=0.75, alpha=2.0) noisy plateau support retention & zero background
    sparse_rows = []
    for m in [8, 16, 32, 64, 128, 256]:
        d = torch.tensor(np.random.uniform(-0.2, 0.2, size=m), dtype=torch.float64)
        d = d - d.mean()
        s = torch.cat([d, torch.full((1024 - m,), -1.5, dtype=torch.float64)])
        for name, fn in [
            ("Sparsemax", sparsemax_norm),
            ("Entmax(1.5)", lambda x: entmax_norm(x, alpha=1.5)),
            ("Shrinkmax(0.75,2.0)", lambda x: shrinkmax(x, beta=0.75, alpha=2.0, h=1.0)),
            ("UncompShrinkmax(0.75,2.0)", lambda x: uncompensated_shrinkmax(x, beta=0.75, alpha=2.0, h=1.0)),
        ]:
            p = fn(s)
            MB = float(p[:m].sum().item())
            meff = (MB ** 2) / float((p[:m] ** 2).sum().item()) if MB > 0 else 0.0
            active_frac = float((p[:m] > 1e-12).float().mean().item())
            sparse_rows.append(
                {
                    "m": m,
                    "operator": name,
                    "active_plateau_frac": active_frac,
                    "m_eff_ratio": meff / m,
                    "bg_mass_R": 1.0 - MB,
                }
            )
    df_sparse = pd.DataFrame(sparse_rows)
    df_sparse.to_csv(out_dir / "sparse_plateau_retention.csv", index=False)

    # 5. Robustness suite: Sink Hijacking, Multi-Plateau, Continuous Spectrum, Bandwidth h
    sink_rows = []
    m_sk = 32
    d_sk = torch.tensor(0.2 * np.sin(np.arange(m_sk)), dtype=torch.float64)
    d_sk = d_sk - d_sk.mean()
    for sink_val in [0.8, 1.5, 4.0, 12.0]:
        s_sk = torch.cat([torch.tensor([sink_val], dtype=torch.float64), d_sk, torch.full((200,), -4.0, dtype=torch.float64)])
        for name, fn in [
            ("Softmax", softmax_norm),
            ("CBAS(0.75)", lambda x: cbas_norm(x, beta=0.75, kappa=1.0, w=0.5)),
            ("HarmonicOWL(1.0)", lambda x: harmonic_owl_norm(x, lam=1.0, alpha=1.0)),
            ("Shrinkmax(0.75,1.0)", lambda x: shrinkmax(x, beta=0.75, alpha=1.0, h=1.0)),
            ("Shrinkmax(0.75,2.0)", lambda x: shrinkmax(x, beta=0.75, alpha=2.0, h=1.0)),
        ]:
            p = fn(s_sk)
            MB = float(p[1 : 1 + m_sk].sum().item())
            meff_B = (MB ** 2) / float((p[1 : 1 + m_sk] ** 2).sum().item()) if MB > 1e-15 else 0.0
            sink_rows.append({"sink": sink_val, "operator": name, "M_B": MB, "m_eff_B": meff_B, "p_sink": float(p[0].item())})
    df_sink = pd.DataFrame(sink_rows)
    df_sink.to_csv(out_dir / "robustness_sink.csv", index=False)

    m1, m2 = 40, 16
    d1 = torch.tensor(0.15 * np.cos(np.arange(m1)), dtype=torch.float64)
    d1 -= d1.mean()
    d2 = torch.tensor(0.15 * np.sin(np.arange(m2)), dtype=torch.float64)
    d2 -= d2.mean()
    s_mp = torch.cat([d1, d2 - 2.5, torch.full((150,), -6.0, dtype=torch.float64)])
    mp_rows = []
    for name, fn in [
        ("Softmax", softmax_norm),
        ("CBAS(0.75)", lambda x: cbas_norm(x, beta=0.75, kappa=1.0, w=0.5)),
        ("HarmonicOWL(1.0)", lambda x: harmonic_owl_norm(x, lam=1.0, alpha=1.0)),
        ("Shrinkmax(0.75,1.0)", lambda x: shrinkmax(x, beta=0.75, alpha=1.0, h=1.0)),
    ]:
        p = fn(s_mp)
        M1, M2 = float(p[:m1].sum().item()), float(p[m1 : m1 + m2].sum().item())
        meff1 = (M1 ** 2) / float((p[:m1] ** 2).sum().item())
        meff2 = (M2 ** 2) / float((p[m1 : m1 + m2] ** 2).sum().item())
        mp_rows.append({"operator": name, "M1": M1, "m_eff_1_ratio": meff1 / m1, "M2": M2, "m_eff_2_ratio": meff2 / m2})
    df_mp = pd.DataFrame(mp_rows)
    df_mp.to_csv(out_dir / "robustness_multiplateau.csv", index=False)

    cont_rows = []
    for N_c_spec in [20, 100, 500, 2000]:
        s_cont = torch.linspace(-6.0, 0.0, N_c_spec, dtype=torch.float64)
        p_sh = shrinkmax(s_cont, beta=0.8, alpha=1.0, h=0.8)
        p_sm = softmax_norm(s_cont)
        p_da = dasw_norm(s_cont, beta=0.8, h=0.8, c0=1.0)
        for name, p in [("Softmax", p_sm), ("DASW", p_da), ("Shrinkmax(0.8,1.0)", p_sh)]:
            log_span = math.log(max(float(p[-1].item()), 1e-300) / max(float(p[0].item()), 1e-300))
            i0, i1 = int(0.2 * N_c_spec), int(0.8 * N_c_spec)
            int_slope = math.log(float(p[i1].item()) / float(p[i0].item())) / float((s_cont[i1] - s_cont[i0]).item())
            cont_rows.append({"N": N_c_spec, "operator": name, "log_span": log_span, "interior_slope": int_slope})
    df_cont = pd.DataFrame(cont_rows)
    df_cont.to_csv(out_dir / "robustness_continuous.csv", index=False)

    h_rows = []
    m_h, N_h = 32, 256
    d_h = torch.tensor(np.linspace(-0.2, 0.2, m_h), dtype=torch.float64)
    d_h -= d_h.mean()
    s_h = torch.cat([d_h, torch.full((N_h - m_h,), -2.5, dtype=torch.float64)])
    for h_val in [0.1, 0.25, 0.5, 0.8, 1.0, 1.5, 2.0, 3.0, 4.0, 8.0]:
        for alpha in [1.0, 2.0]:
            p = shrinkmax(s_h, beta=0.75, alpha=alpha, h=h_val)
            MB = float(p[:m_h].sum().item())
            meff = (MB ** 2) / float((p[:m_h] ** 2).sum().item()) if MB > 0 else 0.0
            h_rows.append({"h": h_val, "alpha": alpha, "m_eff_ratio": meff / m_h, "bg_mass_R": 1.0 - MB})
    df_h = pd.DataFrame(h_rows)
    df_h.to_csv(out_dir / "bandwidth_sensitivity.csv", index=False)

    # --- Figures ---
    setup_pub_style()

    # Fig 1: 2D (beta, alpha) heatmap
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.2))
    piv_b = df_sweep.pivot(index="alpha", columns="beta", values="beta_eff")
    piv_r = df_sweep.pivot(index="alpha", columns="beta", values="R_Delta4")
    im0 = axes[0].imshow(piv_b.values, origin="lower", aspect="auto", cmap="viridis", vmin=-0.5, vmax=1.5)
    axes[0].set_xticks(range(len(piv_b.columns)), [f"{v:g}" for v in piv_b.columns])
    axes[0].set_yticks(range(len(piv_b.index)), [f"{v:g}" for v in piv_b.index])
    axes[0].set_xlabel(r"Target $\beta$")
    axes[0].set_ylabel(r"Tail parameter $\alpha$")
    axes[0].set_title(r"Measured Attenuation $\beta_{\mathrm{eff}}$")
    for r in range(len(piv_b.index)):
        for c in range(len(piv_b.columns)):
            val = piv_b.values[r, c]
            txt = f"{val:.2f}" if np.isfinite(val) else "N/A"
            axes[0].text(c, r, txt, ha="center", va="center", fontsize=7.5, color="white" if np.isfinite(val) and val < 0.7 else "black")
    plt.colorbar(im0, ax=axes[0])

    log_r = np.log10(np.clip(piv_r.values, 1e-12, 1.0))
    im1 = axes[1].imshow(log_r, origin="lower", aspect="auto", cmap="magma_r", vmin=-12, vmax=0)
    axes[1].set_xticks(range(len(piv_r.columns)), [f"{v:g}" for v in piv_r.columns])
    axes[1].set_yticks(range(len(piv_r.index)), [f"{v:g}" for v in piv_r.index])
    axes[1].set_xlabel(r"Target $\beta$")
    axes[1].set_ylabel(r"Tail parameter $\alpha$")
    axes[1].set_title(r"Background Mass $\log_{10} R$ ($\Delta=4$)")
    for r in range(len(piv_r.index)):
        for c in range(len(piv_r.columns)):
            val = piv_r.values[r, c]
            txt = "0" if (np.isfinite(val) and val < 1e-12) else (f"{np.log10(val):.1f}" if np.isfinite(val) else "N/A")
            axes[1].text(c, r, txt, ha="center", va="center", fontsize=7.5, color="white" if np.isfinite(val) and val > 1e-4 else "black")
    plt.colorbar(im1, ax=axes[1])
    plt.tight_layout()
    plt.savefig(fig_dir / "phase_heatmap.png", dpi=180)
    plt.close(fig)

    # Fig 2: Tail gap complexity & sparse plateau retention
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.2))
    for op in df_gaps["operator"].unique():
        sub = df_gaps[df_gaps["operator"] == op]
        axes[0].plot(sub["N"], sub["Delta_req"], marker="o", label=op)
    axes[0].set_xscale("log")
    axes[0].set_yscale("log")
    axes[0].set_xlabel("Context length $N$")
    axes[0].set_ylabel(r"Required gap $\Delta_{\mathrm{req}}(r=0.1)$")
    axes[0].set_title("Asymptotic Tail Gap Complexity")
    axes[0].grid(True, alpha=0.3)
    axes[0].legend(fontsize=7.5)

    for op in df_sparse["operator"].unique():
        sub = df_sparse[df_sparse["operator"] == op]
        axes[1].plot(sub["m"], sub["m_eff_ratio"], marker="s", label=op)
    axes[1].set_xscale("log", base=2)
    axes[1].set_xlabel("Plateau size $m$")
    axes[1].set_ylabel(r"Relative effective support $m_{\mathrm{eff}}^{\mathcal{B}} / m$")
    axes[1].set_title(r"Noisy Plateau Preservation at $\alpha=2$ ($R=0$)")
    axes[1].set_ylim(0.0, 1.08)
    axes[1].grid(True, alpha=0.3)
    axes[1].legend(fontsize=8)
    plt.tight_layout()
    plt.savefig(fig_dir / "tail_and_sparse_plateau.png", dpi=180)
    plt.close(fig)

    # Fig 3: Robustness & bandwidth sensitivity
    fig, axes = plt.subplots(1, 3, figsize=(14, 4.0))
    for op in df_sink["operator"].unique():
        sub = df_sink[df_sink["operator"] == op]
        axes[0].plot(sub["sink"], sub["m_eff_B"], marker="o", label=op)
    axes[0].set_xlabel(r"Outlier sink score $s_{\mathrm{sink}}$")
    axes[0].set_ylabel(r"Conditional plateau $m_{\mathrm{eff}}^{\mathcal{B}}$ ($m=32$)")
    axes[0].set_title("Sink Hijacking Immunity")
    axes[0].grid(True, alpha=0.3)
    axes[0].legend(fontsize=7.5)

    for op in df_cont["operator"].unique():
        sub = df_cont[df_cont["operator"] == op]
        axes[1].plot(sub["N"], sub["log_span"], marker="^", label=op)
    axes[1].set_xscale("log")
    axes[1].set_xlabel("Sequence length $N$")
    axes[1].set_ylabel(r"$\log(p_{\max}/p_{\min})$ on $[-6, 0]$")
    axes[1].set_title("Continuous-Spectrum Non-Degeneracy")
    axes[1].grid(True, alpha=0.3)
    axes[1].legend(fontsize=8)

    for alpha in [1.0, 2.0]:
        sub = df_h[df_h["alpha"] == alpha]
        axes[2].plot(sub["h"], sub["m_eff_ratio"], marker="o", label=rf"$m_{{\mathrm{{eff}}}}/m$ ($\alpha={alpha:g}$)")
        axes[2].plot(sub["h"], sub["bg_mass_R"], marker="x", linestyle="--", label=rf"$R$ ($\alpha={alpha:g}$)")
    axes[2].axvline(0.8, color="gray", linestyle=":", label=r"$4\epsilon=0.8$")
    axes[2].axvline(2.3, color="black", linestyle=":", label=r"$\Delta_{\min}=2.3$")
    axes[2].set_xscale("log")
    axes[2].set_xlabel("Bandwidth $h$")
    axes[2].set_ylabel("Ratio")
    axes[2].set_title(r"Bandwidth $h$ Valid Window ($[4\epsilon, \Delta_{\min}]$)")
    axes[2].grid(True, alpha=0.3)
    axes[2].legend(fontsize=7)
    plt.tight_layout()
    plt.savefig(fig_dir / "robustness_and_h_sensitivity.png", dpi=180)
    plt.close(fig)

    # Fig 4: Theorem 5.2 sign flip in active-background noisy plateaus
    nc = df_ctrl[df_ctrl["mode"] == "noisy"].sort_values("alpha")
    fig, ax = plt.subplots(figsize=(5.5, 3.8))
    ax.axhline(0.0, color="black", linewidth=0.8, linestyle="--")
    ax.plot(nc["alpha"], nc["C21_dR_db"] * 1e4, "o-", color="#d81b60", label=r"Empirical $\partial_\beta R \times 10^4$")
    ax.plot(nc["alpha"], nc["C21_thm52_pred"] * 1e4, "s--", color="#1f5fbf", label=r"Theorem 5.2 prediction $\times 10^4$")
    ax.set_xlabel(r"Tail parameter $\alpha$")
    ax.set_ylabel(r"$\partial_\beta R \times 10^4$ (active background $R > 0$)")
    ax.set_title(r"Theorem 5.2: Exact Zero at $\alpha=2$ & Sign Flip at $\alpha>2$")
    ax.grid(True, alpha=0.3)
    ax.legend()
    plt.tight_layout()
    plt.savefig(fig_dir / "theorem52_sign_flip.png", dpi=180)
    plt.close(fig)

    # Hero 1x3 figure for README / assets
    fig, axs = plt.subplots(1, 3, figsize=(12.2, 3.6), constrained_layout=True)
    im = axs[0].imshow(piv_b.values, origin="lower", aspect="auto", cmap="viridis", vmin=-0.5, vmax=1.5)
    axs[0].set_xticks(range(len(piv_b.columns)), [f"{v:g}" for v in piv_b.columns])
    axs[0].set_yticks(range(len(piv_b.index)), [f"{v:g}" for v in piv_b.index])
    axs[0].set_xlabel(r"Target $\beta$")
    axs[0].set_ylabel(r"Tail $\alpha$")
    axs[0].set_title(r"(a) Measured $\beta_{\mathrm{eff}}(\beta, \alpha)$", loc="left")
    for r in range(len(piv_b.index)):
        for c in range(len(piv_b.columns)):
            val = piv_b.values[r, c]
            txt = f"{val:.2f}" if np.isfinite(val) else "–"
            axs[0].text(c, r, txt, ha="center", va="center", fontsize=6.5, color="white" if np.isfinite(val) and val < 0.7 else "black")
    fig.colorbar(im, ax=axs[0], shrink=0.88)

    gap_palette = {
        "Softmax": ("#4d4d4d", "--", "o"),
        "Diffmax(0.5)": ("#e08214", "-", "v"),
        "HarmonicOWL(1.0)": ("#6a1b9a", "-.", "^"),
        "Shrinkmax(0.75,0.5)": ("#2e7d32", ":", "s"),
        "Shrinkmax(0.75,1.0)": ("#1f5fbf", "-", "D"),
        "Shrinkmax(0.75,2.0)": ("#d81b60", "-", "o"),
    }
    for op, (col, ls, mk) in gap_palette.items():
        sub = df_gaps[df_gaps["operator"] == op]
        axs[1].plot(sub["N"], sub["Delta_req"], ls, color=col, marker=mk, markersize=4, label=op)
    axs[1].set_xscale("log", base=2)
    axs[1].set_yscale("log")
    axs[1].set_xlabel("Context length $N$")
    axs[1].set_ylabel(r"Required gap $\Delta_{\mathrm{req}}(r=0.1)$")
    axs[1].set_title("(b) Tail Gap Complexity", loc="left")
    axs[1].grid(True, alpha=0.25)
    axs[1].legend(fontsize=6.5, loc="upper left")

    axs[2].axhline(0.0, color="black", linewidth=0.7, linestyle="--")
    axs[2].plot(nc["alpha"], nc["C21_dR_db"] * 1e4, "o-", color="#d81b60", markersize=5, label=r"Empirical $\partial_\beta R$")
    axs[2].plot(nc["alpha"], nc["C21_thm52_pred"] * 1e4, "s--", color="#1f5fbf", markersize=4.5, label="Thm 5.2 formula")
    axs[2].set_xlabel(r"Tail $\alpha$ (active $R > 0$)")
    axs[2].set_ylabel(r"$\partial_\beta R \times 10^4$")
    axs[2].set_title(r"(c) Thm 5.2 Zero ($\alpha=2$) & Sign Flip", loc="left")
    axs[2].grid(True, alpha=0.25)
    axs[2].legend(fontsize=7, loc="upper right")

    Path("assets").mkdir(exist_ok=True)
    fig.savefig("assets/shrinkmax_response_space.png", dpi=240)
    fig.savefig(fig_dir / "shrinkmax_response_space.png", dpi=240)
    plt.close(fig)

    sh_2 = df_sweep[(df_sweep["beta"] == 0.75) & (df_sweep["alpha"] == 2.0)].iloc[0]
    sh_1 = df_sweep[(df_sweep["beta"] == 0.75) & (df_sweep["alpha"] == 1.0)].iloc[0]
    sh_05 = df_sweep[(df_sweep["beta"] == 0.75) & (df_sweep["alpha"] == 0.5)].iloc[0]

    metrics = {
        "beta_eff_at_075_alpha05": float(sh_05["beta_eff"]),
        "beta_eff_at_075_alpha10": float(sh_1["beta_eff"]),
        "beta_eff_at_075_alpha20": float(sh_2["beta_eff"]),
        "uncomp_beta_eff_at_075_alpha20": float(sh_2["beta_eff_uncomp"]),
        "sparse_plateau_m256_meff_ratio_shrinkmax": float(
            df_sparse[(df_sparse["m"] == 256) & (df_sparse["operator"] == "Shrinkmax(0.75,2.0)")]["m_eff_ratio"].iloc[0]
        ),
        "sparse_plateau_m256_meff_ratio_sparsemax": float(
            df_sparse[(df_sparse["m"] == 256) & (df_sparse["operator"] == "Sparsemax")]["m_eff_ratio"].iloc[0]
        ),
        "thm52_noisy_active_R_min": float(noisy_ctrl["R"].min()),
        "thm52_noisy_dR_db_alpha05": float(noisy_ctrl.loc[0.5, "C21_dR_db"]),
        "thm52_noisy_dR_db_alpha10": float(noisy_ctrl.loc[1.0, "C21_dR_db"]),
        "thm52_noisy_dR_db_alpha15": float(noisy_ctrl.loc[1.5, "C21_dR_db"]),
        "thm52_noisy_dR_db_alpha20": float(noisy_ctrl.loc[2.0, "C21_dR_db"]),
        "thm52_noisy_dR_db_alpha25": float(noisy_ctrl.loc[2.5, "C21_dR_db"]),
        "thm52_max_rel_err_nonzero": float(noisy_ctrl.loc[[0.5, 1.0, 1.5, 2.5], "rel_err_thm52"].max()),
        "elapsed_sec": round(time.perf_counter() - t0, 3),
    }
    (out_dir / "metrics.json").write_text(json.dumps(metrics, indent=2))
    (out_dir / "run.log").write_text(
        f"Response-space audit completed in {metrics['elapsed_sec']}s\n"
        + "\n".join(logs)
        + "\n=== Baselines beta_eff ===\n"
        + df_base.to_string(index=False)
        + "\n=== Control Matrix (Theorem 5.2 Active Background) ===\n"
        + df_ctrl.to_string(index=False)
        + "\n"
    )
    print(json.dumps(metrics, indent=2))


if __name__ == "__main__":
    main()
