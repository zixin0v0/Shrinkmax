"""Zero-CU Host-CPU Kill-Part & Geometry Forward Audit (Step 3.3 & Step 5.3 Panels A & B).

Executes entirely on host CPU (0 CU) over verified local checkpoints:
- Panel A (Trigger 2L2H, L=128):
  1. Exact attention-output error decomposition through W_O INCLUDING exact cross term:
       e_plateau(p) = W_O sum_{i in B} (p_i - M_B/m)(v_i - vbar_B)
       e_tail(p)    = W_O sum_{j not in B} p_j (v_j - vbar_B)
       e_mass(p)    = W_O (M_tot - 1) vbar_B   (exact 0 for simplex; explicit for sub-stochastic)
     verifying |E_total - (E_plateau + E_tail + C_cross)| < 1e-6.
  2. Separates attention-output error from end-to-end task error (trig_mse, untrig_mse, untrig_bos_mass).
  3. Sweeps finite (alpha, tau) on frozen QKV of trained Shrinkmax 2D Val checkpoints to form the
     explicitly labeled `empirical_separable_envelope_frozen_qkv`.
  4. Evaluates frozen-QKV counterfactual eta <- 0 shutdown (keeping QKV and alpha fixed) on
     Shrinkmax 2D Val, Shrinkmax Fixed Val, and Compensated (0.5, 2.0) checkpoints.
- Panel B (Counting 12k L=512 + TSF real_attention_audit.json):
  1. Layerwise intra-plateau std sigma_delta, worst-case background gap Delta_bg, BOS gap Delta_BOS,
     local multiplicity n_h, normalized effective support m_eff = (sum p)^2 / sum p^2,
     background mass, unmasked exact sparsity, and eta <- 0 counterfactual on Counting 12k checkpoints.
  2. Aggregates `reproduction/forecasting/results/real_attention_audit.json` across
     Vanilla Transformer, PatchTST, and TimeBridge under consistent bandwidth conventions.
"""
from __future__ import annotations

import csv
import json
import math
import sys
from collections import defaultdict
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch import Tensor

REPO_ROOT = Path(__file__).resolve().parents[1]
ICML_DIR = REPO_ROOT / "icml_colab"
DELIV_DIR = ICML_DIR / "deliverables"
MECH_DIR = DELIV_DIR / "mechanism"

sys.path.insert(0, str(REPO_ROOT / "src"))
sys.path.insert(0, str(REPO_ROOT / "reproduction" / "algorithmic"))

from shrinkmax.baselines import tsallis_normalize  # noqa: E402
from shrinkmax._module import Shrinkmax  # noqa: E402
import run_trigger_averaging as rta  # noqa: E402
import run_histogram_counting as rhc  # noqa: E402


def _load_val_selections() -> dict[str, Any]:
    p = ICML_DIR / "val_selections.json"
    return json.loads(p.read_text()) if p.exists() else {}


def _infer_trigger_spec(ckpt_path: Path, ckpt_obj: dict[str, Any]) -> dict[str, Any]:
    meta = ckpt_obj.get("meta") if isinstance(ckpt_obj.get("meta"), dict) else {}
    stem = ckpt_path.stem
    seed = int(meta.get("seed", stem.split("_seed")[-1]))
    label = stem.rsplit("_seed", 1)[0]
    val_sels = _load_val_selections()

    # Map checkpoint label -> exact build_normalizer arguments
    norm_name = meta.get("normalizer") or label
    h_val = float(meta.get("h", 0.5))
    init_beta = meta.get("init_beta")
    init_alpha = meta.get("init_alpha")
    init_tau = meta.get("init_tau")

    if label == "shrinkmax_2d_val":
        norm_name = "shrinkmax_learnable"
        sp = val_sels.get("trigger:shrinkmax_2d", {}).get("selected_params", {})
        h_val = float(sp.get("h", h_val))
        init_beta = sp.get("init_beta", 0.5)
        init_alpha = sp.get("init_alpha", 1.5)
    elif label == "shrinkmax_fixed_val":
        norm_name = "shrinkmax_fixed"
        sp = val_sels.get("trigger:shrinkmax_fixed", {}).get("selected_params", {})
        h_val = float(sp.get("h", h_val))
        init_beta = sp.get("init_beta", 0.5)
        init_alpha = sp.get("init_alpha", 1.5)
    elif label == "tsallis1d_temp_val":
        norm_name = "tsallis1d_temp"
        sp = val_sels.get("trigger:tsallis1d_temp", {}).get("selected_params", {})
        init_alpha = sp.get("init_alpha", 1.5)
        init_tau = sp.get("init_tau", 1.0)
    elif label == "A1_tsallis1d":
        norm_name = "tsallis1d"
    elif label == "A3_fixed_contraction_learnable":
        norm_name = "fixed_contraction"
    elif label == "A3_fixed_contraction_const":
        norm_name = "fixed_contraction_const"

    return {
        "label": label,
        "norm_name": norm_name,
        "seed": seed,
        "h": h_val,
        "init_beta": init_beta,
        "init_alpha": init_alpha,
        "init_tau": init_tau,
        "is_substochastic": norm_name in ("softpick", "cbas"),
    }


def _compute_trigger_decomposition_from_rows(
    attn_rows: Tensor,
    v: Tensor,
    W_O: Tensor,
    j_idx: Tensor,
) -> dict[str, float]:
    """Compute exact Trigger 2L2H attention-output error decomposition given pre-sliced triggered rows attn_rows: (B, H, L)."""
    B, H, L, d_h = v.shape
    d_model = W_O.shape[0]
    W_O_heads = W_O.view(d_model, H, d_h)

    e_plat_sq_list, e_tail_sq_list, e_mass_sq_list, cross_list, tot_sq_list, recon_err_list = [], [], [], [], [], []
    m_eff_norm_list, m_eff_unnorm_list, attn_mass_list, bos_mass_trig_list, unmasked_zero_list = [], [], [], [], []
    all_zero_rows = 0
    total_rows = 0

    for b in range(B):
        t = int(j_idx[b].item())
        m = t
        if m < 1:
            continue
        e_plat_sum = torch.zeros(d_model, dtype=torch.float64)
        e_tail_sum = torch.zeros(d_model, dtype=torch.float64)
        e_mass_sum = torch.zeros(d_model, dtype=torch.float64)
        for h_i in range(H):
            p = attn_rows[b, h_i, : t + 1].to(torch.float64)
            vh = v[b, h_i, : t + 1, :].to(torch.float64)
            wo = W_O_heads[:, h_i, :].to(torch.float64)

            total_rows += 1
            m_tot = float(p.sum().item())
            p_sq = float(p.pow(2).sum().item())
            attn_mass_list.append(m_tot)
            bos_mass_trig_list.append(float(p[0].item()))
            unmasked_zero_list.append(float((p == 0).to(torch.float64).mean().item()))
            if m_tot <= 1e-12:
                all_zero_rows += 1
                m_eff_norm_list.append(0.0)
                m_eff_unnorm_list.append(0.0)
            else:
                m_eff_norm_list.append((m_tot * m_tot) / max(p_sq, 1e-12))
                m_eff_unnorm_list.append(1.0 / max(p_sq, 1e-12))

            v_plat = vh[1 : t + 1]
            v_bar = v_plat.mean(dim=0)
            p_plat = p[1 : t + 1]
            M_B = p_plat.sum()
            diff_plat = ((p_plat - M_B / float(m)).unsqueeze(-1) * (v_plat - v_bar.unsqueeze(0))).sum(dim=0)
            diff_tail = p[0] * (vh[0] - v_bar)
            diff_mass = (p.sum() - 1.0) * v_bar

            ep_h = wo @ diff_plat
            et_h = wo @ diff_tail
            em_h = wo @ diff_mass
            direct_h = wo @ ((p.unsqueeze(-1) * vh).sum(dim=0) - v_bar)
            recon_err_list.append(float((direct_h - (ep_h + et_h + em_h)).abs().max().item()))

            e_plat_sum = e_plat_sum + ep_h
            e_tail_sum = e_tail_sum + et_h
            e_mass_sum = e_mass_sum + em_h

        ep_sq = float(e_plat_sum.pow(2).sum().item())
        et_sq = float(e_tail_sum.pow(2).sum().item())
        em_sq = float(e_mass_sum.pow(2).sum().item())
        cross = float(2.0 * torch.dot(e_plat_sum, e_tail_sum).item())
        tot_sq = float((e_plat_sum + e_tail_sum).pow(2).sum().item())
        recon_err_list.append(abs(tot_sq - (ep_sq + et_sq + cross)))

        e_plat_sq_list.append(ep_sq)
        e_tail_sq_list.append(et_sq)
        e_mass_sq_list.append(em_sq)
        cross_list.append(cross)
        tot_sq_list.append(tot_sq)

    mean_ep = float(np.mean(e_plat_sq_list))
    mean_et = float(np.mean(e_tail_sq_list))
    mean_cr = float(np.mean(cross_list))
    mean_tot = float(np.mean(tot_sq_list))
    return {
        "E_plateau": mean_ep,
        "E_tail": mean_et,
        "E_mass_deficit": float(np.mean(e_mass_sq_list)),
        "cross_term": mean_cr,
        "E_total_plat_plus_tail": mean_tot,
        "cross_to_sum_ratio": abs(mean_cr) / max(mean_ep + mean_et, 1e-12),
        "max_identity_err": float(max(recon_err_list)) if recon_err_list else 0.0,
        "trig_attn_mass_mean": float(np.mean(attn_mass_list)),
        "trig_bos_mass_mean": float(np.mean(bos_mass_trig_list)),
        "trig_m_eff_norm": float(np.mean(m_eff_norm_list)),
        "trig_m_eff_unnorm": float(np.mean(m_eff_unnorm_list)),
        "trig_unmasked_zero_frac": float(np.mean(unmasked_zero_list)),
        "trig_all_zero_row_frac": float(all_zero_rows / max(total_rows, 1)),
    }


def _compute_trigger_decomposition_for_attn(
    scores: Tensor,
    v: Tensor,
    W_O: Tensor,
    attn: Tensor,
    j_idx: Tensor,
) -> dict[str, float]:
    """Compute exact Trigger 2L2H attention-output error decomposition at triggered queries t = j_b."""
    B = v.shape[0]
    attn_rows = attn[torch.arange(B), :, j_idx, :]
    return _compute_trigger_decomposition_from_rows(attn_rows, v, W_O, j_idx)


def _eval_trigger_model_with_override(
    model: rta.TriggerAvgTransformer,
    eval_xyj: tuple[Tensor, Tensor, Tensor],
    override_fn: Any = None,
) -> tuple[dict[str, float], dict[int, dict[str, float]]]:
    """Run Trigger 2L2H forward (optionally overriding norm_op per layer), returning end-to-end task metrics AND per-layer decomposition."""
    X, Y, J = eval_xyj
    B, L, D = X.shape
    x = X.clone()
    all_attn = []
    layer_decomps: dict[int, dict[str, float]] = {}

    for l_idx, layer in enumerate(model.layers):
        q = layer.W_Q(x).view(B, L, layer.num_heads, layer.d_head).transpose(1, 2)
        k = layer.W_K(x).view(B, L, layer.num_heads, layer.d_head).transpose(1, 2)
        v = layer.W_V(x).view(B, L, layer.num_heads, layer.d_head).transpose(1, 2)
        scores = torch.matmul(q, k.transpose(2, 3))
        if override_fn is not None:
            attn = override_fn(l_idx, layer, scores)
        else:
            attn = layer.norm_op(scores, is_causal=True)
        layer_decomps[l_idx] = _compute_trigger_decomposition_for_attn(scores, v, layer.W_O.weight, attn, J)
        ctx = torch.matmul(attn, v).transpose(1, 2).contiguous().view(B, L, layer.num_heads * layer.d_head)
        x = x + layer.W_O(ctx)
        all_attn.append(attn)

    sq = (x - Y).pow(2).mean(dim=-1)  # (B, L)
    pos = torch.arange(L).unsqueeze(0)
    is_trig = pos == J.unsqueeze(1)
    is_untrig = ~is_trig
    is_untrig_nonbos = is_untrig & (pos >= 1)

    bos_sum = 0.0
    bos_cnt = 0
    for attn in all_attn:
        mask = is_untrig_nonbos.unsqueeze(1).expand(B, attn.shape[1], L)
        bos_sum += float(attn[:, :, :, 0][mask].sum().item())
        bos_cnt += int(mask.sum().item())

    task_metrics = {
        "e2e_trig_mse": float(sq[is_trig].mean().item()),
        "e2e_untrig_mse": float(sq[is_untrig].mean().item()),
        "e2e_untrig_bos_mass": bos_sum / max(bos_cnt, 1),
    }
    return task_metrics, layer_decomps


def run_panel_a_trigger_audit() -> list[dict[str, Any]]:
    """Run Panel A exact decomposition, frozen-QKV eta<-0 counterfactuals, and empirical separable envelope."""
    rta.set_seed(99999)
    eval_xyj = rta.sample_trigger_batch(batch_size=128, seq_len=128, d_model=16, device=torch.device("cpu"))

    ckpt_dir = REPO_ROOT / "reproduction" / "algorithmic" / "checkpoints" / "trigger_averaging_2L2H"
    target_labels = [
        "softmax", "entmax15", "sparsemax", "diffmax", "assmax", "asentmax",
        "softpick", "cbas", "harmonic_owl", "sparse_owl",
        "tsallis1d_temp_val", "shrinkmax_fixed_val", "shrinkmax_2d_val",
        "shrinkmax_sparse", "shrinkmax_exp", "shrinkmax_heavy", "shrinkmax_learnable",
    ]
    cf_labels = {"shrinkmax_2d_val", "shrinkmax_fixed_val", "shrinkmax_sparse", "shrinkmax_learnable"}

    rows: list[dict[str, Any]] = []
    envelope_done = False

    with torch.no_grad():
        for lbl in target_labels:
            for seed in (2021, 2022, 2023):
                cp = ckpt_dir / f"{lbl}_seed{seed}.pt"
                if not cp.exists():
                    continue
                obj = torch.load(cp, map_location="cpu", weights_only=False)
                spec = _infer_trigger_spec(cp, obj)
                model = rta.TriggerAvgTransformer(
                    d_model=16, num_heads=2, num_layers=2,
                    norm_name=spec["norm_name"], h=spec["h"],
                    init_beta=spec["init_beta"], init_alpha=spec["init_alpha"], init_tau=spec["init_tau"],
                )
                model.load_state_dict(obj["model_state_dict"], strict=True)
                model.eval()

                task_m, l_decomps = _eval_trigger_model_with_override(model, eval_xyj, override_fn=None)
                for l_idx, dec in l_decomps.items():
                    assert dec["max_identity_err"] < 1e-6, f"Decomposition identity violated: {dec['max_identity_err']}"
                    rows.append({
                        "record_type": "end_to_end_trained",
                        "label": lbl,
                        "normalizer": spec["norm_name"],
                        "is_substochastic": spec["is_substochastic"],
                        "seed": seed,
                        "layer": l_idx,
                        "sweep_alpha": "",
                        "sweep_tau": "",
                        **task_m,
                        **dec,
                    })

                # Counterfactual eta <- 0 shutdown on trained Shrinkmax checkpoints (frozen QKV & alpha)
                if lbl in cf_labels:
                    def _eta_zero_override(l_idx: int, layer: nn.Module, scores: Tensor) -> Tensor:
                        op = layer.norm_op
                        if isinstance(op, Shrinkmax):
                            _, alpha_cur = op.current_params()
                            if isinstance(alpha_cur, Tensor):
                                alpha_use = alpha_cur.to(device=scores.device, dtype=torch.float32)
                            else:
                                alpha_use = float(alpha_cur)
                            return tsallis_normalize(scores.float(), alpha=alpha_use, dim=-1, is_causal=True).to(scores.dtype)
                        return op(scores, is_causal=True)

                    cf_task, cf_decomps = _eval_trigger_model_with_override(model, eval_xyj, override_fn=_eta_zero_override)
                    for l_idx, dec in cf_decomps.items():
                        assert dec["max_identity_err"] < 1e-6
                        rows.append({
                            "record_type": "counterfactual_eta_zero_frozen_qkv",
                            "label": f"{lbl}__eta_zero_cf",
                            "normalizer": spec["norm_name"],
                            "is_substochastic": False,
                            "seed": seed,
                            "layer": l_idx,
                            "sweep_alpha": "",
                            "sweep_tau": "",
                            **cf_task,
                            **dec,
                        })

                # Empirical separable (alpha, tau) response envelope on frozen QKV of shrinkmax_2d_val (all 3 seeds)
                # Slice ONLY the triggered query row t=j_b per sample (128x faster than normalizing all L=128 rows!)
                if lbl == "shrinkmax_2d_val":
                    alphas_grid = [0.5, 0.75, 1.0, 1.25, 1.5, 1.75, 2.0, 2.5]
                    taus_grid = [0.25, 0.5, 0.75, 1.0, 1.5, 2.0, 3.0, 5.0, 10.0]
                    X, Y, J = eval_xyj
                    B_sz, L_sz, _ = X.shape
                    b_arange = torch.arange(B_sz)
                    k_pos = torch.arange(L_sz).unsqueeze(0)  # (1, L)
                    valid_causal = (k_pos <= J.unsqueeze(1)).unsqueeze(1)  # (B, 1, L) True where valid
                    x_cur = X.clone()
                    for l_idx, layer in enumerate(model.layers):
                        q = layer.W_Q(x_cur).view(B_sz, L_sz, layer.num_heads, layer.d_head).transpose(1, 2)
                        k = layer.W_K(x_cur).view(B_sz, L_sz, layer.num_heads, layer.d_head).transpose(1, 2)
                        v = layer.W_V(x_cur).view(B_sz, L_sz, layer.num_heads, layer.d_head).transpose(1, 2)
                        scores = torch.matmul(q, k.transpose(2, 3))
                        # Extract triggered query row only: (B, H, L)
                        s_trig = scores[b_arange, :, J, :].float()
                        mask_bhl = valid_causal.expand(B_sz, layer.num_heads, L_sz)
                        for a_sw in alphas_grid:
                            for t_sw in taus_grid:
                                attn_trig = tsallis_normalize(s_trig * t_sw, alpha=a_sw, dim=-1, mask=mask_bhl, is_causal=False)
                                # Place into lightweight (B, H, L, L) view or compute directly via helper
                                dec_sw = _compute_trigger_decomposition_from_rows(attn_trig, v, layer.W_O.weight, J)
                                rows.append({
                                    "record_type": "empirical_separable_envelope_frozen_qkv",
                                    "label": f"separable_envelope_from_{lbl}",
                                    "normalizer": "tsallis_separable_sweep",
                                    "is_substochastic": False,
                                    "seed": seed,
                                    "layer": l_idx,
                                    "sweep_alpha": a_sw,
                                    "sweep_tau": t_sw,
                                    "e2e_trig_mse": "",
                                    "e2e_untrig_mse": "",
                                    "e2e_untrig_bos_mass": "",
                                    **dec_sw,
                                })
                        attn_tr = layer.norm_op(scores, is_causal=True)
                        ctx_tr = torch.matmul(attn_tr, v).transpose(1, 2).contiguous().view(B_sz, L_sz, layer.num_heads * layer.d_head)
                        x_cur = x_cur + layer.W_O(ctx_tr)
                    envelope_done = True

    fieldnames = [
        "record_type", "label", "normalizer", "is_substochastic", "seed", "layer", "sweep_alpha", "sweep_tau",
        "e2e_trig_mse", "e2e_untrig_mse", "e2e_untrig_bos_mass",
        "E_plateau", "E_tail", "E_mass_deficit", "cross_term", "E_total_plat_plus_tail",
        "cross_to_sum_ratio", "max_identity_err",
        "trig_attn_mass_mean", "trig_bos_mass_mean", "trig_m_eff_norm", "trig_m_eff_unnorm",
        "trig_unmasked_zero_frac", "trig_all_zero_row_frac",
    ]
    with (MECH_DIR / "panel_a_trigger_error_decomposition.csv").open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fieldnames)
        w.writeheader()
        w.writerows(rows)
    return rows


def _local_multiplicity(scores_row: Tensor, h: float) -> float:
    """Kernel local multiplicity n_h(s_i) = sum_j exp(-0.5*((s_i - s_j)/h)^2) evaluated at the top-1 score."""
    s_max = scores_row.max()
    diff = (scores_row - s_max) / max(h, 1e-6)
    return float(torch.exp(-0.5 * diff.pow(2)).sum().item())


def run_panel_b_counting_and_tsf_audit() -> list[dict[str, Any]]:
    """Run Panel B: Counting 12k layerwise score geometry (L=512) + eta<-0 counterfactual + TSF real_attention_audit aggregation."""
    rng = np.random.default_rng(77777)
    X_512, Y_512 = rhc.sample_histogram_batch(rng, batch_size=8, seq_len=512, vocab_a=64, max_count=32)

    ckpt_dir = REPO_ROOT / "reproduction" / "algorithmic" / "checkpoints" / "histogram_counting_12k"
    val_sels = _load_val_selections()
    target_labels = [
        "softmax", "entmax15", "sparsemax", "diffmax", "assmax", "asentmax",
        "harmonic_owl", "sparse_owl", "tsallis1d_temp_val", "shrinkmax_fixed_val", "shrinkmax_2d_val",
    ]
    cf_labels = {"shrinkmax_2d_val", "shrinkmax_fixed_val"}

    rows: list[dict[str, Any]] = []

    with torch.no_grad():
        for lbl in target_labels:
            for seed in (2021, 2022, 2023):
                cp = ckpt_dir / f"{lbl}_seed{seed}.pt"
                if not cp.exists():
                    continue
                obj = torch.load(cp, map_location="cpu", weights_only=False)
                meta = obj.get("meta") if isinstance(obj.get("meta"), dict) else {}
                norm_name = meta.get("normalizer") or lbl
                h_val = float(meta.get("h", 0.5))
                ib, ia, it = meta.get("init_beta"), meta.get("init_alpha"), meta.get("init_tau")
                if lbl == "shrinkmax_2d_val":
                    norm_name = "shrinkmax_learnable"
                    sp = val_sels.get("counting:shrinkmax_2d", {}).get("selected_params", {})
                    h_val, ib, ia = float(sp.get("h", 0.5)), sp.get("init_beta", 0.5), sp.get("init_alpha", 1.5)
                elif lbl == "shrinkmax_fixed_val":
                    norm_name = "shrinkmax_fixed"
                    sp = val_sels.get("counting:shrinkmax_fixed", {}).get("selected_params", {})
                    h_val, ib, ia = float(sp.get("h", 1.0)), sp.get("init_beta", 0.5), sp.get("init_alpha", 1.5)
                elif lbl == "tsallis1d_temp_val":
                    norm_name = "tsallis1d_temp"
                    sp = val_sels.get("counting:tsallis1d_temp", {}).get("selected_params", {})
                    ia, it = sp.get("init_alpha", 1.5), sp.get("init_tau", 1.0)

                n_classes = int(obj["model_state_dict"]["head.weight"].shape[0])
                model = rhc.HistogramCountingTransformer(
                    vocab_a=64, d_model=16, n_heads=2, n_layers=2, d_ff=64, n_classes=n_classes,
                    norm_name=norm_name, h=h_val, init_beta=ib, init_alpha=ia, init_tau=it,
                )
                model.load_state_dict(obj["model_state_dict"], strict=True)
                model.eval()

                for mode in (("trained", "counterfactual_eta_zero") if lbl in cf_labels else ("trained",)):
                    B_sz, L_sz = X_512.shape
                    x = model.embed(X_512)
                    layer_stats: list[dict[str, Any]] = []
                    for l_idx, blk in enumerate(model.blocks):
                        h_in = blk["ln1"](x)
                        q = blk["q_norm"](blk["q_proj"](h_in).view(B_sz, L_sz, model.n_heads, model.d_head).transpose(1, 2))
                        k = blk["k_norm"](blk["k_proj"](h_in).view(B_sz, L_sz, model.n_heads, model.d_head).transpose(1, 2))
                        v = blk["v_proj"](h_in).view(B_sz, L_sz, model.n_heads, model.d_head).transpose(1, 2)
                        scores = torch.matmul(q, k.transpose(-1, -2)) * model.scale
                        if mode == "counterfactual_eta_zero" and isinstance(blk["norm_op"], Shrinkmax):
                            _, a_cur = blk["norm_op"].current_params()
                            a_use = a_cur.to(dtype=torch.float32) if isinstance(a_cur, Tensor) else float(a_cur)
                            attn = tsallis_normalize(scores.float(), alpha=a_use, dim=-1, is_causal=False).to(scores.dtype)
                        else:
                            attn = blk["norm_op"](scores)

                        # Measure layerwise score geometry over content queries with multiplicity >= 2
                        sigmas, bg_gaps, bos_gaps, nh_05, nh_025, bg_masses, m_effs, sp_zeros = [], [], [], [], [], [], [], []
                        for b in range(min(B_sz, 8)):  # 8 x 512 = 4096 queries per head -> fast & low-variance
                            toks = X_512[b]  # (L,) index 0 is BOS (64)
                            for head_i in range(model.n_heads):
                                sc = scores[b, head_i]  # (L, L)
                                at = attn[b, head_i]    # (L, L)
                                # Sample up to 64 content positions per sequence
                                for qi in range(1, L_sz, 8):
                                    t_id = toks[qi]
                                    same = (toks == t_id)
                                    same[0] = False
                                    m_cnt = int(same.sum().item())
                                    if m_cnt < 2:
                                        continue
                                    bg = (~same)
                                    bg[0] = False
                                    s_row = sc[qi]
                                    p_row = at[qi]
                                    s_same = s_row[same]
                                    s_bar = float(s_same.mean().item())
                                    sigmas.append(float(s_same.std(unbiased=False).item()))
                                    if bg.any():
                                        bg_gaps.append(s_bar - float(s_row[bg].max().item()))
                                        bg_masses.append(float(p_row[bg].sum().item()))
                                    bos_gaps.append(s_bar - float(s_row[0].item()))
                                    nh_05.append(_local_multiplicity(s_row, 0.5))
                                    nh_025.append(_local_multiplicity(s_row, 0.25))
                                    mtot = float(p_row.sum().item())
                                    psq = float(p_row.pow(2).sum().item())
                                    m_effs.append((mtot * mtot) / max(psq, 1e-12) if mtot > 1e-12 else 0.0)
                                    sp_zeros.append(float((p_row == 0).float().mean().item()))

                        layer_stats.append({
                            "layer": l_idx,
                            "sigma_delta_mean": float(np.mean(sigmas)) if sigmas else float("nan"),
                            "delta_bg_median": float(np.median(bg_gaps)) if bg_gaps else float("nan"),
                            "delta_bg_p10": float(np.percentile(bg_gaps, 10)) if bg_gaps else float("nan"),
                            "delta_bos_median": float(np.median(bos_gaps)) if bos_gaps else float("nan"),
                            "median_nh_h0.5": float(np.median(nh_05)) if nh_05 else float("nan"),
                            "median_nh_h0.25": float(np.median(nh_025)) if nh_025 else float("nan"),
                            "bg_mass_mean": float(np.mean(bg_masses)) if bg_masses else float("nan"),
                            "m_eff_norm_mean": float(np.mean(m_effs)) if m_effs else float("nan"),
                            "unmasked_zero_frac": float(np.mean(sp_zeros)) if sp_zeros else float("nan"),
                        })

                        ctx = torch.matmul(attn, v).transpose(1, 2).contiguous().view(B_sz, L_sz, model.d_model)
                        x = x + blk["out_proj"](ctx)
                        h2 = blk["ln2"](x)
                        x = x + blk["ff2"](F.relu(blk["ff1"](h2)))

                    logits = model.head(model.ln_f(x))
                    preds = logits[:, 1:, :].argmax(dim=-1)
                    acc_512 = float((preds == Y_512[:, 1:]).float().mean().item() * 100.0)

                    for ls in layer_stats:
                        rows.append({
                            "domain": "counting_12k_L512",
                            "backbone_or_task": "NoPE-BOS-2L2H-d16",
                            "mode": mode,
                            "label": lbl,
                            "seed": seed,
                            "h_train": h_val,
                            "layer_or_site": f"layer_{ls['layer']}",
                            "task_metric_name": "L512_count_acc_pct",
                            "task_metric_value": round(acc_512, 4),
                            "sigma_delta_mean": round(ls["sigma_delta_mean"], 5),
                            "delta_bg_median": round(ls["delta_bg_median"], 5),
                            "delta_bg_p10": round(ls["delta_bg_p10"], 5),
                            "delta_bos_median": round(ls["delta_bos_median"], 5),
                            "median_nh_h0.25": round(ls["median_nh_h0.25"], 4),
                            "median_nh_h0.5": round(ls["median_nh_h0.5"], 4),
                            "frac_top_nh_ge_2_h0.25": "",
                            "frac_top_nh_ge_2_h0.5": "",
                            "bg_mass_mean": round(ls["bg_mass_mean"], 6),
                            "m_eff_norm_mean": round(ls["m_eff_norm_mean"], 4),
                            "unmasked_zero_frac": round(ls["unmasked_zero_frac"], 6),
                        })

    # Aggregate real_attention_audit.json across TSF backbones under consistent bandwidths
    ra_path = REPO_ROOT / "reproduction" / "forecasting" / "results" / "real_attention_audit.json"
    if ra_path.exists():
        ra = json.loads(ra_path.read_text())
        for case_name, info in sorted(ra.items()):
            if not isinstance(info, dict):
                continue
            base_mse = (info.get("baseline_metrics") or {}).get("test_mse", "")
            for site_name, sd in sorted((info.get("sites") or {}).items()):
                nh_map = sd.get("nh_by_h") or {}
                h025 = nh_map.get("0.25") or {}
                h05 = nh_map.get("0.5") or {}
                rows.append({
                    "domain": "tsf_real_attention_audit",
                    "backbone_or_task": case_name,
                    "mode": "softmax_baseline_audit",
                    "label": "softmax",
                    "seed": 2021,
                    "h_train": info.get("calibrated_h", ""),
                    "layer_or_site": site_name,
                    "task_metric_name": "baseline_test_mse",
                    "task_metric_value": round(float(base_mse), 5) if base_mse != "" else "",
                    "sigma_delta_mean": round(float(sd.get("median_std", 0.0)), 5),
                    "delta_bg_median": round(float(sd.get("median_top1_top2_gap", 0.0)), 5),
                    "delta_bg_p10": round(float(sd.get("median_adj_spacing", 0.0)), 5),
                    "delta_bos_median": "",
                    "median_nh_h0.25": round(float(h025.get("median_nh", 0.0)), 4) if h025 else "",
                    "median_nh_h0.5": round(float(h05.get("median_nh", 0.0)), 4) if h05 else "",
                    "frac_top_nh_ge_2_h0.25": round(float(h025.get("frac_top_nh_ge_2", 0.0)), 4) if h025 else "",
                    "frac_top_nh_ge_2_h0.5": round(float(h05.get("frac_top_nh_ge_2", 0.0)), 4) if h05 else "",
                    "bg_mass_mean": "",
                    "m_eff_norm_mean": "",
                    "unmasked_zero_frac": 0.0,
                })

    fieldnames = [
        "domain", "backbone_or_task", "mode", "label", "seed", "h_train", "layer_or_site",
        "task_metric_name", "task_metric_value",
        "sigma_delta_mean", "delta_bg_median", "delta_bg_p10", "delta_bos_median",
        "median_nh_h0.25", "median_nh_h0.5", "frac_top_nh_ge_2_h0.25", "frac_top_nh_ge_2_h0.5",
        "bg_mass_mean", "m_eff_norm_mean", "unmasked_zero_frac",
    ]
    with (MECH_DIR / "panel_b_counting_and_tsf_geometry.csv").open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fieldnames)
        w.writeheader()
        w.writerows(rows)
    return rows


def main() -> None:
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--panel_b_only", action="store_true")
    args = ap.parse_args()
    MECH_DIR.mkdir(parents=True, exist_ok=True)
    if args.panel_b_only and (MECH_DIR / "panel_a_trigger_error_decomposition.csv").exists():
        with (MECH_DIR / "panel_a_trigger_error_decomposition.csv").open() as f:
            rows_a = list(csv.DictReader(f))
        for r in rows_a:
            r["layer"] = int(r["layer"])
            for k in ("E_plateau", "E_tail", "cross_term", "cross_to_sum_ratio", "trig_attn_mass_mean", "e2e_trig_mse", "e2e_untrig_mse", "e2e_untrig_bos_mass"):
                if r.get(k) not in ("", None):
                    r[k] = float(r[k])
    else:
        rows_a = run_panel_a_trigger_audit()
    rows_b = run_panel_b_counting_and_tsf_audit()
    print(f"[KILL-PART EXTRACTION] Panel A rows={len(rows_a)}, Panel B rows={len(rows_b)}")

    # Print concise scientific audit summary (trained vs eta<-0 counterfactual, exact cross term!)
    print("\n=== PANEL A (Trigger 2L2H L=128 Layer 1, 3-seed mean) ===")
    grp_a: dict[tuple[str, str], list[dict[str, Any]]] = defaultdict(list)
    for r in rows_a:
        if r["layer"] == 1 and r["record_type"] in ("end_to_end_trained", "counterfactual_eta_zero_frozen_qkv"):
            grp_a[(r["record_type"], r["label"])].append(r)
    for (rt, lbl), g in sorted(grp_a.items()):
        print(
            f"  {lbl:34s} (n={len(g)}) | E_plat={np.mean([x['E_plateau'] for x in g]):.5f} "
            f"E_tail={np.mean([x['E_tail'] for x in g]):.5f} cross={np.mean([x['cross_term'] for x in g]):+.5f} "
            f"(|c|/sum={np.mean([x['cross_to_sum_ratio'] for x in g]):.3f}) | "
            f"e2e_trig={np.mean([x['e2e_trig_mse'] for x in g]):.5f} untrig={np.mean([x['e2e_untrig_mse'] for x in g]):.5f} "
            f"bos={np.mean([x['e2e_untrig_bos_mass'] for x in g]):.3f} mass={np.mean([x['trig_attn_mass_mean'] for x in g]):.3f}"
        )

    print("\n=== PANEL B (Counting 12k L=512 Layer 0 & 1 + TSF real_attention_audit) ===")
    grp_b: dict[tuple[str, str, str], list[dict[str, Any]]] = defaultdict(list)
    for r in rows_b:
        if r["domain"] == "counting_12k_L512":
            grp_b[(r["mode"], r["label"], r["layer_or_site"])].append(r)
    for (mode, lbl, lyr), g in sorted(grp_b.items()):
        if lbl in ("softmax", "entmax15", "sparsemax", "tsallis1d_temp_val", "shrinkmax_fixed_val", "shrinkmax_2d_val"):
            print(
                f"  {mode:23s} {lbl:20s} {lyr} | L512_acc={np.mean([x['task_metric_value'] for x in g]):5.1f}% "
                f"sigma_d={np.mean([x['sigma_delta_mean'] for x in g]):.4f} "
                f"D_bg={np.mean([x['delta_bg_median'] for x in g]):.4f} "
                f"D_bos={np.mean([x['delta_bos_median'] for x in g]):.4f} "
                f"nh0.5={np.mean([x['median_nh_h0.5'] for x in g]):.1f} "
                f"bg_m={np.mean([x['bg_mass_mean'] for x in g]):.4f}"
            )
    print("\n=== PANEL B (TSF Real Attention Audit Summary) ===")
    for r in rows_b:
        if r["domain"] == "tsf_real_attention_audit":
            print(
                f"  {r['backbone_or_task']:24s} {r['layer_or_site']:18s} | med_std={r['sigma_delta_mean']} "
                f"gap={r['delta_bg_median']} nh(0.25)={r['median_nh_h0.25']} nh(0.5)={r['median_nh_h0.5']} "
                f"top_ge2(0.25)={r['frac_top_nh_ge_2_h0.25']}"
            )


if __name__ == "__main__":
    main()
