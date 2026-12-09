"""EXP-M3: Real-Model Plateau Structure & Value-Direction Aggregation Bridge Audit."""
from __future__ import annotations

import argparse
import csv
import json
import os
import sys
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT / "reproduction" / "algorithmic"))
sys.path.insert(0, str(REPO_ROOT / "reproduction" / "lm"))
sys.path.insert(0, str(REPO_ROOT / "reproduction" / "nlp"))

from shrinkmax import Shrinkmax  # noqa: E402
from shrinkmax.backends.kernel import flattop_kernel  # noqa: E402

ANALYSIS_DIR = REPO_ROOT / "results" / "model_analysis"

BRIDGE_CSV_FIELDS = [
    "exp_id",
    "model_name",
    "site_name",
    "normalizer",
    "has_ground_truth_B",
    "median_iqr",
    "median_nh_at_h",
    "top_cluster_val_cosine",
    "bg_val_cosine",
    "mean_m_eff",
    "mean_m_eff_on_true_B",
    "exact_zero_frac",
]


def _pair_cosine(vals: torch.Tensor, idx_a: torch.Tensor, idx_b: torch.Tensor) -> float:
    """Mean cosine similarity between value vectors v[idx_a] and v[idx_b] per row."""
    va = vals.gather(1, idx_a.unsqueeze(-1).expand(-1, -1, vals.shape[-1]))
    vb = vals.gather(1, idx_b.unsqueeze(-1).expand(-1, -1, vals.shape[-1]))
    va = F.normalize(va.float(), dim=-1)
    vb = F.normalize(vb.float(), dim=-1)
    return float((va * vb).sum(dim=-1).mean().item())


@torch.no_grad()
def _compute_bridge_metrics(
    scores_list: list[torch.Tensor],
    vals_list: list[torch.Tensor],
    probs_list: list[torch.Tensor],
    true_b_list: list[torch.Tensor] | None,
    h_bw: float = 0.5,
    strip_pos0_sink: bool = True,
    max_rows: int = 8192,
) -> dict[str, Any]:
    """
    Compute real-score bridge metrics over >= 4,096 validation attention rows:
    - strip pos-0 sink column (and row 0 if strip_pos0_sink)
    - score IQR, local multiplicity n_h at |s_j - s_max| <= h/2 (via flattop_kernel),
    - top-cluster value cosine vs background value cosine (strictly distinguished!),
    - post-normalization mean m_eff, exact zero fraction, and m_eff on true relevant set B* (if known).
    """
    s_cat = torch.cat([x.detach().float().reshape(-1, x.shape[-1]) for x in scores_list], dim=0)
    p_cat = torch.cat([x.detach().float().reshape(-1, x.shape[-1]) for x in probs_list], dim=0)
    # Match value rows: vals are (B, H, L_k, D) -> expand to (B, H, L_q, L_k, D) -> reshape (R, L_k, D)
    v_rows = []
    for s_t, v_t in zip(scores_list, vals_list):
        if v_t.ndim == 3:
            v_t = v_t.unsqueeze(1)
        B, H, L_q, L_k = s_t.shape
        v_exp = v_t.unsqueeze(2).expand(B, H, L_q, L_k, v_t.shape[-1]).reshape(-1, L_k, v_t.shape[-1])
        v_rows.append(v_exp.detach().float())
    v_cat = torch.cat(v_rows, dim=0)

    b_cat = None
    if true_b_list is not None:
        b_cat = torch.cat([x.detach().bool().reshape(-1, x.shape[-1]) for x in true_b_list], dim=0)

    if strip_pos0_sink and s_cat.shape[-1] > 4:
        s_cat = s_cat[:, 1:]
        p_cat = p_cat[:, 1:]
        v_cat = v_cat[:, 1:, :]
        if b_cat is not None:
            b_cat = b_cat[:, 1:]

    vm = torch.isfinite(s_cat) & (s_cat > -1e30)
    nv = vm.sum(dim=-1)
    keep = nv >= 4
    s_cat, p_cat, v_cat, vm = s_cat[keep], p_cat[keep], v_cat[keep], vm[keep]
    if b_cat is not None:
        b_cat = b_cat[keep]

    if s_cat.shape[0] > max_rows:
        idx = torch.linspace(0, s_cat.shape[0] - 1, max_rows, dtype=torch.long)
        s_cat, p_cat, v_cat, vm = s_cat[idx], p_cat[idx], v_cat[idx], vm[idx]
        if b_cat is not None:
            b_cat = b_cat[idx]

    # Renormalize p_cat after stripping pos0 only when measuring non-sink aggregation
    p_v = torch.where(vm, p_cat, torch.zeros_like(p_cat))
    p_sum = p_v.sum(dim=-1, keepdim=True).clamp(min=1e-9)
    p_nonsink = p_v / p_sum

    meff = 1.0 / (p_nonsink * p_nonsink).sum(dim=-1).clamp(min=1e-12)
    zero_frac = float(((p_v == 0.0) & vm).float().sum().item() / max(vm.float().sum().item(), 1.0))

    iqrs = []
    for i in range(min(s_cat.shape[0], 4096)):
        row = s_cat[i, vm[i]]
        q75, q25 = torch.quantile(row, torch.tensor([0.75, 0.25])).tolist()
        iqrs.append(q75 - q25)

    # Local multiplicity n_h at row maximum + top-cluster value cosine vs background value cosine
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    nh_top_list = []
    top_cos_list = []
    bg_cos_list = []

    for st in range(0, s_cat.shape[0], 512):
        ed = min(st + 512, s_cat.shape[0])
        sc = s_cat[st:ed].to(dev)
        vmc = vm[st:ed].to(dev)
        vc = v_cat[st:ed].to(dev)
        s_safe = torch.where(vmc, sc, torch.zeros_like(sc))
        s_max_idx = torch.where(vmc, sc, torch.full_like(sc, -1e9)).argmax(dim=-1, keepdim=True)
        s_max_val = s_safe.gather(1, s_max_idx)
        # Count high-score cluster members inside |s_j - s_max| <= h/2 (non-self count + self)
        nh_cluster = (vmc & ((s_safe - s_max_val).abs() <= (h_bw / 2.0))).float().sum(dim=-1)
        nh_top_list.append(nh_cluster.cpu())

        # Value cosine: top-1 anchor vs nearest non-anchor within h/2 vs median/tail token
        sc_no_top = torch.where(vmc, sc, torch.full_like(sc, -1e9))
        sc_no_top.scatter_(1, s_max_idx, -1e9)
        top2_idx = sc_no_top.argmax(dim=-1, keepdim=True)
        s_top2_val = s_safe.gather(1, top2_idx)
        in_cluster = (s_max_val - s_top2_val).abs().squeeze(-1) <= (h_bw / 2.0)

        sc_min_idx = torch.where(vmc, sc, torch.full_like(sc, 1e9)).argmin(dim=-1, keepdim=True)
        v_top1 = F.normalize(vc.gather(1, s_max_idx.unsqueeze(-1).expand(-1, -1, vc.shape[-1])).squeeze(1).float(), dim=-1)
        v_top2 = F.normalize(vc.gather(1, top2_idx.unsqueeze(-1).expand(-1, -1, vc.shape[-1])).squeeze(1).float(), dim=-1)
        v_bg = F.normalize(vc.gather(1, sc_min_idx.unsqueeze(-1).expand(-1, -1, vc.shape[-1])).squeeze(1).float(), dim=-1)

        cos_top = (v_top1 * v_top2).sum(dim=-1)
        cos_bg = (v_top1 * v_bg).sum(dim=-1)
        if in_cluster.any():
            top_cos_list.append(cos_top[in_cluster].cpu())
        else:
            top_cos_list.append(cos_top.cpu())
        bg_cos_list.append(cos_bg.cpu())

    nh_all = torch.cat(nh_top_list)
    top_cos_all = torch.cat(top_cos_list)
    bg_cos_all = torch.cat(bg_cos_list)

    meff_on_true_b = ""
    if b_cat is not None:
        # True B* effective support: 1 / sum_{j in B*} (p_j / sum_{k in B*} p_k)^2 or mass fraction on B*
        p_b = p_v * b_cat.float()
        pb_sum = p_b.sum(dim=-1, keepdim=True)
        valid_b = (b_cat.sum(dim=-1) > 0) & (pb_sum.squeeze(-1) > 1e-6)
        if valid_b.any():
            pb_norm = p_b[valid_b] / pb_sum[valid_b]
            meff_b = 1.0 / (pb_norm * pb_norm).sum(dim=-1).clamp(min=1e-12)
            meff_on_true_b = round(float(meff_b.mean().item()), 5)

    return {
        "n_rows": int(s_cat.shape[0]),
        "median_iqr": round(float(np.median(iqrs)) if iqrs else 0.0, 5),
        "median_nh_at_h": round(float(nh_all.median().item()), 5),
        "top_cluster_val_cosine": round(float(top_cos_all.mean().item()), 5),
        "bg_val_cosine": round(float(bg_cos_all.mean().item()), 5),
        "mean_m_eff": round(float(meff.mean().item()), 5),
        "mean_m_eff_on_true_B": meff_on_true_b,
        "exact_zero_frac": round(zero_frac, 5),
    }


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--tslib_root", type=str, default=str(REPO_ROOT.parent / "Time-Series-Library-shrinkmax"))
    args = p.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    bridge_rows: list[dict[str, object]] = []

    def _append_row(
        exp_id: str,
        model_name: str,
        site_name: str,
        norm: str,
        has_gt: bool,
        metrics: dict[str, Any],
    ) -> None:
        bridge_rows.append(
            {
                "exp_id": exp_id,
                "model_name": model_name,
                "site_name": site_name,
                "normalizer": norm,
                "has_ground_truth_B": str(has_gt).lower(),
                "median_iqr": metrics["median_iqr"],
                "median_nh_at_h": metrics["median_nh_at_h"],
                "top_cluster_val_cosine": metrics["top_cluster_val_cosine"],
                "bg_val_cosine": metrics["bg_val_cosine"],
                "mean_m_eff": metrics["mean_m_eff"],
                "mean_m_eff_on_true_B": metrics["mean_m_eff_on_true_B"],
                "exact_zero_frac": metrics["exact_zero_frac"],
            }
        )
        print(
            f"  [EXP-M3] {model_name:22s} | {site_name:14s} | {norm:19s} | rows={metrics['n_rows']:5d} | "
            f"nh={metrics['median_nh_at_h']:.2f} | cos_top={metrics['top_cluster_val_cosine']:.3f} vs bg={metrics['bg_val_cosine']:.3f} | "
            f"m_eff={metrics['mean_m_eff']:.2f}",
            flush=True,
        )

    # --- 1. EXP-A3 Histogram Counting (true B* = {j: x_j == x_i} exact!) ---
    import run_histogram_counting as rhc
    rng = np.random.default_rng(7777)
    xb_a3, _ = rhc.sample_histogram_batch(rng, 128, 64, 64, 32)
    xb_a3 = xb_a3.to(device)
    # Build ground truth B* per query token i: positions j >= 1 with x_j == x_i
    eq_b = (xb_a3[:, :, None] == xb_a3[:, None, :]).unsqueeze(1)  # (B, 1, L, L)

    for norm in ("softmax", "shrinkmax_learnable"):
        cp = REPO_ROOT / "reproduction" / "algorithmic" / "checkpoints" / "histogram_counting" / f"{norm}_seed2021.pt"
        if not cp.exists():
            continue
        pl = torch.load(cp, map_location="cpu", weights_only=True)
        n_cls = int(pl["model_state_dict"]["head.weight"].shape[0])
        m = rhc.HistogramCountingTransformer(vocab_a=64, d_model=16, n_heads=2, n_layers=2, d_ff=64, n_classes=n_cls, norm_name=norm, h=0.5).to(device)
        m.load_state_dict(pl["model_state_dict"], strict=True)
        m.eval()

        with torch.no_grad():
            x = m.embed(xb_a3)
            for li, blk in enumerate(m.blocks):
                h_st = blk["ln1"](x)
                B_sz, L_sz, _ = x.shape
                q = blk["q_norm"](blk["q_proj"](h_st).view(B_sz, L_sz, m.n_heads, m.d_head).transpose(1, 2))
                k = blk["k_norm"](blk["k_proj"](h_st).view(B_sz, L_sz, m.n_heads, m.d_head).transpose(1, 2))
                v = blk["v_proj"](h_st).view(B_sz, L_sz, m.n_heads, m.d_head).transpose(1, 2)
                scores = torch.matmul(q, k.transpose(-1, -2)) * m.scale
                attn = blk["norm_op"](scores)
                gt_b = eq_b.expand(B_sz, m.n_heads, L_sz, L_sz)
                metrics = _compute_bridge_metrics([scores], [v], [attn], [gt_b], h_bw=0.5, strip_pos0_sink=True)
                _append_row("EXP-M3", "EXP-A3_Histogram", f"layer_{li}_nope_bos", norm, True, metrics)
                ctx = torch.matmul(attn, v).transpose(1, 2).contiguous().view(B_sz, L_sz, m.d_model)
                x = x + blk["out_proj"](ctx)
                x = x + blk["ff2"](F.relu(blk["ff1"](blk["ln2"](x))))

    # --- 2. EXP-L1 LM-124M ---
    from data import DEFAULT_DATA_DIR, TokenShardDataset
    from eval_lm import load_lm_checkpoint
    for norm in ("softmax", "shrinkmax_learnable"):
        cp = REPO_ROOT / "reproduction" / "lm" / "checkpoints" / f"lm_124m_N512_{norm}_seed2021.pt"
        if not cp.exists():
            continue
        lm_m, _ = load_lm_checkpoint(cp, device)
        ds = TokenShardDataset(DEFAULT_DATA_DIR / "fineweb_val_5M.bin", seq_len=512, seed=2021)
        x_lm, _ = next(ds.iter_eval_batches(4, 512 * 8, device))
        site_scores: list[torch.Tensor] = []
        site_vals: list[torch.Tensor] = []
        site_probs: list[torch.Tensor] = []

        # Hook blocks 5 and 11 (middle + top)
        def _capture_lm(blk_mod):
            def _fwd(x_in, cos, sin, return_stats=False):
                B_sz, L_sz, _ = x_in.shape
                h_st = blk_mod.ln1(x_in)
                q = blk_mod.q_norm(blk_mod.q_proj(h_st).view(B_sz, L_sz, blk_mod.n_heads, blk_mod.d_head).transpose(1, 2))
                k = blk_mod.k_norm(blk_mod.k_proj(h_st).view(B_sz, L_sz, blk_mod.n_heads, blk_mod.d_head).transpose(1, 2))
                v = blk_mod.v_proj(h_st).view(B_sz, L_sz, blk_mod.n_heads, blk_mod.d_head).transpose(1, 2)
                from model import _apply_rope
                q, k = _apply_rope(q, cos, sin), _apply_rope(k, cos, sin)
                sc = torch.matmul(q, k.transpose(-1, -2)) * blk_mod.scale
                if blk_mod.is_softmax:
                    cm = torch.triu(torch.ones((L_sz, L_sz), device=sc.device, dtype=torch.bool), diagonal=1)
                    s_m = sc.float().masked_fill(cm, float("-inf"))
                    ap = torch.softmax(s_m, dim=-1)
                else:
                    cm = torch.triu(torch.ones((L_sz, L_sz), device=sc.device, dtype=torch.bool), diagonal=1)
                    s_m = sc.float().masked_fill(cm, float("-inf"))
                    ap = blk_mod.norm_op(sc.float(), is_causal=True)
                site_scores.append(s_m[:, :, 32:, :].cpu())
                site_vals.append(v.cpu())
                site_probs.append(ap[:, :, 32:, :].cpu())
                return blk_mod._orig_fwd(x_in, cos, sin, return_stats)
            return _fwd

        for bidx in (5, 11):
            blk = lm_m.blocks[bidx]
            blk._orig_fwd = blk.forward
            blk.forward = _capture_lm(blk)
        with torch.no_grad():
            with torch.autocast("cuda", dtype=torch.bfloat16, enabled=(device.type == "cuda")):
                lm_m(x_lm)
        # Note site_scores has layer 5 then layer 11
        for s_i, site_lbl in enumerate(["layer_5_causal", "layer_11_causal"]):
            # Adjust val shapes to match [32:] query slice
            sc_s = site_scores[s_i]
            v_s = site_vals[s_i]
            p_s = site_probs[s_i]
            # Evaluate on last 128 query positions for clean non-sink context (>= 4096 rows: 4*12*128=6144)
            sc_sub = sc_s[:, :, -128:, :]
            p_sub = p_s[:, :, -128:, :]
            metrics = _compute_bridge_metrics([sc_sub], [v_s], [p_sub], None, h_bw=0.5, strip_pos0_sink=True)
            _append_row("EXP-M3", "EXP-L1_LM_124M", site_lbl, norm, False, metrics)
        del lm_m
        torch.cuda.empty_cache()

    # --- 3. EXP-N1 ModernBERT-base ---
    from transformers import AutoTokenizer
    from patch_modernbert import load_uptrained_modernbert
    from uptrain_mlm import MLMShardSampler, NLP_DATA_DIR
    for norm in ("softmax", "shrinkmax_learnable"):
        cp = REPO_ROOT / "reproduction" / "nlp" / "checkpoints" / f"modernbert_{norm}_seed2021"
        if not (cp / "norm_meta.json").exists():
            continue
        mb_m, _, _ = load_uptrained_modernbert(cp, task="encoder")
        mb_m = mb_m.to(device).eval()
        val_sampler = MLMShardSampler(NLP_DATA_DIR / "modernbert_val_2M.bin", seq_len=512, seed=2021)
        ids = val_sampler.sample(4, device)
        attn_mask = torch.ones_like(ids)

        # Hook layers 10 (local) and 21 (global) cleanly via attention pre-hook + output_attentions
        captured_v: dict[int, torch.Tensor] = {}
        captured_s: dict[int, torch.Tensor] = {}
        captured_p: dict[int, torch.Tensor] = {}

        def _make_mb_hook(li_idx: int):
            def _hk(mod, args, kwargs):
                hs = args[0]
                bs = hs.shape[0]
                qkv = mod.Wqkv(hs).view(bs, -1, 3, mod.num_heads, mod.head_dim)
                from transformers.models.modernbert.modeling_modernbert import apply_rotary_pos_emb
                cos, sin = mod.rotary_emb(qkv, position_ids=kwargs.get("position_ids"))
                q, k, v = qkv.transpose(3, 1).unbind(dim=2)
                q, k = apply_rotary_pos_emb(q, k, cos, sin)
                sc = torch.matmul(q, k.transpose(2, 3)) * (mod.head_dim ** -0.5)
                mask_add = kwargs.get("sliding_window_mask") if mod.local_attention != (-1, -1) else kwargs.get("attention_mask")
                sc_fp32 = sc.float()
                if mask_add is not None:
                    vm_k = mask_add > -1e4
                    sc_fp32 = sc_fp32.masked_fill(~vm_k, float("-inf"))
                    ap = torch.softmax(sc_fp32, dim=-1) if mod._norm_name == "softmax" else mod.custom_norm(sc.float(), mask=vm_k)
                else:
                    ap = torch.softmax(sc_fp32, dim=-1) if mod._norm_name == "softmax" else mod.custom_norm(sc.float())
                captured_s[li_idx] = sc_fp32[:, :, :128, :].cpu()
                captured_v[li_idx] = v.cpu()
                captured_p[li_idx] = ap[:, :, :128, :].cpu()
            return _hk

        hks = [mb_m.layers[li].attn.register_forward_pre_hook(_make_mb_hook(li), with_kwargs=True) for li in (9, 21)]
        with torch.no_grad():
            with torch.autocast("cuda", dtype=torch.bfloat16, enabled=(device.type == "cuda")):
                mb_m(input_ids=ids, attention_mask=attn_mask)
        for hk in hks:
            hk.remove()
        for li, lbl in [(9, "layer_9_global"), (21, "layer_21_global")]:
            site_lbl = f"layer_{li}_{'local' if mb_m.layers[li].attn.local_attention != (-1, -1) else 'global'}"
            metrics = _compute_bridge_metrics([captured_s[li]], [captured_v[li]], [captured_p[li]], None, h_bw=0.5, strip_pos0_sink=True)
            _append_row("EXP-M3", "EXP-N1_ModernBERT", site_lbl, norm, False, metrics)
        del mb_m
        torch.cuda.empty_cache()

    # --- 4. EXP-T1 Transformer ETTh2 & TimeBridge PEMS04 ---
    tslib_root = Path(args.tslib_root)
    tsf_ckpt_root = REPO_ROOT / "reproduction" / "forecasting" / "checkpoints"
    if tslib_root.exists() and tsf_ckpt_root.exists():
        sys.path.insert(0, str(REPO_ROOT / "reproduction" / "forecasting"))
        from audit_real_attention import _build_tslib_args
        sys.path.insert(0, str(tslib_root))
        from exp.exp_long_term_forecasting import Exp_Long_Term_Forecast
        from run_tsf_suite import TSF_CONFIGS, load_ledger

        target_cases = [
            ("Transformer", "ETTh2", 96),
            ("TimeBridge", "PEMS04", 48),
        ]
        ledger = list(load_ledger().values())
        orig_cwd = os.getcwd()
        try:
            os.chdir(tslib_root)
            for bb, ds_name, pl in target_cases:
                for norm in ("softmax", "shrinkmax_learnable"):
                    matches = [
                        r for r in ledger
                        if r["backbone"] == bb and r["dataset"] == ds_name and int(r["pred_len"]) == pl
                        and r["normalizer_label"] == norm and r.get("checkpoint_path")
                    ]
                    if not matches:
                        continue
                    rec = matches[0]
                    ckpt_pth = REPO_ROOT / str(rec["checkpoint_path"]) / "checkpoint.pth"
                    if not ckpt_pth.exists():
                        continue
                    cfg = TSF_CONFIGS[(bb, ds_name)]
                    hcfg = cfg["horizons"][pl]
                    cli = [
                        "--model", bb, "--data_path", cfg["data_path"], "--task_name", "long_term_forecast",
                        "--is_training", "0", "--root_path", cfg["root_path"], "--model_id", f"{bb}_{ds_name}_96_{pl}",
                        "--data", cfg["data"], "--features", "M", "--seq_len", "96", "--label_len", "48",
                        "--pred_len", str(pl), "--enc_in", str(cfg["enc_in"]), "--dec_in", str(cfg["dec_in"]),
                        "--c_out", str(cfg["c_out"]), "--learning_rate", str(hcfg["lr"]), "--num_workers", "0",
                        "--seed", str(rec["seed"]), "--normalizer", norm, "--shrinkmax_h", str(cfg["h_bw"]),
                        *cfg["base_args"], *hcfg.get("extra", []),
                    ]
                    ts_args = _build_tslib_args(tslib_root, cli)
                    exp = Exp_Long_Term_Forecast(ts_args)
                    exp.model.load_state_dict(torch.load(ckpt_pth, map_location=exp.device, weights_only=True), strict=True)
                    exp.model.eval()

                    # Hook FullAttention / ResAttention forward cleanly
                    site_buckets: dict[str, tuple[list[torch.Tensor], list[torch.Tensor], list[torch.Tensor]]] = {}
                    for m_name, mod in exp.model.named_modules():
                        if mod.__class__.__name__ in ("FullAttention", "ResAttention"):
                            lbl = "enc_self" if "encoder" in m_name else ("dec_cross" if "cross_attention" in m_name else ("dec_self" if "decoder" in m_name else "timebridge_attn"))
                            def _make_ts_hook(_lbl=lbl, _mod=mod):
                                def _hk(m, args, output):
                                    q, k, v = args[0], args[1], args[2]
                                    B_s, L_s, H_s, E_s = q.shape
                                    sc = (m.scale or 1.0 / (E_s ** 0.5)) * torch.einsum("blhe,bshe->bhls", q, k)
                                    if hasattr(m, "_apply_mask"):
                                        sc = m._apply_mask(sc, args[3] if len(args) > 3 else None, B_s, L_s)
                                    ap = m._normalize(sc)
                                    bkt = site_buckets.setdefault(_lbl, ([], [], []))
                                    bkt[0].append(sc.detach().cpu())
                                    bkt[1].append(v.permute(0, 2, 1, 3).detach().cpu())
                                    bkt[2].append(ap.detach().cpu())
                                return _hk
                            mod.register_forward_hook(_make_ts_hook())

                    _, val_loader = exp._get_data(flag="val")
                    with torch.no_grad():
                        for bi, (bx, by, bxm, bym) in enumerate(val_loader):
                            bx = bx.float().to(exp.device); by = by.float().to(exp.device)
                            bxm = bxm.float().to(exp.device); bym = bym.float().to(exp.device)
                            dec_inp = torch.cat([by[:, :ts_args.label_len, :], torch.zeros_like(by[:, -pl:, :])], dim=1)
                            exp.model(bx, bxm, dec_inp, bym)
                            if bi >= 7:
                                break
                    for slbl, (scs, vs, aps) in site_buckets.items():
                        metrics = _compute_bridge_metrics(scs, vs, aps, None, h_bw=float(cfg["h_bw"]), strip_pos0_sink=False)
                        _append_row("EXP-M3", f"EXP-T1_{bb}_{ds_name}_H{pl}", slbl, norm, False, metrics)
                    del exp
                    torch.cuda.empty_cache()
        finally:
            os.chdir(orig_cwd)

    ANALYSIS_DIR.mkdir(parents=True, exist_ok=True)
    with (ANALYSIS_DIR / "real_score_bridge.csv").open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=BRIDGE_CSV_FIELDS)
        w.writeheader()
        w.writerows(bridge_rows)
    (ANALYSIS_DIR / "real_score_bridge.json").write_text(json.dumps({"rows": bridge_rows}, indent=2))
    print(f"Saved {len(bridge_rows)} EXP-M3 rows -> {ANALYSIS_DIR}")


if __name__ == "__main__":
    main()
