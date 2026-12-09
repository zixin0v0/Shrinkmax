"""EXP-D1: Zero-retraining real-checkpoint 2D head utilization & counterfactual eta_h <- 0 analysis."""
from __future__ import annotations

import argparse
import csv
import json
import math
import os
import re
import sys
from contextlib import contextmanager
from pathlib import Path
from typing import Any, Callable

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

HEAD_CSV_FIELDS = [
    "exp_id",
    "model_name",
    "layer_idx",
    "layer_type",
    "head_idx",
    "seed",
    "beta_learned",
    "alpha_learned",
    "eta_learned",
    "prob_nh_ge_1",
    "mean_contraction_factor",
    "mean_m_eff",
    "exact_zero_frac",
    "sink_mass_pos0",
    "counterfactual_eta0_delta_loss",
    "counterfactual_eta0_delta_meff",
]


@contextmanager
def eta_zero_counterfactual(model: nn.Module):
    """Temporarily set eta_h <- 0 (returning beta = 1 - alpha_h) keeping all weights & alpha_h frozen."""
    saved: list[tuple[Shrinkmax, Any]] = []
    for mod in model.modules():
        if isinstance(mod, Shrinkmax) and mod.learnable:
            saved.append((mod, mod.current_params))
            with torch.no_grad():
                _, alpha_t = mod.param_map(mod.raw_eta, mod.raw_alpha)
                beta_cf = (1.0 - alpha_t).detach()
                alpha_cf = alpha_t.detach()
            mod.current_params = lambda b=beta_cf, a=alpha_cf: (b, a)  # type: ignore[method-assign]
    try:
        yield
    finally:
        for mod, orig_fn in saved:
            mod.current_params = orig_fn  # type: ignore[method-assign]


@torch.no_grad()
def _compute_site_head_stats(
    scores: torch.Tensor,
    mask: torch.Tensor | None,
    is_causal: bool,
    mod: Shrinkmax,
    probs_cf: torch.Tensor,
) -> list[dict[str, float]]:
    """Compute per-head plateau activation, contraction factor, m_eff, zero frac, pos-0 sink, and CF delta_meff."""
    s = scores.detach().float()
    if s.ndim == 3:
        s = s.unsqueeze(1)
    B, H, L_q, L_k = s.shape
    dev = s.device

    vm = torch.isfinite(s) & (s > -1e30)
    if mask is not None:
        m_b = mask.bool().to(dev)
        while m_b.ndim < s.ndim:
            m_b = m_b.unsqueeze(1)
        vm = vm & m_b.expand_as(s)
    if is_causal:
        causal = torch.tril(torch.ones((L_q, L_k), dtype=torch.bool, device=dev)).view(1, 1, L_q, L_k)
        vm = vm & causal

    probs_orig = mod(s, mask=vm, is_causal=False).detach().float()
    beta_t, alpha_t = mod.param_map(mod.raw_eta, mod.raw_alpha)
    beta_v = beta_t.detach().float().view(-1)
    alpha_v = alpha_t.detach().float().view(-1)
    eta_v = (beta_v + alpha_v - 1.0).clamp(min=0.0)
    h_bw = float(mod.h)

    # Subsample rows if huge so pairwise flattop stays fast
    flat_s = s.permute(1, 0, 2, 3).reshape(H, -1, L_k)  # (H, R, L_k)
    flat_vm = vm.permute(1, 0, 2, 3).reshape(H, -1, L_k)
    flat_p = probs_orig.permute(1, 0, 2, 3).reshape(H, -1, L_k)
    flat_pcf = probs_cf.detach().float()
    if flat_pcf.ndim == 3:
        flat_pcf = flat_pcf.unsqueeze(1)
    flat_pcf = flat_pcf.permute(1, 0, 2, 3).reshape(H, -1, L_k)

    max_rows = 2048
    if flat_s.shape[1] > max_rows:
        idx = torch.linspace(0, flat_s.shape[1] - 1, max_rows, dtype=torch.long, device=dev)
        flat_s = flat_s[:, idx]
        flat_vm = flat_vm[:, idx]
        flat_p = flat_p[:, idx]
        flat_pcf = flat_pcf[:, idx]

    out_per_head: list[dict[str, float]] = []
    for hi in range(H):
        sh = flat_s[hi]
        vmh = flat_vm[hi]
        ph = flat_p[hi]
        pcfh = flat_pcf[hi]
        # Keep rows with >= 2 valid entries
        nv = vmh.sum(dim=-1)
        keep = nv >= 2
        if not keep.any():
            keep = nv >= 1
        sh, vmh, ph, pcfh = sh[keep], vmh[keep], ph[keep], pcfh[keep]

        # m_eff, zero_frac, sink_pos0
        ph_v = torch.where(vmh, ph, torch.zeros_like(ph))
        pcfh_v = torch.where(vmh, pcfh, torch.zeros_like(pcfh))
        meff = 1.0 / (ph_v * ph_v).sum(dim=-1).clamp(min=1e-12)
        meff_cf = 1.0 / (pcfh_v * pcfh_v).sum(dim=-1).clamp(min=1e-12)
        zero_frac = float(((ph_v == 0.0) & vmh).float().sum().item() / max(vmh.float().sum().item(), 1.0))
        sink_pos0 = float(ph_v[:, 0].mean().item()) if ph_v.shape[1] > 0 else 0.0

        # Compute local multiplicity n_h on top-cluster keys (within h of row max) in small chunks
        eta_hi = float(eta_v[hi % len(eta_v)].item())
        nh_other_top_list = []
        contraction_top_list = []
        s_safe = torch.where(vmh, sh, torch.zeros_like(sh))
        s_max = torch.where(vmh, sh, torch.full_like(sh, -1e9)).max(dim=-1, keepdim=True).values
        top_cluster = vmh & (sh >= (s_max - h_bw))
        for st in range(0, sh.shape[0], 256):
            ed = min(st + 256, sh.shape[0])
            sc = s_safe[st:ed]
            vmc = vmh[st:ed]
            tc = top_cluster[st:ed]
            pair_m = vmc.unsqueeze(-1) & vmc.unsqueeze(-2)
            K = torch.where(pair_m, flattop_kernel((sc.unsqueeze(-1) - sc.unsqueeze(-2)) / h_bw), torch.zeros_like(pair_m, dtype=torch.float32))
            nh_self = K.sum(dim=-1)
            nh_other = (nh_self - 1.0).clamp(min=0.0)
            cfac = torch.pow(1.0 + nh_self, -eta_hi)
            if tc.any():
                nh_other_top_list.append(nh_other[tc])
                contraction_top_list.append(cfac[tc])

        if nh_other_top_list:
            nho_all = torch.cat(nh_other_top_list)
            cf_all = torch.cat(contraction_top_list)
            prob_nh1 = float((nho_all >= 1.0).float().mean().item())
            mean_cf = float(cf_all.mean().item())
        else:
            prob_nh1 = 0.0
            mean_cf = 1.0

        out_per_head.append(
            {
                "beta_learned": float(beta_v[hi % len(beta_v)].item()),
                "alpha_learned": float(alpha_v[hi % len(alpha_v)].item()),
                "eta_learned": eta_hi,
                "prob_nh_ge_1": prob_nh1,
                "mean_contraction_factor": mean_cf,
                "mean_m_eff": float(meff.mean().item()),
                "exact_zero_frac": zero_frac,
                "sink_mass_pos0": sink_pos0,
                "meff_cf": float(meff_cf.mean().item()),
            }
        )
    return out_per_head


def analyze_model(
    exp_id: str,
    model_name: str,
    seed: int,
    model: nn.Module,
    sites: list[tuple[int, str, Shrinkmax]],
    eval_loss_and_capture: Callable[[bool], float],
) -> tuple[list[dict[str, object]], dict[str, object]]:
    """Run original + eta<-0 counterfactual forward passes and collect per-head & model-level metrics."""
    captured_orig: dict[int, tuple[torch.Tensor, torch.Tensor | None, bool]] = {}
    captured_cf: dict[int, torch.Tensor] = {}

    # Capture inputs to each Shrinkmax module
    def _make_orig_hook(site_i: int, sm_mod: Shrinkmax):
        def _hook(m, args, kwargs):
            scores = args[0] if args else kwargs["scores"]
            mask = args[1] if len(args) > 1 else kwargs.get("mask", None)
            is_causal = bool(args[2] if len(args) > 2 else kwargs.get("is_causal", False))
            if site_i not in captured_orig:
                captured_orig[site_i] = (scores.detach().cpu(), mask.detach().cpu() if mask is not None else None, is_causal)
        return _hook

    hooks = [sm.register_forward_pre_hook(_make_orig_hook(i, sm), with_kwargs=True) for i, (_, _, sm) in enumerate(sites)]
    loss_orig = eval_loss_and_capture(False)
    for hk in hooks:
        hk.remove()

    # Now run counterfactual eta <- 0
    def _make_cf_hook(site_i: int):
        def _hook(m, args, output):
            if site_i not in captured_cf:
                captured_cf[site_i] = output.detach().cpu()
        return _hook

    hooks_cf = [sm.register_forward_hook(_make_cf_hook(i)) for i, (_, _, sm) in enumerate(sites)]
    with eta_zero_counterfactual(model):
        loss_cf = eval_loss_and_capture(True)
    for hk in hooks_cf:
        hk.remove()

    delta_loss = float(loss_cf - loss_orig)
    dev = next(model.parameters()).device
    head_rows: list[dict[str, object]] = []
    for i, (layer_idx, layer_type, sm) in enumerate(sites):
        if i not in captured_orig or i not in captured_cf:
            continue
        sc_cpu, m_cpu, is_c = captured_orig[i]
        pcf_cpu = captured_cf[i]
        stats = _compute_site_head_stats(
            sc_cpu.to(dev),
            m_cpu.to(dev) if m_cpu is not None else None,
            is_c,
            sm,
            pcf_cpu.to(dev),
        )
        for h_idx, hs in enumerate(stats):
            head_rows.append(
                {
                    "exp_id": exp_id,
                    "model_name": model_name,
                    "layer_idx": layer_idx,
                    "layer_type": layer_type,
                    "head_idx": h_idx,
                    "seed": seed,
                    "beta_learned": round(hs["beta_learned"], 5),
                    "alpha_learned": round(hs["alpha_learned"], 5),
                    "eta_learned": round(hs["eta_learned"], 5),
                    "prob_nh_ge_1": round(hs["prob_nh_ge_1"], 5),
                    "mean_contraction_factor": round(hs["mean_contraction_factor"], 5),
                    "mean_m_eff": round(hs["mean_m_eff"], 5),
                    "exact_zero_frac": round(hs["exact_zero_frac"], 5),
                    "sink_mass_pos0": round(hs["sink_mass_pos0"], 5),
                    "counterfactual_eta0_delta_loss": round(delta_loss, 6),
                    "counterfactual_eta0_delta_meff": round(hs["meff_cf"] - hs["mean_m_eff"], 5),
                }
            )

    summary = {
        "exp_id": exp_id,
        "model_name": model_name,
        "seed": seed,
        "loss_orig": round(float(loss_orig), 6),
        "loss_cf_eta0": round(float(loss_cf), 6),
        "counterfactual_eta0_delta_loss": round(delta_loss, 6),
        "mean_beta": round(float(np.mean([r["beta_learned"] for r in head_rows])), 5) if head_rows else 0.0,
        "mean_alpha": round(float(np.mean([r["alpha_learned"] for r in head_rows])), 5) if head_rows else 0.0,
        "mean_eta": round(float(np.mean([r["eta_learned"] for r in head_rows])), 5) if head_rows else 0.0,
        "mean_prob_nh_ge_1": round(float(np.mean([r["prob_nh_ge_1"] for r in head_rows])), 5) if head_rows else 0.0,
        "mean_contraction_factor": round(float(np.mean([r["mean_contraction_factor"] for r in head_rows])), 5) if head_rows else 1.0,
        "mean_delta_meff": round(float(np.mean([r["counterfactual_eta0_delta_meff"] for r in head_rows])), 5) if head_rows else 0.0,
    }
    print(f"  [EXP-D1] {model_name:28s} s={seed} | eta={summary['mean_eta']:.3f} | alpha={summary['mean_alpha']:.3f} | P(nh>=1)={summary['mean_prob_nh_ge_1']:.3f} | dLoss={summary['counterfactual_eta0_delta_loss']:+.5f}", flush=True)
    return head_rows, summary


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--tslib_root", type=str, default=str(REPO_ROOT.parent / "Time-Series-Library-shrinkmax"))
    args = p.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    all_head_rows: list[dict[str, object]] = []
    cf_summaries: list[dict[str, object]] = []

    # --- 1. Algorithmic Benchmarks (EXP-A1..A4) ---
    import run_max_retrieval as rmr
    import run_mqmtar as rmq
    import run_histogram_counting as rhc
    import run_trigger_averaging as rta

    # A1 Max Retrieval
    for seed in (2021, 2022, 2023):
        cp = REPO_ROOT / "reproduction" / "algorithmic" / "checkpoints" / "max_retrieval" / f"shrinkmax_learnable_seed{seed}.pt"
        if not cp.exists():
            continue
        pl = torch.load(cp, map_location="cpu", weights_only=True)
        m = rmr.MaxRetrievalTransformer(num_classes=32, d_model=64, n_heads=4, n_layers=1, d_ff=128, norm_name="shrinkmax_learnable", h=0.5).to(device)
        m.load_state_dict(pl["model_state_dict"], strict=True)
        m.eval()
        torch.manual_seed(9000 + seed)
        ks, vs, tg = rmr.sample_batch(64, 64, 32, device)
        sites = [(li, "self_attn", blk["norm_op"]) for li, blk in enumerate(m.blocks) if isinstance(blk["norm_op"], Shrinkmax)]
        @torch.no_grad()
        def _eval_a1(_cf: bool) -> float:
            return float(F.cross_entropy(m(ks, vs), tg).item())
        hr, sm = analyze_model("EXP-D1", "EXP-A1_MaxRetrieval", seed, m, sites, _eval_a1)
        all_head_rows.extend(hr); cf_summaries.append(sm)

    # A2 MQMTAR
    for seed in (2021, 2022, 2023):
        cp = REPO_ROOT / "reproduction" / "algorithmic" / "checkpoints" / "mqmtar" / f"shrinkmax_learnable_seed{seed}.pt"
        if not cp.exists():
            continue
        pl = torch.load(cp, map_location="cpu", weights_only=True)
        vsz = int(pl["model_state_dict"]["embed.weight"].shape[0])
        m = rmq.NAPETransformerLM(vocab_size=vsz, d_model=256, n_heads=8, n_layers=2, d_ff=512, norm_name="shrinkmax_learnable", h=0.5).to(device)
        m.load_state_dict(pl["model_state_dict"], strict=True)
        m.eval()
        gen = rmq.MQMTARGenerator(seed=9100 + seed, abc_size=64, kv_vocab_size=1024, num_kv=16, num_q=4, k_len=2, v_len=2)
        b = gen.sample_batch(32, 63)
        inp = b["input_ids"].to(device); tgt = b["targets"].to(device); vmask = b["val_mask"].to(device)
        sites = [(li, "nape_causal", blk["norm_op"]) for li, blk in enumerate(m.blocks) if isinstance(blk["norm_op"], Shrinkmax)]
        @torch.no_grad()
        def _eval_a2(_cf: bool) -> float:
            logits = m(inp)
            return float(F.cross_entropy(logits[vmask], tgt[vmask]).item())
        hr, sm = analyze_model("EXP-D1", "EXP-A2_MQMTAR", seed, m, sites, _eval_a2)
        all_head_rows.extend(hr); cf_summaries.append(sm)

    # A3 Histogram Counting
    for seed in (2021, 2022, 2023):
        cp = REPO_ROOT / "reproduction" / "algorithmic" / "checkpoints" / "histogram_counting" / f"shrinkmax_learnable_seed{seed}.pt"
        if not cp.exists():
            continue
        pl = torch.load(cp, map_location="cpu", weights_only=True)
        n_cls = int(pl["model_state_dict"]["head.weight"].shape[0])
        m = rhc.HistogramCountingTransformer(vocab_a=64, d_model=16, n_heads=2, n_layers=2, d_ff=64, n_classes=n_cls, norm_name="shrinkmax_learnable", h=0.5).to(device)
        m.load_state_dict(pl["model_state_dict"], strict=True)
        m.eval()
        rng = np.random.default_rng(7777)
        xb, yb = rhc.sample_histogram_batch(rng, 128, 64, 64, 32)
        xb = xb.to(device); yb = yb[:, 1:].to(device)
        sites = [(li, "nope_bos", blk["norm_op"]) for li, blk in enumerate(m.blocks) if isinstance(blk["norm_op"], Shrinkmax)]
        @torch.no_grad()
        def _eval_a3(_cf: bool) -> float:
            logits = m(xb)[:, 1:, :]
            return float(F.cross_entropy(logits.reshape(-1, logits.shape[-1]), yb.reshape(-1)).item())
        hr, sm = analyze_model("EXP-D1", "EXP-A3_HistogramCounting", seed, m, sites, _eval_a3)
        all_head_rows.extend(hr); cf_summaries.append(sm)

    # A4 Trigger Averaging
    for seed in (2021, 2022, 2023):
        cp = REPO_ROOT / "reproduction" / "algorithmic" / "checkpoints" / "trigger_averaging_2L2H" / f"shrinkmax_learnable_seed{seed}.pt"
        if not cp.exists():
            continue
        pl = torch.load(cp, map_location="cpu", weights_only=True)
        m = rta.TriggerAvgTransformer(d_model=16, num_heads=2, num_layers=2, norm_name="shrinkmax_learnable", h=0.5).to(device)
        m.load_state_dict(pl["model_state_dict"], strict=True)
        m.eval()
        xb, yb, _ = rta.sample_trigger_dataset(128, 16, 16, seed=9200 + seed)
        xb = xb.to(device); yb = yb.to(device)
        sites = [(li, "causal_sink", lyr.norm_op) for li, lyr in enumerate(m.layers) if isinstance(lyr.norm_op, Shrinkmax)]
        @torch.no_grad()
        def _eval_a4(_cf: bool) -> float:
            pred, _ = m(xb)
            return float(F.mse_loss(pred, yb).item())
        hr, sm = analyze_model("EXP-D1", "EXP-A4_TriggerAvg_2L2H", seed, m, sites, _eval_a4)
        all_head_rows.extend(hr); cf_summaries.append(sm)

    # --- 2. EXP-L1 LM-124M ---
    lm_cp = REPO_ROOT / "reproduction" / "lm" / "checkpoints" / "lm_124m_N512_shrinkmax_learnable_seed2021.pt"
    if lm_cp.exists():
        from data import DEFAULT_DATA_DIR, TokenShardDataset
        from eval_lm import load_lm_checkpoint
        lm_m, _ = load_lm_checkpoint(lm_cp, device)
        ds = TokenShardDataset(DEFAULT_DATA_DIR / "fineweb_val_5M.bin", seq_len=512, seed=2021)
        x_lm, y_lm = next(ds.iter_eval_batches(8, 512 * 16, device))
        sites = [(li, "causal_rope", blk.norm_op) for li, blk in enumerate(lm_m.blocks) if isinstance(blk.norm_op, Shrinkmax)]
        @torch.no_grad()
        def _eval_lm(_cf: bool) -> float:
            with torch.autocast("cuda", dtype=torch.bfloat16, enabled=(device.type == "cuda")):
                _, loss = lm_m(x_lm, y_lm)
            return float(loss.item())
        hr, sm = analyze_model("EXP-D1", "EXP-L1_LM_124M", 2021, lm_m, sites, _eval_lm)
        all_head_rows.extend(hr); cf_summaries.append(sm)
        del lm_m
        torch.cuda.empty_cache()

    # --- 3. EXP-N1 ModernBERT-base ---
    nlp_cp = REPO_ROOT / "reproduction" / "nlp" / "checkpoints" / "modernbert_shrinkmax_learnable_seed2021"
    if (nlp_cp / "norm_meta.json").exists():
        from transformers import AutoTokenizer
        from patch_modernbert import load_uptrained_modernbert
        from uptrain_mlm import MLMShardSampler, NLP_DATA_DIR, mask_mlm_tokens
        mb_m, _, _ = load_uptrained_modernbert(nlp_cp, task="mlm")
        mb_m = mb_m.to(device).eval()
        tok = AutoTokenizer.from_pretrained(nlp_cp)
        val_sampler = MLMShardSampler(NLP_DATA_DIR / "modernbert_val_2M.bin", seq_len=512, seed=2021)
        torch.manual_seed(9300)
        ids = val_sampler.sample(8, device)
        masked_ids, labels = mask_mlm_tokens(ids, tok.mask_token_id, len(tok), mlm_prob=0.30)
        attn_mask = torch.ones_like(masked_ids)
        sites = [
            (li, ("sliding_window" if lyr.attn.local_attention != (-1, -1) else "global"), lyr.attn.custom_norm)
            for li, lyr in enumerate(mb_m.model.layers)
            if isinstance(lyr.attn.custom_norm, Shrinkmax)
        ]
        @torch.no_grad()
        def _eval_mb(_cf: bool) -> float:
            with torch.autocast("cuda", dtype=torch.bfloat16, enabled=(device.type == "cuda")):
                out = mb_m(input_ids=masked_ids, attention_mask=attn_mask, labels=labels)
            return float(out.loss.item())
        hr, sm = analyze_model("EXP-D1", "EXP-N1_ModernBERT", 2021, mb_m, sites, _eval_mb)
        all_head_rows.extend(hr); cf_summaries.append(sm)
        del mb_m
        torch.cuda.empty_cache()

    # --- 4. EXP-T1 TSLib Checkpoints ---
    tslib_root = Path(args.tslib_root)
    tsf_ckpt_root = REPO_ROOT / "reproduction" / "forecasting" / "checkpoints"
    if tslib_root.exists() and tsf_ckpt_root.exists():
        sys.path.insert(0, str(REPO_ROOT / "reproduction" / "forecasting"))
        from audit_real_attention import _build_tslib_args
        sys.path.insert(0, str(tslib_root))
        from exp.exp_long_term_forecasting import Exp_Long_Term_Forecast
        from run_tsf_suite import TSF_CONFIGS, load_ledger

        ledger = list(load_ledger().values())
        orig_cwd = os.getcwd()
        try:
            os.chdir(tslib_root)
            for rec in ledger:
                if rec.get("normalizer_label") != "shrinkmax_learnable" or not rec.get("checkpoint_path"):
                    continue
                ckpt_dir = REPO_ROOT / str(rec["checkpoint_path"])
                ckpt_pth = ckpt_dir / "checkpoint.pth"
                if not ckpt_pth.exists():
                    continue
                bb, ds, pl, seed = str(rec["backbone"]), str(rec["dataset"]), int(rec["pred_len"]), int(rec["seed"])
                cfg = TSF_CONFIGS[(bb, ds)]
                hcfg = cfg["horizons"][pl]
                cli = [
                    "--model", bb, "--data_path", cfg["data_path"], "--task_name", "long_term_forecast",
                    "--is_training", "0", "--root_path", cfg["root_path"], "--model_id", f"{bb}_{ds}_96_{pl}",
                    "--data", cfg["data"], "--features", "M", "--seq_len", "96", "--label_len", "48",
                    "--pred_len", str(pl), "--enc_in", str(cfg["enc_in"]), "--dec_in", str(cfg["dec_in"]),
                    "--c_out", str(cfg["c_out"]), "--learning_rate", str(hcfg["lr"]), "--num_workers", "0",
                    "--seed", str(seed), "--normalizer", "shrinkmax_learnable", "--shrinkmax_h", str(cfg["h_bw"]),
                    "--shrinkmax_init_beta", "0.5", "--shrinkmax_init_alpha", "1.25",
                    *cfg["base_args"], *hcfg.get("extra", []),
                ]
                ts_args = _build_tslib_args(tslib_root, cli)
                exp = Exp_Long_Term_Forecast(ts_args)
                exp.model.load_state_dict(torch.load(ckpt_pth, map_location=exp.device, weights_only=True), strict=True)
                exp.model.eval()

                _, val_loader = exp._get_data(flag="val")
                batches = []
                for bi, b in enumerate(val_loader):
                    batches.append(b)
                    if bi >= 3:
                        break
                sites = []
                for mod_name, mod in exp.model.named_modules():
                    if isinstance(mod, Shrinkmax):
                        if "encoder" in mod_name:
                            ltype = "enc_self"
                        elif "decoder" in mod_name and "cross_attention" in mod_name:
                            ltype = "dec_cross"
                        elif "decoder" in mod_name:
                            ltype = "dec_self"
                        elif "coint" in mod_name or "attn_layers.2" in mod_name:
                            ltype = "coint_attn"
                        else:
                            ltype = "int_attn"
                        sites.append((len(sites), ltype, mod))

                @torch.no_grad()
                def _eval_ts(_cf: bool, _exp=exp, _batches=batches, _pl=pl, _ll=ts_args.label_len) -> float:
                    tot = 0.0
                    for bx, by, bxm, bym in _batches:
                        bx = bx.float().to(_exp.device)
                        by = by.float().to(_exp.device)
                        bxm = bxm.float().to(_exp.device)
                        bym = bym.float().to(_exp.device)
                        dec_inp = torch.cat([by[:, :_ll, :], torch.zeros_like(by[:, -_pl:, :])], dim=1)
                        out = _exp.model(bx, bxm, dec_inp, bym)
                        tot += float(F.mse_loss(out[:, -_pl:, :], by[:, -_pl:, :]).item())
                    return tot / max(len(_batches), 1)

                hr, sm = analyze_model("EXP-D1", f"EXP-T1_{bb}_{ds}_H{pl}", seed, exp.model, sites, _eval_ts)
                all_head_rows.extend(hr); cf_summaries.append(sm)
                del exp
                torch.cuda.empty_cache()
        finally:
            os.chdir(orig_cwd)

    ANALYSIS_DIR.mkdir(parents=True, exist_ok=True)
    with (ANALYSIS_DIR / "head_2d_utilization.csv").open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=HEAD_CSV_FIELDS)
        w.writeheader()
        w.writerows(all_head_rows)

    cf_fields = [
        "exp_id", "model_name", "seed", "loss_orig", "loss_cf_eta0",
        "counterfactual_eta0_delta_loss", "mean_beta", "mean_alpha", "mean_eta",
        "mean_prob_nh_ge_1", "mean_contraction_factor", "mean_delta_meff",
    ]
    with (ANALYSIS_DIR / "counterfactual_eta0.csv").open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=cf_fields)
        w.writeheader()
        w.writerows(cf_summaries)

    (ANALYSIS_DIR / "head_2d_utilization.json").write_text(
        json.dumps({"heads": all_head_rows, "counterfactual_summary": cf_summaries}, indent=2)
    )
    print(f"Saved {len(all_head_rows)} head rows and {len(cf_summaries)} counterfactual summaries -> {ANALYSIS_DIR}")


if __name__ == "__main__":
    main()
