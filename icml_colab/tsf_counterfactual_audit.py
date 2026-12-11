"""Zero-CU Host-CPU TSF Score Geometry & eta<-0 Counterfactual Audit (Step 3.3 & Step 5.3 Panel B).

Loads verified local Shrinkmax TSF checkpoints (Vanilla Transformer ETTh2, PatchTST ETTh2,
TimeBridge ETTh1) on host CPU (`use_gpu=False`) via Time-Series-Library-shrinkmax, runs
deterministic test-split forward evaluation under:
  (a) trained Shrinkmax operator
  (b) frozen-QKV counterfactual eta <- 0 shutdown (pure Tsallis at the same learned alpha)
while jointly measuring actual pre-normalization score geometry (median n_h, frac_top_nh_ge_2,
median_std, top1-top2 gap, effective support m_eff, exact zero fraction).
"""
from __future__ import annotations

import csv
import json
import re
import sys
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn as nn
from torch import Tensor

REPO_ROOT = Path(__file__).resolve().parents[1]
TSLIB_ROOT = REPO_ROOT.parent / "Time-Series-Library-shrinkmax"
ICML_DIR = REPO_ROOT / "icml_colab"
MECH_DIR = ICML_DIR / "deliverables" / "mechanism"

sys.path.insert(0, str(REPO_ROOT / "src"))
sys.path.insert(0, str(REPO_ROOT / "reproduction" / "forecasting"))
sys.path.insert(0, str(TSLIB_ROOT))

from shrinkmax._module import Shrinkmax  # noqa: E402
from shrinkmax.baselines import Shrinkmax2DTempModule, tsallis_normalize  # noqa: E402
import audit_real_attention as ara  # noqa: E402


def _parse_ckpt_dir(dname: str) -> dict[str, Any] | None:
    """Parse TSLib checkpoint directory name into CLI args."""
    bb = None
    for cand in ("Transformer", "PatchTST", "TimeBridge"):
        if f"_{cand}_" in dname:
            bb = cand
            break
    ds = None
    for cand in ("ETTh1", "ETTh2"):
        if f"_{cand}_" in dname:
            ds = cand
            break
    if not bb or not ds:
        return None

    def _gi(pat: str, default: int) -> int:
        m = re.search(pat, dname)
        return int(m.group(1)) if m else default

    def _gf(pat: str, default: float) -> float:
        m = re.search(pat, dname)
        return float(m.group(1)) if m else default

    sl = _gi(r"_sl(\d+)_", 96)
    ll = _gi(r"_ll(\d+)_", 48)
    pl = _gi(r"_pl(\d+)_", 96)
    dm = _gi(r"_dm(\d+)_", 128)
    nh = _gi(r"_nh(\d+)_", 8)
    el = _gi(r"_el(\d+)_", 2)
    dl = _gi(r"_dl(\d+)_", 1)
    df = _gi(r"_df(\d+)_", 256)
    fc = _gi(r"_fc(\d+)_", 3)
    seed = _gi(r"_seed(\d+)_", 2021)
    h_val = _gf(r"_h([0-9.]+)_", 0.5)
    ib = _gf(r"_ib([0-9.]+)_", 0.5)
    ia = _gf(r"_ia([0-9.]+)_", 1.25)
    it = _gf(r"_it([0-9.]+)_", 1.0)
    b_fix = _gf(r"_b([0-9.]+)_", 0.5)
    a_fix = _gf(r"_a([0-9.]+)_", 1.5)

    if "shrinkmax_2d_temp" in dname:
        norm = "shrinkmax_2d_temp"
    elif "shrinkmax_learnable" in dname:
        norm = "shrinkmax_learnable"
    elif "attnshrinkmax_" in dname:
        norm = "shrinkmax"
    elif "tsallis1d_temp" in dname:
        norm = "tsallis1d_temp"
    elif "softmax" in dname:
        norm = "softmax"
    else:
        return None

    cli = [
        "--model", bb,
        "--task_name", "long_term_forecast",
        "--is_training", "0",
        "--root_path", str(TSLIB_ROOT / "dataset" / "ETT-small") + "/",
        "--data_path", f"{ds}.csv",
        "--model_id", f"{bb}_{ds}_{sl}_{pl}",
        "--data", ds,
        "--features", "M",
        "--seq_len", str(sl),
        "--label_len", str(ll),
        "--pred_len", str(pl),
        "--enc_in", "7", "--dec_in", "7", "--c_out", "7",
        "--d_model", str(dm), "--n_heads", str(nh),
        "--e_layers", str(el), "--d_layers", str(dl), "--d_ff", str(df),
        "--factor", str(fc),
        "--normalizer", norm,
        "--shrinkmax_h", str(h_val),
        "--shrinkmax_beta", str(b_fix), "--shrinkmax_alpha", str(a_fix),
        "--shrinkmax_init_beta", str(ib), "--shrinkmax_init_alpha", str(ia), "--shrinkmax_init_tau", str(it),
        "--seed", str(seed),
        "--no_use_gpu",
        "--num_workers", "0",
        "--batch_size", "16",
    ]
    if bb == "TimeBridge":
        cli.extend([
            "--ia_layers", "3", "--pd_layers", "1", "--ca_layers", "0",
            "--period", "8", "--stable_len", "4", "--attn_dropout", "0.15", "--alpha", "0.35",
        ])
    elif bb == "PatchTST":
        cli.extend(["--patch_len", "16"])
    return {"backbone": bb, "dataset": ds, "pred_len": pl, "normalizer": norm, "seed": seed, "h": h_val, "beta_fixed": b_fix, "alpha_fixed": a_fix, "cli": cli}


def _eval_tsf_model(
    exp: Any,
    test_loader: Any,
    max_batches: int = 20,
    eta_zero_cf: bool = False,
    fixed_alpha: float = 1.5,
) -> dict[str, Any]:
    """Evaluate TSF model on deterministic subset of test_loader (CPU), optionally applying frozen-QKV eta<-0 counterfactual."""
    from layers.SelfAttention_Family import FullAttention
    from layers.TimeBridge_layers import ResAttention

    model = exp.model
    model.eval()

    # Collect geometry hooks & optional eta<-0 forward patches on Shrinkmax modules (or FullAttention._normalize for fixed shrinkmax)
    geom_std, geom_gap, geom_nh025, geom_nh05, geom_top2_025, geom_meff, geom_zero = [], [], [], [], [], [], []
    orig_forwards: list[tuple[Any, str, Any]] = []

    def _record_pre(scores: Tensor, valid_mask: Tensor | None) -> None:
        with torch.no_grad():
            if len(geom_std) >= 1200:
                return
            s2 = scores.detach().float().reshape(-1, scores.shape[-1])
            vm2 = valid_mask.reshape(-1, scores.shape[-1]) if valid_mask is not None else None
            step = max(1, s2.shape[0] // 32)
            sub = s2[::step]
            vsub = vm2[::step] if vm2 is not None else None
            for r_i in range(sub.shape[0]):
                row = sub[r_i][vsub[r_i]] if vsub is not None else sub[r_i]
                if row.numel() < 2:
                    continue
                geom_std.append(float(row.std().item()))
                t2 = torch.topk(row, k=2).values
                geom_gap.append(float((t2[0] - t2[1]).item()))
                smax = row.max()
                nh25 = float(torch.exp(-0.5 * ((row - smax) / 0.25).pow(2)).sum().item())
                nh50 = float(torch.exp(-0.5 * ((row - smax) / 0.50).pow(2)).sum().item())
                geom_nh025.append(nh25)
                geom_nh05.append(nh50)
                geom_top2_025.append(1.0 if nh25 >= 2.0 else 0.0)

    def _record_post(out: Tensor, valid_mask: Tensor | None) -> None:
        with torch.no_grad():
            if len(geom_meff) >= 1200:
                return
            p2 = out.detach().float().reshape(-1, out.shape[-1])
            vm2 = valid_mask.reshape(-1, out.shape[-1]) if valid_mask is not None else None
            step = max(1, p2.shape[0] // 32)
            psub = p2[::step]
            vsub = vm2[::step] if vm2 is not None else None
            for r_i in range(psub.shape[0]):
                row = psub[r_i][vsub[r_i]] if vsub is not None else psub[r_i]
                if row.numel() == 0:
                    continue
                msum = float(row.sum().item())
                msq = float(row.pow(2).sum().item())
                if msq > 1e-12:
                    geom_meff.append((msum * msum) / msq)
                geom_zero.append(float((row == 0).float().mean().item()))

    def _build_valid_mask(scores: Tensor, mask: Tensor | None, is_causal: bool) -> Tensor | None:
        vm = torch.isfinite(scores) & (scores > -1e8)
        if is_causal and scores.shape[-2] == scores.shape[-1]:
            L = scores.shape[-1]
            tril = torch.tril(torch.ones((L, L), dtype=torch.bool, device=scores.device))
            vm = vm & tril
        if mask is not None:
            if mask.dtype == torch.bool:
                # TSLib masks typically mark masked positions as True or False; rely on -inf/-1e9 in scores if already applied
                pass
        return vm

    def _wrap_norm(mod: nn.Module) -> None:
        orig_fwd = mod.forward
        orig_forwards.append((mod, "forward", orig_fwd))

        def _wrapped(scores: Tensor, mask: Tensor | None = None, is_causal: bool = False) -> Tensor:
            vm = _build_valid_mask(scores, mask, is_causal)
            _record_pre(scores, vm)
            if eta_zero_cf:
                if isinstance(mod, Shrinkmax):
                    _, a_cur = mod.current_params()
                    a_use = a_cur.to(device=scores.device, dtype=torch.float32) if isinstance(a_cur, Tensor) else float(a_cur)
                    out = tsallis_normalize(scores.float(), alpha=a_use, dim=-1, mask=mask, is_causal=is_causal).to(scores.dtype)
                elif isinstance(mod, Shrinkmax2DTempModule):
                    _, a_cur, t_cur = mod.current_params()
                    a_use = a_cur.to(device=scores.device, dtype=torch.float32) if isinstance(a_cur, Tensor) else float(a_cur)
                    out = tsallis_normalize(scores.float() * t_cur.to(device=scores.device, dtype=torch.float32), alpha=a_use, dim=-1, mask=mask, is_causal=is_causal).to(scores.dtype)
                else:
                    out = orig_fwd(scores, mask=mask, is_causal=is_causal)
            else:
                out = orig_fwd(scores, mask=mask, is_causal=is_causal)
            _record_post(out, vm)
            return out

        mod.forward = _wrapped  # type: ignore[method-assign]

    for m in model.modules():
        if isinstance(m, (Shrinkmax, Shrinkmax2DTempModule)):
            _wrap_norm(m)

    # Fallback for fixed functional `normalizer == "shrinkmax"` which has no Shrinkmax nn.Module
    if not orig_forwards:
        for m in model.modules():
            if isinstance(m, (FullAttention, ResAttention)) and hasattr(m, "_normalize"):
                orig_fn = m._normalize
                orig_forwards.append((m, "_normalize", orig_fn))

                def _make_fixed_hook(fn_ref: Any) -> Any:
                    def _hooked(scores: Tensor) -> Tensor:
                        vm = _build_valid_mask(scores, None, False)
                        _record_pre(scores, vm)
                        if eta_zero_cf:
                            out = tsallis_normalize(scores.float(), alpha=float(fixed_alpha), dim=-1).to(scores.dtype)
                        else:
                            out = fn_ref(scores)
                        _record_post(out, vm)
                        return out
                    return _hooked

                m._normalize = _make_fixed_hook(orig_fn)  # type: ignore[method-assign]

    preds_list, trues_list = [], []
    try:
        with torch.no_grad():
            for i, (batch_x, batch_y, batch_x_mark, batch_y_mark) in enumerate(test_loader):
                if i >= max_batches:
                    break
                batch_x = batch_x.float()
                batch_y = batch_y.float()
                batch_x_mark = batch_x_mark.float()
                batch_y_mark = batch_y_mark.float()
                dec_inp = torch.zeros_like(batch_y[:, -exp.args.pred_len :, :]).float()
                dec_inp = torch.cat([batch_y[:, : exp.args.label_len, :], dec_inp], dim=1).float()
                outputs = model(batch_x, batch_x_mark, dec_inp, batch_y_mark)
                if isinstance(outputs, tuple):
                    outputs = outputs[0]
                outputs = outputs[:, -exp.args.pred_len :, :]
                batch_y = batch_y[:, -exp.args.pred_len :, :]
                preds_list.append(outputs.cpu().numpy())
                trues_list.append(batch_y.cpu().numpy())
    finally:
        for mod, attr, orig_fn in orig_forwards:
            setattr(mod, attr, orig_fn)

    preds = np.concatenate(preds_list, axis=0)
    trues = np.concatenate(trues_list, axis=0)
    mse = float(np.mean((preds - trues) ** 2))
    mae = float(np.mean(np.abs(preds - trues)))
    return {
        "n_shrinkmax_modules": len(orig_forwards),
        "test_mse": round(mse, 5),
        "test_mae": round(mae, 5),
        "median_std": round(float(np.median(geom_std)), 5) if geom_std else "",
        "median_top1_top2_gap": round(float(np.median(geom_gap)), 5) if geom_gap else "",
        "median_nh_h0.25": round(float(np.median(geom_nh025)), 4) if geom_nh025 else "",
        "median_nh_h0.5": round(float(np.median(geom_nh05)), 4) if geom_nh05 else "",
        "frac_top_nh_ge_2_h0.25": round(float(np.mean(geom_top2_025)), 4) if geom_top2_025 else "",
        "m_eff_norm_mean": round(float(np.mean(geom_meff)), 4) if geom_meff else "",
        "exact_zero_frac": round(float(np.mean(geom_zero)), 6) if geom_zero else "",
    }


def main() -> None:
    import os
    MECH_DIR.mkdir(parents=True, exist_ok=True)
    if not TSLIB_ROOT.exists():
        print(f"[TSF-CF] Time-Series-Library-shrinkmax not found at {TSLIB_ROOT}; skipping.")
        return
    os.chdir(TSLIB_ROOT)

    from exp.exp_long_term_forecasting import Exp_Long_Term_Forecast  # noqa: E402

    ckpt_root = REPO_ROOT / "reproduction" / "forecasting" / "checkpoints"
    rows: list[dict[str, Any]] = []
    for pth in sorted(ckpt_root.rglob("checkpoint.pth")):
        dname = pth.parent.name
        parsed = _parse_ckpt_dir(dname)
        if not parsed or parsed["normalizer"] not in ("shrinkmax_learnable", "shrinkmax", "shrinkmax_2d_temp"):
            continue
        try:
            args = ara._build_tslib_args(TSLIB_ROOT, parsed["cli"])
            args.use_gpu = False
            args.use_multi_gpu = False
            exp = Exp_Long_Term_Forecast(args)
            sd = torch.load(pth, map_location="cpu", weights_only=False)
            exp.model.load_state_dict(sd, strict=True)
            _, test_loader = exp._get_data(flag="test")
            n_batches = 4 if parsed["backbone"] == "Transformer" else 16
            res_tr = _eval_tsf_model(exp, test_loader, max_batches=n_batches, eta_zero_cf=False, fixed_alpha=parsed["alpha_fixed"])
            res_cf = _eval_tsf_model(exp, test_loader, max_batches=n_batches, eta_zero_cf=True, fixed_alpha=parsed["alpha_fixed"])
            delta_mse = round(res_cf["test_mse"] - res_tr["test_mse"], 5)
            pct_mse = round(100.0 * delta_mse / max(res_tr["test_mse"], 1e-12), 2)
            for mode, res in (("trained", res_tr), ("counterfactual_eta_zero", res_cf)):
                rows.append({
                    "backbone": parsed["backbone"],
                    "dataset": parsed["dataset"],
                    "pred_len": parsed["pred_len"],
                    "normalizer": parsed["normalizer"],
                    "seed": parsed["seed"],
                    "h_train": parsed["h"],
                    "checkpoint_dir": dname,
                    "eval_windows": n_batches * 16,
                    "mode": mode,
                    "delta_mse_eta_zero": delta_mse if mode == "counterfactual_eta_zero" else 0.0,
                    "delta_mse_pct_eta_zero": pct_mse if mode == "counterfactual_eta_zero" else 0.0,
                    **res,
                })
            print(
                f"  [TSF-CF] {parsed['backbone']:11s} {parsed['dataset']} H={parsed['pred_len']:3d} {parsed['normalizer']:20s} s={parsed['seed']} | "
                f"trained MSE={res_tr['test_mse']:.4f} -> eta=0 MSE={res_cf['test_mse']:.4f} (delta={delta_mse:+.4f}, {pct_mse:+.2f}%) | "
                f"nh(0.25)={res_tr['median_nh_h0.25']} m_eff={res_tr['m_eff_norm_mean']} zero={res_tr['exact_zero_frac']}",
                flush=True,
            )
        except Exception as e:
            print(f"  [TSF-CF SKIP] {dname}: {e}", flush=True)

    if rows:
        out_p = MECH_DIR / "panel_b_tsf_counterfactual.csv"
        with out_p.open("w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
            w.writeheader()
            w.writerows(rows)
        print(f"[TSF-CF] Wrote {len(rows)} rows -> {out_p}")


if __name__ == "__main__":
    main()
