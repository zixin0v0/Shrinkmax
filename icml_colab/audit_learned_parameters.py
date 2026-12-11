"""Zero-CU Host-CPU Learned Parameter Quadrant Audit (Step 3.2 & Step 5.3 Panel C).

Uses the exact `AdmissibleShrinkmaxMap` from `src/shrinkmax/helpers.py` to recover
per-model, per-layer, per-head, per-seed (alpha, eta, beta, tau) from all saved
Shrinkmax-2D / Shrinkmax-2D-Temp / Tsallis+Temp checkpoints across Counting 12k,
Trigger 2L2H, Max Retrieval, MQ-MTAR, Time-Series (Transformer/PatchTST/TimeBridge),
and Causal LM (51M formal 160M, 124M formal 390M, and clearly tagged historical 124M 160M).

Also produces `missing_checkpoint_registry.json` documenting all completed runs
without local checkpoints (Step 5.4 / 5.5 integrity).
"""
from __future__ import annotations

import csv
import json
import math
import re
import sys
from collections import defaultdict
from pathlib import Path
from typing import Any

import torch
import torch.nn.functional as F

REPO_ROOT = Path(__file__).resolve().parents[1]
ICML_DIR = REPO_ROOT / "icml_colab"
DELIV_DIR = ICML_DIR / "deliverables"
MECH_DIR = DELIV_DIR / "mechanism"

sys.path.insert(0, str(REPO_ROOT / "src"))
from shrinkmax.helpers import AdmissibleShrinkmaxMap  # noqa: E402


def _parse_float_re(pattern: str, text: str) -> float | None:
    m = re.search(pattern, text)
    if not m:
        return None
    try:
        return float(m.group(1))
    except Exception:
        return None


def _parse_int_re(pattern: str, text: str) -> int | None:
    m = re.search(pattern, text)
    if not m:
        return None
    try:
        return int(m.group(1))
    except Exception:
        return None


def _extract_state_dict_and_meta(ckpt_path: Path) -> tuple[dict[str, Any] | None, dict[str, Any], str]:
    try:
        obj = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    except Exception as e:
        return None, {}, f"load_error:{e}"
    if isinstance(obj, dict):
        for k in ("model_state_dict", "state_dict", "model"):
            if k in obj and isinstance(obj[k], dict):
                meta = {mk: mv for mk, mv in obj.items() if mk != k}
                return obj[k], meta, "ok"
        if any(isinstance(v, torch.Tensor) for v in obj.values()):
            return obj, {}, "ok"
        # Nested layer dict (e.g., ModernBERT norm_state.pt: {'0': {'raw_eta': tensor, 'raw_alpha': tensor}, ...})
        if obj and all(isinstance(v, dict) for v in obj.values()):
            flat: dict[str, Any] = {}
            for lk, sub in obj.items():
                for pk, pv in sub.items():
                    if isinstance(pv, torch.Tensor):
                        flat[f"layers.{lk}.norm_op.{pk}"] = pv
            if flat:
                return flat, {}, "ok"
    return None, {}, "unrecognized_format"


def _classify_ckpt(ckpt_path: Path, meta: dict[str, Any]) -> dict[str, Any]:
    rel = str(ckpt_path.relative_to(REPO_ROOT))
    name = ckpt_path.name
    parent = ckpt_path.parent.name
    seed = _parse_int_re(r"(?:seed|_s)(\d{4})", rel)
    if seed is None and isinstance(meta.get("seed"), int):
        seed = meta["seed"]

    # Determine domain, task, regime (formal / historical / ablation / pilot), init params
    init_beta = None
    init_alpha = None
    init_tau = None
    h_val = None
    compensated = ("uncomp" not in rel.lower())
    regime = "formal"

    m_inner = meta.get("meta") if isinstance(meta.get("meta"), dict) else {}
    cfg = meta.get("cfg") if isinstance(meta.get("cfg"), dict) else {}

    for src in (m_inner, cfg, meta):
        if init_beta is None and src.get("init_beta") is not None:
            init_beta = float(src["init_beta"])
        if init_alpha is None and src.get("init_alpha") is not None:
            init_alpha = float(src["init_alpha"])
        if init_tau is None and src.get("init_tau") is not None:
            init_tau = float(src["init_tau"])
        if h_val is None and src.get("h") is not None:
            h_val = float(src["h"])

    # Parse from filename/dirname if still missing
    if init_beta is None:
        init_beta = _parse_float_re(r"(?:_ib|_b)([0-9.]+)", rel)
    if init_alpha is None:
        init_alpha = _parse_float_re(r"(?:_ia|_a)([0-9.]+)", rel)
    if init_tau is None:
        init_tau = _parse_float_re(r"(?:_it|_t)([0-9.]+)", rel)
    if h_val is None:
        h_val = _parse_float_re(r"_h([0-9.]+)", rel)

    if "reproduction/algorithmic/checkpoints" in rel:
        domain = "algorithmic"
        task = parent
        if parent == "histogram_counting":
            regime = "historical_8k"
        elif "abl" in parent or "A2" in name or "A1" in name or "A3" in name or "A4" in name:
            regime = "ablation"
        elif "ws8" in parent or "ws8" in name:
            regime = "sensitivity_ws8"
        label = re.sub(r"_seed\d+\.pt$", "", name)
        # Fill WS3 validation-locked init for formal shrinkmax_2d_val if absent in checkpoint meta
        if "shrinkmax_2d_val" in label and (init_beta is None or init_alpha is None):
            val_sels = _load_val_selections()
            if "counting" in parent and "counting:shrinkmax_2d" in val_sels:
                sp = val_sels["counting:shrinkmax_2d"]["selected_params"]
                init_beta, init_alpha, h_val = sp.get("init_beta"), sp.get("init_alpha"), sp.get("h")
            elif "trigger" in parent and "trigger:shrinkmax_2d" in val_sels:
                sp = val_sels["trigger:shrinkmax_2d"]["selected_params"]
                init_beta, init_alpha, h_val = sp.get("init_beta"), sp.get("init_alpha"), sp.get("h")
        elif "shrinkmax_learnable" in label and (init_beta is None or init_alpha is None):
            init_beta = 0.5 if init_beta is None else init_beta
            init_alpha = 1.25 if init_alpha is None else init_alpha
            h_val = 0.5 if h_val is None else h_val
    elif "reproduction/forecasting/checkpoints" in rel:
        domain = "forecasting"
        bb = "Unknown"
        for cand in ("Transformer", "PatchTST", "TimeBridge"):
            if f"_{cand}_" in rel:
                bb = cand
                break
        ds = "Unknown"
        for cand in ("ETTh1", "ETTh2", "PEMS04", "Weather"):
            if f"_{cand}_" in rel:
                ds = cand
                break
        pl = _parse_int_re(r"_pl(\d+)_", rel)
        task = f"{bb}_{ds}_H{pl}"
        m_attn = re.search(r"_attn([a-zA-Z0-9_]+?)_(?:ib|ia|b|a|lr)", rel)
        label = m_attn.group(1) if m_attn else "unknown"
        if "shrinkmax_2d_temp" in rel:
            regime = "ablation_A2"
        elif "shrinkmax_bench" in rel:
            regime = "historical_local"
    elif "reproduction/lm/checkpoints" in rel:
        domain = "causal_lm"
        if name.startswith("resume_"):
            regime = "in_progress_resume"
        elif "390M" in name:
            regime = "formal_390M"
        elif "160M" in name:
            regime = "formal_160M"
        else:
            regime = "historical_local_160M"
        tier = "124m" if "124m" in name else "60m"
        task = f"LM_{tier}_{regime}"
        label = re.sub(r"_seed\d+\.pt$|\.pt$", "", name)
        if ("shrinkmax_2d_val" in name or "shrinkmax_learnable" in name) and (init_beta is None or init_alpha is None):
            if "160M" in name or "390M" in name:
                val_sels = _load_val_selections()
                sp = val_sels.get("lm51m:shrinkmax_2d", {}).get("selected_params", {})
                init_beta = sp.get("init_beta", 0.5) if init_beta is None else init_beta
                init_alpha = sp.get("init_alpha", 1.0) if init_alpha is None else init_alpha
                h_val = sp.get("h", 0.25) if h_val is None else h_val
            else:
                init_beta = 0.5 if init_beta is None else init_beta
                init_alpha = 1.25 if init_alpha is None else init_alpha
                h_val = 0.5 if h_val is None else h_val
    elif "reproduction/nlp/checkpoints" in rel:
        domain = "encoder_nlp"
        task = "ModernBERT_MLM_16.384M"
        regime = "formal_mlm"
        label = re.sub(r"_seed\d+$", "", parent)
        nm_path = ckpt_path.parent / "norm_meta.json"
        if nm_path.exists():
            try:
                nm = json.loads(nm_path.read_text())
                if h_val is None and nm.get("h") is not None:
                    h_val = float(nm["h"])
                if seed is None and nm.get("seed") is not None:
                    seed = int(nm["seed"])
            except Exception:
                pass
        if "shrinkmax_learnable" in label:
            init_beta = 0.0 if init_beta is None else init_beta
            init_alpha = 1.0 if init_alpha is None else init_alpha
            h_val = 0.5 if h_val is None else h_val
    else:
        domain = "other"
        task = parent
        label = name

    init_eta = None
    if init_beta is not None and init_alpha is not None:
        init_eta = round((init_beta + init_alpha - 1.0) if compensated else init_beta, 6)

    return {
        "rel_path": rel,
        "domain": domain,
        "task": task,
        "regime": regime,
        "label": label,
        "seed": seed,
        "h": h_val,
        "compensated": compensated,
        "init_beta": init_beta,
        "init_alpha": init_alpha,
        "init_eta": init_eta,
        "init_tau": init_tau,
    }


_VAL_SELS_CACHE: dict[str, Any] | None = None


def _load_val_selections() -> dict[str, Any]:
    global _VAL_SELS_CACHE
    if _VAL_SELS_CACHE is None:
        p = ICML_DIR / "val_selections.json"
        _VAL_SELS_CACHE = json.loads(p.read_text()) if p.exists() else {}
    return _VAL_SELS_CACHE


def _extract_layer_groups(sd: dict[str, Any]) -> list[tuple[int, str, dict[str, torch.Tensor]]]:
    """Group norm parameters (raw_alpha, raw_eta, raw_tau) by module prefix / layer index."""
    by_prefix: dict[str, dict[str, torch.Tensor]] = defaultdict(dict)
    for k, v in sd.items():
        if not isinstance(v, torch.Tensor):
            continue
        for pname in ("raw_alpha", "raw_eta", "raw_tau", "raw_gamma"):
            if k.endswith(f".{pname}") or k == pname:
                prefix = k[: -(len(pname) + 1)] if k.endswith(f".{pname}") else ""
                # For Shrinkmax2DTempModule, shrinkmax_op sits inside parent module alongside raw_tau
                if prefix.endswith(".shrinkmax_op"):
                    prefix = prefix[: -len(".shrinkmax_op")]
                by_prefix[prefix][pname] = v.detach().float().cpu().flatten()
    out = []
    for idx_i, (pref, pdict) in enumerate(sorted(by_prefix.items())):
        m = re.search(r"(?:blocks|layers|attn_layers)\.(\d+)", pref)
        layer_idx = int(m.group(1)) if m else idx_i
        out.append((layer_idx, pref, pdict))
    out.sort(key=lambda x: (x[0], x[1]))
    return out


def _load_lm_meta_health() -> dict[str, dict[str, Any]]:
    """Map checkpoint basename -> verified LM meta health metrics (with unmasked exact sparsity)."""
    out: dict[str, dict[str, Any]] = {}
    for mf in (ICML_DIR / "runs").rglob("meta_*.json"):
        try:
            d = json.loads(mf.read_text())
            cp = d.get("checkpoint_path") or ""
            if cp:
                bname = Path(cp).name
                h = dict(d.get("health") or {})
                seq_len = int(d.get("seq_len", 512))
                if "unmasked_zero_frac" not in h and h.get("zero_frac") is not None:
                    zf = float(h["zero_frac"])
                    h["unmasked_zero_frac_backfilled"] = max(0.0, (2.0 * seq_len * zf - (seq_len - 1.0)) / (seq_len + 1.0))
                out[bname] = h
        except Exception:
            pass
    return out


def build_missing_checkpoint_registry() -> dict[str, Any]:
    """Audit all completed runs across Colab waves against existing local checkpoints (Step 5.4 / 5.5)."""
    existing_ckpts: set[str] = set()
    for base in (
        REPO_ROOT / "reproduction" / "algorithmic" / "checkpoints",
        REPO_ROOT / "reproduction" / "forecasting" / "checkpoints",
        REPO_ROOT / "reproduction" / "lm" / "checkpoints",
        REPO_ROOT / "reproduction" / "nlp" / "checkpoints",
    ):
        if base.exists():
            for p in base.rglob("*"):
                if p.is_file() and p.suffix in (".pt", ".pth"):
                    existing_ckpts.add(str(p.relative_to(REPO_ROOT)))
                    existing_ckpts.add(p.name)

    missing_entries: list[dict[str, Any]] = []
    verified_count = 0
    total_checked = 0
    for jf in sorted((ICML_DIR / "runs").rglob("completed.jsonl")):
        wave = jf.parent.name
        for line in jf.read_text().splitlines():
            if not line.strip():
                continue
            try:
                rec = json.loads(line)
            except Exception:
                continue
            rid = rec.get("run_id", "")
            ws = rec.get("workstream", "")
            kind = rec.get("kind", "")
            # Check explicit checkpoint_path inside record or rows or meta json
            ckpt_path = rec.get("checkpoint_path") or ""
            if not ckpt_path:
                for row in rec.get("rows", []) or []:
                    if row.get("checkpoint_path"):
                        ckpt_path = row["checkpoint_path"]
                        break
            if not ckpt_path and kind == "lm":
                mp = jf.parent / f"meta_{rid}.json"
                if mp.exists():
                    try:
                        ckpt_path = json.loads(mp.read_text()).get("checkpoint_path") or ""
                    except Exception:
                        pass
            if ws == "WS3":
                # Validation tuning intentionally discards checkpoints (--no_save_ckpt)
                continue
            total_checked += 1
            found = bool(ckpt_path) and (ckpt_path in existing_ckpts or Path(ckpt_path).name in existing_ckpts)
            if found:
                verified_count += 1
            else:
                reason = "not_saved_by_config" if not ckpt_path else "path_missing_on_local_disk"
                missing_entries.append({
                    "run_id": rid,
                    "wave": wave,
                    "workstream": ws,
                    "kind": kind,
                    "label": rec.get("label"),
                    "seed": rec.get("seed"),
                    "expected_checkpoint_path": ckpt_path or None,
                    "reason": reason,
                })

    summary = {
        "total_non_ws3_completed_runs_checked": total_checked,
        "verified_local_checkpoints_matched": verified_count,
        "missing_or_unsaved_count": len(missing_entries),
        "missing_by_workstream": {},
        "missing_entries": missing_entries,
    }
    by_ws: dict[str, int] = defaultdict(int)
    for e in missing_entries:
        by_ws[f"{e['workstream']}:{e['reason']}"] += 1
    summary["missing_by_workstream"] = dict(sorted(by_ws.items()))
    return summary


def main() -> None:
    MECH_DIR.mkdir(parents=True, exist_ok=True)
    param_map = AdmissibleShrinkmaxMap(alpha_min=1e-3, eta_min=0.0)
    lm_health = _load_lm_meta_health()

    ckpt_paths: list[Path] = []
    for base in (
        REPO_ROOT / "reproduction" / "algorithmic" / "checkpoints",
        REPO_ROOT / "reproduction" / "forecasting" / "checkpoints",
        REPO_ROOT / "reproduction" / "lm" / "checkpoints",
        REPO_ROOT / "reproduction" / "nlp" / "checkpoints",
    ):
        if base.exists():
            for p in sorted(base.rglob("*")):
                if p.is_file() and p.suffix in (".pt", ".pth"):
                    ckpt_paths.append(p)

    rows: list[dict[str, Any]] = []
    group_stats: dict[str, dict[str, Any]] = {}
    ckpt_audit_errors: list[dict[str, Any]] = []

    for cp in ckpt_paths:
        sd, meta, st = _extract_state_dict_and_meta(cp)
        if sd is None:
            ckpt_audit_errors.append({"path": str(cp.relative_to(REPO_ROOT)), "error": st})
            continue
        layers = _extract_layer_groups(sd)
        if not layers:
            continue
        info = _classify_ckpt(cp, meta)
        h_meta = lm_health.get(cp.name, {})
        unmasked_sp = h_meta.get("unmasked_zero_frac", h_meta.get("unmasked_zero_frac_backfilled"))
        m_eff_meta = h_meta.get("m_eff")

        for layer_idx, pref, pdict in layers:
            has_alpha = "raw_alpha" in pdict
            has_eta = "raw_eta" in pdict
            has_tau = "raw_tau" in pdict
            if not (has_alpha and has_eta):
                # Also record Tsallis+Temp (raw_alpha + raw_tau) clearly tagged as operator_family=tsallis1d_temp
                if has_alpha and has_tau:
                    ra = pdict["raw_alpha"]
                    rt = pdict["raw_tau"]
                    alphas = 1e-3 + F.softplus(ra)
                    taus = F.softplus(rt)
                    for head_idx in range(len(alphas)):
                        a_val = float(alphas[head_idx].item())
                        t_val = float(taus[head_idx].item())
                        rows.append({
                            "domain": info["domain"],
                            "task": info["task"],
                            "regime": info["regime"],
                            "operator_family": "tsallis1d_temp",
                            "label": info["label"],
                            "seed": info["seed"],
                            "checkpoint_path": info["rel_path"],
                            "module_prefix": pref,
                            "layer": layer_idx,
                            "head": head_idx,
                            "h": info["h"],
                            "compensated": False,
                            "init_beta": "",
                            "init_alpha": info["init_alpha"],
                            "init_eta": 0.0,
                            "init_tau": info["init_tau"],
                            "final_alpha": round(a_val, 6),
                            "final_eta": 0.0,
                            "final_beta": round(1.0 - a_val, 6),
                            "final_tau": round(t_val, 6),
                            "in_fourth_quadrant_a_gt1_b_gt0": False,
                            "crossed_alpha_gt1_from_le1": bool(info["init_alpha"] is not None and info["init_alpha"] <= 1.0 and a_val > 1.0),
                            "alpha_gt_1": bool(a_val > 1.0),
                            "beta_gt_0": bool((1.0 - a_val) > 0.0),
                            "eta_gt_001": False,
                            "realized_unmasked_sparsity": round(float(unmasked_sp), 6) if unmasked_sp is not None else "",
                            "realized_m_eff": round(float(m_eff_meta), 4) if m_eff_meta is not None else "",
                        })
                continue

            ra = pdict["raw_alpha"]
            re_t = pdict["raw_eta"]
            n_heads = min(len(ra), len(re_t))
            beta_t, alpha_t = param_map(re_t[:n_heads], ra[:n_heads])
            eta_t = F.softplus(re_t[:n_heads])
            if not info["compensated"]:
                beta_t = eta_t
            tau_t = F.softplus(pdict["raw_tau"][:n_heads]) if has_tau else None
            op_fam = "shrinkmax_2d_temp" if has_tau else ("shrinkmax_2d" if info["compensated"] else "shrinkmax_2d_uncomp")

            for head_idx in range(n_heads):
                a_val = float(alpha_t[head_idx].item())
                e_val = float(eta_t[head_idx].item())
                b_val = float(beta_t[head_idx].item())
                t_val = float(tau_t[head_idx].item()) if tau_t is not None else None
                in_q4 = bool(a_val > 1.0 and b_val > 0.0)
                crossed = bool(info["init_alpha"] is not None and info["init_alpha"] <= 1.0 and a_val > 1.0)
                rows.append({
                    "domain": info["domain"],
                    "task": info["task"],
                    "regime": info["regime"],
                    "operator_family": op_fam,
                    "label": info["label"],
                    "seed": info["seed"],
                    "checkpoint_path": info["rel_path"],
                    "module_prefix": pref,
                    "layer": layer_idx,
                    "head": head_idx,
                    "h": info["h"],
                    "compensated": info["compensated"],
                    "init_beta": info["init_beta"],
                    "init_alpha": info["init_alpha"],
                    "init_eta": info["init_eta"],
                    "init_tau": info["init_tau"] if has_tau else "",
                    "final_alpha": round(a_val, 6),
                    "final_eta": round(e_val, 6),
                    "final_beta": round(b_val, 6),
                    "final_tau": round(t_val, 6) if t_val is not None else "",
                    "in_fourth_quadrant_a_gt1_b_gt0": in_q4,
                    "crossed_alpha_gt1_from_le1": crossed,
                    "alpha_gt_1": bool(a_val > 1.0),
                    "beta_gt_0": bool(b_val > 0.0),
                    "eta_gt_001": bool(e_val > 0.01),
                    "realized_unmasked_sparsity": round(float(unmasked_sp), 6) if unmasked_sp is not None else "",
                    "realized_m_eff": round(float(m_eff_meta), 4) if m_eff_meta is not None else "",
                })

    # Write CSV (both requested filenames)
    fieldnames = [
        "domain", "task", "regime", "operator_family", "label", "seed", "checkpoint_path",
        "module_prefix", "layer", "head", "h", "compensated",
        "init_beta", "init_alpha", "init_eta", "init_tau",
        "final_alpha", "final_eta", "final_beta", "final_tau",
        "in_fourth_quadrant_a_gt1_b_gt0", "crossed_alpha_gt1_from_le1",
        "alpha_gt_1", "beta_gt_0", "eta_gt_001",
        "realized_unmasked_sparsity", "realized_m_eff",
    ]
    for fname in ("learned_head_parameters.csv", "panel_c_learned_head_parameters.csv"):
        with (MECH_DIR / fname).open("w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=fieldnames)
            w.writeheader()
            w.writerows(rows)

    # Aggregate summary strictly grouped by (domain, task, regime, operator_family, label) + per-seed breakdown
    grouped: dict[tuple[str, str, str, str, str], list[dict[str, Any]]] = defaultdict(list)
    for r in rows:
        grouped[(r["domain"], r["task"], r["regime"], r["operator_family"], r["label"])].append(r)

    summary_groups = []
    for (dom, tsk, reg, opf, lbl), grp in sorted(grouped.items()):
        seeds = sorted({r["seed"] for r in grp if r["seed"] is not None})
        n_h = len(grp)
        alphas = [float(r["final_alpha"]) for r in grp]
        betas = [float(r["final_beta"]) for r in grp]
        etas = [float(r["final_eta"]) for r in grp]
        q4_cnt = sum(1 for r in grp if r["in_fourth_quadrant_a_gt1_b_gt0"])
        a_gt1_cnt = sum(1 for r in grp if r["alpha_gt_1"])
        b_gt0_cnt = sum(1 for r in grp if r["beta_gt_0"])
        crossed_cnt = sum(1 for r in grp if r["crossed_alpha_gt1_from_le1"])
        # Per-seed breakdown
        per_seed = {}
        for sd_val in seeds:
            sg = [r for r in grp if r["seed"] == sd_val]
            per_seed[str(sd_val)] = {
                "n_heads": len(sg),
                "mean_alpha": round(sum(float(x["final_alpha"]) for x in sg) / len(sg), 4),
                "mean_beta": round(sum(float(x["final_beta"]) for x in sg) / len(sg), 4),
                "mean_eta": round(sum(float(x["final_eta"]) for x in sg) / len(sg), 4),
                "q4_frac": round(sum(1 for x in sg if x["in_fourth_quadrant_a_gt1_b_gt0"]) / len(sg), 4),
                "alpha_gt1_frac": round(sum(1 for x in sg if x["alpha_gt_1"]) / len(sg), 4),
            }
        summary_groups.append({
            "domain": dom,
            "task": tsk,
            "regime": reg,
            "operator_family": opf,
            "label": lbl,
            "n_seeds": len(seeds),
            "seeds": seeds,
            "total_heads_analyzed": n_h,
            "init_beta": grp[0]["init_beta"],
            "init_alpha": grp[0]["init_alpha"],
            "init_eta": grp[0]["init_eta"],
            "alpha_mean": round(sum(alphas) / n_h, 4),
            "alpha_min": round(min(alphas), 4),
            "alpha_max": round(max(alphas), 4),
            "beta_mean": round(sum(betas) / n_h, 4),
            "beta_min": round(min(betas), 4),
            "beta_max": round(max(betas), 4),
            "eta_mean": round(sum(etas) / n_h, 4),
            "fourth_quadrant_count": q4_cnt,
            "fourth_quadrant_pct": round(100.0 * q4_cnt / n_h, 2),
            "alpha_gt_1_pct": round(100.0 * a_gt1_cnt / n_h, 2),
            "beta_gt_0_pct": round(100.0 * b_gt0_cnt / n_h, 2),
            "crossed_alpha_gt1_from_le1_pct": round(100.0 * crossed_cnt / n_h, 2),
            "per_seed": per_seed,
        })

    summary_payload = {
        "parameterization_verified": "AdmissibleShrinkmaxMap(alpha_min=1e-3, eta_min=0.0): alpha=1e-3+softplus(raw_alpha), eta=softplus(raw_eta), beta=eta+1-alpha (compensated) or beta=eta (uncompensated)",
        "total_checkpoints_scanned": len(ckpt_paths),
        "total_head_records_extracted": len(rows),
        "checkpoint_load_errors": ckpt_audit_errors,
        "groups": summary_groups,
    }
    (MECH_DIR / "learned_head_parameters_summary.json").write_text(json.dumps(summary_payload, indent=2))

    # Build missing checkpoint registry (Step 5.4 / 5.5)
    miss_reg = build_missing_checkpoint_registry()
    (DELIV_DIR / "missing_checkpoint_registry.json").write_text(json.dumps(miss_reg, indent=2))

    print(f"[PANEL-C AUDIT] Scanned {len(ckpt_paths)} checkpoints -> extracted {len(rows)} head rows across {len(summary_groups)} groups (errors={len(ckpt_audit_errors)}).")
    for g in summary_groups:
        if g["operator_family"] == "shrinkmax_2d" and g["regime"] in ("formal", "formal_160M", "formal_390M", "formal_mlm", "historical_local_160M", "historical_local"):
            print(
                f"  {g['domain']:11s} | {g['task']:28s} | {g['label'][:36]:36s} | seeds={g['n_seeds']} heads={g['total_heads_analyzed']:3d} | "
                f"init=({g['init_beta']},{g['init_alpha']}) -> alpha={g['alpha_mean']:.3f} beta={g['beta_mean']:.3f} eta={g['eta_mean']:.3f} | "
                f"Q4={g['fourth_quadrant_pct']:5.1f}% a>1={g['alpha_gt_1_pct']:5.1f}% cross={g['crossed_alpha_gt1_from_le1_pct']:5.1f}%"
            )
    print(f"[MISSING-CKPT REGISTRY] checked={miss_reg['total_non_ws3_completed_runs_checked']}, matched={miss_reg['verified_local_checkpoints_matched']}, missing_or_unsaved={miss_reg['missing_or_unsaved_count']}")


if __name__ == "__main__":
    main()
