"""Piggybacked Zero-Shot & Corrected Attention Health Evaluator for Formal WS5 (51M) & WS6 (124M) LM Checkpoints.

Runs on an already-warm Colab GPU in < 5 minutes (< 1 CU) before shutdown, computing:
- FineWeb-Edu Val PPL + Corrected Attention Health (unmasked_zero_frac, unmasked_underflow_frac,
  normalized m_eff, attn_mass_mean, all_zero_row_frac, sink_pos0, hidden_kurtosis)
- WikiText-103 Test PPL + N=1024 & N=2048 length extrapolation PPL
- 6 Zero-shot tasks (LAMBADA, PIQA, ARC-Easy, SciQ, HellaSwag, WinoGrande)
Outputs JSON to icml_colab/deliverables/lm_zeroshot_and_health.json.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

import tiktoken
import torch

REPO_ROOT = Path(__file__).resolve().parents[1]
LM_DIR = REPO_ROOT / "reproduction" / "lm"
DELIV_DIR = REPO_ROOT / "icml_colab" / "deliverables"

sys.path.insert(0, str(REPO_ROOT / "src"))
sys.path.insert(0, str(LM_DIR))

from data import prepare_wikitext103_test  # noqa: E402
from eval_lm import eval_shard_ppl, eval_zero_shot_tasks, load_lm_checkpoint, prepare_zero_shot_tasks  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data_dir", type=str, default="/content/lm_data")
    ap.add_argument("--ckpt_glob", type=str, default="lm_*_390M_*.pt")
    ap.add_argument("--out_json", type=str, default=str(DELIV_DIR / "lm_zeroshot_and_health.json"))
    args = ap.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    data_dir = Path(args.data_dir)
    val_path = data_dir / "fineweb_val_5M.bin"
    wt_path = prepare_wikitext103_test(data_dir)
    enc = tiktoken.get_encoding("gpt2")
    zs_tasks = prepare_zero_shot_tasks(enc)

    out_path = Path(args.out_json)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    existing = json.loads(out_path.read_text()) if out_path.exists() else {"runs": {}}
    runs_map: dict[str, Any] = existing.get("runs") or {}

    ckpt_dir = LM_DIR / "checkpoints"
    ckpts = sorted(ckpt_dir.glob(args.ckpt_glob))
    print(f"[LM-ZS-EVAL] Found {len(ckpts)} checkpoints matching {args.ckpt_glob} on {device}", flush=True)

    for cp in ckpts:
        # Derive canonical run_id from filename, e.g.:
        # lm_124m_N512_shrinkmax_learnable_390M_shrinkmax_2d_val_seed2021.pt -> ws6_lm124m_390M_shrinkmax_2d_val_s2021
        stem = cp.stem
        parts = stem.split("_seed")
        seed = int(parts[-1]) if len(parts) == 2 and parts[-1].isdigit() else 2021
        if "_390M_" in stem:
            lbl = parts[0].split("_390M_", 1)[1]
            rid = f"ws6_lm124m_390M_{lbl}_s{seed}"
        elif "_160M_" in stem:
            lbl = parts[0].split("_160M_", 1)[1]
            ws_pref = "ws7" if lbl.startswith(("A1_", "A2_", "A3_", "A4a_")) else "ws5"
            rid = f"{ws_pref}_lm51m_160M_{lbl}_s{seed}"
        else:
            rid = stem

        if rid in runs_map and runs_map[rid].get("zero_shot_avg") is not None:
            print(f"  [SKIP] {rid} already evaluated.", flush=True)
            continue

        print(f"  [EVAL] {rid} <- {cp.name}", flush=True)
        model, payload = load_lm_checkpoint(cp, device)
        id_ppl, health = eval_shard_ppl(model, val_path, seq_len=512, batch_size=8, max_tokens=1_000_000, device=device, collect_health=True)
        wt_ppl, _ = eval_shard_ppl(model, wt_path, seq_len=512, batch_size=8, max_tokens=500_000, device=device, collect_health=False)
        extrap = {}
        for L_ev, bs_ev in [(1024, 4), (2048, 2)]:
            ep, _ = eval_shard_ppl(model, val_path, seq_len=L_ev, batch_size=bs_ev, max_tokens=512_000, device=device, collect_health=False)
            extrap[f"N{L_ev}"] = round(float(ep), 4)
        zs = eval_zero_shot_tasks(model, zs_tasks, device)
        runs_map[rid] = {
            "run_id": rid,
            "checkpoint": str(cp.relative_to(REPO_ROOT)),
            "fineweb_val_ppl": round(float(id_ppl), 4),
            "wikitext103_test_ppl": round(float(wt_ppl), 4),
            "extrap_ppls": extrap,
            "health": {k: round(float(v), 6) for k, v in health.items()},
            "zero_shot": {k: round(float(v), 4) for k, v in zs.items()},
            "zero_shot_avg": round(float(zs["zero_shot_avg"]), 4),
        }
        print(
            f"    ID={id_ppl:.2f} WT103={wt_ppl:.2f} ZS={zs['zero_shot_avg']:.2f}% "
            f"unmasked_sp={health.get('unmasked_zero_frac', 0)*100:.2f}% m_eff={health.get('m_eff', 0):.2f}",
            flush=True,
        )
        out_path.write_text(json.dumps({"runs": runs_map}, indent=2))
        del model
        if device.type == "cuda":
            torch.cuda.empty_cache()

    print(f"[LM-ZS-EVAL] Saved {len(runs_map)} evaluated LM runs -> {out_path}", flush=True)


if __name__ == "__main__":
    main()
