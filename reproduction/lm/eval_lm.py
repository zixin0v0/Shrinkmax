"""Full evaluation suite for EXP-L1 Causal LM checkpoints (PPL, Extrap, Attention Health, 6 Zero-Shot Tasks)."""
from __future__ import annotations

import argparse
import csv
import json
import math
import re
import sys
from pathlib import Path
from typing import Any

import numpy as np
import tiktoken
import torch
import torch.nn.functional as F
from datasets import load_dataset

REPO_ROOT = Path(__file__).resolve().parents[2]
LM_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(REPO_ROOT / "reproduction" / "algorithmic"))
sys.path.insert(0, str(LM_DIR))

from common import CSV_FIELDNAMES  # noqa: E402
from data import DEFAULT_DATA_DIR, TokenShardDataset, prepare_wikitext103_test  # noqa: E402
from model import CausalLMConfig, ShrinkmaxCausalLM  # noqa: E402
from run_lm_main import GROUP_L_METHODS  # noqa: E402

RESULTS_DIR = REPO_ROOT / "results" / "lm"


def load_lm_checkpoint(ckpt_path: Path, device: torch.device) -> tuple[ShrinkmaxCausalLM, dict[str, Any]]:
    payload = torch.load(ckpt_path, map_location="cpu", weights_only=True)
    cfg_dict = payload["cfg"]
    cfg = CausalLMConfig(**cfg_dict)
    model = ShrinkmaxCausalLM(cfg)
    # Restore compact bf16/fp32 state_dict into fp32 model cleanly
    sd = {k: v.float() if v.is_floating_point() else v for k, v in payload["model_state_dict"].items()}
    model.load_state_dict(sd, strict=True)
    model.to(device).eval()
    return model, payload


@torch.no_grad()
def eval_shard_ppl(
    model: ShrinkmaxCausalLM,
    shard_path: Path,
    seq_len: int,
    batch_size: int,
    max_tokens: int,
    device: torch.device,
    collect_health: bool = False,
) -> tuple[float, dict[str, float]]:
    ds = TokenShardDataset(shard_path, seq_len=seq_len, seed=2021)
    total_loss = 0.0
    total_toks = 0
    health_sums: dict[str, float] = {}
    n_health = 0
    for idx, (x, y) in enumerate(ds.iter_eval_batches(batch_size, max_tokens, device)):
        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=(device.type == "cuda")):
            if collect_health and idx < 8:
                _, loss, h = model(x, y, return_health=True)
                for k, v in h.items():
                    health_sums[k] = health_sums.get(k, 0.0) + float(v)
                n_health += 1
            else:
                _, loss = model(x, y, return_health=False)
        total_loss += float(loss.item()) * y.numel()
        total_toks += int(y.numel())
    ppl = math.exp(min(total_loss / max(total_toks, 1), 20.0))
    health = {k: v / max(n_health, 1) for k, v in health_sums.items()} if collect_health else {}
    return ppl, health


@torch.no_grad()
def _score_continuations_batch(
    model: ShrinkmaxCausalLM,
    pairs: list[tuple[list[int], list[int]]],
    device: torch.device,
    max_len: int = 512,
    batch_size: int = 16,
) -> list[tuple[float, bool]]:
    """Return [(sum_logprob, exact_greedy_match)] for each (ctx_ids, cont_ids)."""
    results: list[tuple[float, bool]] = []
    # Pad inside small batches for fast GPU scoring
    for start in range(0, len(pairs), batch_size):
        chunk = pairs[start : start + batch_size]
        seqs: list[list[int]] = []
        slices: list[tuple[int, int]] = []
        for ctx_ids, cont_ids in chunk:
            if len(ctx_ids) + len(cont_ids) > max_len:
                keep_ctx = max(1, max_len - len(cont_ids))
                ctx_ids = ctx_ids[-keep_ctx:]
            full = ctx_ids + cont_ids
            seqs.append(full)
            slices.append((len(ctx_ids), len(full)))
        max_L = max(len(s) for s in seqs)
        inp = torch.zeros((len(seqs), max_L), dtype=torch.long, device=device)
        for i, s in enumerate(seqs):
            inp[i, : len(s)] = torch.tensor(s, dtype=torch.long, device=device)

        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=(device.type == "cuda")):
            logits, _ = model(inp, targets=None, return_health=False)
        log_probs = F.log_softmax(logits.float(), dim=-1)
        preds = logits.argmax(dim=-1)

        for i, (c0, c1) in enumerate(slices):
            # Token at position t is predicted from position t-1
            target = inp[i, c0:c1]
            lp = log_probs[i, c0 - 1 : c1 - 1, :]
            tok_lp = lp.gather(-1, target.unsqueeze(-1)).squeeze(-1)
            exact = bool((preds[i, c0 - 1 : c1 - 1] == target).all().item())
            results.append((float(tok_lp.sum().item()), exact))
    return results


def _hellaswag_preprocess(text: str) -> str:
    text = text.strip()
    text = text.replace(" [title]", ". ")
    text = re.sub(r"\[.*?\]", "", text)
    text = text.replace("  ", " ")
    return text


def prepare_zero_shot_tasks(enc: tiktoken.Encoding) -> dict[str, dict[str, Any]]:
    """Pre-tokenize the 6 standard lm-eval tasks once so all 8 models evaluate identically."""
    tasks: dict[str, dict[str, Any]] = {}

    # 1. lambada_openai (test, exact final word greedy accuracy)
    ds_lam = load_dataset("EleutherAI/lambada_openai", "en", split="test")
    lam_pairs: list[tuple[list[int], list[int]]] = []
    for row in ds_lam:
        txt = row["text"].strip()
        if " " not in txt:
            continue
        ctx, target = txt.rsplit(" ", 1)
        ctx_ids = enc.encode_ordinary(ctx)
        tgt_ids = enc.encode_ordinary(" " + target)
        if ctx_ids and tgt_ids:
            lam_pairs.append((ctx_ids, tgt_ids))
    tasks["lambada_openai"] = {"type": "exact", "pairs": lam_pairs}

    # 2. piqa (validation, acc_norm)
    ds_piqa = load_dataset("ybisk/piqa", split="validation", trust_remote_code=True)
    piqa_items = []
    for row in ds_piqa:
        ctx_ids = enc.encode_ordinary(f"Question: {row['goal']}\nAnswer:")
        cands = [" " + row["sol1"], " " + row["sol2"]]
        piqa_items.append((ctx_ids, [enc.encode_ordinary(c) for c in cands], [len(c.lstrip()) for c in cands], int(row["label"])))
    tasks["piqa"] = {"type": "mc_norm", "items": piqa_items}

    # 3. arc_easy (test, acc_norm)
    ds_arc = load_dataset("allenai/ai2_arc", "ARC-Easy", split="test")
    arc_items = []
    for row in ds_arc:
        ctx_ids = enc.encode_ordinary(f"Question: {row['question']}\nAnswer:")
        labels = row["choices"]["label"]
        texts = row["choices"]["text"]
        if row["answerKey"] not in labels:
            continue
        gold = labels.index(row["answerKey"])
        cands = [" " + t for t in texts]
        arc_items.append((ctx_ids, [enc.encode_ordinary(c) for c in cands], [len(c.lstrip()) for c in cands], gold))
    tasks["arc_easy"] = {"type": "mc_norm", "items": arc_items}

    # 4. sciq (test, acc)
    ds_sciq = load_dataset("allenai/sciq", split="test", trust_remote_code=True)
    sciq_items = []
    for row in ds_sciq:
        sup = row["support"].strip()
        prefix = f"{sup}\n" if sup else ""
        ctx_ids = enc.encode_ordinary(f"{prefix}Question: {row['question']}\nAnswer:")
        cands = [" " + row["correct_answer"], " " + row["distractor1"], " " + row["distractor2"], " " + row["distractor3"]]
        sciq_items.append((ctx_ids, [enc.encode_ordinary(c) for c in cands], [1] * len(cands), 0))
    tasks["sciq"] = {"type": "mc_raw", "items": sciq_items}

    # 5. hellaswag (validation, acc_norm)
    ds_hs = load_dataset("Rowan/hellaswag", split="validation", trust_remote_code=True)
    hs_items = []
    for row in ds_hs:
        if str(row["label"]) not in ("0", "1", "2", "3"):
            continue
        ctx_ids = enc.encode_ordinary(_hellaswag_preprocess(row["ctx"]))
        cands = [" " + _hellaswag_preprocess(e) for e in row["endings"]]
        hs_items.append((ctx_ids, [enc.encode_ordinary(c) for c in cands], [len(c.lstrip()) for c in cands], int(row["label"])))
    tasks["hellaswag"] = {"type": "mc_norm", "items": hs_items}

    # 6. winogrande (validation, acc)
    ds_wg = load_dataset("allenai/winogrande", "winogrande_xl", split="validation", trust_remote_code=True)
    wg_items = []
    for row in ds_wg:
        sent = row["sentence"]
        if "_" not in sent or str(row["answer"]) not in ("1", "2"):
            continue
        prefix, suffix = sent.split("_", 1)
        suf_ids = enc.encode_ordinary(suffix)
        c1_ids = enc.encode_ordinary(prefix + row["option1"])
        c2_ids = enc.encode_ordinary(prefix + row["option2"])
        wg_items.append(([c1_ids, c2_ids], suf_ids, int(row["answer"]) - 1))
    tasks["winogrande"] = {"type": "cloze", "items": wg_items}

    return tasks


def eval_zero_shot_tasks(
    model: ShrinkmaxCausalLM,
    tasks: dict[str, dict[str, Any]],
    device: torch.device,
) -> dict[str, float]:
    out: dict[str, float] = {}
    for name, spec in tasks.items():
        ttype = spec["type"]
        if ttype == "exact":
            res = _score_continuations_batch(model, spec["pairs"], device, batch_size=32)
            out[name] = 100.0 * sum(1 for _, ex in res if ex) / max(len(res), 1)
        elif ttype in ("mc_norm", "mc_raw"):
            items = spec["items"]
            flat_pairs: list[tuple[list[int], list[int]]] = []
            counts: list[int] = []
            for ctx_ids, cand_ids_list, _, _ in items:
                counts.append(len(cand_ids_list))
                for cids in cand_ids_list:
                    flat_pairs.append((ctx_ids, cids))
            flat_res = _score_continuations_batch(model, flat_pairs, device, batch_size=32)
            idx = 0
            correct = 0
            for item_i, n_c in enumerate(counts):
                lengths = items[item_i][2]
                gold = items[item_i][3]
                scores = []
                for c_j in range(n_c):
                    lp = flat_res[idx][0]
                    idx += 1
                    scores.append(lp / max(lengths[c_j], 1) if ttype == "mc_norm" else lp)
                if int(np.argmax(scores)) == gold:
                    correct += 1
            out[name] = 100.0 * correct / max(len(items), 1)
        elif ttype == "cloze":
            items = spec["items"]
            flat_pairs = []
            for ctxs, suf_ids, _ in items:
                for cids in ctxs:
                    flat_pairs.append((cids, suf_ids))
            flat_res = _score_continuations_batch(model, flat_pairs, device, batch_size=32)
            correct = 0
            for i, (_, _, gold) in enumerate(items):
                s0 = flat_res[2 * i][0]
                s1 = flat_res[2 * i + 1][0]
                if (0 if s0 >= s1 else 1) == gold:
                    correct += 1
            out[name] = 100.0 * correct / max(len(items), 1)
    zs_keys = ["lambada_openai", "piqa", "arc_easy", "sciq", "hellaswag", "winogrande"]
    out["zero_shot_avg"] = float(np.mean([out[k] for k in zs_keys]))
    return out


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--methods", type=str, nargs="*", default=GROUP_L_METHODS)
    p.add_argument("--seed", type=int, default=2021)
    p.add_argument("--seq_len", type=int, default=512)
    args = p.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    val_path = DEFAULT_DATA_DIR / "fineweb_val_5M.bin"
    wt_path = prepare_wikitext103_test(DEFAULT_DATA_DIR)
    enc = tiktoken.get_encoding("gpt2")
    print("Preparing 6 zero-shot evaluation tasks...", flush=True)
    zs_tasks = prepare_zero_shot_tasks(enc)

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    main_rows: list[dict[str, object]] = []
    extrap_rows: list[dict[str, object]] = []

    for norm in args.methods:
        ckpt_path = LM_DIR / "checkpoints" / f"lm_124m_N{args.seq_len}_{norm}_seed{args.seed}.pt"
        meta_path = RESULTS_DIR / "runs" / f"lm_124m_{norm}_seed{args.seed}.json"
        if not ckpt_path.exists():
            raise FileNotFoundError(f"Missing checkpoint: {ckpt_path}")
        meta = json.loads(meta_path.read_text()) if meta_path.exists() else {}
        model, payload = load_lm_checkpoint(ckpt_path, device)
        pcnt = model.param_count_per_head
        tps = meta.get("tokens_per_sec_per_gpu", payload.get("tokens_per_sec", ""))
        vram = meta.get("peak_vram_gib", payload.get("peak_vram_gib", ""))
        total_toks = meta.get("total_tokens", payload.get("total_tokens", 40009728))
        ckpt_rel = str(ckpt_path.relative_to(REPO_ROOT))

        def _row(subtask: str, mname: str, mval: float) -> dict[str, object]:
            val_f = float(mval)
            if not math.isfinite(val_f):
                raise ValueError(f"Non-finite metric {norm} {subtask} {mname}: {val_f}")
            return {
                "exp_id": "EXP-L1",
                "task": "lm",
                "subtask": subtask,
                "backbone": "LM-124M",
                "normalizer": norm,
                "param_count_per_head": pcnt,
                "seed": args.seed,
                "metric_name": mname,
                "metric_value": val_f,
                "train_tokens_or_epochs": f"{int(total_toks)//1_000_000}M_tok",
                "tokens_per_sec": tps,
                "peak_vram_gib": vram,
                "checkpoint_path": ckpt_rel,
            }

        print(f"=== Evaluating {norm} ===", flush=True)
        id_ppl, health = eval_shard_ppl(model, val_path, seq_len=512, batch_size=8, max_tokens=1_000_000, device=device, collect_health=True)
        wt_ppl, _ = eval_shard_ppl(model, wt_path, seq_len=512, batch_size=8, max_tokens=500_000, device=device, collect_health=False)
        main_rows.append(_row("fineweb_edu_val", "ppl", id_ppl))
        main_rows.append(_row("wikitext103_test", "ppl", wt_ppl))
        for hk, hv in health.items():
            main_rows.append(_row("attn_health", hk, hv))

        for L_eval, bs_eval in [(512, 8), (1024, 4), (2048, 2)]:
            ep_ppl, _ = eval_shard_ppl(model, val_path, seq_len=L_eval, batch_size=bs_eval, max_tokens=512_000, device=device, collect_health=False)
            main_rows.append(_row(f"extrap_N{L_eval}", "ppl", ep_ppl))
            extrap_rows.append(_row(f"N{L_eval}", "ppl", ep_ppl))

        zs_scores = eval_zero_shot_tasks(model, zs_tasks, device)
        for zname, zval in zs_scores.items():
            main_rows.append(_row(zname, "acc", zval))

        print(
            f"  ID_PPL={id_ppl:.2f} | WT103_PPL={wt_ppl:.2f} | ZS_avg={zs_scores['zero_shot_avg']:.2f}% | "
            f"m_eff={health.get('m_eff', 0):.2f} | zero={health.get('zero_frac', 0):.3f}",
            flush=True,
        )
        del model
        torch.cuda.empty_cache()

    # Save Registry CSV/JSON outputs
    with (RESULTS_DIR / "lm_main.csv").open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=CSV_FIELDNAMES)
        w.writeheader()
        w.writerows(main_rows)

    with (RESULTS_DIR / "lm_length_extrap.csv").open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=CSV_FIELDNAMES)
        w.writeheader()
        w.writerows(extrap_rows)

    groups: dict[tuple[object, ...], list[float]] = {}
    for row in main_rows:
        k = (row["exp_id"], row["task"], row["subtask"], row["backbone"], row["normalizer"], row["param_count_per_head"], row["metric_name"])
        groups.setdefault(k, []).append(float(row["metric_value"]))
    summary_rows = [
        {
            "exp_id": k[0], "task": k[1], "subtask": k[2], "backbone": k[3],
            "normalizer": k[4], "param_count_per_head": k[5], "metric_name": k[6],
            "mean": float(np.mean(v)),
            "std": float(np.std(v, ddof=1)) if len(v) > 1 else 0.0,
            "n_seeds": len(v),
        }
        for k, v in groups.items()
    ]
    with (RESULTS_DIR / "lm_main_summary.csv").open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["exp_id", "task", "subtask", "backbone", "normalizer", "param_count_per_head", "metric_name", "mean", "std", "n_seeds"])
        w.writeheader()
        w.writerows(summary_rows)

    (RESULTS_DIR / "lm_main.json").write_text(json.dumps({"runs": main_rows, "extrap": extrap_rows, "summary": summary_rows}, indent=2))
    print(f"Saved EXP-L1 outputs -> {RESULTS_DIR}")


if __name__ == "__main__":
    main()
