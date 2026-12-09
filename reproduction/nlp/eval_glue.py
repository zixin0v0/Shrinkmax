"""EXP-N1 Stage 2C: Standard GLUE NLU 8-task evaluation on uptrained ModernBERT-base checkpoints."""
from __future__ import annotations

import argparse
import csv
import json
import math
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from datasets import load_dataset
from scipy.stats import pearsonr, spearmanr
from sklearn.metrics import accuracy_score, f1_score, matthews_corrcoef
from transformers import AutoTokenizer

REPO_ROOT = Path(__file__).resolve().parents[2]
NLP_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(REPO_ROOT / "reproduction" / "algorithmic"))
sys.path.insert(0, str(NLP_DIR))

from common import CSV_FIELDNAMES, get_peak_vram_gib, reset_peak_vram, set_seed  # noqa: E402
from patch_modernbert import GROUP_N_METHODS, load_uptrained_modernbert  # noqa: E402

RESULTS_DIR = REPO_ROOT / "results" / "nlp"
CKPT_ROOT = NLP_DIR / "checkpoints"

GLUE_SPECS: dict[str, dict[str, Any]] = {
    "mnli": {"fields": ("premise", "hypothesis"), "val_split": "validation_matched", "num_labels": 3, "regression": False, "epochs": None, "max_steps": 600, "primary": "acc"},
    "qqp": {"fields": ("question1", "question2"), "val_split": "validation", "num_labels": 2, "regression": False, "epochs": None, "max_steps": 600, "primary": "acc"},
    "qnli": {"fields": ("question", "sentence"), "val_split": "validation", "num_labels": 2, "regression": False, "epochs": None, "max_steps": 600, "primary": "acc"},
    "sst2": {"fields": ("sentence", None), "val_split": "validation", "num_labels": 2, "regression": False, "epochs": None, "max_steps": 600, "primary": "acc"},
    "cola": {"fields": ("sentence", None), "val_split": "validation", "num_labels": 2, "regression": False, "epochs": 5, "max_steps": None, "primary": "mcc"},
    "stsb": {"fields": ("sentence1", "sentence2"), "val_split": "validation", "num_labels": 1, "regression": True, "epochs": 5, "max_steps": None, "primary": "spearman"},
    "mrpc": {"fields": ("sentence1", "sentence2"), "val_split": "validation", "num_labels": 2, "regression": False, "epochs": 5, "max_steps": None, "primary": "f1"},
    "rte": {"fields": ("sentence1", "sentence2"), "val_split": "validation", "num_labels": 2, "regression": False, "epochs": 5, "max_steps": None, "primary": "acc"},
}


class GlueClassifier(nn.Module):
    def __init__(self, encoder: nn.Module, hidden_size: int, num_labels: int) -> None:
        super().__init__()
        self.encoder = encoder
        self.head = nn.Linear(hidden_size, num_labels)

    def forward(self, input_ids: torch.Tensor, attention_mask: torch.Tensor) -> torch.Tensor:
        out = self.encoder(input_ids=input_ids, attention_mask=attention_mask)
        m = attention_mask.unsqueeze(-1).float()
        pooled = (out.last_hidden_state.float() * m).sum(dim=1) / m.sum(dim=1).clamp(min=1e-9)
        return self.head(pooled.to(self.head.weight.dtype))


def _load_glue_task(task: str) -> dict[str, Any]:
    spec = GLUE_SPECS[task]
    tr = load_dataset("nyu-mll/glue", task, split="train")
    va = load_dataset("nyu-mll/glue", task, split=spec["val_split"])
    f1, f2 = spec["fields"]

    def _extract(ds):
        a = [str(r[f1]) for r in ds]
        b = [str(r[f2]) for r in ds] if f2 is not None else None
        y = [float(r["label"]) if spec["regression"] else int(r["label"]) for r in ds]
        return a, b, y

    return {"train": _extract(tr), "val": _extract(va), **spec}


@torch.no_grad()
def _eval_glue_val(
    model: GlueClassifier,
    tok,
    val_data: tuple[list[str], list[str] | None, list[Any]],
    task: str,
    regression: bool,
    device: torch.device,
    max_len: int = 128,
    eval_bs: int = 64,
) -> dict[str, float]:
    model.eval()
    va_a, va_b, va_y = val_data
    preds = []
    for i in range(0, len(va_a), eval_bs):
        ba = va_a[i : i + eval_bs]
        bb = va_b[i : i + eval_bs] if va_b is not None else None
        enc = tok(ba, bb, padding=True, truncation=True, max_length=max_len, return_tensors="pt").to(device)
        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=(device.type == "cuda")):
            logits = model(enc["input_ids"], enc["attention_mask"])
        preds.append(logits.float().cpu().numpy())
    arr = np.concatenate(preds, axis=0)

    if regression:
        yt = np.asarray(va_y, dtype=np.float64)
        yp = arr.squeeze(-1).astype(np.float64)
        sp = float(spearmanr(yt, yp).statistic)
        pe = float(pearsonr(yt, yp).statistic)
        if not math.isfinite(sp):
            sp = 0.0
        if not math.isfinite(pe):
            pe = 0.0
        return {"spearman": sp, "pearson": pe}

    yt = np.asarray(va_y, dtype=np.int64)
    yp = np.argmax(arr, axis=-1)
    acc = float(accuracy_score(yt, yp))
    if task == "cola":
        mcc = float(matthews_corrcoef(yt, yp))
        return {"mcc": mcc if math.isfinite(mcc) else 0.0, "acc": acc}
    if task in ("qqp", "mrpc"):
        f1 = float(f1_score(yt, yp, zero_division=0))
        return {"acc": acc, "f1": f1}
    return {"acc": acc}


def run_glue_one(
    task: str,
    norm: str,
    seed: int,
    uptrain_seed: int,
    data_bundle: dict[str, Any],
    batch_size: int,
    lr: float,
    max_len: int,
    device: torch.device,
) -> dict[str, Any]:
    ckpt_dir = CKPT_ROOT / f"modernbert_{norm}_seed{uptrain_seed}"
    set_seed(seed)
    encoder, pcnt, _ = load_uptrained_modernbert(ckpt_dir, task="encoder")
    tok = AutoTokenizer.from_pretrained(ckpt_dir)
    model = GlueClassifier(encoder, int(encoder.config.hidden_size), int(data_bundle["num_labels"])).to(device)

    tr_a, tr_b, tr_y = data_bundle["train"]
    n_tr = len(tr_a)
    if data_bundle["max_steps"] is not None:
        total_steps = int(data_bundle["max_steps"])
        budget_desc = f"{total_steps}steps"
    else:
        total_steps = max(1, (n_tr * int(data_bundle["epochs"]) + batch_size - 1) // batch_size)
        budget_desc = f"{data_bundle['epochs']}ep"

    optim = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.01)
    warmup = max(total_steps // 10, 1)
    sched = torch.optim.lr_scheduler.LambdaLR(
        optim,
        lambda st: min(float(st + 1) / warmup, 1.0) if st < warmup else max(0.1, 1.0 - 0.9 * (st - warmup) / max(total_steps - warmup, 1)),
    )

    rng = np.random.default_rng(seed)
    order = rng.permutation(n_tr)
    ptr = 0
    reset_peak_vram(device)
    t0 = time.perf_counter()
    tot_ex = 0
    best_score = -1e9
    best_metrics: dict[str, float] = {}
    eval_every = max(total_steps // 3, 1)

    for step in range(1, total_steps + 1):
        model.train()
        if ptr + batch_size > len(order):
            order = rng.permutation(n_tr)
            ptr = 0
        idx = order[ptr : ptr + batch_size]
        ptr += batch_size

        ba = [tr_a[i] for i in idx]
        bb = [tr_b[i] for i in idx] if tr_b is not None else None
        by = [tr_y[i] for i in idx]

        enc = tok(ba, bb, padding=True, truncation=True, max_length=max_len, return_tensors="pt").to(device)
        optim.zero_grad(set_to_none=True)
        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=(device.type == "cuda")):
            logits = model(enc["input_ids"], enc["attention_mask"])
            if data_bundle["regression"]:
                yt = torch.tensor(by, dtype=torch.float32, device=device)
                loss = F.mse_loss(logits.float().squeeze(-1), yt)
            else:
                yt = torch.tensor(by, dtype=torch.long, device=device)
                loss = F.cross_entropy(logits.float(), yt)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optim.step()
        sched.step()
        tot_ex += len(idx)

        if step % eval_every == 0 or step == total_steps:
            val_m = _eval_glue_val(
                model, tok, data_bundle["val"], task, bool(data_bundle["regression"]), device, max_len=max_len
            )
            prim = val_m[data_bundle["primary"]]
            if prim >= best_score:
                best_score = prim
                best_metrics = val_m

    dt = time.perf_counter() - t0
    peak_vram = get_peak_vram_gib(device)
    del model
    torch.cuda.empty_cache()

    return {
        "task_name": task,
        "normalizer": norm,
        "param_count_per_head": pcnt,
        "seed": seed,
        "budget": budget_desc,
        "metrics": best_metrics,
        "primary_metric": data_bundle["primary"],
        "primary_value": best_score,
        "examples_per_sec": round(tot_ex / max(dt, 1e-6), 2),
        "peak_vram_gib": round(peak_vram, 4),
        "checkpoint_path": str(ckpt_dir.relative_to(REPO_ROOT)),
    }


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--methods", type=str, nargs="*", default=GROUP_N_METHODS)
    p.add_argument("--seeds", type=int, nargs="*", default=[2021, 2022, 2023])
    p.add_argument("--tasks", type=str, nargs="*", default=list(GLUE_SPECS.keys()))
    p.add_argument("--uptrain_seed", type=int, default=2021)
    p.add_argument("--batch_size", type=int, default=32)
    p.add_argument("--lr", type=float, default=3e-5)
    p.add_argument("--max_len", type=int, default=128)
    p.add_argument("--no_export", action="store_true")
    args = p.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    bundles = {t: _load_glue_task(t) for t in args.tasks}

    runs_dir = RESULTS_DIR / "glue_runs"
    runs_dir.mkdir(parents=True, exist_ok=True)
    raw_rows: list[dict[str, object]] = []
    # For computing per-(norm, seed) GLUE macro average
    prim_tracker: dict[tuple[str, int], list[tuple[float, dict[str, Any]]]] = {}

    for tname in args.tasks:
        bundle = bundles[tname]
        for norm in args.methods:
            for seed in args.seeds:
                out_json = runs_dir / f"{tname}_{norm}_seed{seed}.json"
                if out_json.exists():
                    print(f"[SKIP] GLUE {tname} {norm} seed={seed}", flush=True)
                    rec = json.loads(out_json.read_text())
                else:
                    print(f"=== [EXP-N1 GLUE] task={tname} normalizer={norm} seed={seed} ===", flush=True)
                    rec = run_glue_one(tname, norm, seed, args.uptrain_seed, bundle, args.batch_size, args.lr, args.max_len, device)
                    out_json.write_text(json.dumps(rec, indent=2))
                    print(f"  -> {rec['metrics']}", flush=True)

                prim_tracker.setdefault((norm, seed), []).append((float(rec["primary_value"]), rec))
                for mname, mval in rec["metrics"].items():
                    vf = float(mval)
                    assert math.isfinite(vf)
                    raw_rows.append(
                        {
                            "exp_id": "EXP-N1",
                            "task": "glue_nlu",
                            "subtask": tname,
                            "backbone": "ModernBERT-base",
                            "normalizer": norm,
                            "param_count_per_head": rec["param_count_per_head"],
                            "seed": seed,
                            "metric_name": mname,
                            "metric_value": vf,
                            "train_tokens_or_epochs": rec["budget"],
                            "tokens_per_sec": rec["examples_per_sec"],
                            "peak_vram_gib": rec["peak_vram_gib"],
                            "checkpoint_path": rec["checkpoint_path"],
                        }
                    )

    if args.no_export:
        print(f"Skipped GLUE export (--no_export); finished tasks={args.tasks}")
        return

    for (norm, seed), items in prim_tracker.items():
        if len(items) == len(args.tasks):
            avg_val = float(np.mean([v for v, _ in items]))
            sample_rec = items[0][1]
            raw_rows.append(
                {
                    "exp_id": "EXP-N1",
                    "task": "glue_nlu",
                    "subtask": "glue_avg",
                    "backbone": "ModernBERT-base",
                    "normalizer": norm,
                    "param_count_per_head": sample_rec["param_count_per_head"],
                    "seed": seed,
                    "metric_name": "glue_score",
                    "metric_value": avg_val,
                    "train_tokens_or_epochs": "mixed",
                    "tokens_per_sec": float(np.mean([r["examples_per_sec"] for _, r in items])),
                    "peak_vram_gib": float(np.max([r["peak_vram_gib"] for _, r in items])),
                    "checkpoint_path": sample_rec["checkpoint_path"],
                }
            )

    with (RESULTS_DIR / "glue_nlu.csv").open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=CSV_FIELDNAMES)
        w.writeheader()
        w.writerows(raw_rows)

    groups: dict[tuple[object, ...], list[float]] = {}
    for row in raw_rows:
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
    with (RESULTS_DIR / "glue_nlu_summary.csv").open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["exp_id", "task", "subtask", "backbone", "normalizer", "param_count_per_head", "metric_name", "mean", "std", "n_seeds"])
        w.writeheader()
        w.writerows(summary_rows)

    (RESULTS_DIR / "glue_nlu.json").write_text(json.dumps({"runs": raw_rows, "summary": summary_rows}, indent=2))
    print(f"Saved GLUE outputs -> {RESULTS_DIR}")


if __name__ == "__main__":
    main()
