"""EXP-N1 Stage 2B: Long-Document Classification (20 Newsgroups, Hyperpartisan, LexGLUE ECtHR-A)."""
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
from sklearn.metrics import accuracy_score, f1_score
from sklearn.model_selection import train_test_split
from transformers import AutoTokenizer

REPO_ROOT = Path(__file__).resolve().parents[2]
NLP_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(REPO_ROOT / "reproduction" / "algorithmic"))
sys.path.insert(0, str(NLP_DIR))

from common import CSV_FIELDNAMES, get_peak_vram_gib, reset_peak_vram, set_seed  # noqa: E402
from patch_modernbert import GROUP_N_METHODS, load_uptrained_modernbert  # noqa: E402

RESULTS_DIR = REPO_ROOT / "results" / "nlp"
CKPT_ROOT = NLP_DIR / "checkpoints"


class LongDocClassifier(nn.Module):
    def __init__(self, encoder: nn.Module, hidden_size: int, num_labels: int) -> None:
        super().__init__()
        self.encoder = encoder
        self.head = nn.Linear(hidden_size, num_labels)

    def forward(self, input_ids: torch.Tensor, attention_mask: torch.Tensor) -> torch.Tensor:
        out = self.encoder(input_ids=input_ids, attention_mask=attention_mask)
        m = attention_mask.unsqueeze(-1).float()
        pooled = (out.last_hidden_state.float() * m).sum(dim=1) / m.sum(dim=1).clamp(min=1e-9)
        return self.head(pooled.to(self.head.weight.dtype))


def load_20newsgroups() -> dict[str, Any]:
    try:
        from sklearn.datasets import fetch_20newsgroups
        tr = fetch_20newsgroups(subset="train", remove=("headers", "footers", "quotes"))
        te = fetch_20newsgroups(subset="test", remove=("headers", "footers", "quotes"))
        tr_txt, va_txt, tr_y, va_y = train_test_split(
            list(tr.data), list(tr.target), test_size=0.1, random_state=42, stratify=list(tr.target)
        )
        te_txt, te_y = list(te.data), list(te.target)
    except Exception:
        ds = load_dataset("SetFit/20_newsgroups")
        tr_txt, va_txt, tr_y, va_y = train_test_split(
            list(ds["train"]["text"]), list(ds["train"]["label"]), test_size=0.1, random_state=42, stratify=list(ds["train"]["label"])
        )
        te_txt, te_y = list(ds["test"]["text"]), list(ds["test"]["label"])
    return {
        "name": "20newsgroups",
        "multi_label": False,
        "num_labels": 20,
        "max_len": 1024,
        "epochs": 3,
        "max_steps": 600,
        "batch_size": 8,
        "grad_accum": 2,
        "train": (tr_txt, tr_y),
        "val": (va_txt, va_y),
        "test": (te_txt, te_y),
    }


def load_hyperpartisan() -> dict[str, Any]:
    ds = load_dataset("hyperpartisan_news_detection", "byarticle", split="train", trust_remote_code=True)
    texts = [f"{r.get('title', '')} {r['text']}".strip() for r in ds]
    labels = [1 if bool(r["hyperpartisan"]) else 0 for r in ds]
    tr_txt, tmp_txt, tr_y, tmp_y = train_test_split(texts, labels, test_size=0.2, random_state=42, stratify=labels)
    va_txt, te_txt, va_y, te_y = train_test_split(tmp_txt, tmp_y, test_size=0.5, random_state=42, stratify=tmp_y)
    return {
        "name": "hyperpartisan",
        "multi_label": False,
        "num_labels": 2,
        "max_len": 2048,
        "epochs": 5,
        "max_steps": 300,
        "batch_size": 4,
        "grad_accum": 4,
        "train": (tr_txt, tr_y),
        "val": (va_txt, va_y),
        "test": (te_txt, te_y),
    }


def load_ecthr_a() -> dict[str, Any]:
    ds = load_dataset("coastalcph/lex_glue", "ecthr_a")
    all_labels = sorted({int(lbl) for split in ("train", "validation", "test") for row in ds[split] for lbl in row["labels"]})
    n_lbl = max(max(all_labels) + 1 if all_labels else 10, 10)

    def _convert(split_ds):
        txts = ["\n".join(r["text"]) if isinstance(r["text"], list) else str(r["text"]) for r in split_ds]
        ys = []
        for r in split_ds:
            vec = [0.0] * n_lbl
            for l in r["labels"]:
                vec[int(l)] = 1.0
            ys.append(vec)
        return txts, ys

    return {
        "name": "lexglue_ecthr_a",
        "multi_label": True,
        "num_labels": n_lbl,
        "max_len": 1024,
        "epochs": 3,
        "max_steps": 500,
        "batch_size": 8,
        "grad_accum": 2,
        "train": _convert(ds["train"]),
        "val": _convert(ds["validation"]),
        "test": _convert(ds["test"]),
    }


def _evaluate_split(
    model: LongDocClassifier,
    tok,
    texts: list[str],
    labels: list[Any],
    multi_label: bool,
    max_len: int,
    eval_bs: int,
    device: torch.device,
) -> dict[str, float]:
    model.eval()
    preds_all = []
    with torch.no_grad():
        for i in range(0, len(texts), eval_bs):
            enc = tok(texts[i : i + eval_bs], padding=True, truncation=True, max_length=max_len, return_tensors="pt").to(device)
            with torch.autocast("cuda", dtype=torch.bfloat16, enabled=(device.type == "cuda")):
                logits = model(enc["input_ids"], enc["attention_mask"])
            preds_all.append(logits.float().cpu().numpy())
    logits_np = np.concatenate(preds_all, axis=0)
    if multi_label:
        y_true = np.asarray(labels, dtype=np.int64)
        y_pred = (logits_np > 0.0).astype(np.int64)
        return {
            "micro_f1": float(f1_score(y_true, y_pred, average="micro", zero_division=0)),
            "macro_f1": float(f1_score(y_true, y_pred, average="macro", zero_division=0)),
        }
    y_true = np.asarray(labels, dtype=np.int64)
    y_pred = np.argmax(logits_np, axis=-1)
    return {
        "acc": float(accuracy_score(y_true, y_pred)),
        "macro_f1": float(f1_score(y_true, y_pred, average="macro", zero_division=0)),
    }


def run_one_task(
    norm: str,
    seed: int,
    uptrain_seed: int,
    spec: dict[str, Any],
    lr: float,
    device: torch.device,
) -> dict[str, Any]:
    ckpt_dir = CKPT_ROOT / f"modernbert_{norm}_seed{uptrain_seed}"
    set_seed(seed)
    encoder, pcnt, _ = load_uptrained_modernbert(ckpt_dir, task="encoder")
    if hasattr(encoder, "gradient_checkpointing_enable"):
        encoder.gradient_checkpointing_enable()
    tok = AutoTokenizer.from_pretrained(ckpt_dir)
    hidden_size = int(encoder.config.hidden_size)
    model = LongDocClassifier(encoder, hidden_size, int(spec["num_labels"])).to(device)

    optim = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.01)
    tr_txt, tr_y = spec["train"]
    va_txt, va_y = spec["val"]
    te_txt, te_y = spec["test"]

    bs = int(spec["batch_size"])
    ga = int(spec["grad_accum"])
    max_len = int(spec["max_len"])
    total_steps = min(int(spec["max_steps"]), max(1, (len(tr_txt) * int(spec["epochs"])) // (bs * ga)))
    warmup = max(total_steps // 10, 1)
    sched = torch.optim.lr_scheduler.LambdaLR(
        optim,
        lambda st: min(float(st + 1) / warmup, 1.0) if st < warmup else max(0.1, 1.0 - 0.9 * (st - warmup) / max(total_steps - warmup, 1)),
    )

    rng = np.random.default_rng(seed)
    order = rng.permutation(len(tr_txt))
    ptr = 0

    def _next_batch():
        nonlocal order, ptr
        if ptr + bs > len(order):
            order = rng.permutation(len(tr_txt))
            ptr = 0
        idx = order[ptr : ptr + bs]
        ptr += bs
        return [tr_txt[i] for i in idx], [tr_y[i] for i in idx]

    reset_peak_vram(device)
    t0 = time.perf_counter()
    tot_ex = 0
    best_val = -1.0
    best_test: dict[str, float] = {}
    eval_every = max(total_steps // 3, 1)

    for step in range(1, total_steps + 1):
        model.train()
        optim.zero_grad(set_to_none=True)
        for _ in range(ga):
            bx, by = _next_batch()
            enc = tok(bx, padding=True, truncation=True, max_length=max_len, return_tensors="pt").to(device)
            with torch.autocast("cuda", dtype=torch.bfloat16, enabled=(device.type == "cuda")):
                logits = model(enc["input_ids"], enc["attention_mask"])
                if spec["multi_label"]:
                    yt = torch.tensor(by, dtype=torch.float32, device=device)
                    loss = F.binary_cross_entropy_with_logits(logits.float(), yt)
                else:
                    yt = torch.tensor(by, dtype=torch.long, device=device)
                    loss = F.cross_entropy(logits.float(), yt)
            (loss / ga).backward()
            tot_ex += len(bx)
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optim.step()
        sched.step()

        if step % eval_every == 0 or step == total_steps:
            val_m = _evaluate_split(model, tok, va_txt, va_y, spec["multi_label"], max_len, bs * 2, device)
            key_m = "micro_f1" if spec["multi_label"] else "macro_f1"
            if val_m[key_m] >= best_val:
                best_val = val_m[key_m]
                best_test = _evaluate_split(model, tok, te_txt, te_y, spec["multi_label"], max_len, bs * 2, device)

    dt = time.perf_counter() - t0
    peak_vram = get_peak_vram_gib(device)
    del model
    torch.cuda.empty_cache()

    return {
        "task_name": spec["name"],
        "normalizer": norm,
        "param_count_per_head": pcnt,
        "seed": seed,
        "steps": total_steps,
        "metrics": best_test,
        "examples_per_sec": round(tot_ex / max(dt, 1e-6), 2),
        "peak_vram_gib": round(peak_vram, 4),
        "checkpoint_path": str(ckpt_dir.relative_to(REPO_ROOT)),
    }


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--methods", type=str, nargs="*", default=GROUP_N_METHODS)
    p.add_argument("--seeds", type=int, nargs="*", default=[2021, 2022, 2023])
    p.add_argument("--uptrain_seed", type=int, default=2021)
    p.add_argument("--lr", type=float, default=3e-5)
    args = p.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    specs = [load_20newsgroups(), load_hyperpartisan(), load_ecthr_a()]

    runs_dir = RESULTS_DIR / "longdoc_runs"
    runs_dir.mkdir(parents=True, exist_ok=True)
    raw_rows: list[dict[str, object]] = []

    for spec in specs:
        tname = spec["name"]
        for norm in args.methods:
            for seed in args.seeds:
                out_json = runs_dir / f"{tname}_{norm}_seed{seed}.json"
                if out_json.exists():
                    print(f"[SKIP] LongDoc {tname} {norm} seed={seed}", flush=True)
                    rec = json.loads(out_json.read_text())
                else:
                    print(f"=== [EXP-N1 LongDoc] task={tname} normalizer={norm} seed={seed} ===", flush=True)
                    rec = run_one_task(norm, seed, args.uptrain_seed, spec, args.lr, device)
                    out_json.write_text(json.dumps(rec, indent=2))
                    print(f"  -> {rec['metrics']}", flush=True)

                for mname, mval in rec["metrics"].items():
                    vf = float(mval)
                    assert math.isfinite(vf)
                    if tname == "hyperpartisan" and mname != "macro_f1":
                        continue
                    raw_rows.append(
                        {
                            "exp_id": "EXP-N1",
                            "task": "longdoc_cls",
                            "subtask": tname,
                            "backbone": "ModernBERT-base",
                            "normalizer": norm,
                            "param_count_per_head": rec["param_count_per_head"],
                            "seed": seed,
                            "metric_name": mname,
                            "metric_value": vf,
                            "train_tokens_or_epochs": f"{rec['steps']}steps",
                            "tokens_per_sec": rec["examples_per_sec"],
                            "peak_vram_gib": rec["peak_vram_gib"],
                            "checkpoint_path": rec["checkpoint_path"],
                        }
                    )

    with (RESULTS_DIR / "longdoc_cls.csv").open("w", newline="") as f:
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
    with (RESULTS_DIR / "longdoc_cls_summary.csv").open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["exp_id", "task", "subtask", "backbone", "normalizer", "param_count_per_head", "metric_name", "mean", "std", "n_seeds"])
        w.writeheader()
        w.writerows(summary_rows)

    (RESULTS_DIR / "longdoc_cls.json").write_text(json.dumps({"runs": raw_rows, "summary": summary_rows}, indent=2))
    print(f"Saved LongDoc outputs -> {RESULTS_DIR}")


if __name__ == "__main__":
    main()
