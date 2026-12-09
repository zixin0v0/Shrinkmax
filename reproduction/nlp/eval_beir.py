"""EXP-N1 Stage 2A: Bi-encoder MS MARCO fine-tuning + Zero-Shot BEIR retrieval evaluation."""
from __future__ import annotations

import argparse
import csv
import json
import math
import os
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from datasets import load_dataset
from transformers import AutoTokenizer

REPO_ROOT = Path(__file__).resolve().parents[2]
NLP_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(REPO_ROOT / "reproduction" / "algorithmic"))
sys.path.insert(0, str(NLP_DIR))

from common import CSV_FIELDNAMES, get_peak_vram_gib, reset_peak_vram, set_seed  # noqa: E402
from patch_modernbert import GROUP_N_METHODS, load_uptrained_modernbert  # noqa: E402

RESULTS_DIR = REPO_ROOT / "results" / "nlp"
CKPT_ROOT = NLP_DIR / "checkpoints"
BEIR_DATASETS = ["scifact", "nfcorpus", "fiqa", "trec-covid", "arguana"]


def mean_pool_norm(last_hidden: torch.Tensor, attn_mask: torch.Tensor) -> torch.Tensor:
    m = attn_mask.unsqueeze(-1).float()
    pooled = (last_hidden.float() * m).sum(dim=1) / m.sum(dim=1).clamp(min=1e-9)
    return F.normalize(pooled, p=2, dim=-1)


def prepare_msmarco_splits(n_train: int = 12800, n_dev: int = 1000) -> tuple[list[tuple[str, str, str]], list[tuple[str, str, str]]]:
    """Stream fixed deterministic train + disjoint dev triplets from MS MARCO BM25."""
    cache_path = NLP_DIR / "data" / f"msmarco_tr{n_train}_dev{n_dev}.json"
    if cache_path.exists():
        payload = json.loads(cache_path.read_text())
        return [tuple(x) for x in payload["train"]], [tuple(x) for x in payload["dev"]]

    ds = load_dataset("sentence-transformers/msmarco-bm25", "triplet", split="train", streaming=True)
    train_items: list[list[str]] = []
    dev_items: list[list[str]] = []
    for row in ds:
        item = [str(row["query"]), str(row["positive"]), str(row["negative"])]
        if len(train_items) < n_train:
            train_items.append(item)
        elif len(dev_items) < n_dev:
            dev_items.append(item)
        else:
            break
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    cache_path.write_text(json.dumps({"train": train_items, "dev": dev_items}))
    return [tuple(x) for x in train_items], [tuple(x) for x in dev_items]


def compute_ndcg_at_k(ranked_doc_ids: list[str], rel_map: dict[str, float], k: int = 10) -> float:
    dcg = 0.0
    for i, did in enumerate(ranked_doc_ids[:k]):
        rel = float(rel_map.get(did, 0.0))
        if rel > 0.0:
            dcg += (2.0 ** rel - 1.0) / math.log2(i + 2)
    ideal_rels = sorted([float(v) for v in rel_map.values() if float(v) > 0.0], reverse=True)[:k]
    idcg = sum((2.0 ** r - 1.0) / math.log2(i + 2) for i, r in enumerate(ideal_rels))
    return dcg / idcg if idcg > 0.0 else 0.0


@torch.no_grad()
def encode_texts(
    encoder: nn.Module,
    tok,
    texts: list[str],
    device: torch.device,
    max_len: int = 192,
    batch_size: int = 128,
) -> torch.Tensor:
    encoder.eval()
    embs = []
    for i in range(0, len(texts), batch_size):
        chunk = texts[i : i + batch_size]
        enc = tok(chunk, padding=True, truncation=True, max_length=max_len, return_tensors="pt").to(device)
        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=(device.type == "cuda")):
            out = encoder(**enc)
        e = mean_pool_norm(out.last_hidden_state, enc["attention_mask"])
        embs.append(e.cpu())
    return torch.cat(embs, dim=0)


def load_beir_task(name: str, max_corpus_trec_distractors: int = 10000) -> dict[str, Any]:
    corpus_ds = load_dataset(f"BeIR/{name}", "corpus", split="corpus", trust_remote_code=True)
    queries_ds = load_dataset(f"BeIR/{name}", "queries", split="queries", trust_remote_code=True)
    qrels_ds = load_dataset(f"BeIR/{name}-qrels", split="test")

    qrels: dict[str, dict[str, float]] = {}
    judged_doc_ids: set[str] = set()
    for row in qrels_ds:
        qid = str(row["query-id"])
        cid = str(row["corpus-id"])
        sc = float(row["score"])
        judged_doc_ids.add(cid)
        if sc > 0:
            qrels.setdefault(qid, {})[cid] = sc

    q_texts = {str(r["_id"]): str(r["text"]) for r in queries_ds}
    eval_qids = [qid for qid in qrels if qid in q_texts]

    doc_ids: list[str] = []
    doc_texts: list[str] = []
    if name == "trec-covid" and len(corpus_ds) > 60000:
        # Uniform bounded distractor pool across all compared models: all judged docs + 10,000 deterministic distractors
        distractors_added = 0
        for r in corpus_ds:
            cid = str(r["_id"])
            title = str(r.get("title") or "").strip()
            body = str(r.get("text") or "").strip()
            txt = f"{title} {body}".strip()
            if cid in judged_doc_ids:
                doc_ids.append(cid)
                doc_texts.append(txt)
            elif distractors_added < max_corpus_trec_distractors:
                doc_ids.append(cid)
                doc_texts.append(txt)
                distractors_added += 1
        protocol = f"judged_docs_plus_{max_corpus_trec_distractors}_distractors (N={len(doc_ids)})"
    else:
        for r in corpus_ds:
            cid = str(r["_id"])
            title = str(r.get("title") or "").strip()
            body = str(r.get("text") or "").strip()
            doc_ids.append(cid)
            doc_texts.append(f"{title} {body}".strip())
        protocol = f"full_corpus (N={len(doc_ids)})"

    return {
        "name": name,
        "protocol": protocol,
        "doc_ids": doc_ids,
        "doc_texts": doc_texts,
        "eval_qids": eval_qids,
        "eval_q_texts": [q_texts[q] for q in eval_qids],
        "qrels": qrels,
    }


def eval_msmarco_dev(encoder: nn.Module, tok, dev_items: list[tuple[str, str, str]], device: torch.device) -> float:
    queries = [q for q, _, _ in dev_items]
    pos_docs = [p for _, p, _ in dev_items]
    q_embs = encode_texts(encoder, tok, queries, device, max_len=64, batch_size=128)
    d_embs = encode_texts(encoder, tok, pos_docs, device, max_len=192, batch_size=128)
    sims = q_embs @ d_embs.T  # (Q, Q)
    ranks = torch.argsort(sims, dim=-1, descending=True)
    rr_sum = 0.0
    for i in range(len(dev_items)):
        # Find rank of matching diagonal document i
        top10 = ranks[i, :10].tolist()
        if i in top10:
            rr_sum += 1.0 / (top10.index(i) + 1)
    return rr_sum / max(len(dev_items), 1)


def eval_beir_dataset(encoder: nn.Module, tok, task: dict[str, Any], device: torch.device) -> float:
    d_embs = encode_texts(encoder, tok, task["doc_texts"], device, max_len=192, batch_size=128)
    q_embs = encode_texts(encoder, tok, task["eval_q_texts"], device, max_len=96, batch_size=128)
    sims = (q_embs @ d_embs.T).numpy()
    doc_ids = task["doc_ids"]
    ndcgs = []
    for qi, qid in enumerate(task["eval_qids"]):
        row = sims[qi]
        top_idx = np.argpartition(-row, kth=min(10, len(row) - 1))[:10]
        top_idx = top_idx[np.argsort(-row[top_idx])]
        ranked = [doc_ids[idx] for idx in top_idx]
        ndcgs.append(compute_ndcg_at_k(ranked, task["qrels"][qid], k=10))
    return float(np.mean(ndcgs))


def train_and_eval_one(
    norm: str,
    seed: int,
    uptrain_seed: int,
    train_items: list[tuple[str, str, str]],
    dev_items: list[tuple[str, str, str]],
    beir_tasks: dict[str, dict[str, Any]],
    steps: int,
    batch_size: int,
    lr: float,
    device: torch.device,
) -> dict[str, Any]:
    ckpt_dir = CKPT_ROOT / f"modernbert_{norm}_seed{uptrain_seed}"
    if not (ckpt_dir / "norm_meta.json").exists():
        raise FileNotFoundError(f"Missing uptrained checkpoint: {ckpt_dir}")

    set_seed(seed)
    encoder, pcnt, meta = load_uptrained_modernbert(ckpt_dir, task="encoder")
    tok = AutoTokenizer.from_pretrained(ckpt_dir)
    encoder = encoder.to(device)

    optim = torch.optim.AdamW(encoder.parameters(), lr=lr, weight_decay=0.01)
    warmup = max(steps // 10, 1)
    sched = torch.optim.lr_scheduler.LambdaLR(
        optim,
        lambda st: min(float(st + 1) / warmup, 1.0) if st < warmup else max(0.1, 1.0 - 0.9 * (st - warmup) / max(steps - warmup, 1)),
    )

    reset_peak_vram(device)
    rng = np.random.default_rng(seed)
    n_pool = len(train_items)
    t0 = time.perf_counter()
    tot_ex = 0

    encoder.train()
    for step in range(1, steps + 1):
        idxs = rng.integers(0, n_pool, size=batch_size)
        qs = [train_items[i][0] for i in idxs]
        ps = [train_items[i][1] for i in idxs]
        ns = [train_items[i][2] for i in idxs]

        q_enc = tok(qs, padding=True, truncation=True, max_length=64, return_tensors="pt").to(device)
        d_enc = tok(ps + ns, padding=True, truncation=True, max_length=192, return_tensors="pt").to(device)

        optim.zero_grad(set_to_none=True)
        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=(device.type == "cuda")):
            q_out = encoder(**q_enc)
            d_out = encoder(**d_enc)
            q_emb = mean_pool_norm(q_out.last_hidden_state, q_enc["attention_mask"])
            d_emb = mean_pool_norm(d_out.last_hidden_state, d_enc["attention_mask"])
            logits = (q_emb @ d_emb.T) / 0.05
            targets = torch.arange(batch_size, device=device)
            loss = F.cross_entropy(logits, targets)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(encoder.parameters(), 1.0)
        optim.step()
        sched.step()
        tot_ex += batch_size
        if step == 1 or step % 100 == 0 or step == steps:
            print(f"  [BEIR ft {norm} s={seed}] step {step}/{steps} | loss={loss.item():.4f}", flush=True)

    dt = time.perf_counter() - t0
    peak_vram = get_peak_vram_gib(device)
    tps = tot_ex / max(dt, 1e-6)

    mrr10 = eval_msmarco_dev(encoder, tok, dev_items, device)
    beir_scores: dict[str, float] = {}
    for bname in BEIR_DATASETS:
        beir_scores[bname] = eval_beir_dataset(encoder, tok, beir_tasks[bname], device)
    beir_avg = float(np.mean(list(beir_scores.values())))

    del encoder
    torch.cuda.empty_cache()

    return {
        "normalizer": norm,
        "param_count_per_head": pcnt,
        "seed": seed,
        "checkpoint_path": str(ckpt_dir.relative_to(REPO_ROOT)),
        "msmarco_dev_mrr10": mrr10,
        "beir_scores": beir_scores,
        "beir_avg_ndcg10": beir_avg,
        "examples_per_sec": round(tps, 2),
        "peak_vram_gib": round(peak_vram, 4),
    }


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--methods", type=str, nargs="*", default=GROUP_N_METHODS)
    p.add_argument("--seeds", type=int, nargs="*", default=[2021, 2022, 2023])
    p.add_argument("--uptrain_seed", type=int, default=2021)
    p.add_argument("--steps", type=int, default=400)
    p.add_argument("--batch_size", type=int, default=32)
    p.add_argument("--lr", type=float, default=2e-5)
    args = p.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    train_items, dev_items = prepare_msmarco_splits(n_train=12800, n_dev=1000)
    print("Loading 5 BEIR datasets...", flush=True)
    beir_tasks = {b: load_beir_task(b) for b in BEIR_DATASETS}
    protocols = {b: beir_tasks[b]["protocol"] for b in BEIR_DATASETS}
    print("BEIR protocols:", protocols, flush=True)

    runs_dir = RESULTS_DIR / "beir_runs"
    runs_dir.mkdir(parents=True, exist_ok=True)
    raw_rows: list[dict[str, object]] = []
    run_records: list[dict[str, Any]] = []

    for norm in args.methods:
        for seed in args.seeds:
            out_json = runs_dir / f"beir_{norm}_seed{seed}.json"
            if out_json.exists():
                print(f"[SKIP] BEIR {norm} seed={seed}", flush=True)
                rec = json.loads(out_json.read_text())
            else:
                print(f"=== [EXP-N1 BEIR] normalizer={norm} seed={seed} ===", flush=True)
                rec = train_and_eval_one(
                    norm=norm,
                    seed=seed,
                    uptrain_seed=args.uptrain_seed,
                    train_items=train_items,
                    dev_items=dev_items,
                    beir_tasks=beir_tasks,
                    steps=args.steps,
                    batch_size=args.batch_size,
                    lr=args.lr,
                    device=device,
                )
                out_json.write_text(json.dumps(rec, indent=2))
            run_records.append(rec)

            def _row(subtask: str, mname: str, val: float) -> dict[str, object]:
                vf = float(val)
                assert math.isfinite(vf)
                return {
                    "exp_id": "EXP-N1",
                    "task": "beir_retrieval",
                    "subtask": subtask,
                    "backbone": "ModernBERT-base",
                    "normalizer": norm,
                    "param_count_per_head": rec["param_count_per_head"],
                    "seed": seed,
                    "metric_name": mname,
                    "metric_value": vf,
                    "train_tokens_or_epochs": f"{args.steps}steps",
                    "tokens_per_sec": rec["examples_per_sec"],
                    "peak_vram_gib": rec["peak_vram_gib"],
                    "checkpoint_path": rec["checkpoint_path"],
                }

            raw_rows.append(_row("msmarco_dev", "mrr@10", rec["msmarco_dev_mrr10"]))
            for bname in BEIR_DATASETS:
                raw_rows.append(_row(bname.replace("-", "_"), "ndcg@10", rec["beir_scores"][bname]))
            raw_rows.append(_row("beir_avg", "ndcg@10", rec["beir_avg_ndcg10"]))

    with (RESULTS_DIR / "beir_retrieval.csv").open("w", newline="") as f:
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
    with (RESULTS_DIR / "beir_retrieval_summary.csv").open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["exp_id", "task", "subtask", "backbone", "normalizer", "param_count_per_head", "metric_name", "mean", "std", "n_seeds"])
        w.writeheader()
        w.writerows(summary_rows)

    (RESULTS_DIR / "beir_retrieval.json").write_text(
        json.dumps({"protocols": protocols, "runs": raw_rows, "summary": summary_rows}, indent=2)
    )
    print(f"Saved BEIR outputs -> {RESULTS_DIR}")


if __name__ == "__main__":
    main()
