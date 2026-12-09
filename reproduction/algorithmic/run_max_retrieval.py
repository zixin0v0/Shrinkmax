"""EXP-A1: Max Retrieval zero-shot length generalization benchmark (Veličković et al., ICML 2025)."""
from __future__ import annotations

import argparse
import math
import time
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch import Tensor

from common import (
    CKPT_DIR,
    GROUP_A_METHODS,
    LOG_DIR,
    SEEDS_DEFAULT,
    RMSNorm,
    build_normalizer,
    get_peak_vram_gib,
    reset_peak_vram,
    save_checkpoint,
    set_seed,
    summarize_and_save,
)


class MaxRetrievalTransformer(nn.Module):
    """Lightweight NoPE Transformer + QK-Norm for Top-1 Max Retrieval."""

    def __init__(
        self,
        num_classes: int = 32,
        d_model: int = 64,
        n_heads: int = 4,
        n_layers: int = 1,
        d_ff: int = 128,
        norm_name: str = "softmax",
        h: float = 0.5,
    ) -> None:
        super().__init__()
        self.num_classes = num_classes
        self.d_model = d_model
        self.n_heads = n_heads
        self.d_head = d_model // n_heads
        self.scale = self.d_head ** -0.5

        self.val_emb = nn.Embedding(num_classes + 1, d_model)  # +1 for query token ID = num_classes
        self.key_proj = nn.Linear(1, d_model)
        self.role_emb = nn.Embedding(2, d_model)  # 0=query, 1=item

        self.blocks = nn.ModuleList()
        param_cnt = 0
        for _ in range(n_layers):
            norm_mod, pcnt = build_normalizer(norm_name, num_heads=n_heads, h=h)
            param_cnt = pcnt
            self.blocks.append(
                nn.ModuleDict(
                    {
                        "ln1": RMSNorm(d_model),
                        "q_proj": nn.Linear(d_model, d_model, bias=False),
                        "k_proj": nn.Linear(d_model, d_model, bias=False),
                        "v_proj": nn.Linear(d_model, d_model, bias=False),
                        "q_norm": RMSNorm(self.d_head),
                        "k_norm": RMSNorm(self.d_head),
                        "out_proj": nn.Linear(d_model, d_model, bias=False),
                        "norm_op": norm_mod,
                        "ln2": RMSNorm(d_model),
                        "ff1": nn.Linear(d_model, d_ff),
                        "ff2": nn.Linear(d_ff, d_model),
                    }
                )
            )
        self.param_count_per_head = param_cnt
        self.ln_f = RMSNorm(d_model)
        self.head = nn.Linear(d_model, num_classes)

    def forward(self, keys_scalar: Tensor, vals: Tensor) -> Tensor:
        """
        keys_scalar: (B, N-1) float
        vals:        (B, N-1) long in [0, num_classes - 1]
        Returns logits (B, num_classes) at query position 0.
        """
        B, N_items = vals.shape
        device = vals.device

        q_tok = torch.full((B, 1), self.num_classes, dtype=torch.long, device=device)
        all_vals = torch.cat([q_tok, vals], dim=1)
        all_keys = torch.cat([torch.zeros((B, 1), dtype=keys_scalar.dtype, device=device), keys_scalar], dim=1)
        roles = torch.cat(
            [
                torch.zeros((B, 1), dtype=torch.long, device=device),
                torch.ones((B, N_items), dtype=torch.long, device=device),
            ],
            dim=1,
        )
        x = self.val_emb(all_vals) + self.key_proj(all_keys.unsqueeze(-1)) * roles.unsqueeze(-1).to(keys_scalar.dtype) + self.role_emb(roles)

        for blk in self.blocks:
            h = blk["ln1"](x)
            N = h.shape[1]
            q = blk["q_norm"](blk["q_proj"](h).view(B, N, self.n_heads, self.d_head).transpose(1, 2))
            k = blk["k_norm"](blk["k_proj"](h).view(B, N, self.n_heads, self.d_head).transpose(1, 2))
            v = blk["v_proj"](h).view(B, N, self.n_heads, self.d_head).transpose(1, 2)

            scores = torch.matmul(q, k.transpose(-1, -2)) * self.scale
            attn = blk["norm_op"](scores)
            ctx = torch.matmul(attn, v).transpose(1, 2).contiguous().view(B, N, self.d_model)
            x = x + blk["out_proj"](ctx)

            h2 = blk["ln2"](x)
            x = x + blk["ff2"](F.gelu(blk["ff1"](h2)))

        return self.head(self.ln_f(x[:, 0, :]))


def sample_batch(batch_size: int, seq_len: int, num_classes: int, device: torch.device) -> tuple[Tensor, Tensor, Tensor]:
    n_items = seq_len - 1
    keys = torch.rand((batch_size, n_items), device=device) * 4.0 - 2.0
    vals = torch.randint(0, num_classes, (batch_size, n_items), device=device)
    max_idx = keys.argmax(dim=1)
    targets = vals.gather(1, max_idx.unsqueeze(1)).squeeze(1)
    return keys, vals, targets


@torch.no_grad()
def evaluate_split(
    model: MaxRetrievalTransformer,
    eval_data: list[tuple[Tensor, Tensor, Tensor]],
    norm_name: str,
    seq_len: int,
    device: torch.device,
) -> float:
    model.eval()
    correct = 0
    total = 0
    sub_bs = 2 if seq_len >= 4096 else (16 if seq_len >= 1024 else 32)
    for keys, vals, targets in eval_data:
        for i in range(0, keys.shape[0], sub_bs):
            k_i = keys[i : i + sub_bs].to(device)
            v_i = vals[i : i + sub_bs].to(device)
            t_i = targets[i : i + sub_bs].to(device)
            logits = model(k_i, v_i)
            correct += int((logits.argmax(dim=-1) == t_i).sum().item())
            total += int(t_i.shape[0])
    return 100.0 * correct / max(total, 1)


def run_one(
    norm_name: str,
    seed: int,
    eval_sets: dict[int, list[tuple[Tensor, Tensor, Tensor]]],
    val_set: list[tuple[Tensor, Tensor, Tensor]],
    args: argparse.Namespace,
    device: torch.device,
) -> list[dict[str, object]]:
    set_seed(seed)
    model = MaxRetrievalTransformer(
        num_classes=args.num_classes,
        d_model=args.d_model,
        n_heads=args.n_heads,
        n_layers=args.n_layers,
        d_ff=args.d_ff,
        norm_name=norm_name,
        h=args.h,
    ).to(device)

    optim = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=0.0)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optim, T_max=args.steps, eta_min=args.lr * 0.1)

    best_val = -1.0
    best_state = None
    reset_peak_vram(device)
    t0 = time.perf_counter()
    tokens_done = 0

    for step in range(1, args.steps + 1):
        model.train()
        keys, vals, targets = sample_batch(args.batch_size, args.train_len, args.num_classes, device)
        optim.zero_grad(set_to_none=True)
        logits = model(keys, vals)
        loss = F.cross_entropy(logits, targets)
        if not torch.isfinite(loss):
            raise RuntimeError(f"Non-finite loss at step {step} for {norm_name} seed={seed}")
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optim.step()
        scheduler.step()
        tokens_done += args.batch_size * args.train_len

        if step % args.eval_every == 0 or step == args.steps:
            val_acc = evaluate_split(model, val_set, norm_name, args.train_len, device)
            if val_acc > best_val:
                best_val = val_acc
                best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}

    elapsed = time.perf_counter() - t0
    tok_per_sec = tokens_done / max(elapsed, 1e-6)
    peak_vram = get_peak_vram_gib(device)

    if best_state is not None:
        model.load_state_dict({k: v.to(device) for k, v in best_state.items()})

    ckpt_rel = save_checkpoint(
        CKPT_DIR / "max_retrieval" / f"{norm_name}_seed{seed}.pt",
        model,
        {"exp_id": "EXP-A1", "normalizer": norm_name, "seed": seed, "best_val_acc": best_val},
    )

    rows: list[dict[str, object]] = []
    eval_summary = []
    for n_eval, ds in eval_sets.items():
        acc = evaluate_split(model, ds, norm_name, n_eval, device)
        eval_summary.append(f"N={n_eval}:{acc:.2f}%")
        rows.append(
            {
                "exp_id": "EXP-A1",
                "task": "max_retrieval",
                "subtask": f"N={n_eval}",
                "backbone": f"Transformer-{args.n_layers}L{args.n_heads}H-QKNorm",
                "normalizer": norm_name,
                "param_count_per_head": model.param_count_per_head,
                "seed": seed,
                "metric_name": "top1_acc_pct",
                "metric_value": round(acc, 4),
                "train_tokens_or_epochs": f"{args.steps}_steps",
                "tokens_per_sec": round(tok_per_sec, 2),
                "peak_vram_gib": round(peak_vram, 4),
                "checkpoint_path": ckpt_rel,
            }
        )
    print(f"[EXP-A1] {norm_name:20s} seed={seed} | val={best_val:.2f}% | {' | '.join(eval_summary)} | {elapsed:.1f}s | {peak_vram:.2f} GiB", flush=True)
    return rows


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--methods", nargs="+", default=GROUP_A_METHODS)
    p.add_argument("--seeds", nargs="+", type=int, default=SEEDS_DEFAULT)
    p.add_argument("--train_len", type=int, default=64)
    p.add_argument("--eval_lens", nargs="+", type=int, default=[64, 256, 1024, 4096])
    p.add_argument("--num_classes", type=int, default=32)
    p.add_argument("--d_model", type=int, default=64)
    p.add_argument("--n_heads", type=int, default=4)
    p.add_argument("--n_layers", type=int, default=1)
    p.add_argument("--d_ff", type=int, default=128)
    p.add_argument("--h", type=float, default=0.5)
    p.add_argument("--steps", type=int, default=4000)
    p.add_argument("--batch_size", type=int, default=128)
    p.add_argument("--lr", type=float, default=2e-3)
    p.add_argument("--eval_every", type=int, default=500)
    p.add_argument("--val_samples", type=int, default=512)
    p.add_argument("--test_samples", type=int, default=512)
    p.add_argument("--out_prefix", type=str, default="max_retrieval")
    args = p.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    LOG_DIR.mkdir(parents=True, exist_ok=True)

    # Fixed deterministic validation & test sets across all methods and seeds
    set_seed(9999)
    val_set = [sample_batch(args.val_samples, args.train_len, args.num_classes, torch.device("cpu"))]
    eval_sets = {
        n_ev: [sample_batch(args.test_samples, n_ev, args.num_classes, torch.device("cpu"))]
        for n_ev in args.eval_lens
    }

    all_rows: list[dict[str, object]] = []
    for method in args.methods:
        for seed in args.seeds:
            all_rows.extend(run_one(method, seed, eval_sets, val_set, args, device))

    cfg = vars(args)
    summarize_and_save(args.out_prefix, all_rows, cfg)


if __name__ == "__main__":
    main()
