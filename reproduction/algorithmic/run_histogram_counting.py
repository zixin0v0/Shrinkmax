"""EXP-A3: Histogram Counting benchmark (Behrens et al., ICML 2025, Relation-Based d < A)."""
from __future__ import annotations

import argparse
import time
from collections import Counter

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch import Tensor

from common import (
    CKPT_DIR,
    EXP_A3_ABLATION_METHODS,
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


def sample_histogram_batch(
    rng: np.random.Generator,
    batch_size: int,
    seq_len: int,
    vocab_a: int = 64,
    max_count: int = 32,
) -> tuple[Tensor, Tensor]:
    """
    Generate Behrens et al. HistogramDatasetSampleBackwardWithBOS batches:
      - No artificial input noise.
      - BOS token = vocab_a at position 0.
      - Content tokens in [0, vocab_a - 1], with counts kept within [1, min(seq_len, max_count)].
    """
    X = np.empty((batch_size, seq_len + 1), dtype=np.int64)
    Y = np.empty((batch_size, seq_len + 1), dtype=np.int64)
    X[:, 0] = vocab_a
    Y[:, 0] = 0

    cap = min(seq_len, max_count)
    for b in range(batch_size):
        parts: list[int] = []
        rem = seq_len
        while rem > 0:
            slots_after = vocab_a - len(parts) - 1
            lo = max(1, rem - cap * slots_after)
            hi = min(cap, rem)
            if lo == hi:
                k = lo
            elif rem <= cap and rem > 1 and lo == 1:
                k = int(rng.integers(1, rem))
            else:
                # Sample count sizes skewed comparably to Behrens partitions
                k = int(rng.integers(lo, min(hi, max(lo + 1, cap // 2)) + 1)) if len(parts) < vocab_a // 2 and lo < cap // 2 else int(rng.integers(lo, hi + 1))
            parts.append(k)
            rem -= k

        tokens = rng.choice(vocab_a, size=len(parts), replace=False)
        seq = np.repeat(tokens, parts)
        rng.shuffle(seq)
        cnt = Counter(seq.tolist())
        X[b, 1:] = seq
        Y[b, 1:] = [cnt[int(t)] for t in seq]

    return torch.from_numpy(X), torch.from_numpy(Y)


def build_variable_length_pool(
    seed: int,
    num_batches: int,
    batch_size: int,
    min_len: int,
    max_len: int,
    vocab_a: int,
    max_count: int,
) -> list[tuple[Tensor, Tensor]]:
    """Pre-generate variable-length BOS-anchored batches so training forces true counting."""
    rng = np.random.default_rng(seed)
    pool: list[tuple[Tensor, Tensor]] = []
    lengths = np.linspace(min_len, max_len, num=min(16, max_len - min_len + 1), dtype=int)
    for i in range(num_batches):
        l_b = int(lengths[i % len(lengths)])
        pool.append(sample_histogram_batch(rng, batch_size, l_b, vocab_a=vocab_a, max_count=max_count))
    return pool


class HistogramCountingTransformer(nn.Module):
    """Official 2-layer NoPE + BOS anchor Transformer + QK-Norm (d < A Relation-Based)."""

    def __init__(
        self,
        vocab_a: int = 64,
        d_model: int = 16,
        n_heads: int = 2,
        n_layers: int = 2,
        d_ff: int = 64,
        n_classes: int = 65,
        norm_name: str = "softmax",
        h: float = 0.5,
        init_beta: float | None = None,
        init_alpha: float | None = None,
        init_tau: float | None = None,
    ) -> None:
        super().__init__()
        self.vocab_a = vocab_a
        self.d_model = d_model
        self.n_heads = n_heads
        self.d_head = d_model // n_heads
        self.scale = self.d_head ** -0.5

        self.embed = nn.Embedding(vocab_a + 1, d_model)  # vocab_a is BOS
        self.blocks = nn.ModuleList()
        param_cnt = 0
        for _ in range(n_layers):
            norm_mod, pcnt = build_normalizer(
                norm_name, num_heads=n_heads, h=h, init_beta=init_beta, init_alpha=init_alpha, init_tau=init_tau
            )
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
        self.head = nn.Linear(d_model, n_classes)

    def forward(self, x_ids: Tensor) -> Tensor:
        B, L = x_ids.shape
        x = self.embed(x_ids)
        for blk in self.blocks:
            h = blk["ln1"](x)
            q = blk["q_norm"](blk["q_proj"](h).view(B, L, self.n_heads, self.d_head).transpose(1, 2))
            k = blk["k_norm"](blk["k_proj"](h).view(B, L, self.n_heads, self.d_head).transpose(1, 2))
            v = blk["v_proj"](h).view(B, L, self.n_heads, self.d_head).transpose(1, 2)

            scores = torch.matmul(q, k.transpose(-1, -2)) * self.scale
            attn = blk["norm_op"](scores)
            ctx = torch.matmul(attn, v).transpose(1, 2).contiguous().view(B, L, self.d_model)
            x = x + blk["out_proj"](ctx)

            h2 = blk["ln2"](x)
            x = x + blk["ff2"](F.relu(blk["ff1"](h2)))
        return self.head(self.ln_f(x))


@torch.no_grad()
def evaluate_split(
    model: HistogramCountingTransformer,
    X: Tensor,
    Y: Tensor,
    device: torch.device,
    sub_bs: int = 64,
) -> tuple[float, float]:
    model.eval()
    correct = 0
    abs_err = 0.0
    total = 0
    for i in range(0, X.shape[0], sub_bs):
        xb = X[i : i + sub_bs].to(device)
        yb = Y[i : i + sub_bs, 1:].to(device)
        logits = model(xb)[:, 1:, :]
        preds = logits.argmax(dim=-1)
        correct += int((preds == yb).sum().item())
        abs_err += float((preds - yb).abs().float().sum().item())
        total += int(yb.numel())
    return 100.0 * correct / max(total, 1), abs_err / max(total, 1)


def run_one(
    norm_name: str,
    seed: int,
    train_pool: list[tuple[Tensor, Tensor]],
    val_xy: tuple[Tensor, Tensor],
    eval_sets: dict[int, tuple[Tensor, Tensor]],
    args: argparse.Namespace,
    device: torch.device,
) -> list[dict[str, object]]:
    set_seed(seed)
    rng_order = np.random.default_rng(seed * 1000 + 13)
    model = HistogramCountingTransformer(
        vocab_a=args.vocab_a,
        d_model=args.d_model,
        n_heads=args.n_heads,
        n_layers=args.n_layers,
        d_ff=args.d_ff,
        n_classes=args.max_count + 1,
        norm_name=norm_name,
        h=args.h,
        init_beta=args.init_beta,
        init_alpha=args.init_alpha,
        init_tau=args.init_tau,
    ).to(device)

    optim = torch.optim.AdamW(model.parameters(), lr=args.lr, betas=(0.9, 0.98), weight_decay=0.01)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(optim, T_max=args.steps, eta_min=args.lr * 0.1)

    best_val = -1.0
    best_state = None
    reset_peak_vram(device)
    t0 = time.perf_counter()
    tokens_done = 0
    n_pool = len(train_pool)

    for step in range(1, args.steps + 1):
        model.train()
        xb, yb = train_pool[int(rng_order.integers(0, n_pool))]
        xb = xb.to(device, non_blocking=True)
        yb = yb[:, 1:].to(device, non_blocking=True)
        optim.zero_grad(set_to_none=True)
        logits = model(xb)[:, 1:, :]
        loss = F.cross_entropy(logits.reshape(-1, logits.shape[-1]), yb.reshape(-1))
        if not torch.isfinite(loss):
            raise RuntimeError(f"Non-finite loss at step {step} for {norm_name} seed={seed}")
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optim.step()
        sched.step()
        tokens_done += int(xb.numel())

        if step == 1 or step % 1000 == 0 or step == args.steps:
            el = max(time.perf_counter() - t0, 1e-6)
            print(
                f"[STEP] {norm_name} seed={seed} step={step}/{args.steps} loss={float(loss.item()):.5f} sps={step/el:.1f} tps={tokens_done/el:.0f}",
                flush=True,
            )

        if step % args.eval_every == 0 or step == args.steps:
            val_acc, _ = evaluate_split(model, val_xy[0], val_xy[1], device)
            if val_acc > best_val:
                best_val = val_acc
                best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}

    elapsed = time.perf_counter() - t0
    tok_per_sec = tokens_done / max(elapsed, 1e-6)
    peak_vram = get_peak_vram_gib(device)

    if best_state is not None:
        model.load_state_dict({k: v.to(device) for k, v in best_state.items()})

    label_name = args.label_override or norm_name
    ckpt_rel = ""
    if not args.no_save_ckpt:
        ckpt_subdir = args.ckpt_subdir or "histogram_counting"
        ckpt_rel = save_checkpoint(
            CKPT_DIR / ckpt_subdir / f"{label_name}_seed{seed}.pt",
            model,
            {
                "exp_id": "EXP-A3",
                "normalizer": label_name,
                "base_normalizer": norm_name,
                "h": args.h,
                "init_beta": args.init_beta,
                "init_alpha": args.init_alpha,
                "init_tau": args.init_tau,
                "steps": args.steps,
                "seed": seed,
                "best_val_acc": best_val,
            },
        )

    rows: list[dict[str, object]] = []
    # Always record disjoint validation metric explicitly for zero-test-leakage selection
    rows.append(
        {
            "exp_id": "EXP-A3",
            "task": "histogram_counting",
            "subtask": f"val_L={args.train_len}",
            "backbone": f"NoPE-BOS-{args.n_layers}L{args.n_heads}H-d{args.d_model}-QKNorm",
            "normalizer": label_name,
            "param_count_per_head": model.param_count_per_head,
            "seed": seed,
            "metric_name": "val_count_acc_pct",
            "metric_value": round(best_val, 4),
            "train_tokens_or_epochs": f"{args.steps}_steps",
            "tokens_per_sec": round(tok_per_sec, 2),
            "peak_vram_gib": round(peak_vram, 4),
            "checkpoint_path": ckpt_rel,
        }
    )
    parts = []
    if not args.val_only:
        for l_ev, (xe, ye) in eval_sets.items():
            sub_bs = 16 if l_ev >= 512 else 64
            acc, mae = evaluate_split(model, xe, ye, device, sub_bs=sub_bs)
            parts.append(f"L={l_ev}:{acc:.2f}%({mae:.2f})")
            for mname, mval in (("count_acc_pct", acc), ("count_mae", mae)):
                rows.append(
                    {
                        "exp_id": "EXP-A3",
                        "task": "histogram_counting",
                        "subtask": f"L={l_ev}",
                        "backbone": f"NoPE-BOS-{args.n_layers}L{args.n_heads}H-d{args.d_model}-QKNorm",
                        "normalizer": label_name,
                        "param_count_per_head": model.param_count_per_head,
                        "seed": seed,
                        "metric_name": mname,
                        "metric_value": round(mval, 4),
                        "train_tokens_or_epochs": f"{args.steps}_steps",
                        "tokens_per_sec": round(tok_per_sec, 2),
                        "peak_vram_gib": round(peak_vram, 4),
                        "checkpoint_path": ckpt_rel,
                    }
                )
    print(f"[EXP-A3] {label_name:24s} seed={seed} | val={best_val:.2f}% | {' | '.join(parts)} | {elapsed:.1f}s | {peak_vram:.2f} GiB", flush=True)
    return rows


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--methods", nargs="+", default=GROUP_A_METHODS + EXP_A3_ABLATION_METHODS)
    p.add_argument("--seeds", nargs="+", type=int, default=SEEDS_DEFAULT)
    p.add_argument("--vocab_a", type=int, default=64)
    p.add_argument("--d_model", type=int, default=16)
    p.add_argument("--n_heads", type=int, default=2)
    p.add_argument("--n_layers", type=int, default=2)
    p.add_argument("--d_ff", type=int, default=64)
    p.add_argument("--h", type=float, default=0.5)
    p.add_argument("--init_beta", type=float, default=None)
    p.add_argument("--init_alpha", type=float, default=None)
    p.add_argument("--init_tau", type=float, default=None)
    p.add_argument("--label_override", type=str, default="")
    p.add_argument("--ckpt_subdir", type=str, default="histogram_counting_12k")
    p.add_argument("--no_save_ckpt", action="store_true")
    p.add_argument("--val_only", action="store_true")
    p.add_argument("--min_train_len", type=int, default=16)
    p.add_argument("--train_len", type=int, default=64)
    p.add_argument("--max_count", type=int, default=32)
    p.add_argument("--eval_lens", nargs="+", type=int, default=[64, 128, 256, 512])
    p.add_argument("--pool_batches", type=int, default=512)
    p.add_argument("--steps", type=int, default=12000)
    p.add_argument("--batch_size", type=int, default=128)
    p.add_argument("--lr", type=float, default=3e-3)
    p.add_argument("--eval_every", type=int, default=2000)
    p.add_argument("--eval_samples", type=int, default=256)
    p.add_argument("--out_prefix", type=str, default="histogram_counting")
    args = p.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    LOG_DIR.mkdir(parents=True, exist_ok=True)

    train_pool = build_variable_length_pool(
        seed=4242,
        num_batches=args.pool_batches,
        batch_size=args.batch_size,
        min_len=args.min_train_len,
        max_len=args.train_len,
        vocab_a=args.vocab_a,
        max_count=args.max_count,
    )

    eval_rng = np.random.default_rng(7777)
    val_xy = sample_histogram_batch(eval_rng, args.eval_samples, args.train_len, args.vocab_a, args.max_count)
    eval_sets = {
        l_ev: sample_histogram_batch(eval_rng, args.eval_samples, l_ev, args.vocab_a, args.max_count)
        for l_ev in args.eval_lens
    }

    all_rows: list[dict[str, object]] = []
    for method in args.methods:
        for seed in args.seeds:
            all_rows.extend(run_one(method, seed, train_pool, val_xy, eval_sets, args, device))

    summarize_and_save(args.out_prefix, all_rows, vars(args))


if __name__ == "__main__":
    main()
