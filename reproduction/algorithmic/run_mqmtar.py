"""EXP-A2: MQMTAR zero-shot length generalization benchmark (Vasylenko et al., ICLR 2026)."""
from __future__ import annotations

import argparse
import time

import numpy as np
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


class MQMTARGenerator:
    """MQMTAR context generator matching deep-spin/asentmax with query-adjacent target formatting."""

    def __init__(
        self,
        abc_size: int = 64,
        vocab_size: int = 1024,
        k_len: int = 2,
        v_len: int = 2,
        num_kv: float = 0.8,
        num_q: int = 4,
        seed: int = 42,
    ) -> None:
        self.abc_size = abc_size
        self.vocab_size = vocab_size
        self.k_len = k_len
        self.v_len = v_len
        self.num_kv = num_kv
        self.num_q = num_q

        self.space_token = 0
        self.kv_sep_token = 1
        self.q_sep_token = 2
        self.start_ids_from = 3
        self.bos_token = abc_size + 3
        self.total_vocab = abc_size + 4
        self.kv_len = k_len + v_len + 1
        self.query_block_len = 1 + k_len + 1 + v_len  # q_sep, k0, k1, kv_sep, v0, v1

        self.rng = np.random.default_rng(seed)
        ids = np.arange(self.start_ids_from, self.abc_size + self.start_ids_from)
        all_keys = np.array(np.meshgrid(*[ids] * k_len)).T.reshape(-1, k_len)
        all_vals = np.array(np.meshgrid(*[ids] * v_len)).T.reshape(-1, v_len)
        k_idx = self.rng.choice(len(all_keys), vocab_size, replace=False)
        v_idx = self.rng.choice(len(all_vals), vocab_size, replace=False)
        self.k_vocab = all_keys[k_idx]
        self.v_vocab = all_vals[v_idx]

    def sample_sequence(self, total_seq_len: int) -> tuple[list[int], list[int]]:
        """
        Build a fixed-length sequence of length `total_seq_len + 1` (so inp/tgt have length `total_seq_len`):
            [BOS] + kv_context(kv_len_ctx) + sum_{q=1..num_q} [q_sep, k_q, kv_sep, v_q]
        """
        q_total = self.num_q * self.query_block_len
        kv_ctx_len = total_seq_len + 1 - 1 - q_total  # total_seq_len + 1 minus [BOS] minus query blocks
        num_kv = int(kv_ctx_len * self.num_kv // (self.k_len + self.v_len + 2))
        num_kv = max(self.num_q, min(num_kv, self.k_vocab.shape[0]))

        k_idx = self.rng.choice(self.k_vocab.shape[0], num_kv, replace=False)
        v_idx = self.rng.choice(self.v_vocab.shape[0], num_kv, replace=False)
        k = self.k_vocab[k_idx]
        v = self.v_vocab[v_idx]

        del_token_id = -100
        rep_token_id = -200
        sep = np.full((num_kv, 1), self.kv_sep_token)
        bound = np.full((num_kv, 1), rep_token_id)
        kv = np.concatenate((k, sep, v, bound), axis=1)

        zeros_len = (kv_ctx_len // num_kv + 1) * 2
        sample = np.full((num_kv, zeros_len), self.space_token)
        ins_from = zeros_len // 2 - self.kv_len // 2
        ins_to = ins_from + self.kv_len + 1
        sample[:, ins_from:ins_to] = kv

        zeros_pos = np.concatenate((np.arange(ins_from), np.arange(ins_to, zeros_len))).reshape(1, -1).repeat(num_kv, 0)
        slice_size = zeros_len - kv_ctx_len // num_kv
        y_ids = self.rng.permuted(zeros_pos, axis=1)[:, :slice_size].flatten()
        x_ids = np.arange(num_kv).repeat(slice_size)
        sample[x_ids, y_ids] = del_token_id
        sample = sample[sample != del_token_id]
        sample[sample == rep_token_id] = self.space_token
        ctx_list = sample.tolist()

        # Trim or pad ctx_list by 1-2 spaces if integer rounding shifts kv_ctx_len slightly
        if len(ctx_list) > kv_ctx_len:
            ctx_list = ctx_list[:kv_ctx_len]
        elif len(ctx_list) < kv_ctx_len:
            ctx_list = ctx_list + [self.space_token] * (kv_ctx_len - len(ctx_list))

        q_ids = self.rng.choice(num_kv, size=self.num_q, replace=False)
        query_seq: list[int] = []
        for qid in q_ids:
            query_seq.append(self.q_sep_token)
            query_seq.extend(k[qid].tolist())
            query_seq.append(self.kv_sep_token)
            query_seq.extend(v[qid].tolist())

        full = [self.bos_token] + ctx_list + query_seq
        prefix_len = 1 + len(ctx_list)
        block_mask = [0] * (1 + self.k_len + 1) + [1] * self.v_len
        val_mask = [0] * (prefix_len - 1) + block_mask * self.num_q
        assert len(full) == total_seq_len + 1
        assert len(val_mask) == total_seq_len
        return full, val_mask

    def sample_batch(self, batch_size: int, total_seq_len: int) -> dict[str, Tensor]:
        seqs = []
        vmasks = []
        for _ in range(batch_size):
            full, vm = self.sample_sequence(total_seq_len)
            seqs.append(full)
            vmasks.append(vm)
        arr = torch.tensor(seqs, dtype=torch.long)
        vmask_t = torch.tensor(vmasks, dtype=torch.bool)
        return {
            "input_ids": arr[:, :-1],
            "targets": arr[:, 1:],
            "val_mask": vmask_t,
        }

    def build_pool(self, num_batches: int, batch_size: int, total_seq_len: int) -> list[dict[str, Tensor]]:
        return [self.sample_batch(batch_size, total_seq_len) for _ in range(num_batches)]


def get_nape_slopes(num_heads: int) -> Tensor:
    alibi_heads = num_heads // 2
    slopes = 1.0 / torch.arange(1, alibi_heads + 1, dtype=torch.float32)
    return torch.cat([slopes, torch.zeros(num_heads - alibi_heads, dtype=torch.float32)])


class NAPETransformerLM(nn.Module):
    """Official 2-layer NAPE (half NoPE + half ALiBi) causal Transformer + QK-Norm."""

    def __init__(
        self,
        vocab_size: int,
        d_model: int = 256,
        n_heads: int = 8,
        n_layers: int = 2,
        d_ff: int = 512,
        norm_name: str = "softmax",
        h: float = 0.5,
    ) -> None:
        super().__init__()
        self.vocab_size = vocab_size
        self.d_model = d_model
        self.n_heads = n_heads
        self.d_head = d_model // n_heads
        self.scale = self.d_head ** -0.5

        self.embed = nn.Embedding(vocab_size, d_model)
        self.register_buffer("nape_slopes", get_nape_slopes(n_heads).view(1, n_heads, 1, 1), persistent=False)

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
                        "w_gate": nn.Linear(d_model, d_ff, bias=False),
                        "w_up": nn.Linear(d_model, d_ff, bias=False),
                        "w_down": nn.Linear(d_ff, d_model, bias=False),
                    }
                )
            )
        self.param_count_per_head = param_cnt
        self.ln_f = RMSNorm(d_model)
        self.lm_head = nn.Linear(d_model, vocab_size, bias=False)

    def _alibi_bias(self, L: int, device: torch.device, dtype: torch.dtype) -> Tensor:
        pos = torch.arange(L, device=device, dtype=dtype)
        diff = torch.tril(pos[None, :] - pos[:, None])
        return self.nape_slopes.to(device=device, dtype=dtype) * diff.view(1, 1, L, L)

    def forward(self, input_ids: Tensor) -> Tensor:
        B, L = input_ids.shape
        x = self.embed(input_ids)

        for blk in self.blocks:
            h = blk["ln1"](x)
            q = blk["q_norm"](blk["q_proj"](h).view(B, L, self.n_heads, self.d_head).transpose(1, 2))
            k = blk["k_norm"](blk["k_proj"](h).view(B, L, self.n_heads, self.d_head).transpose(1, 2))
            v = blk["v_proj"](h).view(B, L, self.n_heads, self.d_head).transpose(1, 2)

            scores = torch.matmul(q, k.transpose(-1, -2)) * self.scale
            scores = scores + self._alibi_bias(L, scores.device, scores.dtype)
            with torch.autocast(device_type=scores.device.type, enabled=False):
                attn = blk["norm_op"](scores.float(), is_causal=True).to(dtype=v.dtype)

            ctx = torch.matmul(attn, v).transpose(1, 2).contiguous().view(B, L, self.d_model)
            x = x + blk["out_proj"](ctx)

            h2 = blk["ln2"](x)
            x = x + blk["w_down"](F.silu(blk["w_gate"](h2)) * blk["w_up"](h2))

        return self.lm_head(self.ln_f(x))


@torch.no_grad()
def evaluate_split(
    model: NAPETransformerLM,
    batch: dict[str, Tensor],
    norm_name: str,
    seq_len: int,
    device: torch.device,
) -> float:
    model.eval()
    correct = 0
    total = 0
    sub_bs = 2 if seq_len >= 4096 else (16 if seq_len >= 1024 else 32)
    N_b = batch["input_ids"].shape[0]
    for i in range(0, N_b, sub_bs):
        inp = batch["input_ids"][i : i + sub_bs].to(device)
        tgt = batch["targets"][i : i + sub_bs].to(device)
        vmask = batch["val_mask"][i : i + sub_bs].to(device)
        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=(device.type == "cuda")):
            logits = model(inp)
        preds = logits.argmax(dim=-1)
        correct += int((preds[vmask] == tgt[vmask]).sum().item())
        total += int(vmask.sum().item())
    return 100.0 * correct / max(total, 1)


def run_one(
    norm_name: str,
    seed: int,
    train_pool: list[dict[str, Tensor]],
    total_vocab: int,
    val_batch: dict[str, Tensor],
    eval_batches: dict[int, dict[str, Tensor]],
    args: argparse.Namespace,
    device: torch.device,
) -> list[dict[str, object]]:
    set_seed(seed)
    rng_order = np.random.default_rng(seed * 100 + 7)

    model = NAPETransformerLM(
        vocab_size=total_vocab,
        d_model=args.d_model,
        n_heads=args.n_heads,
        n_layers=args.n_layers,
        d_ff=args.d_ff,
        norm_name=norm_name,
        h=args.h,
    ).to(device)

    optim = torch.optim.AdamW(model.parameters(), lr=args.lr, betas=(0.9, 0.99), weight_decay=0.0)
    warmup = min(400, args.steps // 10)

    def lr_lambda(step: int) -> float:
        if step < warmup:
            return float(step + 1) / float(max(warmup, 1))
        prog = float(step - warmup) / float(max(args.steps - warmup, 1))
        return 0.1 + 0.9 * 0.5 * (1.0 + np.cos(np.pi * prog))

    sched = torch.optim.lr_scheduler.LambdaLR(optim, lr_lambda)

    best_val = -1.0
    best_state = None
    reset_peak_vram(device)
    t0 = time.perf_counter()
    tokens_done = 0
    n_pool = len(train_pool)

    for step in range(1, args.steps + 1):
        model.train()
        batch = train_pool[int(rng_order.integers(0, n_pool))]
        inp = batch["input_ids"].to(device, non_blocking=True)
        tgt = batch["targets"].to(device, non_blocking=True)
        vmask = batch["val_mask"].to(device, non_blocking=True)

        optim.zero_grad(set_to_none=True)
        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=(device.type == "cuda")):
            logits = model(inp)
            loss = F.cross_entropy(logits[vmask], tgt[vmask])
        if not torch.isfinite(loss):
            raise RuntimeError(f"Non-finite loss at step {step} for {norm_name} seed={seed}")
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optim.step()
        sched.step()
        tokens_done += int(inp.numel())

        if step % args.eval_every == 0 or step == args.steps:
            val_acc = evaluate_split(model, val_batch, norm_name, args.train_len, device)
            if val_acc > best_val:
                best_val = val_acc
                best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}

    elapsed = time.perf_counter() - t0
    tok_per_sec = tokens_done / max(elapsed, 1e-6)
    peak_vram = get_peak_vram_gib(device)

    if best_state is not None:
        model.load_state_dict({k: v.to(device) for k, v in best_state.items()})

    ckpt_rel = save_checkpoint(
        CKPT_DIR / "mqmtar" / f"{norm_name}_seed{seed}.pt",
        model,
        {"exp_id": "EXP-A2", "normalizer": norm_name, "seed": seed, "best_val_acc": best_val},
    )

    rows: list[dict[str, object]] = []
    eval_summary = []
    for n_eval, ds in eval_batches.items():
        acc = evaluate_split(model, ds, norm_name, n_eval, device)
        eval_summary.append(f"N={n_eval}:{acc:.2f}%")
        rows.append(
            {
                "exp_id": "EXP-A2",
                "task": "mqmtar",
                "subtask": f"N={n_eval}",
                "backbone": f"NAPE-{args.n_layers}L{args.n_heads}H-QKNorm",
                "normalizer": norm_name,
                "param_count_per_head": model.param_count_per_head,
                "seed": seed,
                "metric_name": "token_recall_acc_pct",
                "metric_value": round(acc, 4),
                "train_tokens_or_epochs": f"{args.steps}_steps",
                "tokens_per_sec": round(tok_per_sec, 2),
                "peak_vram_gib": round(peak_vram, 4),
                "checkpoint_path": ckpt_rel,
            }
        )
    print(f"[EXP-A2] {norm_name:20s} seed={seed} | val={best_val:.2f}% | {' | '.join(eval_summary)} | {elapsed:.1f}s | {peak_vram:.2f} GiB", flush=True)
    return rows


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--methods", nargs="+", default=GROUP_A_METHODS)
    p.add_argument("--seeds", nargs="+", type=int, default=SEEDS_DEFAULT)
    p.add_argument("--train_len", type=int, default=63)
    p.add_argument("--eval_lens", nargs="+", type=int, default=[64, 256, 1024, 4096])
    p.add_argument("--d_model", type=int, default=256)
    p.add_argument("--n_heads", type=int, default=8)
    p.add_argument("--n_layers", type=int, default=2)
    p.add_argument("--d_ff", type=int, default=512)
    p.add_argument("--h", type=float, default=0.5)
    p.add_argument("--abc_size", type=int, default=64)
    p.add_argument("--kv_vocab_size", type=int, default=1024)
    p.add_argument("--pool_batches", type=int, default=512)
    p.add_argument("--steps", type=int, default=5000)
    p.add_argument("--batch_size", type=int, default=128)
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--eval_every", type=int, default=1000)
    p.add_argument("--eval_samples", type=int, default=256)
    p.add_argument("--out_prefix", type=str, default="mqmtar")
    args = p.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    LOG_DIR.mkdir(parents=True, exist_ok=True)

    gen_master = MQMTARGenerator(
        abc_size=args.abc_size,
        vocab_size=args.kv_vocab_size,
        k_len=2,
        v_len=2,
        num_kv=0.8,
        num_q=4,
        seed=42,
    )
    train_pool = gen_master.build_pool(args.pool_batches, args.batch_size, args.train_len)
    val_batch = gen_master.sample_batch(args.eval_samples, args.train_len)
    eval_batches = {
        n_ev: gen_master.sample_batch(args.eval_samples, n_ev)
        for n_ev in args.eval_lens
    }

    all_rows: list[dict[str, object]] = []
    for method in args.methods:
        for seed in args.seeds:
            all_rows.extend(run_one(method, seed, train_pool, gen_master.total_vocab, val_batch, eval_batches, args, device))

    summarize_and_save(args.out_prefix, all_rows, vars(args))


if __name__ == "__main__":
    main()
