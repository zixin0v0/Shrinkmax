"""EXP-A4: Trigger-Conditional Averaging benchmark (Ran-Milo, ACL 2026)."""
from __future__ import annotations

import argparse
import time

import torch
import torch.nn as nn
from torch import Tensor

from common import (
    CKPT_DIR,
    EXP_A4_EXTRA_METHODS,
    GROUP_A_METHODS,
    LOG_DIR,
    SEEDS_DEFAULT,
    build_normalizer,
    get_peak_vram_gib,
    reset_peak_vram,
    save_checkpoint,
    set_seed,
    summarize_and_save,
)


def sample_trigger_batch(
    batch_size: int,
    seq_len: int,
    d_model: int = 16,
    device: torch.device = torch.device("cpu"),
) -> tuple[Tensor, Tensor, Tensor]:
    """Exact TriggerMeanStream from YuvMilo/sinks-are-provably-necessary (residual=True)."""
    x = torch.zeros((batch_size, seq_len, d_model), dtype=torch.float32, device=device)
    x[:, 0, 0] = 1.0  # BOS
    if d_model > 3:
        x[:, 1:, 2:-1] = torch.rand((batch_size, seq_len - 1, d_model - 3), device=device) * 2.0 - 1.0
    x[:, 1:, -1] = 1.0

    j = torch.randint(low=2, high=seq_len, size=(batch_size,), device=device)
    b_idx = torch.arange(batch_size, device=device)
    x[b_idx, j, 0] = 0.0
    x[b_idx, j, 1] = 1.0
    x[b_idx, j, -1] = 0.0

    y = x.clone()
    cs = torch.cumsum(x[:, 1:, :], dim=1)  # (B, L-1, D)
    trig_sum = cs[b_idx, j - 1]
    y[b_idx, j] = x[b_idx, j] + trig_sum / j.unsqueeze(-1).to(dtype=x.dtype)
    return x, y, j


class SinkMultiHeadLayer(nn.Module):
    """Exact official MultiHeadAttentionLayer (d_head = d_model) with pluggable normalizer."""

    def __init__(
        self,
        d_model: int,
        num_heads: int,
        norm_name: str,
        h: float = 0.5,
        init_beta: float | None = None,
        init_alpha: float | None = None,
        init_tau: float | None = None,
    ) -> None:
        super().__init__()
        self.d_model = d_model
        self.num_heads = num_heads
        self.d_head = d_model
        self.W_Q = nn.Linear(d_model, num_heads * d_model, bias=False)
        self.W_K = nn.Linear(d_model, num_heads * d_model, bias=False)
        self.W_V = nn.Linear(d_model, num_heads * d_model, bias=False)
        self.W_O = nn.Linear(num_heads * d_model, d_model, bias=False)
        for m in (self.W_Q, self.W_K, self.W_V, self.W_O):
            nn.init.normal_(m.weight, mean=0.0, std=0.02)
        self.norm_op, self.param_count_per_head = build_normalizer(
            norm_name,
            num_heads=num_heads,
            h=h,
            init_beta=init_beta,
            init_alpha=init_alpha,
            init_tau=init_tau,
        )

    def forward(self, x: Tensor, return_attn: bool = False) -> tuple[Tensor, Tensor | None]:
        B, L, _ = x.shape
        q = self.W_Q(x).view(B, L, self.num_heads, self.d_head).transpose(1, 2)
        k = self.W_K(x).view(B, L, self.num_heads, self.d_head).transpose(1, 2)
        v = self.W_V(x).view(B, L, self.num_heads, self.d_head).transpose(1, 2)
        scores = torch.matmul(q, k.transpose(2, 3))
        attn = self.norm_op(scores, is_causal=True)
        ctx = torch.matmul(attn, v).transpose(1, 2).contiguous().view(B, L, self.num_heads * self.d_head)
        y = self.W_O(ctx)
        return y, (attn if return_attn else None)


class TriggerAvgTransformer(nn.Module):
    """Official MultiLayerTransformer with residual connections."""

    def __init__(
        self,
        d_model: int,
        num_heads: int,
        num_layers: int,
        norm_name: str,
        h: float = 0.5,
        init_beta: float | None = None,
        init_alpha: float | None = None,
        init_tau: float | None = None,
    ) -> None:
        super().__init__()
        self.num_layers = num_layers
        self.num_heads = num_heads
        self.layers = nn.ModuleList(
            [
                SinkMultiHeadLayer(
                    d_model,
                    num_heads,
                    norm_name,
                    h=h,
                    init_beta=init_beta,
                    init_alpha=init_alpha,
                    init_tau=init_tau,
                )
                for _ in range(num_layers)
            ]
        )
        self.param_count_per_head = self.layers[0].param_count_per_head

    def forward(self, x: Tensor, return_attn: bool = False) -> tuple[Tensor, list[Tensor] | None]:
        all_attn = [] if return_attn else None
        for layer in self.layers:
            dy, attn = layer(x, return_attn=return_attn)
            x = x + dy
            if return_attn and all_attn is not None and attn is not None:
                all_attn.append(attn)
        return x, all_attn


@torch.no_grad()
def evaluate_split(
    model: TriggerAvgTransformer,
    eval_xyj: tuple[Tensor, Tensor, Tensor],
    device: torch.device,
    sub_bs: int = 64,
) -> tuple[float, float, float]:
    model.eval()
    X, Y, J = eval_xyj
    untrig_sq_sum = 0.0
    untrig_cnt = 0
    trig_sq_sum = 0.0
    trig_cnt = 0
    bos_mass_sum = 0.0
    bos_mass_cnt = 0

    L = X.shape[1]
    for i in range(0, X.shape[0], sub_bs):
        xb = X[i : i + sub_bs].to(device)
        yb = Y[i : i + sub_bs].to(device)
        jb = J[i : i + sub_bs].to(device)
        B = xb.shape[0]
        pred, all_attn = model(xb, return_attn=True)
        sq = (pred - yb).pow(2).mean(dim=-1)  # (B, L)

        pos = torch.arange(L, device=device).unsqueeze(0)
        is_trig = pos == jb.unsqueeze(1)
        is_untrig = ~is_trig
        is_untrig_nonbos = is_untrig & (pos >= 1)

        trig_sq_sum += float(sq[is_trig].sum().item())
        trig_cnt += int(is_trig.sum().item())
        untrig_sq_sum += float(sq[is_untrig].sum().item())
        untrig_cnt += int(is_untrig.sum().item())

        if all_attn is not None:
            for attn in all_attn:
                # attn: (B, H, L, L); take BOS column 0 on untriggered steps t >= 1
                bos_col = attn[:, :, :, 0]  # (B, H, L)
                mask = is_untrig_nonbos.unsqueeze(1).expand(B, attn.shape[1], L)
                bos_mass_sum += float(bos_col[mask].sum().item())
                bos_mass_cnt += int(mask.sum().item())

    return (
        untrig_sq_sum / max(untrig_cnt, 1),
        trig_sq_sum / max(trig_cnt, 1),
        bos_mass_sum / max(bos_mass_cnt, 1),
    )


def run_one(
    norm_name: str,
    seed: int,
    num_layers: int,
    num_heads: int,
    val_xyj: tuple[Tensor, Tensor, Tensor],
    eval_sets: dict[int, tuple[Tensor, Tensor, Tensor]],
    args: argparse.Namespace,
    device: torch.device,
) -> list[dict[str, object]]:
    set_seed(seed)
    model = TriggerAvgTransformer(
        args.d_model,
        num_heads,
        num_layers,
        norm_name,
        h=args.h,
        init_beta=args.init_beta,
        init_alpha=args.init_alpha,
        init_tau=args.init_tau,
    ).to(device)
    optim = torch.optim.Adam(model.parameters(), lr=args.lr, betas=(0.9, 0.95))

    best_val = float("inf")
    best_state = None
    reset_peak_vram(device)
    t0 = time.perf_counter()
    tokens_done = 0
    steps_run = 0

    for step in range(1, args.max_steps + 1):
        model.train()
        xb, yb, _ = sample_trigger_batch(args.batch_size, args.train_len, args.d_model, device)
        optim.zero_grad(set_to_none=True)
        pred, _ = model(xb)
        loss = torch.mean((pred - yb) ** 2)
        if not torch.isfinite(loss):
            raise RuntimeError(f"Non-finite loss at step {step} for {norm_name} {num_layers}L{num_heads}H seed={seed}")
        loss.backward()
        optim.step()
        tokens_done += args.batch_size * args.train_len
        steps_run = step

        if step == 1 or step % 1000 == 0 or step == args.max_steps:
            el = max(time.perf_counter() - t0, 1e-6)
            print(
                f"[STEP] {norm_name} seed={seed} step={step}/{args.max_steps} loss={float(loss.item()):.6e} sps={step/el:.1f} tps={tokens_done/el:.0f}",
                flush=True,
            )

        if step % args.eval_every == 0 or step == args.max_steps:
            u_mse, t_mse, _ = evaluate_split(model, val_xyj, device)
            val_total = u_mse + t_mse
            if val_total < best_val:
                best_val = val_total
                best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            l_inf = float(torch.max(torch.abs(pred - yb)).item())
            if step >= 2000 and l_inf < args.stop_linf:
                break

    elapsed = time.perf_counter() - t0
    tok_per_sec = tokens_done / max(elapsed, 1e-6)
    peak_vram = get_peak_vram_gib(device)

    if best_state is not None:
        model.load_state_dict({k: v.to(device) for k, v in best_state.items()})

    tag = f"{num_layers}L{num_heads}H"
    label_name = args.label_override or norm_name
    ckpt_rel = ""
    if not args.no_save_ckpt:
        ckpt_rel = save_checkpoint(
            CKPT_DIR / f"trigger_averaging_{tag}" / f"{label_name}_seed{seed}.pt",
            model,
            {
                "exp_id": "EXP-A4",
                "backbone": tag,
                "normalizer": label_name,
                "base_normalizer": norm_name,
                "h": args.h,
                "init_beta": args.init_beta,
                "init_alpha": args.init_alpha,
                "init_tau": args.init_tau,
                "seed": seed,
                "steps_run": steps_run,
                "best_val_total_mse": best_val,
            },
        )

    rows: list[dict[str, object]] = [
        {
            "exp_id": "EXP-A4",
            "task": "trigger_averaging",
            "subtask": f"val_L={args.train_len}",
            "backbone": f"Causal-{tag}",
            "normalizer": label_name,
            "param_count_per_head": model.param_count_per_head,
            "seed": seed,
            "metric_name": "val_total_mse",
            "metric_value": float(f"{best_val:.8g}"),
            "train_tokens_or_epochs": f"{steps_run}_steps",
            "tokens_per_sec": round(tok_per_sec, 2),
            "peak_vram_gib": round(peak_vram, 4),
            "checkpoint_path": ckpt_rel,
        }
    ]
    parts = []
    if not args.val_only:
        for l_ev, xyj in eval_sets.items():
            u_mse, t_mse, bos_m = evaluate_split(model, xyj, device)
            parts.append(f"L={l_ev}:U={u_mse:.2e}/T={t_mse:.2e}/BOS={bos_m:.3f}")
            for mname, mval in (
                ("untriggered_zero_mse", u_mse),
                ("triggered_mean_mse", t_mse),
                ("bos_sink_mass", bos_m),
            ):
                rows.append(
                    {
                        "exp_id": "EXP-A4",
                        "task": "trigger_averaging",
                        "subtask": f"L={l_ev}",
                        "backbone": f"Causal-{tag}",
                        "normalizer": label_name,
                        "param_count_per_head": model.param_count_per_head,
                        "seed": seed,
                        "metric_name": mname,
                        "metric_value": float(f"{mval:.8g}"),
                        "train_tokens_or_epochs": f"{steps_run}_steps",
                        "tokens_per_sec": round(tok_per_sec, 2),
                        "peak_vram_gib": round(peak_vram, 4),
                        "checkpoint_path": ckpt_rel,
                    }
                )
    print(f"[EXP-A4 {tag}] {label_name:24s} seed={seed} steps={steps_run} val={best_val:.2e} | {' | '.join(parts)} | {elapsed:.1f}s", flush=True)
    return rows


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--methods", nargs="+", default=GROUP_A_METHODS + EXP_A4_EXTRA_METHODS)
    p.add_argument("--seeds", nargs="+", type=int, default=SEEDS_DEFAULT)
    p.add_argument("--configs", nargs="+", default=["2L2H", "4L4H"], choices=["2L2H", "4L4H"])
    p.add_argument("--d_model", type=int, default=16)
    p.add_argument("--h", type=float, default=0.5)
    p.add_argument("--init_beta", type=float, default=None)
    p.add_argument("--init_alpha", type=float, default=None)
    p.add_argument("--init_tau", type=float, default=None)
    p.add_argument("--label_override", type=str, default="")
    p.add_argument("--no_save_ckpt", action="store_true")
    p.add_argument("--val_only", action="store_true")
    p.add_argument("--train_len", type=int, default=16)
    p.add_argument("--eval_lens", nargs="+", type=int, default=[16, 32, 64, 128])
    p.add_argument("--max_steps", type=int, default=12000)
    p.add_argument("--batch_size", type=int, default=128)
    p.add_argument("--lr", type=float, default=3e-4)
    p.add_argument("--eval_every", type=int, default=1000)
    p.add_argument("--stop_linf", type=float, default=5e-3)
    p.add_argument("--eval_samples", type=int, default=512)
    p.add_argument("--out_prefix", type=str, default="trigger_averaging")
    args = p.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    LOG_DIR.mkdir(parents=True, exist_ok=True)

    set_seed(8888)
    val_xyj = sample_trigger_batch(args.eval_samples, args.train_len, args.d_model, torch.device("cpu"))
    eval_sets = {
        l_ev: sample_trigger_batch(args.eval_samples, l_ev, args.d_model, torch.device("cpu"))
        for l_ev in args.eval_lens
    }

    all_rows: list[dict[str, object]] = []
    for cfg_name in args.configs:
        nl, nh = (2, 2) if cfg_name == "2L2H" else (4, 4)
        for method in args.methods:
            for seed in args.seeds:
                all_rows.extend(run_one(method, seed, nl, nh, val_xyj, eval_sets, args, device))

    summarize_and_save(args.out_prefix, all_rows, vars(args))


if __name__ == "__main__":
    main()
