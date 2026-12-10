"""EXP-L1: Pre-training & 100-step Pilot runner for Shrinkmax Causal LM on FineWeb-Edu."""
from __future__ import annotations

import argparse
import json
import math
import os
import sys
import time
from pathlib import Path

import torch
import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel as DDP

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT / "reproduction" / "algorithmic"))
sys.path.insert(0, str(REPO_ROOT / "reproduction" / "lm"))

from common import get_peak_vram_gib, reset_peak_vram, set_seed  # noqa: E402
from data import DEFAULT_DATA_DIR, TokenShardDataset, prepare_fineweb_edu_memmap, prepare_wikitext103_test  # noqa: E402
from model import CausalLMConfig, ShrinkmaxCausalLM  # noqa: E402

RESULTS_DIR = REPO_ROOT / "results" / "lm"
CKPT_DIR = Path(__file__).resolve().parent / "checkpoints"


def wsd_lr_multiplier(step: int, total_steps: int, warmup_steps: int, decay_steps: int) -> float:
    if step <= warmup_steps:
        return float(step) / float(max(warmup_steps, 1))
    decay_start = max(total_steps - decay_steps, warmup_steps)
    if step <= decay_start:
        return 1.0
    prog = float(step - decay_start) / float(max(decay_steps, 1))
    return max(0.1, 1.0 - 0.9 * prog)


@torch.no_grad()
def eval_ppl(model: ShrinkmaxCausalLM, ds: TokenShardDataset, batch_size: int, max_tokens: int, device: torch.device) -> tuple[float, dict[str, float]]:
    model.eval()
    total_loss = 0.0
    total_toks = 0
    health_sums: dict[str, float] = {}
    n_batches = 0
    for x, y in ds.iter_eval_batches(batch_size, max_tokens, device):
        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=(device.type == "cuda")):
            if n_batches < 4:
                _, loss, h = model(x, y, return_health=True)
                for k, v in h.items():
                    health_sums[k] = health_sums.get(k, 0.0) + float(v)
            else:
                _, loss = model(x, y, return_health=False)
        total_loss += float(loss.item()) * y.numel()
        total_toks += int(y.numel())
        n_batches += 1
    mean_loss = total_loss / max(total_toks, 1)
    ppl = math.exp(min(mean_loss, 20.0))
    health = {k: v / max(min(n_batches, 4), 1) for k, v in health_sums.items()}
    return ppl, health


def run_train_or_pilot(args: argparse.Namespace) -> dict[str, object]:
    is_dist = int(os.environ.get("WORLD_SIZE", "1")) > 1
    local_rank = int(os.environ.get("LOCAL_RANK", "0"))
    world_size = int(os.environ.get("WORLD_SIZE", "1"))
    if is_dist:
        dist.init_process_group("nccl")
        torch.cuda.set_device(local_rank)
        device = torch.device(f"cuda:{local_rank}")
    else:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    is_main = local_rank == 0

    set_seed(args.seed + local_rank)

    val_path, train_path = prepare_fineweb_edu_memmap(
        out_dir=Path(args.data_dir),
        val_tokens=args.val_tokens,
        train_tokens=args.train_tokens,
    )
    train_ds = TokenShardDataset(train_path, args.seq_len, seed=args.seed + local_rank)
    val_ds = TokenShardDataset(val_path, args.seq_len, seed=args.seed)

    cfg = CausalLMConfig.from_tier(
        args.tier,
        normalizer=args.normalizer,
        h=args.h,
        grad_checkpoint=args.grad_checkpoint,
        init_beta=args.init_beta,
        init_alpha=args.init_alpha,
        init_tau=args.init_tau,
    )
    raw_model = ShrinkmaxCausalLM(cfg).to(device)
    n_params = sum(p.numel() for p in raw_model.parameters())
    model = DDP(raw_model, device_ids=[local_rank]) if is_dist else raw_model

    # Standard weight decay only on 2D+ matrices, zero weight decay on norms/embeddings/normalizer params
    decay_params = []
    nodecay_params = []
    for name, p in raw_model.named_parameters():
        if not p.requires_grad:
            continue
        if p.ndim >= 2 and "tok_emb" not in name and "lm_head" not in name:
            decay_params.append(p)
        else:
            nodecay_params.append(p)
    optim = torch.optim.AdamW(
        [{"params": decay_params, "weight_decay": 0.1}, {"params": nodecay_params, "weight_decay": 0.0}],
        lr=args.lr,
        betas=(0.9, 0.95),
        eps=1e-8,
    )

    total_steps = args.pilot_steps if args.pilot_steps > 0 else args.steps
    warmup_steps = min(args.warmup_steps, max(total_steps // 10, 1))
    decay_steps = max(total_steps // 10, 1)
    sched = torch.optim.lr_scheduler.LambdaLR(
        optim, lambda st: wsd_lr_multiplier(st + 1, total_steps, warmup_steps, decay_steps)
    )

    reset_peak_vram(device)
    tokens_per_step_per_gpu = args.micro_batch * args.grad_accum * args.seq_len
    total_tokens_per_step = tokens_per_step_per_gpu * world_size

    start_step = 0
    step_1_loss = None
    step_last_loss = None
    best_val_ppl = float("inf")
    grad_finite = True
    raw_eta_grad_nz = False
    raw_alpha_grad_nz = False
    timed_tokens = 0
    timed_secs = 0.0
    warmup_measure = min(10, total_steps // 5)

    resume_path = Path(args.resume_state_path) if args.resume_state_path else None
    if resume_path is not None and resume_path.exists():
        ckpt_state = torch.load(resume_path, map_location="cpu", weights_only=False)
        raw_model.load_state_dict(ckpt_state["model_state_dict"], strict=True)
        optim.load_state_dict(ckpt_state["optim_state_dict"])
        sched.load_state_dict(ckpt_state["sched_state_dict"])
        start_step = int(ckpt_state["step"])
        step_1_loss = ckpt_state.get("step_1_loss")
        step_last_loss = ckpt_state.get("step_last_loss")
        best_val_ppl = float(ckpt_state.get("best_val_ppl", float("inf")))
        raw_eta_grad_nz = bool(ckpt_state.get("raw_eta_grad_nz", False))
        raw_alpha_grad_nz = bool(ckpt_state.get("raw_alpha_grad_nz", False))
        if "train_rng_state" in ckpt_state:
            train_ds.rng.bit_generator.state = ckpt_state["train_rng_state"]
        if is_main:
            print(f"[LM RESUME] Loaded {resume_path} at step {start_step}/{total_steps}", flush=True)

    def _save_resume_state(cur_step: int) -> None:
        if not is_main or resume_path is None:
            return
        resume_path.parent.mkdir(parents=True, exist_ok=True)
        tmp_p = resume_path.with_suffix(".tmp")
        torch.save(
            {
                "step": cur_step,
                "cfg": cfg.__dict__,
                "model_state_dict": {k: v.detach().cpu() for k, v in raw_model.state_dict().items()},
                "optim_state_dict": optim.state_dict(),
                "sched_state_dict": sched.state_dict(),
                "train_rng_state": train_ds.rng.bit_generator.state,
                "step_1_loss": step_1_loss,
                "step_last_loss": step_last_loss,
                "best_val_ppl": best_val_ppl,
                "raw_eta_grad_nz": raw_eta_grad_nz,
                "raw_alpha_grad_nz": raw_alpha_grad_nz,
            },
            tmp_p,
        )
        tmp_p.replace(resume_path)

    for step in range(start_step + 1, total_steps + 1):
        model.train()
        optim.zero_grad(set_to_none=True)
        if device.type == "cuda":
            torch.cuda.synchronize(device)
        t_step = time.perf_counter()
        loss_acc = 0.0

        for micro in range(args.grad_accum):
            x, y = train_ds.sample_batch(args.micro_batch, device)
            if is_dist and micro < args.grad_accum - 1:
                ctx = model.no_sync()
            else:
                ctx = torch.enable_grad()
            with ctx:
                with torch.autocast("cuda", dtype=torch.bfloat16, enabled=(device.type == "cuda")):
                    _, loss = model(x, y)
                    loss_scaled = loss / args.grad_accum
                loss_scaled.backward()
            loss_acc += float(loss.item()) / args.grad_accum

        # Inspect parameter gradients before step
        for name, p in raw_model.named_parameters():
            if p.grad is not None:
                if not torch.isfinite(p.grad).all():
                    grad_finite = False
                if "raw_eta" in name and p.grad.abs().sum().item() > 0:
                    raw_eta_grad_nz = True
                if "raw_alpha" in name and p.grad.abs().sum().item() > 0:
                    raw_alpha_grad_nz = True

        gnorm = torch.nn.utils.clip_grad_norm_(raw_model.parameters(), 1.0)
        if not torch.isfinite(gnorm):
            grad_finite = False
        optim.step()
        sched.step()
        if device.type == "cuda":
            torch.cuda.synchronize(device)
        dt = time.perf_counter() - t_step

        if step > start_step + warmup_measure:
            timed_tokens += tokens_per_step_per_gpu
            timed_secs += dt
        if step == 1:
            step_1_loss = loss_acc
        step_last_loss = loss_acc

        if is_main and (step == start_step + 1 or step % max(total_steps // 20, 1) == 0 or step == total_steps):
            tps = tokens_per_step_per_gpu / max(dt, 1e-6)
            print(
                f"[LM {args.tier} N={args.seq_len} {args.normalizer}] step {step}/{total_steps} | "
                f"loss={loss_acc:.4f} | gnorm={float(gnorm):.3f} | tok/s/gpu={tps:,.0f}",
                flush=True,
            )

        if is_main and args.eval_every > 0 and step % args.eval_every == 0 and step < total_steps:
            eval_toks_mid = min(args.val_tokens, 512_000)
            mid_ppl, _ = eval_ppl(raw_model, val_ds, max(1, args.micro_batch // 2), eval_toks_mid, device)
            if mid_ppl < best_val_ppl:
                best_val_ppl = mid_ppl
            print(f"[LM {args.tier} {args.normalizer}] step {step}/{total_steps} | mid_val_ppl={mid_ppl:.3f} (best={best_val_ppl:.3f})", flush=True)

        if is_main and args.save_every_steps > 0 and step % args.save_every_steps == 0 and step < total_steps:
            _save_resume_state(step)
            print(f"[LM CKPT] Saved resumable state at step {step}/{total_steps} -> {resume_path}", flush=True)

    peak_vram = get_peak_vram_gib(device)
    steady_tps = timed_tokens / max(timed_secs, 1e-6)

    val_ppl = None
    wt_ppl = None
    extrap_ppls: dict[str, float] = {}
    health: dict[str, float] = {}
    ckpt_path_str = ""
    if is_main:
        eval_toks = args.val_eval_tokens if args.val_eval_tokens > 0 else min(args.val_tokens, 512_000)
        val_ppl, health = eval_ppl(raw_model, val_ds, max(1, args.micro_batch // 2), eval_toks, device)
        if val_ppl < best_val_ppl:
            best_val_ppl = val_ppl
        if args.eval_end:
            wt_path = prepare_wikitext103_test(Path(args.data_dir))
            wt_ds = TokenShardDataset(wt_path, args.seq_len, seed=args.seed)
            wt_ppl, _ = eval_ppl(raw_model, wt_ds, max(1, args.micro_batch // 2), 500_000, device)
            for L_ex, bs_ex in [(1024, max(1, args.micro_batch // 4)), (2048, max(1, args.micro_batch // 8))]:
                ex_ds = TokenShardDataset(val_path, L_ex, seed=args.seed)
                ep, _ = eval_ppl(raw_model, ex_ds, bs_ex, 512_000, device)
                extrap_ppls[f"N{L_ex}"] = round(float(ep), 4)
        if args.save_ckpt:
            CKPT_DIR.mkdir(parents=True, exist_ok=True)
            tag = f"_{args.ckpt_tag}" if args.ckpt_tag else ""
            ckpt = CKPT_DIR / f"lm_{args.tier}_N{args.seq_len}_{args.normalizer}{tag}_seed{args.seed}.pt"
            compact_sd = {}
            for k, v in raw_model.state_dict().items():
                if "norm_op" in k:
                    compact_sd[k] = v.detach().float().cpu()
                else:
                    compact_sd[k] = v.detach().to(torch.bfloat16).cpu()
            tmp_ckpt = ckpt.with_suffix(".tmp")
            torch.save(
                {
                    "model_state_dict": compact_sd,
                    "cfg": cfg.__dict__,
                    "val_ppl": val_ppl,
                    "best_val_ppl": best_val_ppl,
                    "wikitext103_test_ppl": wt_ppl,
                    "extrap_ppls": extrap_ppls,
                    "tokens_per_sec": round(steady_tps, 1),
                    "peak_vram_gib": round(peak_vram, 4),
                    "total_tokens": total_steps * total_tokens_per_step,
                    "seed": args.seed,
                },
                tmp_ckpt,
            )
            tmp_ckpt.replace(ckpt)
            ckpt_path_str = str(ckpt.relative_to(REPO_ROOT))
        if resume_path is not None and resume_path.exists():
            resume_path.unlink()

    report = {
        "tier": args.tier,
        "n_params": n_params,
        "param_count_per_head": raw_model.param_count_per_head,
        "seq_len": args.seq_len,
        "normalizer": args.normalizer,
        "h": args.h,
        "init_beta": args.init_beta,
        "init_alpha": args.init_alpha,
        "init_tau": args.init_tau,
        "ckpt_tag": args.ckpt_tag,
        "seed": args.seed,
        "steps": total_steps,
        "micro_batch": args.micro_batch,
        "grad_accum": args.grad_accum,
        "grad_checkpoint": args.grad_checkpoint,
        "tokens_per_step_per_gpu": tokens_per_step_per_gpu,
        "total_tokens_per_step": total_tokens_per_step,
        "total_tokens": total_steps * total_tokens_per_step,
        "tokens_per_sec_per_gpu": round(steady_tps, 1),
        "peak_vram_gib": round(peak_vram, 4),
        "step_1_loss": round(float(step_1_loss or 0.0), 4),
        "step_last_loss": round(float(step_last_loss or 0.0), 4),
        "val_ppl": round(float(val_ppl or 0.0), 4),
        "best_val_ppl": round(float(best_val_ppl if math.isfinite(best_val_ppl) else (val_ppl or 0.0)), 4),
        "wikitext103_test_ppl": round(float(wt_ppl), 4) if wt_ppl is not None else None,
        "extrap_ppls": extrap_ppls,
        "grad_norm_finite": grad_finite,
        "raw_eta_grad_nonzero": raw_eta_grad_nz,
        "raw_alpha_grad_nonzero": raw_alpha_grad_nz,
        "health": health,
        "checkpoint_path": ckpt_path_str,
    }
    if is_dist:
        dist.destroy_process_group()
    return report


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--tier", type=str, default="124m", choices=["124m", "60m"])
    p.add_argument("--normalizer", type=str, default="softmax")
    p.add_argument("--seq_len", type=int, default=512)
    p.add_argument("--h", type=float, default=0.5)
    p.add_argument("--init_beta", type=float, default=None)
    p.add_argument("--init_alpha", type=float, default=None)
    p.add_argument("--init_tau", type=float, default=None)
    p.add_argument("--ckpt_tag", type=str, default="")
    p.add_argument("--val_eval_tokens", type=int, default=0)
    p.add_argument("--eval_every", type=int, default=0)
    p.add_argument("--save_every_steps", type=int, default=0)
    p.add_argument("--resume_state_path", type=str, default="")
    p.add_argument("--eval_end", action="store_true")
    p.add_argument("--save_meta_json", type=str, default="")
    p.add_argument("--micro_batch", type=int, default=8)
    p.add_argument("--grad_accum", type=int, default=4)
    p.add_argument("--grad_checkpoint", action="store_true")
    p.add_argument("--lr", type=float, default=6e-4)
    p.add_argument("--steps", type=int, default=5000)
    p.add_argument("--warmup_steps", type=int, default=200)
    p.add_argument("--pilot_steps", type=int, default=0)
    p.add_argument("--seed", type=int, default=2021)
    p.add_argument("--data_dir", type=str, default=str(DEFAULT_DATA_DIR))
    p.add_argument("--val_tokens", type=int, default=5_000_000)
    p.add_argument("--train_tokens", type=int, default=20_000_000)
    p.add_argument("--save_ckpt", action="store_true")
    p.add_argument("--append_pilot_json", type=str, default="")
    args = p.parse_args()

    report = run_train_or_pilot(args)
    if int(os.environ.get("LOCAL_RANK", "0")) == 0 and args.save_meta_json:
        meta_p = Path(args.save_meta_json)
        meta_p.parent.mkdir(parents=True, exist_ok=True)
        meta_p.write_text(json.dumps(report, indent=2))
        print(f"Saved run metadata -> {meta_p}")
    if int(os.environ.get("LOCAL_RANK", "0")) == 0 and args.append_pilot_json:
        out_p = Path(args.append_pilot_json)
        out_p.parent.mkdir(parents=True, exist_ok=True)
        existing = []
        if out_p.exists():
            data = json.loads(out_p.read_text())
            existing = data.get("runs", [])
        existing = [
            r
            for r in existing
            if not (
                r.get("tier") == report["tier"]
                and r.get("seq_len") == report["seq_len"]
                and r.get("normalizer") == report["normalizer"]
            )
        ]
        existing.append(report)
        out_p.write_text(json.dumps({"runs": existing}, indent=2))
        print(f"Updated pilot report -> {out_p}")


if __name__ == "__main__":
    main()
