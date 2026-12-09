"""EXP-N1: Continuous MLM uptraining & 100-step Pilot runner for ModernBERT-base."""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.distributed as dist
import torch.nn.functional as F
from datasets import load_dataset
from torch.nn.parallel import DistributedDataParallel as DDP
from transformers import AutoTokenizer

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT / "reproduction" / "algorithmic"))
sys.path.insert(0, str(REPO_ROOT / "reproduction" / "nlp"))

from common import get_peak_vram_gib, reset_peak_vram, set_seed  # noqa: E402
from patch_modernbert import (  # noqa: E402
    load_patched_modernbert,
    save_uptrained_modernbert,
    set_homotopy_progress,
    verify_eager_parity,
)

NLP_DATA_DIR = Path(__file__).resolve().parent / "data"
CKPT_DIR = Path(__file__).resolve().parent / "checkpoints"


def prepare_modernbert_shards(
    model_name: str = "answerdotai/ModernBERT-base",
    out_dir: Path = NLP_DATA_DIR,
    val_tokens: int = 2_000_000,
    train_tokens: int = 20_000_000,
) -> tuple[Path, Path]:
    """Stream FineWeb-Edu tokenized with ModernBERT tokenizer into uint32 memmap shards."""
    out_dir.mkdir(parents=True, exist_ok=True)
    val_path = out_dir / f"modernbert_val_{val_tokens // 1_000_000}M.bin"
    train_path = out_dir / f"modernbert_train_{train_tokens // 1_000_000}M.bin"
    if val_path.exists() and train_path.exists():
        if val_path.stat().st_size >= val_tokens * 4 and train_path.stat().st_size >= train_tokens * 4:
            return val_path, train_path

    tok = AutoTokenizer.from_pretrained(model_name)
    sep_id = tok.sep_token_id if tok.sep_token_id is not None else tok.eos_token_id
    ds = load_dataset("HuggingFaceFW/fineweb-edu", name="sample-10BT", split="train", streaming=True)
    it = iter(ds)

    def _fill(path: Path, target_tokens: int) -> None:
        tmp = path.with_suffix(".tmp")
        buf: list[int] = []
        written = 0
        with tmp.open("wb") as f:
            while written < target_tokens:
                row = next(it)
                ids = tok.encode(row["text"], add_special_tokens=False)
                ids.append(sep_id)
                buf.extend(ids)
                if len(buf) >= 262_144:
                    take = min(len(buf), target_tokens - written)
                    f.write(np.asarray(buf[:take], dtype=np.uint32).tobytes())
                    written += take
                    buf = buf[take:]
            if written < target_tokens and buf:
                take = min(len(buf), target_tokens - written)
                f.write(np.asarray(buf[:take], dtype=np.uint32).tobytes())
                written += take
        tmp.replace(path)
        print(f"Materialized {written:,} ModernBERT tokens -> {path} ({path.stat().st_size / (1024**2):.1f} MiB)")

    print(f"Streaming FineWeb-Edu for ModernBERT: val={val_tokens:,}, train={train_tokens:,} tokens...")
    _fill(val_path, val_tokens)
    _fill(train_path, train_tokens)
    return val_path, train_path


def mask_mlm_tokens(
    input_ids: torch.Tensor,
    mask_token_id: int,
    vocab_size: int,
    mlm_prob: float = 0.30,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Standard 30% BERT/ModernBERT dynamic masking (80% [MASK], 10% random, 10% keep)."""
    labels = input_ids.clone()
    prob = torch.full(labels.shape, mlm_prob, device=input_ids.device)
    masked = torch.bernoulli(prob).bool()
    labels[~masked] = -100

    rand_choice = torch.rand(labels.shape, device=input_ids.device)
    replace_mask = masked & (rand_choice < 0.8)
    masked_inputs = input_ids.clone()
    masked_inputs[replace_mask] = mask_token_id

    replace_rand = masked & (rand_choice >= 0.8) & (rand_choice < 0.9)
    random_words = torch.randint(0, vocab_size, labels.shape, dtype=torch.long, device=input_ids.device)
    masked_inputs[replace_rand] = random_words[replace_rand]
    return masked_inputs, labels


class MLMShardSampler:
    def __init__(self, path: Path, seq_len: int, seed: int = 2021) -> None:
        self.data = np.memmap(path, dtype=np.uint32, mode="r")
        self.seq_len = seq_len
        self.n_tokens = len(self.data)
        self.rng = np.random.default_rng(seed)

    def sample(self, batch_size: int, device: torch.device) -> torch.Tensor:
        max_start = self.n_tokens - self.seq_len - 1
        starts = self.rng.integers(0, max_start, size=batch_size)
        offsets = np.arange(self.seq_len)[None, :]
        arr = self.data[starts[:, None] + offsets].astype(np.int64)
        return torch.from_numpy(arr).to(device, non_blocking=True)


def run_uptrain(args: argparse.Namespace) -> dict[str, object]:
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

    val_path, train_path = prepare_modernbert_shards(
        model_name=args.model_name,
        out_dir=Path(args.data_dir),
        val_tokens=args.val_tokens,
        train_tokens=args.train_tokens,
    )
    val_sampler = MLMShardSampler(val_path, args.seq_len, seed=args.seed + 999)
    train_sampler = MLMShardSampler(train_path, args.seq_len, seed=args.seed + local_rank)

    tok = AutoTokenizer.from_pretrained(args.model_name)
    mask_id = tok.mask_token_id
    vocab_size = len(tok)

    raw_model, pcnt = load_patched_modernbert(args.model_name, normalizer=args.normalizer, h=args.h)
    raw_model = raw_model.to(device)
    model = DDP(raw_model, device_ids=[local_rank]) if is_dist else raw_model

    # Slightly higher LR for 2D normalizer params vs pretrained transformer weights if needed,
    # keeping uniform optimizer config across all methods
    optim = torch.optim.AdamW(raw_model.parameters(), lr=args.lr, betas=(0.9, 0.98), weight_decay=0.01)

    total_steps = args.pilot_steps if args.pilot_steps > 0 else args.steps
    warmup = min(args.warmup_steps, max(total_steps // 10, 1))

    def lr_fn(step: int) -> float:
        if step < warmup:
            return float(step + 1) / float(max(warmup, 1))
        prog = float(step - warmup) / float(max(total_steps - warmup, 1))
        return max(0.1, 1.0 - 0.9 * prog)

    sched = torch.optim.lr_scheduler.LambdaLR(optim, lr_fn)

    reset_peak_vram(device)
    tokens_per_step_per_gpu = args.micro_batch * args.grad_accum * args.seq_len
    warmup_measure = min(10, total_steps // 5)
    timed_tokens = 0
    timed_secs = 0.0
    step_1_loss = None
    step_last_loss = None
    grad_finite = True
    raw_eta_grad_nz = False
    raw_alpha_grad_nz = False

    for step in range(1, total_steps + 1):
        model.train()
        set_homotopy_progress(raw_model, float(step - 1) / float(max(total_steps - 1, 1)))
        optim.zero_grad(set_to_none=True)
        if device.type == "cuda":
            torch.cuda.synchronize(device)
        t_s = time.perf_counter()
        loss_acc = 0.0

        for micro in range(args.grad_accum):
            ids = train_sampler.sample(args.micro_batch, device)
            masked_ids, labels = mask_mlm_tokens(ids, mask_id, vocab_size, mlm_prob=0.30)
            attn_mask = torch.ones_like(masked_ids)
            ctx = model.no_sync() if (is_dist and micro < args.grad_accum - 1) else torch.enable_grad()
            with ctx:
                with torch.autocast("cuda", dtype=torch.bfloat16, enabled=(device.type == "cuda")):
                    out = model(input_ids=masked_ids, attention_mask=attn_mask, labels=labels)
                    loss_scaled = out.loss / args.grad_accum
                loss_scaled.backward()
            loss_acc += float(out.loss.item()) / args.grad_accum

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
        dt = time.perf_counter() - t_s

        if step > warmup_measure:
            timed_tokens += tokens_per_step_per_gpu
            timed_secs += dt
        if step == 1:
            step_1_loss = loss_acc
        step_last_loss = loss_acc

        if is_main and (step == 1 or step % max(total_steps // 10, 1) == 0 or step == total_steps):
            tps = tokens_per_step_per_gpu / max(dt, 1e-6)
            print(
                f"[ModernBERT N={args.seq_len} {args.normalizer}] step {step}/{total_steps} | "
                f"loss={loss_acc:.4f} | gnorm={float(gnorm):.3f} | tok/s/gpu={tps:,.0f}",
                flush=True,
            )

    peak_vram = get_peak_vram_gib(device)
    steady_tps = timed_tokens / max(timed_secs, 1e-6)

    val_loss = None
    if is_main and args.val_eval_batches > 0:
        raw_model.eval()
        val_rng_state = torch.random.get_rng_state()
        torch.manual_seed(args.seed + 12345)
        v_acc = 0.0
        with torch.no_grad():
            for _ in range(args.val_eval_batches):
                ids = val_sampler.sample(args.micro_batch, device)
                masked_ids, labels = mask_mlm_tokens(ids, mask_id, vocab_size, mlm_prob=0.30)
                attn_mask = torch.ones_like(masked_ids)
                with torch.autocast("cuda", dtype=torch.bfloat16, enabled=(device.type == "cuda")):
                    out = raw_model(input_ids=masked_ids, attention_mask=attn_mask, labels=labels)
                v_acc += float(out.loss.item())
        torch.random.set_rng_state(val_rng_state)
        val_loss = round(v_acc / args.val_eval_batches, 4)

    ckpt_rel = ""
    if is_main and args.save_ckpt:
        CKPT_DIR.mkdir(parents=True, exist_ok=True)
        out_dir = CKPT_DIR / f"modernbert_{args.normalizer}_seed{args.seed}"
        ckpt_meta = {
            "model_name": args.model_name,
            "normalizer": args.normalizer,
            "h": args.h,
            "param_count_per_head": pcnt,
            "seq_len": args.seq_len,
            "steps": total_steps,
            "total_tokens": total_steps * tokens_per_step_per_gpu * world_size,
            "tokens_per_sec": round(steady_tps, 1),
            "peak_vram_gib": round(peak_vram, 4),
            "val_mlm_loss": val_loss,
            "seed": args.seed,
        }
        save_uptrained_modernbert(raw_model, tok, out_dir, ckpt_meta)
        ckpt_rel = str(out_dir.relative_to(REPO_ROOT))

    report = {
        "model_name": args.model_name,
        "seq_len": args.seq_len,
        "normalizer": args.normalizer,
        "param_count_per_head": pcnt,
        "seed": args.seed,
        "steps": total_steps,
        "micro_batch": args.micro_batch,
        "grad_accum": args.grad_accum,
        "tokens_per_step_per_gpu": tokens_per_step_per_gpu,
        "total_tokens_per_step": tokens_per_step_per_gpu * world_size,
        "total_tokens": total_steps * tokens_per_step_per_gpu * world_size,
        "tokens_per_sec_per_gpu": round(steady_tps, 1),
        "peak_vram_gib": round(peak_vram, 4),
        "step_1_loss": round(float(step_1_loss or 0.0), 4),
        "step_last_loss": round(float(step_last_loss or 0.0), 4),
        "val_mlm_loss": val_loss,
        "grad_norm_finite": grad_finite,
        "raw_eta_grad_nonzero": raw_eta_grad_nz,
        "raw_alpha_grad_nonzero": raw_alpha_grad_nz,
        "checkpoint_path": ckpt_rel,
    }
    if is_dist:
        dist.destroy_process_group()
    return report


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--model_name", type=str, default="answerdotai/ModernBERT-base")
    p.add_argument("--normalizer", type=str, default="softmax")
    p.add_argument("--seq_len", type=int, default=512)
    p.add_argument("--h", type=float, default=0.5)
    p.add_argument("--micro_batch", type=int, default=4)
    p.add_argument("--grad_accum", type=int, default=4)
    p.add_argument("--lr", type=float, default=5e-5)
    p.add_argument("--steps", type=int, default=2000)
    p.add_argument("--warmup_steps", type=int, default=100)
    p.add_argument("--pilot_steps", type=int, default=0)
    p.add_argument("--seed", type=int, default=2021)
    p.add_argument("--data_dir", type=str, default=str(NLP_DATA_DIR))
    p.add_argument("--val_tokens", type=int, default=2_000_000)
    p.add_argument("--train_tokens", type=int, default=20_000_000)
    p.add_argument("--val_eval_batches", type=int, default=0)
    p.add_argument("--save_ckpt", action="store_true")
    p.add_argument("--check_parity", action="store_true")
    p.add_argument("--append_pilot_json", type=str, default="")
    p.add_argument("--save_meta_json", type=str, default="")
    args = p.parse_args()

    parity = None
    if args.check_parity and int(os.environ.get("LOCAL_RANK", "0")) == 0:
        parity = verify_eager_parity(args.model_name)
        print("ModernBERT eager parity check:", parity, flush=True)
        assert parity["softmax_max_diff"] < 1e-4, parity
        assert parity["shrinkmax_0_1_max_diff"] < 1e-4, parity

    report = run_uptrain(args)
    if parity is not None:
        report["parity"] = parity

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
            if not (r.get("seq_len") == report["seq_len"] and r.get("normalizer") == report["normalizer"])
        ]
        existing.append(report)
        out_p.write_text(json.dumps({"runs": existing}, indent=2))
        print(f"Updated NLP pilot report -> {out_p}")


if __name__ == "__main__":
    main()
