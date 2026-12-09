"""Streamed GPT-2 BPE uint16 memmap data utilities for FineWeb-Edu and WikiText-103."""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import tiktoken
import torch
from datasets import load_dataset
from torch import Tensor

DEFAULT_DATA_DIR = Path(__file__).resolve().parent / "data"


def prepare_fineweb_edu_memmap(
    out_dir: Path = DEFAULT_DATA_DIR,
    val_tokens: int = 5_000_000,
    train_tokens: int = 20_000_000,
    subset: str = "sample-10BT",
) -> tuple[Path, Path]:
    """Stream FineWeb-Edu sequentially into disjoint val.bin then train.bin (uint16)."""
    out_dir.mkdir(parents=True, exist_ok=True)
    val_path = out_dir / f"fineweb_val_{val_tokens // 1_000_000}M.bin"
    train_path = out_dir / f"fineweb_train_{train_tokens // 1_000_000}M.bin"
    if val_path.exists() and train_path.exists():
        if val_path.stat().st_size >= val_tokens * 2 and train_path.stat().st_size >= train_tokens * 2:
            return val_path, train_path

    enc = tiktoken.get_encoding("gpt2")
    eot = enc.eot_token  # 50256
    ds = load_dataset("HuggingFaceFW/fineweb-edu", name=subset, split="train", streaming=True)
    it = iter(ds)

    def _fill_file(path: Path, target_tokens: int) -> None:
        tmp = path.with_suffix(".tmp")
        buf: list[int] = []
        written = 0
        with tmp.open("wb") as f:
            while written < target_tokens:
                row = next(it)
                toks = enc.encode_ordinary(row["text"])
                toks.append(eot)
                buf.extend(toks)
                if len(buf) >= 262_144:
                    take = min(len(buf), target_tokens - written)
                    arr = np.asarray(buf[:take], dtype=np.uint16)
                    f.write(arr.tobytes())
                    written += take
                    buf = buf[take:]
            if written < target_tokens and buf:
                take = min(len(buf), target_tokens - written)
                arr = np.asarray(buf[:take], dtype=np.uint16)
                f.write(arr.tobytes())
                written += take
        tmp.replace(path)
        print(f"Materialized {written:,} tokens -> {path} ({path.stat().st_size / (1024**2):.1f} MiB)")

    print(f"Streaming FineWeb-Edu ({subset}): val={val_tokens:,}, train={train_tokens:,} tokens...")
    _fill_file(val_path, val_tokens)
    _fill_file(train_path, train_tokens)
    return val_path, train_path


def prepare_wikitext103_test(out_dir: Path = DEFAULT_DATA_DIR) -> Path:
    out_dir.mkdir(parents=True, exist_ok=True)
    wt_path = out_dir / "wikitext103_test.bin"
    if wt_path.exists() and wt_path.stat().st_size > 100_000:
        return wt_path
    enc = tiktoken.get_encoding("gpt2")
    eot = enc.eot_token
    ds = load_dataset("Salesforce/wikitext", "wikitext-103-raw-v1", split="test")
    toks: list[int] = []
    for row in ds:
        txt = row["text"]
        if txt.strip():
            toks.extend(enc.encode_ordinary(txt))
            toks.append(eot)
    arr = np.asarray(toks, dtype=np.uint16)
    wt_path.write_bytes(arr.tobytes())
    print(f"Materialized WikiText-103 test: {len(arr):,} tokens -> {wt_path}")
    return wt_path


class TokenShardDataset:
    """Zero-copy uint16 memmap batch sampler with deterministic step indexing."""

    def __init__(self, bin_path: Path, seq_len: int, seed: int = 2021) -> None:
        self.data = np.memmap(bin_path, dtype=np.uint16, mode="r")
        self.seq_len = seq_len
        self.n_tokens = len(self.data)
        self.rng = np.random.default_rng(seed)
        if self.n_tokens <= seq_len + 1:
            raise ValueError(f"Shard {bin_path} ({self.n_tokens} tokens) too small for seq_len={seq_len}")

    def sample_batch(self, batch_size: int, device: torch.device) -> tuple[Tensor, Tensor]:
        max_start = self.n_tokens - self.seq_len - 1
        starts = self.rng.integers(0, max_start, size=batch_size)
        offsets = np.arange(self.seq_len + 1)[None, :]
        chunk = self.data[starts[:, None] + offsets].astype(np.int64)
        t = torch.from_numpy(chunk)
        return t[:, :-1].to(device, non_blocking=True), t[:, 1:].to(device, non_blocking=True)

    def iter_eval_batches(self, batch_size: int, max_tokens: int, device: torch.device):
        stride = self.seq_len
        max_pos = min(self.n_tokens - 1, max_tokens)
        n_seqs = (max_pos - 1) // stride
        seqs = []
        for s_idx in range(n_seqs):
            st = s_idx * stride
            seqs.append(self.data[st : st + self.seq_len + 1].astype(np.int64))
            if len(seqs) == batch_size:
                t = torch.from_numpy(np.stack(seqs, axis=0))
                yield t[:, :-1].to(device), t[:, 1:].to(device)
                seqs = []
        if seqs:
            t = torch.from_numpy(np.stack(seqs, axis=0))
            yield t[:, :-1].to(device), t[:, 1:].to(device)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--val_tokens", type=int, default=5_000_000)
    ap.add_argument("--train_tokens", type=int, default=20_000_000)
    ap.add_argument("--with_wikitext", action="store_true")
    args = ap.parse_args()
    prepare_fineweb_edu_memmap(val_tokens=args.val_tokens, train_tokens=args.train_tokens)
    if args.with_wikitext:
        prepare_wikitext103_test()
