"""Shared normalizer factory, QK-Norm/RMSNorm blocks, and Registry CSV/JSON writers for EXP-A1..A4."""
from __future__ import annotations

import csv
import json
import math
import random
from pathlib import Path
from typing import Callable

import numpy as np
import torch
import torch.nn as nn
from torch import Tensor

from shrinkmax import Shrinkmax
from shrinkmax.baselines import (
    ASEntmaxModule,
    ASSMaxModule,
    FixedContractionModule,
    HarmonicOWLModule,
    LearnableTsallis1DModule,
    Shrinkmax2DTempModule,
    SoftpickModule,
    cbas_norm,
    diffmax_norm,
    entmax_norm,
    softmax_norm,
    sparsemax_norm,
)

REPO_ROOT = Path(__file__).resolve().parents[2]
ALGORITHMIC_DIR = Path(__file__).resolve().parent
RESULTS_DIR = REPO_ROOT / "results" / "algorithmic"
CKPT_DIR = ALGORITHMIC_DIR / "checkpoints"
LOG_DIR = ALGORITHMIC_DIR / "logs"

GROUP_A_METHODS = [
    "softmax",
    "entmax15",
    "sparsemax",
    "diffmax",
    "assmax",
    "asentmax",
    "harmonic_owl",
    "sparse_owl",
    "tsallis1d_temp",
    "shrinkmax_heavy",
    "shrinkmax_exp",
    "shrinkmax_sparse",
    "shrinkmax_learnable",
]

EXP_A3_ABLATION_METHODS = ["tsallis1d", "shrinkmax_uncomp", "fixed_contraction"]
EXP_A4_EXTRA_METHODS = ["softpick", "cbas"]
SEEDS_DEFAULT = [2021, 2022, 2023]

CSV_FIELDNAMES = [
    "exp_id",
    "task",
    "subtask",
    "backbone",
    "normalizer",
    "param_count_per_head",
    "seed",
    "metric_name",
    "metric_value",
    "train_tokens_or_epochs",
    "tokens_per_sec",
    "peak_vram_gib",
    "checkpoint_path",
]


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


class StatelessNormModule(nn.Module):
    """Wraps a functional attention normalizer with uniform (scores, mask, is_causal) API."""

    def __init__(self, fn: Callable[..., Tensor], name: str) -> None:
        super().__init__()
        self.fn = fn
        self.name = name

    def forward(self, scores: Tensor, mask: Tensor | None = None, is_causal: bool = False) -> Tensor:
        return self.fn(scores, mask=mask, is_causal=is_causal)

    def extra_repr(self) -> str:
        return self.name


def build_normalizer(
    name: str,
    num_heads: int | None = None,
    h: float = 0.5,
    init_beta: float | None = None,
    init_alpha: float | None = None,
    init_tau: float | None = None,
) -> tuple[nn.Module, int]:
    """Return (normalizer_module, param_count_per_head)."""
    if name == "softmax":
        return StatelessNormModule(softmax_norm, "softmax"), 0
    if name == "entmax15":
        return StatelessNormModule(lambda s, mask=None, is_causal=False: entmax_norm(s, alpha=1.5, mask=mask, is_causal=is_causal), "entmax15"), 0
    if name == "sparsemax":
        return StatelessNormModule(sparsemax_norm, "sparsemax"), 0
    if name == "diffmax":
        return StatelessNormModule(lambda s, mask=None, is_causal=False: diffmax_norm(s, alpha=0.5, mask=mask, is_causal=is_causal), "diffmax(0.5)"), 0
    if name == "assmax":
        return ASSMaxModule(num_heads=num_heads), 3
    if name == "asentmax":
        return ASEntmaxModule(num_heads=num_heads, alpha=1.5), 3
    if name == "harmonic_owl":
        return HarmonicOWLModule(lam=1.0, alpha=1.0), 0
    if name == "sparse_owl":
        return HarmonicOWLModule(lam=1.0, alpha=2.0), 0
    if name == "tsallis1d_temp":
        a0 = 1.25 if init_alpha is None else float(init_alpha)
        t0 = 1.0 if init_tau is None else float(init_tau)
        return LearnableTsallis1DModule(num_heads=num_heads, alpha_init=a0, learnable_temp=True, tau_init=t0), 2
    if name == "tsallis1d":
        a0 = 1.25 if init_alpha is None else float(init_alpha)
        return LearnableTsallis1DModule(num_heads=num_heads, alpha_init=a0, learnable_temp=False), 1
    if name == "shrinkmax_heavy":
        return Shrinkmax(beta=0.75, alpha=0.5, h=h, learnable=False), 0
    if name == "shrinkmax_exp":
        return Shrinkmax(beta=0.5, alpha=1.0, h=h, learnable=False), 0
    if name == "shrinkmax_sparse":
        return Shrinkmax(beta=0.5, alpha=2.0, h=h, learnable=False), 0
    if name == "shrinkmax_fixed":
        b0 = 0.5 if init_beta is None else float(init_beta)
        a0 = 1.5 if init_alpha is None else float(init_alpha)
        return Shrinkmax(beta=b0, alpha=a0, h=h, learnable=False, compensated=True), 0
    if name == "shrinkmax_fixed_uncomp":
        b0 = 0.5 if init_beta is None else float(init_beta)
        a0 = 1.5 if init_alpha is None else float(init_alpha)
        return Shrinkmax(beta=b0, alpha=a0, h=h, learnable=False, compensated=False), 0
    if name == "shrinkmax_learnable":
        b0 = 0.5 if init_beta is None else float(init_beta)
        a0 = 1.25 if init_alpha is None else float(init_alpha)
        return Shrinkmax(beta=b0, alpha=a0, h=h, learnable=True, num_heads=num_heads, compensated=True), 2
    if name == "shrinkmax_2d_temp":
        b0 = 0.5 if init_beta is None else float(init_beta)
        a0 = 1.25 if init_alpha is None else float(init_alpha)
        t0 = 1.0 if init_tau is None else float(init_tau)
        return Shrinkmax2DTempModule(num_heads=num_heads, beta_init=b0, alpha_init=a0, tau_init=t0, h=h, compensated=True), 3
    if name == "shrinkmax_uncomp":
        b0 = 0.5 if init_beta is None else float(init_beta)
        a0 = 1.25 if init_alpha is None else float(init_alpha)
        return Shrinkmax(beta=b0, alpha=a0, h=h, learnable=True, num_heads=num_heads, compensated=False), 2
    if name == "fixed_contraction":
        a0 = 1.25 if init_alpha is None else float(init_alpha)
        return FixedContractionModule(num_heads=num_heads, alpha_init=a0, gamma_init=0.5, h=h, learnable_gamma=True), 2
    if name == "fixed_contraction_const":
        a0 = 1.25 if init_alpha is None else float(init_alpha)
        return FixedContractionModule(num_heads=num_heads, alpha_init=a0, gamma_init=0.5, h=h, learnable_gamma=False), 1
    if name == "softpick":
        return SoftpickModule(), 0
    if name == "cbas":
        return StatelessNormModule(lambda s, mask=None, is_causal=False: cbas_norm(s, beta=0.5, kappa=1.0, w=0.5, mask=mask, is_causal=is_causal), "cbas"), 0
    raise ValueError(f"Unknown normalizer: {name!r}")


class RMSNorm(nn.Module):
    """Root Mean Square Layer Normalization (supports QK-Norm per head and Pre-RMSNorm)."""

    def __init__(self, dim: int, eps: float = 1e-6, elementwise_affine: bool = True) -> None:
        super().__init__()
        self.eps = eps
        self.elementwise_affine = elementwise_affine
        if elementwise_affine:
            self.weight = nn.Parameter(torch.ones(dim))
        else:
            self.register_parameter("weight", None)

    def forward(self, x: Tensor) -> Tensor:
        x_f = x.float()
        normed = x_f * torch.rsqrt(x_f.pow(2).mean(dim=-1, keepdim=True) + self.eps)
        out = normed.to(dtype=x.dtype)
        if self.weight is not None:
            out = out * self.weight
        return out


def reset_peak_vram(device: torch.device) -> None:
    if device.type == "cuda" and torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats(device)


def get_peak_vram_gib(device: torch.device) -> float:
    if device.type == "cuda" and torch.cuda.is_available():
        return float(torch.cuda.max_memory_allocated(device) / (1024**3))
    return 0.0


def save_checkpoint(
    path: Path,
    model: nn.Module,
    meta: dict[str, object],
) -> str:
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save({"model_state_dict": model.state_dict(), "meta": meta}, path)
    return str(path.relative_to(REPO_ROOT))


def summarize_and_save(
    out_prefix: str,
    raw_rows: list[dict[str, object]],
    config_payload: dict[str, object],
) -> None:
    """Validate, aggregate mean/std across seeds, and save CSV, summary CSV, JSON, and config."""
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    for row in raw_rows:
        val = float(row["metric_value"])
        if not math.isfinite(val):
            raise ValueError(f"Non-finite metric detected in row: {row}")

    csv_path = RESULTS_DIR / f"{out_prefix}.csv"
    with csv_path.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=CSV_FIELDNAMES)
        writer.writeheader()
        writer.writerows(raw_rows)

    groups: dict[tuple[object, ...], list[float]] = {}
    for row in raw_rows:
        key = (
            row["exp_id"],
            row["task"],
            row["subtask"],
            row["backbone"],
            row["normalizer"],
            row["param_count_per_head"],
            row["metric_name"],
        )
        groups.setdefault(key, []).append(float(row["metric_value"]))

    summary_rows = []
    for key, vals in groups.items():
        arr = np.array(vals, dtype=np.float64)
        mean = float(arr.mean())
        std = float(arr.std(ddof=1)) if len(arr) > 1 else 0.0
        summary_rows.append(
            {
                "exp_id": key[0],
                "task": key[1],
                "subtask": key[2],
                "backbone": key[3],
                "normalizer": key[4],
                "param_count_per_head": key[5],
                "metric_name": key[6],
                "mean": mean,
                "std": std,
                "n_seeds": len(vals),
            }
        )

    summary_csv = RESULTS_DIR / f"{out_prefix}_summary.csv"
    with summary_csv.open("w", newline="") as f:
        writer = csv.DictWriter(
            f,
            fieldnames=[
                "exp_id",
                "task",
                "subtask",
                "backbone",
                "normalizer",
                "param_count_per_head",
                "metric_name",
                "mean",
                "std",
                "n_seeds",
            ],
        )
        writer.writeheader()
        writer.writerows(summary_rows)

    json_path = RESULTS_DIR / f"{out_prefix}.json"
    json_path.write_text(
        json.dumps(
            {
                "config": config_payload,
                "runs": raw_rows,
                "summary": summary_rows,
            },
            indent=2,
        )
    )
    cfg_path = RESULTS_DIR / f"{out_prefix}_config.json"
    cfg_path.write_text(json.dumps(config_payload, indent=2))
    print(f"Saved {len(raw_rows)} rows -> {csv_path}, {summary_csv}, {json_path}")
