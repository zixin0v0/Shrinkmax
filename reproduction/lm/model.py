"""LLaMA/GPT-2 style Causal LM supporting Shrinkmax and Group-L normalizers."""
from __future__ import annotations

import math
import sys
from dataclasses import dataclass
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch import Tensor
from torch.utils.checkpoint import checkpoint

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT / "reproduction" / "algorithmic"))
from common import RMSNorm, build_normalizer  # noqa: E402


@dataclass
class CausalLMConfig:
    tier: str = "124m"
    vocab_size: int = 50257
    n_layers: int = 12
    n_heads: int = 12
    d_model: int = 768
    d_ff: int = 2048
    max_seq_len: int = 4096
    rope_theta: float = 10000.0
    normalizer: str = "softmax"
    shrinkmax_h: float = 0.5
    init_beta: float | None = None
    init_alpha: float | None = None
    init_tau: float | None = None
    grad_checkpoint: bool = False

    @classmethod
    def from_tier(
        cls,
        tier: str,
        normalizer: str = "softmax",
        h: float = 0.5,
        grad_checkpoint: bool = False,
        init_beta: float | None = None,
        init_alpha: float | None = None,
        init_tau: float | None = None,
    ) -> "CausalLMConfig":
        if tier == "124m":
            return cls(
                tier="124m",
                n_layers=12,
                n_heads=12,
                d_model=768,
                d_ff=2048,
                normalizer=normalizer,
                shrinkmax_h=h,
                init_beta=init_beta,
                init_alpha=init_alpha,
                init_tau=init_tau,
                grad_checkpoint=grad_checkpoint,
            )
        if tier == "60m":
            return cls(
                tier="60m",
                n_layers=8,
                n_heads=8,
                d_model=512,
                d_ff=1376,
                normalizer=normalizer,
                shrinkmax_h=h,
                init_beta=init_beta,
                init_alpha=init_alpha,
                init_tau=init_tau,
                grad_checkpoint=grad_checkpoint,
            )
        raise ValueError(f"Unknown LM tier: {tier!r}")


def _precompute_rope(d_head: int, max_seq_len: int, theta: float, device: torch.device) -> tuple[Tensor, Tensor]:
    inv_freq = 1.0 / (theta ** (torch.arange(0, d_head, 2, device=device, dtype=torch.float32) / d_head))
    pos = torch.arange(max_seq_len, device=device, dtype=torch.float32)
    freqs = torch.outer(pos, inv_freq)
    emb = torch.cat([freqs, freqs], dim=-1)
    return emb.cos(), emb.sin()


def _apply_rope(x: Tensor, cos: Tensor, sin: Tensor) -> Tensor:
    # x: (B, H, L, D)
    L = x.shape[-2]
    c = cos[:L].unsqueeze(0).unsqueeze(0).to(dtype=x.dtype)
    s = sin[:L].unsqueeze(0).unsqueeze(0).to(dtype=x.dtype)
    x1, x2 = x.chunk(2, dim=-1)
    rot = torch.cat([-x2, x1], dim=-1)
    return x * c + rot * s


class CausalBlock(nn.Module):
    def __init__(self, cfg: CausalLMConfig) -> None:
        super().__init__()
        self.n_heads = cfg.n_heads
        self.d_model = cfg.d_model
        self.d_head = cfg.d_model // cfg.n_heads
        self.scale = self.d_head ** -0.5

        self.ln1 = RMSNorm(cfg.d_model)
        self.q_proj = nn.Linear(cfg.d_model, cfg.d_model, bias=False)
        self.k_proj = nn.Linear(cfg.d_model, cfg.d_model, bias=False)
        self.v_proj = nn.Linear(cfg.d_model, cfg.d_model, bias=False)
        self.out_proj = nn.Linear(cfg.d_model, cfg.d_model, bias=False)
        self.q_norm = RMSNorm(self.d_head)
        self.k_norm = RMSNorm(self.d_head)

        self.norm_op, self.param_count_per_head = build_normalizer(
            cfg.normalizer,
            num_heads=cfg.n_heads,
            h=cfg.shrinkmax_h,
            init_beta=cfg.init_beta,
            init_alpha=cfg.init_alpha,
            init_tau=cfg.init_tau,
        )
        self.is_softmax = cfg.normalizer == "softmax"

        self.ln2 = RMSNorm(cfg.d_model)
        self.w_gate = nn.Linear(cfg.d_model, cfg.d_ff, bias=False)
        self.w_up = nn.Linear(cfg.d_model, cfg.d_ff, bias=False)
        self.w_down = nn.Linear(cfg.d_ff, cfg.d_model, bias=False)

    def forward(self, x: Tensor, cos: Tensor, sin: Tensor, return_stats: bool = False) -> tuple[Tensor, dict[str, Tensor] | None]:
        B, L, _ = x.shape
        h = self.ln1(x)
        q = self.q_norm(self.q_proj(h).view(B, L, self.n_heads, self.d_head).transpose(1, 2))
        k = self.k_norm(self.k_proj(h).view(B, L, self.n_heads, self.d_head).transpose(1, 2))
        v = self.v_proj(h).view(B, L, self.n_heads, self.d_head).transpose(1, 2)

        q = _apply_rope(q, cos, sin)
        k = _apply_rope(k, cos, sin)

        scores = torch.matmul(q, k.transpose(-1, -2)) * self.scale
        # Normalize in FP32 for fair precision parity across all normalizers
        with torch.autocast(device_type=x.device.type, enabled=False):
            if self.is_softmax:
                causal_mask = torch.triu(
                    torch.ones((L, L), device=scores.device, dtype=torch.bool), diagonal=1
                )
                s_fp32 = scores.float().masked_fill(causal_mask, float("-inf"))
                attn = torch.softmax(s_fp32, dim=-1)
            else:
                attn = self.norm_op(scores.float(), is_causal=True)

        ctx = torch.matmul(attn.to(dtype=v.dtype), v).transpose(1, 2).contiguous().view(B, L, self.d_model)
        x = x + self.out_proj(ctx)

        h2 = self.ln2(x)
        x = x + self.w_down(F.silu(self.w_gate(h2)) * self.w_up(h2))

        if return_stats:
            tril_mask = torch.tril(torch.ones((L, L), device=attn.device, dtype=torch.bool))
            valid_denom = tril_mask.sum().clamp(min=1).to(dtype=torch.float32) * float(attn.shape[0] * attn.shape[1])
            row_sum = attn.sum(dim=-1)
            row_sq = attn.pow(2).sum(dim=-1)
            nonzero_rows = row_sum > 1e-12
            m_eff_norm_per_row = torch.where(
                nonzero_rows,
                row_sum.pow(2) / row_sq.clamp(min=1e-12),
                torch.zeros_like(row_sum),
            )
            m_eff_unnorm_per_row = torch.where(
                nonzero_rows,
                1.0 / row_sq.clamp(min=1e-12),
                torch.zeros_like(row_sum),
            )
            n_nz = nonzero_rows.float().sum().clamp(min=1.0)
            unmasked_zeros = ((attn == 0) & tril_mask).float().sum() / valid_denom
            unmasked_underflow = (((attn > 0) & (attn < 1e-7)) & tril_mask).float().sum() / valid_denom
            stats = {
                "sink_pos0": attn[:, :, 1:, 0].mean().detach(),
                "m_eff": (m_eff_norm_per_row.sum() / n_nz).detach(),
                "m_eff_unnorm": (m_eff_unnorm_per_row.sum() / n_nz).detach(),
                "attn_mass_mean": row_sum.mean().detach(),
                "all_zero_row_frac": (~nonzero_rows).float().mean().detach(),
                "zero_frac": (attn == 0).float().mean().detach(),
                "unmasked_zero_frac": unmasked_zeros.detach(),
                "unmasked_underflow_frac": unmasked_underflow.detach(),
            }
            return x, stats
        return x, None


class ShrinkmaxCausalLM(nn.Module):
    """Pre-RMSNorm + QK-Norm + RoPE + SwiGLU Causal Language Model."""

    def __init__(self, cfg: CausalLMConfig) -> None:
        super().__init__()
        self.cfg = cfg
        self.tok_emb = nn.Embedding(cfg.vocab_size, cfg.d_model)
        self.blocks = nn.ModuleList([CausalBlock(cfg) for _ in range(cfg.n_layers)])
        self.ln_f = RMSNorm(cfg.d_model)
        self.lm_head = nn.Linear(cfg.d_model, cfg.vocab_size, bias=False)
        self.lm_head.weight = self.tok_emb.weight  # tied embeddings
        self.param_count_per_head = self.blocks[0].param_count_per_head

        cos, sin = _precompute_rope(cfg.d_model // cfg.n_heads, cfg.max_seq_len, cfg.rope_theta, torch.device("cpu"))
        self.register_buffer("rope_cos", cos, persistent=False)
        self.register_buffer("rope_sin", sin, persistent=False)

        self.apply(self._init_weights)

    def _init_weights(self, mod: nn.Module) -> None:
        if isinstance(mod, (nn.Linear, nn.Embedding)):
            nn.init.normal_(mod.weight, mean=0.0, std=0.02)

    def forward(self, input_ids: Tensor, targets: Tensor | None = None, return_health: bool = False):
        B, L = input_ids.shape
        if L > self.rope_cos.shape[0]:
            cos, sin = _precompute_rope(
                self.cfg.d_model // self.cfg.n_heads, L, self.cfg.rope_theta, input_ids.device
            )
        else:
            cos, sin = self.rope_cos, self.rope_sin

        x = self.tok_emb(input_ids)
        health_acc = {
            "sink_pos0": 0.0,
            "m_eff": 0.0,
            "m_eff_unnorm": 0.0,
            "attn_mass_mean": 0.0,
            "all_zero_row_frac": 0.0,
            "zero_frac": 0.0,
            "unmasked_zero_frac": 0.0,
            "unmasked_underflow_frac": 0.0,
        }
        for blk in self.blocks:
            if self.cfg.grad_checkpoint and self.training:
                x, _ = checkpoint(blk, x, cos, sin, False, use_reentrant=False)
            else:
                x, st = blk(x, cos, sin, return_stats=return_health)
                if return_health and st is not None:
                    for k, v in st.items():
                        health_acc[k] += float(v.item()) / len(self.blocks)

        h_out = self.ln_f(x)
        logits = self.lm_head(h_out)
        loss = None
        if targets is not None:
            loss = F.cross_entropy(logits.view(-1, logits.shape[-1]), targets.view(-1))

        if return_health:
            h_flat = h_out.float().reshape(-1, h_out.shape[-1])
            mu = h_flat.mean(dim=-1, keepdim=True)
            diff = h_flat - mu
            var = diff.pow(2).mean(dim=-1).clamp(min=1e-12)
            kurt = (diff.pow(4).mean(dim=-1) / (var * var)).mean()
            health_acc["hidden_kurtosis"] = float(kurt.item())
            return logits, loss, health_acc
        return logits, loss
