"""nn.Module wrappers and drop-in MultiheadAttention for Shrinkmax."""
from __future__ import annotations

from typing import Literal

import torch
import torch.nn as nn
from torch import Tensor

from ._ops import shrinkmax
from .helpers import AdmissibleShrinkmaxMap


class Shrinkmax(nn.Module):
    """
    Drop-in nn.Module replacement for softmax with Shrinkmax.

    Supports fixed (beta, alpha) or learnable admissible parameters (globally or per-head)
    via AdmissibleShrinkmaxMap guaranteeing alpha > 0 and eta = beta + alpha - 1 >= 0.
    """

    def __init__(
        self,
        beta: float = 0.5,
        alpha: float = 2.0,
        h: float = 1.0,
        dim: int = -1,
        learnable: bool = False,
        num_heads: int | None = None,
        method: Literal["auto", "triton", "scan", "reference"] = "auto",
        n_iter: int | None = None,
        ensure_sum_one: bool = True,
        compensated: bool = True,
    ) -> None:
        super().__init__()
        if alpha <= 0.0:
            raise ValueError(f"alpha must be > 0, got {alpha!r}")
        if h <= 0.0:
            raise ValueError(f"h must be > 0, got {h!r}")
        eta_init = (beta + alpha - 1.0) if compensated else beta
        if eta_init < 0.0:
            raise ValueError(f"Admissible initialization requires eta >= 0, got {eta_init!r}")

        self.h = float(h)
        self.dim = int(dim)
        self.learnable = bool(learnable)
        self.num_heads = num_heads
        self.method = method
        self.n_iter = n_iter
        self.ensure_sum_one = ensure_sum_one
        self.compensated = compensated

        if learnable:
            self.param_map = AdmissibleShrinkmaxMap()
            init_b = beta if compensated else (beta - alpha + 1.0)
            raw_eta, raw_alpha = self.param_map.inverse(init_b, alpha)
            shape = (1, num_heads, 1, 1) if num_heads is not None else ()
            self.raw_eta = nn.Parameter(raw_eta.expand(shape).clone())
            self.raw_alpha = nn.Parameter(raw_alpha.expand(shape).clone())
        else:
            self._fixed_beta = float(beta)
            self._fixed_alpha = float(alpha)

    def current_params(self) -> tuple[float | Tensor, float | Tensor]:
        if not self.learnable:
            return self._fixed_beta, self._fixed_alpha
        beta_t, alpha_t = self.param_map(self.raw_eta, self.raw_alpha)
        if not self.compensated:
            # Recover beta = eta when uncompensated ablation is requested
            beta_t = beta_t + alpha_t - 1.0
        return beta_t, alpha_t

    def forward(
        self,
        scores: Tensor,
        mask: Tensor | None = None,
        is_causal: bool = False,
    ) -> Tensor:
        beta_val, alpha_val = self.current_params()
        return shrinkmax(
            scores,
            beta=beta_val,
            alpha=alpha_val,
            h=self.h,
            dim=self.dim,
            mask=mask,
            is_causal=is_causal,
            method=self.method,
            n_iter=self.n_iter,
            ensure_sum_one=self.ensure_sum_one,
            compensated=self.compensated,
        )

    def extra_repr(self) -> str:
        if self.learnable:
            return f"h={self.h}, dim={self.dim}, learnable=True, num_heads={self.num_heads}"
        return f"beta={self._fixed_beta}, alpha={self._fixed_alpha}, h={self.h}, dim={self.dim}"


ShrinkmaxModule = Shrinkmax


class ShrinkmaxMultiheadAttention(nn.Module):
    """Clean self/cross-attention layer supporting Shrinkmax or any baseline normalizer."""

    def __init__(
        self,
        embed_dim: int,
        num_heads: int,
        dropout: float = 0.0,
        bias: bool = True,
        beta: float = 0.5,
        alpha: float = 2.0,
        h: float = 1.0,
        learnable_norm: bool = False,
        per_head_norm: bool = False,
    ) -> None:
        super().__init__()
        if embed_dim % num_heads != 0:
            raise ValueError(f"embed_dim ({embed_dim}) must be divisible by num_heads ({num_heads})")
        self.embed_dim = embed_dim
        self.num_heads = num_heads
        self.head_dim = embed_dim // num_heads
        self.scale = self.head_dim**-0.5

        self.q_proj = nn.Linear(embed_dim, embed_dim, bias=bias)
        self.k_proj = nn.Linear(embed_dim, embed_dim, bias=bias)
        self.v_proj = nn.Linear(embed_dim, embed_dim, bias=bias)
        self.out_proj = nn.Linear(embed_dim, embed_dim, bias=bias)
        self.dropout = nn.Dropout(dropout)
        self.norm = Shrinkmax(
            beta=beta,
            alpha=alpha,
            h=h,
            dim=-1,
            learnable=learnable_norm,
            num_heads=num_heads if (learnable_norm and per_head_norm) else None,
        )

    def forward(
        self,
        query: Tensor,
        key: Tensor | None = None,
        value: Tensor | None = None,
        mask: Tensor | None = None,
        is_causal: bool = False,
        return_scores: bool = False,
    ) -> Tensor | tuple[Tensor, Tensor, Tensor]:
        if key is None:
            key = query
        if value is None:
            value = key
        B, L_q, D = query.shape
        L_k = key.shape[1]

        q = self.q_proj(query).view(B, L_q, self.num_heads, self.head_dim).transpose(1, 2)
        k = self.k_proj(key).view(B, L_k, self.num_heads, self.head_dim).transpose(1, 2)
        v = self.v_proj(value).view(B, L_k, self.num_heads, self.head_dim).transpose(1, 2)

        scores = torch.matmul(q, k.transpose(-1, -2)) * self.scale
        attn = self.norm(scores, mask=mask, is_causal=is_causal)
        attn_drop = self.dropout(attn) if self.training and self.dropout.p > 0 else attn
        out = torch.matmul(attn_drop, v).transpose(1, 2).contiguous().view(B, L_q, D)
        out = self.out_proj(out)
        if return_scores:
            return out, scores, attn
        return out


__all__ = ["Shrinkmax", "ShrinkmaxModule", "ShrinkmaxMultiheadAttention"]
