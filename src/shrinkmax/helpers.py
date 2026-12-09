"""Parameterization maps for Shrinkmax (and inherited Tsallis beta->alpha maps)."""
from __future__ import annotations

import math

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch import Tensor


class AdmissibleShrinkmaxMap(nn.Module):
    """
    Reparameterizes unconstrained trainable parameters (raw_eta, raw_alpha) into
    the admissible Shrinkmax parameter half-plane:
        alpha = alpha_min + softplus(raw_alpha) > 0
        eta   = softplus(raw_eta) >= 0
        beta  = eta + 1 - alpha
    guaranteeing eta = beta + alpha - 1 >= 0 throughout optimization.
    """

    def __init__(self, alpha_min: float = 1e-3, eta_min: float = 0.0) -> None:
        super().__init__()
        if alpha_min <= 0.0:
            raise ValueError(f"alpha_min must be > 0, got {alpha_min!r}")
        if eta_min < 0.0:
            raise ValueError(f"eta_min must be >= 0, got {eta_min!r}")
        self.alpha_min = float(alpha_min)
        self.eta_min = float(eta_min)

    def forward(self, raw_eta: Tensor, raw_alpha: Tensor) -> tuple[Tensor, Tensor]:
        """Return admissible (beta, alpha)."""
        alpha = self.alpha_min + F.softplus(raw_alpha)
        eta = self.eta_min + F.softplus(raw_eta)
        beta = eta + 1.0 - alpha
        return beta, alpha

    def inverse(self, beta: float | Tensor, alpha: float | Tensor) -> tuple[Tensor, Tensor]:
        """Invert admissible (beta, alpha) to unconstrained (raw_eta, raw_alpha) for initialization."""
        b_t = torch.as_tensor(beta, dtype=torch.float32)
        a_t = torch.as_tensor(alpha, dtype=torch.float32)
        eta_t = b_t + a_t - 1.0
        a_pos = (a_t - self.alpha_min).clamp(min=1e-6)
        e_pos = (eta_t - self.eta_min).clamp(min=1e-6)
        # inv_softplus(y) = log(expm1(y)) for small y, y for large y
        raw_alpha = torch.where(a_pos > 20.0, a_pos, torch.log(torch.expm1(a_pos)))
        raw_eta = torch.where(e_pos > 20.0, e_pos, torch.log(torch.expm1(e_pos)))
        return raw_eta, raw_alpha


class HillMap(nn.Module):
    """Hill map: g(beta) = 1 - c * beta / (beta + beta0) for classical 0 < alpha < 1."""

    def __init__(self, c: float = 0.3, beta0: float = 0.5):
        super().__init__()
        if not (0 < c < 1):
            raise ValueError(f"HillMap requires 0 < c < 1, got c={c!r}")
        if beta0 <= 0:
            raise ValueError(f"HillMap requires beta0 > 0, got beta0={beta0!r}")
        self.c = c
        self.beta0 = beta0

    def forward(self, beta: Tensor) -> Tensor:
        return 1.0 - self.c * beta / (beta + self.beta0)

    def inverse(self, alpha: Tensor) -> Tensor:
        one_minus_a = 1.0 - alpha
        eps = 1e-8
        return self.beta0 * one_minus_a / (self.c - one_minus_a + eps)


class TanhMap(nn.Module):
    """Hyperbolic tangent map: g(beta) = 1 - c * tanh(beta / beta0)."""

    def __init__(self, c: float = 0.3, beta0: float = 0.5):
        super().__init__()
        if not (0 < c < 1):
            raise ValueError(f"TanhMap requires 0 < c < 1, got c={c!r}")
        if beta0 <= 0:
            raise ValueError(f"TanhMap requires beta0 > 0, got beta0={beta0!r}")
        self.c = c
        self.beta0 = beta0

    def forward(self, beta: Tensor) -> Tensor:
        return 1.0 - self.c * torch.tanh(beta / self.beta0)

    def inverse(self, alpha: Tensor) -> Tensor:
        one_minus_a = 1.0 - alpha
        eps = 1e-8
        ratio = (one_minus_a / (self.c + eps)).clamp(max=1.0 - eps)
        return self.beta0 * torch.atanh(ratio)


class ExpMap(nn.Module):
    """Exponential saturation map: g(beta) = 1 - c * (1 - exp(-beta / beta0))."""

    def __init__(self, c: float = 0.3, beta0: float = 0.5):
        super().__init__()
        if not (0 < c < 1):
            raise ValueError(f"ExpMap requires 0 < c < 1, got c={c!r}")
        if beta0 <= 0:
            raise ValueError(f"ExpMap requires beta0 > 0, got beta0={beta0!r}")
        self.c = c
        self.beta0 = beta0

    def forward(self, beta: Tensor) -> Tensor:
        return 1.0 - self.c * (1.0 - torch.exp(-beta / self.beta0))

    def inverse(self, alpha: Tensor) -> Tensor:
        one_minus_a = 1.0 - alpha
        eps = 1e-8
        ratio = (1.0 - one_minus_a / (self.c + eps)).clamp(min=eps)
        return -self.beta0 * torch.log(ratio)


__all__ = ["AdmissibleShrinkmaxMap", "HillMap", "TanhMap", "ExpMap"]
