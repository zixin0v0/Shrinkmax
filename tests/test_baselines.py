"""Verification tests for comparison baselines and differentiable modules."""
from __future__ import annotations

import pytest
import torch

from shrinkmax import Shrinkmax
from shrinkmax.baselines import (
    ASEntmaxModule,
    ASSMaxModule,
    FixedContractionModule,
    HarmonicOWLModule,
    LearnableTsallis1DModule,
    SoftpickModule,
    asentmax_norm,
    cbas_norm,
    dasw_norm,
    diffmax_norm,
    entmax_norm,
    harmonic_owl_norm,
    softmax_norm,
    softpick_norm,
    sparsemax_norm,
    uncompensated_shrinkmax,
)


def test_harmonic_owl_kkt_optimality() -> None:
    torch.manual_seed(0)
    s = torch.randn(3, 12, dtype=torch.float64)
    lam = 1.5
    inv_r = 1.0 / torch.arange(1, 13, dtype=torch.float64)
    w = lam * torch.flip(torch.cumsum(torch.flip(inv_r, [0]), 0), [0])

    for alpha in [1.0, 2.0]:
        p = harmonic_owl_norm(s, lam=lam, alpha=alpha)
        assert torch.all(p >= 0.0)
        assert torch.allclose(p.sum(dim=-1), torch.ones(3, dtype=torch.float64), atol=1e-12)

        def obj(prob: torch.Tensor) -> torch.Tensor:
            ps, _ = torch.sort(prob, dim=-1, descending=True)
            if alpha == 1.0:
                ent = torch.where(prob > 0, prob * torch.log(prob.clamp(min=1e-300)), torch.zeros_like(prob)).sum(-1)
            else:
                ent = 0.5 * (prob * prob).sum(-1)
            return (prob * s).sum(-1) - ent - (ps * w).sum(-1)

        base = obj(p)
        for _ in range(50):
            i, j = torch.randint(0, 12, (2,)).tolist()
            if i == j:
                continue
            eps = 1e-4
            p2 = p.clone()
            mask = p[:, j] > eps
            p2[mask, i] += eps
            p2[mask, j] -= eps
            assert torch.all(obj(p2) <= base + 1e-10)


def test_all_baselines_valid_simplex() -> None:
    torch.manual_seed(1)
    s = torch.randn(4, 16, dtype=torch.float64)
    for fn in [
        softmax_norm,
        lambda x: diffmax_norm(x, alpha=0.5),
        lambda x: entmax_norm(x, alpha=1.5),
        sparsemax_norm,
        asentmax_norm,
        lambda x: uncompensated_shrinkmax(x, beta=0.6, alpha=2.0),
        cbas_norm,
        dasw_norm,
    ]:
        p = fn(s)
        assert torch.all(p >= 0.0)
        assert torch.allclose(p.sum(dim=-1), torch.ones(4, dtype=torch.float64), atol=1e-11)

    sp = softpick_norm(s)
    assert torch.all(sp >= 0.0)
    assert torch.all(sp.sum(dim=-1) <= 1.0 + 1e-12)


@pytest.mark.parametrize("device", ["cpu"] + (["cuda"] if torch.cuda.is_available() else []))
@pytest.mark.parametrize("alpha", [1.0, 2.0])
def test_harmonic_owl_gradcheck(device: str, alpha: float) -> None:
    torch.manual_seed(42)
    mod = HarmonicOWLModule(lam=0.75, alpha=alpha).to(device)

    # Dense
    s = (torch.randn(2, 6, dtype=torch.float64, device=device) * 1.2).requires_grad_(True)
    assert torch.autograd.gradcheck(lambda x: mod(x), (s,), eps=1e-6, atol=1e-8, rtol=1e-6)

    # Masked
    mask = torch.tensor(
        [[True, True, False, True, True, False], [True, False, True, True, False, True]],
        device=device,
    )
    s_m = (torch.randn(2, 6, dtype=torch.float64, device=device) * 1.1).requires_grad_(True)
    assert torch.autograd.gradcheck(lambda x: mod(x, mask=mask), (s_m,), eps=1e-6, atol=1e-8, rtol=1e-6)

    # Causal
    s_c = (torch.randn(1, 2, 5, 5, dtype=torch.float64, device=device) * 1.1).requires_grad_(True)
    assert torch.autograd.gradcheck(lambda x: mod(x, is_causal=True), (s_c,), eps=1e-6, atol=1e-8, rtol=1e-6)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
def test_harmonic_owl_cuda_matches_cpu() -> None:
    torch.manual_seed(7)
    s_cpu = torch.randn(4, 15, dtype=torch.float32, requires_grad=True)
    s_cuda = s_cpu.detach().cuda().requires_grad_(True)
    mask_cpu = torch.rand(4, 15) > 0.2
    mask_cpu[:, 0] = True
    mask_cuda = mask_cpu.cuda()

    for alpha in (1.0, 2.0):
        out_cpu = harmonic_owl_norm(s_cpu, lam=0.8, alpha=alpha, mask=mask_cpu)
        out_cuda = harmonic_owl_norm(s_cuda, lam=0.8, alpha=alpha, mask=mask_cuda)
        assert torch.allclose(out_cpu, out_cuda.cpu(), atol=1e-6)

        w = torch.randn_like(out_cpu)
        g_cpu = torch.autograd.grad(out_cpu, s_cpu, w)[0]
        g_cuda = torch.autograd.grad(out_cuda, s_cuda, w.cuda())[0]
        assert torch.allclose(g_cpu, g_cuda.cpu(), atol=1e-5)


@pytest.mark.parametrize("device", ["cpu"] + (["cuda"] if torch.cuda.is_available() else []))
def test_fixed_contraction_gradcheck(device: str) -> None:
    torch.manual_seed(11)
    mod = FixedContractionModule(num_heads=2, alpha_init=1.5, gamma_init=0.45, h=0.8).to(device)
    s = (torch.randn(1, 2, 5, 5, dtype=torch.float64, device=device) * 1.1).requires_grad_(True)
    raw_g = mod.raw_gamma.detach().double().requires_grad_(True)
    raw_a = mod.raw_alpha.detach().double().requires_grad_(True)

    def fn(x, rg, ra):
        return torch.func.functional_call(
            mod,
            {"raw_gamma": rg, "raw_alpha": ra},
            args=(x,),
            kwargs={"is_causal": True},
        )

    assert torch.autograd.gradcheck(fn, (s, raw_g, raw_a), eps=1e-6, atol=1e-8, rtol=1e-6)


@pytest.mark.parametrize("cls,kwargs", [(ASSMaxModule, {}), (ASEntmaxModule, {"alpha": 1.5})])
def test_assmax_asentmax_gradcheck_and_causal_n1(cls, kwargs) -> None:
    torch.manual_seed(17)
    mod = cls(num_heads=2, delta_init=1.0, beta_init=0.25, gamma_init=0.9, **kwargs)
    s = (torch.randn(1, 2, 5, 5, dtype=torch.float64) * 0.9).requires_grad_(True)
    delta = mod.delta.detach().double().requires_grad_(True)
    beta = mod.beta.detach().double().requires_grad_(True)
    raw_g = mod.raw_gamma.detach().double().requires_grad_(True)

    def fn(x, d, b, rg):
        return torch.func.functional_call(
            mod,
            {"delta": d, "beta": b, "raw_gamma": rg},
            args=(x,),
            kwargs={"is_causal": True},
        )

    out = fn(s, delta, beta, raw_g)
    assert torch.isfinite(out).all()
    assert torch.allclose(out[:, :, 0, 0], torch.ones(1, 2, dtype=torch.float64))
    assert torch.autograd.gradcheck(fn, (s, delta, beta, raw_g), eps=1e-6, atol=1e-8, rtol=1e-6)


def test_learnable_tsallis1d_and_softpick_gradcheck() -> None:
    torch.manual_seed(23)
    ts_mod = LearnableTsallis1DModule(num_heads=2, alpha_init=1.4, learnable_temp=True, tau_init=1.2)
    s = (torch.randn(1, 2, 4, 4, dtype=torch.float64) * 0.8).requires_grad_(True)
    raw_a = ts_mod.raw_alpha.detach().double().requires_grad_(True)
    raw_t = ts_mod.raw_tau.detach().double().requires_grad_(True)

    def fn_ts(x, ra, rt):
        return torch.func.functional_call(
            ts_mod,
            {"raw_alpha": ra, "raw_tau": rt},
            args=(x,),
            kwargs={"is_causal": True},
        )

    assert torch.autograd.gradcheck(fn_ts, (s, raw_a, raw_t), eps=1e-6, atol=1e-8, rtol=1e-6)

    sp_mod = SoftpickModule()
    s_sp = (torch.randn(1, 2, 5, 5, dtype=torch.float64) * 1.5).requires_grad_(True)
    assert torch.autograd.gradcheck(lambda x: sp_mod(x, is_causal=True), (s_sp,), eps=1e-6, atol=1e-8, rtol=1e-6)

    # Stability under large positive and negative shifts
    for shift in (1e3, -1e3):
        out_shift = sp_mod(s_sp + shift, is_causal=True)
        assert torch.isfinite(out_shift).all()


def test_uncompensated_shrinkmax_init_and_cuda_amp() -> None:
    mod_uncomp = Shrinkmax(beta=0.5, alpha=0.5, h=0.5, learnable=True, num_heads=4, compensated=False)
    b_val, a_val = mod_uncomp.current_params()
    assert torch.allclose(b_val, torch.full_like(b_val, 0.5), atol=1e-5)
    assert torch.allclose(a_val, torch.full_like(a_val, 0.5), atol=1e-5)

    if not torch.cuda.is_available():
        return

    torch.manual_seed(99)
    modules = [
        HarmonicOWLModule(lam=0.5, alpha=1.0).cuda(),
        HarmonicOWLModule(lam=0.5, alpha=2.0).cuda(),
        ASSMaxModule(num_heads=4).cuda(),
        ASEntmaxModule(num_heads=4, alpha=1.5).cuda(),
        LearnableTsallis1DModule(num_heads=4, learnable_temp=True).cuda(),
        FixedContractionModule(num_heads=4, h=0.5).cuda(),
        SoftpickModule().cuda(),
        mod_uncomp.cuda(),
    ]
    for m in modules:
        x = torch.randn(2, 4, 32, 32, device="cuda", dtype=torch.float32, requires_grad=True)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            y = m(x, is_causal=True)
            loss = (y.float() ** 2).sum()
        loss.backward()
        assert torch.isfinite(y).all()
        assert x.grad is not None and torch.isfinite(x.grad).all()
        for pname, p in m.named_parameters():
            assert p.grad is not None and torch.isfinite(p.grad).all(), f"{m}.{pname} grad bad"
            assert p.grad.abs().sum().item() > 0.0, f"{m}.{pname} zero grad"
