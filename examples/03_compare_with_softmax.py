"""Contrast Softmax, Sparsemax, alpha-Diffmax, and Shrinkmax on a noisy plateau + background."""
import torch
from shrinkmax import shrinkmax, tsallis_normalize


def main() -> None:
    # 8-point noisy plateau around score 4.0 plus 8 background scores around 0.0
    plateau = torch.linspace(4.0 - 0.05, 4.0 + 0.05, 8)
    background = torch.linspace(-0.2, 0.2, 8)
    scores = torch.cat([plateau, background])

    p_soft = torch.softmax(scores, dim=-1)
    p_diff = tsallis_normalize(scores, alpha=0.5)
    p_sparse = tsallis_normalize(scores, alpha=2.0)
    p_shrink_exp = shrinkmax(scores, beta=0.75, alpha=1.0, h=0.25)
    p_shrink_sparse = shrinkmax(scores, beta=0.75, alpha=2.0, h=0.25)

    for name, p in [
        ("Softmax", p_soft),
        ("a-Diffmax (a=0.5)", p_diff),
        ("Sparsemax (a=2.0)", p_sparse),
        ("Shrinkmax (b=0.75, a=1.0)", p_shrink_exp),
        ("Shrinkmax (b=0.75, a=2.0)", p_shrink_sparse),
    ]:
        top_p = p[:8]
        m_eff = 1.0 / (top_p / top_p.sum()).pow(2).sum().item()
        bg_mass = p[8:].sum().item()
        print(f"{name:28s} | m_eff/m = {m_eff / 8:.4f} | bg_mass = {bg_mass:.6f}")


if __name__ == "__main__":
    main()
