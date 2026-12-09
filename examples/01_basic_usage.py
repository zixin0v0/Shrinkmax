"""Basic functional and module usage of Shrinkmax."""
import torch
from shrinkmax import Shrinkmax, shrinkmax, tsallis_normalize


def main() -> None:
    device = "cuda" if torch.cuda.is_available() else "cpu"
    scores = torch.randn(2, 8, 64, 64, device=device)

    # 1. Functional API: drop-in replacement for softmax
    weights_sparse = shrinkmax(scores, beta=0.5, alpha=2.0, h=1.0, dim=-1)
    weights_heavy = shrinkmax(scores, beta=0.5, alpha=0.75, h=1.0, dim=-1)
    weights_exp = shrinkmax(scores, beta=0.5, alpha=1.0, h=1.0, dim=-1, is_causal=True)

    print("Sparse tail (alpha=2.0) sparsity:", (weights_sparse == 0).float().mean().item())
    print("Heavy tail (alpha=0.75) row sum:", weights_heavy.sum(dim=-1).mean().item())
    print("Causal exp tail row sum:", weights_exp.sum(dim=-1).mean().item())

    # 2. Module API
    layer = Shrinkmax(beta=0.5, alpha=2.0, h=1.0, dim=-1).to(device)
    weights_mod = layer(scores)
    print("Module max diff vs functional:", (weights_mod - weights_sparse).abs().max().item())

    # 3. Classical Tsallis limit (eta = beta + alpha - 1 = 0)
    tsallis_p = tsallis_normalize(scores, alpha=1.5, dim=-1)
    shrink_limit_p = shrinkmax(scores, beta=-0.5, alpha=1.5, dim=-1)
    print("Reduction diff at beta = 1 - alpha:", (tsallis_p - shrink_limit_p).abs().max().item())


if __name__ == "__main__":
    main()
