"""Using ShrinkmaxMultiheadAttention as a drop-in attention block."""
import torch
from shrinkmax import ShrinkmaxMultiheadAttention


def main() -> None:
    device = "cuda" if torch.cuda.is_available() else "cpu"
    attn = ShrinkmaxMultiheadAttention(
        embed_dim=128,
        num_heads=4,
        beta=0.5,
        alpha=2.0,
        h=0.5,
        learnable_norm=True,
        per_head_norm=True,
    ).to(device)

    x = torch.randn(4, 64, 128, device=device, requires_grad=True)
    out, scores, weights = attn(x, is_causal=True, return_scores=True)
    out.pow(2).mean().backward()
    print("out shape:", tuple(out.shape), "| weights shape:", tuple(weights.shape))
    print("grad norm wrt x:", x.grad.norm().item())


if __name__ == "__main__":
    main()
