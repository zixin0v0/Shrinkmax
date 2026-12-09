"""Training learnable (beta, alpha) per attention head under the admissible constraint."""
import torch
from shrinkmax import AdmissibleShrinkmaxMap, Shrinkmax


def main() -> None:
    device = "cuda" if torch.cuda.is_available() else "cpu"
    num_heads = 4
    layer = Shrinkmax(beta=0.5, alpha=1.5, h=0.25, learnable=True, num_heads=num_heads).to(device)
    opt = torch.optim.Adam(layer.parameters(), lr=5e-2)

    scores = torch.randn(8, num_heads, 32, 32, device=device)
    target = torch.softmax(scores * 0.5, dim=-1)

    for step in range(5):
        opt.zero_grad()
        out = layer(scores)
        loss = (out - target).pow(2).sum()
        loss.backward()
        opt.step()

    beta, alpha = layer.current_params()
    eta = beta + alpha - 1.0
    print("alpha:", alpha.detach().flatten().tolist())
    print("beta :", beta.detach().flatten().tolist())
    print("eta >= 0:", bool(torch.all(eta >= 0.0)))


if __name__ == "__main__":
    main()
