# Examples

Self-contained scripts demonstrating Shrinkmax APIs. Run any script with `python examples/XX_name.py` after `pip install -e .`.

| File | Topic |
|---|---|
| [`01_basic_usage.py`](01_basic_usage.py) | Functional `shrinkmax(...)`, `Shrinkmax` module, and classical Tsallis reduction at `beta = 1 - alpha` |
| [`02_learnable_params.py`](02_learnable_params.py) | Training per-head learnable `(beta, alpha)` under the admissible constraint `eta = beta + alpha - 1 >= 0` |
| [`03_compare_with_softmax.py`](03_compare_with_softmax.py) | Side-by-side comparison of Softmax, `alpha`-Diffmax, Sparsemax, and Shrinkmax on a noisy plateau + background |
| [`04_using_in_attention.py`](04_using_in_attention.py) | Drop-in causal self-attention using `ShrinkmaxMultiheadAttention` |
