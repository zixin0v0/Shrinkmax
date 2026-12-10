# Causal LM 51M (160M tok) & 124M (390M tok) Training & Ablations (WS5/WS6/WS7)

| WS | Tier | Method | Seeds | FineWeb Val PPL | WikiText-103 PPL | Extrap N=1024 | Extrap N=2048 |
| --- | --- | --- | --- | --- | --- | --- | --- |
| WS5 | 60m | assmax | 1 | 48.38 +/- 0.00 | 139.52 +/- 0.00 | 44.89 +/- 0.00 | 45.81 +/- 0.00 |
| WS5 | 60m | entmax15 | 1 | 48.86 +/- 0.00 | 146.68 +/- 0.00 | 45.02 +/- 0.00 | 44.45 +/- 0.00 |
| WS5 | 60m | softmax | 1 | 48.53 +/- 0.00 | 144.99 +/- 0.00 | 45.56 +/- 0.00 | 47.79 +/- 0.00 |
