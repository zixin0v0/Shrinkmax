# Table 4: Causal LM 51M (160M tok) & 124M (390M tok) Results with Corrected Unmasked Exact Sparsity & Attention Health

| WS | Tier | Method | Seeds | FineWeb Val PPL | WT-103 OOD PPL | Extrap N=1024 | Extrap N=2048 | Unmasked Sparsity (%) | Full-Mat Zero (%) | m_eff | Sink Pos-0 | 6-Task ZS Avg (%) |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| WS5 | 60m | assmax | 1 | 48.38 +/- 0.00 | 139.52 +/- 0.00 | 44.89 +/- 0.00 | 45.81 +/- 0.00 | 0.00 +/- 0.00 | 49.90 +/- 0.00 | 12.63 +/- 0.00 | 0.0145 +/- 0.0000 | - |
| WS5 | 60m | entmax15 | 1 | 48.86 +/- 0.00 | 146.68 +/- 0.00 | 45.02 +/- 0.00 | 44.45 +/- 0.00 | 93.78 +/- 0.00 | 96.88 +/- 0.00 | 5.94 +/- 0.00 | 0.0080 +/- 0.0000 | - |
| WS5 | 60m | shrinkmax_2d_val | 3 | 48.71 +/- 0.11 | 141.51 +/- 1.59 | 45.70 +/- 0.35 | 47.70 +/- 0.85 | 10.84 +/- 1.42 | 55.33 +/- 0.71 | 13.89 +/- 0.99 | 0.0137 +/- 0.0011 | - |
| WS5 | 60m | shrinkmax_fixed_val | 1 | 48.71 +/- 0.00 | 143.60 +/- 0.00 | 45.75 +/- 0.00 | 48.27 +/- 0.00 | 0.00 +/- 0.00 | 49.90 +/- 0.00 | 13.60 +/- 0.00 | 0.0152 +/- 0.0000 | - |
| WS5 | 60m | softmax | 1 | 48.53 +/- 0.00 | 144.99 +/- 0.00 | 45.56 +/- 0.00 | 47.79 +/- 0.00 | 0.00 +/- 0.00 | 49.90 +/- 0.00 | 13.52 +/- 0.00 | 0.0152 +/- 0.0000 | - |
| WS5 | 60m | tsallis1d_temp_val | 1 | 48.36 +/- 0.00 | 145.74 +/- 0.00 | 44.98 +/- 0.00 | 46.44 +/- 0.00 | 8.09 +/- 0.00 | 53.96 +/- 0.00 | 12.78 +/- 0.00 | 0.0142 +/- 0.0000 | - |
| WS6 | 124m | shrinkmax_2d_val | 1 | 35.12 +/- 0.00 | 102.16 +/- 0.00 | 32.91 +/- 0.00 | 33.98 +/- 0.00 | 8.25 +/- 0.00 | 54.03 +/- 0.00 | 15.18 +/- 0.00 | 0.0278 +/- 0.0000 | - |

> Unmasked Exact Sparsity excludes structural upper-triangle causal zeros (49.90% at N=512) via exact lower-triangle masking or exact formula (2*N*z_full - (N-1))/(N+1). Sub-stochastic operators (softpick) annotated explicitly.
