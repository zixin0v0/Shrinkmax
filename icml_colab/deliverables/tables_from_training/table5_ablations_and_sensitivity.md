# Table 5: Orthogonal Mechanism Ablations (A1-A4) & Protocol-Unified WS8 Bandwidth/Initialization Sensitivity

| Section | Domain/Task | Variant | Seeds | Primary Metric | Secondary Metric |
| --- | --- | --- | --- | --- | --- |
| WS8_Unified_Bandwidth_init(0.5,1.5) | Counting-12k | h=0.05 | 3 | L512 Acc=70.41 +/- 12.32% | MAE=0.432 +/- 0.284 |
| WS8_Unified_Bandwidth_init(0.5,1.5) | Counting-12k | h=0.10 | 3 | L512 Acc=78.96 +/- 8.30% | MAE=0.243 +/- 0.099 |
| WS8_Unified_Bandwidth_init(0.5,1.5) | Counting-12k | h=0.25 | 3 | L512 Acc=72.72 +/- 4.98% | MAE=0.343 +/- 0.072 |
| WS8_Unified_Bandwidth_init(0.5,1.5) | Counting-12k | h=0.50 | 3 | L512 Acc=76.97 +/- 7.72% | MAE=0.286 +/- 0.085 |
| WS8_Unified_Bandwidth_init(0.5,1.5) | Counting-12k | h=1.00 | 3 | L512 Acc=89.33 +/- 9.87% | MAE=0.119 +/- 0.109 |
| WS8_Unified_Bandwidth_init(0.5,1.5) | Counting-12k | h=2.00 | 3 | L512 Acc=7.52 +/- 1.66% | MAE=3.551 +/- 0.657 |
| WS8_Legacy_Bandwidth_init(0.5,1.25) | Counting-12k | h=0.05 | 3 | L512 Acc=55.04 +/- 23.79% | MAE=0.669 +/- 0.424 |
| WS8_Legacy_Bandwidth_init(0.5,1.25) | Counting-12k | h=0.10 | 3 | L512 Acc=65.83 +/- 15.30% | MAE=0.514 +/- 0.330 |
| WS8_Legacy_Bandwidth_init(0.5,1.25) | Counting-12k | h=0.25 | 3 | L512 Acc=61.44 +/- 21.44% | MAE=0.534 +/- 0.335 |
| WS8_Legacy_Bandwidth_init(0.5,1.25) | Counting-12k | h=0.50 | 3 | L512 Acc=35.20 +/- 8.64% | MAE=1.000 +/- 0.185 |
| WS8_Legacy_Bandwidth_init(0.5,1.25) | Counting-12k | h=1.00 | 3 | L512 Acc=87.90 +/- 7.41% | MAE=0.166 +/- 0.086 |
| WS8_Legacy_Bandwidth_init(0.5,1.25) | Counting-12k | h=2.00 | 3 | L512 Acc=5.16 +/- 3.93% | MAE=7.467 +/- 5.351 |
| WS7_Ablation | Counting-12k | A1_tsallis1d | 3 | L512 Acc=73.25 +/- 6.62% | MAE=0.335 +/- 0.114 |
| WS7_Ablation | Counting-12k | A3_fixed_contraction_const | 3 | L512 Acc=79.05 +/- 8.55% | MAE=0.246 +/- 0.116 |
| WS7_Ablation | Counting-12k | A3_fixed_contraction_learnable | 3 | L512 Acc=75.58 +/- 25.74% | MAE=0.358 +/- 0.437 |
| WS7_Ablation | Counting-12k | A4a_comp_b0.5_a1.0 | 3 | L512 Acc=3.00 +/- 1.52% | MAE=10.198 +/- 2.446 |
| WS7_Ablation | Counting-12k | A4a_comp_b0.5_a1.5 | 3 | L512 Acc=91.66 +/- 2.49% | MAE=0.132 +/- 0.074 |
| WS7_Ablation | Counting-12k | A4a_comp_b0.5_a2.0 | 3 | L512 Acc=15.98 +/- 11.15% | MAE=3.062 +/- 2.153 |
| WS7_Ablation | Counting-12k | A4a_uncomp_b0.5_a1.0 | 3 | L512 Acc=3.95 +/- 3.39% | MAE=10.419 +/- 2.981 |
| WS7_Ablation | Counting-12k | A4a_uncomp_b0.5_a1.5 | 3 | L512 Acc=89.76 +/- 3.62% | MAE=0.118 +/- 0.049 |
| WS7_Ablation | Counting-12k | A4a_uncomp_b0.5_a2.0 | 3 | L512 Acc=31.82 +/- 25.54% | MAE=2.486 +/- 1.658 |
| WS8_Init_Grid | Counting-12k | ws8_init_0.25_0.75 | 3 | L512 Acc=22.69 +/- 22.77% | MAE=6.111 +/- 7.518 |
| WS8_Init_Grid | Counting-12k | ws8_init_0.25_1.0 | 3 | L512 Acc=33.10 +/- 17.05% | MAE=2.219 +/- 1.799 |
| WS8_Init_Grid | Counting-12k | ws8_init_0.25_1.5 | 3 | L512 Acc=75.71 +/- 17.98% | MAE=0.388 +/- 0.373 |
| WS8_Init_Grid | Counting-12k | ws8_init_0.5_0.75 | 3 | L512 Acc=23.70 +/- 22.68% | MAE=5.970 +/- 7.602 |
| WS8_Init_Grid | Counting-12k | ws8_init_0.75_0.75 | 3 | L512 Acc=20.02 +/- 20.46% | MAE=5.558 +/- 5.755 |
| WS8_Init_Grid | Counting-12k | ws8_init_0.75_1.0 | 3 | L512 Acc=35.99 +/- 30.91% | MAE=5.340 +/- 7.720 |
| WS8_Init_Grid | Counting-12k | ws8_init_0.75_1.5 | 3 | L512 Acc=86.43 +/- 6.46% | MAE=0.165 +/- 0.094 |
| WS7_Ablation | PatchTST_ETTh2_H336 | A1_tsallis1d | 3 | MSE=0.5112 +/- 0.0247 | MAE=0.4892 +/- 0.0170 |
| WS7_Ablation | PatchTST_ETTh2_H336 | A2_shrinkmax_2d_temp | 3 | MSE=0.5126 +/- 0.0070 | MAE=0.4942 +/- 0.0112 |
| WS7_Ablation | PatchTST_ETTh2_H336 | A3_fixed_contraction_const | 3 | MSE=0.4964 +/- 0.0429 | MAE=0.4822 +/- 0.0237 |
| WS7_Ablation | PatchTST_ETTh2_H336 | A3_fixed_contraction_learnable | 3 | MSE=0.4961 +/- 0.0429 | MAE=0.4819 +/- 0.0239 |
| WS7_Ablation | PatchTST_ETTh2_H336 | A4a_comp_b0.5_a1.0 | 3 | MSE=0.5158 +/- 0.0500 | MAE=0.4958 +/- 0.0282 |
| WS7_Ablation | PatchTST_ETTh2_H336 | A4a_comp_b0.5_a1.5 | 3 | MSE=0.5061 +/- 0.0213 | MAE=0.4902 +/- 0.0148 |
| WS7_Ablation | PatchTST_ETTh2_H336 | A4a_comp_b0.5_a2.0 | 3 | MSE=0.5087 +/- 0.0347 | MAE=0.4912 +/- 0.0190 |
| WS7_Ablation | PatchTST_ETTh2_H336 | A4a_uncomp_b0.5_a1.0 | 3 | MSE=0.5158 +/- 0.0500 | MAE=0.4958 +/- 0.0282 |
| WS7_Ablation | PatchTST_ETTh2_H336 | A4a_uncomp_b0.5_a1.5 | 3 | MSE=0.5153 +/- 0.0327 | MAE=0.4939 +/- 0.0208 |
| WS7_Ablation | PatchTST_ETTh2_H336 | A4a_uncomp_b0.5_a2.0 | 3 | MSE=0.5090 +/- 0.0387 | MAE=0.4883 +/- 0.0237 |
| WS8_TSF_Sensitivity | PatchTST_ETTh2_H336 | ws8_h0.05 | 3 | MSE=0.5079 +/- 0.0271 | MAE=0.4873 +/- 0.0184 |
| WS8_TSF_Sensitivity | PatchTST_ETTh2_H336 | ws8_h0.1 | 3 | MSE=0.5053 +/- 0.0236 | MAE=0.4862 +/- 0.0163 |
| WS8_TSF_Sensitivity | PatchTST_ETTh2_H336 | ws8_h0.25 | 3 | MSE=0.5040 +/- 0.0231 | MAE=0.4858 +/- 0.0159 |
| WS8_TSF_Sensitivity | PatchTST_ETTh2_H336 | ws8_h0.5 | 3 | MSE=0.5278 +/- 0.0352 | MAE=0.5008 +/- 0.0218 |
| WS8_TSF_Sensitivity | PatchTST_ETTh2_H336 | ws8_h1.0 | 3 | MSE=0.5054 +/- 0.0187 | MAE=0.4890 +/- 0.0138 |
| WS8_TSF_Sensitivity | PatchTST_ETTh2_H336 | ws8_h2.0 | 3 | MSE=0.5111 +/- 0.0162 | MAE=0.4919 +/- 0.0107 |
| WS8_TSF_Sensitivity | PatchTST_ETTh2_H336 | ws8_init_0.25_0.75 | 3 | MSE=0.5164 +/- 0.0547 | MAE=0.4986 +/- 0.0323 |
| WS8_TSF_Sensitivity | PatchTST_ETTh2_H336 | ws8_init_0.25_1.0 | 3 | MSE=0.5173 +/- 0.0553 | MAE=0.4979 +/- 0.0314 |
| WS8_TSF_Sensitivity | PatchTST_ETTh2_H336 | ws8_init_0.25_1.5 | 3 | MSE=0.5110 +/- 0.0251 | MAE=0.4924 +/- 0.0156 |
| WS8_TSF_Sensitivity | PatchTST_ETTh2_H336 | ws8_init_0.5_0.75 | 3 | MSE=0.5052 +/- 0.0421 | MAE=0.4917 +/- 0.0265 |
| WS8_TSF_Sensitivity | PatchTST_ETTh2_H336 | ws8_init_0.5_1.0 | 3 | MSE=0.5162 +/- 0.0509 | MAE=0.4965 +/- 0.0289 |
| WS8_TSF_Sensitivity | PatchTST_ETTh2_H336 | ws8_init_0.5_1.5 | 3 | MSE=0.5054 +/- 0.0187 | MAE=0.4890 +/- 0.0138 |
| WS8_TSF_Sensitivity | PatchTST_ETTh2_H336 | ws8_init_0.75_0.75 | 3 | MSE=0.5029 +/- 0.0409 | MAE=0.4905 +/- 0.0262 |
| WS8_TSF_Sensitivity | PatchTST_ETTh2_H336 | ws8_init_0.75_1.0 | 3 | MSE=0.5099 +/- 0.0369 | MAE=0.4941 +/- 0.0232 |
| WS8_TSF_Sensitivity | PatchTST_ETTh2_H336 | ws8_init_0.75_1.5 | 3 | MSE=0.5061 +/- 0.0148 | MAE=0.4890 +/- 0.0110 |
| WS7_Ablation | Transformer_ETTh2_H336 | A1_tsallis1d | 3 | MSE=4.5476 +/- 0.2847 | MAE=1.7243 +/- 0.0798 |
| WS7_Ablation | Transformer_ETTh2_H336 | A2_shrinkmax_2d_temp | 3 | MSE=3.1540 +/- 0.6494 | MAE=1.4325 +/- 0.1624 |
| WS7_Ablation | Transformer_ETTh2_H336 | A3_fixed_contraction_const | 3 | MSE=4.5718 +/- 0.5630 | MAE=1.7580 +/- 0.1054 |
| WS7_Ablation | Transformer_ETTh2_H336 | A3_fixed_contraction_learnable | 3 | MSE=5.1054 +/- 2.3636 | MAE=1.8620 +/- 0.4779 |
| WS7_Ablation | Transformer_ETTh2_H336 | A4a_comp_b0.5_a1.0 | 3 | MSE=4.0580 +/- 0.5367 | MAE=1.6065 +/- 0.1271 |
| WS7_Ablation | Transformer_ETTh2_H336 | A4a_comp_b0.5_a1.5 | 3 | MSE=3.1607 +/- 0.5571 | MAE=1.4261 +/- 0.1431 |
| WS7_Ablation | Transformer_ETTh2_H336 | A4a_comp_b0.5_a2.0 | 3 | MSE=3.6304 +/- 0.9389 | MAE=1.5426 +/- 0.2190 |
| WS7_Ablation | Transformer_ETTh2_H336 | A4a_uncomp_b0.5_a1.0 | 3 | MSE=4.0580 +/- 0.5367 | MAE=1.6065 +/- 0.1271 |
| WS7_Ablation | Transformer_ETTh2_H336 | A4a_uncomp_b0.5_a1.5 | 3 | MSE=3.4214 +/- 0.7567 | MAE=1.4766 +/- 0.1522 |
| WS7_Ablation | Transformer_ETTh2_H336 | A4a_uncomp_b0.5_a2.0 | 3 | MSE=3.0593 +/- 0.5411 | MAE=1.3913 +/- 0.1624 |
| WS8_TSF_Sensitivity | Transformer_ETTh2_H336 | ws8_h0.05 | 3 | MSE=3.4021 +/- 0.6505 | MAE=1.5046 +/- 0.1831 |
| WS8_TSF_Sensitivity | Transformer_ETTh2_H336 | ws8_h0.1 | 3 | MSE=3.3380 +/- 0.6392 | MAE=1.4755 +/- 0.1639 |
| WS8_TSF_Sensitivity | Transformer_ETTh2_H336 | ws8_h0.25 | 3 | MSE=3.1363 +/- 0.4495 | MAE=1.4201 +/- 0.1245 |
| WS8_TSF_Sensitivity | Transformer_ETTh2_H336 | ws8_h0.5 | 3 | MSE=3.2895 +/- 0.7422 | MAE=1.4508 +/- 0.1681 |
| WS8_TSF_Sensitivity | Transformer_ETTh2_H336 | ws8_h1.0 | 3 | MSE=3.4059 +/- 0.4942 | MAE=1.5089 +/- 0.1470 |
| WS8_TSF_Sensitivity | Transformer_ETTh2_H336 | ws8_h2.0 | 3 | MSE=3.7368 +/- 0.4206 | MAE=1.5704 +/- 0.0915 |
| WS8_TSF_Sensitivity | Transformer_ETTh2_H336 | ws8_init_0.25_0.75 | 3 | MSE=4.9536 +/- 0.8384 | MAE=1.7876 +/- 0.1672 |
| WS8_TSF_Sensitivity | Transformer_ETTh2_H336 | ws8_init_0.25_1.0 | 3 | MSE=4.3021 +/- 0.9971 | MAE=1.6476 +/- 0.2217 |
| WS8_TSF_Sensitivity | Transformer_ETTh2_H336 | ws8_init_0.25_1.5 | 3 | MSE=3.5265 +/- 0.5040 | MAE=1.5094 +/- 0.1087 |
| WS8_TSF_Sensitivity | Transformer_ETTh2_H336 | ws8_init_0.5_0.75 | 3 | MSE=4.6073 +/- 0.3121 | MAE=1.7308 +/- 0.0726 |
| WS8_TSF_Sensitivity | Transformer_ETTh2_H336 | ws8_init_0.5_1.0 | 3 | MSE=4.3581 +/- 1.0076 | MAE=1.6663 +/- 0.2258 |
| WS8_TSF_Sensitivity | Transformer_ETTh2_H336 | ws8_init_0.5_1.5 | 3 | MSE=3.3603 +/- 0.3845 | MAE=1.4700 +/- 0.0710 |
| WS8_TSF_Sensitivity | Transformer_ETTh2_H336 | ws8_init_0.75_0.75 | 3 | MSE=4.6838 +/- 0.4012 | MAE=1.7503 +/- 0.0958 |
| WS8_TSF_Sensitivity | Transformer_ETTh2_H336 | ws8_init_0.75_1.0 | 3 | MSE=4.3135 +/- 1.2331 | MAE=1.6602 +/- 0.2670 |
| WS8_TSF_Sensitivity | Transformer_ETTh2_H336 | ws8_init_0.75_1.5 | 3 | MSE=3.2214 +/- 0.6146 | MAE=1.4432 +/- 0.1282 |
| WS7_Ablation | LM_60m_160M | A1_tsallis1d | 1 | Val PPL=48.52 +/- 0.00 | WT103=144.38 +/- 0.00 |

> WS8_Unified_Bandwidth_init(0.5,1.5) uses single fixed formal WS3 init=(0.5,1.5) across all 6 bandwidths; WS8_Legacy_Bandwidth_init(0.5,1.25) is strictly separated (never spliced).
