# Core Multivariate Time-Series Training & Ablations (ETTh1/ETTh2/PEMS04, WS4/WS7/WS8)

| Backbone | Dataset | Horizon | Method | Seeds | Test MSE | Test MAE | Best Val Loss |
| --- | --- | --- | --- | --- | --- | --- | --- |
| PatchTST | ETTh1 | 96 | asentmax | 3 | 0.3961 +/- 0.0066 | 0.4179 +/- 0.0071 | - |
| PatchTST | ETTh1 | 96 | assmax | 3 | 0.4040 +/- 0.0016 | 0.4235 +/- 0.0017 | - |
| PatchTST | ETTh1 | 96 | diffmax | 3 | 0.3987 +/- 0.0034 | 0.4180 +/- 0.0057 | - |
| PatchTST | ETTh1 | 96 | entmax15 | 3 | 0.3963 +/- 0.0065 | 0.4177 +/- 0.0070 | - |
| PatchTST | ETTh1 | 96 | shrinkmax_2d_val | 3 | 0.4043 +/- 0.0037 | 0.4249 +/- 0.0040 | 0.6786 +/- 0.0044 |
| PatchTST | ETTh1 | 96 | shrinkmax_exp | 3 | 0.3987 +/- 0.0068 | 0.4185 +/- 0.0068 | - |
| PatchTST | ETTh1 | 96 | shrinkmax_fixed_val | 3 | 0.4038 +/- 0.0043 | 0.4251 +/- 0.0045 | 0.6794 +/- 0.0037 |
| PatchTST | ETTh1 | 96 | shrinkmax_heavy | 3 | 0.4015 +/- 0.0030 | 0.4200 +/- 0.0058 | - |
| PatchTST | ETTh1 | 96 | shrinkmax_learnable | 3 | 0.4036 +/- 0.0011 | 0.4243 +/- 0.0013 | - |
| PatchTST | ETTh1 | 96 | shrinkmax_sparse | 3 | 0.3993 +/- 0.0059 | 0.4214 +/- 0.0073 | - |
| PatchTST | ETTh1 | 96 | softmax | 3 | 0.3988 +/- 0.0066 | 0.4185 +/- 0.0066 | - |
| PatchTST | ETTh1 | 96 | sparsemax | 3 | 0.4010 +/- 0.0058 | 0.4243 +/- 0.0072 | - |
| PatchTST | ETTh1 | 96 | tsallis1d_temp | 3 | 0.4016 +/- 0.0044 | 0.4219 +/- 0.0057 | - |
| PatchTST | ETTh1 | 96 | tsallis1d_temp_val | 3 | 0.4007 +/- 0.0042 | 0.4212 +/- 0.0048 | 0.6795 +/- 0.0043 |
| PatchTST | ETTh1 | 192 | asentmax | 3 | 0.4560 +/- 0.0221 | 0.4612 +/- 0.0226 | 0.8805 +/- 0.0107 |
| PatchTST | ETTh1 | 192 | assmax | 3 | 0.4667 +/- 0.0155 | 0.4718 +/- 0.0087 | 0.8795 +/- 0.0110 |
| PatchTST | ETTh1 | 192 | diffmax | 3 | 0.4775 +/- 0.0207 | 0.4788 +/- 0.0234 | 0.8749 +/- 0.0042 |
| PatchTST | ETTh1 | 192 | entmax15 | 3 | 0.4571 +/- 0.0222 | 0.4615 +/- 0.0230 | 0.8813 +/- 0.0109 |
| PatchTST | ETTh1 | 192 | shrinkmax_2d_val | 3 | 0.4566 +/- 0.0215 | 0.4607 +/- 0.0218 | 0.8822 +/- 0.0152 |
| PatchTST | ETTh1 | 192 | shrinkmax_fixed_val | 3 | 0.4540 +/- 0.0198 | 0.4592 +/- 0.0202 | 0.8814 +/- 0.0133 |
| PatchTST | ETTh1 | 192 | softmax | 3 | 0.4663 +/- 0.0188 | 0.4702 +/- 0.0120 | - |
| PatchTST | ETTh1 | 192 | sparsemax | 3 | 0.4561 +/- 0.0221 | 0.4629 +/- 0.0232 | 0.8790 +/- 0.0103 |
| PatchTST | ETTh1 | 192 | tsallis1d_temp_val | 3 | 0.4580 +/- 0.0247 | 0.4615 +/- 0.0229 | 0.8828 +/- 0.0106 |
| PatchTST | ETTh1 | 336 | asentmax | 3 | 0.5144 +/- 0.0276 | 0.4958 +/- 0.0238 | 1.0604 +/- 0.0150 |
| PatchTST | ETTh1 | 336 | assmax | 3 | 0.5114 +/- 0.0259 | 0.4904 +/- 0.0233 | 1.0649 +/- 0.0171 |
| PatchTST | ETTh1 | 336 | diffmax | 3 | 0.5114 +/- 0.0118 | 0.4915 +/- 0.0110 | 1.0450 +/- 0.0136 |
| PatchTST | ETTh1 | 336 | entmax15 | 3 | 0.5139 +/- 0.0280 | 0.4947 +/- 0.0241 | 1.0612 +/- 0.0157 |
| PatchTST | ETTh1 | 336 | shrinkmax_2d_val | 3 | 0.5098 +/- 0.0274 | 0.4917 +/- 0.0242 | 1.0691 +/- 0.0122 |
| PatchTST | ETTh1 | 336 | shrinkmax_fixed_val | 3 | 0.5107 +/- 0.0298 | 0.4931 +/- 0.0256 | 1.0671 +/- 0.0124 |
| PatchTST | ETTh1 | 336 | softmax | 3 | 0.5105 +/- 0.0235 | 0.4893 +/- 0.0224 | 1.0652 +/- 0.0180 |
| PatchTST | ETTh1 | 336 | sparsemax | 3 | 0.5154 +/- 0.0252 | 0.4981 +/- 0.0229 | 1.0578 +/- 0.0153 |
| PatchTST | ETTh1 | 336 | tsallis1d_temp_val | 3 | 0.5119 +/- 0.0263 | 0.4915 +/- 0.0236 | 1.0642 +/- 0.0166 |
| PatchTST | ETTh1 | 720 | asentmax | 3 | 0.5582 +/- 0.0274 | 0.5387 +/- 0.0156 | 1.1933 +/- 0.0184 |
| PatchTST | ETTh1 | 720 | assmax | 3 | 0.5656 +/- 0.0112 | 0.5401 +/- 0.0086 | 1.1962 +/- 0.0165 |
| PatchTST | ETTh1 | 720 | diffmax | 3 | 0.5830 +/- 0.0186 | 0.5498 +/- 0.0093 | 1.1751 +/- 0.0145 |
| PatchTST | ETTh1 | 720 | entmax15 | 3 | 0.5587 +/- 0.0265 | 0.5382 +/- 0.0149 | 1.1966 +/- 0.0192 |
| PatchTST | ETTh1 | 720 | shrinkmax_2d_val | 3 | 0.5627 +/- 0.0147 | 0.5399 +/- 0.0072 | 1.1930 +/- 0.0122 |
| PatchTST | ETTh1 | 720 | shrinkmax_fixed_val | 3 | 0.5592 +/- 0.0181 | 0.5385 +/- 0.0094 | 1.1914 +/- 0.0125 |
| PatchTST | ETTh1 | 720 | softmax | 3 | 0.5680 +/- 0.0099 | 0.5414 +/- 0.0087 | 1.1945 +/- 0.0162 |
| PatchTST | ETTh1 | 720 | sparsemax | 3 | 0.5622 +/- 0.0279 | 0.5425 +/- 0.0169 | 1.1872 +/- 0.0150 |
| PatchTST | ETTh1 | 720 | tsallis1d_temp_val | 3 | 0.5614 +/- 0.0168 | 0.5391 +/- 0.0105 | 1.1974 +/- 0.0167 |
| PatchTST | ETTh2 | 96 | asentmax | 3 | 0.3879 +/- 0.0231 | 0.4207 +/- 0.0231 | - |
| PatchTST | ETTh2 | 96 | assmax | 3 | 0.3488 +/- 0.0093 | 0.3952 +/- 0.0124 | - |
| PatchTST | ETTh2 | 96 | diffmax | 3 | 0.3470 +/- 0.0134 | 0.3954 +/- 0.0102 | - |
| PatchTST | ETTh2 | 96 | entmax15 | 3 | 0.3780 +/- 0.0195 | 0.4130 +/- 0.0214 | - |
| PatchTST | ETTh2 | 96 | shrinkmax_2d_val | 3 | 0.3648 +/- 0.0269 | 0.4078 +/- 0.0229 | 0.2539 +/- 0.0035 |
| PatchTST | ETTh2 | 96 | shrinkmax_exp | 3 | 0.3445 +/- 0.0096 | 0.3926 +/- 0.0122 | - |
| PatchTST | ETTh2 | 96 | shrinkmax_fixed_val | 3 | 0.3735 +/- 0.0306 | 0.4161 +/- 0.0219 | 0.2563 +/- 0.0040 |
| PatchTST | ETTh2 | 96 | shrinkmax_heavy | 3 | 0.3435 +/- 0.0170 | 0.3928 +/- 0.0142 | - |
| PatchTST | ETTh2 | 96 | shrinkmax_learnable | 3 | 0.3566 +/- 0.0131 | 0.3994 +/- 0.0143 | - |
| PatchTST | ETTh2 | 96 | shrinkmax_sparse | 3 | 0.3866 +/- 0.0015 | 0.4191 +/- 0.0117 | - |
| PatchTST | ETTh2 | 96 | softmax | 3 | 0.3455 +/- 0.0102 | 0.3931 +/- 0.0128 | - |
| PatchTST | ETTh2 | 96 | sparsemax | 3 | 0.3999 +/- 0.0040 | 0.4284 +/- 0.0118 | - |
| PatchTST | ETTh2 | 96 | tsallis1d_temp | 3 | 0.3579 +/- 0.0136 | 0.4002 +/- 0.0147 | - |
| PatchTST | ETTh2 | 96 | tsallis1d_temp_val | 3 | 0.3672 +/- 0.0154 | 0.4073 +/- 0.0167 | 0.2521 +/- 0.0052 |
| PatchTST | ETTh2 | 192 | asentmax | 3 | 0.4639 +/- 0.0371 | 0.4585 +/- 0.0209 | - |
| PatchTST | ETTh2 | 192 | assmax | 3 | 0.4592 +/- 0.0487 | 0.4592 +/- 0.0234 | - |
| PatchTST | ETTh2 | 192 | diffmax | 3 | 0.4475 +/- 0.0396 | 0.4540 +/- 0.0179 | - |
| PatchTST | ETTh2 | 192 | entmax15 | 3 | 0.4513 +/- 0.0438 | 0.4518 +/- 0.0247 | - |
| PatchTST | ETTh2 | 192 | shrinkmax_2d_val | 3 | 0.4735 +/- 0.0443 | 0.4657 +/- 0.0230 | 0.3267 +/- 0.0080 |
| PatchTST | ETTh2 | 192 | shrinkmax_exp | 3 | 0.4629 +/- 0.0529 | 0.4617 +/- 0.0253 | - |
| PatchTST | ETTh2 | 192 | shrinkmax_fixed_val | 3 | 0.4651 +/- 0.0485 | 0.4581 +/- 0.0261 | 0.3274 +/- 0.0083 |
| PatchTST | ETTh2 | 192 | shrinkmax_heavy | 3 | 0.4559 +/- 0.0486 | 0.4568 +/- 0.0237 | - |
| PatchTST | ETTh2 | 192 | shrinkmax_learnable | 3 | 0.4665 +/- 0.0429 | 0.4627 +/- 0.0209 | - |
| PatchTST | ETTh2 | 192 | shrinkmax_sparse | 3 | 0.4494 +/- 0.0429 | 0.4520 +/- 0.0239 | - |
| PatchTST | ETTh2 | 192 | softmax | 3 | 0.4597 +/- 0.0514 | 0.4599 +/- 0.0245 | - |
| PatchTST | ETTh2 | 192 | sparsemax | 3 | 0.4550 +/- 0.0534 | 0.4549 +/- 0.0304 | - |
| PatchTST | ETTh2 | 192 | tsallis1d_temp | 3 | 0.4593 +/- 0.0446 | 0.4590 +/- 0.0226 | - |
| PatchTST | ETTh2 | 192 | tsallis1d_temp_val | 3 | 0.4669 +/- 0.0554 | 0.4637 +/- 0.0274 | 0.3270 +/- 0.0079 |
| PatchTST | ETTh2 | 336 | A1_tsallis1d | 3 | 0.5112 +/- 0.0247 | 0.4892 +/- 0.0170 | 0.4218 +/- 0.0026 |
| PatchTST | ETTh2 | 336 | A2_shrinkmax_2d_temp | 3 | 0.5126 +/- 0.0070 | 0.4942 +/- 0.0112 | 0.4119 +/- 0.0068 |
| PatchTST | ETTh2 | 336 | A3_fixed_contraction_const | 3 | 0.4964 +/- 0.0429 | 0.4822 +/- 0.0237 | 0.4180 +/- 0.0139 |
| PatchTST | ETTh2 | 336 | A3_fixed_contraction_learnable | 3 | 0.4961 +/- 0.0429 | 0.4819 +/- 0.0239 | 0.4186 +/- 0.0133 |
| PatchTST | ETTh2 | 336 | A4a_comp_b0.5_a1.0 | 3 | 0.5158 +/- 0.0500 | 0.4958 +/- 0.0282 | 0.4131 +/- 0.0128 |
| PatchTST | ETTh2 | 336 | A4a_comp_b0.5_a1.5 | 3 | 0.5061 +/- 0.0213 | 0.4902 +/- 0.0148 | 0.4123 +/- 0.0121 |
| PatchTST | ETTh2 | 336 | A4a_comp_b0.5_a2.0 | 3 | 0.5087 +/- 0.0347 | 0.4912 +/- 0.0190 | 0.4139 +/- 0.0149 |
| PatchTST | ETTh2 | 336 | A4a_uncomp_b0.5_a1.0 | 3 | 0.5158 +/- 0.0500 | 0.4958 +/- 0.0282 | 0.4131 +/- 0.0128 |
| PatchTST | ETTh2 | 336 | A4a_uncomp_b0.5_a1.5 | 3 | 0.5153 +/- 0.0327 | 0.4939 +/- 0.0208 | 0.4170 +/- 0.0149 |
| PatchTST | ETTh2 | 336 | A4a_uncomp_b0.5_a2.0 | 3 | 0.5090 +/- 0.0387 | 0.4883 +/- 0.0237 | 0.4204 +/- 0.0114 |
| PatchTST | ETTh2 | 336 | asentmax | 3 | 0.5104 +/- 0.0247 | 0.4890 +/- 0.0169 | 0.4192 +/- 0.0063 |
| PatchTST | ETTh2 | 336 | assmax | 3 | 0.4817 +/- 0.0194 | 0.4771 +/- 0.0151 | 0.4037 +/- 0.0000 |
| PatchTST | ETTh2 | 336 | diffmax | 3 | 0.4988 +/- 0.0112 | 0.4886 +/- 0.0155 | - |
| PatchTST | ETTh2 | 336 | entmax15 | 3 | 0.5054 +/- 0.0220 | 0.4848 +/- 0.0150 | - |
| PatchTST | ETTh2 | 336 | shrinkmax_2d_val | 3 | 0.5054 +/- 0.0187 | 0.4890 +/- 0.0138 | 0.4128 +/- 0.0111 |
| PatchTST | ETTh2 | 336 | shrinkmax_exp | 1 | 0.5809 +/- 0.0000 | 0.5317 +/- 0.0000 | - |
| PatchTST | ETTh2 | 336 | shrinkmax_fixed_val | 3 | 0.5205 +/- 0.0231 | 0.4959 +/- 0.0133 | 0.4140 +/- 0.0160 |
| PatchTST | ETTh2 | 336 | shrinkmax_heavy | 1 | 0.5098 +/- 0.0000 | 0.4895 +/- 0.0000 | - |
| PatchTST | ETTh2 | 336 | shrinkmax_sparse | 1 | 0.5425 +/- 0.0000 | 0.5119 +/- 0.0000 | - |
| PatchTST | ETTh2 | 336 | softmax | 3 | 0.5209 +/- 0.0656 | 0.4999 +/- 0.0375 | - |
| PatchTST | ETTh2 | 336 | sparsemax | 3 | 0.5093 +/- 0.0249 | 0.4873 +/- 0.0147 | - |
| PatchTST | ETTh2 | 336 | tsallis1d_temp_val | 3 | 0.4946 +/- 0.0255 | 0.4822 +/- 0.0170 | 0.4140 +/- 0.0066 |
| PatchTST | ETTh2 | 336 | ws8_h0.05 | 3 | 0.5079 +/- 0.0271 | 0.4873 +/- 0.0184 | 0.4202 +/- 0.0051 |
| PatchTST | ETTh2 | 336 | ws8_h0.1 | 3 | 0.5053 +/- 0.0236 | 0.4862 +/- 0.0163 | 0.4179 +/- 0.0064 |
| PatchTST | ETTh2 | 336 | ws8_h0.25 | 3 | 0.5040 +/- 0.0231 | 0.4858 +/- 0.0159 | 0.4168 +/- 0.0060 |
| PatchTST | ETTh2 | 336 | ws8_h0.5 | 3 | 0.5278 +/- 0.0352 | 0.5008 +/- 0.0218 | 0.4292 +/- 0.0101 |
| PatchTST | ETTh2 | 336 | ws8_h1.0 | 3 | 0.5054 +/- 0.0187 | 0.4890 +/- 0.0138 | 0.4128 +/- 0.0111 |
| PatchTST | ETTh2 | 336 | ws8_h2.0 | 3 | 0.5111 +/- 0.0162 | 0.4919 +/- 0.0107 | 0.4103 +/- 0.0072 |
| PatchTST | ETTh2 | 336 | ws8_init_0.25_0.75 | 3 | 0.5164 +/- 0.0547 | 0.4986 +/- 0.0323 | 0.4179 +/- 0.0203 |
| PatchTST | ETTh2 | 336 | ws8_init_0.25_1.0 | 3 | 0.5173 +/- 0.0553 | 0.4979 +/- 0.0314 | 0.4156 +/- 0.0153 |
| PatchTST | ETTh2 | 336 | ws8_init_0.25_1.5 | 3 | 0.5110 +/- 0.0251 | 0.4924 +/- 0.0156 | 0.4115 +/- 0.0121 |
| PatchTST | ETTh2 | 336 | ws8_init_0.5_0.75 | 3 | 0.5052 +/- 0.0421 | 0.4917 +/- 0.0265 | 0.4150 +/- 0.0133 |
| PatchTST | ETTh2 | 336 | ws8_init_0.5_1.0 | 3 | 0.5162 +/- 0.0509 | 0.4965 +/- 0.0289 | 0.4137 +/- 0.0127 |
| PatchTST | ETTh2 | 336 | ws8_init_0.5_1.5 | 3 | 0.5054 +/- 0.0187 | 0.4890 +/- 0.0138 | 0.4128 +/- 0.0111 |
| PatchTST | ETTh2 | 336 | ws8_init_0.75_0.75 | 3 | 0.5029 +/- 0.0409 | 0.4905 +/- 0.0262 | 0.4136 +/- 0.0109 |
| PatchTST | ETTh2 | 336 | ws8_init_0.75_1.0 | 3 | 0.5099 +/- 0.0369 | 0.4941 +/- 0.0232 | 0.4122 +/- 0.0106 |
| PatchTST | ETTh2 | 336 | ws8_init_0.75_1.5 | 3 | 0.5061 +/- 0.0148 | 0.4890 +/- 0.0110 | 0.4129 +/- 0.0096 |
| PatchTST | ETTh2 | 720 | asentmax | 3 | 0.9305 +/- 0.0580 | 0.6879 +/- 0.0316 | 0.6950 +/- 0.0275 |
| PatchTST | ETTh2 | 720 | assmax | 3 | 0.8999 +/- 0.0246 | 0.6651 +/- 0.0183 | 0.6885 +/- 0.0316 |
| PatchTST | ETTh2 | 720 | diffmax | 3 | 0.8495 +/- 0.0297 | 0.6557 +/- 0.0212 | 0.6626 +/- 0.0335 |
| PatchTST | ETTh2 | 720 | entmax15 | 3 | 0.8921 +/- 0.0263 | 0.6618 +/- 0.0247 | 0.6936 +/- 0.0261 |
| PatchTST | ETTh2 | 720 | shrinkmax_2d_val | 3 | 0.8902 +/- 0.0302 | 0.6633 +/- 0.0229 | 0.6882 +/- 0.0352 |
| PatchTST | ETTh2 | 720 | shrinkmax_exp | 1 | 0.8706 +/- 0.0000 | 0.6416 +/- 0.0000 | - |
| PatchTST | ETTh2 | 720 | shrinkmax_fixed_val | 3 | 0.9421 +/- 0.0979 | 0.6954 +/- 0.0448 | 0.6871 +/- 0.0383 |
| PatchTST | ETTh2 | 720 | shrinkmax_heavy | 1 | 0.8244 +/- 0.0000 | 0.6320 +/- 0.0000 | - |
| PatchTST | ETTh2 | 720 | shrinkmax_sparse | 1 | 0.9875 +/- 0.0000 | 0.7190 +/- 0.0000 | - |
| PatchTST | ETTh2 | 720 | softmax | 3 | 0.8860 +/- 0.0295 | 0.6613 +/- 0.0219 | 0.6865 +/- 0.0430 |
| PatchTST | ETTh2 | 720 | sparsemax | 3 | 0.9198 +/- 0.0609 | 0.6861 +/- 0.0316 | 0.6862 +/- 0.0427 |
| PatchTST | ETTh2 | 720 | tsallis1d_temp_val | 3 | 0.8865 +/- 0.0319 | 0.6600 +/- 0.0258 | 0.6891 +/- 0.0309 |
| TimeBridge | ETTh1 | 96 | asentmax | 3 | 0.3942 +/- 0.0047 | 0.4101 +/- 0.0033 | - |
| TimeBridge | ETTh1 | 96 | assmax | 3 | 0.3904 +/- 0.0045 | 0.4078 +/- 0.0017 | - |
| TimeBridge | ETTh1 | 96 | diffmax | 3 | 0.3874 +/- 0.0095 | 0.4065 +/- 0.0045 | - |
| TimeBridge | ETTh1 | 96 | entmax15 | 3 | 0.3946 +/- 0.0100 | 0.4102 +/- 0.0048 | - |
| TimeBridge | ETTh1 | 96 | shrinkmax_2d_val | 3 | 0.3961 +/- 0.0048 | 0.4097 +/- 0.0029 | 0.6901 +/- 0.0113 |
| TimeBridge | ETTh1 | 96 | shrinkmax_exp | 3 | 0.3895 +/- 0.0038 | 0.4077 +/- 0.0017 | - |
| TimeBridge | ETTh1 | 96 | shrinkmax_fixed_val | 3 | 0.3906 +/- 0.0019 | 0.4084 +/- 0.0009 | 0.6957 +/- 0.0060 |
| TimeBridge | ETTh1 | 96 | shrinkmax_heavy | 3 | 0.3883 +/- 0.0061 | 0.4073 +/- 0.0026 | - |
| TimeBridge | ETTh1 | 96 | shrinkmax_learnable | 3 | 0.3911 +/- 0.0054 | 0.4082 +/- 0.0020 | - |
| TimeBridge | ETTh1 | 96 | shrinkmax_sparse | 3 | 0.3900 +/- 0.0021 | 0.4072 +/- 0.0021 | - |
| TimeBridge | ETTh1 | 96 | softmax | 3 | 0.3891 +/- 0.0044 | 0.4074 +/- 0.0018 | - |
| TimeBridge | ETTh1 | 96 | sparsemax | 3 | 0.3957 +/- 0.0062 | 0.4103 +/- 0.0033 | - |
| TimeBridge | ETTh1 | 96 | tsallis1d_temp | 3 | 0.3912 +/- 0.0054 | 0.4081 +/- 0.0022 | - |
| TimeBridge | ETTh1 | 96 | tsallis1d_temp_val | 3 | 0.3827 +/- 0.0012 | 0.4039 +/- 0.0004 | 0.6871 +/- 0.0057 |
| TimeBridge | ETTh1 | 192 | asentmax | 3 | 0.4378 +/- 0.0025 | 0.4355 +/- 0.0038 | - |
| TimeBridge | ETTh1 | 192 | assmax | 3 | 0.4376 +/- 0.0069 | 0.4342 +/- 0.0012 | - |
| TimeBridge | ETTh1 | 192 | diffmax | 3 | 0.4335 +/- 0.0053 | 0.4347 +/- 0.0024 | - |
| TimeBridge | ETTh1 | 192 | entmax15 | 3 | 0.4382 +/- 0.0031 | 0.4354 +/- 0.0034 | - |
| TimeBridge | ETTh1 | 192 | shrinkmax_2d_val | 3 | 0.4369 +/- 0.0029 | 0.4351 +/- 0.0021 | 0.9836 +/- 0.0059 |
| TimeBridge | ETTh1 | 192 | shrinkmax_exp | 3 | 0.4299 +/- 0.0038 | 0.4340 +/- 0.0023 | - |
| TimeBridge | ETTh1 | 192 | shrinkmax_fixed_val | 3 | 0.4363 +/- 0.0036 | 0.4343 +/- 0.0034 | 0.9870 +/- 0.0024 |
| TimeBridge | ETTh1 | 192 | shrinkmax_heavy | 3 | 0.4358 +/- 0.0060 | 0.4353 +/- 0.0025 | - |
| TimeBridge | ETTh1 | 192 | shrinkmax_learnable | 3 | 0.4356 +/- 0.0077 | 0.4336 +/- 0.0011 | - |
| TimeBridge | ETTh1 | 192 | shrinkmax_sparse | 3 | 0.4335 +/- 0.0049 | 0.4330 +/- 0.0014 | - |
| TimeBridge | ETTh1 | 192 | softmax | 3 | 0.4299 +/- 0.0042 | 0.4337 +/- 0.0027 | - |
| TimeBridge | ETTh1 | 192 | sparsemax | 3 | 0.4372 +/- 0.0009 | 0.4355 +/- 0.0040 | - |
| TimeBridge | ETTh1 | 192 | tsallis1d_temp | 3 | 0.4366 +/- 0.0066 | 0.4342 +/- 0.0014 | - |
| TimeBridge | ETTh1 | 192 | tsallis1d_temp_val | 3 | 0.4298 +/- 0.0035 | 0.4336 +/- 0.0018 | 0.9782 +/- 0.0076 |
| TimeBridge | ETTh1 | 336 | asentmax | 3 | 0.4871 +/- 0.0094 | 0.4603 +/- 0.0077 | - |
| TimeBridge | ETTh1 | 336 | assmax | 3 | 0.4817 +/- 0.0109 | 0.4569 +/- 0.0059 | - |
| TimeBridge | ETTh1 | 336 | diffmax | 3 | 0.4898 +/- 0.0077 | 0.4569 +/- 0.0079 | - |
| TimeBridge | ETTh1 | 336 | entmax15 | 3 | 0.4872 +/- 0.0096 | 0.4602 +/- 0.0076 | - |
| TimeBridge | ETTh1 | 336 | shrinkmax_2d_val | 3 | 0.4863 +/- 0.0132 | 0.4605 +/- 0.0080 | 1.2914 +/- 0.0025 |
| TimeBridge | ETTh1 | 336 | shrinkmax_exp | 3 | 0.4824 +/- 0.0097 | 0.4567 +/- 0.0062 | - |
| TimeBridge | ETTh1 | 336 | shrinkmax_fixed_val | 3 | 0.4786 +/- 0.0065 | 0.4580 +/- 0.0071 | 1.2880 +/- 0.0014 |
| TimeBridge | ETTh1 | 336 | shrinkmax_heavy | 3 | 0.4899 +/- 0.0077 | 0.4570 +/- 0.0080 | - |
| TimeBridge | ETTh1 | 336 | shrinkmax_learnable | 3 | 0.4850 +/- 0.0102 | 0.4588 +/- 0.0075 | - |
| TimeBridge | ETTh1 | 336 | shrinkmax_sparse | 3 | 0.4794 +/- 0.0042 | 0.4582 +/- 0.0057 | - |
| TimeBridge | ETTh1 | 336 | softmax | 3 | 0.4827 +/- 0.0104 | 0.4567 +/- 0.0061 | - |
| TimeBridge | ETTh1 | 336 | sparsemax | 3 | 0.4771 +/- 0.0065 | 0.4594 +/- 0.0050 | - |
| TimeBridge | ETTh1 | 336 | tsallis1d_temp | 3 | 0.4876 +/- 0.0117 | 0.4599 +/- 0.0086 | - |
| TimeBridge | ETTh1 | 336 | tsallis1d_temp_val | 3 | 0.4850 +/- 0.0095 | 0.4563 +/- 0.0065 | 1.2912 +/- 0.0037 |
| TimeBridge | ETTh1 | 720 | asentmax | 3 | 0.5003 +/- 0.0072 | 0.4804 +/- 0.0052 | - |
| TimeBridge | ETTh1 | 720 | assmax | 3 | 0.4971 +/- 0.0047 | 0.4769 +/- 0.0039 | - |
| TimeBridge | ETTh1 | 720 | diffmax | 3 | 0.4964 +/- 0.0045 | 0.4751 +/- 0.0037 | - |
| TimeBridge | ETTh1 | 720 | entmax15 | 3 | 0.4999 +/- 0.0062 | 0.4798 +/- 0.0047 | - |
| TimeBridge | ETTh1 | 720 | shrinkmax_2d_val | 3 | 0.4976 +/- 0.0054 | 0.4789 +/- 0.0058 | 1.5689 +/- 0.0057 |
| TimeBridge | ETTh1 | 720 | shrinkmax_exp | 3 | 0.4965 +/- 0.0055 | 0.4761 +/- 0.0037 | - |
| TimeBridge | ETTh1 | 720 | shrinkmax_fixed_val | 3 | 0.5019 +/- 0.0034 | 0.4825 +/- 0.0047 | 1.5724 +/- 0.0118 |
| TimeBridge | ETTh1 | 720 | shrinkmax_heavy | 3 | 0.4996 +/- 0.0099 | 0.4759 +/- 0.0057 | - |
| TimeBridge | ETTh1 | 720 | shrinkmax_learnable | 3 | 0.4967 +/- 0.0047 | 0.4775 +/- 0.0037 | - |
| TimeBridge | ETTh1 | 720 | shrinkmax_sparse | 3 | 0.5012 +/- 0.0037 | 0.4816 +/- 0.0061 | - |
| TimeBridge | ETTh1 | 720 | softmax | 3 | 0.4966 +/- 0.0046 | 0.4761 +/- 0.0036 | - |
| TimeBridge | ETTh1 | 720 | sparsemax | 3 | 0.4995 +/- 0.0077 | 0.4803 +/- 0.0062 | - |
| TimeBridge | ETTh1 | 720 | tsallis1d_temp | 3 | 0.4971 +/- 0.0042 | 0.4776 +/- 0.0039 | - |
| TimeBridge | ETTh1 | 720 | tsallis1d_temp_val | 3 | 0.4966 +/- 0.0047 | 0.4753 +/- 0.0043 | 1.5629 +/- 0.0083 |
| TimeBridge | PEMS04 | 12 | diffmax | 1 | 0.0800 +/- 0.0000 | 0.1847 +/- 0.0000 | - |
| TimeBridge | PEMS04 | 12 | shrinkmax_exp | 1 | 0.0801 +/- 0.0000 | 0.1851 +/- 0.0000 | - |
| TimeBridge | PEMS04 | 12 | shrinkmax_sparse | 1 | 0.0852 +/- 0.0000 | 0.1920 +/- 0.0000 | - |
| TimeBridge | PEMS04 | 12 | softmax | 1 | 0.0800 +/- 0.0000 | 0.1848 +/- 0.0000 | - |
| TimeBridge | PEMS04 | 12 | sparsemax | 1 | 0.5391 +/- 0.0000 | 0.5428 +/- 0.0000 | - |
| Transformer | ETTh2 | 96 | asentmax | 3 | 1.7467 +/- 0.3403 | 1.0817 +/- 0.1065 | 0.8474 +/- 0.1200 |
| Transformer | ETTh2 | 96 | assmax | 3 | 2.4556 +/- 0.1247 | 1.2773 +/- 0.0395 | 1.0524 +/- 0.1107 |
| Transformer | ETTh2 | 96 | diffmax | 3 | 2.9369 +/- 0.4106 | 1.3612 +/- 0.0804 | 0.8455 +/- 0.1506 |
| Transformer | ETTh2 | 96 | entmax15 | 3 | 1.7674 +/- 0.2897 | 1.0932 +/- 0.0892 | 0.8417 +/- 0.1084 |
| Transformer | ETTh2 | 96 | shrinkmax_2d_val | 3 | 1.8599 +/- 0.1427 | 1.1085 +/- 0.0418 | 0.9199 +/- 0.1093 |
| Transformer | ETTh2 | 96 | shrinkmax_exp | 1 | 2.7990 +/- 0.0000 | 1.3695 +/- 0.0000 | - |
| Transformer | ETTh2 | 96 | shrinkmax_fixed_val | 3 | 2.6067 +/- 0.1262 | 1.3232 +/- 0.0311 | 1.0618 +/- 0.0780 |
| Transformer | ETTh2 | 96 | shrinkmax_heavy | 1 | 2.6905 +/- 0.0000 | 1.3232 +/- 0.0000 | - |
| Transformer | ETTh2 | 96 | shrinkmax_sparse | 1 | 2.1076 +/- 0.0000 | 1.1894 +/- 0.0000 | - |
| Transformer | ETTh2 | 96 | softmax | 3 | 2.6351 +/- 0.1503 | 1.3293 +/- 0.0365 | 1.0557 +/- 0.1019 |
| Transformer | ETTh2 | 96 | sparsemax | 3 | 1.8812 +/- 0.2826 | 1.1172 +/- 0.0838 | 0.7942 +/- 0.0720 |
| Transformer | ETTh2 | 96 | tsallis1d_temp_val | 3 | 2.6906 +/- 0.1038 | 1.3508 +/- 0.0294 | 1.0287 +/- 0.0390 |
| Transformer | ETTh2 | 192 | asentmax | 3 | 3.6577 +/- 0.7938 | 1.5456 +/- 0.1432 | 0.9748 +/- 0.0877 |
| Transformer | ETTh2 | 192 | assmax | 3 | 5.1538 +/- 0.8827 | 1.8217 +/- 0.1891 | 1.1726 +/- 0.2737 |
| Transformer | ETTh2 | 192 | diffmax | 3 | 4.0741 +/- 0.4146 | 1.6526 +/- 0.1123 | 0.9951 +/- 0.0570 |
| Transformer | ETTh2 | 192 | entmax15 | 3 | 3.9221 +/- 0.1824 | 1.6279 +/- 0.0901 | 1.0247 +/- 0.0607 |
| Transformer | ETTh2 | 192 | shrinkmax_2d_val | 3 | 3.7031 +/- 0.5962 | 1.5551 +/- 0.1462 | 1.1548 +/- 0.0338 |
| Transformer | ETTh2 | 192 | shrinkmax_exp | 1 | 5.5277 +/- 0.0000 | 1.9222 +/- 0.0000 | - |
| Transformer | ETTh2 | 192 | shrinkmax_fixed_val | 3 | 5.0635 +/- 0.7030 | 1.8187 +/- 0.1248 | 1.1658 +/- 0.1616 |
| Transformer | ETTh2 | 192 | shrinkmax_heavy | 1 | 4.0620 +/- 0.0000 | 1.6539 +/- 0.0000 | - |
| Transformer | ETTh2 | 192 | shrinkmax_sparse | 1 | 3.7665 +/- 0.0000 | 1.5227 +/- 0.0000 | - |
| Transformer | ETTh2 | 192 | softmax | 3 | 5.1971 +/- 0.7048 | 1.8348 +/- 0.1524 | 1.0830 +/- 0.0046 |
| Transformer | ETTh2 | 192 | sparsemax | 3 | 3.5225 +/- 0.9795 | 1.5072 +/- 0.2218 | 0.9649 +/- 0.1719 |
| Transformer | ETTh2 | 192 | tsallis1d_temp_val | 3 | 5.8600 +/- 0.1820 | 1.9770 +/- 0.0979 | 1.3225 +/- 0.1219 |
| Transformer | ETTh2 | 336 | A1_tsallis1d | 3 | 4.5476 +/- 0.2847 | 1.7243 +/- 0.0798 | 0.9813 +/- 0.0684 |
| Transformer | ETTh2 | 336 | A2_shrinkmax_2d_temp | 3 | 3.1540 +/- 0.6494 | 1.4325 +/- 0.1624 | 0.8851 +/- 0.0583 |
| Transformer | ETTh2 | 336 | A3_fixed_contraction_const | 3 | 4.5718 +/- 0.5630 | 1.7580 +/- 0.1054 | 1.0491 +/- 0.1076 |
| Transformer | ETTh2 | 336 | A3_fixed_contraction_learnable | 3 | 5.1054 +/- 2.3636 | 1.8620 +/- 0.4779 | 1.0326 +/- 0.1186 |
| Transformer | ETTh2 | 336 | A4a_comp_b0.5_a1.0 | 3 | 4.0580 +/- 0.5367 | 1.6065 +/- 0.1271 | 0.9339 +/- 0.0077 |
| Transformer | ETTh2 | 336 | A4a_comp_b0.5_a1.5 | 3 | 3.1607 +/- 0.5571 | 1.4261 +/- 0.1431 | 0.9087 +/- 0.0899 |
| Transformer | ETTh2 | 336 | A4a_comp_b0.5_a2.0 | 3 | 3.6304 +/- 0.9389 | 1.5426 +/- 0.2190 | 0.9399 +/- 0.0403 |
| Transformer | ETTh2 | 336 | A4a_uncomp_b0.5_a1.0 | 3 | 4.0580 +/- 0.5367 | 1.6065 +/- 0.1271 | 0.9339 +/- 0.0077 |
| Transformer | ETTh2 | 336 | A4a_uncomp_b0.5_a1.5 | 3 | 3.4214 +/- 0.7567 | 1.4766 +/- 0.1522 | 0.9411 +/- 0.1036 |
| Transformer | ETTh2 | 336 | A4a_uncomp_b0.5_a2.0 | 3 | 3.0593 +/- 0.5411 | 1.3913 +/- 0.1624 | 0.8863 +/- 0.0093 |
| Transformer | ETTh2 | 336 | asentmax | 3 | 3.2356 +/- 0.9222 | 1.4425 +/- 0.1839 | 0.9031 +/- 0.1119 |
| Transformer | ETTh2 | 336 | diffmax | 1 | 3.4004 +/- 0.0000 | 1.5108 +/- 0.0000 | - |
| Transformer | ETTh2 | 336 | shrinkmax_2d_val | 3 | 3.3603 +/- 0.3845 | 1.4700 +/- 0.0710 | 0.9187 +/- 0.0735 |
| Transformer | ETTh2 | 336 | shrinkmax_exp | 1 | 5.3810 +/- 0.0000 | 1.9015 +/- 0.0000 | - |
| Transformer | ETTh2 | 336 | shrinkmax_fixed_val | 3 | 4.2266 +/- 0.7421 | 1.6324 +/- 0.1672 | 0.8974 +/- 0.0113 |
| Transformer | ETTh2 | 336 | shrinkmax_heavy | 1 | 3.4081 +/- 0.0000 | 1.5125 +/- 0.0000 | - |
| Transformer | ETTh2 | 336 | shrinkmax_sparse | 1 | 3.0726 +/- 0.0000 | 1.3752 +/- 0.0000 | - |
| Transformer | ETTh2 | 336 | softmax | 3 | 4.2555 +/- 0.8211 | 1.6506 +/- 0.1992 | 0.9047 +/- 0.0059 |
| Transformer | ETTh2 | 336 | sparsemax | 3 | 2.9912 +/- 0.2875 | 1.3834 +/- 0.0679 | 0.8463 +/- 0.0778 |
| Transformer | ETTh2 | 336 | tsallis1d_temp_val | 3 | 4.3394 +/- 0.2445 | 1.6669 +/- 0.0649 | 0.9162 +/- 0.0166 |
| Transformer | ETTh2 | 336 | ws8_h0.05 | 3 | 3.4021 +/- 0.6505 | 1.5046 +/- 0.1831 | 0.9059 +/- 0.0595 |
| Transformer | ETTh2 | 336 | ws8_h0.1 | 3 | 3.3380 +/- 0.6392 | 1.4755 +/- 0.1639 | 0.9080 +/- 0.0501 |
| Transformer | ETTh2 | 336 | ws8_h0.25 | 3 | 3.1363 +/- 0.4495 | 1.4201 +/- 0.1245 | 0.9083 +/- 0.0318 |
| Transformer | ETTh2 | 336 | ws8_h0.5 | 3 | 3.2895 +/- 0.7422 | 1.4508 +/- 0.1681 | 0.9007 +/- 0.0802 |
| Transformer | ETTh2 | 336 | ws8_h1.0 | 3 | 3.4059 +/- 0.4942 | 1.5089 +/- 0.1470 | 0.9235 +/- 0.1012 |
| Transformer | ETTh2 | 336 | ws8_h2.0 | 3 | 3.7368 +/- 0.4206 | 1.5704 +/- 0.0915 | 0.9441 +/- 0.0633 |
| Transformer | ETTh2 | 336 | ws8_init_0.25_0.75 | 3 | 4.9536 +/- 0.8384 | 1.7876 +/- 0.1672 | 0.9778 +/- 0.0364 |
| Transformer | ETTh2 | 336 | ws8_init_0.25_1.0 | 3 | 4.3021 +/- 0.9971 | 1.6476 +/- 0.2217 | 0.9238 +/- 0.0473 |
| Transformer | ETTh2 | 336 | ws8_init_0.25_1.5 | 3 | 3.5265 +/- 0.5040 | 1.5094 +/- 0.1087 | 0.9437 +/- 0.0831 |
| Transformer | ETTh2 | 336 | ws8_init_0.5_0.75 | 3 | 4.6073 +/- 0.3121 | 1.7308 +/- 0.0726 | 0.9673 +/- 0.0245 |
| Transformer | ETTh2 | 336 | ws8_init_0.5_1.0 | 3 | 4.3581 +/- 1.0076 | 1.6663 +/- 0.2258 | 0.9263 +/- 0.0433 |
| Transformer | ETTh2 | 336 | ws8_init_0.5_1.5 | 3 | 3.3603 +/- 0.3845 | 1.4700 +/- 0.0710 | 0.9187 +/- 0.0735 |
| Transformer | ETTh2 | 336 | ws8_init_0.75_0.75 | 3 | 4.6838 +/- 0.4012 | 1.7503 +/- 0.0958 | 0.9698 +/- 0.0335 |
| Transformer | ETTh2 | 336 | ws8_init_0.75_1.0 | 3 | 4.3135 +/- 1.2331 | 1.6602 +/- 0.2670 | 0.9276 +/- 0.0496 |
| Transformer | ETTh2 | 336 | ws8_init_0.75_1.5 | 3 | 3.2214 +/- 0.6146 | 1.4432 +/- 0.1282 | 0.9087 +/- 0.0674 |
| Transformer | ETTh2 | 720 | asentmax | 3 | 3.6433 +/- 1.1609 | 1.5203 +/- 0.3127 | 1.1555 +/- 0.1446 |
| Transformer | ETTh2 | 720 | diffmax | 1 | 3.3519 +/- 0.0000 | 1.5510 +/- 0.0000 | - |
| Transformer | ETTh2 | 720 | shrinkmax_2d_val | 3 | 3.2259 +/- 0.5423 | 1.4278 +/- 0.1630 | 1.1170 +/- 0.0834 |
| Transformer | ETTh2 | 720 | shrinkmax_exp | 1 | 3.6887 +/- 0.0000 | 1.5694 +/- 0.0000 | - |
| Transformer | ETTh2 | 720 | shrinkmax_fixed_val | 3 | 3.5591 +/- 0.5507 | 1.5335 +/- 0.1662 | 1.0769 +/- 0.0688 |
| Transformer | ETTh2 | 720 | shrinkmax_heavy | 1 | 3.3502 +/- 0.0000 | 1.5504 +/- 0.0000 | - |
| Transformer | ETTh2 | 720 | shrinkmax_sparse | 1 | 4.2311 +/- 0.0000 | 1.6694 +/- 0.0000 | - |
| Transformer | ETTh2 | 720 | softmax | 3 | 3.5816 +/- 0.5247 | 1.5391 +/- 0.1614 | 1.0540 +/- 0.0458 |
| Transformer | ETTh2 | 720 | sparsemax | 3 | 3.6507 +/- 1.0585 | 1.5135 +/- 0.2618 | 1.1038 +/- 0.0652 |
| Transformer | ETTh2 | 720 | tsallis1d_temp_val | 3 | 3.6682 +/- 0.1822 | 1.5715 +/- 0.0878 | 1.0736 +/- 0.0091 |
