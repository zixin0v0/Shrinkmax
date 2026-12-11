# Shrinkmax ICML Colab 训练执行汇总

- Colab 已完成并同步任务数：**749**
- 本地严格复用 TSF 任务数：**287**（跳过 Weather）
- 本地严格复用 Trigger 2L2H 基线数据行：**360**（10 基线 × 3 seeds）
- 已验证本地保留 Checkpoint 数量：**329**
- 零测试泄露自动化审计：**PASS (100% 仅使用 disjoint val 指标)**

## WS3 零测试泄露验证集超参锁定结果
| 调参组 | 候选数 | 验证指标 | 最优验证值 | 锁定超参 |
| --- | --- | --- | --- | --- |
| counting:shrinkmax_2d | 9 | val_count_acc_pct | 99.8169 | `{"normalizer": "shrinkmax_learnable", "init_beta": 0.5, "init_alpha": 1.5, "init_tau": null, "h": 0.5}` |
| counting:shrinkmax_fixed | 12 | val_count_acc_pct | 99.3896 | `{"normalizer": "shrinkmax_fixed", "init_beta": 0.5, "init_alpha": 1.5, "init_tau": null, "h": 1.0}` |
| counting:tsallis1d_temp | 9 | val_count_acc_pct | 98.7183 | `{"normalizer": "tsallis1d_temp", "init_beta": null, "init_alpha": 1.5, "init_tau": 1.0, "h": 0.5}` |
| lm51m:shrinkmax_2d | 9 | val_ppl | 147.8542 | `{"normalizer": "shrinkmax_learnable", "init_beta": 0.5, "init_alpha": 1.0, "init_tau": null, "h": 0.25}` |
| lm51m:shrinkmax_fixed | 12 | val_ppl | 150.8526 | `{"normalizer": "shrinkmax_fixed", "init_beta": 0.5, "init_alpha": 1.0, "init_tau": null, "h": 0.25}` |
| lm51m:tsallis1d_temp | 9 | val_ppl | 140.7724 | `{"normalizer": "tsallis1d_temp", "init_beta": null, "init_alpha": 1.0, "init_tau": 2.0, "h": 0.5}` |
| trigger:shrinkmax_2d | 9 | val_total_mse | 1.9040163e-07 | `{"normalizer": "shrinkmax_learnable", "init_beta": 0.5, "init_alpha": 1.5, "init_tau": null, "h": 1.0}` |
| trigger:shrinkmax_fixed | 12 | val_total_mse | 2.2802181e-07 | `{"normalizer": "shrinkmax_fixed", "init_beta": 0.5, "init_alpha": 1.5, "init_tau": null, "h": 1.0}` |
| trigger:tsallis1d_temp | 9 | val_total_mse | 3.1594465e-07 | `{"normalizer": "tsallis1d_temp", "init_beta": null, "init_alpha": 0.75, "init_tau": 2.0, "h": 0.5}` |
| tsf_PatchTST_ETTh2_H336:shrinkmax_2d | 9 | best_vali_loss | 0.4119133 | `{"normalizer": "shrinkmax_learnable", "init_beta": 0.5, "init_alpha": 1.5, "init_tau": 1.0, "h": 1.0}` |
| tsf_PatchTST_ETTh2_H336:shrinkmax_fixed | 12 | best_vali_loss | 0.4079885 | `{"normalizer": "shrinkmax", "init_beta": 0.75, "init_alpha": 2.0, "init_tau": 1.0, "h": 1.0}` |
| tsf_PatchTST_ETTh2_H336:tsallis1d_temp | 9 | best_vali_loss | 0.4075776 | `{"normalizer": "tsallis1d_temp", "init_beta": 0.5, "init_alpha": 1.5, "init_tau": 0.5, "h": 0.25}` |
| tsf_TimeBridge_ETTh1_H96:shrinkmax_2d | 9 | best_vali_loss | 0.7025996 | `{"normalizer": "shrinkmax_learnable", "init_beta": 0.5, "init_alpha": 1.5, "init_tau": 1.0, "h": 1.0}` |
| tsf_TimeBridge_ETTh1_H96:shrinkmax_fixed | 12 | best_vali_loss | 0.6989803 | `{"normalizer": "shrinkmax", "init_beta": 0.75, "init_alpha": 2.0, "init_tau": 1.0, "h": 0.25}` |
| tsf_TimeBridge_ETTh1_H96:tsallis1d_temp | 9 | best_vali_loss | 0.6935441 | `{"normalizer": "tsallis1d_temp", "init_beta": 0.5, "init_alpha": 1.0, "init_tau": 0.5, "h": 0.25}` |
| tsf_Transformer_ETTh2_H336:shrinkmax_2d | 9 | best_vali_loss | 0.9308895 | `{"normalizer": "shrinkmax_learnable", "init_beta": 0.5, "init_alpha": 1.5, "init_tau": 1.0, "h": 0.5}` |
| tsf_Transformer_ETTh2_H336:shrinkmax_fixed | 12 | best_vali_loss | 0.9101306 | `{"normalizer": "shrinkmax", "init_beta": 0.5, "init_alpha": 1.0, "init_tau": 1.0, "h": 0.25}` |
| tsf_Transformer_ETTh2_H336:tsallis1d_temp | 9 | best_vali_loss | 0.9018022 | `{"normalizer": "tsallis1d_temp", "init_beta": 0.5, "init_alpha": 0.75, "init_tau": 2.0, "h": 0.25}` |
