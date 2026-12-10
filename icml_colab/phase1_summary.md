# Shrinkmax ICML Phase I Operational Summary

- **Colab CLI**: `google-colab-cli v0.8.1`, unified ADC authentication (`colab --auth=adc`).
- **Supported GPU Tiers**: `G4` (96GB Blackwell, ~6.7–8.9 CU/hr), `H100` (80GB), `A100` (40/80GB, observed 12.32 CU/hr on 40GB), `L4` (22.5GB Ada, observed 2.73 CU/hr), `T4` (15GB).
- **CLI Operational Rules**:
  - Long training runs MUST be launched **detached** (`colab_ops.launch_remote_batch_detached`) so the Jupyter kernel remains IDLE; synchronous `colab exec` deadlocks on transient websocket drops (`Connection was lost`) or 1800s iopub silences.
  - Files >35MB (e.g., LM `.pt` checkpoints) MUST be split into `<=35MB` chunks (`colab_ops.sync_results_from_remote`) to avoid Colab proxy `IncompleteRead` drops.
  - Allocation 503/capacity stockouts cascade down the GPU tier preference list and apply compliant jittered backoff (`120s -> 300s -> 600s -> 900s`).
  - External orphan sessions (`[?]`) belonging to other projects are strictly untouched.
- **CU Accounting**:
  - Project cumulative baseline (`icml_colab/cu_ledger.json`): `1022.94 CU` initial, `500.00 CU` hard cap (`450 CU` primary + `50 CU` elastic, hard floor `522.94 CU`).
  - Independent Round-2 takeover ledger (`icml_colab/round2_cu_ledger.json`): `946.71 CU` at `2026-12-10T13:37:00Z`, enforcing the stricter `522.94 CU` floor so neither round nor cumulative spend exceeds `500 CU`.
- **VRAM-Maximizing Task-to-GPU Mapping**:
  - **Time-Series (`WS3-TSF`, `WS4`, `WS7-TSF`, `WS8-TSF`, `PEMS04`)** on `L4` (`2.73 CU/hr`, 22.5 GiB): homogeneous backbone batches — `TimeBridge`/`PatchTST` (`0.15–0.31 GiB/proc`, `K=12..16`), `Transformer` (`2.91 GiB/proc`, `K=5..6` -> ~17.5 GiB / 78% VRAM), `PEMS04` (`K=4..6`).
  - **Causal LM (`WS3-LM51M`, `WS5`, `WS7-LM`, `WS6 124M`)** preferring `G4` (96GB Blackwell) -> `H100` (80GB) -> `A100` -> `L4`: separate Fast non-Shrinkmax vs Shrinkmax batches, scaling `micro_batch / grad_accum` (strictly preserving `eff_batch = 64` = `32,768 tok/step`) to pack 72–82% VRAM cleanly.
- **Verified Scripts**:
  - `icml_colab/colab_ops.py` (detached launch, non-blocking poll, incremental merge, chunked checkpoint & resume sync, error-classified backoff)
  - `icml_colab/tsf_controller.py` (detached TSF pipeline)
  - `icml_colab/lm_controller.py` (detached LM pipeline)
  - `icml_colab/build_deliverables.py` (automated tables, checkpoint registry, zero-test-leakage audit, CU report)
