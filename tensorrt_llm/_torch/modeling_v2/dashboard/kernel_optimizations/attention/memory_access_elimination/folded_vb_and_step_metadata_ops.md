<!-- SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved. -->
<!-- SPDX-License-Identifier: Apache-2.0 -->

# Folded `v_b` Projection, Decode Metadata & CSA2 Compress Decode

Folds `v_b` up-projection inside sparse MLA decode, merges per-step indexer/KV metadata assembly into one launch, or fuses CSA2 pair-compression with index-K projection.

## Eligibility & Adoption Statistics

- **Governing Hardware Principle & Dimensions**: Fuses `v_b` latent expansion into `o_proj`, eliminates intermediate per-step Python metadata ops, or compresses index-owner states in 1 launch. (*Tracked dimensions*: `M`, `MLA Absorbed O-Proj`)
- **Eligibility Condition**: MLA model targets (`mla`).
- **Eligible (Architecture / Config Conditions)**: **7/13** Models (**32/49** Targets)
  - *Eligible breakdown*: `deepseek_v3` (1), `deepseek_v41` (3), `glm5_next` (4), `glm_moe_dsa` (4), `kimi_k31` (7), `kimi_k3_vl` (7), `mistral_large4` (6)
- **Adopted (Actually Used)**: **3/13** Models (**7/49** Targets) — **42.9%** of eligible models / **21.9%** of eligible targets

**Observed Adoption by `M` Regime** (`Targets (Models)`):

| `M = 1..8` | `M = 9..32` | `M = 33..64` | `M = 65..512` | `M > 512` |
|---|---|---|---|---|
| 7 (3) | 7 (3) | 6 (2) | 4 (2) | 1 (1) |

- **Stratified by Architecture**: `SM100`: **0/9** | `SM103`: **3/15** | `SM107`: **4/15** | `SM120`: **0/0**
- **Observed Alternative Paths (Non-Adopted Eligible Targets)**: Separate `v_b` BMM (`bmm_out`) + host Python metadata prep (**25**)
- **Observed Hardware Constraints & Measured Caveats**:
  - `glm_moe_dsa/ll`: `LATENT_MAX_TOKENS = 22`; `deepseek_v41`: `_PAGED_MAX_ROWS = 4096`.

## Performance Gain Hypothesis & Resource Trade-offs

- **Performance Gain Hypothesis**:
  - **Eliminates Separate `v_b` BMM & Python Metadata Launches**: Folding `v_b` into `o_proj` removes a full `[M, H, 512]` BMM + HBM pass at `M <= 22`; fusing step metadata ops cuts host-CPU launch gaps.
- **Limitations, Resource Costs & Prerequisites**:
  - **Increased `o_proj` Weight/Compute & Low-M Cap**: Absorbing `v_b` into `o_proj` grows projection size once `M` rises (`LATENT_MAX_TOKENS = 22`).
- **Composable With**: `Fused QK-Norm+RoPE+Append`, `Absorbed MLA Repacking`, `Warp-Specialized Producer Phases`
- **Slot-Exclusive / Resource-Contention Conflicts**: `Slot-Exclusive`: standalone `bmm_out` (`v_b`) projection at `M > 22` (`LATENT_MAX_TOKENS`).

## Target Adoption & Active Shape Ranges

| Family | Target | Active Shape / Row Range | Implementation & Notes |
|---|---|---|---|
| `glm_moe_dsa` | `glm_5_2_nvfp4__sm_107__low_latency` | Sparse MLA generation `M <= 22` (`LATENT_MAX_TOKENS=22`, `H=4` or `8`/rank) | `sparse_mla_flash_decode.py` / `glmSparseMlaFlashDecode.cu` (`v_b` BMM folded) |
| `kimi_k31` | `kimi_k31_pro_nvfp4__sm_107__dep16`, `tep8`, `helix8` | Decode/verify batches (`next_n * heads <= 256`) | `fused_dsa_decode_metadata.py`, `rubin_fused_dsa_helix_decode_metadata.py` |
| `deepseek_v41` | `flash_nvfp4__sm_103__dep2` | Index-owner decode/context boundary (`_PAGED_MAX_ROWS=4096`) | `csa2_compress_decode.py` (state update + pair pool + RMSNorm + index-K proj + store) & `csa2_swa_slots.py` |
| `deepseek_v41` | `flash_nvfp4__sm_103__dep`, `tep8_moe_tp4_ep2` | Decode steps (`step.n <= 4096`), CSA2 inverse-RoPE O-projection | `csa2_o_projection.py` (inverse RoPE + grouped O-A/O-B with single quant), `csa2_store_rows.py` |
