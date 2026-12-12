<!-- SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved. -->
<!-- SPDX-License-Identifier: Apache-2.0 -->

# Folded `v_b` Projection, Decode Metadata & CSA2 Compress Decode

Folds `v_b` up-projection inside sparse MLA decode, merges per-step indexer/KV metadata assembly into one launch, or fuses CSA2 pair-compression with index-K projection.

## Eligibility & Adoption Statistics

- **Eligibility Condition**: MLA / sparse MLA targets (`mla`).
- **Eligible (Architecture / Config Conditions)**: **7/13** Models (**32/49** Targets)
  - *Eligible breakdown*: `deepseek_v3` (1), `deepseek_v41` (3), `glm5_next` (4), `glm_moe_dsa` (4), `kimi_k31` (7), `kimi_k3_vl` (7), `mistral_large4` (6)
- **Adopted (Actually Used)**: **3/13** Models (**7/49** Targets) — **42.9%** of eligible models / **21.9%** of eligible targets

## Target Adoption & Active Shape Ranges

| Family | Target | Active Shape / Row Range | Implementation & Notes |
|---|---|---|---|
| `glm_moe_dsa` | `glm_5_2_nvfp4__sm_107__low_latency` | Sparse MLA generation `M <= 22` (`LATENT_MAX_TOKENS=22`, `H=4` or `8`/rank) | `sparse_mla_flash_decode.py` / `glmSparseMlaFlashDecode.cu` (`v_b` BMM folded) |
| `kimi_k31` | `kimi_k31_pro_nvfp4__sm_107__dep16`, `tep8`, `helix8` | Decode/verify batches (`next_n * heads <= 256`) | `fused_dsa_decode_metadata.py`, `rubin_fused_dsa_helix_decode_metadata.py` |
| `deepseek_v41` | `flash_nvfp4__sm_103__dep2` | Index-owner decode/context boundary (`_PAGED_MAX_ROWS=4096`) | `csa2_compress_decode.py` (state update + pair pool + RMSNorm + index-K proj + store) & `csa2_swa_slots.py` |
| `deepseek_v41` | `flash_nvfp4__sm_103__dep`, `tep8_moe_tp4_ep2` | Decode steps (`step.n <= 4096`), CSA2 inverse-RoPE O-projection | `csa2_o_projection.py` (inverse RoPE + grouped O-A/O-B with single quant), `csa2_store_rows.py` |
