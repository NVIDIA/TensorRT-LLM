<!-- SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved. -->
<!-- SPDX-License-Identifier: Apache-2.0 -->

# 4-Token `kpool` Grouping & AOT Reverse `k2q` CSR

Organizes sparse indexer keys into 4-token pooled states (`kpool`) or ahead-of-time `q2k -> k2q` reverse CSR tables for coalesced block-sparse scoring.

## Eligibility & Adoption Statistics

- **Eligibility Condition**: Sparse-attention / indexer models (`sparse_idx`).
- **Eligible (Architecture / Config Conditions)**: **7/13** Models (**37/49** Targets)
  - *Eligible breakdown*: `deepseek_v41` (3), `glm5_next` (4), `glm_moe_dsa` (4), `kimi_k31` (7), `minimax_m3` (11), `mistral_large4` (6), `qwen4_exp` (2)
- **Adopted (Actually Used)**: **2/13** Models (**15/49** Targets) — **28.6%** of eligible models / **40.5%** of eligible targets

## Target Adoption & Active Shape Ranges

| Family | Target | Active Shape / Row Range | Implementation & Notes |
|---|---|---|---|
| `glm5_next` | `glm_5_3_flash_fp8__sm_10x__tp4`, `nvfp4_tp4`, `sm_100__default*` | All MLA tokens (`glm_kpool_index_state_dim=288`, `kpool=4`) | `kpool_update.py` + `kpool_umma.cu` (pools 4 keys per summary entry) |
| `minimax_m3` | All 6 `minimax_m3_1_flash_*` & 5 `minimax_m3_*` targets | Context prefill sparse MSA attention | `csrc/msa_aot/build_k2q_extension.py` (`build_k2q_csr.cu`) |
