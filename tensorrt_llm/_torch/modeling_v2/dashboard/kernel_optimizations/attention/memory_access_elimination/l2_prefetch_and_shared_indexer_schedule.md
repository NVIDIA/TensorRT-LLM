<!-- SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved. -->
<!-- SPDX-License-Identifier: Apache-2.0 -->

# Index-K L2 Prefetch & Shared Consumer Schedule

Boosts L2 cache hit rate on paged KV / index-K reads and computes DeepGEMM/sparse metadata schedules once per step across consumer layers.

## Eligibility & Adoption Statistics

### Item 1: Index-K / Attention Weight L2 Prefetch

- **Eligibility Condition**: Decode/prefill targets reading paged index-K or dense/KDA projection weights (`sparse_idx` or `kda`).
- **Eligible (Architecture / Config Conditions)**: **8/13** Models (**44/49** Targets)
- **Adopted (Actually Used)**: **3/13** Models (**4/49** Targets) — **37.5%** of eligible models / **9.1%** of eligible targets (`minimax_m3_1/dep` [1], `glm_moe_dsa/sm_103__tp8` [1], `kimi_k3_vl/helix8` [2])

### Item 2: Shared Cross-Layer Indexer Schedule (`csa2_consumer_schedule`)

- **Eligibility Condition**: Multi-layer sparse-indexer models (`sparse_idx`).
- **Eligible (Architecture / Config Conditions)**: **7/13** Models (**37/49** Targets) — `deepseek_v41` (3), `glm5_next` (4), `glm_moe_dsa` (4), `kimi_k31` (7), `minimax_m3` (11), `mistral_large4` (6), `qwen4_exp` (2)
- **Adopted (Actually Used)**: **1/13** Models (**3/49** Targets) — **14.3%** of eligible models / **8.1%** of eligible targets (`deepseek_v41` all 3 targets)

## Target Adoption & Active Shape Ranges

| Family | Target | Active Shape / Row Range | Implementation & Notes |
|---|---|---|---|
| `minimax_m3` | `minimax_m3_1_flash_nvfp4__sm_107__dep` | Decode generation steps | `idx_pdl.py` (L2-prefetches 6 index-K pages before PDL wait) |
| `deepseek_v41` | `flash_nvfp4__sm_103__dep`, `dep2`, `tep8_moe_tp4_ep2` | Decode/context steps (`step.n <= _PAGED_MAX_ROWS=4096`) | `csa2_consumer_schedule.py` + `csa2_logits_schedule.py` (computes schedule once per step across all consumer layers) |
| `glm_moe_dsa` | `glm_5_2_nvfp4__sm_103__tp8` | Decode attention-output tail steps | `attention_output_tail/prefetch.py` (off-path L2 weight prefetch) |
| `kimi_k3_vl` | `kimi_k3_nvfp4__sm_107__helix8_moeep8`, `helix8_moetp2ep4` | KDA low-M steps `M <= 16` (`_KDA_L2_PREFETCH_MAX_ROWS=16`) | `k3_l2_prefetch.py` / `ull/prefetch.py` |
