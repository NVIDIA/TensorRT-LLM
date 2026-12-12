<!-- SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved. -->
<!-- SPDX-License-Identifier: Apache-2.0 -->

# Index-K L2 Prefetch & Shared Consumer Schedule

Boosts L2 cache hit rate on paged KV / index-K reads and computes DeepGEMM/sparse metadata schedules once per step across consumer layers.

## Target Adoption & Active Shape Ranges

| Family | Target | Active Shape / Row Range | Implementation & Notes |
|---|---|---|---|
| `minimax_m3` | `minimax_m3_1_flash_nvfp4__sm_107__dep` | Decode generation steps | `idx_pdl.py` (L2-prefetches 6 index-K pages before PDL wait) |
| `deepseek_v41` | `flash_nvfp4__sm_103__dep`, `dep2`, `tep8_moe_tp4_ep2` | Decode/context steps (`step.n <= _PAGED_MAX_ROWS=4096`) | `csa2_consumer_schedule.py` + `csa2_logits_schedule.py` (computes schedule once per step across all consumer layers) |
| `glm_moe_dsa` | `glm_5_2_nvfp4__sm_103__tp8` | Decode attention-output tail steps | `attention_output_tail/prefetch.py` (off-path L2 weight prefetch) |
| `kimi_k3_vl` | `kimi_k3_nvfp4__sm_107__helix8_moeep8`, `helix8_moetp2ep4` | KDA low-M steps `M <= 16` (`_KDA_L2_PREFETCH_MAX_ROWS=16`) | `k3_l2_prefetch.py` / `ull/prefetch.py` |
