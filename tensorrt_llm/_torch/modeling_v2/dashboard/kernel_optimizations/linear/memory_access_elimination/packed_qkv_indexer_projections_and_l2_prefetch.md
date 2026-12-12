<!-- SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved. -->
<!-- SPDX-License-Identifier: Apache-2.0 -->

# Multi-Output Projection Packing & Weight-Byte L2 Prefetch

Reads input activations once for multiple projections (`qkva + wk + wp`, `q_b + wq_b`) and issues explicit L2 weight prefetches to raise cache hit rates on decode linear weights.

## Target Adoption & Active Shape Ranges

| Family | Target | Active Shape / Row Range | Implementation & Notes |
|---|---|---|---|
| `glm_moe_dsa` | `glm_5_2_nvfp4__sm_103__tep4` | Decode `M <= 64`, large-decode `m64_n2624_k6144` L2 prefetch | `cute_dsl_qkva_ix_fold.py`, `cute_dsl_q_b_ix_wq_b.py`, `self_attn_kv_a_proj_with_mqa_*_l2prefetch.py` |
| `glm_moe_dsa` | `glm_5_2_nvfp4__sm_103__tp8`, `sm_107__low_latency` | Decode `NATIVE_MAX_TOKENS=8` (`low_latency`), `tp8` `M <= 16` | `fused_a_gemm.py`, `fused_kv_indexer_projection/`, `attention_output_tail/prefetch.py` |
| `kimi_k31` | `dep16`, `tep8`, `helix8`, `sm_103__dep`, `tep` | `M <= 32` (`low_m_plans`), `KDA` prefetch `<= _KDA_PREFETCH_ROWS` | `rubin_l2_prefetch.py`, `dsa_packed_proj.py` |
| `kimi_k3_vl` | `helix8_moeep8`, `helix8_moetp2ep4`, `helix16` | `M <= 16` (`_KDA_L2_PREFETCH_MAX_ROWS=16`) & persistent warp-table prefetcher | `k3_l2_prefetch.py`, `k3r_common/ull/prefetch.py` |
| `glm5_next` | `glm_5_3_flash_nvfp4__sm_10x__tp4` | KDA L2 prefetch `13 <= T <= 32` (`kL2pfKdaMinTokens=13..32`) | `csrc/step.cpp` L2 prefetch schedule |
