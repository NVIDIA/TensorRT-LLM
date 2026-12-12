<!-- SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved. -->
<!-- SPDX-License-Identifier: Apache-2.0 -->

# Bucketed Symmetric Heaps, `moe_fc1_kblock` & Linear Scale Contract

Sizes symmetric NVLink MegaMoE buffers per token bucket, aligns FC1 k-blocks for grouped GEMMs, or keeps NVFP4 scales linear (`pre_moe_fp4_linear`) to match low-latency MoE consumers.

## Target Adoption & Active Shape Ranges

| Family | Target | Active Shape / Row Range | Implementation & Notes |
|---|---|---|---|
| `deepseek_v41` | `flash_nvfp4__sm_103__dep` | Generation DEP buckets `M <= _MOE_MAX_T=8192` | `megamoe_workspace.py` |
| `kimi_k31` | `kimi_k31_pro_nvfp4__sm_107__dep16` | Generation DEP16 bucket buffers | `rubin_megamoe.py` (`MegaMoeWorkspace`) |
| `glm_moe_dsa` | `glm_5_2_nvfp4__sm_107__high_throughput` | Generation buckets (`64/128/192`+) | `kernels/moe/constants.py` |
| `glm_moe_dsa` | `glm_5_2_nvfp4__sm_103__tep4` | Decode `M <= 64` & prefill `65..8192` | `moe_fc1_kblock.py` + `moe_prefill_nvfp4_gg2.py` (compact-M128) |
| `glm_moe_dsa` | `glm_5_2_nvfp4__sm_107__low_latency` | Decode `M <= 24` (`FUSED_ROUTER_MAX_TOKENS`) | `pre_moe_fp4_linear.py` (linear E4M3 NVFP4 scales) |
| `qwen4_exp` | `qwen3_8_flash_next_fp8__sm_10x__default` | Decode `M <= 8` (`_MOE_TPB_MAX_ROWS=8`) | `moe_tpb_decode__decode.py` (128-row intermediate block tiling) |
