<!-- SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved. -->
<!-- SPDX-License-Identifier: Apache-2.0 -->

# MoE — Memory Access Pattern Optimization

- **Rubin SM107 Dual-Die Expert Placement & Split-N Sharding**:
  - `kimi_k31` (`rubin_die_locality.py`, `rubin_fc12_claim.py`) & `kimi_k3_vl` (`die_locality.py`, `fc12.py`): place experts in alternating die order (`SM -> die` lookup) and match scheduler claims to die-local weights.
  - `minimax_m3` (`local_moe/local_plan.py`, `local_moe/m31_local_moe_kernel.py`, `tp4c1/expert_shards.py`): shards routed expert weights split-N across the two uGPU dies into die-local memory pools so each die streams from local HBM.
- **Selective Output Row Zeroing & Segmented Quantization**:
  - `kimi_k31` (`rubin_moe_zero_rows.py`, `rubin_moe_output_memset.py`) & `glm_moe_dsa` (`moe_frontend_zero.py`, `cute_dsl_moe_zero.py`): zero only the active rank's or active routed tokens' buffer slice before `scatter_add`.
  - `glm_moe_dsa/sm_103__tep4` (`moe_prefill_quantize_segmented.py`): prefill quantization with disjoint CTA-owned row segments to eliminate atomic contention.
- **Bucketed & Contiguous Layout Alignment**:
  - `deepseek_v41/dep` (`megamoe_workspace.py`), `kimi_k31/dep16` (`rubin_megamoe.py`), `glm_moe_dsa/ht` (`constants.py`): align symmetric MegaMoE bucket workspaces per `M` bucket.
  - `glm_moe_dsa/sm_103__tep4` (`moe_fc1_kblock.py`, `moe_prefill_nvfp4_gg2.py`): k-block FC1 layout and compact M128 prefill tile alignment; `qwen4_exp` (`moe_tpb_decode__decode.py`) tiles over 128-row intermediate blocks.
- **Linear Scale Consumer Contract**:
  - `glm_moe_dsa/sm_107__low_latency` (`pre_moe_fp4_linear.py`) & `cute_dsl_moe_quantize_nvfp4.py`: emits linear E4M3 NVFP4 scales instead of 128x4 swizzled scales where downstream low-latency MoE expects linear scales.
