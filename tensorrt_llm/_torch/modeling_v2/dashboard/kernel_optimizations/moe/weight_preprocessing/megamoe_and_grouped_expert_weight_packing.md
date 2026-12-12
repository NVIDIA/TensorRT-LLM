<!-- SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved. -->
<!-- SPDX-License-Identifier: Apache-2.0 -->

# MegaMoE & Grouped-Expert Weight / Scale Packing

Pre-packs routed experts, MXFP8 shared experts, and `SFA_BULK` scale images into exact kernel-native layouts during `load_weights` / `post_load_weights`.

## Target Adoption & Active Shape Ranges

| Family | Target | Active Shape / Row Range | Implementation & Notes |
|---|---|---|---|
| `deepseek_v41` | `flash_nvfp4__sm_103__dep` | MegaMoE DEP generation (`M <= 8192`) | `megamoe_pack_experts.py` + `megamoe_shared_expert.py` (packs shared expert as extra MegaMoE MXFP8 tiles) |
| `kimi_k31` | `kimi_k31_pro_mxfp4__sm_103__dep`, `tep`, `default` | All MXFP4 routed calls | `mxfp4_expert_pack.py` (TRTLLM-Gen `MXFP4 x MXFP8` runner layout) |
| `minimax_m3` | `m3_1_flash_*` (`tp2`, `tp4`, `tp8`), `m3_*` (`sm_107`) | Decode `m3_moe` (`M=1..13`), `tp4c1` `M=8` | `m31_moe_sfa_image.py` (`SFA_BULK` FC1 scale image) + `tp4c1/expert_shards.py` (uGPU split-N pools) |
| `glm_moe_dsa` | `glm_5_2_nvfp4__sm_103__tep4` | Decode `M <= 64` & prefill `65..8192` | `moe_fc1_kblock.py` |
| `kimi_k3_vl` | `kimi_k3_nvfp4__sm_107__*` | All routed NVFP4 / `ull` steps | `ull/experts.py` / `weights.py` |
