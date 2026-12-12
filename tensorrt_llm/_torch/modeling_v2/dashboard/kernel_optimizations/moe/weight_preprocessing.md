<!-- SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved. -->
<!-- SPDX-License-Identifier: Apache-2.0 -->

# MoE — Weight & Scale Preprocessing

- **Load-Time NVFP4 FC1 Global Scale Folding**:
  - `deepseek_v41` (`nvfp4_fc1_scale_fold.py`), `minimax_m3` (`m31_packed_nvfp4_experts.py`), `kimi_k31`: fold separate gate (`w1`) and up (`w3`) global NVFP4 scales into a single unified FC1 scale factor at weight load time.
- **MegaMoE Expert & Shared-Expert Packing**:
  - `deepseek_v41/dep` (`megamoe_pack_experts.py`, `megamoe_shared_expert.py`): repacks routed-expert weights and scale scalars into MegaMoE bucket tensor layouts and packs the shared expert into MXFP8 extra tiles for MegaMoE at load time.
- **TRTLLM-Gen / CuTe DSL Pre-Shuffled Expert Weight Layouts & Scale Images**:
  - `kimi_k31` (`mxfp4_expert_pack.py`), `kimi_k3_vl` (`ull/experts.py`), `minimax_m3` (`m31_moe_sfa_image.py` precomputing `SFA_BULK` FC1 scale images, `tp4c1/expert_shards.py` die-split expert shards), `glm_moe_dsa` (`moe_fc1_kblock.py`).
- **Folded Router + Post-Norm Weights (`router_hoist_weights.py`)**:
  - `minimax_m3_1/tp4` (`tp4c1/kernels/moe/engine/router_hoist_weights.py`): prepares folded post-norm + router weight layouts and route-line tables for hoisted `o_proj` routing.
- **Static / Warmup Expert Slot Placement Tables**:
  - `deepseek_v41/dep` (`megamoe_expert_slots.py`, `megamoe_placement.py`), `deepseek_v3` (`eplb.py`), `kimi_k31/sm_103__dep` (`expert_placement.py`): pre-populate or warmup-rewrite expert-to-slot routing lookup tables.
