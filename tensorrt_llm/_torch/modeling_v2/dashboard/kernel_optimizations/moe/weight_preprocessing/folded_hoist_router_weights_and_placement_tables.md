<!-- SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved. -->
<!-- SPDX-License-Identifier: Apache-2.0 -->

# Folded Hoist Router Weights & Static Placement Tables

Folds post-attention RMSNorm weights together with hoisted MoE router weights, or builds static/warmup EPLB expert-to-slot placement tables ahead of serving.

## Target Adoption & Active Shape Ranges

| Family | Target | Active Shape / Row Range | Implementation & Notes |
|---|---|---|---|
| `minimax_m3` | `minimax_m3_1_flash_nvfp4__sm_107__tp4` | `TP4WC_HOIST_ROWS = 8` | `hoist/tp4c1/kernels/moe/engine/router_hoist_weights.py` (folded norm + router weights & route-line layouts) |
| `deepseek_v41` | `flash_nvfp4__sm_103__dep` | Generation DEP (`M <= 8192`) | `megamoe_expert_slots.py` + `megamoe_placement.py` (MegaMoE static EPLB placement rewrites) |
| `kimi_k31` | `kimi_k31_pro_mxfp4__sm_103__dep` | Generation DEP16 (`M <= 256`) | `expert_placement.py` (static EP slot mapping) |
| `deepseek_v3` | `r1_0528_nvfp4__sm_10x__default` | All MoE layers (including MTP) | `catalog/moe/eplb.py` (`static` & `online` EPLB slot layout registration) |
