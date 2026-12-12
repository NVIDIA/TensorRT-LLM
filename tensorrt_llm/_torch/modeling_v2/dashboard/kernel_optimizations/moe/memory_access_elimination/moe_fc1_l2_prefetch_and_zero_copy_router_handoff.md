<!-- SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved. -->
<!-- SPDX-License-Identifier: Apache-2.0 -->

# FC1 Weight L2 Prefetch & Zero-Copy Router / Handoff Buffers

Prefetches routed-expert FC1 weights into L2 cache ahead of grouped GEMMs, or passes router inputs / NVFP4 activations through existing resident buffers without extra replication or copies.

## Target Adoption & Active Shape Ranges

| Family | Target | Active Shape / Row Range | Implementation & Notes |
|---|---|---|---|
| `glm_moe_dsa` | `glm_5_2_nvfp4__sm_103__tep4`, `sm_103__tp8` | Decode (`M <= 64` in `tep4`, `M <= 16` in `tp8` cross-layer) | `cute_dsl_moe_l2_prefetch.py`, `moe_decode_l2_prefetch.py`, `cross_layer_expert_prefetch/` |
| `minimax_m3` | `minimax_m3_1_flash_nvfp4__sm_107__dep`, `tp4`, `tp2ctx`, `dep2ctx` | `dep`: all decode router calls; `tp4`: `M=8` `x4_bufs` handoff; `tp2ctx`: prefill `M >= 4097` (`TP2CTX_SP_LOGITS`) | `router_operand.py`, `router_split.py`, `tp4c1/post_nvfp4_handoff.py` |
