<!-- SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved. -->
<!-- SPDX-License-Identifier: Apache-2.0 -->

# MoE Finalize / Post-Attention Multi-Stage Megakernels

## Introduction

Collapses multiple consecutive operations—such as attention output projection + all-reduce + norm + router, or MoE finalize + shared-expert add + all-reduce + residual/RMSNorm (+ next-layer quant)—into single mega-launches.

## Adoption Statistics

- **Models**: 5/13 (38.5%)
- **Targets**: 16/49 (32.7%)
- **Score**: 0.711
- **Adopted by**: `glm_moe_dsa` (2: `sm_103__tp8`, `sm_107__low_latency`), `kimi_k31` (3: `sm_107` targets), `kimi_k3_vl` (2: `sm_100` targets), `minimax_m3` (8 non-`ctx` TP targets + `m3_1/dep`), `qwen4_exp` (1: `nvfp4` on `tp1`).

## Implementation Differences

- **Post-attention to MoE router** (`glm_moe_dsa`): `sm_103__tp8` (`post_attention_hop`, `post_moe_hop`) and `sm_107__low_latency` (`glmMegakernel`) span projection, collective, norm, and routing.
- **MoE tail megakernels** (`minimax_m3`): 8 non-`ctx` TP targets fuse routed finalize + shared expert + Lamport AR + residual + RMSNorm + optional QKV prequant (`m3_mc_finalize_allreduce_norm`, `tailGlueOp`); `m3_1/dep` uses `megamoe_topk_reduce_add_rmsnorm`.
- **Latent / single-rank MoE finalize** (`kimi_k3_vl/sm_100`, `kimi_k31/sm_107`, `qwen4_exp/nvfp4`): fuse latent MoE reduce + norm (`k3_latent_reduce`, `rubin_latent_ar_norm`) or grouped GEMM + finalize (`moe_fold`).
