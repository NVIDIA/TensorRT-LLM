<!-- SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved. -->
<!-- SPDX-License-Identifier: Apache-2.0 -->

# MoE Finalize / Post-Attention Multi-Stage Megakernels

## Introduction

Collapses multiple consecutive operations—such as attention output projection + all-reduce + norm + router, or MoE finalize + shared-expert add + all-reduce + residual/RMSNorm (+ next-layer quant)—into single mega-launches.

## Adoption Statistics

- **Models**: 5/13 (38.5%)
- **Targets**: 17/49 (34.7%)
- **Score**: 0.732

### Adopted By

| Family | Target | Target Role | Routed When |
|---|---|---|---|
| `glm_moe_dsa` | `glm_5_2_nvfp4__sm_103__tp8` | SM103 TP8 server (`post_attention_hop`, `post_moe_hop`) | `sm_103`, `tp8`, `_TP8_PATTERN`, FP8 KV, MTP-Eagle `5` |
| `glm_moe_dsa` | `glm_5_2_nvfp4__sm_107__low_latency` | SM107 pure-TP low-latency server (`glmMegakernel`) | `sm_107`, `pure_tp` (4/8/16), FP8 KV, MTP-Eagle or `None` |
| `kimi_k31` | `kimi_k31_pro_nvfp4__sm_107__dep16` | SM107 NVFP4 DEP16 server (`rubin_latent_ar_norm`) | `sm_107`, NVFP4, `dep16`, `tokens_per_block=64`, FP8 KV, DFlash2 `3..7` or `None` |
| `kimi_k31` | `kimi_k31_pro_nvfp4__sm_107__helix8` | SM107 NVFP4 Helix CP8 gen server (`rubin_latent_ar_norm`) | `sm_107`, NVFP4, `helix8`, disagg gen, reuse off |
| `kimi_k31` | `kimi_k31_pro_nvfp4__sm_107__tep8` | SM107 NVFP4 TEP8 server (`rubin_latent_ar_norm`) | `sm_107`, NVFP4, `tep8`, `tokens_per_block=64`, FP8 KV |
| `kimi_k3_vl` | `kimi_k3_mxfp4__sm_100__tp16_moetp16ep1` | SM100 MXFP4 TP16 MoE TP16 server (`k3_latent_reduce`) | `sm_100`, MXFP4, `tp=16, moe=(16,1), spec=None` |
| `kimi_k3_vl` | `kimi_k3_mxfp4__sm_100__tp16_moetp4ep4` | SM100 MXFP4 TP16 MoE TP4xEP4 server (`k3_latent_reduce`) | `sm_100`, MXFP4, `tp=16, moe=(4,4)` |
| `minimax_m3` | `minimax_m3_nvfp4__sm_103__tp4` | SM103 MiniMax-M3 TP4 server (`m3_mc_finalize_allreduce_norm`) | `sm_103`, M3 `MIXED_PRECISION`, `tp=4` |
| `minimax_m3` | `minimax_m3_nvfp4__sm_103__tp8` | SM103 MiniMax-M3 TP8 server (`m3_mc_finalize_allreduce_norm`) | `sm_103`, M3 `MIXED_PRECISION`, `tp=8` |
| `minimax_m3` | `minimax_m3_nvfp4__sm_107__tp2` | SM107 MiniMax-M3 TP2 server (`m3_mc_finalize_allreduce_norm`) | `sm_107`, M3 `MIXED_PRECISION`, `tp=2` |
| `minimax_m3` | `minimax_m3_nvfp4__sm_107__tp4` | SM107 MiniMax-M3 TP4 server (`m3_mc_finalize_allreduce_norm`) | `sm_107`, M3 `MIXED_PRECISION`, `tp=4` |
| `minimax_m3` | `minimax_m3_nvfp4__sm_107__tp8` | SM107 MiniMax-M3 TP8 server (`m3_mc_finalize_allreduce_norm`) | `sm_107`, M3 `MIXED_PRECISION`, `tp=8` |
| `minimax_m3` | `minimax_m3_1_flash_nvfp4__sm_107__tp2` | SM107 M3.1-Flash TP2 server (`tailGlueOp`) | `sm_107`, M3.1, `tp=2` |
| `minimax_m3` | `minimax_m3_1_flash_nvfp4__sm_107__tp4` | SM107 M3.1-Flash TP4 server (`tailGlueOp`) | `sm_107`, M3.1, `tp=4` |
| `minimax_m3` | `minimax_m3_1_flash_nvfp4__sm_107__tp8` | SM107 M3.1-Flash TP8 server (`tailGlueOp`) | `sm_107`, M3.1, `tp=8` |
| `minimax_m3` | `minimax_m3_1_flash_nvfp4__sm_107__dep` | SM107 M3.1-Flash DEP4/8/16 gen server (`megamoe_topk_reduce_add_rmsnorm`) | `sm_107`, M3.1, `dep` (4/8/16) |
| `qwen4_exp` | `qwen3_8_flash_next_nvfp4__sm_10x__default` | NVFP4 adaptive server (`moe_fold` grouped GEMM + finalize on TP1) | `sm_10x`, NVFP4, `_LAYOUTS` or `dep8` (megakernel active on `tp1`) |

## Implementation Differences

- **Post-attention to MoE router** (`glm_moe_dsa`): `sm_103__tp8` (`post_attention_hop`, `post_moe_hop`) and `sm_107__low_latency` (`glmMegakernel`) span projection, collective, norm, and routing.
- **MoE tail megakernels** (`minimax_m3`): 8 non-`ctx` TP targets fuse routed finalize + shared expert + Lamport AR + residual + RMSNorm + optional QKV prequant (`m3_mc_finalize_allreduce_norm`, `tailGlueOp`); `m3_1/dep` uses `megamoe_topk_reduce_add_rmsnorm`.
- **Latent / single-rank MoE finalize** (`kimi_k3_vl/sm_100`, `kimi_k31/sm_107`, `qwen4_exp/nvfp4`): fuse latent MoE reduce + norm (`k3_latent_reduce`, `rubin_latent_ar_norm`) or grouped GEMM + finalize (`moe_fold`).
