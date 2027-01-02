<!-- SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved. -->
<!-- SPDX-License-Identifier: Apache-2.0 -->

# Communication-Compute Fusion

## Introduction

Fuses TP/SP all-reduce or all-gather collectives (Lamport, Multimem, MNNVL, or IPC) directly with residual add, RMSNorm, Sinkhorn/mHC boundaries, or attention-residual updates.

## Adoption Statistics

- **Models**: 10/13 (76.9%)
- **Targets**: 33/49 (67.3%)
- **Score**: 1.443

### Adopted By

| Family | Target | Target Role | Routed When |
|---|---|---|---|
| `deepseek_v3` | `r1_0528_nvfp4__sm_10x__default` | Adaptive DeepSeek-R1-0528 server (`RESIDUAL_RMS_NORM` / MNNVL) | `sm_100`/`sm_103`, `shape=(61,7168,256,1536)`, FP8 KV, `_DEFAULT_LAYOUTS` |
| `deepseek_v41` | `flash_nvfp4__sm_103__dep` | DEP8/DEP32 gen server (`hc_mega_boundary` / AR+norm fusion) | `sm_103`, NVFP4 experts, FP8 KV, `csa2`, `adp=True, world=8/32` |
| `deepseek_v41` | `flash_nvfp4__sm_103__tep8_moe_tp4_ep2` | TEP8 gen server | `sm_103`, NVFP4 experts, FP8 KV, `csa2`, `tp=8, adp=False, moe=(4,2)` |
| `glm5_next` | `glm_5_3_flash_fp8__sm_10x__tp4` | Block-FP8 TP4 server (`mhc_ar_boundary` Lamport AR + mHC + RMSNorm) | `sm_100`/`sm_103`, `FP8_BLOCK_SCALES`, TP4/TEP4 |
| `glm5_next` | `glm_5_3_flash_nvfp4__sm_10x__tp4` | NVFP4 TP4 C++ `StepProgram` (`allreduce.cu` fused Lamport AR + norm) | `sm_100`/`sm_103`, NVFP4, TP4/TEP4, BF16 KV, `tokens_per_block=64` |
| `glm_moe_dsa` | `glm_5_2_nvfp4__sm_103__tep4` | SM103 TEP4 server (`RESIDUAL_RMS_NORM`) | `sm_103`, `tep4`, FP8 KV, MTP-Eagle `1/3/5` or `None` |
| `glm_moe_dsa` | `glm_5_2_nvfp4__sm_103__tp8` | SM103 TP8 server (`post_attention_hop`, `post_moe_hop`) | `sm_103`, `tp8`, `_TP8_PATTERN`, FP8 KV, MTP-Eagle `5` |
| `glm_moe_dsa` | `glm_5_2_nvfp4__sm_107__high_throughput` | SM107 DEP4/DEP16 server (`RESIDUAL_RMS_NORM`) | `sm_107`, `adp=True, world=4/16`, NVFP4 KV, `MEGAMOE_CUTEDSL` |
| `glm_moe_dsa` | `glm_5_2_nvfp4__sm_107__low_latency` | SM107 pure-TP server (`glmIntraNodeReduce` + `RESIDUAL_RMS_NORM`) | `sm_107`, `pure_tp` (4/8/16), FP8 KV, MTP-Eagle or `None` |
| `gpt_oss` | `gpt_oss_120b__sm_10x__default` | Adaptive GPT-OSS-120B server (`RESIDUAL_RMS_NORM`) | `sm_100`/`sm_103`, `shape=(36,2880,128)`, `spec=None`, measured layouts |
| `kimi_k31` | `kimi_k31_pro_mxfp4__sm_103__tep` | SM103 MXFP4 TEP8/16/32 perf server (`RESIDUAL_RMS_NORM`) | `sm_103`, MXFP4, `_SM103_TEP_LAYOUTS`, FP8 KV |
| `kimi_k3_vl` | `kimi_k3_mxfp4__sm_100__tp16_moetp16ep1` | SM100 MXFP4 TP16 MoE TP16 server (`mnnvlAllreduceAttnRes`) | `sm_100`, MXFP4, `tp=16, moe=(16,1), spec=None` |
| `kimi_k3_vl` | `kimi_k3_mxfp4__sm_100__tp16_moetp4ep4` | SM100 MXFP4 TP16 MoE TP4xEP4 server (`mnnvlAllreduceAttnRes`) | `sm_100`, MXFP4, `tp=16, moe=(4,4)` |
| `kimi_k3_vl` | `kimi_k3_nvfp4__sm_107__tp1` | SM107 DWDP context server (`k3_attn_res` / MNNVL path) | `sm_107`, `world=1, CUTEDSL`, `dwdp_config` set |
| `kimi_k3_vl` | `kimi_k3_nvfp4__sm_107__dep16` | SM107 DEP16 gen server (`k3_attn_res` comm-compute path) | `sm_107`, `dep16`, `MEGAMOE_CUTEDSL` |
| `kimi_k3_vl` | `kimi_k3_nvfp4__sm_107__helix8_moeep8` | SM107 Helix CP8 EP8 gen server (`k3_attn_res_lamport`) | `sm_107`, `helix, cp=8, moe=(1,8), CUTEDSL_FC12` |
| `kimi_k3_vl` | `kimi_k3_nvfp4__sm_107__helix8_moetp2ep4` | SM107 Helix CP8 TP2xEP4 gen server (`k3_attn_res_lamport`) | `sm_107`, `helix, cp=8, moe=(2,4), CUTEDSL_FC12` |
| `kimi_k3_vl` | `kimi_k3_nvfp4__sm_107__helix16_moetp16ep1` | SM107 ULL Helix CP16 gen server (`k3_attn_res_lamport_ull`) | `sm_107`, `helix, cp=16, moe=(16,1), fifo_version==2` |
| `minimax_m3` | `minimax_m3_nvfp4__sm_103__tp4` | SM103 MiniMax-M3 TP4 server (`m3_mc_allreduce_norm`) | `sm_103`, M3 `MIXED_PRECISION`, `tp=4` |
| `minimax_m3` | `minimax_m3_nvfp4__sm_103__tp8` | SM103 MiniMax-M3 TP8 server | `sm_103`, M3 `MIXED_PRECISION`, `tp=8` |
| `minimax_m3` | `minimax_m3_nvfp4__sm_107__tp2` | SM107 MiniMax-M3 TP2 server | `sm_107`, M3 `MIXED_PRECISION`, `tp=2` |
| `minimax_m3` | `minimax_m3_nvfp4__sm_107__tp4` | SM107 MiniMax-M3 TP4 server | `sm_107`, M3 `MIXED_PRECISION`, `tp=4` |
| `minimax_m3` | `minimax_m3_nvfp4__sm_107__tp8` | SM107 MiniMax-M3 TP8 server | `sm_107`, M3 `MIXED_PRECISION`, `tp=8` |
| `minimax_m3` | `minimax_m3_1_flash_nvfp4__sm_107__tp2` | SM107 M3.1-Flash TP2 server (`m31_tp2ctx_ipc` + `m31_allreduce`) | `sm_107`, M3.1, `tp=2` |
| `minimax_m3` | `minimax_m3_1_flash_nvfp4__sm_107__tp4` | SM107 M3.1-Flash TP4 server | `sm_107`, M3.1, `tp=4` |
| `minimax_m3` | `minimax_m3_1_flash_nvfp4__sm_107__tp8` | SM107 M3.1-Flash TP8 server | `sm_107`, M3.1, `tp=8` |
| `minimax_m3` | `minimax_m3_1_flash_nvfp4__sm_107__tp2ctx` | SM107 M3.1-Flash TP2 context server (`m31_tp2ctx_ipc`) | `sm_107`, M3.1, `tp2ctx` |
| `minimax_m3` | `minimax_m3_1_flash_nvfp4__sm_107__dep2ctx` | SM107 M3.1-Flash DEP2 context server | `sm_107`, M3.1, `dep2ctx` |
| `mistral_large4` | `mistral_large_4_nvfp4__sm_103__tep` | SM103 TEP4/TEP8 server (`cute_dsl_allreduce_add_rmsnorm`) | `sm_103`, `world=4/8, tep` |
| `mistral_large4` | `mistral_large_4_nvfp4__sm_103__tp` | SM103 TP4/TP8 server (`cute_dsl_allreduce_add_rmsnorm`) | `sm_103`, `world=4/8, tp` |
| `mistral_large4` | `mistral_large_4_nvfp4__sm_107__tep` | SM107 TEP4/TEP8 server (`cute_dsl_allreduce_add_rmsnorm`) | `sm_107`, `world=4/8, tep` |
| `mistral_large4` | `mistral_large_4_nvfp4__sm_107__tp` | SM107 TP4/TP8 server (`cute_dsl_allreduce_add_rmsnorm`) | `sm_107`, `world=4/8, tp` |
| `qwen4_exp` | `qwen3_8_flash_next_fp8__sm_10x__default` | Block-FP8 Qwen3.8-Flash-Next server (`hcAllreduceInjectNorm`) | `sm_10x`, `FP8_BLOCK_SCALES`, `_LAYOUTS` or `dep8` |

## Implementation Differences

- **Catalog `RESIDUAL_RMS_NORM` / `MNNVLAllReduce`**: used by `deepseek_v3`, `gpt_oss`, and `kimi_k31/tep`.
- **Custom Lamport / Multimem + complex boundary kernels**: `glm5_next/tp4` fuses Lamport all-reduce + mHC Sinkhorn + RMSNorm (`mhc_ar_boundary`); `mistral_large4` fuses one/two-shot Lamport AR + residual + RMSNorm + optional FP8 quant (`cute_dsl_allreduce_add_rmsnorm`); `kimi_k3_vl` fuses MNNVL all-reduce + AttnRes (`mnnvlAllreduceAttnRes`, `k3_attn_res_lamport`); `minimax_m3` fuses AR + residual + RMSNorm + MXFP8 prequant (`m3_mc_allreduce_norm`, `m31_tp2ctx_ipc`).
