<!-- SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved. -->
<!-- SPDX-License-Identifier: Apache-2.0 -->

# Decode CUDA Graph

## Introduction

Captures pure-decode steps (`num_contexts == 0`) with static device buffers and padded batch buckets into CUDA graphs, eliminating Python/CUDA kernel-launch overhead between decode iterations.

## Adoption Statistics

- **Models**: 11/13 (84.6%)
- **Targets**: 44/49 (89.8%)
- **Score**: 1.744
- **Excluded (eager-only / context-only)**: `beam/full_model_nvfp4__sm_103__tp4`, `inkling2/inkling_2_small_nvfp4__sm_103__tep4`, `kimi_k3_vl/kimi_k3_nvfp4__sm_107__tp1`, `minimax_m3/minimax_m3_1_flash_nvfp4__sm_107__tp2ctx`, and `minimax_m3/minimax_m3_1_flash_nvfp4__sm_107__dep2ctx`.

### Adopted By

| Family | Target | Target Role | Routed When |
|---|---|---|---|
| `deepseek_v3` | `r1_0528_nvfp4__sm_10x__default` | Adaptive DeepSeek-R1-0528 NVFP4 server (`DecodeTarget` graph capture) | `sm_100`/`sm_103`, `shape=(61,7168,256,1536)`, FP8 KV, `_DEFAULT_LAYOUTS` |
| `deepseek_v41` | `flash_nvfp4__sm_103__dep` | DEP8/DEP32 gen server (`prioritize_decode_graphs=True`) | `sm_103`, NVFP4 experts, FP8 KV, `csa2`, `adp=True, world=8/32` |
| `deepseek_v41` | `flash_nvfp4__sm_103__dep2` | DEP2 context server (supports decode graph if invoked on gen batch) | `sm_103`, NVFP4 experts, FP8 KV, `csa2`, `adp=True, world=2` |
| `deepseek_v41` | `flash_nvfp4__sm_103__tep8_moe_tp4_ep2` | TEP8 gen server (`prioritize_decode_graphs=True`) | `sm_103`, NVFP4 experts, FP8 KV, `csa2`, `tp=8, adp=False, moe=(4,2)` |
| `glm5_next` | `glm_5_3_flash_fp8__sm_10x__tp4` | Block-FP8 TP4 server (`DecodeTarget` Python graph) | `sm_100`/`sm_103`, `FP8_BLOCK_SCALES`, TP4/TEP4 |
| `glm5_next` | `glm_5_3_flash_nvfp4__sm_100__default` | NVFP4 split-worker fallback | `sm_100`, NVFP4, when `tp4` & `default_mtp_fused` decline |
| `glm5_next` | `glm_5_3_flash_nvfp4__sm_100__default_mtp_fused` | NVFP4 in-forward Python MTP-Eagle server | `sm_100`, NVFP4, linear MTP-Eagle when `tp4` declines |
| `glm5_next` | `glm_5_3_flash_nvfp4__sm_10x__tp4` | NVFP4 TP4 C++ `StepProgram` server (single-call decode + MTP graph) | `sm_100`/`sm_103`, NVFP4, TP4/TEP4, BF16 KV, `tokens_per_block=64` |
| `glm_moe_dsa` | `glm_5_2_nvfp4__sm_103__tep4` | SM103 TEP4 server (`DecodeTarget` graph) | `sm_103`, `tep4`, FP8 KV, MTP-Eagle `1/3/5` or `None` |
| `glm_moe_dsa` | `glm_5_2_nvfp4__sm_103__tp8` | SM103 TP8 server (`DecodeTarget` graph) | `sm_103`, `tp8`, `_TP8_PATTERN`, FP8 KV, MTP-Eagle `5` |
| `glm_moe_dsa` | `glm_5_2_nvfp4__sm_107__high_throughput` | SM107 DEP4/DEP16 server (`DecodeTarget` graph) | `sm_107`, `adp=True, world=4/16`, NVFP4 KV, `MEGAMOE_CUTEDSL` |
| `glm_moe_dsa` | `glm_5_2_nvfp4__sm_107__low_latency` | SM107 pure-TP low-latency server (`DecodeTarget` graph) | `sm_107`, `pure_tp` (4/8/16), FP8 KV, MTP-Eagle or `None` |
| `gpt_oss` | `gpt_oss_120b__sm_10x__default` | Adaptive GPT-OSS-120B server (`DecodeTarget` graph) | `sm_100`/`sm_103`, `shape=(36,2880,128)`, `spec=None`, measured layouts |
| `kimi_k31` | `kimi_k31_pro_mxfp4__sm_103__dep` | SM103 MXFP4 DEP16 perf server (`DecodeTarget` graph) | `sm_103`, MXFP4, `dep16`, FP8 KV |
| `kimi_k31` | `kimi_k31_pro_mxfp4__sm_103__tep` | SM103 MXFP4 TEP8/16/32 perf server | `sm_103`, MXFP4, `_SM103_TEP_LAYOUTS`, FP8 KV |
| `kimi_k31` | `kimi_k31_pro_mxfp4__sm_10x__default` | General MXFP4 adaptive server | `sm_103`/`sm_107`, MXFP4 fallback |
| `kimi_k31` | `kimi_k31_pro_nvfp4__sm_107__dep16` | SM107 NVFP4 DEP16 server | `sm_107`, NVFP4, `dep16`, FP8 KV |
| `kimi_k31` | `kimi_k31_pro_nvfp4__sm_107__helix8` | SM107 NVFP4 Helix CP8 gen server | `sm_107`, NVFP4, `helix8`, disagg gen |
| `kimi_k31` | `kimi_k31_pro_nvfp4__sm_107__tep8` | SM107 NVFP4 TEP8 server | `sm_107`, NVFP4, `tep8`, FP8 KV |
| `kimi_k31` | `kimi_k31_pro_nvfp4__sm_10x__default` | General NVFP4 fallback | `sm_103`/`sm_107`, NVFP4 fallback |
| `kimi_k3_vl` | `kimi_k3_mxfp4__sm_100__tp16_moetp16ep1` | SM100 MXFP4 TP16 MoE TP16 server | `sm_100`, MXFP4, `tp=16, moe=(16,1), spec=None` |
| `kimi_k3_vl` | `kimi_k3_mxfp4__sm_100__tp16_moetp4ep4` | SM100 MXFP4 TP16 MoE TP4xEP4 server | `sm_100`, MXFP4, `tp=16, moe=(4,4)` |
| `kimi_k3_vl` | `kimi_k3_nvfp4__sm_107__dep16` | SM107 DEP16 gen server | `sm_107`, `dep16`, `MEGAMOE_CUTEDSL` |
| `kimi_k3_vl` | `kimi_k3_nvfp4__sm_107__helix8_moeep8` | SM107 Helix CP8 EP8 gen server | `sm_107`, `helix, cp=8, moe=(1,8), CUTEDSL_FC12` |
| `kimi_k3_vl` | `kimi_k3_nvfp4__sm_107__helix8_moetp2ep4` | SM107 Helix CP8 TP2xEP4 gen server | `sm_107`, `helix, cp=8, moe=(2,4), CUTEDSL_FC12` |
| `kimi_k3_vl` | `kimi_k3_nvfp4__sm_107__helix16_moetp16ep1` | SM107 ULL Helix CP16 gen server (requires `cuda_graph_config`) | `sm_107`, `helix, cp=16, moe=(16,1), fifo_version==2`, `cuda_graph_config` set |
| `minimax_m3` | `minimax_m3_nvfp4__sm_103__tp4` | SM103 MiniMax-M3 TP4 server | `sm_103`, M3 `MIXED_PRECISION`, `tp=4` |
| `minimax_m3` | `minimax_m3_nvfp4__sm_103__tp8` | SM103 MiniMax-M3 TP8 server | `sm_103`, M3 `MIXED_PRECISION`, `tp=8` |
| `minimax_m3` | `minimax_m3_nvfp4__sm_107__tp2` | SM107 MiniMax-M3 TP2 server | `sm_107`, M3 `MIXED_PRECISION`, `tp=2` |
| `minimax_m3` | `minimax_m3_nvfp4__sm_107__tp4` | SM107 MiniMax-M3 TP4 server | `sm_107`, M3 `MIXED_PRECISION`, `tp=4` |
| `minimax_m3` | `minimax_m3_nvfp4__sm_107__tp8` | SM107 MiniMax-M3 TP8 server | `sm_107`, M3 `MIXED_PRECISION`, `tp=8` |
| `minimax_m3` | `minimax_m3_1_flash_nvfp4__sm_107__tp2` | SM107 M3.1-Flash TP2 server | `sm_107`, M3.1, `tp=2` |
| `minimax_m3` | `minimax_m3_1_flash_nvfp4__sm_107__tp4` | SM107 M3.1-Flash TP4 server | `sm_107`, M3.1, `tp=4` |
| `minimax_m3` | `minimax_m3_1_flash_nvfp4__sm_107__tp8` | SM107 M3.1-Flash TP8 server | `sm_107`, M3.1, `tp=8` |
| `minimax_m3` | `minimax_m3_1_flash_nvfp4__sm_107__dep` | SM107 M3.1-Flash DEP4/8/16 gen server | `sm_107`, M3.1, `dep` (4/8/16) |
| `mistral_large4` | `mistral_large_4_nvfp4__sm_103__tep` | SM103 TEP4/TEP8 server | `sm_103`, `world=4/8, tep` |
| `mistral_large4` | `mistral_large_4_nvfp4__sm_103__dep` | SM103 DEP4/DEP8 server | `sm_103`, `world=4/8, dep` |
| `mistral_large4` | `mistral_large_4_nvfp4__sm_103__tp` | SM103 TP4/TP8 server | `sm_103`, `world=4/8, tp` |
| `mistral_large4` | `mistral_large_4_nvfp4__sm_107__tep` | SM107 TEP4/TEP8 server | `sm_107`, `world=4/8, tep` |
| `mistral_large4` | `mistral_large_4_nvfp4__sm_107__dep` | SM107 DEP4/DEP8 server | `sm_107`, `world=4/8, dep` |
| `mistral_large4` | `mistral_large_4_nvfp4__sm_107__tp` | SM107 TP4/TP8 server | `sm_107`, `world=4/8, tp` |
| `qwen3_5` | `qwen3_8_27b_nvfp4__sm_120__tp1` | SM120 single-GPU server | `sm_120, world=1, spec=None` |
| `qwen4_exp` | `qwen3_8_flash_next_fp8__sm_10x__default` | Block-FP8 Qwen3.8-Flash-Next server | `sm_10x`, `FP8_BLOCK_SCALES`, `_LAYOUTS` or `dep8` |
| `qwen4_exp` | `qwen3_8_flash_next_nvfp4__sm_10x__default` | NVFP4 Qwen3.8-Flash-Next server | `sm_10x`, NVFP4, `_LAYOUTS` or `dep8` |

## Implementation Differences

- **Python layer-by-layer capture** (43 targets): `DecodeTarget` (or the `num_contexts == 0` branch) dispatches pure-Torch/custom ops on static metadata buffers so `PyExecutor` captures the decode graph.
- **Single-call C++ `StepProgram` capture** (`glm5_next/glm_5_3_flash_nvfp4__sm_10x__tp4`): passes a lightweight `StepIn` descriptor to C++, capturing the entire layer stack and MTP draft loop from one C++ call.
- **Graph priority stream**: `deepseek_v41` additionally sets `RuntimeHooks.prioritize_decode_graphs=True` so decode graphs execute at higher stream priority than concurrent context work.
