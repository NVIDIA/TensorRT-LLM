<!-- SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved. -->
<!-- SPDX-License-Identifier: Apache-2.0 -->

# Attention Preprocessing Fusion (QKNorm + RoPE + KV / Index-K Append)

## Introduction

Combines Q/K RMSNorm, NeoX or interleaved RoPE, SSMax scaling, and paged KV or sparse indexer-K cache writes (with optional FP8/NVFP4 quantization) before attention or indexer scoring.

## Adoption Statistics

- **Models**: 11/13 (84.6%)
- **Targets**: 45/49 (91.8%)
- **Score**: 1.765
- **Excluded**: `beam/full_model_nvfp4__sm_103__tp4` (`beam_neox_rope` runs RoPE only), `inkling2/inkling_2_small_nvfp4__sm_103__tep4`, and `glm5_next` `sm_100__default*` (2 targets calling stock `SparseAttention`/`KimiKDALinearAttention`).

### Adopted By

| Family | Target | Target Role | Routed When |
|---|---|---|---|
| `deepseek_v3` | `r1_0528_nvfp4__sm_10x__default` | Adaptive DeepSeek-R1-0528 NVFP4 server (`mla_rope_append_paged_kv_assign_q`) | `sm_100`/`sm_103`, `shape=(61,7168,256,1536)`, FP8 KV, `_DEFAULT_LAYOUTS` |
| `deepseek_v41` | `flash_nvfp4__sm_103__dep` | DEP8/DEP32 generation server (CSA2 QK-norm/RoPE + cache append) | `sm_103`, NVFP4 experts, FP8 KV, `csa2`, `adp=True, world=8/32` |
| `deepseek_v41` | `flash_nvfp4__sm_103__dep2` | DEP2 context server | `sm_103`, NVFP4 experts, FP8 KV, `csa2`, `adp=True, world=2` |
| `deepseek_v41` | `flash_nvfp4__sm_103__tep8_moe_tp4_ep2` | TEP8 generation server | `sm_103`, NVFP4 experts, FP8 KV, `csa2`, `tp=8, adp=False, moe_tp=4, moe_ep=2` |
| `glm5_next` | `glm_5_3_flash_fp8__sm_10x__tp4` | Block-FP8 TP4 server (fused MLA/RoPE prep in `layers/mla.py`) | `sm_100`/`sm_103`, `FP8_BLOCK_SCALES`, TP4/TEP4 |
| `glm5_next` | `glm_5_3_flash_nvfp4__sm_10x__tp4` | NVFP4 TP4 C++ `StepProgram` server (`mla.cu` `cache_update` + RoPE fusion) | `sm_100`/`sm_103`, NVFP4, TP4/TEP4, BF16 KV, `tokens_per_block=64` |
| `glm_moe_dsa` | `glm_5_2_nvfp4__sm_103__tep4` | SM103 TEP4 server (fused MLA RoPE & index-K append) | `sm_103`, `tep4`, FP8 KV, MTP-Eagle `1/3/5` or `None` |
| `glm_moe_dsa` | `glm_5_2_nvfp4__sm_103__tp8` | SM103 TP8 server (`indexerLayerRopeKvAppend`, `ropeKvAppend`) | `sm_103`, `tp8`, `_TP8_PATTERN`, FP8 KV, MTP-Eagle `draft_len=5` |
| `glm_moe_dsa` | `glm_5_2_nvfp4__sm_107__high_throughput` | SM107 DEP4/DEP16 MegaMoE server (NVFP4 KV) | `sm_107`, `adp=True, world=4/16`, NVFP4 KV, `MEGAMOE_CUTEDSL` |
| `glm_moe_dsa` | `glm_5_2_nvfp4__sm_107__low_latency` | SM107 pure-TP4/8/16 server (`glmMlaKvHalfAppend` + RoPE) | `sm_107`, `pure_tp` (4/8/16), FP8 KV, MTP-Eagle or `None` |
| `gpt_oss` | `gpt_oss_120b__sm_10x__default` | Adaptive GPT-OSS-120B server (`fused_qk_norm_rope`) | `sm_100`/`sm_103`, `shape=(36,2880,128)`, `spec=None`, measured layouts |
| `kimi_k31` | `kimi_k31_pro_mxfp4__sm_103__dep` | SM103 MXFP4 DEP16 perf server (DSA + KDA fused prep) | `sm_103`, MXFP4, `adp=True, tp=16, ep=16`, FP8 KV |
| `kimi_k31` | `kimi_k31_pro_mxfp4__sm_103__tep` | SM103 MXFP4 TEP8/16/32 perf server | `sm_103`, MXFP4, `_SM103_TEP_LAYOUTS`, FP8 KV |
| `kimi_k31` | `kimi_k31_pro_mxfp4__sm_10x__default` | General MXFP4 adaptive server | `sm_103`/`sm_107`, MXFP4 fallback |
| `kimi_k31` | `kimi_k31_pro_nvfp4__sm_107__dep16` | SM107 NVFP4 DEP16 server | `sm_107`, NVFP4, `dep16`, `tokens_per_block=64`, FP8 KV, DFlash2 `3..7` or `None` |
| `kimi_k31` | `kimi_k31_pro_nvfp4__sm_107__helix8` | SM107 NVFP4 Helix CP8 gen server | `sm_107`, NVFP4, `helix8`, disagg gen, reuse off |
| `kimi_k31` | `kimi_k31_pro_nvfp4__sm_107__tep8` | SM107 NVFP4 TEP8 server | `sm_107`, NVFP4, `tep8`, `tokens_per_block=64`, FP8 KV |
| `kimi_k31` | `kimi_k31_pro_nvfp4__sm_10x__default` | General NVFP4 adaptive fallback | `sm_103`/`sm_107`, NVFP4 fallback |
| `kimi_k3_vl` | `kimi_k3_mxfp4__sm_100__tp16_moetp16ep1` | SM100 MXFP4 TP16 MoE TP16 server (`KimiMLARuntime` fused RoPE/cache) | `sm_100`, MXFP4, `tp=16, moe=(16,1), spec=None` |
| `kimi_k3_vl` | `kimi_k3_mxfp4__sm_100__tp16_moetp4ep4` | SM100 MXFP4 TP16 MoE TP4xEP4 server | `sm_100`, MXFP4, `tp=16, moe=(4,4)` |
| `kimi_k3_vl` | `kimi_k3_nvfp4__sm_107__tp1` | SM107 1-GPU DWDP context server (`k3_mla_cache`) | `sm_107`, `world=1, CUTEDSL`, `dwdp_config` set |
| `kimi_k3_vl` | `kimi_k3_nvfp4__sm_107__dep16` | SM107 DEP16 gen server (`k3_mla_cache`) | `sm_107`, `dep16`, `MEGAMOE_CUTEDSL` |
| `kimi_k3_vl` | `kimi_k3_nvfp4__sm_107__helix8_moeep8` | SM107 Helix CP8 EP8 gen server (`k3_mla_cache`) | `sm_107`, `helix, cp=8, moe=(1,8), CUTEDSL_FC12` |
| `kimi_k3_vl` | `kimi_k3_nvfp4__sm_107__helix8_moetp2ep4` | SM107 Helix CP8 TP2xEP4 gen server (`k3_mla_cache`) | `sm_107`, `helix, cp=8, moe=(2,4), CUTEDSL_FC12` |
| `kimi_k3_vl` | `kimi_k3_nvfp4__sm_107__helix16_moetp16ep1` | SM107 ULL Helix CP16 gen server (`k3_mla_cache`) | `sm_107`, `helix, cp=16, moe=(16,1), fifo_version==2` |
| `minimax_m3` | `minimax_m3_nvfp4__sm_103__tp4` | SM103 MiniMax-M3 TP4 server (`m3_qk_norm_rope`, `m3_qkv_insert`) | `sm_103`, M3 `MIXED_PRECISION`, `tp=4` |
| `minimax_m3` | `minimax_m3_nvfp4__sm_103__tp8` | SM103 MiniMax-M3 TP8 server | `sm_103`, M3 `MIXED_PRECISION`, `tp=8` |
| `minimax_m3` | `minimax_m3_nvfp4__sm_107__tp2` | SM107 MiniMax-M3 TP2 server | `sm_107`, M3 `MIXED_PRECISION`, `tp=2` |
| `minimax_m3` | `minimax_m3_nvfp4__sm_107__tp4` | SM107 MiniMax-M3 TP4 server | `sm_107`, M3 `MIXED_PRECISION`, `tp=4` |
| `minimax_m3` | `minimax_m3_nvfp4__sm_107__tp8` | SM107 MiniMax-M3 TP8 server | `sm_107`, M3 `MIXED_PRECISION`, `tp=8` |
| `minimax_m3` | `minimax_m3_1_flash_nvfp4__sm_107__tp2` | SM107 M3.1-Flash TP2 server (`m31_qk_norm_rope_fp8`) | `sm_107`, M3.1, `tp=2` |
| `minimax_m3` | `minimax_m3_1_flash_nvfp4__sm_107__tp4` | SM107 M3.1-Flash TP4 server | `sm_107`, M3.1, `tp=4` |
| `minimax_m3` | `minimax_m3_1_flash_nvfp4__sm_107__tp8` | SM107 M3.1-Flash TP8 server | `sm_107`, M3.1, `tp=8` |
| `minimax_m3` | `minimax_m3_1_flash_nvfp4__sm_107__tp2ctx` | SM107 M3.1-Flash TP2 context server | `sm_107`, M3.1, `tp2ctx` |
| `minimax_m3` | `minimax_m3_1_flash_nvfp4__sm_107__dep2ctx` | SM107 M3.1-Flash DEP2 context server | `sm_107`, M3.1, `dep2ctx` |
| `minimax_m3` | `minimax_m3_1_flash_nvfp4__sm_107__dep` | SM107 M3.1-Flash DEP4/8/16 gen server (`nvfp4QkvIndexerProducerOp`) | `sm_107`, M3.1, `dep` (4/8/16) |
| `mistral_large4` | `mistral_large_4_nvfp4__sm_103__tep` | SM103 TEP4/TEP8 server (`ssmax_indexer_q_side_fused`, `cute_dsl_indexer_k_cache_update`) | `sm_103`, `world=4/8, tep` |
| `mistral_large4` | `mistral_large_4_nvfp4__sm_103__dep` | SM103 DEP4/DEP8 server | `sm_103`, `world=4/8, dep` |
| `mistral_large4` | `mistral_large_4_nvfp4__sm_103__tp` | SM103 TP4/TP8 server | `sm_103`, `world=4/8, tp` |
| `mistral_large4` | `mistral_large_4_nvfp4__sm_107__tep` | SM107 TEP4/TEP8 server | `sm_107`, `world=4/8, tep` |
| `mistral_large4` | `mistral_large_4_nvfp4__sm_107__dep` | SM107 DEP4/DEP8 server | `sm_107`, `world=4/8, dep` |
| `mistral_large4` | `mistral_large_4_nvfp4__sm_107__tp` | SM107 TP4/TP8 server | `sm_107`, `world=4/8, tp` |
| `qwen3_5` | `qwen3_8_27b_nvfp4__sm_120__tp1` | SM120 single-GPU server (`qkv_gemma_rmsnorm_rope_gate`) | `sm_120, world=1, spec=None` |
| `qwen4_exp` | `qwen3_8_flash_next_fp8__sm_10x__default` | Block-FP8 Qwen3.8-Flash-Next server (`qwen4_exp_qk_norm_rope`) | `sm_10x`, `FP8_BLOCK_SCALES`, `_LAYOUTS` or `dep8` |
| `qwen4_exp` | `qwen3_8_flash_next_nvfp4__sm_10x__default` | NVFP4 Qwen3.8-Flash-Next server (`qsa_prefill_compress`, `qwen4_exp_qk_norm_rope`) | `sm_10x`, NVFP4, `_LAYOUTS` or `dep8` |

## Implementation Differences

- **Catalog shared fusions** (`deepseek_v3`, `gpt_oss`): `fused_qk_norm_rope` and `mla_rope_append_paged_kv_assign_q`.
- **Full-projection-to-cache fusions**: `minimax_m3` (`m31_qk_norm_rope_fp8`, `m31_qkv_insert`, `nvfp4QkvIndexerProducerOp`), `glm_moe_dsa/tp8` (`indexerLayerRopeKvAppend`, `ropeKvAppend`), `mistral_large4` (`ssmax_indexer_q_side_fused`, `cute_dsl_indexer_k_cache_update`), `qwen3_5` (`qkv_gemma_rmsnorm_rope_gate`), and `qwen4_exp` (`qwen4_exp_qk_norm_rope`, `qsa_prefill_compress`).
- **Native C++ step fusion**: `glm5_next/nvfp4_tp4` folds MLA/KDA RoPE and cache updates into `csrc/kernels/mla.cu` and `kda.cu`.
