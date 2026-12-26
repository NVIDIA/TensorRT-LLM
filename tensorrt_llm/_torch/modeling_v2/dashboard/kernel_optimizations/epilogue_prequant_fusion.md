<!-- SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved. -->
<!-- SPDX-License-Identifier: Apache-2.0 -->

# Epilogue Pre-Quantization Fusion

## Introduction

Emits FP8 or NVFP4 quantized activations (with swizzled block scale factors) directly from upstream norm, activation, GEMM, or KV-append kernels, eliminating standalone quantization kernel launches.

## Adoption Statistics

- **Models**: 9/13 (69.2%)
- **Targets**: 40/49 (81.6%)
- **Score**: 1.509
- **Excluded**: `beam` (1), `deepseek_v3` (1), `gpt_oss` (1), `inkling2` (1), `glm5_next` (`sm_100__default*`, `nvfp4_tp4`) (3), `glm_moe_dsa/sm_103__tp8` (1), and `qwen4_exp/fp8` (1).

### Adopted By

| Family | Target | Target Role | Routed When |
|---|---|---|---|
| `deepseek_v41` | `flash_nvfp4__sm_103__dep` | DEP8/DEP32 gen server (`csa2_rms_norm_mxfp8`, `dsv4_route_nvfp4_quant`) | `sm_103`, NVFP4 experts, FP8 KV, `csa2`, `adp=True, world=8/32` |
| `deepseek_v41` | `flash_nvfp4__sm_103__dep2` | DEP2 context server | `sm_103`, NVFP4 experts, FP8 KV, `csa2`, `adp=True, world=2` |
| `deepseek_v41` | `flash_nvfp4__sm_103__tep8_moe_tp4_ep2` | TEP8 gen server | `sm_103`, NVFP4 experts, FP8 KV, `csa2`, `tp=8, adp=False, moe=(4,2)` |
| `glm5_next` | `glm_5_3_flash_fp8__sm_10x__tp4` | Block-FP8 TP4 server (`mhc_ar_boundary` fused norm + quant) | `sm_100`/`sm_103`, `FP8_BLOCK_SCALES`, TP4/TEP4 |
| `glm_moe_dsa` | `glm_5_2_nvfp4__sm_103__tep4` | SM103 TEP4 server (pre-quantized norm/MLP ops) | `sm_103`, `tep4`, FP8 KV, MTP-Eagle `1/3/5` or `None` |
| `glm_moe_dsa` | `glm_5_2_nvfp4__sm_107__high_throughput` | SM107 DEP4/DEP16 server (`glmNoAuxTcFp4Quant`) | `sm_107`, `adp=True, world=4/16`, NVFP4 KV, `MEGAMOE_CUTEDSL` |
| `glm_moe_dsa` | `glm_5_2_nvfp4__sm_107__low_latency` | SM107 pure-TP server (fused router/quant) | `sm_107`, `pure_tp` (4/8/16), FP8 KV, MTP-Eagle or `None` |
| `kimi_k31` | `kimi_k31_pro_mxfp4__sm_103__dep` | SM103 MXFP4 DEP16 perf server (`EPI_NVFP4`, fused MoE/norm quant) | `sm_103`, MXFP4, `dep16`, FP8 KV |
| `kimi_k31` | `kimi_k31_pro_mxfp4__sm_103__tep` | SM103 MXFP4 TEP8/16/32 perf server | `sm_103`, MXFP4, `_SM103_TEP_LAYOUTS`, FP8 KV |
| `kimi_k31` | `kimi_k31_pro_mxfp4__sm_10x__default` | General MXFP4 adaptive server | `sm_103`/`sm_107`, MXFP4 fallback |
| `kimi_k31` | `kimi_k31_pro_nvfp4__sm_107__dep16` | SM107 NVFP4 DEP16 server (`rubin_fc12` / KDA norm quant) | `sm_107`, NVFP4, `dep16`, FP8 KV |
| `kimi_k31` | `kimi_k31_pro_nvfp4__sm_107__helix8` | SM107 NVFP4 Helix CP8 gen server | `sm_107`, NVFP4, `helix8`, disagg gen |
| `kimi_k31` | `kimi_k31_pro_nvfp4__sm_107__tep8` | SM107 NVFP4 TEP8 server | `sm_107`, NVFP4, `tep8`, FP8 KV |
| `kimi_k31` | `kimi_k31_pro_nvfp4__sm_10x__default` | General NVFP4 fallback | `sm_103`/`sm_107`, NVFP4 fallback |
| `kimi_k3_vl` | `kimi_k3_mxfp4__sm_100__tp16_moetp16ep1` | SM100 MXFP4 TP16 MoE TP16 server (`k3_latent_fp8_gemm` `EPI_NVFP4`) | `sm_100`, MXFP4, `tp=16, moe=(16,1), spec=None` |
| `kimi_k3_vl` | `kimi_k3_mxfp4__sm_100__tp16_moetp4ep4` | SM100 MXFP4 TP16 MoE TP4xEP4 server | `sm_100`, MXFP4, `tp=16, moe=(4,4)` |
| `kimi_k3_vl` | `kimi_k3_nvfp4__sm_107__tp1` | SM107 DWDP context server (`k3_situ_and_mul`, `k3_route_quant_ag`) | `sm_107`, `world=1, CUTEDSL`, `dwdp_config` set |
| `kimi_k3_vl` | `kimi_k3_nvfp4__sm_107__dep16` | SM107 DEP16 gen server | `sm_107`, `dep16`, `MEGAMOE_CUTEDSL` |
| `kimi_k3_vl` | `kimi_k3_nvfp4__sm_107__helix8_moeep8` | SM107 Helix CP8 EP8 gen server | `sm_107`, `helix, cp=8, moe=(1,8), CUTEDSL_FC12` |
| `kimi_k3_vl` | `kimi_k3_nvfp4__sm_107__helix8_moetp2ep4` | SM107 Helix CP8 TP2xEP4 gen server | `sm_107`, `helix, cp=8, moe=(2,4), CUTEDSL_FC12` |
| `kimi_k3_vl` | `kimi_k3_nvfp4__sm_107__helix16_moetp16ep1` | SM107 ULL Helix CP16 gen server | `sm_107`, `helix, cp=16, moe=(16,1), fifo_version==2` |
| `minimax_m3` | `minimax_m3_nvfp4__sm_103__tp4` | SM103 MiniMax-M3 TP4 server (`m3_prequant.SLOT`, `norm_mxfp8`) | `sm_103`, M3 `MIXED_PRECISION`, `tp=4` |
| `minimax_m3` | `minimax_m3_nvfp4__sm_103__tp8` | SM103 MiniMax-M3 TP8 server | `sm_103`, M3 `MIXED_PRECISION`, `tp=8` |
| `minimax_m3` | `minimax_m3_nvfp4__sm_107__tp2` | SM107 MiniMax-M3 TP2 server | `sm_107`, M3 `MIXED_PRECISION`, `tp=2` |
| `minimax_m3` | `minimax_m3_nvfp4__sm_107__tp4` | SM107 MiniMax-M3 TP4 server | `sm_107`, M3 `MIXED_PRECISION`, `tp=4` |
| `minimax_m3` | `minimax_m3_nvfp4__sm_107__tp8` | SM107 MiniMax-M3 TP8 server | `sm_107`, M3 `MIXED_PRECISION`, `tp=8` |
| `minimax_m3` | `minimax_m3_1_flash_nvfp4__sm_107__tp2` | SM107 M3.1-Flash TP2 server (`spAddNormqOp`, `swigluOaiMxfp8Op`) | `sm_107`, M3.1, `tp=2` |
| `minimax_m3` | `minimax_m3_1_flash_nvfp4__sm_107__tp4` | SM107 M3.1-Flash TP4 server | `sm_107`, M3.1, `tp=4` |
| `minimax_m3` | `minimax_m3_1_flash_nvfp4__sm_107__tp8` | SM107 M3.1-Flash TP8 server | `sm_107`, M3.1, `tp=8` |
| `minimax_m3` | `minimax_m3_1_flash_nvfp4__sm_107__tp2ctx` | SM107 M3.1-Flash TP2 context server (`ctxBoundaryNormQuant`) | `sm_107`, M3.1, `tp2ctx` |
| `minimax_m3` | `minimax_m3_1_flash_nvfp4__sm_107__dep2ctx` | SM107 M3.1-Flash DEP2 context server | `sm_107`, M3.1, `dep2ctx` |
| `minimax_m3` | `minimax_m3_1_flash_nvfp4__sm_107__dep` | SM107 M3.1-Flash DEP4/8/16 gen server (`m3_prequant`) | `sm_107`, M3.1, `dep` (4/8/16) |
| `mistral_large4` | `mistral_large_4_nvfp4__sm_103__tep` | SM103 TEP4/TEP8 server (`cute_dsl_indexer_k_cache_update`) | `sm_103`, `world=4/8, tep` |
| `mistral_large4` | `mistral_large_4_nvfp4__sm_103__dep` | SM103 DEP4/DEP8 server | `sm_103`, `world=4/8, dep` |
| `mistral_large4` | `mistral_large_4_nvfp4__sm_103__tp` | SM103 TP4/TP8 server | `sm_103`, `world=4/8, tp` |
| `mistral_large4` | `mistral_large_4_nvfp4__sm_107__tep` | SM107 TEP4/TEP8 server | `sm_107`, `world=4/8, tep` |
| `mistral_large4` | `mistral_large_4_nvfp4__sm_107__dep` | SM107 DEP4/DEP8 server | `sm_107`, `world=4/8, dep` |
| `mistral_large4` | `mistral_large_4_nvfp4__sm_107__tp` | SM107 TP4/TP8 server (`cute_dsl_fused_fp8_block_scale_linear`) | `sm_107`, `world=4/8, tp` |
| `qwen3_5` | `qwen3_8_27b_nvfp4__sm_120__tp1` | SM120 single-GPU server (`gemma_add_rmsnorm_nvfp4`, `nvfp4GateUpSwigluSm120`) | `sm_120, world=1, spec=None` |
| `qwen4_exp` | `qwen3_8_flash_next_nvfp4__sm_10x__default` | NVFP4 Qwen3.8-Flash-Next server (`hc_up_gate_mean_fp4`, `qsa_paged_kv_store_nvfp4`) | `sm_10x`, NVFP4, `_LAYOUTS` or `dep8` |

## Implementation Differences

- **Global tensor-keyed slot hand-off** (`minimax_m3` `m3_prequant.SLOT`): upstream fused norms write both BF16 and MXFP8 and register the slot under the BF16 tensor; downstream `_linear` pops and consumes it transparently.
- **Explicit `(quant, scale)` return tuples** (`qwen4_exp` `hc_up_gate_mean_fp4`, `deepseek_v41` `csa2_rms_norm_mxfp8`, `qwen3_5` `gemma_add_rmsnorm_nvfp4` / `nvfp4GateUpSwigluSm120`): ops return quantized operands directly.
- **Configurable GEMM epilogue** (`kimi_k3_vl` `k3_latent_fp8_gemm` `EPI_NVFP4`, `mistral_large4/sm_107__tp` `cute_dsl_fused_fp8_block_scale_linear`): toggles BF16 vs. quantized output via epilogue arguments.
- **Inline cache quantization** (`mistral_large4` `cute_dsl_indexer_k_cache_update`, `qwen4_exp` `qsa_paged_kv_store_nvfp4`): quantizes during paged cache insertion.
