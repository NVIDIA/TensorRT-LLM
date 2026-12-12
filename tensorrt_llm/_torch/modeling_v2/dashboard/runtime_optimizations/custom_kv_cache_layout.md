<!-- SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved. -->
<!-- SPDX-License-Identifier: Apache-2.0 -->

# Custom KV Cache Format & Layout

## Introduction

Customizes KV, recurrent, or sparse-indexer cache pools via `RuntimeHooks.kv_cache_manager_cls`, `model_config.extra_attrs`, `supports_nvfp4_kv_cache`, or `MsaRuntimePolicy` while reusing the engine's block allocation, prefix reuse, and disaggregated transfer.

## Adoption Statistics

- **Models**: 8/13 (61.5%)
- **Targets**: 27/49 (55.1%)
- **Score**: 1.166
- **Note**: `minimax_m3` (11 targets) additionally uses `MsaRuntimePolicy` in `RuntimeHooks.msa` for view reuse and metadata skip without replacing the manager class.

### Adopted By

| Family | Target | Target Role | Routed When |
|---|---|---|---|
| `glm5_next` | `glm_5_3_flash_fp8__sm_10x__tp4` | Block-FP8 TP4 server (`glm_kpool_index_state_dim=288`, `Glm5NextCacheManager`) | `sm_100`/`sm_103`, `FP8_BLOCK_SCALES`, TP4/TEP4 |
| `glm5_next` | `glm_5_3_flash_nvfp4__sm_100__default` | NVFP4 split-worker fallback (`Glm5NextCacheManager`) | `sm_100`, NVFP4, when `tp4` & `default_mtp_fused` decline |
| `glm5_next` | `glm_5_3_flash_nvfp4__sm_100__default_mtp_fused` | NVFP4 in-forward Python MTP-Eagle server (`Glm5NextCacheManager`) | `sm_100`, NVFP4, linear MTP-Eagle when `tp4` declines |
| `glm5_next` | `glm_5_3_flash_nvfp4__sm_10x__tp4` | NVFP4 TP4 C++ `StepProgram` server (BF16 latent pool override, fixed 64-tok blocks) | `sm_100`/`sm_103`, NVFP4, TP4/TEP4, BF16 KV, `tokens_per_block=64` |
| `glm_moe_dsa` | `glm_5_2_nvfp4__sm_107__high_throughput` | SM107 DEP4/DEP16 server (`supports_nvfp4_kv_cache=True`) | `sm_107`, `adp=True, world=4/16`, NVFP4 KV, `MEGAMOE_CUTEDSL` |
| `inkling2` | `inkling_2_small_nvfp4__sm_103__tep4` | Eager component ModelCore (`Inkling2KVCacheManager` short-conv window pool) | Unrouted in `routing.py` (component-only family) |
| `kimi_k31` | `kimi_k31_pro_mxfp4__sm_103__dep` | SM103 MXFP4 DEP16 perf server (`K31HybridCacheManager` + `UnifiedDraftCacheMixin`) | `sm_103`, MXFP4, `dep16`, FP8 KV |
| `kimi_k31` | `kimi_k31_pro_mxfp4__sm_103__tep` | SM103 MXFP4 TEP8/16/32 perf server | `sm_103`, MXFP4, `_SM103_TEP_LAYOUTS`, FP8 KV |
| `kimi_k31` | `kimi_k31_pro_mxfp4__sm_10x__default` | General MXFP4 adaptive server (FP8 or BF16-latent `auto`) | `sm_103`/`sm_107`, MXFP4 fallback |
| `kimi_k31` | `kimi_k31_pro_nvfp4__sm_107__dep16` | SM107 NVFP4 DEP16 server (`RubinKdaDsaHybridCacheManager`) | `sm_107`, NVFP4, `dep16`, FP8 KV |
| `kimi_k31` | `kimi_k31_pro_nvfp4__sm_107__helix8` | SM107 NVFP4 Helix CP8 gen server (`RubinKdaDsaHybridCacheManager`) | `sm_107`, NVFP4, `helix8`, disagg gen, reuse off |
| `kimi_k31` | `kimi_k31_pro_nvfp4__sm_107__tep8` | SM107 NVFP4 TEP8 server (`RubinKdaDsaHybridCacheManager`) | `sm_107`, NVFP4, `tep8`, FP8 KV |
| `kimi_k31` | `kimi_k31_pro_nvfp4__sm_10x__default` | General NVFP4 fallback | `sm_103`/`sm_107`, NVFP4 fallback |
| `kimi_k3_vl` | `kimi_k3_nvfp4__sm_107__tp1` | SM107 DWDP context server (`KimiK3Sm107Tp1CacheManager` midchunk snapshots) | `sm_107`, `world=1, CUTEDSL`, `dwdp_config` set |
| `kimi_k3_vl` | `kimi_k3_nvfp4__sm_107__dep16` | SM107 DEP16 gen server (`KimiK3Sm107CacheManager`) | `sm_107`, `dep16`, `MEGAMOE_CUTEDSL` |
| `kimi_k3_vl` | `kimi_k3_nvfp4__sm_107__helix8_moeep8` | SM107 Helix CP8 EP8 gen server (`KimiK3Sm107Helix8CacheManager`) | `sm_107`, `helix, cp=8, moe=(1,8), CUTEDSL_FC12` |
| `kimi_k3_vl` | `kimi_k3_nvfp4__sm_107__helix8_moetp2ep4` | SM107 Helix CP8 TP2xEP4 gen server (`KimiK3Sm107Helix8CacheManager`) | `sm_107`, `helix, cp=8, moe=(2,4), CUTEDSL_FC12` |
| `kimi_k3_vl` | `kimi_k3_nvfp4__sm_107__helix16_moetp16ep1` | SM107 ULL Helix CP16 gen server (`K3UllCacheManager` KDA checkpoints) | `sm_107`, `helix, cp=16, moe=(16,1), fifo_version==2` |
| `mistral_large4` | `mistral_large_4_nvfp4__sm_103__tep` | SM103 TEP4/TEP8 server (`MistralLarge4CacheManager` owner-only cross-layer sharing) | `sm_103`, `world=4/8, tep` |
| `mistral_large4` | `mistral_large_4_nvfp4__sm_103__dep` | SM103 DEP4/DEP8 server | `sm_103`, `world=4/8, dep` |
| `mistral_large4` | `mistral_large_4_nvfp4__sm_103__tp` | SM103 TP4/TP8 server | `sm_103`, `world=4/8, tp` |
| `mistral_large4` | `mistral_large_4_nvfp4__sm_107__tep` | SM107 TEP4/TEP8 server | `sm_107`, `world=4/8, tep` |
| `mistral_large4` | `mistral_large_4_nvfp4__sm_107__dep` | SM107 DEP4/DEP8 server | `sm_107`, `world=4/8, dep` |
| `mistral_large4` | `mistral_large_4_nvfp4__sm_107__tp` | SM107 TP4/TP8 server | `sm_107`, `world=4/8, tp` |
| `qwen3_5` | `qwen3_8_27b_nvfp4__sm_120__tp1` | SM120 single-GPU server (`int16+fp32` quantized SSM state packed into `int8` pool) | `sm_120, world=1, spec=None` |
| `qwen4_exp` | `qwen3_8_flash_next_fp8__sm_10x__default` | Block-FP8 Qwen3.8-Flash-Next server (`supports_nvfp4_kv_cache=True` / QSA pool attrs) | `sm_10x`, `FP8_BLOCK_SCALES`, `_LAYOUTS` or `dep8` |
| `qwen4_exp` | `qwen3_8_flash_next_nvfp4__sm_10x__default` | NVFP4 Qwen3.8-Flash-Next server (`supports_nvfp4_kv_cache=True` / NVFP4 KV pool) | `sm_10x`, NVFP4, `_LAYOUTS` or `dep8` |

## Implementation Differences

- **Manager subclassing (`kv_cache_manager_cls`)**:
  - `mistral_large4` (`MistralLarge4CacheManager`): allocates 656B `fp8_ds_mla` latent pages on owner layers only and shares pointers across non-owner layers.
  - `kimi_k31` (`K31HybridCacheManager` / `RubinKdaDsaHybridCacheManager`): integrates KDA replay, DSA indexer state, and `UnifiedDraftCacheMixin`.
  - `kimi_k3_vl` SM107 (`K3Sm107CacheManager`, `K3UllCacheManager`, `K3Tp1CacheManager`): manages KDA checkpoints and mid-chunk snapshots.
  - `qwen3_5`: packs int16 codes + fp32 scales into an `int8` SSM pool; `inkling2` tracks short-conv windows.
- **`extra_attrs` & dtype overrides**: `glm5_next` sets `glm_kpool_index_state_dim=288` and overrides FP8 latent dtype to BF16 (with `_SlotTablesMetadata` double-buffered host staging); `glm_moe_dsa/ht` and `qwen4_exp` set `supports_nvfp4_kv_cache=True`.
