<!-- SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved. -->
<!-- SPDX-License-Identifier: Apache-2.0 -->

# Custom KV Cache Format & Layout

## Introduction

Customizes KV, recurrent, or sparse-indexer cache pools via `RuntimeHooks.kv_cache_manager_cls`, `model_config.extra_attrs`, `supports_nvfp4_kv_cache`, or `MsaRuntimePolicy` while reusing the engine's block allocation, prefix reuse, and disaggregated transfer.

## Adoption Statistics

- **Models**: 8/13 (61.5%)
- **Targets**: 27/49 (55.1%)
- **Score**: 1.166
- **Adopted by**: `glm5_next` (4), `glm_moe_dsa` (1: `high_throughput`), `inkling2` (1), `kimi_k31` (7), `kimi_k3_vl` (5: SM107 targets), `mistral_large4` (6), `qwen3_5` (1), `qwen4_exp` (2). (`minimax_m3` also attaches `MsaRuntimePolicy` in `RuntimeHooks.msa` for view reuse and metadata skip.)

## Implementation Differences

- **Manager subclassing (`kv_cache_manager_cls`)**:
  - `mistral_large4` (`MistralLarge4CacheManager`): allocates 656B `fp8_ds_mla` latent pages on owner layers only and shares pointers across non-owner layers.
  - `kimi_k31` (`K31HybridCacheManager` / `RubinKdaDsaHybridCacheManager`): integrates KDA replay, DSA indexer state, and `UnifiedDraftCacheMixin`.
  - `kimi_k3_vl` SM107 (`K3Sm107CacheManager`, `K3UllCacheManager`, `K3Tp1CacheManager`): manages KDA checkpoints and mid-chunk snapshots.
  - `qwen3_5`: packs int16 codes + fp32 scales into an `int8` SSM pool; `inkling2` tracks short-conv windows.
- **`extra_attrs` & dtype overrides**: `glm5_next` sets `glm_kpool_index_state_dim=288` and overrides FP8 latent dtype to BF16 (with `_SlotTablesMetadata` double-buffered host staging); `glm_moe_dsa/ht` and `qwen4_exp` set `supports_nvfp4_kv_cache=True`.
