<!-- SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved. -->
<!-- SPDX-License-Identifier: Apache-2.0 -->

# KV Prefix Reuse — `UnifiedDraftCacheMixin`

## Introduction

Unifies a standalone drafter's context KV cache into the main `KVCacheManagerV2` pool (`UnifiedDraftCacheMixin`), allowing drafter KV blocks to participate in radix-tree prefix caching and disaggregated NIXL/UCX KV transfers alongside target KV.

## Adoption Statistics

- **Models**: 1/13 (7.7%)
- **Targets**: 7/49 (14.3%)
- **Score**: 0.220

### Adopted By

| Family | Target | Target Role | Routed When |
|---|---|---|---|
| `kimi_k31` | `kimi_k31_pro_mxfp4__sm_103__dep` | SM103 MXFP4 DEP16 perf server (`K31HybridCacheManager` + DFlash2 unified draft cache) | `sm_103`, MXFP4, `dep16`, FP8 KV, DFlash2 `<=7` or `None` |
| `kimi_k31` | `kimi_k31_pro_mxfp4__sm_103__tep` | SM103 MXFP4 TEP8/16/32 perf server (`K31HybridCacheManager`) | `sm_103`, MXFP4, `_SM103_TEP_LAYOUTS`, FP8 KV |
| `kimi_k31` | `kimi_k31_pro_mxfp4__sm_10x__default` | General MXFP4 adaptive server | `sm_103`/`sm_107`, MXFP4 fallback |
| `kimi_k31` | `kimi_k31_pro_nvfp4__sm_107__dep16` | SM107 NVFP4 DEP16 server (`RubinKdaDsaHybridCacheManager`) | `sm_107`, NVFP4, `dep16`, FP8 KV, DFlash2 `3..7` or `None` |
| `kimi_k31` | `kimi_k31_pro_nvfp4__sm_107__helix8` | SM107 NVFP4 Helix CP8 disagg gen server (`RubinKdaDsaHybridCacheManager`, reuse off under Helix) | `sm_107`, NVFP4, `helix8`, disagg gen, reuse off |
| `kimi_k31` | `kimi_k31_pro_nvfp4__sm_107__tep8` | SM107 NVFP4 TEP8 server (`RubinKdaDsaHybridCacheManager`) | `sm_107`, NVFP4, `tep8`, FP8 KV, DFlash2 `3..7` or `None` |
| `kimi_k31` | `kimi_k31_pro_nvfp4__sm_10x__default` | General NVFP4 fallback | `sm_103`/`sm_107`, NVFP4 fallback |

## Implementation Differences

- Because a standalone DFlash2 drafter does not roll back its context KV when target tokens are rejected, `UnifiedDraftCacheMixin` (`ops/ssm/unified_draft_cache.py`) tracks drafter state independently from target token rollback while exposing standard `KVCacheManagerV2` pages (`MlaDFlashContextPolicy.for_drafter`) for prefix reuse and disagg hand-off.
