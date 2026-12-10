<!-- SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved. -->
<!-- SPDX-License-Identifier: Apache-2.0 -->

# KV Prefix Reuse — `UnifiedDraftCacheMixin`

## Introduction

Unifies a standalone drafter's context KV cache into the main `KVCacheManagerV2` pool (`UnifiedDraftCacheMixin`), allowing drafter KV blocks to participate in radix-tree prefix caching and disaggregated NIXL/UCX KV transfers alongside target KV.

## Adoption Statistics

- **Models**: 1/13 (7.7%)
- **Targets**: 7/49 (14.3%)
- **Score**: 0.220
- **Adopted by**:
  - `kimi_k31` (7): all 7 targets via `ops/ssm/unified_draft_cache.py` and `runtime.py` (`disagg_draft_kv`, `dflash_policy`)

## Implementation Differences

- Because a standalone DFlash2 drafter does not roll back its context KV when target tokens are rejected, `UnifiedDraftCacheMixin` tracks drafter state independently from target token rollback while exposing standard `KVCacheManagerV2` pages (`MlaDFlashContextPolicy.for_drafter`) for prefix reuse and disagg hand-off.
