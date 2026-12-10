<!-- SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved. -->
<!-- SPDX-License-Identifier: Apache-2.0 -->

# KV Prefix Hit-Rate — KDA Midchunk Snapshot & `exact_context_demotion`

## Introduction

Improves KV prefix cache hit rates and retention on context workers running linear-attention (KDA) + MLA models by taking KDA state snapshots at intermediate chunk boundaries, lowering eviction priority for short-prompt recurrent pages, and enabling `RuntimeHooks.exact_context_demotion`.

## Adoption Statistics

- **Models**: 1/13 (7.7%)
- **Targets**: 1/49 (2.0%)
- **Score**: 0.097
- **Adopted by**:
  - `kimi_k3_vl` (1): `kimi_k3_nvfp4__sm_107__tp1` (`KimiK3Sm107Tp1CacheManager`, `exact_context_demotion=True`)

## Implementation Differences

- **`KimiK3Sm107Tp1CacheManager`**: records periodic KDA recurrent snapshots inside long prefill chunks (so partial prefixes can still be reused) and assigns lowest eviction priority to short prompts' recurrent state pages.
- **`exact_context_demotion=True`**: checks the radix prefix tree before demoting long-prefill blocks, preserving prefix cache hits when reuse matches exist.
- Note: baseline `KvCacheBlockReuse` is supported across targets except `kimi_k3_vl/sm_100` (`@KvCacheBlockReuse.unsupported`).
