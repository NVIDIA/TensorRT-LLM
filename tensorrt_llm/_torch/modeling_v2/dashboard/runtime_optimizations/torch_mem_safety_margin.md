<!-- SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved. -->
<!-- SPDX-License-Identifier: Apache-2.0 -->

# `torch_mem_safety_margin`

## Introduction

Reserves explicit device memory outside PyTorch's caching allocator cap (`RuntimeHooks.torch_mem_safety_margin`) so post-setup CUDA driver allocations, IPC handles, and KV transfer buffers do not cause out-of-memory failures at runtime.

## Adoption Statistics

- **Models**: 2/13 (15.4%)
- **Targets**: 11/49 (22.4%)
- **Score**: 0.378
- **Adopted by**: `kimi_k31` (all 7 targets), `kimi_k3_vl` (4: `dep16`, `helix8_moeep8`, `helix8_moetp2ep4`, `tp1`).

## Implementation Differences

- Both families configure a fixed 4 GiB margin (`4 * 1024**3`) inside `RuntimeHooks` (via `K31_RUNTIME_HOOKS` or `KimiK3Sm107*` `runtime_hooks`), ensuring headroom for MNNVL/Helix IPC allocations and disaggregated KV transfer workspaces after KV cache sizing completes.
