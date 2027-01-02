<!-- SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved. -->
<!-- SPDX-License-Identifier: Apache-2.0 -->

# KV Prefix Reuse — `defer_gen_reuse_commit`

## Introduction

Defers radix-tree block-reuse commit on disaggregated generation workers (`RuntimeHooks.defer_gen_reuse_commit=True`) until after the GPU forward pass is launched, hiding host-side KV prefix tree insertion overhead behind GPU execution.

## Adoption Statistics

- **Models**: 1/13 (7.7%)
- **Targets**: 1/49 (2.0%)
- **Score**: 0.097

### Adopted By

| Family | Target | Target Role | Routed When |
|---|---|---|---|
| `minimax_m3` | `minimax_m3_1_flash_nvfp4__sm_107__dep` | SM107 M3.1-Flash DEP4/8/16 disaggregated generation (or DEP) server (`defer_gen_reuse_commit` enabled in `dep_runtime_hooks`) | `sm_107`, M3.1 (`rope_theta=1e7`, MXFP8+NVFP4), `adp=True, world=tp=moe_ep in (4, 8, 16), moe_tp=1`, standalone DSpark or `spec=None` |

## Implementation Differences

- Activated on `m3_1/dep` when `runtime_hooks_compat` supports the hook and `m31` runtime hooks are enabled, removing prefix-commit CPU latency from the critical pre-forward launch gap on DEP generation workers.
