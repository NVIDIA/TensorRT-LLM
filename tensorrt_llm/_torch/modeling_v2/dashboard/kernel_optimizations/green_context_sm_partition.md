<!-- SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved. -->
<!-- SPDX-License-Identifier: Apache-2.0 -->

# Green Context SM Partitioning

## Introduction

Uses CUDA driver Green Context APIs (`cuGreenCtxCreate` / `cuDevSmResourceSplitByCount`) to hard-partition SMs between the main stream and the aux stream (184 main / 28 side SMs on 212-SM devices), preventing side-stream shared experts from contending with persistent main-stream grids.

## Adoption Statistics

- **Models**: 1/13 (7.7%)
- **Targets**: 1/49 (2.0%)
- **Score**: 0.097

### Adopted By

| Family | Target | Target Role | Routed When |
|---|---|---|---|
| `minimax_m3` | `minimax_m3_1_flash_nvfp4__sm_107__dep` | SM107 M3.1-Flash DEP4/8/16 gen server (MegaMoE + 184/28 Green Context SM split for parallel shared expert) | `sm_107`, M3.1 (`rope_theta=1e7`, MXFP8+NVFP4), `adp=True, world=tp=moe_ep in (4, 8, 16), moe_tp=1`, standalone DSpark or `spec=None` |

## Implementation Differences

- Activated specifically for 65–128-row decode MegaMoE buckets on 212-SM GPUs; the side shared-expert stream receives 28 dedicated SMs while the persistent MegaMoE grid occupies 184 SMs, avoiding wave-tail slowdown seen under unconstrained multi-stream execution.
