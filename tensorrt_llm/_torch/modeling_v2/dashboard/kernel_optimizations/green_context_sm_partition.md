<!-- SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved. -->
<!-- SPDX-License-Identifier: Apache-2.0 -->

# Green Context SM Partitioning

## Introduction

Uses CUDA driver Green Context APIs (`cuGreenCtxCreate` / `cuDevSmResourceSplitByCount`) to hard-partition SMs between the main stream and the aux stream (184 main / 28 side SMs on 212-SM devices), preventing side-stream shared experts from contending with persistent main-stream grids.

## Adoption Statistics

- **Models**: 1/13 (7.7%)
- **Targets**: 1/49 (2.0%)
- **Score**: 0.097
- **Adopted by**:
  - `minimax_m3` (1): `minimax_m3_1_flash_nvfp4__sm_107__dep` (`ops/green_partition.py` + `se_side.py`)

## Implementation Differences

- Activated specifically for 65–128-row decode MegaMoE buckets on 212-SM GPUs; the side shared-expert stream receives 28 dedicated SMs while the persistent MegaMoE grid occupies 184 SMs, avoiding wave-tail slowdown seen under unconstrained multi-stream execution.
