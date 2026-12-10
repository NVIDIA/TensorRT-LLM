<!-- SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved. -->
<!-- SPDX-License-Identifier: Apache-2.0 -->

# OS Page-Table Retention (`host_page_retention`)

## Introduction

Locks CPU heap pages (`mallopt` trim/mmap thresholds via `host_page_retention`) inside `ExecutorEvents.after_warmup` so glibc/PyTorch host allocators do not return freed virtual pages to the OS during serving, preventing TLB shootdowns and cross-rank host latency skew.

## Adoption Statistics

- **Models**: 1/13 (7.7%)
- **Targets**: 1/49 (2.0%)
- **Score**: 0.097
- **Adopted by**:
  - `glm_moe_dsa` (1): `glm_5_2_nvfp4__sm_103__tp8` (`kernels/host_page_retention/__init__.py` + `runtime.py`)

## Implementation Differences

- Installed only on `glm_5_2_nvfp4__sm_103__tp8` via `ExecutorEvents.after_warmup` (`install_host_policy()`), complementing `RuntimeHooks.loop_on_execution_stream` to stabilize multi-rank TP8 step timing.
