<!-- SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved. -->
<!-- SPDX-License-Identifier: Apache-2.0 -->

# Warmup / Build-Time Kernel Prewarming

## Introduction

Compiles and tunes shape- or split-K-parameterized kernels (`prime` / `prewarm` / `_prime_ladder`) during `post_load_weights` or model warmup, preventing first-request JIT stalls, CUDA graph capture failures, and rank skew under attention DP.

## Adoption Statistics

- **Models**: 4/13 (30.8%)
- **Targets**: 11/49 (22.4%)
- **Score**: 0.532
- **Adopted by**: `deepseek_v41` (3), `glm_moe_dsa` (1: `high_throughput`), `kimi_k3_vl` (1: `dep16`), `minimax_m3` (6: all `m3_1_flash` targets).

## Implementation Differences

- **DeepGEMM / split-K kernel priming** (`deepseek_v41` `hc_mega_boundary.py`, `glm_moe_dsa/ht`): triggers compilation across row buckets and split-K factors at load/warmup time.
- **Prewarm + late-compile guard** (`minimax_m3_1`): combines bucket prewarming with `RuntimeHooks.late_compile_detect` to surface any unprimed kernel compiled after warmup.
- **MegaMoE warmup** (`kimi_k3_vl/dep16`): prewarms bucketed CuTe DSL MegaMoE kernels before serving traffic.
