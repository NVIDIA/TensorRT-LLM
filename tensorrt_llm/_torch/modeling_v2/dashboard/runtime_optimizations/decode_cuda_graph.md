<!-- SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved. -->
<!-- SPDX-License-Identifier: Apache-2.0 -->

# Decode CUDA Graph

## Introduction

Captures pure-decode steps (`num_contexts == 0`) with static device buffers and padded batch buckets into CUDA graphs, eliminating Python/CUDA kernel-launch overhead between decode iterations.

## Adoption Statistics

- **Models**: 11/13 (84.6%)
- **Targets**: 44/49 (89.8%)
- **Score**: 1.744
- **Excluded (eager-only / context-only)**: `beam` (1), `inkling2` (1), `kimi_k3_vl/tp1` (1), `minimax_m3` `tp2ctx` / `dep2ctx` (2).

## Implementation Differences

- **Python layer-by-layer capture** (43 targets): `DecodeTarget` (or the `num_contexts == 0` branch) dispatches pure-Torch/custom ops on static metadata buffers so `PyExecutor` captures the decode graph.
- **Single-call C++ `StepProgram` capture** (`glm5_next/glm_5_3_flash_nvfp4__sm_10x__tp4`): passes a lightweight `StepIn` descriptor to C++, capturing the entire layer stack and MTP draft loop from one C++ call.
- **Graph priority stream**: `deepseek_v41` additionally sets `RuntimeHooks.prioritize_decode_graphs=True` so decode graphs execute at higher stream priority than concurrent context work.
