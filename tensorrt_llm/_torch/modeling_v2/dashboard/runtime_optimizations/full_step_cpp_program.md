<!-- SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved. -->
<!-- SPDX-License-Identifier: Apache-2.0 -->

# Full-Step Native C++ `StepProgram`

## Introduction

Lowers the entire transformer layer loop (and optionally the speculative verify + draft chain) into a persistent native C++ `StepProgram` (`csrc/step.cpp`), so Python `forward` only packs lightweight tensor-pointer metadata (`StepIn`) and invokes C++ once per step while still capturing into `PyExecutor`'s CUDA graph.

## Adoption Statistics

- **Models**: 1/13 (7.7%)
- **Targets**: 1/49 (2.0%)
- **Score**: 0.097

### Adopted By

| Family | Target | Target Role | Routed When |
|---|---|---|---|
| `glm5_next` | `glm_5_3_flash_nvfp4__sm_10x__tp4` | NVFP4 TP4 server running all 45+ decoder layers, KDA/MLA, Lamport AR, and optional 3-draft MTP-Eagle inside C++ `StepProgram` | `sm_100`/`sm_103`, NVFP4, `world=tp=4, adp=False` (`moe_ep=4` or `moe_tp=4`), BF16 KV (`dtype in ('auto','bfloat16')`), `tokens_per_block=64`, `enable_kv_pool_rebalance=False`, `spec=None` or linear 3-draft MTP-Eagle (`_tp4_refused` clear) |

## Implementation Differences

- Eliminates Python per-layer dispatch overhead across 45+ layers plus 3 MTP draft steps, keeping `DecodeTarget` and `PrefillTarget` dispatch, row-count kernel selection, PDL launch attributes, and Gumbel-max sampling inside C++.
- Compare with `glm_5_3_flash_fp8__sm_10x__tp4`, which keeps the layer loop in Python and binds individual C++ ops.
