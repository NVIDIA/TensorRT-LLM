<!-- SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved. -->
<!-- SPDX-License-Identifier: Apache-2.0 -->

# Custom H2D — In-Graph `StepInputPack` & `EarlyCopy`

## Introduction

Pre-stages the H2D copy window asynchronously on a side copy stream (`pack_early_copy=True`) and issues the final scatter prologue directly inside the replayed decode CUDA graph (`pack_in_graph=True`), eliminating inter-graph copy kernel launches.

## Adoption Statistics

- **Models**: 1/13 (7.7%)
- **Targets**: 7/49 (14.3%)
- **Score**: 0.220

### Adopted By

| Family | Target | Target Role | Routed When |
|---|---|---|---|
| `minimax_m3` | `minimax_m3_nvfp4__sm_107__tp2` | SM107 MiniMax-M3 TP2 server (`pack_in_graph`, `pack_early_copy`, `pack_prologue_op`) | `sm_107`, M3 `MIXED_PRECISION`, `tp=2` |
| `minimax_m3` | `minimax_m3_nvfp4__sm_107__tp4` | SM107 MiniMax-M3 TP4 server (+ `pack_step_epoch`) | `sm_107`, M3 `MIXED_PRECISION`, `tp=4` |
| `minimax_m3` | `minimax_m3_nvfp4__sm_107__tp8` | SM107 MiniMax-M3 TP8 server (+ `pack_step_epoch`) | `sm_107`, M3 `MIXED_PRECISION`, `tp=8` |
| `minimax_m3` | `minimax_m3_1_flash_nvfp4__sm_107__tp2` | SM107 M3.1-Flash TP2 server (+ `pack_step_epoch`) | `sm_107`, M3.1, `tp=2` |
| `minimax_m3` | `minimax_m3_1_flash_nvfp4__sm_107__tp4` | SM107 M3.1-Flash TP4 server (+ `pack_step_epoch`) | `sm_107`, M3.1, `tp=4` |
| `minimax_m3` | `minimax_m3_1_flash_nvfp4__sm_107__tp8` | SM107 M3.1-Flash TP8 server (+ `pack_step_epoch`) | `sm_107`, M3.1, `tp=8` |
| `minimax_m3` | `minimax_m3_1_flash_nvfp4__sm_107__dep` | SM107 M3.1-Flash DEP4/8/16 gen server (+ `pack_step_epoch`) | `sm_107`, M3.1, `dep` (4/8/16) |

## Implementation Differences

- Combines `pack_in_graph=True`, `pack_early_copy=True`, a custom native scatter prologue (`pack_prologue_op`), and epoch-tagged deduplication (`pack_step_epoch=True`, avoiding per-step staging zeroing on `m3_1` and `m3` `tp4`/`tp8`).
- Equivalent functionality in the new runtime copy path is provided declaratively via `CopyPlan(final_flush=InGraph(early_copy=True))`.
