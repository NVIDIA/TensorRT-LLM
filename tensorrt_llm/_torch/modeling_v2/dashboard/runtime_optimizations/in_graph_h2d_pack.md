<!-- SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved. -->
<!-- SPDX-License-Identifier: Apache-2.0 -->

# Custom H2D — In-Graph `StepInputPack` & `EarlyCopy`

## Introduction

Pre-stages the H2D copy window asynchronously on a side copy stream (`pack_early_copy=True`) and issues the final scatter prologue directly inside the replayed decode CUDA graph (`pack_in_graph=True`), eliminating inter-graph copy kernel launches.

## Adoption Statistics

- **Models**: 1/13 (7.7%)
- **Targets**: 7/49 (14.3%)
- **Score**: 0.220
- **Adopted by**:
  - `minimax_m3` (7): `m3_1` `dep`, `tp2`, `tp4`, `tp8`; `m3` `sm_107__tp2`, `tp4`, `tp8`

## Implementation Differences

- Combines `pack_in_graph=True`, `pack_early_copy=True`, a custom native scatter prologue (`pack_prologue_op`), and epoch-tagged deduplication (`pack_step_epoch=True`, avoiding per-step staging zeroing on `m3_1` and `m3` `tp4`/`tp8`).
- Equivalent functionality in the new runtime copy path is provided declaratively via `CopyPlan(final_flush=InGraph(early_copy=True))`.
