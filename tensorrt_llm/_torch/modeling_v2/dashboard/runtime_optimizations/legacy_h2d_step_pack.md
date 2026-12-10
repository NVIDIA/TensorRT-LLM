<!-- SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved. -->
<!-- SPDX-License-Identifier: Apache-2.0 -->

# Custom H2D — Legacy `StepInputPack` / `stage_decode_inputs`

## Introduction

Batches per-step metadata H2D/D2D transfers between decode CUDA graph replays using the legacy `RuntimeHooks.pack_step_inputs`, `skip_unchanged_h2d`, or `stage_decode_inputs` interfaces (predating `CopyPlan`).

## Adoption Statistics

- **Models**: 3/13 (23.1%)
- **Targets**: 13/49 (26.5%)
- **Score**: 0.496
- **Adopted by**: `deepseek_v41` (3: `stage_decode_inputs`), `kimi_k3_vl` (1: `helix16` `pack_step_inputs`), `minimax_m3` (9 non-`ctx` targets using `pack_step_inputs` + `skip_unchanged_h2d`).

## Implementation Differences

- **Lightweight staged decode inputs** (`deepseek_v41`): sets `RuntimeHooks.stage_decode_inputs=True` in `step_hooks.py`.
- **Full `StepInputPack` + unchanged skip** (`minimax_m3`): pairs `pack_step_inputs=True` with `skip_unchanged_h2d=True` and `h2d_changed_span` (and `InGraph` prologue scatter on SM107 targets).
- **Custom `InputCommitPack` factory** (`kimi_k3_vl/helix16`): replaces the default pack via `step_input_pack_factory` (`k3_ull_runtime.py`) to commit inputs in one arena kernel.
- **Migration note**: `AGENTS.md` designates these hooks legacy; new ModelCores should declare [`CopyPlan`](copy_plan.md).
