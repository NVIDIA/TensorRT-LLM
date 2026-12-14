<!-- SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved. -->
<!-- SPDX-License-Identifier: Apache-2.0 -->

# Modeling V2 Optimization Dashboard

Cross-model inventory of optimization techniques across all Modeling V2 implementations (`models/`), organized into four categories.

Within each category, `static.md` ranks techniques by adoption score:

$$\text{Score} = \frac{\text{Models using it}}{\text{Total Models (13)}} + \frac{\text{Targets using it}}{\text{Total Targets (49)}}$$

**Snapshot scope** (`models/`): **13 model families** and **49 target directories** (`models/<family>/<target>/modeling.py`, including the currently unrouted `inkling2/inkling_2_small_nvfp4__sm_103__tep4`; 12 families / 48 targets are routed in `routing.py`).

## Categories

| Category | Directory | Rankings |
|---|---|---|
| 1. Target Partitioning & Parallelism | [`target_partitioning_and_parallelism/`](target_partitioning_and_parallelism/static.md) | [static.md](target_partitioning_and_parallelism/static.md) |
| 2. Kernel Optimizations | [`kernel_optimizations/`](kernel_optimizations/README.md) | [static.md](kernel_optimizations/static.md) |
| 3. Runtime Optimizations | [`runtime_optimizations/`](runtime_optimizations/static.md) | [static.md](runtime_optimizations/static.md) |
| 4. Load Balance | [`load_balance/`](load_balance/static.md) | [static.md](load_balance/static.md) |

See [Kernel Optimizations Module Breakdown](kernel_optimizations/README.md) for the per-module taxonomy (`attention`, `linear`, `moe`, `mhc`, `topk`, `communication`, `speculative_and_sampling`) separating `standard_ops.md` from per-axis subdirectories (`algorithm_and_instruction_selection/`, `overlap/`, `memory_access_pattern/`, `memory_access_elimination/`, `weight_preprocessing/`) and [unclassified items](kernel_optimizations/unclassified.md).

See [Consolidated `catalog/` Operator Roadmap & Per-Target Standard Ops Audit](catalog_roadmap.md) for the prioritized `catalog/` addition plan (`P0 -> P1 -> P2`) and the full 49-target standard-op inventory.
