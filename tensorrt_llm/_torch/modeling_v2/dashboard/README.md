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
| 2. Kernel Optimizations | [`kernel_optimizations/`](kernel_optimizations/static.md) | [static.md](kernel_optimizations/static.md) |
| 3. Runtime Optimizations | [`runtime_optimizations/`](runtime_optimizations/static.md) | [static.md](runtime_optimizations/static.md) |
| 4. Load Balance | [`load_balance/`](load_balance/static.md) | [static.md](load_balance/static.md) |
