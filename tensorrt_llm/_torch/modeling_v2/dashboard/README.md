<!-- SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved. -->
<!-- SPDX-License-Identifier: Apache-2.0 -->

# Modeling V2 Optimization Dashboard

Cross-model inventory of optimization techniques across all Modeling V2 implementations (`models/`), organized into four categories.

Within each category, `static.md` ranks techniques by adoption score:

$$\text{Score} = \frac{\text{Models using it}}{\text{Total Models (13)}} + \frac{\text{Targets using it}}{\text{Total Targets (49)}}$$

**Snapshot scope** (`models/`): **13 model families** and **49 target directories** (`models/<family>/<target>/modeling.py`, including the currently unrouted `inkling2/inkling_2_small_nvfp4__sm_103__tep4`; 12 families / 48 targets are routed in `routing.py`), documented across **195 Markdown files** (95 fine-grained kernel optimization pages / 105 statistical items).

## Directory Structure

```text
dashboard/
├── README.md                              # Top-level overview & directory map
├── catalog_roadmap.md                     # Prioritized catalog/ plan (P0->P2) & 49-target standard-op audit
├── target_partitioning_and_parallelism/   # Category 1: TP / DEP / TEP / Helix-CP / SP / role splits
│   └── static.md
├── runtime_optimizations/                 # Category 3: CUDA graphs, PDL runtime, AOT/prewarm, arenas
│   └── static.md
├── load_balance/                          # Category 4: EPLB, dual-die sharding, tile claim, Green Context
│   └── static.md
└── kernel_optimizations/                  # Category 2: Detailed kernel taxonomy (see README inside)
    ├── README.md                          # 7-module index & document anatomy guide
    ├── static.md                          # Overall kernel optimization rankings
    ├── unclassified.md                    # Cross-axis / whole-step items for follow-up triage
    └── <module>/                          # attention | linear | moe | mhc | topk | communication | speculative_and_sampling
        ├── README.md                      # M-Spectrum matrix, Execution Slots map & End-to-End Composition Chains
        ├── standard_ops.md                # Existing catalog/ ops, proposed standalone OpWrappers & exclusions
        └── <axis>/                        # algorithm_and_instruction_selection | overlap | memory_access_pattern | memory_access_elimination | weight_preprocessing
            ├── README.md                  # Axis Adoption & Dimension Summary table
            └── <technique>.md             # 3-section deep dive (Eligibility/Stats, Gain/Trade-offs, Target Shapes)
```

## Categories

| Category | Directory | Rankings & Key Artifacts |
|---|---|---|
| 1. Target Partitioning & Parallelism | [`target_partitioning_and_parallelism/`](target_partitioning_and_parallelism/static.md) | [static.md](target_partitioning_and_parallelism/static.md) |
| 2. Kernel Optimizations | [`kernel_optimizations/`](kernel_optimizations/README.md) | [README.md](kernel_optimizations/README.md), [static.md](kernel_optimizations/static.md), [unclassified.md](kernel_optimizations/unclassified.md) |
| 3. Runtime Optimizations | [`runtime_optimizations/`](runtime_optimizations/static.md) | [static.md](runtime_optimizations/static.md) |
| 4. Load Balance | [`load_balance/`](load_balance/static.md) | [static.md](load_balance/static.md) |
| `catalog/` Consolidation & Audit | [`catalog_roadmap.md`](catalog_roadmap.md) | Prioritized `P0 -> P1 -> P2` addition plan & full 49-target standard-op inventory |

See [Kernel Optimizations Dashboard](kernel_optimizations/README.md) for the detailed anatomy of the 7 operator modules, 5 optimization axes, multi-dimensional statistics, and slot composability maps.
