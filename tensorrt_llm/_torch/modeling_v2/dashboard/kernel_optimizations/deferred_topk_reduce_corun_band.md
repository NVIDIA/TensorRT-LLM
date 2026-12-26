<!-- SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved. -->
<!-- SPDX-License-Identifier: Apache-2.0 -->

# Deferred Top-K Reduce + Co-Run Band

## Introduction

Defers MegaMoE's Top-K combine reduction from the end of MoE into the next layer's `fused_add_rmsnorm` (`megamoe_topk_reduce_add_rmsnorm`), and schedules the shared expert conditionally by token-bucket band (running serially on the main stream for small buckets and concurrently on `aux_stream` for larger ones).

## Adoption Statistics

- **Models**: 1/13 (7.7%)
- **Targets**: 1/49 (2.0%)
- **Score**: 0.097

### Adopted By

| Family | Target | Target Role | Routed When |
|---|---|---|---|
| `minimax_m3` | `minimax_m3_1_flash_nvfp4__sm_107__dep` | SM107 M3.1-Flash DEP4/8/16 gen server (`tail.py`, `corun_band.py`, `se_side.py`) | `sm_107`, M3.1 (`rope_theta=1e7`, MXFP8+NVFP4), `adp=True, world=tp=moe_ep in (4, 8, 16), moe_tp=1`, standalone DSpark or `spec=None` |

## Implementation Differences

- Unlike targets that always execute `maybe_execute_in_parallel` for shared experts, `m3_1/dep` selects between serial execution (33–64-row band, overlapping router+quant instead) and Green-Context side-stream co-run (65–128-row band), while forwarding unreduced per-rank MegaMoE partials directly to the subsequent norm kernel.
- Note: `minimax_m3_1_flash_nvfp4__sm_107__dep2ctx` also imports `corun_band.py` helpers for prefill-side scheduling, while the deferred Top-K MegaMoE combine path runs on `dep`.
