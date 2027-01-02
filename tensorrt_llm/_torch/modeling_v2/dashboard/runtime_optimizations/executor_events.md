<!-- SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved. -->
<!-- SPDX-License-Identifier: Apache-2.0 -->

# `ExecutorEvents` Lifecycle Hooks

## Introduction

Subscribes to `PyExecutor` lifecycle callbacks (`after_warmup`, `before_overlap_loop`, `on_iteration`, `at_shutdown`) via `RuntimeHooks.executor_events` to install OS-level runtime tuning, pin worker threads, or run post-warmup sanity checks.

## Adoption Statistics

- **Models**: 2/13 (15.4%)
- **Targets**: 2/49 (4.1%)
- **Score**: 0.195

### Adopted By

| Family | Target | Target Role | Routed When |
|---|---|---|---|
| `glm_moe_dsa` | `glm_5_2_nvfp4__sm_103__tp8` | SM103 TP8 server (`runtime.py`: invokes `host_page_retention` and checks `post_moe_hop` after warmup) | `sm_103`, `tp8` (`world=tp=moe_tp=8, ep=1, adp=False`), `_TP8_PATTERN`, BF16 MTP layer, FP8 KV, linear MTP-Eagle `draft_len=5` |
| `kimi_k3_vl` | `kimi_k3_nvfp4__sm_107__helix16_moetp16ep1` | SM107 ULL Helix CP16 gen server (`StepShellEvents`: executor core pinning + periodic refresh + GIL switch interval) | `sm_107`, `helix, cp=16, tp=1, adp=False, moe=(16,1)`, `use_nccl_for_alltoall=False`, `fifo_version==2`, `cuda_graph_config` set |

## Implementation Differences

- **`glm_moe_dsa/sm_103__tp8`**: invokes [`host_page_retention`](host_page_retention.md) after warmup and verifies post-MoE hop fast paths on `after_warmup`.
- **`kimi_k3_vl/helix16` (`StepShellEvents`)**: pins the Python executor thread to dedicated CPU cores, periodically refreshes affinity (`PIN_REFRESH_ITERS`), and tunes Python's GIL switch interval (`GIL_SWITCH_US`) to reduce host jitter on ULL decode steps.
