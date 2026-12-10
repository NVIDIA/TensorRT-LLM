<!-- SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved. -->
<!-- SPDX-License-Identifier: Apache-2.0 -->

# Aux CUDA Stream

## Introduction

Uses engine `aux_stream` handles and CUDA events during CUDA graph capture to overlap independent projections, RoPE/cache updates, and shared vs. routed MoE branches, or to isolate SMs and offload graph-breaking copies onto side streams.

## Adoption Statistics

- **Models**: 10/13 (76.9%)
- **Targets**: 42/49 (85.7%)
- **Score**: 1.626
- **Adopted by**: `deepseek_v3` (1), `deepseek_v41` (3), `glm5_next` (4), `glm_moe_dsa` (4), `kimi_k31` (7), `kimi_k3_vl` (7), `minimax_m3` (11), `mistral_large4` (3: `sm_103__dep`, `sm_107__dep`, `sm_107__tp`), `qwen3_5` (1), `qwen4_exp` (1: `nvfp4`; `fp8` imports or serializes depending on path).

## Implementation Differences

- **Standard `maybe_execute_in_parallel`** (`multi_stream_utils.py`): used across `kimi_k31`, `glm5_next/sm_100`, `glm_moe_dsa/low_latency`, `minimax_m3`, `mistral_large4`, and `qwen3_5` decode; automatically serializes outside `do_multi_stream()` and calls recursive `record_stream` in eager mode.
- **Split `fork` / delayed `join`** (`kimi_k3_vl/ops/common/sm107_streams.py`, `helix8`): separates fork from join so independent ops stay overlapped longer until downstream consumption.
- **Raw CUDA events & thresholded forks**: `qwen3_5` prefill forks `in_proj_ba` above `_BA_FORK_MIN_ROWS`; `minimax_m3` `_m3_fc_fork` overlaps Eagle3 draft-head capture work across speculative steps.
- **SM partitioning & copy isolation**: `minimax_m3_1/dep` uses Green Context SM splits (`se_side.py`); `minimax_m3/m31_capture_fork.py` moves `cudaMemcpy2DAsync` capture copies off the main stream to protect PDL edges.
