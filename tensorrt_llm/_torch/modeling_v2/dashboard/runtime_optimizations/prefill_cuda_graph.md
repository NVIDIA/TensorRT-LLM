<!-- SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved. -->
<!-- SPDX-License-Identifier: Apache-2.0 -->

# Breakable / Piecewise Prefill CUDA Graph

## Introduction

Captures prefill execution using either `BreakableCUDAGraph` (`eager_on_graph` splitting capturable regions around eager breaks) or `piecewise` (`torch.compile`) graphs, reducing CPU launch overhead during context processing.

## Adoption Statistics

- **Models**: 5/13 (38.5%)
- **Targets**: 20/49 (40.8%)
- **Score**: 0.793
- **Adopted by**:
  - `deepseek_v41` (1): `flash_nvfp4__sm_103__dep2`
  - `glm_moe_dsa` (3): `sm_103__tp8`, `sm_107__high_throughput`, `sm_107__low_latency`
  - `kimi_k3_vl` (6): `sm_100__tp16*` (2), `sm_107` `tp1`, `dep16`, `helix8_moeep8`, `helix8_moetp2ep4`
  - `minimax_m3` (8): `m3` `sm103_tp4`, `sm107_tp2`/`tp4`/`tp8`; `m3_1` `tp2`, `tp2ctx`, `dep2ctx`, `dep`
  - `qwen4_exp` (2): `fp8`, `nvfp4`

## Implementation Differences

- **Breakable (`eager_on_graph`) only**: `qwen4_exp` (4 break points + `begin_step` to lift host prep out of capture), `kimi_k3_vl` (6 targets), `glm_moe_dsa/ht`, and `minimax_m3_1/tp2`.
- **Dual-pass `PassGraphPool`**: `deepseek_v41/dep2` (`prefill_graphs.py`) captures encoder and decoder replay passes into one shared pool from largest bucket to smallest.
- **Piecewise (`torch.compile`) & hybrid**: `minimax_m3` (`sm103_tp4`, `sm107_tp4`/`tp8`) supports `piecewise` only with `use_fx_for_pcg_fallback=False` to keep decode uncompiled; `m3_1` (`tp2ctx`/`dep2ctx`/`dep`) and `m3_sm107_tp2` support both `breakable` and `piecewise`; `glm_5_2_sm103__tp8` and `sm_107__low_latency` accept all backends.
