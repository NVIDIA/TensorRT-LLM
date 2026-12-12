<!-- SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved. -->
<!-- SPDX-License-Identifier: Apache-2.0 -->

# `aux_stream` Shared Expert, Green Context SM Split & Co-Run Band

Overlaps shared-expert computation with routed MoE execution via `aux_stream`, few-SM persistent shared-expert co-scheduling, or CUDA Green Context SM hard partitioning.

## Eligibility & Adoption Statistics

- **Eligibility Condition**: MoE models with a parallel shared expert (`shared_exp`) or aux-stream MoE overlap (`moe`).
- **Eligible (Architecture / Config Conditions)**: **12/13** Models (**48/49** Targets)
  - *Eligible breakdown*: `beam` (1), `deepseek_v3` (1), `deepseek_v41` (3), `glm5_next` (4), `glm_moe_dsa` (4), `gpt_oss` (1), `inkling2` (1), `kimi_k31` (7), `kimi_k3_vl` (7), `minimax_m3` (11), `mistral_large4` (6), `qwen4_exp` (2)
- **Adopted (Actually Used)**: **9/13** Models (**24/49** Targets) — **75.0%** of eligible models / **50.0%** of eligible targets

## Target Adoption & Active Shape Ranges

| Family | Target | Active Shape / Row Range | Implementation & Notes |
|---|---|---|---|
| `minimax_m3` | `minimax_m3_1_flash_nvfp4__sm_107__dep` | `33 <= M <= 64` serial (`corun_band.py` overlaps router+quant); `65 <= M <= 128` (`se_side.py` 184 main / 28 side SM Green Context on 212-SM GPU) | `ops/green_partition.py`, `se_side.py`, `corun_band.py` |
| `kimi_k3_vl` | `sm_100` (2) & `sm_107` (`helix8*`, `helix16`) | `M <= 8` (`k3_shared_persist` few-SM co-run) & `M > 8` (`ull/shared.py`) | `k3_shared_persist.py` + `fork_join` |
| `deepseek_v41` | `flash_nvfp4__sm_103__dep2` | Context shared-expert overlap `M >= 12288` (`_SHARED_OVERLAP_MIN_ROWS=12288`) | `aux_stream` overlap in `modeling.py` |
| `glm5_next` | `glm_5_3_flash_nvfp4__sm_10x__tp4` | Shared fork threshold `T >= 512` (`kMoeShForkMinTokens=512`) inside `step.cpp` | C++ `StepProgram` shared-expert fork |
| `qwen4_exp` | `qwen3_8_flash_next_fp8__sm_10x__default` | Decode shared-expert co-run `5 <= M <= 8` (`_MOE_TPB_SHARED_MIN_ROWS.._MOE_FRONT_MAX_ROWS`) | `moe_tpb_decode__decode.py` + `aux_stream` |
| `deepseek_v3` / `kimi_k31` / `glm_moe_dsa` | All decode/context targets with `aux_stream` | All multi-stream eligible steps (`do_multi_stream()`) | `maybe_execute_in_parallel` (shared expert vs. routed MoE) |
| `mistral_large4` | `sm_103__dep`, `sm_107__dep`, `sm_107__tp` | All multi-stream eligible steps (`do_multi_stream()`) | `maybe_execute_in_parallel` (routed MoE vs. attention/parallel branches; no shared expert) |
