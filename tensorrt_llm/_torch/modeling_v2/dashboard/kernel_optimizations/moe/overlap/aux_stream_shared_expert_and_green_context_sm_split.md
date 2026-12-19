<!-- SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved. -->
<!-- SPDX-License-Identifier: Apache-2.0 -->

# `aux_stream` Shared Expert, Green Context SM Split & Co-Run Band

Overlaps shared-expert computation with routed MoE execution via `aux_stream`, few-SM persistent shared-expert co-scheduling, or CUDA Green Context SM hard partitioning.

## Eligibility & Adoption Statistics

- **Governing Hardware Principle & Dimensions**: Executes shared expert or MoE sub-branches concurrently with routed MoE on remaining SMs (`aux_stream` fork or hard `184/28` SM Green Context partition at wave-tail `M=65..128`). (*Tracked dimensions*: `M`, `Shared Expert Presence`, `SM Count`, `Arch`)
- **Eligibility Condition**: MoE models with a parallel shared expert (`shared_exp`) or aux-stream MoE overlap (`moe`).
- **Eligible (Architecture / Config Conditions)**: **12/13** Models (**48/49** Targets)
  - *Eligible breakdown*: `beam` (1), `deepseek_v3` (1), `deepseek_v41` (3), `glm5_next` (4), `glm_moe_dsa` (4), `gpt_oss` (1), `inkling2` (1), `kimi_k31` (7), `kimi_k3_vl` (7), `minimax_m3` (11), `mistral_large4` (6), `qwen4_exp` (2)
- **Adopted (Actually Used)**: **9/13** Models (**24/49** Targets) — **75.0%** of eligible models / **50.0%** of eligible targets

**Observed Adoption by `M` Regime** (`Targets (Models)`):

| `M = 1..8` | `M = 9..32` | `M = 33..64` | `M = 65..512` | `M > 512` |
|---|---|---|---|---|
| 21 (6) | 20 (5) | 21 (6) | 21 (6) | 17 (6) |

- **Stratified by Architecture**: `SM100`: **7/12** | `SM103`: **11/22** | `SM107`: **14/26** | `SM120`: **0/0**
- **Stratified by Parallelism**: `DEP/EP-All`: **11/17** | `TP/TEP`: **9/26** | `Helix/Ctx`: **4/5**
- **Observed Alternative Paths (Non-Adopted Eligible Targets)**: Serialized or inline-folded shared expert (`minimax_m3` TP targets fuse shared+routed inside `m3_moe_engine`/`tail`, `gpt_oss`/`beam`/`inkling2` have no shared expert) (**24**)
- **Observed Hardware Constraints & Measured Caveats**:
  - `minimax_m3_1/dep`: `33 <= M <= 64` uses `corun_band`; `65 <= M <= 128` switches to `se_side` (`184/28` SM Green Context partition on 212-SM SM107).
  - `glm5_next/nvfp4_tp4` forks shared expert only from `T >= 512`; `deepseek_v41/dep2` forks from `M >= 12288`.

## Performance Gain Hypothesis & Resource Trade-offs

- **Performance Gain Hypothesis**:
  - **Hides Shared Expert Behind Routed MoE Wave Tails**: Executing the shared expert on `aux_stream` (or dedicated `28`-SM Green Context partition alongside `184`-SM routed MoE) fills idle SMs left by routed expert wave tails (`M = 33..512+`).
- **Limitations, Resource Costs & Prerequisites**:
  - **SM Contention at Low `M` & Stream Sync Overhead**: At tiny `M` (`<= 32`), cross-stream event sync or SM sharing can hurt routed/shared latency (`se_side` helps specifically at `65..128` wave tail; `T >= 512` in `glm5_next`).
- **Composable With**: `W4A8 / CUTEDSL Grouped GEMM`, `Precision-Tiered Router` (`corun_band` `33..64`), `FC1 L2 Prefetch`, `Async Engram Overlap`
- **Slot-Exclusive / Resource-Contention Conflicts**: `Slot-Exclusive` (shared expert execution): `Fused MoE Front` / `Inline Shared+Routed Tail` (where shared expert is folded directly into MoE main/tail kernels). `Resource-Budget Contention`: `se_side` (`184/28` SM Green Context) contends with `M <= 32` low-occupancy kernels or `Hoisted Router`.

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
