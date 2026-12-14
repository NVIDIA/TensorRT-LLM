<!-- SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved. -->
<!-- SPDX-License-Identifier: Apache-2.0 -->

# Persistent TMA/TMEM Pipelines & `o_proj` Router Co-Scheduling

Overlaps asynchronous TMA weight transfers, Tensor Memory (TMEM) weight staging, MMA computation, and epilogue stores—or co-schedules MoE router CTAs inside the `o_proj` GEMV grid.

## Eligibility & Adoption Statistics

- **Governing Hardware Principle & Dimensions**: Two hardware levers: (a) staging full `Short-K <= 896` weights in TMEM (`splitk_tmem`) or CLC persistent mainloop across wide `M`/`N`; (b) co-scheduling MoE router CTAs inside `o_proj` grid (`TP4WC_HOIST_ROWS=8`). (*Tracked dimensions*: `M`, `K`, `N`, `Arch`)
- **Eligibility Condition**: Blackwell/Rubin SM100/103/107 targets (`!sm120`).
- **Eligible (Architecture / Config Conditions)**: **12/13** Models (**48/49** Targets)
  - *Eligible breakdown*: `beam` (1), `deepseek_v3` (1), `deepseek_v41` (3), `glm5_next` (4), `glm_moe_dsa` (4), `gpt_oss` (1), `inkling2` (1), `kimi_k31` (7), `kimi_k3_vl` (7), `minimax_m3` (11), `mistral_large4` (6), `qwen4_exp` (2)
- **Adopted (Actually Used)**: **3/13** Models (**11/49** Targets) — **25.0%** of eligible models / **22.9%** of eligible targets

**Observed Adoption by `M` Regime** (`Targets (Models)`):

| `M = 1..8` | `M = 9..32` | `M = 33..64` | `M = 65..512` | `M > 512` |
|---|---|---|---|---|
| 11 (3) | 11 (3) | 5 (3) | 3 (2) | 3 (2) |

**Observed Adoption by `K` (Reduction Depth) Regime** (`Targets (Models)`):

| `Short-K (<= 768)` | `Mid-K (769..3584)` | `Long-K (>= 4096)` |
|---|---|---|
| 5 (2) | 11 (3) | 10 (2) |

**Observed Adoption by `N` (Output Width) Regime** (`Targets (Models)`):

| `Narrow-N (<= 512)` | `Standard-N (513..8192)` | `Wide-N (>= 12288)` |
|---|---|---|
| 2 (2) | 11 (3) | 5 (1) |

- **Stratified by Architecture**: `SM100`: **0/12** | `SM103`: **1/22** | `SM107`: **10/26** | `SM120`: **0/0**
- **Observed Alternative Paths (Non-Adopted Eligible Targets)**: Remaining Blackwell/Rubin targets (37): use non-persistent Split-K / Swap-AB GEMVs or `cuBLASLt` (`deepseek_v41` switches to dense persistent CuTe DSL at `M >= 1024`, or `>= 128` for `N >= 16384`) (**37**)
- **Observed Hardware Constraints & Measured Caveats**:
  - `minimax_m3_1/tp4` `fused_o_proj` router co-scheduling applies specifically at `TP4WC_HOIST_ROWS = 8` (requires co-located MoE router downstream of `o_proj`).
  - `kimi_k3_vl/splitk_tmem` covers `B <= 32` (`<= 896` K staged in TMEM) and `splitk_tmem64` at `B = 64`.

## Performance Gain Hypothesis & Resource Trade-offs

- **Performance Gain Hypothesis**:
  - **TMEM Weight Staging (`splitk_tmem`) & Persistent CLC**: Staging full short-`K` weights (`<= 896`) in TMEM frees SMEM stages and eliminates ring refilling; persistent mainloops eliminate inter-wave CTA launch bubbles.
  - **Grid Co-Scheduling (`fused_o_proj` + Router)**: Hides MoE router latency entirely inside leftover SMs of the `o_proj` GEMV grid.
- **Limitations, Resource Costs & Prerequisites**:
  - **TMEM/SMEM Occupancy Pressure**: Persistent TMA/TMEM staging lowers CTA occupancy and strictly caps max `K` (`<= 896`) or `B` (`<= 32/64`).
  - **Brittle Fixed-Bucket Grid Coupling**: `tp4c1` router co-scheduling works only at exact `TP4WC_HOIST_ROWS = 8` and fixed arena layouts.
- **Composable With**: `Swap-AB` (`_swapped_dense_gemm_persistent`), `PDL Pre-Wait` / `PersistentPdlRole`, `Epilogue Pre-Quant` (`glm_mxf8_side`), `Hoisted Router` (`fused_o_proj` + `AR_PUSH` at `M=8`)
- **Slot-Exclusive / Resource-Contention Conflicts**: `Resource-Budget Contention`: `splitk_tmem` weight residency consumes TMEM cols (capping `K <= 896`, `B <= 32/64`) and reduces SMEM stages; `fused_o_proj` router co-scheduling competes for SMs if `o_proj` is wide and locks `M=8`.

## Target Adoption & Active Shape Ranges

| Family | Target | Active Shape / Row Range | Implementation & Notes |
|---|---|---|---|
| `kimi_k3_vl` | `kimi_k3_nvfp4__sm_107__helix16_moetp16ep1` | Decode `B <= 32` (`splitk_tmem`) & verify `B = 64` (`splitk_tmem64`, `splitk_situ64`) | `ull/splitk_tmem.py`, `ull/splitk_tmem64.py` (weights staged in TMEM across TMA/MMA warps) |
| `glm_moe_dsa` | `glm_5_2_nvfp4__sm_103__tep4` | Dense & block-scaled persistent projections (`M <= 64` & prefill) | `dense_gemm_persistent.py`, `dense_blockscaled_gemm_persistent.py` |
| `minimax_m3` | `minimax_m3_1_flash_nvfp4__sm_107__tp4` | `TP4WC_HOIST_ROWS = 8` (`bucket 8` decode steps) | `hoist/tp4c1/kernels/moe/router/fused_o_proj/` (co-schedules MoE router CTAs inside `o_proj` MXFP8 GEMV grid) |
| `minimax_m3` | All SM107 M3/M3.1 targets | Fused QKV producer GEMMs (`M <= 48` / context) | `kernels/qkv_fusion/plain_gemm.py` (persistent CLC mainloop) |
