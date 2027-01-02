<!-- SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved. -->
<!-- SPDX-License-Identifier: Apache-2.0 -->

# Warp-Specialized KDA, Producer Phases & SM Co-Scheduling

Overlaps heterogeneous work inside a single attention kernel or co-schedules concurrent CTAs on the same SMs via warp specialization.

## Eligibility & Adoption Statistics

- **Governing Hardware Principle & Dimensions**: Dedicated TMA producer / math consumer / epilogue warps in KDA/QKV producers, or co-schedules full-context decode with concurrent `q_b` / Top-K kernels. (*Tracked dimensions*: `M` (`<= 8..22`), `SM Co-Sharing`, `Arch`)
- **Eligibility Condition**: Blackwell/Rubin decode targets (`!sm120` & `has_decode`).
- **Eligible (Architecture / Config Conditions)**: **12/13** Models (**44/49** Targets)
  - *Eligible breakdown*: `beam` (1), `deepseek_v3` (1), `deepseek_v41` (2), `glm5_next` (4), `glm_moe_dsa` (4), `gpt_oss` (1), `inkling2` (1), `kimi_k31` (7), `kimi_k3_vl` (6), `minimax_m3` (9), `mistral_large4` (6), `qwen4_exp` (2)
- **Adopted (Actually Used)**: **3/13** Models (**4/49** Targets) — **25.0%** of eligible models / **9.1%** of eligible targets

**Observed Adoption by `M` Regime** (`Targets (Models)`):

| `M = 1..8` | `M = 9..32` | `M = 33..64` | `M = 65..512` | `M > 512` |
|---|---|---|---|---|
| 4 (3) | 2 (2) | 0 | 0 | 0 |

- **Stratified by Architecture**: `SM100`: **0/12** | `SM103`: **0/21** | `SM107`: **4/23** | `SM120`: **0/0**
- **Observed Alternative Paths (Non-Adopted Eligible Targets)**: Standard non-warp-specialized Triton / FLA / CuTe DSL attention & producer kernels (**40**)
- **Observed Hardware Constraints & Measured Caveats**:
  - `minimax_m3/tp8`: `TP2_ROWS=8`; `glm_moe_dsa/ll`: `LATENT_MAX_TOKENS=22`.

## Performance Gain Hypothesis & Resource Trade-offs

- **Performance Gain Hypothesis**:
  - **Overlaps TMA Loads, Math & Epilogue Inside 1 Kernel**: Warp specialization in KDA/QKV producers hides memory latency behind compute warps, while SM co-sharing lets full-context decode run beside `q_b` / Top-K.
- **Limitations, Resource Costs & Prerequisites**:
  - **Register Allocation Split & Low-`M` Restriction**: Dedicating warp roles shrinks active math warps per CTA and caps `M` (`<= 8..22`).
- **Composable With**: `Fused Conv1d+KDA+Norm`, `16-CTA Sparse Decode`, `PDL Early Trigger`, `Top-K SM Co-Sharing` (`_full_context_topk`)
- **Slot-Exclusive / Resource-Contention Conflicts**: `Resource-Budget Contention`: dedicated producer/epilogue warp splits lower math warps per CTA and lock `M <= 8..22`.

## Target Adoption & Active Shape Ranges

| Family | Target | Active Shape / Row Range | Implementation & Notes |
|---|---|---|---|
| `kimi_k3_vl` | `kimi_k3_nvfp4__sm_107__helix16_moetp16ep1` | Decode `B <= 8` (`q = 1`) and verify `q > 1` KDA steps | `kda/ull/kernel.py`: cluster-split KDA recurrence where a 5th warp computes `F_B` and multicasts alongside recurrence warps |
| `minimax_m3` | `minimax_m3_1_flash_nvfp4__sm_107__tp8`, `minimax_m3_nvfp4__sm_107__tp8` | Decode `M <= 8` (`TP2_ROWS=8`) | `m3_layer/phase_producer.py` / `producer_tp8.py` (Q/K/idxQ/idxK norm+RoPE+append executed as a specialized phase inside `m3_layer`) |
| `glm_moe_dsa` | `glm_5_2_nvfp4__sm_107__low_latency` | Full-context sparse decode `M <= 22` (`LATENT_MAX_TOKENS`) | `_full_context_topk.py` (streams `K=2048` Top-K on subset of SMs concurrently with MLA `q_b`) |
