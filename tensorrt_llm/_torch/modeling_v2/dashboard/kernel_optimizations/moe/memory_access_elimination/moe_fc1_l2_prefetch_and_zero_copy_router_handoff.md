<!-- SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved. -->
<!-- SPDX-License-Identifier: Apache-2.0 -->

# FC1 Weight L2 Prefetch & Zero-Copy Router / Handoff Buffers

Prefetches routed-expert FC1 weights into L2 cache ahead of grouped GEMMs, or passes router inputs / NVFP4 activations through existing resident buffers without extra replication or copies.

## Eligibility & Adoption Statistics

- **Governing Hardware Principle & Dimensions**: Prefetches routed-expert FC1 weights into L2 before grouped GEMM (`M <= 64`) or passes NVFP4/router buffers directly without copies. (*Tracked dimensions*: `M`, `Expert Weight Bytes / L2`, `Arch`)
- **Eligibility Condition**: All MoE models (`moe`).
- **Eligible (Architecture / Config Conditions)**: **12/13** Models (**48/49** Targets)
  - *Eligible breakdown*: `beam` (1), `deepseek_v3` (1), `deepseek_v41` (3), `glm5_next` (4), `glm_moe_dsa` (4), `gpt_oss` (1), `inkling2` (1), `kimi_k31` (7), `kimi_k3_vl` (7), `minimax_m3` (11), `mistral_large4` (6), `qwen4_exp` (2)
- **Adopted (Actually Used)**: **2/13** Models (**6/49** Targets) — **16.7%** of eligible models / **12.5%** of eligible targets

**Observed Adoption by `M` Regime** (`Targets (Models)`):

| `M = 1..8` | `M = 9..32` | `M = 33..64` | `M = 65..512` | `M > 512` |
|---|---|---|---|---|
| 4 (2) | 3 (2) | 2 (2) | 1 (1) | 2 (1) |

- **Stratified by Architecture**: `SM100`: **0/12** | `SM103`: **2/22** | `SM107`: **4/26** | `SM120`: **0/0**
- **Stratified by Parallelism**: `DEP/EP-All`: **2/17** | `TP/TEP`: **4/26** | `Helix/Ctx`: **0/5**
- **Observed Alternative Paths (Non-Adopted Eligible Targets)**: Standard on-demand TMA expert loads & explicit buffer routing (**42**)

## Performance Gain Hypothesis & Resource Trade-offs

- **Performance Gain Hypothesis**:
  - **Warms Expert Weights in L2 & Drops Copies**: Prefetching cold routed-expert FC1 weights hides HBM latency at low `M`, while zero-copy router/NVFP4 handoffs eliminate staging buffers.
- **Limitations, Resource Costs & Prerequisites**:
  - **L2 Eviction Risk Under Large Active Expert Counts**: When many experts fire in a batch, expert weight footprints far exceed L2 size and aggressive prefetching can evict useful activations.
- **Composable With**: `MEGAMOE_CUTEDSL`, `CUTEDSL` Grouped GEMM, `aux_stream Shared Expert`
- **Slot-Exclusive / Resource-Contention Conflicts**: `Resource-Budget Contention`: excessive FC1 weight prefetching at large active expert counts can thrash L2 cache lines needed by `K/V` or dense activations.

## Target Adoption & Active Shape Ranges

| Family | Target | Active Shape / Row Range | Implementation & Notes |
|---|---|---|---|
| `glm_moe_dsa` | `glm_5_2_nvfp4__sm_103__tep4`, `sm_103__tp8` | Decode (`M <= 64` in `tep4`, `M <= 16` in `tp8` cross-layer) | `cute_dsl_moe_l2_prefetch.py`, `moe_decode_l2_prefetch.py`, `cross_layer_expert_prefetch/` |
| `minimax_m3` | `minimax_m3_1_flash_nvfp4__sm_107__dep`, `tp4`, `tp2ctx`, `dep2ctx` | `dep`: all decode router calls; `tp4`: `M=8` `x4_bufs` handoff; `tp2ctx`: prefill `M >= 4097` (`TP2CTX_SP_LOGITS`) | `router_operand.py`, `router_split.py`, `tp4c1/post_nvfp4_handoff.py` |
