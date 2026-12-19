<!-- SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved. -->
<!-- SPDX-License-Identifier: Apache-2.0 -->

# MegaMoE (`MEGAMOE_CUTEDSL`) & System-Scope Atomic Synchronization

Runs persistent CuTe DSL MegaMoE (`MEGAMOE_CUTEDSL`) over NVLink symmetric memory with relaxed system-scope stores (`st_relaxed_sys_b64`) across DEP/EP ranks.

## Eligibility & Adoption Statistics

- **Governing Hardware Principle & Dimensions**: Overlaps NVLink symmetric-memory token dispatch, grouped MMA, and combine inside one persistent kernel using `st_relaxed_sys_b64` across `DEP` ranks. (*Tracked dimensions*: `Parallelism (DEP)`, `M`, `Arch`)
- **Eligibility Condition**: Attention-DP + EP MoE generation targets (`moe` & `dep` & `has_decode`).
- **Eligible (Architecture / Config Conditions)**: **10/13** Models (**15/49** Targets)
  - *Eligible breakdown*: `deepseek_v3` (1), `deepseek_v41` (1), `glm5_next` (1), `glm_moe_dsa` (1), `gpt_oss` (1), `kimi_k31` (4), `kimi_k3_vl` (1), `minimax_m3` (1), `mistral_large4` (2), `qwen4_exp` (2)
- **Adopted (Actually Used)**: **5/13** Models (**6/49** Targets) — **50.0%** of eligible models / **40.0%** of eligible targets

**Observed Adoption by `M` Regime** (`Targets (Models)`):

| `M = 1..8` | `M = 9..32` | `M = 33..64` | `M = 65..512` | `M > 512` |
|---|---|---|---|---|
| 6 (5) | 6 (5) | 6 (5) | 5 (4) | 1 (1) |

- **Stratified by Architecture**: `SM100`: **0/7** | `SM103`: **2/9** | `SM107`: **4/9** | `SM120`: **0/0**
- **Stratified by Parallelism**: `DEP/EP-All`: **6/15** | `TP/TEP`: **0/0** | `Helix/Ctx`: **0/0**
- **Observed Alternative Paths (Non-Adopted Eligible Targets)**: Separate `NVLinkOneSided` A2A + `CUTEDSL` / TRTLLM-Gen grouped MoE (`deepseek_v3`, `gpt_oss`, `qwen4_exp`, `mistral_large4/dep`, defaults) (**9**)
- **Observed Hardware Constraints & Measured Caveats**:
  - `glm_moe_dsa/ht`: splits `GenphaseTokenComm` ahead of `block_scaled_swap_ab_mega_moe_kernel_gen_specialized` (`_DIRECT_STAGE_MAX_TOKENS=64`, deferred reduce buckets `64/128/192`).

## Performance Gain Hypothesis & Resource Trade-offs

- **Performance Gain Hypothesis**:
  - **Single-Kernel Dispatch + Grouped MMA + Combine**: Eliminates separate `NVLinkOneSided` dispatch/combine kernel launches and global staging buffers; `st_relaxed_sys_b64` trims heavy release fences on system-scope NVLink flags.
- **Limitations, Resource Costs & Prerequisites**:
  - **Symmetric Heap Memory & Static Warmup Constraints**: Requires pre-allocated NVLink symmetric heaps sized per bucket, static EP warmup placement, and careful memory-ordering fences around relaxed system atomics.
- **Composable With**: `Bucketed Symmetric Heaps & LINEAR Scale`, `Async A2A Compute Overlap`, `Rubin Dual-Die Expert Sharding`, `Folded EPLB Placement`, `MoE Tail Deferred Top-K`
- **Slot-Exclusive / Resource-Contention Conflicts**: `Slot-Exclusive` (same MoE dispatch/GEMM/combine): `Persistent Small-M MoE / FC12` (TP/Helix), `Separate NVLinkOneSided A2A + CUTEDSL Grouped MoE` (`dep2` prefill).

## Target Adoption & Active Shape Ranges

| Family | Target | Active Shape / Row Range | Implementation & Notes |
|---|---|---|---|
| `deepseek_v41` | `flash_nvfp4__sm_103__dep` | Generation DEP8/DEP32 (`M <= _MOE_MAX_T=8192`) | `cute_dsl_megamoe_nvfp4.py`, `megamoe.py` |
| `glm_moe_dsa` | `glm_5_2_nvfp4__sm_107__high_throughput` | Generation DEP4/DEP16 (`_DIRECT_STAGE_MAX_TOKENS=64`, deferred reduce buckets `64/128/192`) | `block_scaled_swap_ab_mega_moe_kernel_gen_specialized.py`, `kernels/moe/ptx.py` (`st_relaxed_sys_b64`) |
| `kimi_k31` | `kimi_k31_pro_mxfp4__sm_103__dep` | Generation DEP16 (`M <= 256` / bucketed) | `w4a8_ep_moe_fused.py` |
| `kimi_k31` | `kimi_k31_pro_nvfp4__sm_107__dep16` | Generation DEP16 (`0 < M <= _MOE_ROUTE_MAX_M`) | `rubin_megamoe.py` |
| `kimi_k3_vl` | `kimi_k3_nvfp4__sm_107__dep16` | Generation DEP16 (`_K3_DEP16_MOE_BACKENDS=("MEGAMOE_CUTEDSL", "CUTEDSL")`) | `MEGAMOE_CUTEDSL` |
| `minimax_m3` | `minimax_m3_1_flash_nvfp4__sm_107__dep` | Generation DEP4/8/16 (`M <= _SM107_GENPHASE_MAX_TOKENS_PER_RANK`) | `RubinInferenceGenphaseMegaMoE` + `corun_band` / `se_side` |
