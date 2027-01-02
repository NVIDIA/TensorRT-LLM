<!-- SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved. -->
<!-- SPDX-License-Identifier: Apache-2.0 -->

# Bucketed Symmetric Heaps, `moe_fc1_kblock` & Linear Scale Contract

Sizes symmetric NVLink MegaMoE buffers per token bucket, aligns FC1 k-blocks for grouped GEMMs, or keeps NVFP4 scales linear (`pre_moe_fp4_linear`) to match low-latency MoE consumers.

## Eligibility & Adoption Statistics

- **Governing Hardware Principle & Dimensions**: Pre-sizes NVLink symmetric heaps by token bucket, tiles FC1 weights in `[N/128][K/256]` 16KB TMA boxes (`moe_fc1_kblock`), and requires `LINEAR` activation scales to avoid 128-row padding during token gather/A2A. (*Tracked dimensions*: `M` Buckets, `Scale Layout (LINEAR vs 128x4)`, `Parallelism (DEP)`)
- **Eligibility Condition**: NVFP4/MXFP4/FP8 MoE models using MegaMoE symmetric buckets or custom CuTe DSL MoE layouts (`moe`).
- **Eligible (Architecture / Config Conditions)**: **12/13** Models (**48/49** Targets)
  - *Eligible breakdown*: `beam` (1), `deepseek_v3` (1), `deepseek_v41` (3), `glm5_next` (4), `glm_moe_dsa` (4), `gpt_oss` (1), `inkling2` (1), `kimi_k31` (7), `kimi_k3_vl` (7), `minimax_m3` (11), `mistral_large4` (6), `qwen4_exp` (2)
- **Adopted (Actually Used)**: **4/13** Models (**6/49** Targets) — **33.3%** of eligible models / **12.5%** of eligible targets

**Observed Adoption by `M` Regime** (`Targets (Models)`):

| `M = 1..8` | `M = 9..32` | `M = 33..64` | `M = 65..512` | `M > 512` |
|---|---|---|---|---|
| 6 (4) | 5 (3) | 4 (3) | 4 (3) | 2 (2) |

- **Stratified by Architecture**: `SM100`: **1/12** | `SM103`: **3/22** | `SM107`: **4/26** | `SM120`: **0/0**
- **Stratified by Parallelism**: `DEP/EP-All`: **4/17** | `TP/TEP`: **2/26** | `Helix/Ctx`: **0/5**
- **Observed Alternative Paths (Non-Adopted Eligible Targets)**: Standard dynamic `MEGAMOE_CUTEDSL` / `TRTLLM-Gen` MoE buffers (`LINEAR` activation scale itself is shared across 48/49 MoE targets via `fp4_quantize` / `mxfp8_quantize`) (**42**)

## Performance Gain Hypothesis & Resource Trade-offs

- **Performance Gain Hypothesis**:
  - **16KB TMA Boxed Weights & Token-Gather Scale Compatibility**: `moe_fc1_kblock` aligns `[N/128][K/256]` weights to 16KB TMA boxes; `LINEAR` activation scales avoid `pad_up(M, 128)` bloat and allow direct per-token indexing during MoE gather/AllToAll.
- **Limitations, Resource Costs & Prerequisites**:
  - **Fixed Bucket Memory Reservation & Load-Time Packing**: Symmetric bucket heaps reserve peak NVLink memory upfront, and `moe_fc1_kblock` requires load-time weight repacking.
- **Composable With**: `MEGAMOE_CUTEDSL`, `Fused Router+TopK+Quant`, `Epilogue Pre-Quant` (`LINEAR` mode), `MegaMoE Weight Packing`
- **Slot-Exclusive / Resource-Contention Conflicts**: `Slot-Exclusive` (scale layout): `128x4` / `R128c4` Swizzled Activation Scales (breaks token gather/A2A indexing).

## Target Adoption & Active Shape Ranges

| Family | Target | Active Shape / Row Range | Implementation & Notes |
|---|---|---|---|
| `deepseek_v41` | `flash_nvfp4__sm_103__dep` | Generation DEP buckets `M <= _MOE_MAX_T=8192` | `megamoe_workspace.py` |
| `kimi_k31` | `kimi_k31_pro_nvfp4__sm_107__dep16` | Generation DEP16 bucket buffers | `rubin_megamoe.py` (`MegaMoeWorkspace`) |
| `glm_moe_dsa` | `glm_5_2_nvfp4__sm_107__high_throughput` | Generation buckets (`64/128/192`+) | `kernels/moe/constants.py` |
| `glm_moe_dsa` | `glm_5_2_nvfp4__sm_103__tep4` | Decode `M <= 64` & prefill `65..8192` | `moe_fc1_kblock.py` + `moe_prefill_nvfp4_gg2.py` (compact-M128) |
| `glm_moe_dsa` | `glm_5_2_nvfp4__sm_107__low_latency` | Decode `M <= 24` (`FUSED_ROUTER_MAX_TOKENS`) | `pre_moe_fp4_linear.py` (linear E4M3 NVFP4 scales) |
| `qwen4_exp` | `qwen3_8_flash_next_fp8__sm_10x__default` | Decode `M <= 8` (`_MOE_TPB_MAX_ROWS=8`) | `moe_tpb_decode__decode.py` (128-row intermediate block tiling) |
