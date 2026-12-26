<!-- SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved. -->
<!-- SPDX-License-Identifier: Apache-2.0 -->

# Selective Output Zeroing & Segmented Prefill Quantization

Zeroes only active rank/expert output slices prior to `scatter_add` (rather than `torch.zeros_like` over full output tensors) or assigns disjoint CTA-owned segments for contention-free prefill quantization.

## Eligibility & Adoption Statistics

- **Governing Hardware Principle & Dimensions**: Zeros only active rank/token rows before `scatter_add` (avoiding full-tensor `memset`) or assigns disjoint CTA row segments for contention-free prefill quant. (*Tracked dimensions*: `M`, `Parallelism (EP)`, `Arch`)
- **Eligibility Condition**: All MoE models using `scatter_add` expert outputs or quantized prefill MoE (`moe`).
- **Eligible (Architecture / Config Conditions)**: **12/13** Models (**48/49** Targets)
  - *Eligible breakdown*: `beam` (1), `deepseek_v3` (1), `deepseek_v41` (3), `glm5_next` (4), `glm_moe_dsa` (4), `gpt_oss` (1), `inkling2` (1), `kimi_k31` (7), `kimi_k3_vl` (7), `minimax_m3` (11), `mistral_large4` (6), `qwen4_exp` (2)
- **Adopted (Actually Used)**: **2/13** Models (**4/49** Targets) — **16.7%** of eligible models / **8.3%** of eligible targets

**Observed Adoption by `M` Regime** (`Targets (Models)`):

| `M = 1..8` | `M = 9..32` | `M = 33..64` | `M = 65..512` | `M > 512` |
|---|---|---|---|---|
| 4 (2) | 4 (2) | 4 (2) | 2 (2) | 1 (1) |

- **Stratified by Architecture**: `SM100`: **0/12** | `SM103`: **1/22** | `SM107`: **3/26** | `SM120`: **0/0**
- **Stratified by Parallelism**: `DEP/EP-All`: **1/17** | `TP/TEP`: **2/26** | `Helix/Ctx`: **1/5**
- **Observed Alternative Paths (Non-Adopted Eligible Targets)**: Standard `torch.zeros_like` output initialization or atomic `scatter_add` without selective row mask (**44**)

## Performance Gain Hypothesis & Resource Trade-offs

- **Performance Gain Hypothesis**:
  - **Avoids Full-Tensor `memset` & Quantization Contention**: Zeroes only active token/rank rows prior to `scatter_add` and assigns disjoint CTA row segments so prefill quantization writes have zero inter-CTA write conflicts.
- **Limitations, Resource Costs & Prerequisites**:
  - **Index Bookkeeping Overhead**: Requires precomputing active row masks/segments; beneficial mainly when active tokens are sparse relative to padded buffer capacity.
- **Composable With**: `Fused MoE FC1`, `W4A8 / Compact Prefill Grouped GEMM`, `CUTEDSL` / `TRTLLM-Gen` MoE runners
- **Slot-Exclusive / Resource-Contention Conflicts**: `Slot-Exclusive`: `Full-Tensor torch.zeros_like` / atomic memset, `MEGAMOE_CUTEDSL` (writes straight into pre-allocated buckets).

## Target Adoption & Active Shape Ranges

| Family | Target | Active Shape / Row Range | Implementation & Notes |
|---|---|---|---|
| `kimi_k31` | `kimi_k31_pro_nvfp4__sm_107__dep16`, `tep8`, `helix8` | Routed `FC2` finalize steps (`M = 1..256`+) | `rubin_moe_zero_rows.py`, `rubin_moe_output_memset.py` |
| `glm_moe_dsa` | `glm_5_2_nvfp4__sm_103__tep4` | `DECODE_MAX_ROWS=64`, `PREFILL_MIN_ROWS=65..8192`, `moe_frontend_zero` (`<= 512`) | `cute_dsl_moe_zero.py`, `moe_frontend_zero.py`, `moe_prefill_quantize_segmented.py` |
