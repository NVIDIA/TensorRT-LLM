<!-- SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved. -->
<!-- SPDX-License-Identifier: Apache-2.0 -->

# MXFP8 Exact Bit-Recovery & Quantized Draft-Head Replicas

Recovers lossless E4M3 + UE8M0 MXFP8 tensors from BF16 checkpoint weights that originated as exact MXFP8 dequantizations, or builds MXFP8/NVFP4 replicas of BF16 drafter/head projections at load time.

## Eligibility & Adoption Statistics

- **Governing Hardware Principle & Dimensions**: Load-time bit-exact recovery of MXFP8 from dequantized BF16 halves `N x K` HBM weight bytes across all `M` (for GEMV & cuBLASLt) without precision loss. (*Tracked dimensions*: `Weight Precision Origin`, `N x K` Weight Bandwidth, `Arch`)
- **Eligibility Condition**: Targets with BF16 linear/draft-head weights runnable on faster quantized `tcgen05` MXFP8/NVFP4 kernels.
- **Eligible (Architecture / Config Conditions)**: **13/13** Models (**49/49** Targets)
  - *Eligible breakdown*: `beam` (1), `deepseek_v3` (1), `deepseek_v41` (3), `glm5_next` (4), `glm_moe_dsa` (4), `gpt_oss` (1), `inkling2` (1), `kimi_k31` (7), `kimi_k3_vl` (7), `minimax_m3` (11), `mistral_large4` (6), `qwen3_5` (1), `qwen4_exp` (2)
- **Adopted (Actually Used)**: **1/13** Models (**6/49** Targets) — **7.7%** of eligible models / **12.2%** of eligible targets

- **Stratified by Checkpoint Weight Format**: `BF16-dequantized-from-MXFP8`: **6/6** | `Native FP8/NVFP4/BF16`: **0/43**
- **Stratified by Architecture**: `SM100`: **0/12** | `SM103`: **0/22** | `SM107`: **6/26** | `SM120`: **0/1**
- **Observed Alternative Paths (Non-Adopted Eligible Targets)**: Targets whose linear weights are natively stored quantized in checkpoint (FP8/NVFP4) or remain true BF16 (**43**)
- **Observed Hardware Constraints & Measured Caveats**:
  - `mxfp8_recover.py`: recovers MXFP8 only when checkpoint BF16 weights match bit-exact dequantization of E4M3 x UE8M0; otherwise retains BF16.

## Performance Gain Hypothesis & Resource Trade-offs

- **Performance Gain Hypothesis**:
  - **Halves Weight HBM Bandwidth Bit-Exactly**: Recovering E4M3 + UE8M0 tensors from BF16 checkpoints that originated as MXFP8 unlocks `tcgen05` MXFP8 GEMV/cuBLASLt throughput (2× smaller weights) with zero numerical loss.
- **Limitations, Resource Costs & Prerequisites**:
  - **Checkpoint Provenance Gate & Extra Weight Memory**: Works only when load-time bit-exact verification passes; creating quantized drafter replicas (`DHEAD_MX8`, `DRAFT_HEAD_NVFP4`) duplicates weights in GPU VRAM.
- **Composable With**: `tcgen05 Decode GEMV`, `Swap-AB MXFP8`, `Weight Scale Swizzle`, `Pinned cuBLASLt`, `uGPU Locality`
- **Slot-Exclusive / Resource-Contention Conflicts**: `Slot-Exclusive` (same weight tensor): `BF16 Low-M Split-K` / `12-Bit LM Head Coding` (for weights kept in BF16).

## Target Adoption & Active Shape Ranges

| Family | Target | Active Shape / Row Range | Implementation & Notes |
|---|---|---|---|
| `minimax_m3` | All 6 `minimax_m3_1_flash_*` targets (`tp2`, `tp4`, `tp8`, `dep`, `tp2ctx`, `dep2ctx`) | Decode MXFP8 GEMV/GEMM (`M <= 48` & `> 32` pinned CuTe DSL / `>= 8192` cuBLASLt) | `ops/mxfp8_recover.py` (bit-exact BF16 -> MXFP8 weight recovery at load time) |
| `minimax_m3` | `m3_1_flash_*` (`tp2`, `tp4`, `tp8`, `dep`) | DSpark drafter decode `M <= 8` (`DRAFTER_MXFP8`, `DHEAD_MX8`, `DRAFT_HEAD_NVFP4`) | `drafter_mxfp8.py`, `dspark_draft_head.py`, `dspark_draft_head_fp4.py` |
