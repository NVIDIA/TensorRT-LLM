<!-- SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved. -->
<!-- SPDX-License-Identifier: Apache-2.0 -->

# MXFP8 Exact Bit-Recovery & Quantized Draft-Head Replicas

Recovers lossless E4M3 + UE8M0 MXFP8 tensors from BF16 checkpoint weights that originated as exact MXFP8 dequantizations, or builds MXFP8/NVFP4 replicas of BF16 drafter/head projections at load time.

## Target Adoption & Active Shape Ranges

| Family | Target | Active Shape / Row Range | Implementation & Notes |
|---|---|---|---|
| `minimax_m3` | All 6 `minimax_m3_1_flash_*` targets (`tp2`, `tp4`, `tp8`, `dep`, `tp2ctx`, `dep2ctx`) | Decode MXFP8 GEMV/GEMM (`M <= 48` & `> 32` pinned CuTe DSL / `>= 8192` cuBLASLt) | `ops/mxfp8_recover.py` (bit-exact BF16 -> MXFP8 weight recovery at load time) |
| `minimax_m3` | `m3_1_flash_*` (`tp2`, `tp4`, `tp8`, `dep`) | DSpark drafter decode `M <= 8` (`DRAFTER_MXFP8`, `DHEAD_MX8`, `DRAFT_HEAD_NVFP4`) | `drafter_mxfp8.py`, `dspark_draft_head.py`, `dspark_draft_head_fp4.py` |
