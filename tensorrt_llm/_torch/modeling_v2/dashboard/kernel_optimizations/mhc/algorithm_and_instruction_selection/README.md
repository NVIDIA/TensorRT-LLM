<!-- SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved. -->
<!-- SPDX-License-Identifier: Apache-2.0 -->

# mHC & Residual — Algorithm & Instruction Selection

- [cuda_core_fp32_mixer_and_7cta_attn_res.md](cuda_core_fp32_mixer_and_7cta_attn_res.md) — CUDA-Core FP32 Mixer, 7-CTA Cluster & Persistent AttnRes
- [deepgemm_mega_mhc_boundary.md](deepgemm_mega_mhc_boundary.md) — DeepGEMM Mega-mHC Boundary (`sm100_mega_mhc_impl`)

## Axis Adoption & Dimension Summary

Counts show **`Targets (Models)`** across `M` regimes and the technique's primary governing dimensions.

| Optimization | Adopted / Eligible | Governing Dimensions | `M=1..8` | `M=9..32` | `M=33..64` | `M=65..512` | `M>512` |
|---|---|---|---|---|---|---|---|
| [CUDA-Core FP32 Mixer & Persistent AttnRes](cuda_core_fp32_mixer_and_7cta_attn_res.md) | **14/30** | `M`, `H (Hidden/Stream Width)`, `Residual Family` | 14 (5) | 11 (5) | 8 (5) | 7 (5) | 7 (5) |
| [DeepGEMM Mega-mHC Boundary](deepgemm_mega_mhc_boundary.md) | **3/9** | `M`, `K` (Warmup Buckets), `mHC Residual`, `Arch` | 3 (1) | 3 (1) | 3 (1) | 3 (1) | 3 (1) |
