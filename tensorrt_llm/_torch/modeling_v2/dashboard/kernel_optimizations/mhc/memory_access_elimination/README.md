<!-- SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved. -->
<!-- SPDX-License-Identifier: Apache-2.0 -->

# mHC & Residual — Memory Access Elimination

- [attn_res_residual_ar_norm_fusion.md](attn_res_residual_ar_norm_fusion.md) — AttnRes + Residual + AllReduce + RMSNorm Fusion
- [fused_add_rmsnorm_quant_and_token_major_norm.md](fused_add_rmsnorm_quant_and_token_major_norm.md) — Fused Add + RMSNorm + Quantization & Token-Major Gated Norm
- [lagged_post_sinkhorn_pre_norm_fusion.md](lagged_post_sinkhorn_pre_norm_fusion.md) — Lagged Post-Map + Sinkhorn + Pre-Map + RMSNorm Boundary Fusion

## Axis Adoption & Dimension Summary

Counts show **`Targets (Models)`** across `M` regimes and the technique's primary governing dimensions.

| Optimization | Adopted / Eligible | Governing Dimensions | `M=1..8` | `M=9..32` | `M=33..64` | `M=65..512` | `M>512` |
|---|---|---|---|---|---|---|---|
| [AttnRes + Residual + AR + RMSNorm Fusion](attn_res_residual_ar_norm_fusion.md) | **14/14** | `M`, `Snapshot Depth`, `Parallelism (TP vs EP)` | 14 (2) | 14 (2) | 14 (2) | 14 (2) | 14 (2) |
| [Fused Add + RMSNorm + Quant (`MXFP8`/`NVFP4`)](fused_add_rmsnorm_quant_and_token_major_norm.md) | **7/36** | `M`, `Quant Precision`, `Arch` | 5 (2) | 5 (2) | 3 (3) | 2 (2) | 3 (3) |
| [Token-Major Gated RMSNorm (No Transpose)](fused_add_rmsnorm_quant_and_token_major_norm.md) | **11/21** | `M`, `Linear Attn (KDA / GDN)` | 11 (4) | 11 (4) | 11 (4) | 11 (4) | 11 (4) |
| [Lagged Post + Sinkhorn + Pre + Norm Fusion](lagged_post_sinkhorn_pre_norm_fusion.md) | **7/9** | `M`, `mHC Residual (4 streams)` | 7 (3) | 7 (3) | 7 (3) | 7 (3) | 6 (3) |
