<!-- SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved. -->
<!-- SPDX-License-Identifier: Apache-2.0 -->

# mHC & Residual — Memory Access Elimination

- [lagged_post_sinkhorn_pre_norm_fusion.md](lagged_post_sinkhorn_pre_norm_fusion.md) — Lagged Post-Map + Sinkhorn + Pre-Map + RMSNorm Boundary Fusion
- [attn_res_residual_ar_norm_fusion.md](attn_res_residual_ar_norm_fusion.md) — AttnRes + Residual + AllReduce + RMSNorm Fusion
- [fused_add_rmsnorm_quant_and_token_major_norm.md](fused_add_rmsnorm_quant_and_token_major_norm.md) — Fused Add + RMSNorm + Quantization & Token-Major Gated Norm
