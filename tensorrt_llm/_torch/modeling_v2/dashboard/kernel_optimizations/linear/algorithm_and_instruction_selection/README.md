<!-- SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved. -->
<!-- SPDX-License-Identifier: Apache-2.0 -->

# Linear — Algorithm & Instruction Selection

- [inline_ptx_quant_epilogue_and_tma_gemv.md](inline_ptx_quant_epilogue_and_tma_gemv.md) — Inline PTX Quantization Epilogues, TMA GEMV & CUDA-Core FMA Mixers
- [swap_ab_gemm.md](swap_ab_gemm.md) — Swap-AB (`B @ A^T` MMA Orientation for Low-M Decode & MoE)
- [tcgen05_blockscaled_decode_gemv_and_swap_ab.md](tcgen05_blockscaled_decode_gemv_and_swap_ab.md) — `tcgen05` Block-Scaled Decode GEMVs & Swapped-AB GEMMs
- [tgv_2cta_and_cluster_splitk_bf16.md](tgv_2cta_and_cluster_splitk_bf16.md) — TGV 2-CTA Teardown & Cluster Split-K BF16 GEMMs
- [tmem_multi_accumulator_split_acc_and_nacc.md](tmem_multi_accumulator_split_acc_and_nacc.md) — TMEM Multi-Accumulator Chains (`split_acc` & `nacc`)
- [w4a16_w8a16_cuda_core_gemv_and_marlin_ladder.md](w4a16_w8a16_cuda_core_gemv_and_marlin_ladder.md) — Weight-Bandwidth-Bound W4A16/W8A16 GEMV & Marlin Ladder

## Axis Adoption & Dimension Summary

Counts show **`Targets (Models)`** across `M`, `K` (`<=768` / `769..3584` / `>=4096`), and `N` (`<=512` / `513..8192` / `>=12288`) regimes.

| Optimization | Adopted / Eligible | Governing Dimensions | `M=1..8` | `M=9..32` | `M=33..64` | `M=65..512` | `M>512` | `K` (`S / M / L`) | `N` (`S / M / W`) |
|---|---|---|---|---|---|---|---|---|---|
| [Inline PTX Quantization Epilogues, TMA GEMV & CUDA-Core FMA Mixers](inline_ptx_quant_epilogue_and_tma_gemv.md) | **16/48** | `M`, `N`, `Arch` | 16 (4) | 15 (4) | 2 (2) | 2 (2) | 1 (1) | — | 9 (3) / 15 (4) / 2 (1) |
| [Swap-AB (`B @ A^T` MMA Orientation for Low-M Decode & MoE)](swap_ab_gemm.md) | **33/48** | `M`, `N`, `Arch` | 33 (6) | 33 (6) | 28 (6) | 21 (6) | 11 (4) | — | 14 (3) / 33 (6) / 17 (4) |
| [`tcgen05` Block-Scaled Decode GEMVs & Swapped-AB GEMMs](tcgen05_blockscaled_decode_gemv_and_swap_ab.md) | **25/46** | `M`, `K`, `N`, `Arch` | 25 (6) | 25 (6) | 21 (6) | 12 (5) | 11 (3) | 9 (2) / 25 (6) / 25 (6) | 4 (2) / 25 (6) / 15 (4) |
| [TGV 2-CTA Teardown & Cluster Split-K BF16 GEMMs](tgv_2cta_and_cluster_splitk_bf16.md) | **22/48** | `M`, `N`, `K`, `Arch` | 22 (6) | 16 (6) | 13 (4) | 1 (1) | 0 | 8 (2) / 22 (6) / 21 (6) | 12 (4) / 22 (6) / 10 (3) |
| [`split_acc` (2 TMEM Accumulators for Pre-GEMV RMSNorm / Dual-Source / Exact Split-2)](tmem_multi_accumulator_split_acc_and_nacc.md) | **3/13** | `M`, `K`, `Input Structure`, `Arch` | 3 (1) | 0 | 0 | 0 | 0 | 3 (1) / 2 (1) / 0 | — |
| [`nacc` (Multi-Accumulator `j % nacc` Chains Breaking Serial `M128xN8` MMA Dependency)](tmem_multi_accumulator_split_acc_and_nacc.md) | **8/44** | `M`, `K`, `Arch` | 8 (1) | 8 (1) | 5 (1) | 0 | 0 | 6 (1) / 8 (1) / 8 (1) | — |
| [Weight-Bandwidth-Bound W4A16/W8A16 GEMV & Marlin Ladder](w4a16_w8a16_cuda_core_gemv_and_marlin_ladder.md) | **10/38** | `M`, `N`, `Arch` | 10 (3) | 3 (2) | 1 (1) | 0 | 0 | — | 10 (3) / 10 (3) / 3 (2) |
