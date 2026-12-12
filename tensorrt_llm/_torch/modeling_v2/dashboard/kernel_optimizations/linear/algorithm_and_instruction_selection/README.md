<!-- SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved. -->
<!-- SPDX-License-Identifier: Apache-2.0 -->

# Linear — Algorithm & Instruction Selection

- [tgv_2cta_and_cluster_splitk_bf16.md](tgv_2cta_and_cluster_splitk_bf16.md) — TGV 2-CTA Teardown & Cluster Split-K BF16 GEMMs
- [tcgen05_blockscaled_decode_gemv_and_swap_ab.md](tcgen05_blockscaled_decode_gemv_and_swap_ab.md) — `tcgen05` Block-Scaled Decode GEMVs & Pinned GEMMs
- [swap_ab_gemm.md](swap_ab_gemm.md) — Swap-AB (`B @ A^T` MMA Orientation for Low-M Decode & MegaMoE)
- [tmem_multi_accumulator_split_acc_and_nacc.md](tmem_multi_accumulator_split_acc_and_nacc.md) — TMEM Multi-Accumulator Chains (`split_acc` & `nacc`)
- [w4a16_w8a16_cuda_core_gemv_and_marlin_ladder.md](w4a16_w8a16_cuda_core_gemv_and_marlin_ladder.md) — Weight-Bandwidth-Bound W4A16/W8A16 GEMV & Marlin Ladder
- [inline_ptx_quant_epilogue_and_tma_gemv.md](inline_ptx_quant_epilogue_and_tma_gemv.md) — Inline PTX Quantization Epilogues, TMA GEMV & CUDA-Core FMA Mixers
