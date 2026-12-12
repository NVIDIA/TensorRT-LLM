<!-- SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved. -->
<!-- SPDX-License-Identifier: Apache-2.0 -->

# Linear Kernel Optimizations

Covers BF16, FP8, MXFP8, and NVFP4 dense GEMMs/GEMVs, split-K / TGV / Marlin variants, LM head projections, and dense MLP linear/activation fusions across Modeling V2.

- [standard_ops.md](standard_ops.md) — Reusable `catalog/gemm/`, `catalog/activation/`, `catalog/quantization/` ops and consolidation candidates
- [algorithm_and_instruction_selection.md](algorithm_and_instruction_selection.md) — TGV 2-CTA teardown, cluster split-K, tcgen05 GEMV, W4A16 Marlin vs. W4A4, inline PTX epilogues
- [overlap.md](overlap.md) — PDL early triggers/pre-wait, aux-stream forks, uGPU SM locality, intra-kernel router CTA co-scheduling
- [memory_access_pattern.md](memory_access_pattern.md) — R128c4 UE8M0 / NVFP4 swizzled scales, swapped operands, lossless 12-bit LM head, row-strided outputs
- [memory_access_elimination.md](memory_access_elimination.md) — Epilogue prequant fusion, `m3_prequant.SLOT`, SwiGLU/SiTU quantize fusion, L2 weight prefetch
- [weight_preprocessing.md](weight_preprocessing.md) — `m31_mxfp8_recover`, load-time 12-bit packing, scale folding, draft-head FP8/NVFP4 copies
