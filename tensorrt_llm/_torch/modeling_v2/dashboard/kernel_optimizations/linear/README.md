<!-- SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved. -->
<!-- SPDX-License-Identifier: Apache-2.0 -->

# Linear Kernel Optimizations

Covers BF16, FP8, MXFP8, and NVFP4 dense GEMMs/GEMVs, split-K / TGV / Marlin variants, LM head projections, and dense MLP linear/activation fusions across Modeling V2.

- [standard_ops.md](standard_ops.md) — Reusable `catalog/gemm/`, `catalog/activation/`, `catalog/quantization/` ops and consolidation candidates
- [`algorithm_and_instruction_selection/`](algorithm_and_instruction_selection/README.md) — TGV 2-CTA & cluster split-K, `tcgen05` GEMV, Swap-AB (`B @ A^T`), TMEM `split_acc`/`nacc`, W4A16/W8A16 GEMV & Marlin, inline PTX/TMA GEMV
- [`overlap/`](overlap/README.md) — PDL GEMM pre-wait & early release, Rubin uGPU SM locality scheduling, TMA+TMEM pipelines & router co-scheduling
- [`memory_access_pattern/`](memory_access_pattern/README.md) — Swizzled `R128c4`/`128x4` scales, 12-bit lossless LM head packing, swapped A/B & row-strided outputs, `memfd` host tables
- [`memory_access_elimination/`](memory_access_elimination/README.md) — Epilogue prequant fusion & `SLOT`, fused `gate|up+SwiGLU/SiTU`, GEMM+`AR_PUSH` & Embed+FirstNorm, Sandwich front/back boundary-eating GEMVs, packed projections & L2 prefetch
- [`weight_preprocessing/`](weight_preprocessing/README.md) — MXFP8 exact bit recovery & draft-head replicas, 12-bit coding, NVFP4 recipes & scale swizzling
