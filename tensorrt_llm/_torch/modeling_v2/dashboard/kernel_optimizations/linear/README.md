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

## Cross-Optimization `M`-Spectrum Adoption Matrix

Counts below list **`Targets (Models)`** observed using each technique across token-row (`M`) regimes (out of **49** total Targets / **13** Model families).

| Optimization Technique | Adopted / Eligible | `M = 1..8` | `M = 9..32` | `M = 33..64` | `M = 65..512` | `M > 512` |
|---|---|---|---|---|---|---|
| [BF16 Split-K / TGV 2-CTA](algorithm_and_instruction_selection/tgv_2cta_and_cluster_splitk_bf16.md) | **22/48** | 22 (6) | 16 (6) | 13 (4) | 1 (1) | 0 |
| [`tcgen05` Block-Scaled Decode GEMV / Pinned GEMM](algorithm_and_instruction_selection/tcgen05_blockscaled_decode_gemv_and_swap_ab.md) | **25/46** | 25 (6) | 25 (6) | 21 (6) | 12 (5) | 11 (3) |
| [Swap-AB (`B @ A^T` MMA Orientation)](algorithm_and_instruction_selection/swap_ab_gemm.md) | **33/48** | 33 (6) | 33 (6) | 28 (6) | 21 (6) | 11 (4) |
| [TMEM `split_acc` (Dual Accumulators)](algorithm_and_instruction_selection/tmem_multi_accumulator_split_acc_and_nacc.md) | **3/13** | 3 (1) | 0 | 0 | 0 | 0 |
| [TMEM `nacc` (Multi-Acc `j % nacc`)](algorithm_and_instruction_selection/tmem_multi_accumulator_split_acc_and_nacc.md) | **8/44** | 8 (1) | 8 (1) | 5 (1) | 0 | 0 |
| [W4A16/W8A16 GEMV & Marlin](algorithm_and_instruction_selection/w4a16_w8a16_cuda_core_gemv_and_marlin_ladder.md) | **10/38** | 10 (3) | 3 (2) | 1 (1) | 0 | 0 |
| [Inline PTX Quant / C++ TMA GEMV / FMA Mixer](algorithm_and_instruction_selection/inline_ptx_quant_epilogue_and_tma_gemv.md) | **16/48** | 16 (4) | 15 (4) | 2 (2) | 2 (2) | 1 (1) |
| [PDL Pre-Wait Weight Streaming / Early Release](overlap/pdl_gemm_prewait_and_early_release.md) | **29/49** | 29 (8) | 28 (8) | 18 (5) | 1 (1) | 1 (1) |
| [Rubin SM107 uGPU SM-Domain Locality](overlap/ugpu_die_locality_scheduling.md) | **4/26** | 4 (1) | 4 (1) | 1 (1) | 0 | 0 |
| [Persistent TMA/TMEM Pipelines & Router Co-Sched](overlap/tma_tmem_persistent_pipelines_and_router_co_schedule.md) | **11/48** | 11 (3) | 11 (3) | 5 (3) | 3 (2) | 3 (2) |
| [Weight Scale Swizzle (`128x4` / K-major)](memory_access_pattern/swizzled_block_scales_r128c4_and_128x4.md) | **35/47** | 35 (11) | 35 (11) | 35 (11) | 35 (11) | 35 (11) |
| [Runtime Activation Swizzle (`R128c4` / `128x4`)](memory_access_pattern/swizzled_block_scales_r128c4_and_128x4.md) | **30/36** | 28 (8) | 28 (8) | 25 (8) | 9 (7) | 11 (8) |
| [Lossless 12-Bit `lm_head` Coding](memory_access_pattern/lossless_12bit_lm_head_packing.md) | **6/44** | 6 (1) | 0 | 0 | 0 | 0 |
| [Direct Row-Strided Outputs (Zero Staging)](memory_access_pattern/swapped_ab_and_row_strided_outputs.md) | **18/48** | 18 (3) | 18 (3) | 12 (3) | 6 (1) | 6 (1) |
| [Host-Resident `memfd` + `SCM_RIGHTS` Tables](memory_access_pattern/host_resident_fd_shared_tables.md) | **5/47** | 5 (2) | 5 (2) | 5 (2) | 5 (2) | 5 (2) |
| [Epilogue Pre-Quant Fusion (`SLOT` / Norm+Quant)](memory_access_elimination/epilogue_prequant_fusion_and_slot_handoff.md) | **27/49** | 24 (6) | 24 (6) | 19 (7) | 6 (4) | 9 (4) |
| [Fused `gate\|up` + SwiGLU/SiTU (+ Quant)](memory_access_elimination/fused_gate_up_swiglu_situ_and_quant.md) | **5/49** | 3 (2) | 4 (3) | 4 (3) | 2 (2) | 2 (2) |
| [GEMM + Direct Peer `AR_PUSH`](memory_access_elimination/fused_gemm_ar_push_and_embed_firstnorm.md) | **18/37** | 18 (5) | 10 (3) | 6 (1) | 1 (1) | 0 |
| [Layer-0 `Embed + FirstNorm`](memory_access_elimination/fused_gemm_ar_push_and_embed_firstnorm.md) | **9/49** | 9 (2) | 6 (1) | 5 (1) | 0 | 0 |
| [Sandwich Forward (`Norm`/`x+x2`/`SLOT` -> GEMV)](memory_access_elimination/sandwich_gemv_and_dual_source_front_back_fusion.md) | **11/44** | 11 (2) | 8 (1) | 5 (1) | 0 | 0 |
| [Sandwich Backward (GEMV -> `RoPE`/`x_slab`/`AR`)](memory_access_elimination/sandwich_gemv_and_dual_source_front_back_fusion.md) | **19/44** | 19 (5) | 10 (3) | 5 (1) | 0 | 0 |
| [Multi-Proj Packing & Weight L2 Prefetch](memory_access_elimination/packed_qkv_indexer_projections_and_l2_prefetch.md) | **12/49** | 11 (3) | 11 (4) | 4 (3) | 2 (1) | 0 |
| [MXFP8 Bit-Recovery & Quant Draft Replicas](weight_preprocessing/mxfp8_exact_bit_recovery_and_head_replicas.md) | **6/49** | 6 (1) | 4 (1) | 1 (1) | 1 (1) | 2 (1) |
| [12-Bit `lm_head` Load-Time Coding](weight_preprocessing/lossless_12bit_coding_and_nvfp4_recipes.md) | **6/44** | 6 (1) | 0 | 0 | 0 | 0 |
| [Multi-Layout NVFP4 Recipes / Proj Packing](weight_preprocessing/lossless_12bit_coding_and_nvfp4_recipes.md) | **7/49** | 7 (4) | 7 (4) | 7 (4) | 7 (4) | 7 (4) |
