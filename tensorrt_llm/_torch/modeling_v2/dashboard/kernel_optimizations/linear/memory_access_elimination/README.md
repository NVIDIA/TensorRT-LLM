<!-- SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved. -->
<!-- SPDX-License-Identifier: Apache-2.0 -->

# Linear — Memory Access Elimination

- [epilogue_prequant_fusion_and_slot_handoff.md](epilogue_prequant_fusion_and_slot_handoff.md) — Epilogue Pre-Quantization Fusion & `m3_prequant.SLOT` Handoff
- [fused_gate_up_swiglu_situ_and_quant.md](fused_gate_up_swiglu_situ_and_quant.md) — Fused `gate|up` + SwiGLU/SiTU (+ Quantization)
- [fused_gemm_ar_push_and_embed_firstnorm.md](fused_gemm_ar_push_and_embed_firstnorm.md) — Fused GEMM+`AR_PUSH` & Embed+FirstNorm
- [sandwich_gemv_and_dual_source_front_back_fusion.md](sandwich_gemv_and_dual_source_front_back_fusion.md) — Sandwich & Front/Back Boundary-Eating GEMVs (`RMSNorm`/`x+x2`/`SLOT` -> GEMV -> `RoPE+Quant`/`Lamport`/`x_slab`)
- [packed_qkv_indexer_projections_and_l2_prefetch.md](packed_qkv_indexer_projections_and_l2_prefetch.md) — Multi-Output Projection Packing & Weight-Byte L2 Prefetch
