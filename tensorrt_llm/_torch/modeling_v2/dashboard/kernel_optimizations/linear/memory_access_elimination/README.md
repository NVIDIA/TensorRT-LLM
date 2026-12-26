<!-- SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved. -->
<!-- SPDX-License-Identifier: Apache-2.0 -->

# Linear — Memory Access Elimination

- [epilogue_prequant_fusion_and_slot_handoff.md](epilogue_prequant_fusion_and_slot_handoff.md) — Epilogue Pre-Quantization Fusion & `m3_prequant.SLOT` Handoff
- [fused_gate_up_swiglu_situ_and_quant.md](fused_gate_up_swiglu_situ_and_quant.md) — Fused `gate|up` + SwiGLU/SiTU (+ Quantization)
- [fused_gemm_ar_push_and_embed_firstnorm.md](fused_gemm_ar_push_and_embed_firstnorm.md) — Fused GEMM+`AR_PUSH` & Embed+FirstNorm
- [packed_qkv_indexer_projections_and_l2_prefetch.md](packed_qkv_indexer_projections_and_l2_prefetch.md) — Multi-Output Projection Packing & Weight-Byte L2 Prefetch
- [sandwich_gemv_and_dual_source_front_back_fusion.md](sandwich_gemv_and_dual_source_front_back_fusion.md) — Sandwich & Front/Back Boundary-Eating GEMVs (`RMSNorm`/`x+x2`/`SLOT` -> GEMV -> `RoPE+Quant`/`Lamport`/`x_slab`)

## Axis Adoption & Dimension Summary

Counts show **`Targets (Models)`** across `M`, `K` (`<=768` / `769..3584` / `>=4096`), and `N` (`<=512` / `513..8192` / `>=12288`) regimes.

| Optimization | Adopted / Eligible | Governing Dimensions | `M=1..8` | `M=9..32` | `M=33..64` | `M=65..512` | `M>512` | `K` (`S / M / L`) | `N` (`S / M / W`) |
|---|---|---|---|---|---|---|---|---|---|
| [Epilogue Pre-Quantization Fusion & `m3_prequant.SLOT` Handoff](epilogue_prequant_fusion_and_slot_handoff.md) | **27/49** | `M`, `K`, `N` (Avoids `N/128` Duplicate Prologue Quant), `Precision` | 24 (6) | 24 (6) | 19 (7) | 6 (4) | 9 (4) | 13 (2) / 26 (6) / 27 (7) | 7 (3) / 27 (7) / 12 (4) |
| [Fused `gate|up` + SwiGLU/SiTU (+ Quantization)](fused_gate_up_swiglu_situ_and_quant.md) | **5/49** | `M`, `N (2 x Intermediate Width)`, `Arch` | 3 (2) | 4 (3) | 4 (3) | 2 (2) | 2 (2) | — | 0 / 3 (2) / 2 (2) |
| [Fused GEMM + Direct Peer Workspace Push (`AR_PUSH`)](fused_gemm_ar_push_and_embed_firstnorm.md) | **18/37** | `M`, `Topology (Attn-TP>1 / Helix)`, `K` (`split <= 4`), `Arch` | 18 (5) | 10 (3) | 6 (1) | 1 (1) | 0 | 12 (3) / 12 (3) / 8 (1) | — |
| [Fused Layer-0 Embedding + First RMSNorm (`Embed + FirstNorm`)](fused_gemm_ar_push_and_embed_firstnorm.md) | **9/49** | `M`, `H (Hidden Width)`, `Arch` | 9 (2) | 6 (1) | 5 (1) | 0 | 0 | — | — |
| [Multi-Output Projection Packing & Weight-Byte L2 Prefetch](packed_qkv_indexer_projections_and_l2_prefetch.md) | **12/49** | `M`, `N` (`N_packed = sum N_i`), `K` (Weight Bytes in L2) | 11 (3) | 11 (4) | 4 (3) | 2 (1) | 0 | 3 (1) / 12 (4) / 9 (3) | 6 (2) / 12 (4) / 2 (1) |
| [Forward Boundary Eating (Pre-GEMV `RMSNorm` / Dual-Source `x + x2` / `tma_x + tma_x2` / `SLOT`)](sandwich_gemv_and_dual_source_front_back_fusion.md) | **11/44** | `M`, `K`, `Input Precision`, `Arch` | 11 (2) | 8 (1) | 5 (1) | 0 | 0 | 9 (2) / 10 (2) / 8 (1) | — |
| [Backward Boundary Eating (`RoPE+Quant` Producer / `Lamport` / `x_slab` / `AttnRes` Sandwich)](sandwich_gemv_and_dual_source_front_back_fusion.md) | **19/44** | `M`, `K`, `Topology (Attn-TP>1 / Helix)`, `Arch` | 19 (5) | 10 (3) | 5 (1) | 0 | 0 | 12 (3) / 13 (4) / 8 (1) | — |
