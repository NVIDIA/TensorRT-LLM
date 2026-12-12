<!-- SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved. -->
<!-- SPDX-License-Identifier: Apache-2.0 -->

# Swapped-AB Tiles & Direct Row-Strided Outputs

Orients A/B operands in persistent MMA loops for higher tensor-core utilization at low `M`, or writes outputs directly into row-strided target slices without staging buffers.

## Target Adoption & Active Shape Ranges

| Family | Target | Active Shape / Row Range | Implementation & Notes |
|---|---|---|---|
| `glm_moe_dsa` | `glm_5_2_nvfp4__sm_103__tep4` | Decode dense & TGV projections `M <= 64` | `_swapped_dense_gemm_persistent.py`, `_swapped_tgv_gemm.py` |
| `mistral_large4` | All 6 `mistral_large4` targets (`sm_103`/`107` x `tp`/`tep`/`dep`) | Pre-quantized FP8 128x128 linear layers | `fp8_prequantized_swap_ab_gemm.py` (single DeepGEMM swapped-AB launch) |
| `minimax_m3` | `m3_1_flash_*` (`tp2`, `tp4`, `tp8`), `m3_*` | Draft head GEMMs (`M <= 48`) | `m3_draft_head_gemm.py` (writes FlashInfer MXFP8 GEMM straight to row-strided slice) |
