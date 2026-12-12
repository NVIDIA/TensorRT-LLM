<!-- SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved. -->
<!-- SPDX-License-Identifier: Apache-2.0 -->

# Linear — Weight & Table Preprocessing

- **MXFP8 Exact Bit-Recovery from BF16 Checkpoints (`m31_mxfp8_recover.py`)**:
  - `minimax_m3` inspects BF16 linear weights at load time; where weights are exact dequantizations of MXFP8, it recovers E4M3 + UE8M0 MXFP8 tensors lossless-exactly so decode/prefill run fast `tcgen05` MXFP8 GEMV/GEMMs (`drafter_mxfp8.py`, `m31_rubin_mxfp8.py`).
- **Lossless 12-Bit `lm_head` / Draft-Head Encoding (`m3_target_head.py`, `draft_head_reference.py`)**:
  - `minimax_m3` encodes BF16 vocab-sharded `lm_head` and draft-head weights into packed 12-bit fragments at load time for low-M verify streaming.
- **Alternative Quantized Copies of BF16 Draft / Head Projections**:
  - `minimax_m3` (`dspark_draft_head.py`, `dspark_draft_head_fp4.py`, `m3_1_dep/drafter_mxfp8.py`) builds quantized MXFP8/NVFP4 copies of BF16 drafter projections/head shards at load time.
  - `qwen3_5` (`_nvfp4_recipes.py`) materializes per-kernel NVFP4/FP8 weight layouts (`W4A16` Marlin vs. `W4A4` SM120 vs. `FP8`) during `load_weights`.
- **Load-Time Multi-Matrix Concatenation & Swizzling**:
  - `glm_moe_dsa` (`cute_dsl_qkva_ix_fold.py`, `cute_dsl_q_b_ix_wq_b.py`), `kimi_k3_vl` (`k3_kda_attn_kernel.py` packed `3208x7168`), `gpt_oss` (`swizzleBlockScales.cu`): concatenate/swizzle linear weights once at weight load so runtime runs fused GEMMs without slicing/transposing.
- **Host-Shared Weight Chunking (`chunk_broker.py`)**:
  - `qwen4_exp` & `deepseek_v41` (`engram_table/`) arrange offloaded host lookup tables in `memfd` / pinned pages across ranks during initialization.
