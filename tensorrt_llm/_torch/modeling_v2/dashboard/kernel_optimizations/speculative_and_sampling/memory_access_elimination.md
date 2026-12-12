<!-- SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved. -->
<!-- SPDX-License-Identifier: Apache-2.0 -->

# Speculative & Sampling — Memory Access Elimination (Fusion & L2 Reuse)

- **One-Launch DSpark Markov Chain & Post-Chain Tail Epilogue (`S4` / `S4FE`)**:
  - `minimax_m3` (`dspark_markov_chain.py`, `dspark_markov_bias.py`, `m31_markov_epilogue.py`, `markov_glue.py`) & `kimi_k3_vl` (`k3_dspark_markov_chain.py`, `k3_markov.py`): execute all `draft_len` intra-block Markov steps and cross-rank argmax inside a single GPU launch without returning to Python between draft positions.
- **Fused Eagle3 Capture + Chunk-Norm + Draft-Input (`capture_norm` / `draft_input`)**:
  - `minimax_m3` (`m31_capture_norm.py`, `m31_chunk_norm.py`, `m31_draft_input.py`, `m31_tail_glue_op`, `s1bFoldSm107.cu`, `dsparkDrafterInputsSm107.cu`): fuse hidden-state capture with `fc_norm`, concatenate chunks, run embedding lookup + RMSNorms, and feed the drafter in single launches.
- **Fused DFlash2 Conv + AllReduce + Add + RMSNorm & Context Merge**:
  - `kimi_k31/sm_103__tep` (`dflash2_ar_conv_add_rmsnorm.py`, `dflash2_conv_add_rmsnorm.py`), `minimax_m3` (`dflash_merge.py`, `dspark_ctx_store.py`, `dspark_prefill_store.py` 1 call per context chunk, `dspark_qk_norm_rope.py`), `kimi_k3_vl` (`k3_ctx_kv.py`, `k3_spec_accept.py`).
- **Fused Speculative Step Tail Fold (`spec_step_fold`)**:
  - `minimax_m3` (`M3SpecStepFold` / `M3DSparkStepFold`, `m31_slot_scatter.py`, `m31_step_gather.py`), `kimi_k3_vl/helix16` (`OverlapFixupFold`): fold sampler slot writes and next-step input gathers into one tail kernel.
- **In-Forward Verify + Accept + Draft (`glm5_next`)**:
  - `glm_5_3_flash_nvfp4__sm_10x__tp4` (`step.cpp`, `mtp_gn.cu`) & `default_mtp_fused` (`Glm5NextMtpStep`): eliminate worker-boundary logits transfers by verifying, accepting, updating KDA, and drafting inside one `forward` / CUDA graph.
