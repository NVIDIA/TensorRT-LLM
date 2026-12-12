<!-- SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved. -->
<!-- SPDX-License-Identifier: Apache-2.0 -->

# mHC & Residual — Overlap

- **Lagged Split-Boundary & Side-Stream mHC Coefficients**:
  - `deepseek_v41` (`hc_lagged_coefficients.py`, `hc_coefficients.py`): separates calculation of the Sinkhorn/pre/post mix coefficients onto `aux_stream` alongside independent attention/Engram work before the main stream collapses the 4 residual streams.
- **PDL Pre-Wait & Early Trigger on Residual/Norm Boundaries**:
  - `kimi_k31` (`attn_res.py`, `rubin_attn_res.py`, `rubin_attn_res_lamport_add_rmsnorm.py`, `rmsnorm_release.py`): launches AttnRes+RMSNorm with PDL prologues and triggers dependent GEMMs early.
  - `qwen3_5` (`_gemma_add_rmsnorm_early_trigger.py`), `glm_moe_dsa/sm_107__high_throughput` (`rmsnorm_early_trigger.py`), `minimax_m3` (`spAddNormqSm107.cu`, `ctxBoundaryNormQuantSm107.cu`): release dependent consumer grids before final tail stores finish.
- **Engram Gate Co-Overlap**:
  - `deepseek_v41` (`engram_gate_fused.py`, `engram_gate.py`): overlaps Engram lookup/exchange on `aux_stream` before gating into the 4 mHC residual streams.
