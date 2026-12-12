<!-- SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved. -->
<!-- SPDX-License-Identifier: Apache-2.0 -->

# Speculative & Sampling — Weight & Table Preprocessing

- **Lossless 12-Bit Draft-Head Encoding & Quantized Draft-Head Replicas**:
  - `minimax_m3` (`draft_head_reference.py`, `dspark_draft_head.py`, `dspark_draft_head_fp4.py`, `m3_1_dep/drafter_mxfp8.py`): converts BF16 draft-head and drafter MLP/attention weights into lossless 12-bit packed fragments or MXFP8/NVFP4 replicas at load time to reduce verify/draft bandwidth.
- **Draft-Head Vocab Sharding & Eagle3 Replicated Embedding Alignment**:
  - `minimax_m3` (`dspark_glue_install.py`), `kimi_k31` (`rubin_dflash2_worker.py`), `kimi_k3_vl` (`dspark/worker.py`): pre-shard vocab draft heads (`vocab / TP`) and align token embedding tables during initialization so verify/Markov kernels operate on contiguous local vocab slices.
- **In-Tree DFlash/MTP Layer Weight Packing**:
  - `glm_moe_dsa` (`glm_mtp_bf16_utils.py`, `mtp_eh_proj_n6144_k3072_bf16.py`), `glm5_next` (`weights.py`): pre-slice MTP `eh_proj` and MTP MoE weights into target rank layouts at load time.
