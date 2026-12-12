<!-- SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved. -->
<!-- SPDX-License-Identifier: Apache-2.0 -->

# mHC & Residual — Memory Access Pattern Optimization

- **Multi-Stream 4x Hidden Residual Collapse/Expand Layout**:
  - `deepseek_v41` (`hc_collapse.py`, `hc_post_collapse_norm.py`), `glm5_next` (`mhc.py`, `mhc_post_mapping.py`), `qwen4_exp` (`hcAllreduceInjectNorm.cu`): keeps the 4 residual copies contiguous in `[tokens, 4, hidden]` / `[4, tokens, hidden]` so Sinkhorn mixing vectorizes loads/stores across the 4 streams.
- **7-CTA 1024-Column Hidden Slicing & Lamport Mailbox Consumption**:
  - `kimi_k3_vl` (`k3r_attn_res/ull/kernel.py`, `ull/prepared.py`): slices 7168-hidden tensors cleanly into 7 CTAs × 1024 columns per cluster; `prepared.py` reads directly from either local buffers or Lamport mailboxes.
  - `kimi_k31/sm_103__tep` (`attn_res_mailbox_add_rmsnorm.py`): reads MoE tail outputs directly from the Lamport mailbox without copying to intermediate buffers.
- **Contiguous Swizzled Pre-Quantized Output Layout**:
  - `qwen3_5` (`gemma_add_rmsnorm_nvfp4.py`), `deepseek_v41` (`csa2_rms_norm_mxfp8.py`, `nvfp4_fp8_quantize.py`), `minimax_m3` (`spAddNormqSm107.cu`, `ctxBoundaryNormQuantSm107.cu`): emit swizzled block scales (`128x4` / `R128c4`) during residual+norm writes.
