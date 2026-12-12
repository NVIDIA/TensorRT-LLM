<!-- SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved. -->
<!-- SPDX-License-Identifier: Apache-2.0 -->

# mHC & Residual — Weight & Parameter Preprocessing

- **Static mHC Sinkhorn / Dynamic-Mapping Projection Packing**:
  - `deepseek_v41` (`hc_mixes.py`, `common.py`) and `glm5_next` (`layers/mhc.py`, `weights.py`): pack `phi_pre`, `phi_post`, `phi_res` and static biases `b_pre`, `b_post`, `b_res` at weight-load time into contiguous FP32/BF16 buffers aligned for `mhc_gemm_sqrsum` / `hc_mega_boundary`.
- **AttnRes Snapshot Layer-Group Index Tables**:
  - `kimi_k31` (`_attn_res_common.py`, `_rubin_norm_common.py`) and `kimi_k3_vl` (`attn_res.py`): precompute layer-group snapshot boundaries and pre-scale/cast RMSNorm weights during model build so persistent AttnRes kernels iterate fixed table descriptors.
- **MoE-Boundary Post-Norm + Router Weight Folding**:
  - `minimax_m3_1/tp4` (`tp4c1/router_hoist_weights.py`): folds post-attention RMSNorm weights together with the hoisted MoE router weights at load time.
