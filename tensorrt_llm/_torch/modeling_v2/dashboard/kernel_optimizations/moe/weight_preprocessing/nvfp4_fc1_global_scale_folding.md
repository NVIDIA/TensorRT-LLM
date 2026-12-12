<!-- SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved. -->
<!-- SPDX-License-Identifier: Apache-2.0 -->

# Load-Time NVFP4 FC1 Global Scale Folding

Merges separate `w1` (gate) and `w3` (up) NVFP4 global weight scales into a single unified FC1 scale factor once at load time, simplifying grouped-GEMM scale lookups at runtime.

## Target Adoption & Active Shape Ranges

| Family | Target | Active Shape / Row Range | Implementation & Notes |
|---|---|---|---|
| `deepseek_v41` | `flash_nvfp4__sm_103__dep`, `dep2`, `tep8_moe_tp4_ep2` | All routed NVFP4 MoE calls (`M = 1..8192+`) | `ops/moe/nvfp4_fc1_scale_fold.py` (`load_weights`) |
| `minimax_m3` | All 6 `minimax_m3_1_flash_*` targets | All compressed-tensors NVFP4 routed expert calls | `m31_packed_nvfp4_experts.py` |
| `kimi_k31` | `kimi_k31_pro_nvfp4__sm_107__dep16`, `tep8`, `helix8`, `default` | All NVFP4 routed expert calls | `weights.py` (`fc1` scale harmonization) |
