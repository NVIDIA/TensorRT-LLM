<!-- SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved. -->
<!-- SPDX-License-Identifier: Apache-2.0 -->

# Packed mHC Mixers, AttnRes Group Tables & Folded Post-Norm Weights

Packs `phi_pre`/`phi_post`/`phi_res` projection tensors and biases, builds AttnRes snapshot group index tables, or folds post-norm weights into hoisted routers during initialization.

## Target Adoption & Active Shape Ranges

| Family | Target | Active Shape / Row Range | Implementation & Notes |
|---|---|---|---|
| `deepseek_v41` | `flash_nvfp4__sm_103__dep`, `dep2`, `tep8_moe_tp4_ep2` | All decode (`M<=16` uniform pre-mix) & prefill tokens | `hc_mixes.py`, `common.py` |
| `glm5_next` | `glm_5_3_flash_fp8__sm_10x__tp4`, `nvfp4_tp4` | All mHC boundary tokens (`T <= 256` in C++ `step.cpp`) | `layers/mhc.py`, `weights.py` |
| `kimi_k31` | All 7 `kimi_k31` targets | All AttnRes layers (`_PERSISTENT_MAX_CANDIDATES=9`) | `_attn_res_common.py`, `_rubin_norm_common.py` |
| `kimi_k3_vl` | All 7 `kimi_k3_vl` targets | All AttnRes steps | `attn_res.py` |
| `minimax_m3` | `minimax_m3_1_flash_nvfp4__sm_107__tp4` | `TP4WC_HOIST_ROWS = 8` | `tp4c1/router_hoist_weights.py` |
