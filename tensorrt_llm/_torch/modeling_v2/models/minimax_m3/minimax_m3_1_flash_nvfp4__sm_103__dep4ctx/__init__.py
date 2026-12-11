# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""MiniMax-M3.1-Flash NVFP4 / sm_103 / dep4ctx.

The disaggregated context (prefill) worker on GB300: attention DP over 4 ranks and EP4 routed experts on the MegaMoE
CuTe DSL backend, NVFP4 main KV cache and NVFP4 index-K.
"""

from ...._native import load_target_ops

# torch.ops.mv2_minimax_m3_minimax_m3_1_flash_nvfp4_sm_103_dep4ctx
native_ops = load_target_ops(__name__)
