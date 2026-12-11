# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""MiniMax-M3.1-Flash NVFP4 / sm_103 / dep.

The disaggregated generation worker on GB300 with attention DP over 16 ranks and the routed experts split over all of
them on the MegaMoE CuteDSL backend, with the standalone DSpark drafter.
"""

from ...._native import load_target_ops

# torch.ops.mv2_minimax_m3_minimax_m3_1_flash_nvfp4_sm_103_dep
native_ops = load_target_ops(__name__)
