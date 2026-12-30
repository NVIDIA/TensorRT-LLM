# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""MiniMax-M3.1-Flash NVFP4 / sm_103 / dep.

The disaggregated generation worker on 16 or 32 GB300 GPUs with attention DP and the routed experts split over every
rank.
"""

from ...._native import load_target_ops

# torch.ops.mv2_minimax_m3_minimax_m3_1_flash_nvfp4_sm_103_dep
native_ops = load_target_ops(__name__)
