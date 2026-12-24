# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Shared launch constraints for fused MoE dispatch and combine."""

import os

# Setting this to zero disables both fused operations on DEP32, including LUT dispatch.
COMM_2K = os.environ.get("TRTLLM_QWEN4_EXP_COMM_2K", "1") != "0"


def supports_fusion(world: int) -> bool:
    """The single-kernel dispatch can poll at most 15 peers."""
    return world <= 16 or COMM_2K


def use_two_kernels(world: int, slots: int) -> bool:
    return COMM_2K and (world > 16 or slots >= 24)
