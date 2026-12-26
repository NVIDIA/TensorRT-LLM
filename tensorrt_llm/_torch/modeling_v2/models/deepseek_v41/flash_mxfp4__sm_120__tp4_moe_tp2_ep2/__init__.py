# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""DeepSeek-V4.1-Flash (the native release, MXFP4 routed experts) / sm_120 / tp4, MoE tp2 x ep2."""

from tensorrt_llm._torch.modeling_v2._native import load_target_ops

native_ops = load_target_ops(
    __name__
)  # torch.ops.mv2_deepseek_v41_flash_mxfp4_sm_120_tp4_moe_tp2_ep2 (csrc/)
