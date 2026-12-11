# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Qwen4-35B-A3B FP8 / sm_103 / default: tp1, tp2, tep2, dep2, tp4, tep4 and dep4 on one node.

The ModelCore has no native code of its own: it runs the family's (the block-major decode MoE,
`csrc/fp8BlockMoeTpb*`), and the family library carries it only where the build compiled the
family's shared code for sm_103.
"""

from tensorrt_llm._torch.modeling_v2._native import load_target_ops

# torch.ops.mv2_qwen4_exp_qwen4_35b_a3b_fp8_sm_103_default
native_ops = load_target_ops(__name__)
