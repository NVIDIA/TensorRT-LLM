# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Rotary embedding for the Qwen4-35B-A3B vision towers."""

import torch


def apply_vision_rope_(qk: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> None:
    """Rotate the Q and K heads of packed QKV in place using per-row FP32 angle tables."""
    first, second = qk.float().chunk(2, dim=-1)
    c, s = cos.unsqueeze(1), sin.unsqueeze(1)
    # Compute both halves before writing: in FP32 the inputs are views of qk itself.
    real = first * c - second * s
    imag = first * s + second * c
    left, right = qk.chunk(2, dim=-1)
    left.copy_(real)
    right.copy_(imag)
