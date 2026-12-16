# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Rotary embedding and mRoPE admission checks for the Qwen4-35B-A3B vision towers."""

from __future__ import annotations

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


def check_prompt_mrope_positions(
    mrope_ids,
    prompt_len: int,
    max_positions: int | None = None,
    axes: int = 3,
) -> None:
    """Validate prompt `mrope_position_ids` shape `[axes, 1, prompt_len]` and rotary-table bounds."""
    if not isinstance(mrope_ids, torch.Tensor) or tuple(mrope_ids.shape) != (axes, 1, prompt_len):
        shape = None if not isinstance(mrope_ids, torch.Tensor) else tuple(mrope_ids.shape)
        raise ValueError(
            f"a media request needs the [{axes}, 1, {prompt_len}] "
            f"mrope_config.mrope_position_ids from the input processor, one position per prompt "
            f"token; got {shape}"
        )
    if max_positions is not None and mrope_ids.numel():
        lowest, highest = (int(value) for value in torch.aminmax(mrope_ids))
        if lowest < 0 or highest >= max_positions:
            raise ValueError(
                f"mRoPE positions [{lowest}, {highest}] of the prompt are outside "
                f"the model's rotary table [0, {max_positions}); check the video time "
                "scale (second_per_grid_ts) or shorten the prompt"
            )
