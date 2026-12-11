# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Canvas and packed text-to-image coordinates for MiniMax-H3-Image."""

import math

import torch

from ..packing import MINIMAX_H3_CANVAS_MULTIPLE, _spatial_position_grid

DEFAULT_MIN_AREA = 2048**2
MIN_AREA_RANGE = (1024, 4096**2)
MAX_CANVAS_PIXELS = 4096**2


def generation_canvas(height: int, width: int, min_generation_area: int) -> tuple[int, int]:
    """Scale pixel dimensions proportionally to the minimum area, then align for patching."""
    if min(height, width) <= 0:
        raise ValueError("height and width must be positive")
    if height * width > MAX_CANVAS_PIXELS:
        raise ValueError(f"Requested image exceeds the {MAX_CANVAS_PIXELS}-pixel canvas budget")
    if (
        type(min_generation_area) is not int
        or not MIN_AREA_RANGE[0] <= min_generation_area <= MIN_AREA_RANGE[1]
    ):
        raise ValueError(f"min_generation_area must be an integer in {MIN_AREA_RANGE}")
    scale = max(1.0, math.sqrt(min_generation_area / (height * width)))
    # 16x VAE compression followed by 2x2 image patch projection.
    multiple = MINIMAX_H3_CANVAS_MULTIPLE
    canvas = (
        max(multiple, round(height * scale / multiple) * multiple),
        max(multiple, round(width * scale / multiple) * multiple),
    )
    if math.prod(canvas) > MAX_CANVAS_PIXELS:
        raise ValueError(f"Aligned image exceeds the {MAX_CANVAS_PIXELS}-pixel canvas budget")
    return canvas


def text_image_positions(
    text_length: int, patch_rows: int, patch_cols: int, device: torch.device
) -> torch.Tensor:
    """Positions for [text | image]. Each image occupies one slot on the rotary time axis."""
    if min(text_length, patch_rows, patch_cols) <= 0:
        raise ValueError("A packed request needs text and a nonempty image grid.")
    side = math.sqrt(patch_rows * patch_cols)

    y, x = torch.meshgrid(
        _spatial_position_grid(patch_rows, 1, side),
        _spatial_position_grid(patch_cols, 1, side),
        indexing="ij",
    )
    pos = torch.zeros(text_length + patch_rows * patch_cols, 3, dtype=torch.float64)
    pos[:text_length, 0] = torch.arange(text_length)
    pos[text_length:, 0] = text_length
    pos[text_length:, 1] = y.flatten()
    pos[text_length:, 2] = x.flatten()
    return pos.to(device)
