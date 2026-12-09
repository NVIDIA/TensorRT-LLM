# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Positions and validity for a DSpark backfill including the bonus frame."""

import torch
import triton
import triton.language as tl


@triton.jit
def _main_kv_backfill_inputs_kernel(
    first_pos_ptr,
    count_ptr,
    pos_ptr,
    valid_ptr,
    FIRST_POS_STRIDE: tl.constexpr,
    WIDTH: tl.constexpr,
    WIDTH_PAD: tl.constexpr,
):
    row = tl.program_id(0)
    first = tl.load(first_pos_ptr + row * FIRST_POS_STRIDE).to(tl.int64)
    count = tl.load(count_ptr + row).to(tl.int64)
    j = tl.arange(0, WIDTH_PAD)
    live = j < WIDTH
    tl.store(pos_ptr + row * WIDTH + j, first + j, mask=live)
    tl.store(valid_ptr + row * WIDTH + j, (j < count).to(tl.int8), mask=live)


def main_kv_backfill_inputs(
    first_pos: torch.Tensor, counts: torch.Tensor, width: int
) -> tuple[torch.Tensor, torch.Tensor]:
    """Build [G, width] frames and masks from each request's first accepted frame."""
    gens = first_pos.shape[0]
    positions = first_pos.new_empty((gens, width), dtype=torch.int64)
    valid = torch.empty((gens, width), dtype=torch.bool, device=first_pos.device)
    if gens:
        _main_kv_backfill_inputs_kernel[(gens,)](
            first_pos,
            counts,
            positions,
            valid.view(torch.int8),
            FIRST_POS_STRIDE=first_pos.stride(0),
            WIDTH=width,
            WIDTH_PAD=triton.next_power_of_2(width),
            num_warps=1,
        )
    return positions, valid
