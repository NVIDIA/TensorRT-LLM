# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Quantize the absorbed 96-head query into the 128-head sparse-attention layout."""

import torch
import triton
import triton.language as tl


@triton.jit
def _quantize_mla_nope_kernel(
    absorbed,
    rotary,
    quant_query,
    padded_rotary,
    unit,
    row_stride: tl.constexpr,
    head_stride: tl.constexpr,
    BLOCK: tl.constexpr,
    PDL: tl.constexpr,
):
    if PDL:
        tl.extra.cuda.gdc_wait()
    row = tl.program_id(1).to(tl.int64)
    tile = tl.program_id(0)
    lane = tl.arange(0, BLOCK)
    nope_tiles: tl.constexpr = triton.cdiv(128 * 512, BLOCK)
    if tile < nope_tiles:
        offset = tile * BLOCK + lane
        head = offset // 512
        index = (row * 128 + head.to(tl.int64)) * 576 + offset % 512
        values = tl.load(absorbed + index, mask=head < 96, other=0).to(tl.float32)
        encoded = values.to(tl.float8e4nv).to(tl.uint8, bitcast=True)
        tl.store(quant_query + index, encoded, mask=head < 128)
    else:
        offset = (tile - nope_tiles) * BLOCK + lane
        head = offset // 64
        rotary_values = tl.load(
            rotary + row * row_stride + head.to(tl.int64) * head_stride + offset % 64,
            mask=head < 96,
            other=0,
        )
        tl.store(padded_rotary + row * 128 * 64 + offset, rotary_values, mask=head < 128)
    if (row == 0) & (tile == 0):
        tl.store(unit, 1.0)
    if PDL:
        tl.extra.cuda.gdc_launch_dependents()


def quantize_nope(
    absorbed: torch.Tensor, rotary: torch.Tensor, quant_query: torch.Tensor, *, use_pdl: bool
) -> tuple[torch.Tensor, torch.Tensor]:
    rows = rotary.shape[0]
    if rows <= 0:
        raise ValueError(f"quantize_nope requires at least one row, got {rows}")
    padded_rotary = rotary.new_empty((rows, 128, 64))
    unit = torch.empty(1, device=rotary.device, dtype=torch.float32)
    block = 2048
    tiles = triton.cdiv(128 * 512, block) + triton.cdiv(128 * 64, block)
    _quantize_mla_nope_kernel[(tiles, rows)](
        absorbed,
        rotary,
        quant_query,
        padded_rotary,
        unit,
        rotary.stride(0),
        rotary.stride(1),
        block,
        use_pdl,
        num_warps=4,
        launch_pdl=use_pdl,
    )
    return padded_rotary, unit
