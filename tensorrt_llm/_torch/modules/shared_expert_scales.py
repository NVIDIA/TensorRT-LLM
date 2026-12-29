# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Load-time conversions shared by DeepSeek V4.1 shared expert projections."""

import torch


def decode_scales(scale: torch.Tensor) -> torch.Tensor:
    """Raw UE8M0 byte zero is 2**-127. A numeric zero multiplier means a zero tile."""
    if scale.dtype in (torch.uint8, torch.int8):
        scale = scale.view(torch.float8_e8m0fnu)
    values = scale.float()
    if not values.is_meta and not (torch.isfinite(values) & (values >= 0)).all():
        raise ValueError("Expected finite nonnegative shared expert scales")
    return values


def dequant_shared_block32(weight: torch.Tensor, scale: torch.Tensor) -> torch.Tensor:
    rows, cols = weight.shape
    if scale.shape != ((rows + 31) // 32, (cols + 31) // 32):
        raise ValueError("Expected one shared expert scale per 32x32 block")
    scales = decode_scales(scale).repeat_interleave(32, 0)[:rows].repeat_interleave(32, 1)[:, :cols]
    return (weight.float() * scales).bfloat16()


def _tile_scale(peaks: torch.Tensor) -> torch.Tensor:
    """Choose the multiplier before rounding the weights, including the smallest UE8M0 code."""
    if not peaks.is_meta and not torch.isfinite(peaks.bfloat16()).all():
        raise ValueError("Nonfinite shared expert tile")
    # FP64 avoids losing tiny nonzero peaks when dividing by the E4M3 maximum.
    target = torch.exp2(torch.ceil(torch.log2(peaks.double() / 448.0))).clamp_min(2.0**-127)
    return torch.where(peaks == 0, 1.0, target).float()


def _round_tiles(tiles: torch.Tensor, scales: torch.Tensor, rows: int, cols: int):
    rounded = tiles.to(torch.float8_e4m3fn)
    if not tiles.is_meta:
        peaks = rounded.float().abs().amax((1, 3)).double() * scales.double()
        if not torch.isfinite(peaks.bfloat16()).all():
            raise ValueError("Nonfinite rounded shared expert tile")
    return rounded.reshape(scales.size(0) * tiles.size(1), -1)[:rows, :cols].contiguous(), scales


def requantize_shared_rows128(weight: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Apply the same UE8M0 floor to the SM120 per-row layout."""
    rows, cols = weight.shape
    blocks = weight.float().reshape(rows, 1, cols // 128, 128)
    scales = _tile_scale(blocks.abs().amax((1, 3)))
    return _round_tiles(blocks / scales[:, None, :, None], scales, rows, cols)


def _tiles(weight: torch.Tensor):
    rows, cols = weight.shape
    padded = torch.nn.functional.pad(weight.float(), (0, -cols % 128, 0, -rows % 128))
    return padded.reshape((rows + 127) // 128, 128, (cols + 127) // 128, 128)


def requantize_shared_block128(weight: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Quantize once, over the full projection before sharding or padding the decode piece."""
    tiles = _tiles(weight)
    scales = _tile_scale(tiles.abs().amax((1, 3)))
    return _round_tiles(tiles / scales[:, None, :, None], scales, *weight.shape)


def prepare_shared_tiles(
    weight: torch.Tensor, scale: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor]:
    """Normalize K128 pairs only after both weight and scale buckets have arrived."""
    if weight.is_meta:
        return weight, scale
    if scale.dtype != torch.float32:
        raise ValueError("Expected FP32 shared expert tile multipliers")
    scale = decode_scales(scale)
    tiles = _tiles(weight)
    if scale.shape != (tiles.size(0), tiles.size(2)):
        raise ValueError("Expected one shared expert scale per 128x128 block")
    peaks = tiles.abs().amax((1, 3)).double() * scale.double()
    target = _tile_scale(peaks)
    # Rounded log2 alone would accept the FP32 neighbors of exact powers.
    codes = ((scale.contiguous().view(torch.int32) >> 23) & 255).byte()
    exact = codes.view(torch.float8_e8m0fnu).float() == scale
    if exact.all():
        return weight, scale
    target = torch.where(exact, scale, target)
    ratio = scale.double() / target.double()
    return _round_tiles((tiles.double() * ratio[:, None, :, None]).float(), target, *weight.shape)
