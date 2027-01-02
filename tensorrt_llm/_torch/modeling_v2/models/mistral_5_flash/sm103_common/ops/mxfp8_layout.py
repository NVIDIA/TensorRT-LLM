# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
# http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
"""MXFP8 128x4 UE8M0 scale-factor layout constants and reference helpers for SM103 MoE W4A8."""

from __future__ import annotations

import torch

MXFP8_BLOCK_SIZE: int = 32
MXFP8_SF_ROW_TILE: int = 128
MXFP8_SF_COL_TILE: int = 4

_E4M3_MAX: float = 448.0
_UE8M0_BIAS: int = 127


def pad_up(value: int, multiple: int) -> int:
    """Round ``value`` up to the next multiple of ``multiple``."""
    return ((value + multiple - 1) // multiple) * multiple


def swizzled_sf_numel(rows: int, k: int) -> int:
    """Return the 1-D byte length of 128x4-swizzled UE8M0 scales for ``[rows, k]``."""
    if k % MXFP8_BLOCK_SIZE != 0:
        raise ValueError(f"k ({k}) must be divisible by {MXFP8_BLOCK_SIZE}.")
    padded_rows = pad_up(rows, MXFP8_SF_ROW_TILE)
    padded_k_blocks = pad_up(k // MXFP8_BLOCK_SIZE, MXFP8_SF_COL_TILE)
    return padded_rows * padded_k_blocks


def swizzle_sf_128x4(scale_linear: torch.Tensor) -> torch.Tensor:
    """Scatter 2-D row-major ``[rows, cols]`` uint8 UE8M0 scales into 1-D 128x4 swizzled order."""
    if scale_linear.ndim != 2 or scale_linear.dtype != torch.uint8:
        raise ValueError(
            f"scale_linear must be 2-D uint8 [rows, cols]; got {scale_linear.dtype} {tuple(scale_linear.shape)}"
        )
    rows, cols = int(scale_linear.shape[0]), int(scale_linear.shape[1])
    padded_rows = pad_up(rows, MXFP8_SF_ROW_TILE)
    padded_cols = pad_up(cols, MXFP8_SF_COL_TILE)
    device = scale_linear.device
    r = torch.arange(rows, device=device, dtype=torch.int64).view(-1, 1)
    c = torch.arange(cols, device=device, dtype=torch.int64).view(1, -1)
    index = (
        (c % 4)
        + (c // 4) * (4 * 128)
        + (r % 32) * 16
        + ((r % 128) // 32) * 4
        + (r // 128) * (128 * padded_cols)
    )
    out = torch.zeros(padded_rows * padded_cols, dtype=torch.uint8, device=device)
    out[index.reshape(-1)] = scale_linear.reshape(-1)
    return out


def unswizzle_sf_128x4(scale_swizzled: torch.Tensor, rows: int, cols: int) -> torch.Tensor:
    """Invert ``swizzle_sf_128x4`` from 1-D 128x4-swizzled uint8 back to 2-D ``[rows, cols]``."""
    if scale_swizzled.dtype != torch.uint8:
        raise ValueError(f"scale_swizzled must be uint8; got {scale_swizzled.dtype}")
    padded_rows = pad_up(rows, MXFP8_SF_ROW_TILE)
    padded_cols = pad_up(cols, MXFP8_SF_COL_TILE)
    expected = padded_rows * padded_cols
    flat = scale_swizzled.reshape(-1)
    if flat.numel() < expected:
        raise ValueError(
            f"Swizzled scale buffer too small: got {flat.numel()}, expected >= {expected} "
            f"for ({rows}, {cols}) -> ({padded_rows}, {padded_cols})."
        )
    atoms = (
        flat[:expected]
        .reshape(padded_rows // 128, padded_cols // 4, 32, 4, 4)
        .permute(0, 3, 2, 1, 4)
    )
    return atoms.reshape(padded_rows, padded_cols)[:rows, :cols].contiguous()


def quantize_mxfp8_reference(
    x: torch.Tensor,
    *,
    swizzled_layout: bool = True,
    alignment: int = MXFP8_BLOCK_SIZE,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Pure-PyTorch reference MXFP8 quantization producing E4M3 data and UE8M0 block scales."""
    if x.ndim < 2:
        raise ValueError(f"MXFP8 quantization requires >= 2-D input; got shape {tuple(x.shape)}")
    k = int(x.shape[-1])
    if alignment % MXFP8_BLOCK_SIZE != 0:
        raise ValueError(f"alignment ({alignment}) must be divisible by {MXFP8_BLOCK_SIZE}.")
    if k % MXFP8_BLOCK_SIZE != 0:
        raise ValueError(f"Last dimension K ({k}) must be divisible by {MXFP8_BLOCK_SIZE}.")

    rows = x.numel() // k
    padded_k = pad_up(k, alignment)
    x_2d = x.reshape(rows, k)
    if padded_k != k:
        padded = torch.zeros((rows, padded_k), dtype=torch.float32, device=x.device)
        padded[:, :k] = x_2d.float()
    else:
        padded = x_2d.float()

    blocks = padded.view(rows, padded_k // MXFP8_BLOCK_SIZE, MXFP8_BLOCK_SIZE)
    amax = blocks.abs().amax(dim=-1)
    bits = (amax / _E4M3_MAX).view(torch.int32)
    sf_byte = (
        (((bits >> 23) & 0xFF) + ((bits & 0x7FFFFF) > 0).to(torch.int32))
        .clamp(0, 254)
        .to(torch.uint8)
    )
    scale = torch.exp2(sf_byte.to(torch.float32) - float(_UE8M0_BIAS)).unsqueeze(-1)
    data = (blocks / scale).view(rows, padded_k).to(torch.float8_e4m3fn).contiguous()
    if not swizzled_layout:
        return data, sf_byte.reshape(-1).contiguous()
    return data, swizzle_sf_128x4(sf_byte)


def dequantize_mxfp8(
    data_fp8: torch.Tensor,
    scale_sf: torch.Tensor,
    *,
    swizzled_layout: bool = True,
    out_dtype: torch.dtype = torch.float32,
) -> torch.Tensor:
    """Dequantize ``[M, K]`` E4M3 data and UE8M0 block scales back to float."""
    if data_fp8.ndim != 2:
        raise ValueError(f"Expected 2-D data_fp8; got shape {tuple(data_fp8.shape)}")
    rows, k = int(data_fp8.shape[0]), int(data_fp8.shape[1])
    if k % MXFP8_BLOCK_SIZE != 0:
        raise ValueError(f"K ({k}) must be divisible by {MXFP8_BLOCK_SIZE}.")
    k_blocks = k // MXFP8_BLOCK_SIZE
    if swizzled_layout:
        sf_2d = unswizzle_sf_128x4(scale_sf, rows, k_blocks)
    else:
        sf_2d = scale_sf.reshape(rows, k_blocks)
    scale = torch.exp2(sf_2d.to(torch.float32) - float(_UE8M0_BIAS)).unsqueeze(-1)
    deq = (data_fp8.float().view(rows, k_blocks, MXFP8_BLOCK_SIZE) * scale).view(rows, k)
    return deq if out_dtype == torch.float32 else deq.to(out_dtype)


__all__ = [
    "MXFP8_BLOCK_SIZE",
    "MXFP8_SF_COL_TILE",
    "MXFP8_SF_ROW_TILE",
    "dequantize_mxfp8",
    "pad_up",
    "quantize_mxfp8_reference",
    "swizzle_sf_128x4",
    "swizzled_sf_numel",
    "unswizzle_sf_128x4",
]
