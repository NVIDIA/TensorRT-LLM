# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Exponent-offset codes of MegaMoE NVFP4 weight scales that are pairwise-equal powers of two within 15 octaves: a
4-bit offset per 32-weight block over the slot's lowest exponent, which alpha carries (the same products, exactly)."""

from typing import Optional, Tuple

import torch

CTA_ROWS = 128
K_TILE = 256
MAX_EXPONENT_OFFSET = 14
# The kernel (`cutedsl_megamoe/helpers/scale_codes.py`) decodes offset n to 2^(n - 6).
DECODED_EXPONENT_SHIFT = 6


def unblock_scales(blocked: torch.Tensor, rows: int, sf_cols: int) -> torch.Tensor:
    """(slots, flat) scale bytes in MegaMoE's 128x4-atom order -> (slots, rows, sf_cols)."""
    slots = blocked.shape[0]
    row_blocks, col_blocks = rows // CTA_ROWS, sf_cols // 4
    atoms = blocked[:, : row_blocks * col_blocks * 512].reshape(
        slots, row_blocks, col_blocks, 32, 4, 4
    )
    return atoms.permute(0, 1, 4, 3, 2, 5).reshape(slots, rows, sf_cols)


def encode(scales: torch.Tensor) -> Optional[Tuple[torch.Tensor, torch.Tensor]]:
    """(slots, rows, K/16) E4M3 scale bytes -> (code chunks (slots, rows/128 * K/256 * 128) int32 in (row tile, K
    tile, row) order, base exponent per slot), or None when a slot's scales are not representable."""
    slots, rows, cols = scales.shape
    if rows % CTA_ROWS or (cols * 16) % K_TILE:
        return None
    first = scales[..., 0::2]
    if not bool(torch.equal(first, scales[..., 1::2])):
        return None
    byte = first.to(torch.int32)
    exponent_field, mantissa = (byte >> 3) & 0xF, byte & 0x7
    positive = (byte & 0x80) == 0
    normal = positive & (exponent_field >= 1) & (mantissa == 0)
    subnormal = (
        positive & (exponent_field == 0) & ((mantissa == 1) | (mantissa == 2) | (mantissa == 4))
    )
    if not bool((normal | subnormal).all()):
        return None
    exponent = torch.where(
        normal,
        exponent_field - 7,
        torch.where(mantissa == 1, -9, torch.where(mantissa == 2, -8, -7)),
    )
    base = exponent.amin(dim=(1, 2))
    offsets = exponent - base[:, None, None]
    if int(offsets.max()) > MAX_EXPONENT_OFFSET:
        return None
    # Eight 32-weight blocks per K tile, the first in the low nibble.
    nibbles = offsets.view(slots, rows // CTA_ROWS, CTA_ROWS, cols * 16 // K_TILE, 8).to(
        torch.int64
    )
    words = (nibbles << torch.arange(0, 32, 4, device=scales.device, dtype=torch.int64)).sum(-1)
    words = words.permute(0, 1, 3, 2).reshape(slots, -1)
    return torch.where(words >= 2**31, words - 2**32, words).to(torch.int32), base.to(torch.int32)


def fold_base(alpha: torch.Tensor, base: torch.Tensor) -> torch.Tensor:
    """The per-slot alpha of the coded scales: ``alpha * 2^(base + 6)``, exact in FP32."""
    shift = (
        (base + DECODED_EXPONENT_SHIFT)
        .to(device=alpha.device, dtype=torch.float32)
        .view(alpha.shape)
    )
    return torch.ldexp(alpha.float(), shift).to(alpha.dtype)
