# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""CPU checks of the MegaMoE weight scale codes (`ops/moe/megamoe_scale_codes`): decoding a code the way the kernel
does gives back every representable scale times its alpha, and `unblock_scales` inverts MegaMoE's atom layout."""

import pytest
import torch

from tensorrt_llm._torch.modeling_v2.models.deepseek_v41.ops.moe import megamoe_scale_codes

pytestmark = pytest.mark.cpu_only

SLOTS, ROWS, K = 3, 256, 512  # two 128-row tiles, two 256-wide K tiles


def _scales(seed: int, low: int = -6, high: int = 2) -> torch.Tensor:
    """(slots, rows, K/16) E4M3 scale bytes: powers of two equal in pairs (an MXFP4-derived checkpoint)."""
    g = torch.Generator().manual_seed(seed)
    exps = torch.randint(low, high, (SLOTS, ROWS, K // 32), generator=g).repeat_interleave(2, dim=2)
    return torch.exp2(exps.float()).to(torch.float8_e4m3fn).view(torch.uint8)


def _decode(codes: torch.Tensor) -> torch.Tensor:
    """The kernel's expansion: per (row tile, K tile, row) word, eight nibbles in K order, nibble n -> 2^(n - 6)."""
    words = codes.view(SLOTS, ROWS // 128, K // 256, 128).to(torch.int64) & 0xFFFFFFFF
    nibbles = torch.stack([(words >> (4 * i)) & 0xF for i in range(8)], dim=-1)
    offsets = nibbles.permute(0, 1, 3, 2, 4).reshape(SLOTS, ROWS, K // 32)
    return torch.exp2(offsets.float() - megamoe_scale_codes.DECODED_EXPONENT_SHIFT)


def test_representable_scales_round_trip_exactly():
    scales = _scales(1)
    codes, base = megamoe_scale_codes.encode(scales)
    assert codes.dtype == torch.int32 and codes.shape == (SLOTS, ROWS // 128 * (K // 256) * 128)
    alpha = torch.tensor([0.75, 1.0, 3.0])
    folded = megamoe_scale_codes.fold_base(alpha, base)
    original = scales.view(torch.float8_e4m3fn).float()[..., 0::2] * alpha[:, None, None]
    assert torch.equal(_decode(codes) * folded[:, None, None], original)


def test_unblock_inverts_the_megamoe_atom_layout():
    flat = torch.arange(SLOTS * ROWS * (K // 16), dtype=torch.int64).view(SLOTS, ROWS, K // 16)
    # MegaMoE's 128x4 atoms: (row tile, column tile, 32, 4, 4) with rows r = 32 * j + i inside a tile
    blocked = (
        flat.view(SLOTS, ROWS // 128, 4, 32, K // 64, 4)
        .permute(0, 1, 4, 3, 2, 5)
        .reshape(SLOTS, -1)
    )
    assert torch.equal(megamoe_scale_codes.unblock_scales(blocked, ROWS, K // 16), flat)
