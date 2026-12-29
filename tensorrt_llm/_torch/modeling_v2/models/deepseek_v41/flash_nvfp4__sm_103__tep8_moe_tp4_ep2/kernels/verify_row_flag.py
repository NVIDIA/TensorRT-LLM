# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Whether a step's BF16 verify rows hold a NaN or an infinity, as one int32, in one launch of one program.

A BF16 value is NaN or +-inf exactly when its eight exponent bits are all set, so the kernel tests bits and does no
floating-point arithmetic."""

from __future__ import annotations

import torch
import triton
import triton.language as tl

_BLOCK = 2048  # values per loop step: 16 per thread of four warps


@triton.jit
def _verify_row_flag_kernel(bits_ptr, out_ptr, numel, BLOCK: tl.constexpr):
    offs = tl.arange(0, BLOCK)
    bad = tl.zeros([BLOCK], dtype=tl.int32)
    for start in range(0, numel, BLOCK):
        bits = tl.load(bits_ptr + start + offs, mask=start + offs < numel, other=0).to(tl.int32)
        bad = bad | ((bits & 0x7F80) == 0x7F80).to(tl.int32)
    tl.store(out_ptr, tl.max(bad, axis=0))


def verify_row_flag_(rows: torch.Tensor, out: torch.Tensor) -> torch.Tensor:
    """``out[0]`` = 1 where the contiguous BF16 ``rows`` hold a NaN or an infinity, else 0."""
    _verify_row_flag_kernel[(1,)](
        rows.view(torch.int16), out, rows.numel(), BLOCK=_BLOCK, num_warps=4
    )
    return out
