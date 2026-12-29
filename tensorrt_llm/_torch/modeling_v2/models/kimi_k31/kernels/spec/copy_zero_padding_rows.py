# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Copy the bit patterns of live verify logits and initialize padding rows to positive zero."""

import torch
import triton
import triton.language as tl


@triton.jit
def _copy_zero_padding_rows(
    source,
    slots,
    output,
    dummy,
    VOCAB: tl.constexpr,
    ROWS_PER_REQUEST: tl.constexpr,
    BLOCK: tl.constexpr,
):
    row = tl.program_id(1).to(tl.int64)
    offset = row * VOCAB + tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    if tl.load(slots + row // ROWS_PER_REQUEST) == dummy:
        words = tl.full((BLOCK,), 0, tl.int32)
    else:
        words = tl.load(source + offset)
    tl.store(output + offset, words)


def copy_verify_logits(logits: torch.Tensor, slots: torch.Tensor, dummy: int) -> torch.Tensor:
    """Copy contiguous K5 verify logits of shape [B×6, 163840] with a device-side padding mask."""
    rows, vocab = logits.shape
    block = 4096
    output = torch.empty_like(logits)
    _copy_zero_padding_rows[(vocab // block, rows)](
        logits.view(torch.int32),
        slots,
        output.view(torch.int32),
        dummy,
        vocab,
        6,
        block,
        num_warps=4,
    )
    return output
