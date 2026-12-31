# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Bookkeeping for single-request vocab-sharded DSpark verification."""

from __future__ import annotations

import torch
import triton
import triton.language as tl


@triton.jit(do_not_specialize=["stride", "dummy", "rng_delta"])
def _prepare_single_verify(
    logits,
    slots,
    drafts,
    offsets,
    filtered,
    drafts_i32,
    accept_offset,
    stride,
    dummy,
    rng_delta,
    WIDTH: tl.constexpr,
    K: tl.constexpr,
    BLOCK: tl.constexpr,
):
    row = tl.program_id(0)
    tile = tl.program_id(1)
    col = tile * BLOCK + tl.arange(0, BLOCK)
    padding = (dummy > 0) & (tl.load(slots) == dummy)
    values = tl.load(logits + row.to(tl.int64) * stride + col, col < WIDTH, other=0)
    tl.store(filtered + row.to(tl.int64) * WIDTH + col, tl.where(padding, 0.0, values), col < WIDTH)
    if (row == 0) & (tile == 0):
        pos = tl.arange(0, triton.next_power_of_2(K))
        tokens = tl.load(drafts + pos, pos < K, other=0)
        tl.store(drafts_i32 + pos, tokens.to(tl.int32), pos < K)
        tl.store(accept_offset, tl.load(offsets).to(tl.int64) + rng_delta)


def prepare_single_verify(
    logits: torch.Tensor,
    drafts: torch.Tensor,
    slots: torch.Tensor,
    offsets: torch.Tensor,
    dummy: int,
    rng_delta: int,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Mask a dummy slot and form the verifier's contiguous token and offset views."""
    k = drafts.shape[1]
    width = logits.shape[1]
    filtered = logits.new_empty((k + 1, width))
    drafts_i32 = torch.empty((1, k), device=logits.device, dtype=torch.int32)
    accept_offset = offsets.new_empty((1,))
    block = 512
    _prepare_single_verify[(k + 1, triton.cdiv(width, block))](
        logits,
        slots,
        drafts,
        offsets,
        filtered,
        drafts_i32,
        accept_offset,
        logits.stride(0),
        dummy,
        rng_delta,
        width,
        k,
        block,
        num_warps=4,
    )
    return filtered.view(1, k + 1, width), drafts_i32, accept_offset


@triton.jit(do_not_specialize=["base", "maximum", "stride", "mask"])
def _finish_single_verify(
    tokens,
    counts,
    drafts,
    pool,
    counter,
    base,
    maximum,
    fraction,
    stride,
    mask,
    K: tl.constexpr,
    FORCE: tl.constexpr,
    DRAW: tl.constexpr,
):
    pos = tl.arange(0, triton.next_power_of_2(K))
    tl.store(tokens + 1 + pos, tl.load(drafts + pos, pos < K, other=0), pos < K)
    if FORCE:
        total = base
        if DRAW:
            step = tl.load(counter) + 1
            tl.store(counter, step)
            index = (step * stride) & mask
            total += (tl.load(pool + index) < fraction).to(tl.int32)
        tl.store(counts, tl.minimum(total, maximum))


def finish_single_verify(
    tokens: torch.Tensor, counts: torch.Tensor, drafts: torch.Tensor, force_params: tuple | None
) -> None:
    """Restore the forced draft suffix and advance the worker's shared acceptance RNG once."""
    if force_params is None:
        base, maximum, fraction, pool, counter, stride, size = 0, 0, 0.0, None, None, 0, 1
    else:
        base, maximum, fraction, pool, counter, stride, _, size = force_params
    _finish_single_verify[(1,)](
        tokens,
        counts,
        drafts,
        pool,
        counter,
        base,
        maximum,
        fraction,
        stride,
        size - 1,
        drafts.shape[1],
        force_params is not None,
        pool is not None,
        num_warps=1,
    )
