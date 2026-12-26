# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Contiguous-KV work schedule for the 32-head Blackwell FP8 MQA scorer."""

import torch
import triton
import triton.language as tl


@triton.jit(
    do_not_specialize=["rows", "keys"],
    do_not_specialize_on_alignment=["starts", "ends", "rows", "keys"],
)
def _prefill_mqa_schedule(
    starts,
    ends,
    out,
    rows,
    keys,
    NUM_SMS: tl.constexpr,
    BLOCKS_LOG2: tl.constexpr,
):
    BLOCKS: tl.constexpr = 1 << BLOCKS_LOG2
    block = tl.arange(0, BLOCKS)
    num_blocks = tl.cdiv(rows, 4)
    # One MMA Q block covers four queries. Its key span starts on a float4 boundary.
    row = tl.minimum(block[:, None] * 4 + tl.arange(0, 4)[None, :], rows - 1)
    first = tl.min(tl.minimum(tl.load(starts + row), keys), 1) // 4 * 4
    end = tl.max(tl.minimum(tl.load(ends + row), keys), 1)
    splits = tl.where(block < num_blocks, tl.cdiv(end - first, 256), 0)
    span_offset: tl.constexpr = triton.cdiv(3 * NUM_SMS, 2) * 2
    tl.store(out + span_offset + 2 * block, first, block < num_blocks)
    tl.store(out + span_offset + 2 * block + 1, splits, block < num_blocks)

    # DeepGEMM charges one unit per 256 keys and one per nonempty Q block.
    work_prefix = tl.cumsum(splits)
    cost_prefix = work_prefix + tl.cumsum((splits > 0).to(tl.int32))
    total = tl.max(cost_prefix, 0)
    sm = tl.arange(0, triton.next_power_of_2(NUM_SMS + 1))
    target = sm * (total // NUM_SMS) + tl.minimum(sm, total % NUM_SMS)
    # Find the first Q block whose cumulative cost exceeds the SM's starting cost.
    lo = tl.full((triton.next_power_of_2(NUM_SMS + 1),), 0, tl.int32)
    for bit in tl.static_range(BLOCKS_LOG2, -1, -1):
        mid = lo + (1 << bit)
        prefix = tl.gather(cost_prefix, tl.minimum(mid - 1, BLOCKS - 1), 0)
        lo = tl.where((mid <= num_blocks) & (prefix <= target), mid, lo)
    prev = tl.maximum(lo - 1, 0)
    prev_cost = tl.where(lo > 0, tl.gather(cost_prefix, prev, 0), 0)
    prev_work = tl.where(lo > 0, tl.gather(work_prefix, prev, 0), 0)
    offset = tl.where(lo < num_blocks, tl.maximum(target - prev_cost - 1, 0), 0)
    coord = prev_work + offset
    next_coord = tl.gather(coord, tl.minimum(sm + 1, NUM_SMS), 0)
    tl.store(out + 2 * sm, lo, sm < NUM_SMS)
    tl.store(out + 2 * sm + 1, offset, sm < NUM_SMS)
    tl.store(out + 2 * NUM_SMS + sm, next_coord - coord, sm < NUM_SMS)


_PREWARMED: set[tuple[int, int]] = set()


def prefill_mqa_schedule(
    starts: torch.Tensor, ends: torch.Tensor, keys: int, num_sms: int
) -> torch.Tensor:
    """Per-SM (Q block, split offset), work counts, then per-block (first key, split count)."""
    rows = starts.numel()
    blocks = triton.cdiv(rows, 4)
    span_offset = triton.cdiv(3 * num_sms, 2) * 2
    out = torch.empty(span_offset + 2 * blocks, dtype=torch.int32, device=starts.device)
    block_log2 = max(7, (blocks - 1).bit_length())
    _prefill_mqa_schedule[(1,)](
        starts, ends, out, rows, keys, num_sms, block_log2, num_warps=8 if blocks > 1024 else 4
    )
    return out


def prewarm_prefill_mqa_schedule(device: torch.device, num_sms: int = 152) -> None:
    """Precompile all Triton specializations (block_log2 7..12, rows <= 16384) once per device."""
    if device.type != "cuda":
        return
    key = (device.index if device.index is not None else torch.cuda.current_device(), num_sms)
    if key in _PREWARMED:
        return
    starts = torch.zeros(16_384, dtype=torch.int32, device=device)
    ends = torch.full((16_384,), 131_072, dtype=torch.int32, device=device)
    for block_log2 in range(7, 13):
        rows = (1 << block_log2) * 4
        prefill_mqa_schedule(starts[:rows], ends[:rows], 131_072, num_sms)
    _PREWARMED.add(key)
