# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Write the MTP3 sampler store at graph replay. The decoder owns next-step inputs."""

import triton
import triton.language as tl


@triton.jit(
    do_not_specialize=["new_row", "new_col", "next_row", "next_col", "draft_row", "draft_col"]
)
def _mtp3_store(
    slot_ids,
    accepted,
    following,
    lens,
    drafts,
    store_new,
    store_next,
    store_lens,
    store_draft,
    new_row,
    new_col,
    next_row,
    next_col,
    draft_row,
    draft_col,
    SLOTS: tl.constexpr,
):
    row = tl.program_id(0)
    slot = tl.load(slot_ids + row)
    if (slot >= 0) & (slot < SLOTS):
        col = tl.arange(0, 4)
        count = tl.load(lens + row)
        new = tl.load(accepted + row * new_row + col * new_col, col < count, other=0)
        nxt = tl.load(following + row * next_row + col * next_col)
        draft = tl.load(drafts + row * draft_row + col * draft_col, col < 3, other=0)
        tl.store(store_new + col * SLOTS + slot, new)
        tl.store(store_next + col * SLOTS + slot, nxt)
        tl.store(store_draft + slot * 3 + col, draft, col < 3)
        tl.store(store_lens + slot, count)
