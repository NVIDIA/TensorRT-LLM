# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Triton kernels for per-tile selection membership words, ascending union, and SMEM MTP union."""

from __future__ import annotations

import triton
import triton.language as tl


@triton.jit
def _popc(x):
    return tl.inline_asm_elementwise(
        "popc.b32 $0, $1;", "=r,r", [x], dtype=tl.int32, is_pure=True, pack=1
    )


@triton.jit
def _merge_pos_mask(p0, m0, p1, m1):
    same = p0 == p1
    return p1, tl.where(same, m0 | m1, m1)


@triton.jit(
    do_not_specialize=[
        "indices",
        "scratch",
        "union",
        "union_mask",
        "union_count",
        "indices_stride",
        "union_stride",
        "mask_stride",
    ]
)
def _mtp_union_smem_kernel(
    indices,
    indices_stride,
    scratch,
    union,
    union_stride,
    union_mask,
    mask_stride,
    union_count,
    W: tl.constexpr,
    TOPK: tl.constexpr,
    CAP: tl.constexpr,
):
    """O(1)-in-seqlen SMEM union of W<=4 decode verify rows per request + compact uint8 mask."""
    t = tl.program_id(0).to(tl.int64)
    row0 = t * W
    i = tl.arange(0, CAP)
    r = i // TOPK
    k = i - r * TOPK
    in_w = r < W
    idx = tl.load(
        indices + (row0 + tl.minimum(r, W - 1)) * indices_stride + k,
        mask=in_w,
        other=-1,
    )
    sentinel = 0x7FFFFFFF
    valid = in_w & (idx >= 0)
    key = tl.where(valid, (idx << 2) | r, sentinel)
    skey = tl.sort(key)
    svalid = skey != sentinel
    pos = tl.where(svalid, skey >> 2, -1)
    rbit = tl.where(svalid, 1 << (skey & 3), 0).to(tl.int32)
    _, rev_mask = tl.associative_scan((pos, rbit), axis=0, combine_fn=_merge_pos_mask, reverse=True)
    sc_base = scratch + t * CAP
    tl.store(sc_base + i, pos)
    tl.debug_barrier()
    prev_pos = tl.load(sc_base + i - 1, mask=i > 0, other=-2)
    is_first = svalid & (pos != prev_pos)
    out_idx = tl.cumsum(is_first.to(tl.int32), axis=0) - 1
    tl.store(union + t * union_stride + out_idx, pos, mask=is_first)
    tl.store(union_mask + t * mask_stride + out_idx, rev_mask.to(tl.uint8), mask=is_first)
    tl.store(union_count + t, tl.sum(is_first.to(tl.int32), axis=0))


@triton.jit(
    do_not_specialize=[
        "indices",
        "tile_row0",
        "union",
        "union_count",
        "indices_stride",
        "union_stride",
    ]
)
def _sort_rows_smem_kernel(
    indices,
    indices_stride,
    tile_row0,
    union,
    union_stride,
    union_count,
    TOPK: tl.constexpr,
    BLOCK_TOPK: tl.constexpr,
):
    """O(1)-in-seqlen SMEM ascending sort for single-row tiles (-1 pads sorted to tail)."""
    t = tl.program_id(0).to(tl.int64)
    row = tl.load(tile_row0 + t).to(tl.int64)
    k = tl.arange(0, BLOCK_TOPK)
    in_k = k < TOPK
    idx = tl.load(indices + row * indices_stride + k, mask=in_k, other=-1)
    sentinel = 0x7FFFFFFF
    valid = in_k & (idx >= 0)
    key = tl.where(valid, idx, sentinel)
    sorted_key = tl.sort(key)
    out_val = tl.where(sorted_key == sentinel, -1, sorted_key)
    tl.store(union + t * union_stride + k, out_val, mask=in_k)
    tl.store(union_count + t, tl.sum(valid.to(tl.int32), axis=0))


@triton.jit(
    do_not_specialize=[
        "indices",
        "row_len",
        "tile_row0",
        "tile_rows",
        "indices_stride",
        "bits_stride",
    ]
)
def _index_bits_kernel(
    indices,
    indices_stride,
    row_len,
    tile_row0,
    tile_rows,
    bits,
    bits_stride,
    TOPK: tl.constexpr,
    BLOCK_E: tl.constexpr,
):
    """Clear and populate per-row membership words for tall tiles, one program per row."""
    t = tl.program_id(0).to(tl.int64)
    j = tl.program_id(1)
    nrows = tl.load(tile_rows + t)
    if j >= nrows:
        return
    row0 = tl.load(tile_row0 + t).to(tl.int64)
    words = tl.cdiv(tl.load(row_len + row0 + nrows - 1), 32)
    row_bits = bits + (row0 + j) * bits_stride
    e_local = tl.arange(0, BLOCK_E)
    for e0 in range(0, words, BLOCK_E):
        e = e0 + e_local
        tl.store(row_bits + e, tl.zeros([BLOCK_E], tl.int32), mask=e < words)
    tl.debug_barrier()
    for e0 in range(0, TOPK, BLOCK_E):
        e = e0 + e_local
        idx = tl.load(indices + (row0 + j) * indices_stride + e, mask=e < TOPK, other=-1)
        safe = tl.maximum(idx, 0)
        tl.atomic_or(row_bits + (safe >> 5), 1 << (safe & 31), mask=idx >= 0, sem="relaxed")


@triton.jit(
    do_not_specialize=[
        "indices",
        "row_len",
        "tile_row0",
        "tile_rows",
        "union",
        "union_count",
        "indices_stride",
        "bits_stride",
        "scratch_stride",
        "union_stride",
    ]
)
def _index_union_kernel(
    indices,
    indices_stride,
    row_len,
    tile_row0,
    tile_rows,
    bits,
    bits_stride,
    scratch,
    scratch_stride,
    union,
    union_stride,
    union_count,
    TOPK: tl.constexpr,
    BLOCK_E: tl.constexpr,
    BLOCK_W: tl.constexpr,
    PAD: tl.constexpr,
    EXPAND: tl.constexpr,
    BITS_DONE: tl.constexpr,
):
    t = tl.program_id(0).to(tl.int64)
    row0 = tl.load(tile_row0 + t).to(tl.int64)
    nrows = tl.load(tile_rows + t)
    words = tl.cdiv(tl.load(row_len + row0 + nrows - 1), 32)
    e_local = tl.arange(0, BLOCK_E)
    entries = nrows * TOPK
    if not BITS_DONE:
        cleared = nrows * words
        for e0 in range(0, cleared, BLOCK_E):
            e = e0 + e_local
            r = e // words
            tl.store(
                bits + (row0 + r) * bits_stride + (e - r * words),
                tl.zeros([BLOCK_E], tl.int32),
                mask=e < cleared,
            )
        tl.debug_barrier()
        for e0 in range(0, entries, BLOCK_E):
            e = e0 + e_local
            r = e // TOPK
            idx = tl.load(
                indices + (row0 + r) * indices_stride + (e - r * TOPK), mask=e < entries, other=-1
            )
            safe = tl.maximum(idx, 0)
            tl.atomic_or(
                bits + (row0 + r) * bits_stride + (safe >> 5),
                1 << (safe & 31),
                mask=idx >= 0,
                sem="relaxed",
            )
        tl.debug_barrier()
    out = union + t * union_stride
    w_local = tl.arange(0, BLOCK_W)
    carry = 0
    if EXPAND:
        bit = tl.arange(0, 32)
        below_mask = (1 << bit) - 1
        for w0 in range(0, words, BLOCK_W):
            w = w0 + w_local
            w_ok = w < words
            u = tl.zeros([BLOCK_W], tl.int32)
            for r in range(nrows):
                u |= tl.load(
                    bits + (row0 + r) * bits_stride + w, mask=w_ok, other=0, cache_modifier=".cg"
                )
            count = _popc(u)
            first = tl.cumsum(count, 0) - count + carry
            chosen = ((u[:, None] >> bit[None, :]) & 1) != 0
            rank = _popc(u[:, None] & below_mask[None, :])
            tl.store(
                out + first[:, None] + rank,
                w[:, None] * 32 + bit[None, :],
                mask=chosen & w_ok[:, None],
            )
            carry += tl.sum(count, 0)
    else:
        union_words = scratch + t * scratch_stride
        prefix = union_words + words
        for w0 in range(0, words, BLOCK_W):
            w = w0 + w_local
            w_ok = w < words
            u = tl.zeros([BLOCK_W], tl.int32)
            for r in range(nrows):
                u |= tl.load(
                    bits + (row0 + r) * bits_stride + w, mask=w_ok, other=0, cache_modifier=".cg"
                )
            count = _popc(u)
            tl.store(union_words + w, u, mask=w_ok)
            tl.store(prefix + w, tl.cumsum(count, 0) - count + carry, mask=w_ok)
            carry += tl.sum(count, 0)
        tl.debug_barrier()
        for e0 in range(0, entries, BLOCK_E):
            e = e0 + e_local
            r = e // TOPK
            idx = tl.load(
                indices + (row0 + r) * indices_stride + (e - r * TOPK), mask=e < entries, other=-1
            )
            ok = idx >= 0
            safe = tl.maximum(idx, 0)
            word = tl.load(union_words + (safe >> 5), mask=ok, other=0, cache_modifier=".cg")
            before = tl.load(prefix + (safe >> 5), mask=ok, other=0, cache_modifier=".cg")
            rank = before + _popc(word & ((1 << (safe & 31)) - 1))
            tl.store(out + rank, idx, mask=ok)
    if PAD:
        for e0 in range(0, TOPK, BLOCK_E):
            k = e0 + e_local
            tl.store(out + k, tl.full([BLOCK_E], -1, tl.int32), mask=(k >= carry) & (k < TOPK))
    tl.store(union_count + t, carry)
