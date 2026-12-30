# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Triton kernels for NVFP4 paged KV decode and union-of-rows sparse GQA."""

from __future__ import annotations

import triton
import triton.language as tl

from ._nvfp4_kv import _P_INV_SCALE, _P_SCALE, _load_halves

MAX_SPLITS = 64
TILE_QUERY_ROWS = 128
_LOG2_E = tl.constexpr(1.4426950408889634)


@triton.jit(do_not_specialize=["requests", "lengths", "bases"])
def _decode_kv_kernel(
    k_cache,
    v_cache,
    k_scale_cache,
    v_scale_cache,
    block_table,
    requests,
    lengths,
    bases,
    k_out,
    v_out,
    k_stride_page,
    k_stride_head,
    k_stride_token,
    v_stride_page,
    v_stride_head,
    v_stride_token,
    ks_stride_page,
    ks_stride_head,
    vs_stride_page,
    vs_stride_head,
    block_table_stride,
    TOKENS_PER_BLOCK: tl.constexpr,
    HEAD_DIM: tl.constexpr,
    NATURAL: tl.constexpr,
):
    page = tl.program_id(0)
    i = tl.program_id(1)
    kv_head = tl.program_id(2)
    num_kv_heads = tl.num_programs(2)
    HALF: tl.constexpr = HEAD_DIM // 2
    GROUPS: tl.constexpr = HEAD_DIM // 16
    length = tl.load(lengths + i)
    if page * TOKENS_PER_BLOCK >= length:
        return
    request = tl.load(requests + i).to(tl.int64)
    base = tl.load(bases + i).to(tl.int64)
    within = tl.arange(0, TOKENS_PER_BLOCK)
    valid = page * TOKENS_PER_BLOCK + within < length
    slot = tl.load(block_table + request * block_table_stride + page).to(tl.int64)
    pages = tl.zeros([TOKENS_PER_BLOCK], tl.int64) + slot
    k_even, k_odd = _load_halves(
        k_cache,
        k_scale_cache + pages * ks_stride_page + kv_head * ks_stride_head + within * GROUPS,
        pages,
        kv_head,
        within,
        valid,
        k_stride_page,
        k_stride_head,
        k_stride_token,
        1,
        TOKENS_PER_BLOCK,
        HEAD_DIM,
    )
    v_even, v_odd = _load_halves(
        v_cache,
        v_scale_cache
        + pages * vs_stride_page
        + kv_head * vs_stride_head
        + (within // 4) * (4 * GROUPS)
        + within % 4,
        pages,
        kv_head,
        within,
        valid,
        v_stride_page,
        v_stride_head,
        v_stride_token,
        4,
        TOKENS_PER_BLOCK,
        HEAD_DIM,
    )
    rows = (base + page * TOKENS_PER_BLOCK + within) * num_kv_heads + kv_head
    if NATURAL:
        col = tl.arange(0, HEAD_DIM)
        dst = rows[:, None] * HEAD_DIM + col[None, :]
        k = tl.reshape(tl.join(k_even, k_odd), [TOKENS_PER_BLOCK, HEAD_DIM])
        v = tl.reshape(tl.join(v_even, v_odd), [TOKENS_PER_BLOCK, HEAD_DIM])
        tl.store(k_out + dst, k, mask=valid[:, None])
        tl.store(v_out + dst, v, mask=valid[:, None])
    else:
        half = tl.arange(0, HALF)
        dst = rows[:, None] * HEAD_DIM + half[None, :]
        tl.store(k_out + dst, k_even, mask=valid[:, None])
        tl.store(k_out + dst + HALF, k_odd, mask=valid[:, None])
        tl.store(v_out + dst, v_even, mask=valid[:, None])
        tl.store(v_out + dst + HALF, v_odd, mask=valid[:, None])


@triton.jit(
    do_not_specialize=[
        "tile_row0",
        "tile_rows",
        "tile_request",
        "tile_kv_base",
        "row_len",
        "union",
        "union_count",
        "bits",
        "num_rows",
        "num_splits",
        "num_pages",
        "block_table_cols",
        "union_stride",
        "bits_stride",
    ]
)
def _union_sparse_attention_kernel(
    q,
    k_cache,
    v_cache,
    k_scale_cache,
    v_scale_cache,
    kv_scale_quant_orig,
    block_table,
    tile_row0,
    tile_rows,
    tile_request,
    tile_kv_base,
    row_len,
    union,
    union_count,
    bits,
    partial_output,
    partial_lse,
    output,
    softmax_scale,
    num_rows,
    num_splits,
    num_kv_heads,
    num_pages,
    block_table_cols,
    q_stride_row,
    q_stride_head,
    k_stride_page,
    k_stride_head,
    k_stride_token,
    v_stride_page,
    v_stride_head,
    v_stride_token,
    ks_stride_page,
    ks_stride_head,
    vs_stride_page,
    vs_stride_head,
    block_table_stride,
    row_len_stride,
    union_stride,
    bits_stride,
    output_stride_row,
    output_stride_head,
    GROUP: tl.constexpr,
    NUM_QUERY_HEADS: tl.constexpr,
    BQ: tl.constexpr,
    M_PAD: tl.constexpr,
    TOKENS_PER_BLOCK: tl.constexpr,
    BLOCK_N: tl.constexpr,
    HEAD_DIM: tl.constexpr,
    CAUSAL: tl.constexpr,
    DENSE_KV: tl.constexpr,
    COMPACT_MASK: tl.constexpr,
):
    t = tl.program_id(0).to(tl.int64)
    kv_head = tl.program_id(1)
    split = tl.program_id(2)
    M: tl.constexpr = M_PAD
    HALF: tl.constexpr = HEAD_DIM // 2
    GROUPS: tl.constexpr = HEAD_DIM // 16

    row0 = tl.load(tile_row0 + t).to(tl.int64)
    nrows = tl.load(tile_rows + t)
    request = tl.load(tile_request + t).to(tl.int64)
    m = tl.arange(0, M)
    local = m // GROUP
    row_ok = (m < BQ * GROUP) & (local < nrows)
    rows = row0 + local
    heads = kv_head * GROUP + m % GROUP
    lens = tl.load(row_len + rows * row_len_stride, mask=row_ok, other=0)
    score_scale = softmax_scale * _LOG2_E * tl.load(kv_scale_quant_orig + 1)
    v_global = tl.load(kv_scale_quant_orig + 2)

    half = tl.arange(0, HALF)
    q_ptr = q + rows[:, None] * q_stride_row + heads[:, None] * q_stride_head + 2 * half[None, :]
    q_even = tl.load(q_ptr, mask=row_ok[:, None], other=0.0).to(tl.float16)
    q_odd = tl.load(q_ptr + 1, mask=row_ok[:, None], other=0.0).to(tl.float16)
    if DENSE_KV:
        kv_base = tl.load(tile_kv_base + t).to(tl.int64)

    if CAUSAL:
        count = tl.maximum(tl.max(lens, axis=0), 0)
    else:
        count = tl.load(union_count + t)
    chunks = tl.cdiv(count, BLOCK_N)
    per_split = tl.cdiv(chunks, num_splits) * BLOCK_N
    lo = split * per_split
    hi = tl.minimum(count, lo + per_split)

    running_max = tl.full([M], -float("inf"), tl.float32)
    running_sum = tl.zeros([M], tl.float32)
    acc_even = tl.zeros([M, HALF], tl.float32)
    acc_odd = tl.zeros([M, HALF], tl.float32)
    offsets = tl.arange(0, BLOCK_N)
    for c0 in range(lo, hi, BLOCK_N):
        cols = c0 + offsets
        col_ok = cols < hi
        if CAUSAL:
            tokens = cols
            member = tokens[None, :] < lens[:, None]
        elif COMPACT_MASK:
            tokens = tl.load(union + t * union_stride + cols, mask=col_ok, other=0)
            masks = tl.load(bits + t * bits_stride + cols, mask=col_ok, other=0).to(tl.int32)
            member = row_ok[:, None] & (((masks[None, :] >> local[:, None]) & 1) != 0)
        else:
            tokens = tl.load(union + t * union_stride + cols, mask=col_ok, other=0)
            words = tl.load(
                bits + rows[:, None] * bits_stride + (tokens >> 5)[None, :],
                mask=row_ok[:, None] & col_ok[None, :],
                other=0,
            )
            member = ((words >> (tokens & 31)[None, :]) & 1) != 0
        if DENSE_KV:
            valid = col_ok
            kv_rows = (kv_base + tokens) * num_kv_heads + kv_head
            k_ptr = k_cache + kv_rows[:, None] * HEAD_DIM + half[None, :]
            k_even = tl.load(k_ptr, mask=valid[:, None], other=0.0)
            k_odd = tl.load(k_ptr + HALF, mask=valid[:, None], other=0.0)
        else:
            logical_pages = tokens // TOKENS_PER_BLOCK
            in_table = col_ok & (tokens >= 0) & (logical_pages < block_table_cols)
            pages = tl.load(
                block_table + request * block_table_stride + tl.where(in_table, logical_pages, 0),
                mask=in_table,
                other=-1,
            ).to(tl.int64)
            valid = in_table & (pages >= 0) & (pages < num_pages)
            pages = tl.where(valid, pages, 0)
            within = tl.where(valid, tokens % TOKENS_PER_BLOCK, 0)
            k_even, k_odd = _load_halves(
                k_cache,
                k_scale_cache + pages * ks_stride_page + kv_head * ks_stride_head + within * GROUPS,
                pages,
                kv_head,
                within,
                valid,
                k_stride_page,
                k_stride_head,
                k_stride_token,
                1,
                BLOCK_N,
                HEAD_DIM,
            )
        scores = tl.dot(q_even, tl.trans(k_even))
        scores = tl.dot(q_odd, tl.trans(k_odd), scores)
        keep = member & valid[None, :]
        scores = tl.where(keep, scores * score_scale, -float("inf"))
        next_max = tl.maximum(running_max, tl.max(scores, axis=1))
        safe_max = tl.where(next_max == -float("inf"), 0.0, next_max)
        correction = tl.math.exp2(running_max - safe_max)
        probabilities = tl.where(keep, tl.math.exp2(scores - safe_max[:, None]), 0.0)
        if DENSE_KV:
            v_ptr = v_cache + kv_rows[:, None] * HEAD_DIM + half[None, :]
            v_even = tl.load(v_ptr, mask=valid[:, None], other=0.0)
            v_odd = tl.load(v_ptr + HALF, mask=valid[:, None], other=0.0)
        else:
            v_even, v_odd = _load_halves(
                v_cache,
                v_scale_cache
                + pages * vs_stride_page
                + kv_head * vs_stride_head
                + (within // 4) * (4 * GROUPS)
                + within % 4,
                pages,
                kv_head,
                within,
                valid,
                v_stride_page,
                v_stride_head,
                v_stride_token,
                4,
                BLOCK_N,
                HEAD_DIM,
            )
        weights = (probabilities * _P_SCALE).to(tl.float16)
        acc_even = tl.dot(weights, v_even, acc_even * correction[:, None])
        acc_odd = tl.dot(weights, v_odd, acc_odd * correction[:, None])
        running_sum = running_sum * correction + tl.sum(probabilities, axis=1)
        running_max = next_max

    has_values = running_sum > 0
    denominator = tl.maximum(running_sum[:, None], 1.0e-20)
    even = tl.where(has_values[:, None], acc_even / denominator, 0.0) * (v_global * _P_INV_SCALE)
    odd = tl.where(has_values[:, None], acc_odd / denominator, 0.0) * (v_global * _P_INV_SCALE)
    if num_splits == 1:
        out_ptr = (
            output
            + rows[:, None] * output_stride_row
            + heads[:, None] * output_stride_head
            + 2 * half[None, :]
        )
        tl.store(out_ptr, even, mask=row_ok[:, None])
        tl.store(out_ptr + 1, odd, mask=row_ok[:, None])
    else:
        slot = (split * num_rows + rows) * NUM_QUERY_HEADS + heads
        part_ptr = partial_output + slot[:, None] * HEAD_DIM + 2 * half[None, :]
        tl.store(part_ptr, even, mask=row_ok[:, None])
        tl.store(part_ptr + 1, odd, mask=row_ok[:, None])
        lse = tl.where(
            has_values,
            running_max + tl.math.log2(tl.maximum(running_sum, 1.0e-20)),
            -float("inf"),
        )
        tl.store(partial_lse + slot, lse, mask=row_ok)


@triton.jit(do_not_specialize=["num_rows", "num_splits"])
def _union_merge_kernel(
    partial_output,
    partial_lse,
    output,
    num_rows,
    num_splits,
    output_stride_row,
    output_stride_head,
    NUM_QUERY_HEADS: tl.constexpr,
    MAX_SPLITS: tl.constexpr,
    HEAD_DIM: tl.constexpr,
):
    """Merge split-K attention partials using runtime split count."""
    row = tl.program_id(0).to(tl.int64)
    head = tl.program_id(1)
    split_offsets = tl.arange(0, MAX_SPLITS)
    dim_offsets = tl.arange(0, HEAD_DIM)
    split_mask = split_offsets < num_splits
    lse = tl.load(
        partial_lse + (split_offsets * num_rows + row) * NUM_QUERY_HEADS + head,
        mask=split_mask,
        other=-float("inf"),
    )
    max_lse = tl.max(lse, axis=0)
    has_values = max_lse > -float("inf")
    valid_split = split_mask & (lse > -float("inf"))
    weights = tl.math.exp2(tl.where(valid_split & has_values, lse - max_lse, -float("inf")))
    denominator = tl.sum(weights, axis=0)
    partials = tl.load(
        partial_output
        + ((split_offsets[:, None] * num_rows + row) * NUM_QUERY_HEADS + head) * HEAD_DIM
        + dim_offsets[None, :],
        mask=valid_split[:, None],
        other=0.0,
    )
    merged = tl.sum(partials * weights[:, None], axis=0)
    merged = tl.where(denominator > 0, merged / denominator, 0.0)
    tl.store(output + row * output_stride_row + head * output_stride_head + dim_offsets, merged)
