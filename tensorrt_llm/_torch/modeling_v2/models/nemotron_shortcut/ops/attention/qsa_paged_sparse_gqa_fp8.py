# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Token-sparse GQA over HND E4M3 K/V pages with per-token FP32 scales, split over keys.

The K and V scales of a token live in its packed FP8 index-key page (`index_key_store_fp8`).
The dots run on the BF16 tensor cores: the keys and values widen exactly from E4M3, the K
scale multiplies the scores, and the V scales fold into the probabilities before the PV dot.

The split-K partials sit in `[rows, heads, splits, head_dim]` order, and `_qsa_fp8_merge_kernel`
combines them. It differs from the split-major merge of the BF16 op
(`_qsa_merge_splitk_kernel`): it normalizes the split weights before it sums the partials,
needs a power-of-two split count, and has no PDL and no output gate.

Two kernels serve constants a binding can fix:

- `preresolve` first maps the selected logical tokens of 16 to 128 rows of at most 16 query
  heads to physical `page * tpb + token` indices in one pass, so the split-K kernel loads one
  index per key instead of an index and then a page-table entry, and pipelines four tiles
  deep. It runs the split-K tile update on the same operands with the same splits, so it
  writes the same bits.
- `q_fp8` quantizes every query head row to E4M3 with its own FP32 scale. QK then runs on the
  FP8 tensor cores with the keys as the M operand, and PV in BF16 with the values as the M
  operand, accumulating into one FP32 tile under a running scale: the largest
  probability-weighted V scale so far. It changes the result, so it is a choice of the
  target, and it never runs with `batch_invariant`.
"""

from __future__ import annotations

import torch
import triton
import triton.language as tl

from tensorrt_llm._torch.modeling_v2.catalog._op import Arch, Cell, OpWrapper

from ..spans import one_device, plain_bits
from .index_key_store_fp8 import (
    FP8_PAGE_SCALE_BYTES,
    INDEX_DIM,
    K_SCALE,
    MAX_PAGE_STRIDE,
    MAX_PAGES,
    MAX_ROW_STRIDE,
    MAX_ROWS,
    PAGE_SIZES,
    V_SCALE,
    fp8_page_scale_ptrs,
    quantize_fp8_rows,
)
from .index_key_store_fp8 import fp8_page_scales as _fp8_page_scales
from .qsa_paged_kv_store_fp8 import HEAD_DIMS

_LOG2_E = tl.constexpr(1.4426950408889634)
_FP8_MAX = tl.constexpr(448.0)
_SCALE_FLOOR = tl.constexpr(1e-12)
_K_SCALE = tl.constexpr(K_SCALE)
_V_SCALE = tl.constexpr(V_SCALE)
#: Rows per step for which `preresolve` resolves the selections first.
_PRERESOLVE_ROWS = (16, 128)
#: More query heads take 32-row tiles, which spill registers with the deeper pipeline.
_PRERESOLVE_MAX_HEADS = 16
#: Selected tokens the resolve kernel maps per program.
_RESOLVE_BLOCK = 256
#: The deployment domain: query heads per KV head and selections a row reads.
MAX_HEADS = 32
MAX_TOPK = 4096


@triton.jit
def _qsa_fp8_tile(
    query,
    k_cache,
    v_cache,
    page,
    safe_pages,
    tokens,
    valid,
    dims,
    softmax_scale,
    running_max,
    running_sum,
    accumulator,
    k_stride_page: tl.constexpr,
    k_stride_token: tl.constexpr,
    v_stride_page: tl.constexpr,
    v_stride_token: tl.constexpr,
    slot_stride: tl.constexpr,
    TOKENS_PER_BLOCK: tl.constexpr,
    INDEX_DIM: tl.constexpr,
):
    """One online-softmax step over the keys at (`safe_pages`, `tokens`) where `valid`. Logits
    and maxima stay in natural units; only their differences go to base 2, so the difference of
    two large logits keeps its precision."""
    wide_tokens = tokens.to(tl.int64)
    keys = tl.load(
        k_cache
        + safe_pages[:, None] * k_stride_page
        + wide_tokens[:, None] * k_stride_token
        + dims[None, :],
        mask=valid[:, None],
        other=0.0,
    )
    scales = fp8_page_scale_ptrs(page, slot_stride, safe_pages, tokens, TOKENS_PER_BLOCK, INDEX_DIM)
    k_scale = tl.load(scales + _K_SCALE, mask=valid, other=0.0)
    scores = tl.dot(query, tl.trans(keys.to(query.dtype)))
    scores = scores * (k_scale[None, :] * softmax_scale)
    scores = tl.where(valid[None, :], scores, -float("inf"))

    next_max = tl.maximum(running_max, tl.max(scores, axis=1))
    # Until the split meets a valid token both maxima are -inf, and their difference is NaN.
    correction = tl.where(
        next_max > -float("inf"), tl.math.exp2((running_max - next_max) * _LOG2_E), 0.0
    )
    probabilities = tl.where(
        valid[None, :], tl.math.exp2((scores - next_max[:, None]) * _LOG2_E), 0.0
    )
    v_scale = tl.load(scales + _V_SCALE, mask=valid, other=0.0)
    values = tl.load(
        v_cache
        + safe_pages[:, None] * v_stride_page
        + wide_tokens[:, None] * v_stride_token
        + dims[None, :],
        mask=valid[:, None],
        other=0.0,
    )
    # The tile's largest V scale normalizes the folded probabilities, which keeps them <= 1.
    v_max = tl.maximum(tl.max(tl.where(valid, v_scale, 0.0), axis=0), _SCALE_FLOOR)
    weights = probabilities * (v_scale * tl.math.div_rn(1.0, v_max))[None, :]
    pv = tl.dot(weights.to(query.dtype), values.to(query.dtype))
    accumulator = accumulator * correction[:, None] + pv * v_max
    running_sum = running_sum * correction + tl.sum(probabilities, axis=1)
    return next_max, running_sum, accumulator


@triton.jit
def _qsa_fp8_finish(
    running_max,
    running_sum,
    accumulator,
    scale,
    row,
    split,
    heads,
    head_ok,
    dims,
    partial_output,
    partial_max,
    partial_sum,
    output,
    output_stride_row: tl.constexpr,
    output_stride_head: tl.constexpr,
    NUM_QUERY_HEADS: tl.constexpr,
    NUM_SPLITS: tl.constexpr,
    HEAD_DIM: tl.constexpr,
):
    """Normalize a split's accumulator, the output times the split's probability sum divided by
    `scale`, and store it as the output or as a split-K partial."""
    has_values = running_sum > 0
    total = tl.where(has_values, running_sum, 1.0)
    normalized = tl.where(has_values[:, None], accumulator / total[:, None] * scale[:, None], 0.0)
    if NUM_SPLITS == 1:
        tl.store(
            output + row * output_stride_row + heads[:, None] * output_stride_head + dims[None, :],
            normalized.to(output.dtype.element_ty),
            mask=head_ok[:, None],
        )
    else:
        # The split's maximum and probability sum stay apart: their sum in log space would lose
        # the mass of a split beside a maximum of large magnitude.
        base = (row * NUM_QUERY_HEADS + heads) * NUM_SPLITS + split
        tl.store(
            partial_output + base[:, None] * HEAD_DIM + dims[None, :],
            normalized,
            mask=head_ok[:, None],
        )
        tl.store(partial_max + base, tl.where(has_values, running_max, -float("inf")), mask=head_ok)
        tl.store(partial_sum + base, tl.where(has_values, total, 0.0), mask=head_ok)


@triton.jit
def _qsa_fp8_splitk_kernel(
    q,
    k_cache,
    v_cache,
    page,
    block_table,
    selected_tokens,
    request_indices,
    partial_output,
    partial_max,
    partial_sum,
    output,
    softmax_scale,
    q_stride_row: tl.constexpr,
    q_stride_head: tl.constexpr,
    k_stride_page: tl.constexpr,
    k_stride_token: tl.constexpr,
    v_stride_page: tl.constexpr,
    v_stride_token: tl.constexpr,
    slot_stride: tl.constexpr,
    block_table_stride: tl.constexpr,
    selected_stride: tl.constexpr,
    output_stride_row: tl.constexpr,
    output_stride_head: tl.constexpr,
    NUM_CACHE_PAGES: tl.constexpr,
    NUM_REQUESTS: tl.constexpr,
    PAGE_TABLE_WIDTH: tl.constexpr,
    NUM_QUERY_HEADS: tl.constexpr,
    TOKENS_PER_BLOCK: tl.constexpr,
    TOPK: tl.constexpr,
    NUM_SPLITS: tl.constexpr,
    NUM_TILES: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    HEAD_DIM: tl.constexpr,
    INDEX_DIM: tl.constexpr,
):
    row = tl.program_id(0).to(tl.int64)
    split = tl.program_id(1)
    request = tl.load(request_indices + row).to(tl.int64)
    valid_request = (request >= 0) & (request < NUM_REQUESTS)
    safe_request = tl.minimum(tl.maximum(request, 0), NUM_REQUESTS - 1)

    heads = tl.arange(0, BLOCK_M)
    head_ok = heads < NUM_QUERY_HEADS
    dims = tl.arange(0, HEAD_DIM)
    token_offsets = tl.arange(0, BLOCK_N)
    query = tl.load(
        q + row * q_stride_row + heads.to(tl.int64)[:, None] * q_stride_head + dims[None, :],
        mask=head_ok[:, None],
        other=0.0,
    )

    running_max = tl.full([BLOCK_M], -float("inf"), tl.float32)
    running_sum = tl.zeros([BLOCK_M], tl.float32)
    accumulator = tl.zeros([BLOCK_M, HEAD_DIM], tl.float32)

    for tile in range(split * NUM_TILES // NUM_SPLITS, (split + 1) * NUM_TILES // NUM_SPLITS):
        columns = tile * BLOCK_N + token_offsets
        logical = tl.load(
            selected_tokens + row * selected_stride + columns, mask=columns < TOPK, other=-1
        )
        safe_logical = tl.maximum(logical, 0)
        page_columns = safe_logical // TOKENS_PER_BLOCK
        tokens = safe_logical % TOKENS_PER_BLOCK
        valid = (
            valid_request & (columns < TOPK) & (logical >= 0) & (page_columns < PAGE_TABLE_WIDTH)
        )
        pages = tl.load(
            block_table
            + safe_request * block_table_stride
            + tl.minimum(page_columns, PAGE_TABLE_WIDTH - 1),
            mask=valid,
            other=-1,
        ).to(tl.int64)
        valid &= (pages >= 0) & (pages < NUM_CACHE_PAGES)
        safe_pages = tl.maximum(pages, 0)
        running_max, running_sum, accumulator = _qsa_fp8_tile(
            query,
            k_cache,
            v_cache,
            page,
            safe_pages,
            tokens,
            valid,
            dims,
            softmax_scale,
            running_max,
            running_sum,
            accumulator,
            k_stride_page,
            k_stride_token,
            v_stride_page,
            v_stride_token,
            slot_stride,
            TOKENS_PER_BLOCK,
            INDEX_DIM,
        )

    _qsa_fp8_finish(
        running_max,
        running_sum,
        accumulator,
        tl.full([BLOCK_M], 1.0, tl.float32),
        row,
        split,
        heads,
        head_ok,
        dims,
        partial_output,
        partial_max,
        partial_sum,
        output,
        output_stride_row,
        output_stride_head,
        NUM_QUERY_HEADS,
        NUM_SPLITS,
        HEAD_DIM,
    )


@triton.jit
def _qsa_fp8_resolve_kernel(
    selected_tokens,
    block_table,
    request_indices,
    resolved,
    selected_stride: tl.constexpr,
    block_table_stride: tl.constexpr,
    resolved_stride: tl.constexpr,
    NUM_CACHE_PAGES: tl.constexpr,
    NUM_REQUESTS: tl.constexpr,
    PAGE_TABLE_WIDTH: tl.constexpr,
    TOKENS_PER_BLOCK: tl.constexpr,
    TOPK: tl.constexpr,
    BLOCK: tl.constexpr,
):
    """`resolved[r, j]` = `page * tpb + token` of `selected_tokens[r, j]`, or -1 for no key."""
    row = tl.program_id(0).to(tl.int64)
    columns = tl.program_id(1) * BLOCK + tl.arange(0, BLOCK)
    request = tl.load(request_indices + row).to(tl.int64)
    valid_request = (request >= 0) & (request < NUM_REQUESTS)
    safe_request = tl.minimum(tl.maximum(request, 0), NUM_REQUESTS - 1)
    logical = tl.load(
        selected_tokens + row * selected_stride + columns, mask=columns < TOPK, other=-1
    )
    safe_logical = tl.maximum(logical, 0)
    page_columns = safe_logical // TOKENS_PER_BLOCK
    tokens = safe_logical % TOKENS_PER_BLOCK
    valid = valid_request & (columns < TOPK) & (logical >= 0) & (page_columns < PAGE_TABLE_WIDTH)
    pages = tl.load(
        block_table
        + safe_request * block_table_stride
        + tl.minimum(page_columns, PAGE_TABLE_WIDTH - 1),
        mask=valid,
        other=-1,
    ).to(tl.int64)
    valid &= (pages >= 0) & (pages < NUM_CACHE_PAGES)
    flat = tl.where(valid, pages * TOKENS_PER_BLOCK + tokens, -1)
    tl.store(resolved + row * resolved_stride + columns, flat.to(tl.int32), mask=columns < TOPK)


@triton.jit
def _qsa_fp8_resolved_splitk_kernel(
    q,
    k_cache,
    v_cache,
    page,
    resolved,
    partial_output,
    partial_max,
    partial_sum,
    output,
    softmax_scale,
    q_stride_row: tl.constexpr,
    q_stride_head: tl.constexpr,
    k_stride_page: tl.constexpr,
    k_stride_token: tl.constexpr,
    v_stride_page: tl.constexpr,
    v_stride_token: tl.constexpr,
    slot_stride: tl.constexpr,
    resolved_stride: tl.constexpr,
    output_stride_row: tl.constexpr,
    output_stride_head: tl.constexpr,
    NUM_QUERY_HEADS: tl.constexpr,
    TOKENS_PER_BLOCK: tl.constexpr,
    TOPK: tl.constexpr,
    NUM_SPLITS: tl.constexpr,
    NUM_TILES: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    HEAD_DIM: tl.constexpr,
    INDEX_DIM: tl.constexpr,
):
    """`_qsa_fp8_splitk_kernel` over keys `_qsa_fp8_resolve_kernel` already resolved."""
    row = tl.program_id(0).to(tl.int64)
    split = tl.program_id(1)
    heads = tl.arange(0, BLOCK_M)
    head_ok = heads < NUM_QUERY_HEADS
    dims = tl.arange(0, HEAD_DIM)
    token_offsets = tl.arange(0, BLOCK_N)
    query = tl.load(
        q + row * q_stride_row + heads.to(tl.int64)[:, None] * q_stride_head + dims[None, :],
        mask=head_ok[:, None],
        other=0.0,
    )

    running_max = tl.full([BLOCK_M], -float("inf"), tl.float32)
    running_sum = tl.zeros([BLOCK_M], tl.float32)
    accumulator = tl.zeros([BLOCK_M, HEAD_DIM], tl.float32)

    for tile in range(split * NUM_TILES // NUM_SPLITS, (split + 1) * NUM_TILES // NUM_SPLITS):
        columns = tile * BLOCK_N + token_offsets
        flat = tl.load(resolved + row * resolved_stride + columns, mask=columns < TOPK, other=-1)
        valid = flat >= 0
        safe_flat = tl.maximum(flat, 0)
        safe_pages = (safe_flat // TOKENS_PER_BLOCK).to(tl.int64)
        tokens = safe_flat % TOKENS_PER_BLOCK
        running_max, running_sum, accumulator = _qsa_fp8_tile(
            query,
            k_cache,
            v_cache,
            page,
            safe_pages,
            tokens,
            valid,
            dims,
            softmax_scale,
            running_max,
            running_sum,
            accumulator,
            k_stride_page,
            k_stride_token,
            v_stride_page,
            v_stride_token,
            slot_stride,
            TOKENS_PER_BLOCK,
            INDEX_DIM,
        )

    _qsa_fp8_finish(
        running_max,
        running_sum,
        accumulator,
        tl.full([BLOCK_M], 1.0, tl.float32),
        row,
        split,
        heads,
        head_ok,
        dims,
        partial_output,
        partial_max,
        partial_sum,
        output,
        output_stride_row,
        output_stride_head,
        NUM_QUERY_HEADS,
        NUM_SPLITS,
        HEAD_DIM,
    )


@triton.jit
def _qsa_fp8_q8_splitk_kernel(
    q,
    k_cache,
    v_cache,
    page,
    block_table,
    selected_tokens,
    request_indices,
    partial_output,
    partial_max,
    partial_sum,
    output,
    softmax_scale,
    q_stride_row: tl.constexpr,
    q_stride_head: tl.constexpr,
    k_stride_page: tl.constexpr,
    k_stride_token: tl.constexpr,
    v_stride_page: tl.constexpr,
    v_stride_token: tl.constexpr,
    slot_stride: tl.constexpr,
    block_table_stride: tl.constexpr,
    selected_stride: tl.constexpr,
    output_stride_row: tl.constexpr,
    output_stride_head: tl.constexpr,
    NUM_CACHE_PAGES: tl.constexpr,
    NUM_REQUESTS: tl.constexpr,
    PAGE_TABLE_WIDTH: tl.constexpr,
    NUM_QUERY_HEADS: tl.constexpr,
    TOKENS_PER_BLOCK: tl.constexpr,
    TOPK: tl.constexpr,
    NUM_SPLITS: tl.constexpr,
    NUM_TILES: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    HEAD_DIM: tl.constexpr,
    INDEX_DIM: tl.constexpr,
):
    """Split-K sparse GQA with E4M3 query rows: FP8 QK, BF16 PV into a transposed accumulator."""
    row = tl.program_id(0).to(tl.int64)
    split = tl.program_id(1)
    request = tl.load(request_indices + row).to(tl.int64)
    valid_request = (request >= 0) & (request < NUM_REQUESTS)
    safe_request = tl.minimum(tl.maximum(request, 0), NUM_REQUESTS - 1)

    heads = tl.arange(0, BLOCK_M)
    head_ok = heads < NUM_QUERY_HEADS
    dims = tl.arange(0, HEAD_DIM)
    token_offsets = tl.arange(0, BLOCK_N)
    wide = tl.load(
        q + row * q_stride_row + heads.to(tl.int64)[:, None] * q_stride_head + dims[None, :],
        mask=head_ok[:, None],
        other=0.0,
    ).to(tl.float32)
    q_scale = tl.maximum(tl.max(tl.abs(wide), axis=1) * (1.0 / _FP8_MAX), _SCALE_FLOOR)
    quantized = tl.clamp(wide * tl.math.div_rn(1.0, q_scale)[:, None], -_FP8_MAX, _FP8_MAX)
    query_t = tl.trans(quantized.to(tl.float8e4nv))
    q_scale_natural = q_scale * softmax_scale

    running_max = tl.full([BLOCK_M], -float("inf"), tl.float32)
    running_sum = tl.zeros([BLOCK_M], tl.float32)
    # The accumulator holds the PV sum divided by acc_scale, the largest probability-weighted V
    # scale seen so far after the softmax corrections, so the BF16 weights stay <= 1 and the
    # largest weight of the row is 1. BF16 keeps FP32's exponent range: a weight 2**-26 below
    # the largest does not underflow, as it would in FP16. E4M3 values are exact in BF16.
    acc_scale = tl.full([BLOCK_M], _SCALE_FLOOR, tl.float32)
    acc_t = tl.zeros([HEAD_DIM, BLOCK_M], tl.float32)

    for tile in range(split * NUM_TILES // NUM_SPLITS, (split + 1) * NUM_TILES // NUM_SPLITS):
        columns = tile * BLOCK_N + token_offsets
        logical = tl.load(
            selected_tokens + row * selected_stride + columns, mask=columns < TOPK, other=-1
        )
        safe_logical = tl.maximum(logical, 0)
        page_columns = safe_logical // TOKENS_PER_BLOCK
        tokens = safe_logical % TOKENS_PER_BLOCK
        valid = (
            valid_request & (columns < TOPK) & (logical >= 0) & (page_columns < PAGE_TABLE_WIDTH)
        )
        pages = tl.load(
            block_table
            + safe_request * block_table_stride
            + tl.minimum(page_columns, PAGE_TABLE_WIDTH - 1),
            mask=valid,
            other=-1,
        ).to(tl.int64)
        valid &= (pages >= 0) & (pages < NUM_CACHE_PAGES)
        safe_pages = tl.maximum(pages, 0)

        wide_tokens = tokens.to(tl.int64)
        keys = tl.load(
            k_cache
            + safe_pages[:, None] * k_stride_page
            + wide_tokens[:, None] * k_stride_token
            + dims[None, :],
            mask=valid[:, None],
            other=0.0,
        )
        scales = fp8_page_scale_ptrs(
            page, slot_stride, safe_pages, tokens, TOKENS_PER_BLOCK, INDEX_DIM
        )
        k_scale = tl.load(scales + _K_SCALE, mask=valid, other=0.0)
        v_scale = tl.load(scales + _V_SCALE, mask=valid, other=0.0)
        scores = tl.trans(tl.dot(keys, query_t)) * (q_scale_natural[:, None] * k_scale[None, :])
        scores = tl.where(valid[None, :], scores, -float("inf"))
        values = tl.load(
            v_cache
            + safe_pages[:, None] * v_stride_page
            + wide_tokens[:, None] * v_stride_token
            + dims[None, :],
            mask=valid[:, None],
            other=0.0,
        )

        # Natural-unit logits and maxima; only the differences go to base 2.
        next_max = tl.maximum(running_max, tl.max(scores, axis=1))
        correction = tl.where(
            next_max > -float("inf"), tl.math.exp2((running_max - next_max) * _LOG2_E), 0.0
        )
        probabilities = tl.where(
            valid[None, :], tl.math.exp2((scores - next_max[:, None]) * _LOG2_E), 0.0
        )
        folded = probabilities * v_scale[None, :]
        next_scale = tl.maximum(
            tl.maximum(acc_scale * correction, tl.max(folded, axis=1)), _SCALE_FLOOR
        )
        weights = folded * tl.math.div_rn(1.0, next_scale)[:, None]
        acc_t = tl.dot(
            tl.trans(values.to(tl.bfloat16)),
            tl.trans(weights.to(tl.bfloat16)),
            acc_t * ((acc_scale * correction) / next_scale)[None, :],
        )
        acc_scale = next_scale
        running_sum = running_sum * correction + tl.sum(probabilities, axis=1)
        running_max = next_max

    _qsa_fp8_finish(
        running_max,
        running_sum,
        tl.trans(acc_t),
        acc_scale,
        row,
        split,
        heads,
        head_ok,
        dims,
        partial_output,
        partial_max,
        partial_sum,
        output,
        output_stride_row,
        output_stride_head,
        NUM_QUERY_HEADS,
        NUM_SPLITS,
        HEAD_DIM,
    )


@triton.jit
def _qsa_fp8_merge_kernel(
    partial_output,
    partial_max,
    partial_sum,
    output,
    output_stride_row: tl.constexpr,
    output_stride_head: tl.constexpr,
    NUM_QUERY_HEADS: tl.constexpr,
    NUM_SPLITS: tl.constexpr,
    HEAD_DIM: tl.constexpr,
):
    row = tl.program_id(0).to(tl.int64)
    head = tl.program_id(1)
    dims = tl.arange(0, HEAD_DIM)
    splits = tl.arange(0, NUM_SPLITS)
    base = (row * NUM_QUERY_HEADS + head) * NUM_SPLITS
    maxima = tl.load(partial_max + base + splits)
    sums = tl.load(partial_sum + base + splits)
    top = tl.max(maxima, axis=0)
    # A split weighs its probability sum at the common maximum: exp(max - top) * sum, with the
    # natural-unit difference taken to base 2.
    weights = tl.where(
        sums > 0,
        tl.math.exp2((maxima - tl.where(top > -float("inf"), top, 0.0)) * _LOG2_E) * sums,
        0.0,
    )
    total = tl.sum(weights, axis=0)
    weights = tl.where(total > 0, weights / tl.where(total > 0, total, 1.0), 0.0)
    partials = tl.load(partial_output + (base + splits)[:, None] * HEAD_DIM + dims[None, :])
    merged = tl.sum(partials * weights[:, None], axis=0)
    tl.store(
        output + row * output_stride_row + head * output_stride_head + dims,
        merged.to(output.dtype.element_ty),
    )


def _resolves_first(rows: int, num_q_heads: int) -> bool:
    """Whether `preresolve` maps the selections to physical keys before attending."""
    return (
        _PRERESOLVE_ROWS[0] <= rows <= _PRERESOLVE_ROWS[1] and num_q_heads <= _PRERESOLVE_MAX_HEADS
    )


def _attend_fp8_query(
    q: torch.Tensor,
    k_cache: torch.Tensor,
    v_cache: torch.Tensor,
    index_page: torch.Tensor,
    block_table: torch.Tensor,
    selected_tokens: torch.Tensor,
    request_indices: torch.Tensor,
    tokens_per_block: int,
    softmax_scale: float,
    output: torch.Tensor,
) -> torch.Tensor:
    """Fill `output` by the E4M3-query kernel and, over several splits, the merge kernel."""
    rows, num_q_heads, head_dim = q.shape
    topk = selected_tokens.shape[1]
    block_n = 128 if topk >= 128 else 64
    target = 32 if rows <= 4 else 16 if rows <= 16 else 8 if rows <= 48 else 4
    target = target if rows <= 128 else 1
    useful = min(target, triton.cdiv(topk, block_n))
    num_splits = 1 << (useful.bit_length() - 1)
    if num_splits == 1:
        partial_output = partial_max = partial_sum = output
    else:
        partial_output = torch.empty(
            (rows, num_q_heads, num_splits, head_dim), dtype=torch.float32, device=q.device
        )
        partial_max = torch.empty(
            (rows, num_q_heads, num_splits), dtype=torch.float32, device=q.device
        )
        partial_sum = torch.empty_like(partial_max)
    _qsa_fp8_q8_splitk_kernel[(rows, num_splits)](
        q,
        k_cache,
        v_cache,
        index_page,
        block_table,
        selected_tokens,
        request_indices,
        partial_output,
        partial_max,
        partial_sum,
        output,
        softmax_scale,
        q.stride(0),
        q.stride(1),
        k_cache.stride(0),
        k_cache.stride(2),
        v_cache.stride(0),
        v_cache.stride(2),
        index_page.stride(0),
        block_table.stride(0),
        selected_tokens.stride(0),
        output.stride(0),
        output.stride(1),
        NUM_CACHE_PAGES=k_cache.shape[0],
        NUM_REQUESTS=block_table.shape[0],
        PAGE_TABLE_WIDTH=block_table.shape[1],
        NUM_QUERY_HEADS=num_q_heads,
        TOKENS_PER_BLOCK=tokens_per_block,
        TOPK=topk,
        NUM_SPLITS=num_splits,
        NUM_TILES=triton.cdiv(topk, block_n),
        BLOCK_M=max(16, triton.next_power_of_2(num_q_heads)),
        BLOCK_N=block_n,
        HEAD_DIM=head_dim,
        INDEX_DIM=index_page.shape[3] - FP8_PAGE_SCALE_BYTES,
        # Four warps would hold the BF16 value tile and the accumulator in registers and spill.
        num_warps=8,
        num_stages=2,
    )
    if num_splits > 1:
        _qsa_fp8_merge_kernel[(rows, num_q_heads)](
            partial_output,
            partial_max,
            partial_sum,
            output,
            output.stride(0),
            output.stride(1),
            NUM_QUERY_HEADS=num_q_heads,
            NUM_SPLITS=num_splits,
            HEAD_DIM=head_dim,
            num_warps=4,
        )
    return output


def _gather_fp8(cache: torch.Tensor, pages: torch.Tensor, tokens: torch.Tensor) -> torch.Tensor:
    """FP32 values of one KV head's rows at (`pages`, `tokens`) of an HND E4M3 cache."""
    return cache.view(torch.uint8)[pages, 0, tokens].view(torch.float8_e4m3fn).float()


def _selected_keys(
    num_pages: int,
    block_table: torch.Tensor,
    selected_tokens: torch.Tensor,
    request_indices: torch.Tensor,
    tokens_per_block: int,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """The page and token of every selection `[N, topk]`, 0 where it selects nothing, and
    whether it selects a key: a position of at least 0 inside the request's block table whose
    page is allocated and inside the cache, of a request that indexes the table."""
    selected = selected_tokens.long()
    requests = request_indices.long()[:, None].expand_as(selected)
    num_requests, width = block_table.shape
    columns = torch.div(selected, tokens_per_block, rounding_mode="floor")
    valid = (selected >= 0) & (columns < width) & (requests >= 0) & (requests < num_requests)
    pages = torch.full_like(selected, -1)
    pages[valid] = block_table[requests[valid], columns[valid]].long()
    valid &= (pages >= 0) & (pages < num_pages)
    zero = torch.zeros_like(selected)
    tokens = torch.where(valid, selected % tokens_per_block, zero)
    return torch.where(valid, pages, zero), tokens, valid


class QsaPagedSparseGqaFp8(OpWrapper):
    """Run token-sparse GQA over HND E4M3 K/V pages referenced by logical token indices.

    `out[r, h] = softmax(scale * q[r, h] . K_r) V_r`, where K_r and V_r are the dequantized
    rows, values times their FP32 scales, of the tokens that `selected_tokens[r]` names in
    request `request_indices[r]`. A -1 entry, a position past the block table or an
    unallocated page selects nothing; a row that selects nothing returns zeros.

    `q` `[N, Hq, D]` BF16 with dense heads, 1 to 32 query heads. `k_cache`, `v_cache`
    `[slots, 1, tpb, D]` E4M3 of dense token rows, and `index_page`
    `[slots, tpb, 1, index_dim + 16]` uint8 that holds their K and V scales.
    `block_table` `[requests, pages]` int32 maps logical pages to
    slots. `selected_tokens` `[N, topk]` int32. With `batch_invariant`, one program reduces a
    row's keys in a fixed order, so a row's output does not depend on the other rows.

    Two constants of the binding, fixed by the target at load: `preresolve` changes no bit of
    the result. `q_fp8` replaces `q[r, h]` by its E4M3 quantization with its own FP32 scale,
    dequantized again, except with `batch_invariant`, which keeps the exact query.
    """

    ARCHS = frozenset({Arch.SM_90})
    CELLS: tuple[Cell, ...] = (
        Cell(
            why="split-K decode over strided multi-layer pages with padding (-1) entries",
            spec=dict(
                rows=4,
                heads_q=8,
                head_dim=256,
                index_dim=128,
                tokens_per_block=32,
                pages=24,
                topk=128,
                slot_pages=6,
                layer=2,
                batch_invariant=False,
            ),
        ),
        Cell(
            why="single-split batch-invariant mode, 32 query heads, 16-token pages",
            spec=dict(
                rows=8,
                heads_q=32,
                head_dim=256,
                index_dim=128,
                tokens_per_block=16,
                pages=48,
                topk=128,
                slot_pages=6,
                layer=2,
                batch_invariant=True,
            ),
        ),
        Cell(
            why="2048-token selections merged from many splits, 64-token pages",
            spec=dict(
                rows=2,
                heads_q=16,
                head_dim=256,
                index_dim=128,
                tokens_per_block=64,
                pages=40,
                topk=2048,
                batch_invariant=False,
            ),
        ),
        Cell(
            why="prefill rows over 128-key tiles in one split",
            spec=dict(
                rows=160,
                heads_q=8,
                head_dim=256,
                index_dim=128,
                tokens_per_block=32,
                pages=24,
                topk=256,
                batch_invariant=False,
            ),
        ),
        Cell(
            why="preresolved selections of 16 rows over strided multi-layer 32-token pages",
            spec=dict(
                rows=16,
                heads_q=8,
                head_dim=256,
                index_dim=128,
                tokens_per_block=32,
                pages=24,
                topk=256,
                slot_pages=6,
                layer=2,
                batch_invariant=False,
                preresolve=True,
            ),
        ),
        Cell(
            why="preresolved selections of 40 rows, 16 query heads, 200 keys in 64-token pages",
            spec=dict(
                rows=40,
                heads_q=16,
                head_dim=256,
                index_dim=128,
                tokens_per_block=64,
                pages=40,
                topk=200,
                batch_invariant=False,
                preresolve=True,
            ),
        ),
        Cell(
            why="preresolved selections of 24 rows over 16-token pages",
            spec=dict(
                rows=24,
                heads_q=8,
                head_dim=256,
                index_dim=128,
                tokens_per_block=16,
                pages=48,
                topk=128,
                batch_invariant=False,
                preresolve=True,
            ),
        ),
        Cell(
            why="preresolve asked for 4 decode rows keeps the logical-index kernel",
            spec=dict(
                rows=4,
                heads_q=8,
                head_dim=256,
                index_dim=128,
                tokens_per_block=16,
                pages=24,
                topk=128,
                batch_invariant=False,
                preresolve=True,
            ),
        ),
        Cell(
            why="preresolve asked for 24 rows of 32 query heads keeps the logical-index kernel",
            spec=dict(
                rows=24,
                heads_q=32,
                head_dim=256,
                index_dim=128,
                tokens_per_block=32,
                pages=24,
                topk=128,
                batch_invariant=False,
                preresolve=True,
            ),
        ),
        Cell(
            why="E4M3 queries of 64-column heads, the narrowest of HEAD_DIMS, split over 128-key "
            "tiles, 8 query heads, 32-token pages",
            spec=dict(
                rows=4,
                heads_q=8,
                head_dim=64,
                index_dim=128,
                tokens_per_block=32,
                pages=24,
                topk=256,
                slot_pages=6,
                layer=2,
                batch_invariant=False,
                q_fp8=True,
            ),
        ),
        Cell(
            why="E4M3 queries of 32 heads over 2048 selections in 16-token pages, 16 splits",
            spec=dict(
                rows=2,
                heads_q=32,
                head_dim=256,
                index_dim=128,
                tokens_per_block=16,
                pages=48,
                topk=2048,
                batch_invariant=False,
                q_fp8=True,
            ),
        ),
        Cell(
            why="E4M3 queries of prefill rows in one split, 96 selections in 64-key tiles",
            spec=dict(
                rows=160,
                heads_q=8,
                head_dim=256,
                index_dim=128,
                tokens_per_block=64,
                pages=24,
                topk=96,
                batch_invariant=False,
                q_fp8=True,
            ),
        ),
        Cell(
            why="E4M3 queries asked for with batch_invariant keep the exact query",
            spec=dict(
                rows=8,
                heads_q=32,
                head_dim=256,
                index_dim=128,
                tokens_per_block=16,
                pages=48,
                topk=128,
                batch_invariant=True,
                q_fp8=True,
                preresolve=True,
            ),
        ),
        Cell(
            why="values 56 and -55.75 at equal logits in one tile, which cancel to 0.125: each "
            "folded weight rounds to BF16, within the bound that rounding gives the output",
            spec=dict(
                rows=2,
                heads_q=8,
                head_dim=128,
                index_dim=128,
                tokens_per_block=16,
                pages=2,
                topk=128,
                batch_invariant=False,
                values="cancelling",
            ),
        ),
        Cell(
            why="E4M3 queries over values 1 and 2**26 at V scales 1/448 and 2**26/448: the "
            "smaller folded weight is 2**-26 of the larger, which BF16 holds",
            spec=dict(
                rows=2,
                heads_q=8,
                head_dim=256,
                index_dim=128,
                tokens_per_block=16,
                pages=2,
                topk=64,
                batch_invariant=False,
                q_fp8=True,
                values="wide scales",
            ),
        ),
        Cell(
            why="a BF16 query over V scales 1/448 and 1e8/448 in one tile, the larger 100 logits "
            "below: the token that dominates the output keeps its weight",
            spec=dict(
                rows=2,
                heads_q=8,
                head_dim=256,
                index_dim=128,
                tokens_per_block=16,
                pages=2,
                topk=64,
                batch_invariant=False,
                values="disparate scales",
            ),
        ),
        Cell(
            why="E4M3 queries over V scales 1/448 and 1e8/448 in one tile, the larger 100 logits "
            "below: the token that dominates the output keeps its weight",
            spec=dict(
                rows=2,
                heads_q=8,
                head_dim=256,
                index_dim=128,
                tokens_per_block=16,
                pages=2,
                topk=64,
                batch_invariant=False,
                q_fp8=True,
                values="disparate scales",
            ),
        ),
        Cell(
            why="a BF16 query that scores 65 keys at 2**28 in splits of 64 and 1: the merge "
            "weighs each split by its probability sum",
            spec=dict(
                rows=2,
                heads_q=8,
                head_dim=128,
                index_dim=128,
                tokens_per_block=16,
                pages=5,
                topk=128,
                batch_invariant=False,
                values="large equal scores",
            ),
        ),
        Cell(
            why="E4M3 queries that score 129 keys at 2**28 in splits of 128 and 1: the merge "
            "weighs each split by its probability sum",
            spec=dict(
                rows=2,
                heads_q=8,
                head_dim=128,
                index_dim=128,
                tokens_per_block=16,
                pages=9,
                topk=256,
                batch_invariant=False,
                q_fp8=True,
                values="large equal scores",
            ),
        ),
        Cell(
            why="a BF16 query's logits 2**24 and 2**24 + 2 in two splits: maxima subtracted in "
            "natural units keep their difference",
            spec=dict(
                rows=2,
                heads_q=8,
                head_dim=256,
                index_dim=128,
                tokens_per_block=16,
                pages=1,
                topk=128,
                batch_invariant=False,
                values="large unequal scores",
            ),
        ),
        Cell(
            why="E4M3 queries' logits 2**24 and 2**24 + 2 in two splits: maxima subtracted in "
            "natural units keep their difference",
            spec=dict(
                rows=2,
                heads_q=8,
                head_dim=256,
                index_dim=128,
                tokens_per_block=16,
                pages=1,
                topk=256,
                batch_invariant=False,
                q_fp8=True,
                values="large unequal scores",
            ),
        ),
        Cell(
            why="E4M3 queries over two keys that share 448 * 448 in column 0, one with 1 * 1 more in "
            "column 64: the FP8 accumulation loses the logit difference of 1",
            spec=dict(
                rows=2,
                heads_q=8,
                head_dim=256,
                index_dim=128,
                tokens_per_block=16,
                pages=1,
                topk=64,
                batch_invariant=False,
                q_fp8=True,
                values="late difference",
                difference=1,
            ),
        ),
        Cell(
            why="E4M3 queries over two keys that share 448 * 448 in column 0, one with 1 * 16 more "
            "in column 64: the FP8 accumulation keeps the logit difference of 16",
            spec=dict(
                rows=2,
                heads_q=8,
                head_dim=256,
                index_dim=128,
                tokens_per_block=16,
                pages=1,
                topk=64,
                batch_invariant=False,
                q_fp8=True,
                values="late difference",
                difference=16,
            ),
        ),
    )

    note = """
    The probabilities and the V-scaled weights round to the query dtype before the PV dot, as
    in the BF16 op. The partials and the merge stay in FP32. With `batch_invariant` the op uses
    one split and 64-key tiles; otherwise more than 128 rows take 128-key tiles in one split,
    and fewer rows split the keys into up to 32 power-of-two parts. `preresolve` takes effect
    for 16 to 128 rows of at most 16 query heads without `batch_invariant` and runs the same
    tile update on the same splits. With `q_fp8` the QK dot keeps SM90's reduced-precision FP8
    accumulation, the weights round to BF16, a top-k of at least 128 takes 128-key tiles, and up
    to 4, 16, 48 and 128 rows split the keys into up to 32, 16, 8 and 4 power-of-two parts, more
    rows into one; `q_fp8` takes a head dimension divisible by 64.

    Each folded weight of a row, a probability times its V scale over n = max(m, 1e-12), rounds
    to BF16 before the PV dot. For a BF16 query m is the largest V scale of the tile, so every
    weight is at most 1. The weight of the token that dominates the row can be far below 1.
    With `q_fp8` m is the largest probability-weighted V scale of the row so far, so that
    token's weight is 1 unless m is below 1e-12. BF16 has the exponent range of FP32, so a
    weight below its smallest normal value rounds to within 2**-134 of itself. Such a weight
    moves an output by at most 2**-134 * 448 * n, and only a weight of at most 2**-134 rounds
    to 0. Logits and maxima stay in natural units, and only their differences go to base 2, as
    `exp2((x - max) * log2(e))`, so two large logits keep their difference. The merge keeps
    each split's maximum and probability sum apart and weighs a split by `exp(max - top) * sum`.
    The kernels offset rows, heads, pages and tokens in 64 bits.

    With `q_fp8` the QK dot of a key is one E4M3 dot over the head dimension. SM90's FP8 tensor
    cores keep about 14 significant bits of a running sum (DeepSeek-V3 technical report, section
    3.3.2). Triton moves the sum of an FP8 dot to FP32 every `max_num_imprecise_acc` columns.
    Its default on SM90 is 2**30, so the dot keeps the reduced precision over the head
    dimension. A product below the last unit of the running sum, about 2**-13 of its magnitude,
    can then be lost. Two dots that differ by less than that unit can give equal logits. A
    logit's error is the lost part of its dot times the query, key and softmax scales.

    `is_valid` admits the deployment domain: 1 to `MAX_HEADS` query heads of `HEAD_DIMS`
    columns, 128-wide index keys, 16-, 32- or 64-token pages, dense heads and token rows, at
    most `MAX_ROWS` rows of at most `MAX_TOPK` selections, row strides of at most 2**20
    elements, page strides below 2**31 bytes, a softmax scale above 0 and at most 1 (the
    model's is `head_dim**-0.5`), the finite E4M3 keys and values and nonnegative finite scales
    that the store writes, and logits and accumulators that are finite in FP32. A launch then
    holds at most 32768 rows, 32 splits, 32 query heads in the merge and 16 selection blocks in
    the resolve.
    """

    def __call__(
        self,
        q: torch.Tensor,
        k_cache: torch.Tensor,
        v_cache: torch.Tensor,
        index_page: torch.Tensor,
        block_table: torch.Tensor,
        selected_tokens: torch.Tensor,
        request_indices: torch.Tensor,
        tokens_per_block: int,
        softmax_scale: float,
        *,
        batch_invariant: bool = False,
        q_fp8: bool = False,
        preresolve: bool = False,
    ) -> torch.Tensor:
        rows, num_q_heads, head_dim = q.shape
        output = torch.empty(q.shape, dtype=q.dtype, device=q.device)
        if rows == 0:
            return output
        topk = selected_tokens.shape[1]
        if q_fp8 and not batch_invariant:
            return _attend_fp8_query(
                q,
                k_cache,
                v_cache,
                index_page,
                block_table,
                selected_tokens,
                request_indices,
                tokens_per_block,
                softmax_scale,
                output,
            )
        if batch_invariant:
            block_n, num_splits = 64, 1
        else:
            block_n = 128 if rows > 128 else 64
            target = 32 if rows <= 8 else 16 if rows <= 24 else 8 if rows <= 48 else 4
            target = target if rows <= 128 else 1
            useful = min(target, triton.cdiv(topk, block_n))
            num_splits = 1 << (useful.bit_length() - 1)
        if num_splits == 1:
            partial_output = partial_max = partial_sum = output
        else:
            partial_output = torch.empty(
                (rows, num_q_heads, num_splits, head_dim), dtype=torch.float32, device=q.device
            )
            partial_max = torch.empty(
                (rows, num_q_heads, num_splits), dtype=torch.float32, device=q.device
            )
            partial_sum = torch.empty_like(partial_max)
        if preresolve and not batch_invariant and _resolves_first(rows, num_q_heads):
            resolved = torch.empty((rows, topk), dtype=torch.int32, device=q.device)
            _qsa_fp8_resolve_kernel[(rows, triton.cdiv(topk, _RESOLVE_BLOCK))](
                selected_tokens,
                block_table,
                request_indices,
                resolved,
                selected_tokens.stride(0),
                block_table.stride(0),
                resolved.stride(0),
                NUM_CACHE_PAGES=k_cache.shape[0],
                NUM_REQUESTS=block_table.shape[0],
                PAGE_TABLE_WIDTH=block_table.shape[1],
                TOKENS_PER_BLOCK=tokens_per_block,
                TOPK=topk,
                BLOCK=_RESOLVE_BLOCK,
                num_warps=4,
            )
            _qsa_fp8_resolved_splitk_kernel[(rows, num_splits)](
                q,
                k_cache,
                v_cache,
                index_page,
                resolved,
                partial_output,
                partial_max,
                partial_sum,
                output,
                softmax_scale,
                q.stride(0),
                q.stride(1),
                k_cache.stride(0),
                k_cache.stride(2),
                v_cache.stride(0),
                v_cache.stride(2),
                index_page.stride(0),
                resolved.stride(0),
                output.stride(0),
                output.stride(1),
                NUM_QUERY_HEADS=num_q_heads,
                TOKENS_PER_BLOCK=tokens_per_block,
                TOPK=topk,
                NUM_SPLITS=num_splits,
                NUM_TILES=triton.cdiv(topk, block_n),
                BLOCK_M=max(16, triton.next_power_of_2(num_q_heads)),
                BLOCK_N=block_n,
                HEAD_DIM=head_dim,
                INDEX_DIM=index_page.shape[3] - FP8_PAGE_SCALE_BYTES,
                num_warps=4,
                num_stages=4,
            )
        else:
            _qsa_fp8_splitk_kernel[(rows, num_splits)](
                q,
                k_cache,
                v_cache,
                index_page,
                block_table,
                selected_tokens,
                request_indices,
                partial_output,
                partial_max,
                partial_sum,
                output,
                softmax_scale,
                q.stride(0),
                q.stride(1),
                k_cache.stride(0),
                k_cache.stride(2),
                v_cache.stride(0),
                v_cache.stride(2),
                index_page.stride(0),
                block_table.stride(0),
                selected_tokens.stride(0),
                output.stride(0),
                output.stride(1),
                NUM_CACHE_PAGES=k_cache.shape[0],
                NUM_REQUESTS=block_table.shape[0],
                PAGE_TABLE_WIDTH=block_table.shape[1],
                NUM_QUERY_HEADS=num_q_heads,
                TOKENS_PER_BLOCK=tokens_per_block,
                TOPK=topk,
                NUM_SPLITS=num_splits,
                NUM_TILES=triton.cdiv(topk, block_n),
                BLOCK_M=max(16, triton.next_power_of_2(num_q_heads)),
                BLOCK_N=block_n,
                HEAD_DIM=head_dim,
                INDEX_DIM=index_page.shape[3] - FP8_PAGE_SCALE_BYTES,
                num_warps=4,
                num_stages=2,
            )
        if num_splits > 1:
            _qsa_fp8_merge_kernel[(rows, num_q_heads)](
                partial_output,
                partial_max,
                partial_sum,
                output,
                output.stride(0),
                output.stride(1),
                NUM_QUERY_HEADS=num_q_heads,
                NUM_SPLITS=num_splits,
                HEAD_DIM=head_dim,
                num_warps=4,
            )
        return output

    def reference(
        self,
        q: torch.Tensor,
        k_cache: torch.Tensor,
        v_cache: torch.Tensor,
        index_page: torch.Tensor,
        block_table: torch.Tensor,
        selected_tokens: torch.Tensor,
        request_indices: torch.Tensor,
        tokens_per_block: int,
        softmax_scale: float,
        *,
        batch_invariant: bool = False,
        q_fp8: bool = False,
        preresolve: bool = False,
    ) -> torch.Tensor:
        """FP32 attention over dequantized K/V, with the E4M3 query under `q_fp8` unless
        `batch_invariant`; `preresolve` does not change the result."""
        query = q.float()
        q_scales = torch.ones(q.shape[:2], dtype=torch.float32, device=q.device)
        if q_fp8 and not batch_invariant:
            q_values, q_scales = quantize_fp8_rows(q)
            query = q_values.float()
        pages, tokens, valid = _selected_keys(
            k_cache.shape[0], block_table, selected_tokens, request_indices, tokens_per_block
        )
        scales = _fp8_page_scales(index_page)
        # A selection of no key reads page 0, token 0 as a stand-in, whatever it holds, so its
        # key, value and scales are zeroed before they meet the query or the weights.
        live = valid[..., None]
        keys = torch.where(live, _gather_fp8(k_cache, pages, tokens), 0.0)
        values = _gather_fp8(v_cache, pages, tokens) * scales[pages, tokens, V_SCALE][..., None]
        values = torch.where(live, values, torch.zeros_like(values))
        k_scales = torch.where(valid, scales[pages, tokens, K_SCALE], 0.0)
        # The kernels' order: the dot of the query (or its E4M3 values) with the E4M3 keys, then
        # the query scale times the softmax scale, times the key scale.
        dots = torch.einsum("rhd,rkd->rhk", query, keys)
        logits = dots * ((q_scales * softmax_scale)[..., None] * k_scales[:, None, :])
        weights = torch.softmax(logits.masked_fill(~valid[:, None, :], float("-inf")), dim=-1)
        # A row that selects nothing returns zeros.
        weights = torch.where(valid.any(dim=-1)[:, None, None], weights, torch.zeros_like(weights))
        return torch.einsum("rhk,rkd->rhd", weights, values).to(q.dtype)

    def is_valid(
        self,
        q: torch.Tensor,
        k_cache: torch.Tensor,
        v_cache: torch.Tensor,
        index_page: torch.Tensor,
        block_table: torch.Tensor,
        selected_tokens: torch.Tensor,
        request_indices: torch.Tensor,
        tokens_per_block: int,
        softmax_scale: float,
        *,
        batch_invariant: bool = False,
        q_fp8: bool = False,
        preresolve: bool = False,
    ) -> None:
        head_dim, tpb = q.shape[-1], tokens_per_block
        tensors = (q, k_cache, v_cache, index_page, block_table, selected_tokens, request_indices)
        assert plain_bits(*tensors), (
            "the kernels read the stored bits: no negated or conjugated view"
        )
        assert q.ndim == 3 and q.dtype == torch.bfloat16 and q.stride()[1:] == (head_dim, 1), (
            "the query rows are BF16 with dense heads"
        )
        rows, heads = q.shape[:2]
        assert k_cache.ndim == 4 and v_cache.shape == k_cache.shape
        assert k_cache.dtype == v_cache.dtype == torch.float8_e4m3fn
        assert k_cache.shape[1:] == (1, tpb, head_dim)
        assert index_page.ndim == 4 and index_page.dtype == torch.uint8
        assert index_page.shape[:3] == (k_cache.shape[0], tpb, 1)
        assert index_page.stride()[1:] == (index_page.shape[3], index_page.shape[3], 1)
        assert index_page.stride(0) % 16 == 0 and index_page.data_ptr() % 16 == 0, (
            "the FP32 scale words are read at aligned addresses"
        )
        assert index_page.storage_offset() % 4 == 0, (
            "the scale plane views as FP32: the pages' storage offset is a multiple of 4"
        )
        index_dim = index_page.shape[3] - FP8_PAGE_SCALE_BYTES
        assert block_table.ndim == 2 and block_table.dtype == torch.int32
        assert block_table.stride(1) == 1
        assert selected_tokens.ndim == 2 and selected_tokens.dtype == torch.int32
        assert selected_tokens.shape[0] == rows and selected_tokens.shape[1] > 0
        assert selected_tokens.stride(1) == 1
        assert request_indices.shape == (rows,) and request_indices.is_contiguous()
        assert request_indices.dtype in (torch.int32, torch.int64)
        assert 1 <= heads <= MAX_HEADS and head_dim in HEAD_DIMS, (
            "the op is certified on 1 to 32 query heads of 64, 128 or 256 columns"
        )
        assert index_dim == INDEX_DIM and tpb in PAGE_SIZES, (
            "the index keys are 128 wide, the pages 16 to 64 tokens"
        )
        assert rows <= MAX_ROWS and selected_tokens.shape[1] <= MAX_TOPK, (
            "a step holds at most 32768 rows of at most 4096 selections"
        )
        assert k_cache.shape[0] >= 1 and block_table.shape[1] <= MAX_PAGES, (
            "the cache holds at least one page, a request at most 65536"
        )
        strides = (q.stride(0), block_table.stride(0), selected_tokens.stride(0))
        assert max(strides) <= MAX_ROW_STRIDE, "the row strides are at most 2**20 elements"
        for cache in (k_cache, v_cache):
            assert cache.stride()[2:] == (head_dim, 1), "the caches hold dense token rows"
            assert cache.stride(0) <= MAX_PAGE_STRIDE, "the page stride is below 2**31 bytes"
        assert index_page.stride(0) <= MAX_PAGE_STRIDE, "the page stride is below 2**31 bytes"
        if preresolve:
            # A resolved key is an int32 index `page * tpb + token`.
            assert k_cache.shape[0] * tpb < 2**31, "a resolved key index fits in int32"
        # The kernels multiply the softmax scale by the query scale or by the key scale before
        # the dot. A softmax scale of at most 1 keeps these products at most the query and key
        # scales, so only the logit bound below counts.
        assert 0 < softmax_scale <= 1, "the softmax scale is above 0 and at most 1"
        assert one_device(*tensors), "the kernels read every tensor on one device"
        # The selected keys and values are what the store writes: finite E4M3 values, at most
        # 448 in magnitude, with finite, nonnegative FP32 scales; the E4M3-query path normalizes
        # its folded weights by the largest V scale times a probability. The stand-in of an
        # invalid selection is not read. A logit is at most D * 448 times the largest query
        # magnitude, K scale and softmax scale (an E4M3 query is at most the BF16 query's
        # magnitude). The kernels and the reference sum the products with the E4M3 keys before
        # they apply the scales, so the dot and the logit are finite when
        # D * 448 * q_max * max(1, k_max * softmax_scale) stays below 2**127. An accumulator
        # holds at most `topk` values of at most 448 times the largest V scale.
        pages, tokens, valid = _selected_keys(
            k_cache.shape[0], block_table, selected_tokens, request_indices, tpb
        )
        # Many selections can name one physical token: each is checked once, so the gather is
        # bounded by the cache rather than by the rows times their selections.
        physical = torch.unique(pages[valid].long() * tpb + tokens[valid].long())
        live_pages, live_tokens = physical // tpb, physical % tpb
        k_max = v_max = 0.0
        if live_pages.numel():
            for cache in (k_cache, v_cache):
                assert bool(torch.isfinite(_gather_fp8(cache, live_pages, live_tokens)).all()), (
                    "every selected key and value is a finite E4M3 value"
                )
            scales = _fp8_page_scales(index_page)[live_pages, live_tokens][:, [K_SCALE, V_SCALE]]
            assert bool((torch.isfinite(scales) & (scales >= 0)).all()), (
                "every selected K and V scale is finite and nonnegative"
            )
            k_max, v_max = (float(m) for m in scales.max(dim=0).values)
        q_max = float(q.float().abs().max()) if q.numel() else 0.0
        logit_bound = q_max * head_dim * 448 * max(k_max * softmax_scale, 1.0)
        assert logit_bound < 2**127, "every logit is finite in FP32"
        assert selected_tokens.shape[1] * 448 * v_max < 2**127, (
            "every accumulator is finite in FP32"
        )


qsa_paged_sparse_gqa_fp8 = QsaPagedSparseGqaFp8()
