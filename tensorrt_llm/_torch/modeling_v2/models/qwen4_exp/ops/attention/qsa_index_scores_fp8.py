# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""QSA compressed-block index scoring over e4m3 index keys: a lossy, opt-in layout of the index
side cache in which each four-token group's anchor (the pooled key `qsa_prefill_compress` and
the decode prologues write as bf16) is stored as 128 e4m3 bytes in the first half of its slot,
and every score is a native e4m3 x e4m3 dot of that key with the e4m3-rounded query.

The plane keeps its bf16 size and layout (`[pages, tokens, 1, 128]`), so the cache manager, the
KV transfer and the rollback copies are unchanged; raw (uncompressed) keys stay bf16. Every
writer of an anchor converts the anchors it wrote (`index_anchors_to_fp8`), and every reader of
the plane's anchors scores with `qsa_index_scores_fp8`. A context worker and the generation
workers it hands requests to must both run in this layout: a transferred plane carries its
anchors as they were written.

Numerics: lossy against the bf16 keys (each anchor and the query rounded to e4m3, no scale);
exact against the fp32 reference over the rounded operands up to fp32 summation order. GB300
(dep4, MTP-3, 96 requests a rank): the index-score kernels of a step 2.19 -> 1.82 ms; a 16384-row
context step's twelve calls 14.9 ms on the bf16 query-tiled kernel, 9.5 ms on the ctx-tile kernel
here. GSM8K 95.91 / 95.98; the AgentX top-2048 block overlap with bf16 keys p50 0.976.
Decode-sized generation calls run on a flat grid of a fixed number of programs, bitwise the
request-group kernel's scores (`_qsa_index_scores_flat_kernel`).

`early` (a decode call behind an anchor convert launched with `use_pdl`): the flat kernel is
launched with PDL and, before its grid-dependency wait, builds its tile map from the positions
and issues `prefetch.global.L2::evict_last` of its first `_EARLY_PF_TILES` tiles' key lines
(page-table reads only; a prefetch can never return stale data), then waits, releases its
dependents and runs the same body: bitwise the default launch. Before the wait it reads only
the step's positions, request indices and block table, the operands the attention decode
prologue also reads before its own wait; the caller answers for that.
"""

from __future__ import annotations

import functools
import os

import torch
import triton
import triton.language as tl

from tensorrt_llm._torch.flashinfer_utils import get_env_enable_pdl
from tensorrt_llm._torch.modeling_v2.catalog._op import Cell, OpWrapper
from tensorrt_llm._torch.modeling_v2.models.qwen4_exp.archs import SERVED_ARCHS
from tensorrt_llm._torch.modeling_v2.models.qwen4_exp.ops.attention.qsa_index_scores_fp8_cute_flat import (  # noqa: E501
    _QSA_INDEX_RPR56_ENV,  # noqa: F401
)
from tensorrt_llm._torch.modeling_v2.models.qwen4_exp.ops.attention.qsa_index_scores_fp8_cute_flat import (
    qsa_index_rpr56_enabled as _qsa_index_rpr56_enabled,
)
from tensorrt_llm._torch.modules.fla.op import gdc_wait_with_memory_clobber

#: At or below this many rows a call is decode-sized; past it a context call takes the ctx-tile
#: kernel.
_DECODE_ROW_LIMIT = 256
#: Score columns a program of the request-group kernel takes a tile.
_GROUP_BLOCK_N = 128
#: The ctx-tile kernel: 32 rows x 4 heads = 128 dot columns over 64-block column tiles, 16 column
#: tiles a program, 4 warps, Triton pipeline depth 2 (GB300, 16384 rows over 350k cached tokens,
#: ms a step of 12 calls: 8 rows 27.8, 16 rows 17.9, 32 rows x 64 blocks x 8 tiles 12.4,
#: x 16 tiles 10.4, at depth 2 9.5; 8 warps, 2 warps and 32-block tiles were slower).
_CTX_TILE_ROWS = 32
_CTX_TILE_BLOCK_N = 64
_CTX_TILE_TILES = 16
_CTX_TILE_WARPS = 4
_CTX_TILE_STAGES = 2
#: The smallest contraction Triton's 8-bit `tl.dot` takes: every kernel here contracts the e4m3
#: key and query over the index head dimension.
_MIN_FP8_DOT_K = 32


@triton.jit
def _anchors_to_fp8_kernel(
    cache16,
    cache8,
    block_table,
    request_indices,
    logical_positions,
    rows,
    stride16_page: tl.constexpr,
    stride16_token: tl.constexpr,
    stride8_page: tl.constexpr,
    stride8_token: tl.constexpr,
    block_table_stride_request: tl.constexpr,
    HEAD_DIM: tl.constexpr,
    TOKENS_PER_BLOCK: tl.constexpr,
    COMPRESS_RATIO: tl.constexpr,
    BLOCK_R: tl.constexpr,
    USE_PDL: tl.constexpr,
):
    """Each anchor row's bf16 key, rounded to e4m3, into the first HEAD_DIM bytes of its slot.
    A program holds the whole key before it stores, so the overlap with its source is safe.
    USE_PDL: release the dependents first, then wait, before any load; a dependent's own wait
    covers this launch and, through it, the writer in front of it."""
    if USE_PDL:
        tl.extra.cuda.gdc_launch_dependents()
        gdc_wait_with_memory_clobber()
    row_ids = tl.program_id(0) * BLOCK_R + tl.arange(0, BLOCK_R)
    row_ok = row_ids < rows
    logical = tl.load(logical_positions + row_ids, mask=row_ok, other=0).to(tl.int64)
    anchored = row_ok & (logical >= 0) & ((logical + 1) % COMPRESS_RATIO == 0)
    requests = tl.load(request_indices + row_ids, mask=row_ok, other=0).to(tl.int64)
    pages = tl.load(
        block_table + requests * block_table_stride_request + logical // TOKENS_PER_BLOCK,
        mask=anchored,
        other=0,
    ).to(tl.int64)
    slots = logical % TOKENS_PER_BLOCK
    dims = tl.arange(0, HEAD_DIM)
    keys = tl.load(
        cache16 + pages[:, None] * stride16_page + slots[:, None] * stride16_token + dims[None, :],
        mask=anchored[:, None],
        other=0.0,
    )
    tl.store(
        cache8 + pages[:, None] * stride8_page + slots[:, None] * stride8_token + dims[None, :],
        keys.to(tl.float8e4nv),
        mask=anchored[:, None],
    )


def _fp8_view(index_cache: torch.Tensor) -> torch.Tensor:
    """The plane as e4m3 bytes: stock `[pages, tokens, 1, 2 * dim]` or compact C1 `[pages, 8, 1, dim]`."""
    return (
        index_cache
        if index_cache.dtype == torch.float8_e4m3fn
        else index_cache.view(torch.float8_e4m3fn)
    )


def _is_compact_index_cache(
    index_cache: torch.Tensor, tokens_per_block: int, compress_ratio: int
) -> bool:
    return (
        index_cache.dtype == torch.float8_e4m3fn
        and index_cache.shape[1] == tokens_per_block // compress_ratio
    )


def index_anchors_to_fp8(
    index_cache: torch.Tensor,
    block_table: torch.Tensor,
    request_indices: torch.Tensor,
    logical_positions: torch.Tensor,
    tokens_per_block: int,
    compress_ratio: int,
    use_pdl: bool = False,
) -> None:
    """Convert the anchors `logical_positions` names (rows with `(L + 1) % ratio == 0`), which
    a compression just wrote as bf16, to the fp8 layout. Call once per compression of a row.
    `use_pdl` launches with PDL; the kernel releases its dependents and then waits at its top."""
    rows = logical_positions.shape[0]
    if rows == 0:
        return
    cache8 = _fp8_view(index_cache)
    block_r = 4
    pdl_eff = bool(use_pdl and get_env_enable_pdl())
    _anchors_to_fp8_kernel[(triton.cdiv(rows, block_r),)](
        index_cache,
        cache8,
        block_table,
        request_indices,
        logical_positions,
        rows,
        index_cache.stride(0),
        index_cache.stride(1),
        cache8.stride(0),
        cache8.stride(1),
        block_table.stride(0),
        HEAD_DIM=index_cache.shape[3],
        TOKENS_PER_BLOCK=tokens_per_block,
        COMPRESS_RATIO=compress_ratio,
        BLOCK_R=block_r,
        USE_PDL=pdl_eff,
        num_warps=4,
        launch_pdl=pdl_eff,
    )


@triton.jit
def _qsa_index_scores_fp8_kernel(
    q,
    cache8,
    block_table,
    query_positions,
    request_indices,
    output,
    score_scale,
    rows,
    q_stride_row: tl.constexpr,
    q_stride_head: tl.constexpr,
    cache_stride_page: tl.constexpr,
    cache_stride_token: tl.constexpr,
    block_table_stride_request: tl.constexpr,
    output_stride_row: tl.constexpr,
    NUM_INDEX_HEADS: tl.constexpr,
    INDEX_HEAD_DIM: tl.constexpr,
    TOKENS_PER_BLOCK: tl.constexpr,
    COMPRESS_RATIO: tl.constexpr,
    MAX_COMPRESSED_BLOCKS: tl.constexpr,
    GROUP_ROWS: tl.constexpr,
    BLOCK_G: tl.constexpr,
    BLOCK_N: tl.constexpr,
    TILES_PER_PROGRAM: tl.constexpr,
    COMPACT_CACHE: tl.constexpr = False,
):
    """The request-group kernel over e4m3 keys and an e4m3 query: a run of GROUP_ROWS rows a
    program; when the run names one request one key gather feeds every row's heads, otherwise
    each row gathers its own request's keys. Scores are written at each row's visible blocks
    only."""
    BLOCK_H: tl.constexpr = BLOCK_G * NUM_INDEX_HEADS
    group = tl.program_id(0)
    slots = tl.arange(0, BLOCK_G)
    group_rows = group * GROUP_ROWS + slots
    row_ok = (slots < GROUP_ROWS) & (group_rows < rows)
    lead = tl.load(request_indices + group * GROUP_ROWS).to(tl.int64)
    requests = tl.load(request_indices + group_rows, mask=row_ok, other=0).to(tl.int64)
    requests = tl.where(row_ok, requests, lead)
    positions = tl.load(query_positions + group_rows, mask=row_ok, other=0)
    visible = tl.where(row_ok, (positions + 1) // COMPRESS_RATIO, 0)
    max_visible = tl.max(visible, axis=0)
    first_tile = tl.program_id(1) * TILES_PER_PROGRAM
    if first_tile * BLOCK_N >= max_visible:
        return
    last_tile = tl.minimum(first_tile + TILES_PER_PROGRAM, tl.cdiv(max_visible, BLOCK_N))
    shared = tl.max((requests != lead).to(tl.int32), axis=0) == 0

    dim_offsets = tl.arange(0, INDEX_HEAD_DIM)
    columns = tl.arange(0, BLOCK_H)
    column_slot = columns // NUM_INDEX_HEADS
    column_rows = group * GROUP_ROWS + column_slot
    column_ok = (column_slot < GROUP_ROWS) & (column_rows < rows)
    query_values = tl.load(
        q
        + column_rows[None, :] * q_stride_row
        + dim_offsets[:, None]
        + (columns % NUM_INDEX_HEADS)[None, :] * q_stride_head,
        mask=column_ok[None, :],
        other=0.0,
    )
    block_offsets = tl.arange(0, BLOCK_N)
    for tile in tl.range(first_tile, last_tile):
        block_columns = tile * BLOCK_N + block_offsets
        valid_blocks = (block_columns < MAX_COMPRESSED_BLOCKS) & (block_columns < max_visible)
        if COMPACT_CACHE:
            GROUPS_PER_PAGE: tl.constexpr = TOKENS_PER_BLOCK // COMPRESS_RATIO
            logical_pages = block_columns // GROUPS_PER_PAGE
            token_in_page = block_columns % GROUPS_PER_PAGE
        else:
            anchor_positions = block_columns * COMPRESS_RATIO + COMPRESS_RATIO - 1
            logical_pages = anchor_positions // TOKENS_PER_BLOCK
            token_in_page = anchor_positions % TOKENS_PER_BLOCK
        if shared:
            physical_pages = tl.load(
                block_table + lead * block_table_stride_request + logical_pages,
                mask=valid_blocks,
                other=0,
            ).to(tl.int64)
            keys = tl.load(
                cache8
                + physical_pages[:, None] * cache_stride_page
                + token_in_page[:, None] * cache_stride_token
                + dim_offsets[None, :],
                mask=valid_blocks[:, None],
                other=0.0,
                eviction_policy="evict_first",
            )
            per_head_scores = tl.dot(keys, query_values, out_dtype=tl.float32)
        else:
            per_head_scores = tl.zeros((BLOCK_N, BLOCK_H), dtype=tl.float32)
            for slot in tl.static_range(GROUP_ROWS):
                request = tl.sum(tl.where(slots == slot, requests, 0), axis=0)
                # This row's own visible blocks: a shorter request's table ends before the run's
                # longest row (its later entries name no page of it). The columns past it are
                # not stored for this row, so its scores are unchanged.
                row_blocks = valid_blocks & (
                    block_columns < tl.sum(tl.where(slots == slot, visible, 0), axis=0)
                )
                physical_pages = tl.load(
                    block_table + request * block_table_stride_request + logical_pages,
                    mask=row_blocks,
                    other=0,
                ).to(tl.int64)
                keys = tl.load(
                    cache8
                    + physical_pages[:, None] * cache_stride_page
                    + token_in_page[:, None] * cache_stride_token
                    + dim_offsets[None, :],
                    mask=row_blocks[:, None],
                    other=0.0,
                )
                per_head_scores = tl.where(
                    (column_slot == slot)[None, :],
                    tl.dot(keys, query_values, out_dtype=tl.float32),
                    per_head_scores,
                )
        pairs = tl.sum(
            tl.reshape(
                tl.maximum(per_head_scores, 0.0), (BLOCK_N, BLOCK_G, NUM_INDEX_HEADS // 2, 2)
            ),
            axis=3,
        )
        scores = tl.sum(pairs, axis=2)
        tl.store(
            output + group_rows[None, :] * output_stride_row + block_columns[:, None],
            scores * score_scale,
            mask=(block_columns[:, None] < visible[None, :]) & row_ok[None, :],
        )


def _qsa_index_scores_fp8(
    q: torch.Tensor,
    index_cache: torch.Tensor,
    block_table: torch.Tensor,
    query_positions: torch.Tensor,
    request_indices: torch.Tensor,
    tokens_per_block: int,
    compress_ratio: int,
    only_visible_blocks: bool,
    context_rows: bool,
    rows_per_request: int,
) -> torch.Tensor:
    """One launch of the fp8 kernel: request groups of `rows_per_request` rows (4 rows of one
    request for a context call), one key gather a group where its rows name one request."""
    _check_operands(q, index_cache, block_table)
    rows, num_index_heads, index_head_dim = q.shape
    max_compressed_blocks = block_table.shape[1] * tokens_per_block // compress_ratio
    if only_visible_blocks:
        output = torch.empty((rows, max_compressed_blocks), dtype=torch.float32, device=q.device)
    else:
        output = torch.full(
            (rows, max_compressed_blocks), float("-inf"), dtype=torch.float32, device=q.device
        )
    if rows == 0:
        return output
    q8 = q.to(torch.float8_e4m3fn).contiguous()
    cache8 = _fp8_view(index_cache)
    # A context call's consecutive rows are one request's: 4 share a key gather (16 rows of
    # per-row fallback dots exceed the tensor memory a program has).
    group_rows = rows_per_request if rows_per_request > 1 else 4 if context_rows else 1
    if group_rows > 8:
        raise ValueError("fp8 index scoring serves up to 8 rows a request")
    groups = triton.cdiv(rows, group_rows)
    tiles = 1 if groups <= 1 else 2 if groups <= 4 else 4
    grid = (groups, triton.cdiv(max_compressed_blocks, _GROUP_BLOCK_N * tiles))
    _qsa_index_scores_fp8_kernel[grid](
        q8,
        cache8,
        block_table,
        query_positions,
        request_indices,
        output,
        index_head_dim**-0.5,
        rows,
        q8.stride(0),
        q8.stride(1),
        cache8.stride(0),
        cache8.stride(1),
        block_table.stride(0),
        output.stride(0),
        NUM_INDEX_HEADS=num_index_heads,
        INDEX_HEAD_DIM=index_head_dim,
        TOKENS_PER_BLOCK=tokens_per_block,
        COMPRESS_RATIO=compress_ratio,
        MAX_COMPRESSED_BLOCKS=max_compressed_blocks,
        GROUP_ROWS=group_rows,
        BLOCK_G=max(triton.next_power_of_2(group_rows), 16 // num_index_heads, 1),
        BLOCK_N=_GROUP_BLOCK_N,
        TILES_PER_PROGRAM=tiles,
        COMPACT_CACHE=_is_compact_index_cache(index_cache, tokens_per_block, compress_ratio),
        num_warps=4,
    )
    return output


@triton.jit(do_not_specialize=["rows"])
def _qsa_index_scores_fp8_ctx_tile_kernel(
    q,
    cache8,
    block_table,
    query_positions,
    request_indices,
    output,
    score_scale,
    rows,
    q_stride_row: tl.constexpr,
    q_stride_head: tl.constexpr,
    cache_stride_page: tl.constexpr,
    cache_stride_token: tl.constexpr,
    block_table_stride_request: tl.constexpr,
    output_stride_row: tl.constexpr,
    NUM_INDEX_HEADS: tl.constexpr,
    INDEX_HEAD_DIM: tl.constexpr,
    TOKENS_PER_BLOCK: tl.constexpr,
    COMPRESS_RATIO: tl.constexpr,
    MAX_COMPRESSED_BLOCKS: tl.constexpr,
    TILE_ROWS: tl.constexpr,
    BLOCK_N: tl.constexpr,
    TILES_PER_PROGRAM: tl.constexpr,
    COMPACT_CACHE: tl.constexpr = False,
):
    """Context rows over e4m3 keys and an e4m3 query. Program (t, c) takes row tile t (rows
    `t * TILE_ROWS ..`, up to TILE_ROWS consecutive rows) and the column tiles
    `c * TILES_PER_PROGRAM ..`. The rows of one request share each key gather; a tile that
    crosses a request boundary scores its requests one after the other. Each score is `_qsa_index_scores_fp8_kernel`'s:
    the per-head fp8 dot, ReLU, the pairwise head sum, the scale, written at each row's visible
    blocks only."""
    BLOCK_H: tl.constexpr = TILE_ROWS * NUM_INDEX_HEADS
    slots = tl.arange(0, TILE_ROWS)
    first_row = tl.program_id(0) * TILE_ROWS
    count = rows - first_row
    tile_rows = first_row + slots
    row_ok = slots < count
    requests = tl.load(request_indices + tile_rows, mask=row_ok, other=-1).to(tl.int64)
    positions = tl.load(query_positions + tile_rows, mask=row_ok, other=0)
    visible = tl.where(
        row_ok, tl.minimum((positions + 1) // COMPRESS_RATIO, MAX_COMPRESSED_BLOCKS), 0
    )
    first_tile = tl.program_id(1) * TILES_PER_PROGRAM
    if first_tile * BLOCK_N >= tl.max(visible, axis=0):
        return

    dim_offsets = tl.arange(0, INDEX_HEAD_DIM)
    # Dot column c is head c % heads of the tile's row c // heads.
    columns = tl.arange(0, BLOCK_H)
    column_slot = columns // NUM_INDEX_HEADS
    query_values = tl.load(
        q
        + (first_row + column_slot)[None, :] * q_stride_row
        + dim_offsets[:, None]
        + (columns % NUM_INDEX_HEADS)[None, :] * q_stride_head,
        mask=(column_slot < count)[None, :],
        other=0.0,
    )
    # A row leads a group when it is the tile's first or names another request than the row
    # before it; a list tile has one group.
    previous = tl.load(request_indices + tile_rows - 1, mask=row_ok & (tile_rows > 0), other=-1).to(
        tl.int64
    )
    leaders = row_ok & ((slots == 0) | (requests != previous))
    pending = row_ok
    block_offsets = tl.arange(0, BLOCK_N)
    for _ in tl.range(0, tl.sum(leaders.to(tl.int32), axis=0)):
        leader = tl.min(tl.where(pending, slots, TILE_ROWS), axis=0)
        request = tl.max(tl.where(slots == leader, requests, 0), axis=0)
        group = pending & (requests == request)
        pending = pending & (requests != request)
        group_visible = tl.max(tl.where(group, visible, 0), axis=0)
        last_tile = tl.minimum(first_tile + TILES_PER_PROGRAM, tl.cdiv(group_visible, BLOCK_N))
        for tile in tl.range(first_tile, last_tile):
            block_columns = tile * BLOCK_N + block_offsets
            valid_blocks = block_columns < group_visible
            if COMPACT_CACHE:
                GROUPS_PER_PAGE: tl.constexpr = TOKENS_PER_BLOCK // COMPRESS_RATIO
                logical_pages = block_columns // GROUPS_PER_PAGE
                token_in_page = block_columns % GROUPS_PER_PAGE
            else:
                anchor_positions = block_columns * COMPRESS_RATIO + COMPRESS_RATIO - 1
                logical_pages = anchor_positions // TOKENS_PER_BLOCK
                token_in_page = anchor_positions % TOKENS_PER_BLOCK
            physical_pages = tl.load(
                block_table + request * block_table_stride_request + logical_pages,
                mask=valid_blocks,
                other=0,
            ).to(tl.int64)
            key_ptrs = (
                cache8
                + physical_pages[:, None] * cache_stride_page
                + token_in_page[:, None] * cache_stride_token
                + dim_offsets[None, :]
            )
            keys = tl.load(
                key_ptrs, mask=valid_blocks[:, None], other=0.0, eviction_policy="evict_first"
            )
            per_head_scores = tl.dot(keys, query_values, out_dtype=tl.float32)
            # The fp8 kernel's head sum: (h0 + h1) + (h2 + h3), pairs, then the pairs.
            pairs = tl.sum(
                tl.reshape(
                    tl.maximum(per_head_scores, 0.0),
                    (BLOCK_N, TILE_ROWS, NUM_INDEX_HEADS // 2, 2),
                ),
                axis=3,
            )
            scores = tl.sum(pairs, axis=2)
            tl.store(
                output + tile_rows[None, :] * output_stride_row + block_columns[:, None],
                scores * score_scale,
                mask=group[None, :] & (block_columns[:, None] < visible[None, :]),
            )


def _qsa_index_scores_fp8_ctx_tile(
    q: torch.Tensor,
    index_cache: torch.Tensor,
    block_table: torch.Tensor,
    query_positions: torch.Tensor,
    request_indices: torch.Tensor,
    tokens_per_block: int,
    compress_ratio: int,
) -> torch.Tensor:
    """A prefill-sized context call's scores (visible blocks only): the q cast and one launch of
    the ctx-tile kernel."""
    rows, num_index_heads, index_head_dim = q.shape
    max_compressed_blocks = block_table.shape[1] * tokens_per_block // compress_ratio
    output = torch.empty((rows, max_compressed_blocks), dtype=torch.float32, device=q.device)
    q8 = q.to(torch.float8_e4m3fn).contiguous()
    cache8 = _fp8_view(index_cache)
    grid = (
        triton.cdiv(rows, _CTX_TILE_ROWS),
        triton.cdiv(max_compressed_blocks, _CTX_TILE_BLOCK_N * _CTX_TILE_TILES),
    )
    _qsa_index_scores_fp8_ctx_tile_kernel[grid](
        q8,
        cache8,
        block_table,
        query_positions,
        request_indices,
        output,
        index_head_dim**-0.5,
        rows,
        q8.stride(0),
        q8.stride(1),
        cache8.stride(0),
        cache8.stride(1),
        block_table.stride(0),
        output.stride(0),
        NUM_INDEX_HEADS=num_index_heads,
        INDEX_HEAD_DIM=index_head_dim,
        TOKENS_PER_BLOCK=tokens_per_block,
        COMPRESS_RATIO=compress_ratio,
        MAX_COMPRESSED_BLOCKS=max_compressed_blocks,
        TILE_ROWS=_CTX_TILE_ROWS,
        BLOCK_N=_CTX_TILE_BLOCK_N,
        TILES_PER_PROGRAM=_CTX_TILE_TILES,
        COMPACT_CACHE=_is_compact_index_cache(index_cache, tokens_per_block, compress_ratio),
        num_warps=_CTX_TILE_WARPS,
        num_stages=_CTX_TILE_STAGES,
    )
    return output


#: The flat grid (`_qsa_index_scores_flat_kernel`): bitwise the request-group kernel's scores for a
#: decode-sized call (the same 128-block tiles, dot shapes and warps), on a fixed grid of
#: `_FLAT_PROGRAMS_PER_SM` programs an SM that split the concatenated tiles of every run evenly,
#: instead of one program a (run, column range of the whole table) of which the far ones only
#: exit; the query is rounded to e4m3 in the kernel. GB300, one layer: 8 / 16 / 32 / 48 requests
#: 32.6 / 40.2 / 53.5 / 73.2 us on spread contexts with 608 programs (1216: 34.3 / 42.3 / 56.2 /
#: 76.2). Warps are the group kernel's (another count adds the dot in another order).
_FLAT_PROGRAMS_PER_SM = 4
_FLAT_HEADS = 4
_FLAT_MAX_GROUP_ROWS = 4
#: Opt-in max rows/request when `TRTLLM_QWEN4_EXP_QSA_INDEX_RPR56=1` (default OFF = 0).
_FLAT_MAX_GROUP_ROWS_RPR56 = 6

#: Opt-in fast SM103 flat-grid FP8 index scorer for low-batch decode (b=1..16, rpr in {1, 4};
#: default OFF = 0): 128B-aligned anchor loads, page-coalesced block-table lookup, balanced
#: partition over BN=256 (8 warps, 1 stage), SINGLE_GROUP zero-cumsum path with pre-wait page-table
#: reuse, and automatic PDL overlap on both trunk (rpr=4) and draft (rpr=1). Bitwise identical
#: (`max_diff == 0.0`) to `_qsa_index_scores_flat_kernel`.
QSA_INDEX_FAST_ENV = "TRTLLM_QWEN4_EXP_QSA_INDEX_FAST"
_FAST_FLAT_MAX_RUNS = 16
_FAST_FLAT_BLOCK_N = 256
_FAST_FLAT_WARPS = 8
_FAST_FLAT_STAGES = 1


def qsa_index_fast_enabled() -> bool:
    """Return True when opt-in `TRTLLM_QWEN4_EXP_QSA_INDEX_FAST=1` is enabled (default OFF = 0)."""
    return os.environ.get(QSA_INDEX_FAST_ENV, "0").strip().lower() in (
        "1",
        "true",
        "yes",
        "on",
    )


#: Opt-in CuTe flat-grid FP8 index scorer for rpr=4 (default off; set =1 to enable).
_INDEX_CUTE_FLAT = os.environ.get("TRTLLM_QWEN4_EXP_INDEX_CUTE_FLAT", "0").strip().lower() in (
    "1",
    "true",
    "yes",
    "on",
)
#: Opt-in shared-group rpr=4 scoring in flat Triton kernel (default off; set =1 to enable).
_INDEX_SHARED_RPR4 = os.environ.get("TRTLLM_QWEN4_EXP_INDEX_SHARED_RPR4", "0") != "0"
_WIDE384_FLAT = os.environ.get("TRTLLM_QWEN4_EXP_DP_WIDE384", "1").strip().lower() not in (
    "0",
    "false",
    "no",
    "off",
)
_FLAT_MAX_ROWS = 512 if _WIDE384_FLAT else 256
_FLAT_MAX_RUNS = 128 if _WIDE384_FLAT else 64
_FLAT_WARPS = 4
#: `early`: the tiles a program prefetches into L2 before its grid-dependency wait.
_EARLY_PF_TILES = 2
#: Opt-in (`TRTLLM_QWEN4_EXP_INDEX_EARLY_PF_ROWS=<n>`, read at import; unset or 0: never): an
#: `early` flat-grid call of more than n rows keeps its early launch and pre-wait tile map but
#: issues no L2 prefetch (`_EARLY_PF_TILES` -> 0). The prefetch is a hint, so the scores are the
#: same bits either way. GB300 op benchmark (15 calls a step, contexts 4.8k-221k tokens):
#: 160 / 192 / 208 / 224 rows, index scores 642 -> 504 / 751 -> 587 / 793 -> 628 / 859 -> 665 us a
#: step; at 96-128 rows the prefetch pays (+11..+12 us without it), so the cutoff is a row count.
EARLY_PF_ROWS_ENV = "TRTLLM_QWEN4_EXP_INDEX_EARLY_PF_ROWS"


def _early_pf_rows() -> int:
    """`EARLY_PF_ROWS_ENV`: the row count past which an early flat-grid call prefetches nothing
    (0 = never). A value that is not a non-negative integer raises."""
    raw = os.environ.get(EARLY_PF_ROWS_ENV, "").strip()
    if not raw:
        return 0
    try:
        value = int(raw)
    except ValueError:
        value = -1
    if value < 0:
        raise ValueError(f"{EARLY_PF_ROWS_ENV}={raw!r}: expected a non-negative row count")
    return value


_EARLY_PF_ROWS = _early_pf_rows()


@functools.lru_cache(maxsize=None)
def _sm_count(device_index: int) -> int:
    return torch.cuda.get_device_properties(device_index).multi_processor_count


@triton.jit
def _l2_prefetch(ptrs):
    """`prefetch.global.L2::evict_last` of each address (a hint, no value); returns zeros."""
    return tl.inline_asm_elementwise(
        "prefetch.global.L2::evict_last [$1];\n\tmov.u32 $0, 0;",
        "=r,l",
        [ptrs.to(tl.int64)],
        dtype=tl.int32,
        is_pure=False,
        pack=1,
    )


@triton.jit(
    do_not_specialize=[
        "rows",
        "max_blocks",
        "q_stride_row",
        "q_stride_head",
        "cache_stride_page16",
        "cache_stride_token16",
        "block_table_stride_request",
        "output_stride_row4",
    ],
    do_not_specialize_on_alignment=["block_table", "query_positions", "request_indices"],
)
def _qsa_index_scores_flat_kernel(
    q,
    cache8,
    block_table,
    query_positions,
    request_indices,
    output,
    sink,
    score_scale,
    rows,
    max_blocks,
    q_stride_row,
    q_stride_head,
    cache_stride_page16,
    cache_stride_token16,
    block_table_stride_request,
    output_stride_row4,
    NUM_INDEX_HEADS: tl.constexpr,
    INDEX_HEAD_DIM: tl.constexpr,
    TOKENS_PER_BLOCK: tl.constexpr,
    COMPRESS_RATIO: tl.constexpr,
    GROUP_ROWS: tl.constexpr,
    BLOCK_G: tl.constexpr,
    BLOCK_N: tl.constexpr,
    MAX_GROUPS: tl.constexpr,
    PROGRAMS: tl.constexpr,
    ROW_BY_ROW: tl.constexpr,
    EARLY: tl.constexpr,
    PF_TILES: tl.constexpr,
    COMPACT_CACHE: tl.constexpr = False,
):
    """e4m3 keys (the first INDEX_HEAD_DIM bytes of each anchor slot) x the bf16 query rounded
    to e4m3 here. Program `pid` takes tiles [pid * chunk, (pid + 1) * chunk) of the runs' tiles
    laid end to end; a run is GROUP_ROWS consecutive rows. Scores are written at each row's
    visible blocks only. EARLY (a PDL launch): the tile map and the L2 prefetch of the first
    PF_TILES tiles' key lines come before the grid-dependency wait (`sink` is never written: the
    prefetch's dummy result is stored under a false mask)."""
    BLOCK_H: tl.constexpr = BLOCK_G * NUM_INDEX_HEADS
    pid = tl.program_id(0)
    # Every run's visible bound (the largest of its rows') and tile count, then this program's
    # share of the concatenated tiles.
    g = tl.arange(0, MAX_GROUPS)
    slots = tl.arange(0, BLOCK_G)
    all_rows = g[:, None] * GROUP_ROWS + slots[None, :]
    all_ok = (slots[None, :] < GROUP_ROWS) & (all_rows < rows)
    all_pos = tl.load(query_positions + all_rows, mask=all_ok, other=-1)
    all_vis = tl.where(
        all_ok,
        tl.maximum(tl.minimum((all_pos + 1) // COMPRESS_RATIO, max_blocks), 0).to(tl.int32),
        0,
    )
    g_tiles = (tl.max(all_vis, axis=1) + (BLOCK_N - 1)) // BLOCK_N
    cum = tl.cumsum(g_tiles, axis=0)
    total = tl.sum(g_tiles, axis=0)
    chunk = tl.maximum((total + (PROGRAMS - 1)) // PROGRAMS, 1)
    start = pid * chunk
    if start >= total:
        if EARLY:
            gdc_wait_with_memory_clobber()
            tl.extra.cuda.gdc_launch_dependents()
        return
    end = tl.minimum(start + chunk, total)
    # The runs holding tiles `start` and `end - 1`: the first whose prefix sum exceeds each.
    g_first = tl.sum((cum <= start).to(tl.int32), axis=0)
    g_last = tl.sum((cum <= end - 1).to(tl.int32), axis=0)

    dim_offsets = tl.arange(0, INDEX_HEAD_DIM)
    # Dot column c is head c % heads of the run's row c // heads.
    columns = tl.arange(0, BLOCK_H)
    column_slot = columns // NUM_INDEX_HEADS
    block_offsets = tl.arange(0, BLOCK_N)
    if EARLY:
        # Before the wait: the program's first PF_TILES tiles (they may run into the next run),
        # one L2 line a block; only step inputs are read.
        acc = tl.zeros([BLOCK_N], dtype=tl.int32)
        for k in tl.static_range(PF_TILES):
            gt = start + k
            if gt < end:
                gk = tl.sum((cum <= gt).to(tl.int32), axis=0)
                mine = g == gk
                before = tl.sum(tl.where(mine, cum - g_tiles, 0), axis=0)
                mv = tl.max(tl.where(mine[:, None], all_vis, 0))
                req = tl.load(request_indices + gk * GROUP_ROWS).to(tl.int64)
                bc = (gt - before) * BLOCK_N + block_offsets
                vb = bc < mv
                if COMPACT_CACHE:
                    GROUPS_PER_PAGE: tl.constexpr = TOKENS_PER_BLOCK // COMPRESS_RATIO
                    lp_pf = bc // GROUPS_PER_PAGE
                    tok_pf = (bc % GROUPS_PER_PAGE).to(tl.int64)
                else:
                    ap = bc * COMPRESS_RATIO + COMPRESS_RATIO - 1
                    lp_pf = ap // TOKENS_PER_BLOCK
                    tok_pf = (ap % TOKENS_PER_BLOCK).to(tl.int64)
                pp = tl.load(
                    block_table + req * block_table_stride_request + lp_pf,
                    mask=vb,
                    other=0,
                ).to(tl.int64)
                kp = cache8 + (pp * cache_stride_page16 + tok_pf * cache_stride_token16) * 16
                acc += tl.where(vb, _l2_prefetch(kp), 0)
        tl.store(sink + pid, tl.sum(acc, axis=0), mask=pid < 0)
        gdc_wait_with_memory_clobber()
        tl.extra.cuda.gdc_launch_dependents()
    for grp in tl.range(g_first, g_last + 1):
        mine = g == grp
        before = tl.sum(tl.where(mine, cum - g_tiles, 0), axis=0)
        ntiles = tl.sum(tl.where(mine, g_tiles, 0), axis=0)
        first_tile = tl.maximum(start - before, 0)
        last_tile = tl.minimum(end - before, ntiles)
        group_rows = grp * GROUP_ROWS + slots
        row_ok = (slots < GROUP_ROWS) & (group_rows < rows)
        lead = tl.load(request_indices + grp * GROUP_ROWS).to(tl.int64)
        positions = tl.load(query_positions + group_rows, mask=row_ok, other=0)
        # int32, bounded by the table: every per-block compare below stays 32-bit.
        visible = tl.where(
            row_ok,
            tl.maximum(tl.minimum((positions + 1) // COMPRESS_RATIO, max_blocks), 0).to(tl.int32),
            0,
        )
        max_visible = tl.max(visible, axis=0)
        column_rows = grp * GROUP_ROWS + column_slot
        column_ok = (column_slot < GROUP_ROWS) & (column_rows < rows)
        query_values = tl.load(
            q
            + column_rows[None, :] * q_stride_row
            + dim_offsets[:, None]
            + (columns % NUM_INDEX_HEADS)[None, :] * q_stride_head,
            mask=column_ok[None, :],
            other=0.0,
        ).to(tl.float8e4nv)
        if ROW_BY_ROW:
            # A run whose rows name one request (a verify step's) takes one pass: one key gather
            # feeds every row's heads. A run whose rows name different requests takes one pass
            # a row, gathering that row's own request and storing that row only: the fp8 group
            # kernel's row-by-row branch (the same dot of the same operands for the row's
            # columns), kept out of the tile loop so that the one-request pass is the only body.
            requests = tl.load(request_indices + group_rows, mask=row_ok, other=0).to(tl.int64)
            requests = tl.where(row_ok, requests, lead)
            shared = tl.max((requests != lead).to(tl.int32), axis=0) == 0
            passes = tl.where(shared, 1, GROUP_ROWS)
        else:
            passes = 1
        for sub in tl.range(0, passes):
            if ROW_BY_ROW:
                request = tl.sum(tl.where(slots == sub, requests, 0), axis=0)
                store_ok = row_ok & (shared | (slots == sub))
                # A row-by-row pass reads only its row's visible blocks: a shorter request's
                # table ends before the run's longest row. The pass stores that row only.
                bound = tl.where(
                    shared, max_visible, tl.sum(tl.where(slots == sub, visible, 0), axis=0)
                )
            else:
                request = lead
                store_ok = row_ok
                bound = max_visible
            for tile in tl.range(first_tile, last_tile):
                block_columns = tile * BLOCK_N + block_offsets
                valid_blocks = block_columns < bound
                if COMPACT_CACHE:
                    GROUPS_PER_PAGE: tl.constexpr = TOKENS_PER_BLOCK // COMPRESS_RATIO
                    logical_pages = block_columns // GROUPS_PER_PAGE
                    token_in_page = (block_columns % GROUPS_PER_PAGE).to(tl.int64)
                else:
                    anchor_positions = block_columns * COMPRESS_RATIO + COMPRESS_RATIO - 1
                    logical_pages = anchor_positions // TOKENS_PER_BLOCK
                    token_in_page = (anchor_positions % TOKENS_PER_BLOCK).to(tl.int64)
                physical_pages = tl.load(
                    block_table + request * block_table_stride_request + logical_pages,
                    mask=valid_blocks,
                    other=0,
                ).to(tl.int64)
                keys = tl.load(
                    cache8
                    + (
                        physical_pages[:, None] * cache_stride_page16
                        + token_in_page[:, None] * cache_stride_token16
                    )
                    * 16
                    + dim_offsets[None, :],
                    mask=valid_blocks[:, None],
                    other=0.0,
                    eviction_policy="evict_first",
                )
                per_head_scores = tl.dot(keys, query_values, out_dtype=tl.float32)
                # The row-wise kernel's head sum is (h0 + h1) + (h2 + h3): pairs, then the pairs.
                pairs = tl.sum(
                    tl.reshape(
                        tl.maximum(per_head_scores, 0.0),
                        (BLOCK_N, BLOCK_G, NUM_INDEX_HEADS // 2, 2),
                    ),
                    axis=3,
                )
                scores = tl.sum(pairs, axis=2)
                tl.store(
                    output
                    + group_rows[None, :] * (output_stride_row4 * 4)
                    + block_columns[:, None],
                    scores * score_scale,
                    mask=(block_columns[:, None] < visible[None, :]) & store_ok[None, :],
                )


@triton.jit(
    do_not_specialize=[
        "rows",
        "max_blocks",
        "q_stride_row",
        "q_stride_head",
        "cache_stride_page128",
        "cache_stride_token128",
        "block_table_stride_request",
        "output_stride_row4",
    ],
    do_not_specialize_on_alignment=["block_table", "query_positions", "request_indices"],
)
def _qsa_index_scores_flat_fast_kernel(
    q,
    cache8,
    block_table,
    query_positions,
    request_indices,
    output,
    sink,
    score_scale,
    rows,
    max_blocks,
    q_stride_row,
    q_stride_head,
    cache_stride_page128,
    cache_stride_token128,
    block_table_stride_request,
    output_stride_row4,
    NUM_INDEX_HEADS: tl.constexpr,
    INDEX_HEAD_DIM: tl.constexpr,
    TOKENS_PER_BLOCK: tl.constexpr,
    COMPRESS_RATIO: tl.constexpr,
    GROUP_ROWS: tl.constexpr,
    BLOCK_G: tl.constexpr,
    BLOCK_N: tl.constexpr,
    MAX_GROUPS: tl.constexpr,
    PROGRAMS: tl.constexpr,
    EARLY: tl.constexpr,
    PF_TILES: tl.constexpr,
    SINGLE_GROUP: tl.constexpr = False,
    CHECK_SHARED: tl.constexpr = True,
    COMPACT_CACHE: tl.constexpr = False,
):
    """Low-batch SM103 fast flat-grid FP8 index scorer (behind `TRTLLM_QWEN4_EXP_QSA_INDEX_FAST=1`):
    bitwise identical (`max_diff == 0.0`) to `_qsa_index_scores_flat_kernel`, with 128B-aligned
    anchor loads, page-coalesced block-table loads (8x fewer lookups), balanced work partitioning
    (no wave tail), a zero-cumsum `SINGLE_GROUP` path with pre-wait page-table reuse for `b = 1`,
    and safe `ROW_BY_ROW` handling if a group mixes requests."""
    BLOCK_H: tl.constexpr = BLOCK_G * NUM_INDEX_HEADS
    GROUPS_PER_PAGE: tl.constexpr = TOKENS_PER_BLOCK // COMPRESS_RATIO
    PAGES_PER_TILE: tl.constexpr = BLOCK_N // GROUPS_PER_PAGE
    pid = tl.program_id(0)

    dim_offsets = tl.arange(0, INDEX_HEAD_DIM)
    columns = tl.arange(0, BLOCK_H)
    column_slot = columns // NUM_INDEX_HEADS
    pg_offs = tl.arange(0, PAGES_PER_TILE)
    in_pg = tl.arange(0, GROUPS_PER_PAGE)
    tok_in_pg = (in_pg if COMPACT_CACHE else (in_pg * COMPRESS_RATIO + COMPRESS_RATIO - 1)).to(
        tl.int64
    )
    block_offsets = tl.arange(0, BLOCK_N)
    slots = tl.arange(0, BLOCK_G)
    tk_vec = tl.reshape(
        tl.broadcast_to(tok_in_pg[None, :], (PAGES_PER_TILE, GROUPS_PER_PAGE)), (BLOCK_N,)
    )

    if SINGLE_GROUP:
        row_ok = (slots < GROUP_ROWS) & (slots < rows)
        positions = tl.load(query_positions + slots, mask=row_ok, other=-1)
        visible = tl.where(
            row_ok,
            tl.maximum(tl.minimum((positions + 1) // COMPRESS_RATIO, max_blocks), 0).to(tl.int32),
            0,
        )
        max_visible = tl.max(visible, axis=0)
        total = (max_visible + (BLOCK_N - 1)) // BLOCK_N
        base_t = total // PROGRAMS
        rem_t = total % PROGRAMS
        start = pid * base_t + tl.minimum(pid, rem_t)
        cnt = base_t + tl.where(pid < rem_t, 1, 0)
        if cnt == 0:
            if EARLY:
                gdc_wait_with_memory_clobber()
                tl.extra.cuda.gdc_launch_dependents()
            return
        end = start + cnt
        lead = tl.load(request_indices).to(tl.int64)
        lp0 = start * PAGES_PER_TILE + pg_offs
        vp0 = lp0 * GROUPS_PER_PAGE < max_visible
        pp0_u = tl.load(
            block_table + lead * block_table_stride_request + lp0, mask=vp0, other=0
        ).to(tl.int64)
        pp0 = tl.reshape(
            tl.broadcast_to(pp0_u[:, None], (PAGES_PER_TILE, GROUPS_PER_PAGE)), (BLOCK_N,)
        )
        if EARLY and PF_TILES > 0:
            bc0 = start * BLOCK_N + block_offsets
            vb0 = bc0 < max_visible
            kp0 = cache8 + (pp0 * cache_stride_page128 + tk_vec * cache_stride_token128) * 128
            acc = tl.where(vb0, _l2_prefetch(kp0), 0)
            for k in tl.static_range(1, PF_TILES):
                tk_idx = start + k
                if tk_idx < end:
                    lp_k = tk_idx * PAGES_PER_TILE + pg_offs
                    vp_k = lp_k * GROUPS_PER_PAGE < max_visible
                    pp_ku = tl.load(
                        block_table + lead * block_table_stride_request + lp_k,
                        mask=vp_k,
                        other=0,
                    ).to(tl.int64)
                    pp_k = tl.reshape(
                        tl.broadcast_to(pp_ku[:, None], (PAGES_PER_TILE, GROUPS_PER_PAGE)),
                        (BLOCK_N,),
                    )
                    bc_k = tk_idx * BLOCK_N + block_offsets
                    vb_k = bc_k < max_visible
                    kp_k = (
                        cache8
                        + (pp_k * cache_stride_page128 + tk_vec * cache_stride_token128) * 128
                    )
                    acc += tl.where(vb_k, _l2_prefetch(kp_k), 0)
            tl.store(sink + pid, tl.sum(acc, axis=0), mask=pid < 0)
            gdc_wait_with_memory_clobber()
            tl.extra.cuda.gdc_launch_dependents()
        elif EARLY:
            gdc_wait_with_memory_clobber()
            tl.extra.cuda.gdc_launch_dependents()

        column_ok = (column_slot < GROUP_ROWS) & (column_slot < rows)
        query_values = tl.load(
            q
            + column_slot[None, :] * q_stride_row
            + dim_offsets[:, None]
            + (columns % NUM_INDEX_HEADS)[None, :] * q_stride_head,
            mask=column_ok[None, :],
            other=0.0,
        ).to(tl.float8e4nv)

        if CHECK_SHARED and GROUP_ROWS > 1:
            requests = tl.load(request_indices + slots, mask=row_ok, other=0).to(tl.int64)
            requests = tl.where(row_ok, requests, lead)
            shared = tl.max((requests != lead).to(tl.int32), axis=0) == 0
            passes = tl.where(shared, 1, GROUP_ROWS)
        else:
            shared = True
            passes = 1

        for sub in tl.range(0, passes):
            if CHECK_SHARED and GROUP_ROWS > 1:
                request = tl.sum(tl.where(slots == sub, requests, 0), axis=0)
                store_ok = row_ok & (shared | (slots == sub))
                bound = tl.where(
                    shared, max_visible, tl.sum(tl.where(slots == sub, visible, 0), axis=0)
                )
            else:
                request = lead
                store_ok = row_ok
                bound = max_visible
            for tile in tl.range(start, end):
                block_columns = tile * BLOCK_N + block_offsets
                valid_blocks = block_columns < bound
                if tile == start and shared:
                    pp = pp0
                else:
                    lp_u = tile * PAGES_PER_TILE + pg_offs
                    vp = lp_u * GROUPS_PER_PAGE < bound
                    pp_u = tl.load(
                        block_table + request * block_table_stride_request + lp_u,
                        mask=vp,
                        other=0,
                    ).to(tl.int64)
                    pp = tl.reshape(
                        tl.broadcast_to(pp_u[:, None], (PAGES_PER_TILE, GROUPS_PER_PAGE)),
                        (BLOCK_N,),
                    )
                keys = tl.load(
                    cache8
                    + (pp[:, None] * cache_stride_page128 + tk_vec[:, None] * cache_stride_token128)
                    * 128
                    + dim_offsets[None, :],
                    mask=valid_blocks[:, None],
                    other=0.0,
                    eviction_policy="evict_first",
                )
                per_head_scores = tl.dot(keys, query_values, out_dtype=tl.float32)
                pairs = tl.sum(
                    tl.reshape(
                        tl.maximum(per_head_scores, 0.0),
                        (BLOCK_N, BLOCK_G, NUM_INDEX_HEADS // 2, 2),
                    ),
                    axis=3,
                )
                scores = tl.sum(pairs, axis=2)
                tl.store(
                    output + slots[None, :] * (output_stride_row4 * 4) + block_columns[:, None],
                    scores * score_scale,
                    mask=(block_columns[:, None] < visible[None, :]) & store_ok[None, :],
                )
        return

    g = tl.arange(0, MAX_GROUPS)
    all_rows = g[:, None] * GROUP_ROWS + slots[None, :]
    all_ok = (slots[None, :] < GROUP_ROWS) & (all_rows < rows)
    all_pos = tl.load(query_positions + all_rows, mask=all_ok, other=-1)
    all_vis = tl.where(
        all_ok,
        tl.maximum(tl.minimum((all_pos + 1) // COMPRESS_RATIO, max_blocks), 0).to(tl.int32),
        0,
    )
    g_tiles = (tl.max(all_vis, axis=1) + (BLOCK_N - 1)) // BLOCK_N
    cum = tl.cumsum(g_tiles, axis=0)
    total = tl.sum(g_tiles, axis=0)
    base_t = total // PROGRAMS
    rem_t = total % PROGRAMS
    start = pid * base_t + tl.minimum(pid, rem_t)
    cnt = base_t + tl.where(pid < rem_t, 1, 0)
    if cnt == 0:
        if EARLY:
            gdc_wait_with_memory_clobber()
            tl.extra.cuda.gdc_launch_dependents()
        return
    end = start + cnt
    g_first = tl.sum((cum <= start).to(tl.int32), axis=0)
    g_last = tl.sum((cum <= end - 1).to(tl.int32), axis=0)

    if EARLY and PF_TILES > 0:
        acc = tl.zeros([BLOCK_N], dtype=tl.int32)
        for k in tl.static_range(PF_TILES):
            gt = start + k
            if gt < end:
                gk = tl.sum((cum <= gt).to(tl.int32), axis=0)
                mine = g == gk
                before = tl.sum(tl.where(mine, cum - g_tiles, 0), axis=0)
                mv = tl.max(tl.where(mine[:, None], all_vis, 0))
                req = tl.load(request_indices + gk * GROUP_ROWS).to(tl.int64)
                tile_l = gt - before
                lp_u = tile_l * PAGES_PER_TILE + pg_offs
                vp = lp_u * GROUPS_PER_PAGE < mv
                pp_u = tl.load(
                    block_table + req * block_table_stride_request + lp_u, mask=vp, other=0
                ).to(tl.int64)
                pp = tl.reshape(
                    tl.broadcast_to(pp_u[:, None], (PAGES_PER_TILE, GROUPS_PER_PAGE)), (BLOCK_N,)
                )
                bc = tile_l * BLOCK_N + block_offsets
                vb = bc < mv
                kp = cache8 + (pp * cache_stride_page128 + tk_vec * cache_stride_token128) * 128
                acc += tl.where(vb, _l2_prefetch(kp), 0)
        tl.store(sink + pid, tl.sum(acc, axis=0), mask=pid < 0)
        gdc_wait_with_memory_clobber()
        tl.extra.cuda.gdc_launch_dependents()
    elif EARLY:
        gdc_wait_with_memory_clobber()
        tl.extra.cuda.gdc_launch_dependents()

    for grp in tl.range(g_first, g_last + 1):
        mine = g == grp
        before = tl.sum(tl.where(mine, cum - g_tiles, 0), axis=0)
        ntiles = tl.sum(tl.where(mine, g_tiles, 0), axis=0)
        first_tile = tl.maximum(start - before, 0)
        last_tile = tl.minimum(end - before, ntiles)
        group_rows = grp * GROUP_ROWS + slots
        row_ok = (slots < GROUP_ROWS) & (group_rows < rows)
        lead = tl.load(request_indices + grp * GROUP_ROWS).to(tl.int64)
        positions = tl.load(query_positions + group_rows, mask=row_ok, other=0)
        visible = tl.where(
            row_ok,
            tl.maximum(tl.minimum((positions + 1) // COMPRESS_RATIO, max_blocks), 0).to(tl.int32),
            0,
        )
        max_visible = tl.max(visible, axis=0)
        column_rows = grp * GROUP_ROWS + column_slot
        column_ok = (column_slot < GROUP_ROWS) & (column_rows < rows)
        query_values = tl.load(
            q
            + column_rows[None, :] * q_stride_row
            + dim_offsets[:, None]
            + (columns % NUM_INDEX_HEADS)[None, :] * q_stride_head,
            mask=column_ok[None, :],
            other=0.0,
        ).to(tl.float8e4nv)
        if CHECK_SHARED and GROUP_ROWS > 1:
            requests = tl.load(request_indices + group_rows, mask=row_ok, other=0).to(tl.int64)
            requests = tl.where(row_ok, requests, lead)
            shared = tl.max((requests != lead).to(tl.int32), axis=0) == 0
            passes = tl.where(shared, 1, GROUP_ROWS)
        else:
            shared = True
            passes = 1
        for sub in tl.range(0, passes):
            if CHECK_SHARED and GROUP_ROWS > 1:
                request = tl.sum(tl.where(slots == sub, requests, 0), axis=0)
                store_ok = row_ok & (shared | (slots == sub))
                bound = tl.where(
                    shared, max_visible, tl.sum(tl.where(slots == sub, visible, 0), axis=0)
                )
            else:
                request = lead
                store_ok = row_ok
                bound = max_visible
            for tile in tl.range(first_tile, last_tile):
                block_columns = tile * BLOCK_N + block_offsets
                valid_blocks = block_columns < bound
                lp_u = tile * PAGES_PER_TILE + pg_offs
                vp = lp_u * GROUPS_PER_PAGE < bound
                pp_u = tl.load(
                    block_table + request * block_table_stride_request + lp_u,
                    mask=vp,
                    other=0,
                ).to(tl.int64)
                pp = tl.reshape(
                    tl.broadcast_to(pp_u[:, None], (PAGES_PER_TILE, GROUPS_PER_PAGE)), (BLOCK_N,)
                )
                keys = tl.load(
                    cache8
                    + (pp[:, None] * cache_stride_page128 + tk_vec[:, None] * cache_stride_token128)
                    * 128
                    + dim_offsets[None, :],
                    mask=valid_blocks[:, None],
                    other=0.0,
                    eviction_policy="evict_first",
                )
                per_head_scores = tl.dot(keys, query_values, out_dtype=tl.float32)
                pairs = tl.sum(
                    tl.reshape(
                        tl.maximum(per_head_scores, 0.0),
                        (BLOCK_N, BLOCK_G, NUM_INDEX_HEADS // 2, 2),
                    ),
                    axis=3,
                )
                scores = tl.sum(pairs, axis=2)
                tl.store(
                    output
                    + group_rows[None, :] * (output_stride_row4 * 4)
                    + block_columns[:, None],
                    scores * score_scale,
                    mask=(block_columns[:, None] < visible[None, :]) & store_ok[None, :],
                )


def _flat_refusal(
    q: torch.Tensor,
    index_cache: torch.Tensor,
    block_table: torch.Tensor,
    query_positions: torch.Tensor,
    request_indices: torch.Tensor,
    tokens_per_block: int,
    compress_ratio: int,
    rows_per_request: int,
) -> str | None:
    """None when the flat kernel serves this call, else why it does not (host side: shapes,
    dtypes, strides and addresses only)."""
    if q.ndim != 3:
        return f"query of {q.ndim} dimensions"
    rows, heads, dim = q.shape
    if heads != _FLAT_HEADS:
        return f"{heads} index heads (serves {_FLAT_HEADS})"
    if dim < _MIN_FP8_DOT_K or dim & (dim - 1):
        return f"index head dimension {dim} (serves a power of two from {_MIN_FP8_DOT_K})"
    rpr56 = _qsa_index_rpr56_enabled()
    max_group_rows = _FLAT_MAX_GROUP_ROWS_RPR56 if rpr56 else _FLAT_MAX_GROUP_ROWS
    max_rows = max(_FLAT_MAX_ROWS, _FLAT_MAX_RUNS * max_group_rows) if rpr56 else _FLAT_MAX_ROWS
    if not 1 <= rows <= max_rows:
        return f"{rows} rows (serves 1..{max_rows})"
    if not 1 <= rows_per_request <= max_group_rows:
        return f"{rows_per_request} rows a request (serves 1..{max_group_rows})"
    runs = triton.cdiv(rows, rows_per_request)
    if runs > _FLAT_MAX_RUNS:
        return f"{runs} runs of {rows_per_request} rows (serves up to {_FLAT_MAX_RUNS})"
    if q.dtype != torch.bfloat16 or q.stride(2) != 1 or q.data_ptr() % 16:
        return f"query {q.dtype}, strides {tuple(q.stride())}, address % 16 = {q.data_ptr() % 16}"
    is_stock_ic = (
        index_cache.ndim == 4
        and index_cache.shape[2] == 1
        and index_cache.shape[3] == dim
        and index_cache.dtype == torch.bfloat16
        and index_cache.stride(3) == 1
    )
    is_compact_ic = (
        index_cache.ndim == 4
        and index_cache.shape[2] == 1
        and index_cache.shape[3] == dim
        and index_cache.dtype == torch.float8_e4m3fn
        and index_cache.shape[1] == tokens_per_block // compress_ratio
        and index_cache.stride(3) == 1
    )
    if not (is_stock_ic or is_compact_ic):
        return (
            f"index plane {tuple(index_cache.shape)} {index_cache.dtype}, strides "
            f"{tuple(index_cache.stride())} (serves a bf16 [pages, tokens, 1, {dim}] or "
            f"compact e4m3 [pages, {tokens_per_block // compress_ratio}, 1, {dim}])"
        )
    elem_bytes = index_cache.element_size()
    if (
        (index_cache.stride(0) * elem_bytes) % 16
        or (index_cache.stride(1) * elem_bytes) % 16
        or index_cache.data_ptr() % 16
    ):
        return (
            f"index plane strides {tuple(index_cache.stride())} elements, address % 16 = "
            f"{index_cache.data_ptr() % 16} (page and slot strides must be multiples of 16 bytes)"
        )
    if block_table.ndim != 2 or block_table.dtype != torch.int32 or block_table.stride(1) != 1:
        return f"block table {tuple(block_table.shape)} {block_table.dtype}"
    if (
        query_positions.shape != (rows,)
        or request_indices.shape != (rows,)
        or query_positions.dtype != torch.int64
        or request_indices.dtype != torch.int32
        or (rows > 1 and (query_positions.stride(0) != 1 or request_indices.stride(0) != 1))
    ):
        return (
            f"metadata {tuple(query_positions.shape)} {query_positions.dtype} / "
            f"{tuple(request_indices.shape)} {request_indices.dtype} (serves contiguous int64 "
            "positions and int32 request indices, one a row)"
        )
    if tokens_per_block <= 0 or compress_ratio < 2 or tokens_per_block % compress_ratio:
        return f"page size {tokens_per_block}, compress ratio {compress_ratio}"
    max_blocks = block_table.shape[1] * tokens_per_block // compress_ratio
    if max_blocks <= 0 or max_blocks % 4 or rows * max_blocks >= 2**31:
        return f"{max_blocks} score columns x {rows} rows"
    for t in (index_cache, block_table, query_positions, request_indices):
        if t.device != q.device:
            return "operands on different devices"
    if q.device.type != "cuda":
        return "not a CUDA device"
    return None


@functools.lru_cache(maxsize=None)
def _early_sink(device_index: int, programs: int) -> torch.Tensor:
    """`early`'s never-written operand: one int32 a program, once a device."""
    return torch.zeros(programs, dtype=torch.int32, device=torch.device("cuda", device_index))


def _qsa_index_scores_flat(
    q, index_cache, block_table, query_positions, request_indices, tokens_per_block,
    compress_ratio, rows_per_request, early=False, homogeneous_groups=False,
) -> torch.Tensor:  # fmt: skip
    """The flat kernel's scores (visible blocks only), one launch; the caller has checked the
    envelope (`_flat_refusal`). `early`: the PDL launch with the pre-wait tile map and L2
    prefetch (module docstring). Opt-in CuTe flat dispatch for `rpr in (5, 6)` requires
    `homogeneous_groups=True` (each `rows_per_request` run belongs to one request)."""
    rows, heads, dim = q.shape
    max_blocks = block_table.shape[1] * tokens_per_block // compress_ratio
    early_pdl = bool(early and get_env_enable_pdl())
    rpr56 = _qsa_index_rpr56_enabled()
    use_cute_flat = (rows_per_request == 4 and _INDEX_CUTE_FLAT) or (
        rows_per_request in (5, 6) and rpr56 and bool(homogeneous_groups)
    )
    if (
        use_cute_flat
        and heads == 4
        and dim == 128
        and compress_ratio == 4
        and q.stride(1) == dim
        and q.stride(0) % 2 == 0
        and q.data_ptr() % 4 == 0
        and block_table.shape[0] > 0
        and block_table.shape[1] > 0
        and block_table.stride(0) == block_table.shape[1]
        # Each 64-column CuTe tile addresses whole compressed pages.
        and 64 % (tokens_per_block // compress_ratio) == 0
        and max_blocks % 2 == 0
        and triton.cdiv(rows, rows_per_request) <= 128
    ):
        from .qsa_index_scores_fp8_cute_flat import qsa_index_scores_fp8_cute_flat

        return qsa_index_scores_fp8_cute_flat(
            q,
            index_cache,
            block_table,
            query_positions,
            request_indices,
            tokens_per_block,
            compress_ratio,
            rows_per_request=rows_per_request,
            early=early_pdl,
        )
    output = torch.empty((rows, max_blocks), dtype=torch.float32, device=q.device)
    cache8 = _fp8_view(index_cache)
    runs = triton.cdiv(rows, rows_per_request)
    groups_per_page = tokens_per_block // compress_ratio
    if (
        qsa_index_fast_enabled()
        and heads == 4
        and dim == 128
        and rows_per_request in (1, 4)
        and 1 <= runs <= _FAST_FLAT_MAX_RUNS
        and groups_per_page > 0
        and (groups_per_page & (groups_per_page - 1)) == 0
        and _FAST_FLAT_BLOCK_N % groups_per_page == 0
        and cache8.data_ptr() % 128 == 0
        and cache8.stride(0) % 128 == 0
        and cache8.stride(1) % 128 == 0
    ):
        programs = (2 if runs <= 2 else 4) * _sm_count(q.device.index or 0)
        sink = _early_sink(q.device.index or 0, programs) if early_pdl else output
        _qsa_index_scores_flat_fast_kernel[(programs,)](
            q,
            cache8,
            block_table,
            query_positions,
            request_indices,
            output,
            sink,
            dim**-0.5,
            rows,
            max_blocks,
            q.stride(0),
            q.stride(1),
            cache8.stride(0) // 128,
            cache8.stride(1) // 128,
            block_table.stride(0),
            output.stride(0) // 4,
            NUM_INDEX_HEADS=heads,
            INDEX_HEAD_DIM=dim,
            TOKENS_PER_BLOCK=tokens_per_block,
            COMPRESS_RATIO=compress_ratio,
            GROUP_ROWS=rows_per_request,
            BLOCK_G=max(triton.next_power_of_2(rows_per_request), 16 // heads, 1),
            BLOCK_N=_FAST_FLAT_BLOCK_N,
            MAX_GROUPS=4 if runs <= 4 else 16,
            PROGRAMS=programs,
            EARLY=early_pdl,
            PF_TILES=_EARLY_PF_TILES if early_pdl and not 0 < _EARLY_PF_ROWS < rows else 0,
            SINGLE_GROUP=(runs == 1),
            CHECK_SHARED=True,
            COMPACT_CACHE=_is_compact_index_cache(index_cache, tokens_per_block, compress_ratio),
            num_warps=_FAST_FLAT_WARPS,
            num_stages=_FAST_FLAT_STAGES,
            launch_pdl=early_pdl,
        )
        return output
    programs = _FLAT_PROGRAMS_PER_SM * _sm_count(q.device.index or 0)
    sink = _early_sink(q.device.index or 0, programs) if early_pdl else output
    _qsa_index_scores_flat_kernel[(programs,)](
        q,
        cache8,
        block_table,
        query_positions,
        request_indices,
        output,
        sink,
        dim**-0.5,
        rows,
        max_blocks,
        q.stride(0),
        q.stride(1),
        cache8.stride(0) // 16,
        cache8.stride(1) // 16,
        block_table.stride(0),
        output.stride(0) // 4,
        NUM_INDEX_HEADS=heads,
        INDEX_HEAD_DIM=dim,
        TOKENS_PER_BLOCK=tokens_per_block,
        COMPRESS_RATIO=compress_ratio,
        GROUP_ROWS=rows_per_request,
        BLOCK_G=max(triton.next_power_of_2(rows_per_request), 16 // heads, 1),
        BLOCK_N=_GROUP_BLOCK_N,
        MAX_GROUPS=16 if runs <= 16 else 32 if runs <= 32 else 64 if runs <= 64 else 128,
        PROGRAMS=programs,
        ROW_BY_ROW=(rows_per_request > 1 and not (rows_per_request == 4 and _INDEX_SHARED_RPR4)),
        EARLY=early_pdl,
        PF_TILES=_EARLY_PF_TILES if early_pdl and not 0 < _EARLY_PF_ROWS < rows else 0,
        COMPACT_CACHE=_is_compact_index_cache(index_cache, tokens_per_block, compress_ratio),
        num_warps=_FLAT_WARPS,
        launch_pdl=early_pdl,
    )
    return output


def _takes_ctx_tile(q, only_visible_blocks: bool, context_rows: bool, rows_per_request: int):
    """Whether a call is a prefill-sized context call the ctx-tile kernel serves."""
    return (
        context_rows
        and only_visible_blocks
        and rows_per_request == 1
        and q.shape[0] > _DECODE_ROW_LIMIT
        and q.shape[1] in (2, 4, 8)
    )


def _check_operands(q, index_cache, block_table) -> None:
    """The layout every kernel here assumes, checked before any of them is picked."""
    if q.ndim != 3:
        raise ValueError("QSA index scoring takes a [rows, heads, dim] query")
    if index_cache.ndim != 4 or index_cache.shape[2] != 1:
        raise ValueError("QSA index cache must have shape [pages, tokens, 1, dim]")
    if block_table.ndim != 2 or block_table.dtype != torch.int32 or block_table.stride(1) != 1:
        raise ValueError("QSA index scoring requires a two-dimensional int32 block table")
    rows, num_index_heads, index_head_dim = q.shape
    if index_cache.shape[3] != index_head_dim or index_cache.dtype not in (
        torch.bfloat16,
        torch.float8_e4m3fn,
    ):
        raise ValueError(
            "fp8 index keys need a bf16 or compact e4m3 index plane of the query's dimension"
        )
    if index_cache.stride(3) != 1:
        raise ValueError("fp8 index scoring reads each key with a unit dimension stride")
    if num_index_heads not in (2, 4, 8):
        # The group kernel divides 16 by the head count and spans its dot columns with a
        # power-of-two `tl.arange`: zero or six heads would fail there, not here.
        raise ValueError(f"fp8 index scoring serves 2, 4 or 8 index heads, got {num_index_heads}")
    if index_head_dim < _MIN_FP8_DOT_K or index_head_dim & (index_head_dim - 1):
        raise ValueError(
            f"fp8 index scoring serves a power-of-two index head dimension from "
            f"{_MIN_FP8_DOT_K} (Triton's 8-bit dot), got {index_head_dim}"
        )


def qsa_index_scores_fp8_launch(
    q: torch.Tensor,
    index_cache: torch.Tensor,
    block_table: torch.Tensor,
    query_positions: torch.Tensor,
    request_indices: torch.Tensor,
    tokens_per_block: int,
    compress_ratio: int,
    only_visible_blocks: bool,
    context_rows: bool,
    rows_per_request: int = 1,
    early: bool = False,
    homogeneous_groups: bool = False,
) -> torch.Tensor:
    """The scores `[rows, max_compressed_blocks]` fp32 of `q` against the e4m3 anchors: a
    decode-sized generation call on the flat grid and a prefill-sized context call on the
    ctx-tile kernel (both bitwise the request-group kernel's scores), every other call on the
    request-group kernel. `early`: a flat-grid call launches early (module docstring); the
    other kernels ignore it."""
    _check_operands(q, index_cache, block_table)
    # The kernels read one position and one request index a row at unit stride.
    # If either tensor needs a copy kernel, disable `early` so it cannot race with that copy.
    pos_req_contig = query_positions.is_contiguous() and request_indices.is_contiguous()
    early = bool(early and pos_req_contig and get_env_enable_pdl())
    query_positions = query_positions.contiguous()
    request_indices = request_indices.contiguous()
    if (
        only_visible_blocks
        and not context_rows
        and _flat_refusal(
            q,
            index_cache,
            block_table,
            query_positions,
            request_indices,
            tokens_per_block,
            compress_ratio,
            rows_per_request,
        )  # fmt: skip
        is None
    ):
        return _qsa_index_scores_flat(
            q, index_cache, block_table, query_positions, request_indices, tokens_per_block,
            compress_ratio, rows_per_request, early, homogeneous_groups,
        )  # fmt: skip
    if _takes_ctx_tile(q, only_visible_blocks, context_rows, rows_per_request):
        return _qsa_index_scores_fp8_ctx_tile(
            q, index_cache, block_table, query_positions, request_indices, tokens_per_block,
            compress_ratio,
        )  # fmt: skip
    return _qsa_index_scores_fp8(
        q,
        index_cache,
        block_table,
        query_positions,
        request_indices,
        tokens_per_block,
        compress_ratio,
        only_visible_blocks,
        context_rows,
        rows_per_request,
    )


def _scores_spec(**overrides) -> dict:
    """A cell spec: the checkpoint's index geometry (4 heads x 128, 32 tokens a page, ratio 4)
    with q a head slice of the `[rows, 6, 128]` index scratch, int64 positions."""
    spec = dict(
        heads=4, head_dim=128, tokens_per_block=32, compress_ratio=4, rows_per_request=1,
        context_rows=False, only_visible_blocks=True, table=516,
    )  # fmt: skip
    spec.update(overrides)
    return spec


class QsaIndexScoresFp8(OpWrapper):
    """`qsa_paged_index_scores` over e4m3 anchors (the module docstring): per row, the visible
    blocks' scores `scale * sum_h relu(q8_h . k8)` with `q8` the e4m3-rounded query, `k8` the
    group's e4m3 anchor (`index_anchors_to_fp8`), `scale = dim ** -0.5`; with
    `only_visible_blocks` false the columns past a row's visible blocks are -inf, else they are
    left unwritten."""

    ARCHS = SERVED_ARCHS

    CELLS: tuple[Cell, ...] = (
        Cell(
            why="dep MTP-3 verify: 12 requests x 4 rows over the 8196-page table on the flat "
            "grid, one key gather a request",
            spec=_scores_spec(
                requests=tuple((20000 + 9973 * r, 4) for r in range(12)),
                rows_per_request=4,
                table=8196,
            ),  # fmt: skip
        ),
        Cell(
            why="dep draft rows on the flat grid: 52 requests x 1 row, ~2k-250k token contexts",
            spec=_scores_spec(requests=tuple((2000 + 4800 * r, 1) for r in range(52)), table=8196),
        ),
        Cell(
            why="a 2048-row context chunk of one 2048-token prompt: the ctx-tile kernel",
            spec=_scores_spec(requests=((0, 2048),), context_rows=True),
        ),
        Cell(
            why="300 context rows over two requests (a ctx tile crossing them), -inf padding off",
            spec=_scores_spec(requests=((5000, 140), (100, 160)), context_rows=True),
        ),
        Cell(
            why="dep MTP-3 verify launched early (PDL, pre-wait tile map and L2 prefetch): 12 "
            "requests x 4 rows on the flat grid",
            spec=_scores_spec(
                requests=tuple((20000 + 9973 * r, 4) for r in range(12)),
                rows_per_request=4,
                table=8196,
                early=True,
            ),  # fmt: skip
        ),
        Cell(
            why="decode rows with -inf past the visible blocks (not only visible)",
            spec=_scores_spec(
                requests=tuple((300 + 997 * r, 1) for r in range(8)), only_visible_blocks=False
            ),
        ),
    )

    note = """
    Call sites: the NVFP4 target under `TRTLLM_QWEN4_EXP_INDEX_KEY_FP8` (every index score call,
    context and generation, trunk and draft); `index_anchors_to_fp8` after every anchor writer.
    Preconditions: `q` bf16 `[rows, 2 | 4 | 8 heads, dim]` (unit dim stride); the plane bf16-sized
    `[pages, tokens, 1, dim]` with e4m3 anchors; int32 row-contiguous block table; positions and
    request indices `[rows]`; up to 8 rows a request group. `early` (the trunk verify call behind
    the attention decode prologue under `TRTLLM_QWEN4_EXP_DP_SCORES_EARLY`): the flat grid's PDL
    launch, bitwise the default one; ignored by the other kernels.
    """

    def __call__(
        self,
        q,
        index_cache,
        block_table,
        query_positions,
        request_indices,
        tokens_per_block: int,
        compress_ratio: int,
        only_visible_blocks: bool,
        context_rows: bool,
        rows_per_request: int = 1,
        early: bool = False,
        homogeneous_groups: bool = False,
    ) -> torch.Tensor:
        return qsa_index_scores_fp8_launch(
            q,
            index_cache,
            block_table,
            query_positions,
            request_indices,
            tokens_per_block,
            compress_ratio,
            only_visible_blocks,
            context_rows,
            rows_per_request,
            early,
            homogeneous_groups,
        )

    def reference(
        self,
        q,
        index_cache,
        block_table,
        query_positions,
        request_indices,
        tokens_per_block: int,
        compress_ratio: int,
        only_visible_blocks: bool,
        context_rows: bool,
        rows_per_request: int = 1,
        early: bool = False,
        homogeneous_groups: bool = False,
    ) -> torch.Tensor:
        """float64 over the e4m3 operands, -inf past each row's visible blocks (the kernel
        leaves those columns unwritten with `only_visible_blocks`: compare visible columns)."""
        rows, heads, dim = q.shape
        blocks = block_table.shape[1] * tokens_per_block // compress_ratio
        out = torch.full((rows, blocks), float("-inf"), dtype=torch.float64, device=q.device)
        q8 = q.to(torch.float8_e4m3fn).double()
        cache8 = _fp8_view(index_cache)
        compact = _is_compact_index_cache(index_cache, tokens_per_block, compress_ratio)
        gpp = tokens_per_block // compress_ratio
        for r in range(rows):
            visible = (int(query_positions[r]) + 1) // compress_ratio
            if visible <= 0:
                continue
            cols = torch.arange(visible, device=q.device)
            if compact:
                pages = block_table[int(request_indices[r]), cols // gpp].long()
                keys = cache8[pages, cols % gpp, 0, :dim].double()
            else:
                anchors = cols * compress_ratio + compress_ratio - 1
                pages = block_table[int(request_indices[r]), anchors // tokens_per_block].long()
                keys = cache8[pages, anchors % tokens_per_block, 0, :dim].double()
            per_head = torch.relu(keys @ q8[r].T)
            out[r, :visible] = per_head.sum(dim=1) * dim**-0.5
        return out

    def is_valid(
        self,
        q,
        index_cache,
        block_table,
        query_positions,
        request_indices,
        tokens_per_block: int,
        compress_ratio: int,
        only_visible_blocks: bool,
        context_rows: bool,
        rows_per_request: int = 1,
        early: bool = False,
        homogeneous_groups: bool = False,
    ) -> None:
        assert q.dtype == torch.bfloat16 and q.dim() == 3 and q.shape[1] in (2, 4, 8)
        assert index_cache.dim() == 4 and index_cache.shape[2] == 1
        assert (
            index_cache.dtype in (torch.bfloat16, torch.float8_e4m3fn)
            and index_cache.shape[3] == q.shape[2]
        )
        assert block_table.dtype == torch.int32 and block_table.stride(1) == 1
        assert query_positions.shape == (q.shape[0],) and request_indices.shape == (q.shape[0],)
        assert 1 <= int(rows_per_request) <= 8


qsa_index_scores_fp8 = QsaIndexScoresFp8()
