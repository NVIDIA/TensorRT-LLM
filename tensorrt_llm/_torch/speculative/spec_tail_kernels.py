# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
# http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
"""Triton kernels for the bookkeeping of a one-model speculative-decoding step.

Each kernel replaces a chain of small eager PyTorch ops with one launch and
produces the same values:

* :func:`strict_accept` -- strict (token-equality) acceptance of the previous
  draft against the sampled target tokens.
* :func:`decode_draft_block_table` -- the DFlash draft-KV block-table decode
  (blocks per request, clamped and divided block offsets).
* :func:`dflash_paged_latent_prepare` -- the per-request bookkeeping of a
  DFlash generation step whose drafter context is a paged single-latent cache.
* :func:`store_context_latents` -- the masked store of the context latents of
  every drafter layer into its page pool.
* :func:`store_context_kv_paged` -- the cross-layer store of native DFlash
  context K/V (or single-latent K) into paged HND draft pools.

Launch shapes depend only on host batch sizes, so all of them are CUDA-graph
capturable.
"""

from collections.abc import Sequence
from typing import NamedTuple, Optional, Union

import torch
import triton
import triton.language as tl

_BLOCK_TABLE_BLOCK = 2048
# Rows per program of _strict_accept_kernel. Fixed, like the arguments in its do_not_specialize list, so
# one compiled variant per draft length serves every batch: serving changes the request counts on every
# iteration, and a new variant compiles and loads a module on the sampling path.
_STRICT_ACCEPT_BLOCK_B = 128
_STORE_KV_BLOCK_T = 4


@triton.jit(
    do_not_specialize=["draft_ptr", "stride_draft_row", "stride_draft_col", "num_ctx", "num_gen"]
)
def _strict_accept_kernel(
    target_ptr,
    draft_ptr,
    stride_draft_row,
    stride_draft_col,
    accepted_ptr,
    num_accepted_ptr,
    num_ctx,
    num_gen,
    DRAFT_LEN: tl.constexpr,
    BLOCK_B: tl.constexpr,
    BLOCK_K: tl.constexpr,
):
    width = DRAFT_LEN + 1
    rows = tl.program_id(0) * BLOCK_B + tl.arange(0, BLOCK_B)
    cols = tl.arange(0, BLOCK_K)

    # Context requests: accept the sampled token only.
    ctx_mask = rows < num_ctx
    t_ctx = tl.load(target_ptr + rows, mask=ctx_mask, other=0)
    tl.store(accepted_ptr + rows * width, t_ctx.to(tl.int32), mask=ctx_mask)
    tl.store(num_accepted_ptr + rows, tl.full([BLOCK_B], 1, tl.int32), mask=ctx_mask)

    # Generation requests: the accepted row is the K+1 target tokens, and the
    # count is 1 + the number of leading draft tokens equal to them.
    gen_mask = rows < num_gen
    tile_mask = gen_mask[:, None] & (cols[None, :] < width)
    t_gen = tl.load(
        target_ptr + num_ctx + rows[:, None] * width + cols[None, :], mask=tile_mask, other=0
    ).to(tl.int32)
    tl.store(
        accepted_ptr + (num_ctx + rows[:, None]) * width + cols[None, :], t_gen, mask=tile_mask
    )
    draft_mask = gen_mask[:, None] & (cols[None, :] < DRAFT_LEN)
    draft = tl.load(
        draft_ptr + rows[:, None] * stride_draft_row + cols[None, :] * stride_draft_col,
        mask=draft_mask,
        other=0,
    ).to(tl.int32)
    mismatch = draft_mask & (draft != t_gen)
    first_mismatch = tl.min(tl.where(mismatch, cols[None, :], DRAFT_LEN), axis=1)
    tl.store(num_accepted_ptr + num_ctx + rows, (1 + first_mismatch).to(tl.int32), mask=gen_mask)


def strict_accept(
    target_tokens: torch.Tensor,
    draft_tokens: torch.Tensor,
    num_contexts: int,
    batch_size: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Strict acceptance of a uniform-width draft in one launch.

    Args:
        target_tokens: ``[num_contexts + num_gens * (K + 1)]`` sampled target
            tokens (any integer dtype).
        draft_tokens: ``[num_gens, K]`` previous draft tokens.
        num_contexts, batch_size: request counts.
    Returns:
        ``accepted_tokens [batch_size, K + 1]`` and ``num_accepted_tokens
        [batch_size]``, both int32. Context rows define only column 0.
    """
    num_gens = batch_size - num_contexts
    draft_len = draft_tokens.shape[-1]
    device = target_tokens.device
    accepted = torch.empty((batch_size, draft_len + 1), dtype=torch.int32, device=device)
    num_accepted = torch.empty((batch_size,), dtype=torch.int32, device=device)
    if batch_size == 0:
        return accepted, num_accepted
    block_b = _STRICT_ACCEPT_BLOCK_B
    grid = (triton.cdiv(max(num_contexts, num_gens, 1), block_b),)
    _strict_accept_kernel[grid](
        target_tokens,
        draft_tokens,
        draft_tokens.stride(0),
        draft_tokens.stride(1),
        accepted,
        num_accepted,
        num_contexts,
        num_gens,
        DRAFT_LEN=draft_len,
        BLOCK_B=block_b,
        BLOCK_K=triton.next_power_of_2(draft_len + 1),
        num_warps=4,
    )
    return accepted, num_accepted


@triton.jit
def _decode_block_table_kernel(
    src_ptr,
    stride_src_row,
    stride_src_col,
    n_blocks,
    divisor,
    block_offset,
    table_ptr,
    stride_table,
    counts_ptr,
    BLOCK: tl.constexpr,
    PARALLEL: tl.constexpr,
):
    row = tl.program_id(0)
    offs = tl.arange(0, BLOCK)
    src_row = src_ptr + row.to(tl.int64) * stride_src_row
    table_row = table_ptr + row.to(tl.int64) * stride_table
    extent = tl.zeros([BLOCK], dtype=tl.int64)
    chunk = tl.program_id(1)
    for start in range(chunk * BLOCK, n_blocks, tl.num_programs(1) * BLOCK):
        cols = start + offs
        mask = cols < n_blocks
        encoded = tl.load(src_row + cols * stride_src_col, mask=mask, other=-1).to(tl.int64)
        encoded -= block_offset
        extent = tl.maximum(extent, tl.where(mask & (encoded >= 0), cols.to(tl.int64) + 1, 0))
        tl.store(table_row + cols, (tl.maximum(encoded, 0) // divisor).to(tl.int32), mask=mask)
    if PARALLEL:
        tl.atomic_max(counts_ptr + row, tl.max(extent, axis=0), sem="relaxed")
    else:
        tl.store(counts_ptr + row, tl.max(extent, axis=0))


def decode_draft_block_table(
    src: torch.Tensor,
    divisor: int,
    table: torch.Tensor,
    counts: torch.Tensor,
    *,
    block_offset: int = 0,
) -> None:
    """Decode layer-relative block offsets without modifying ``src``.

    For ``encoded = src - block_offset``, computes
    ``table[i] = encoded[i].clamp(min=0) // divisor`` and ``counts[i]`` = one
    past the last ``j`` with ``encoded[i, j] >= 0`` (0 when none).

    The extent, not the number of backed entries: a sliding-window pool
    releases a row's low entries, and positions are indexed from entry 0, so
    only the extent bounds the positions a request may address.

    Args:
        src: ``[rows, blocks]`` encoded block offsets (any strides).
        divisor: encoded offset -> pool block index divisor.
        table: ``[>= rows, blocks]`` int32 output, unit inner stride.
        counts: ``[>= rows]`` int64 output.
        block_offset: this layer's K-buffer offset within each physical slot.
    """
    rows, n_blocks = src.shape
    assert table.shape[-1] == n_blocks and table.stride(-1) == 1
    if rows == 0:
        return
    if n_blocks == 0:
        counts[:rows].zero_()
        return
    block = min(_BLOCK_TABLE_BLOCK, triton.next_power_of_2(n_blocks))
    chunks = triton.cdiv(n_blocks, block) if counts.dtype == torch.int64 else 1
    if chunks > 1:
        counts[:rows].zero_()
    _decode_block_table_kernel[(rows, chunks)](
        src,
        src.stride(0),
        src.stride(1),
        n_blocks,
        int(divisor),
        int(block_offset),
        table,
        table.stride(0),
        counts,
        BLOCK=block,
        PARALLEL=chunks > 1,
        num_warps=4,
    )


class DraftBlockPlacement(NamedTuple):
    """Where a paged drafter context places each request's own block.

    Block position ``j`` of request ``g`` goes to page ``pages[g, j]`` at
    ``offsets[g, j]``, right after the ``num_ctx[g]`` context positions; the
    block attends ``seq_lens[g] = num_ctx[g] + block`` keys, repeated per query
    token in ``kv_bounds``.
    """

    pages: torch.Tensor  # [G, block] int64
    offsets: torch.Tensor  # [G, block] int64
    seq_lens: torch.Tensor  # [G] int32
    kv_bounds: torch.Tensor  # [G * block] int32


class PagedLatentPrepare(NamedTuple):
    """What :func:`dflash_paged_latent_prepare` computes for ``G`` generation
    requests drafting ``block`` positions from ``width = K + 1`` target tokens."""

    bonus: torch.Tensor  # [G] int64, the last accepted token
    query_positions: torch.Tensor  # [G, block] int64
    ctx_positions: torch.Tensor  # [G * width] int64, RoPE positions of the target latents
    store_pages: torch.Tensor  # [G * width] int64, destination page of each latent
    store_offsets: torch.Tensor  # [G * width] int64, offset inside that page
    store_mask: torch.Tensor  # [G * width] int8, 1 for accepted tokens
    num_ctx: torch.Tensor  # [G] int64, context length the block attends
    blk_pages: torch.Tensor  # [G, block] int64, page of each block position
    blk_offsets: torch.Tensor  # [G, block] int64
    blk_seq_lens: torch.Tensor  # [G] int32, num_ctx + block
    blk_kv_bounds: torch.Tensor  # [G * block] int32, blk_seq_lens per query token
    rebase_pages: torch.Tensor  # [G] int64, row entries the block decode skips


# The generation count, the first generation row and the slot view sliced at
# that row follow the batch composition. Specializing them (a count of 1 or a
# multiple of 16, a 16-byte-aligned pointer) would compile kernel variants
# mid-serving.
@triton.jit(
    do_not_specialize=["num_gens", "first_row"],
    do_not_specialize_on_alignment=["slots_ptr"],
)
def _paged_latent_prepare_kernel(
    num_accepted_ptr,
    accepted_ptr,
    stride_accepted,
    slots_ptr,
    ctx_len_ptr,
    base_pages_ptr,
    block_counts_ptr,
    table_ptr,
    stride_table,
    max_blocks,
    seq_lens_ptr,
    bonus_ptr,
    query_pos_ptr,
    ctx_pos_ptr,
    store_pages_ptr,
    store_offsets_ptr,
    store_mask_ptr,
    num_ctx_ptr,
    blk_pages_ptr,
    blk_offsets_ptr,
    blk_seq_lens_ptr,
    blk_kv_bounds_ptr,
    rebase_ptr,
    num_gens,
    first_row,
    dummy_slot,
    max_ctx,
    PAGE_SIZE: tl.constexpr,
    BLOCK_SIZE: tl.constexpr,
    WIDTH: tl.constexpr,
    BLOCK_G: tl.constexpr,
    BLOCK_W: tl.constexpr,
):
    g = tl.arange(0, BLOCK_G)
    j = tl.arange(0, BLOCK_W)
    gm = g < num_gens
    row = first_row + g
    nacc = tl.load(num_accepted_ptr + row, mask=gm, other=1).to(tl.int64)
    slot = tl.load(slots_ptr + g, mask=gm, other=0).to(tl.int64)
    old = tl.load(ctx_len_ptr + slot, mask=gm, other=0).to(tl.int64)
    capacity = tl.load(block_counts_ptr + row, mask=gm, other=0).to(tl.int64) * PAGE_SIZE
    table_row = table_ptr + row.to(tl.int64) * stride_table

    bonus = tl.load(
        accepted_ptr + row.to(tl.int64) * stride_accepted + tl.maximum(nacc - 1, 0),
        mask=gm,
        other=0,
    )
    tl.store(bonus_ptr + g, bonus.to(tl.int64), mask=gm)

    # The block continues from the context length advanced by this step.
    now = tl.minimum(old + nacc, max_ctx)
    qmask = gm[:, None] & (j[None, :] < BLOCK_SIZE)
    blk = g[:, None] * BLOCK_SIZE + j[None, :]
    tl.store(query_pos_ptr + blk, now[:, None] + j[None, :], mask=qmask)

    # Context latents of this step's target tokens: RoPE position, destination
    # (column clamped into the request's allocation) and write mask.
    wmask = gm[:, None] & (j[None, :] < WIDTH)
    flat = g[:, None] * WIDTH + j[None, :]
    pos = old[:, None] + j[None, :]
    tl.store(ctx_pos_ptr + flat, pos, mask=wmask)
    col = tl.maximum(tl.minimum(pos, capacity[:, None] - 1), 0)
    page = tl.load(table_row[:, None] + tl.minimum(col // PAGE_SIZE, max_blocks - 1), mask=wmask)
    tl.store(store_pages_ptr + flat, page.to(tl.int64), mask=wmask)
    tl.store(store_offsets_ptr + flat, col % PAGE_SIZE, mask=wmask)
    tl.store(store_mask_ptr + flat, (j[None, :] < nacc[:, None]).to(tl.int8), mask=wmask)

    # Advance the context length; the shared dummy slot stays empty.
    new_len = tl.where(slot == dummy_slot, 0, now)
    # Every lane has read its old length before any lane writes a new one.
    tl.debug_barrier()
    tl.store(ctx_len_ptr + slot, new_len, mask=gm)
    tl.store(ctx_len_ptr + dummy_slot, tl.zeros([], dtype=tl.int64))

    # Advertised context, capped so the block still fits in the allocation,
    # then rebased past the slot's base pages (dflash_rebased_ctx_view): the
    # block decode reads row entries from ``rebase`` on.
    num_ctx = tl.minimum(new_len, tl.maximum(capacity - BLOCK_SIZE, 0))
    base = tl.load(base_pages_ptr + slot, mask=gm, other=0).to(tl.int64)
    rebase = tl.minimum(base, num_ctx // PAGE_SIZE)
    num_ctx = tl.maximum(num_ctx - base * PAGE_SIZE, 0)
    tl.store(rebase_ptr + g, rebase, mask=gm)
    tl.store(num_ctx_ptr + g, num_ctx, mask=gm)
    tl.store(
        seq_lens_ptr + row,
        tl.full([BLOCK_G], WIDTH, tl.int32).to(seq_lens_ptr.dtype.element_ty),
        mask=gm,
    )

    # Block-decode operands: where the block's own latents go, and its bounds.
    bpos = num_ctx[:, None] + j[None, :]
    bentry = tl.minimum(rebase[:, None] + bpos // PAGE_SIZE, max_blocks - 1)
    bpage = tl.load(table_row[:, None] + bentry, mask=qmask)
    tl.store(blk_pages_ptr + blk, bpage.to(tl.int64), mask=qmask)
    tl.store(blk_offsets_ptr + blk, bpos % PAGE_SIZE, mask=qmask)
    seq_len = (num_ctx + BLOCK_SIZE).to(tl.int32)
    tl.store(blk_seq_lens_ptr + g, seq_len, mask=gm)
    tl.store(
        blk_kv_bounds_ptr + blk,
        tl.zeros([BLOCK_G, BLOCK_W], tl.int32) + seq_len[:, None],
        mask=qmask,
    )


def dflash_paged_latent_prepare(
    num_accepted_tokens: torch.Tensor,
    accepted_tokens: torch.Tensor,
    slots: torch.Tensor,
    ctx_len: torch.Tensor,
    base_pages: torch.Tensor,
    block_counts: torch.Tensor,
    block_tables: torch.Tensor,
    seq_lens_cuda: torch.Tensor,
    first_row: int,
    dummy_slot: int,
    max_ctx: int,
    page_size: int,
    block_size: int,
    width: int,
) -> PagedLatentPrepare:
    """The DFlash generation-step bookkeeping for a paged single-latent context.

    For generation request ``g`` (batch row ``first_row + g``, context slot
    ``slots[g]``) computes what ``DFlashWorker.prepare_1st_drafter_inputs`` and
    ``_build_mla_block_fixup`` compute eagerly, and applies the same side
    effects: ``ctx_len`` advanced in place (the dummy slot zeroed) and
    ``seq_lens_cuda`` of the generation rows set to ``width``.

    Args:
        num_accepted_tokens: ``[batch]`` accepted counts.
        accepted_tokens: ``[batch, width]`` accepted tokens, unit inner stride.
        slots: ``[G]`` context slots.
        ctx_len: ``[slots]`` int64 context lengths.
        base_pages: ``[slots]`` int64 pages below each slot's first stored
            position; ``num_ctx`` and the block placement are rebased past them
            and ``rebase_pages`` says by how many row entries.
        block_counts: ``[batch]`` extent of the pages held per batch row
            (``decode_draft_block_table``).
        block_tables: ``[batch, max_blocks]`` int32 page tables, unit inner stride.
        seq_lens_cuda: ``[batch]`` attention sequence lengths.
        first_row: batch row of generation request 0.
        dummy_slot: the shared padding slot.
        max_ctx: context length ceiling.
        page_size, block_size, width: page size, drafted block positions and
            target tokens per request.
    """
    num_gens = slots.shape[0]
    device = ctx_len.device
    i64 = dict(dtype=torch.int64, device=device)
    out = PagedLatentPrepare(
        bonus=torch.empty((num_gens,), **i64),
        query_positions=torch.empty((num_gens, block_size), **i64),
        ctx_positions=torch.empty((num_gens * width,), **i64),
        store_pages=torch.empty((num_gens * width,), **i64),
        store_offsets=torch.empty((num_gens * width,), **i64),
        store_mask=torch.empty((num_gens * width,), dtype=torch.int8, device=device),
        num_ctx=torch.empty((num_gens,), **i64),
        blk_pages=torch.empty((num_gens, block_size), **i64),
        blk_offsets=torch.empty((num_gens, block_size), **i64),
        blk_seq_lens=torch.empty((num_gens,), dtype=torch.int32, device=device),
        blk_kv_bounds=torch.empty((num_gens * block_size,), dtype=torch.int32, device=device),
        rebase_pages=torch.empty((num_gens,), **i64),
    )
    if num_gens == 0:
        return out
    assert accepted_tokens.stride(-1) == 1 and block_tables.stride(-1) == 1
    _paged_latent_prepare_kernel[(1,)](
        num_accepted_tokens,
        accepted_tokens,
        accepted_tokens.stride(0),
        slots,
        ctx_len,
        base_pages,
        block_counts,
        block_tables,
        block_tables.stride(0),
        block_tables.shape[1],
        seq_lens_cuda,
        *out,
        num_gens,
        first_row,
        dummy_slot,
        max_ctx,
        PAGE_SIZE=page_size,
        BLOCK_SIZE=block_size,
        WIDTH=width,
        BLOCK_G=triton.next_power_of_2(num_gens),
        BLOCK_W=triton.next_power_of_2(max(width, block_size)),
        num_warps=4,
    )
    return out


@triton.jit
def _store_context_latents_kernel(
    latent_ptr,
    stride_latent_tok,
    stride_latent_layer,
    pool_ptrs_ptr,
    stride_pool_page,
    stride_pool_off,
    pages_ptr,
    offsets_ptr,
    mask_ptr,
    head_dim,
    BLOCK_D: tl.constexpr,
):
    tok = tl.program_id(0)
    layer = tl.program_id(1)
    offs = tl.arange(0, BLOCK_D)
    dmask = offs < head_dim
    page = tl.load(pages_ptr + tok)
    off = tl.load(offsets_ptr + tok)
    keep = tl.load(mask_ptr + tok).to(tl.float32)
    src = latent_ptr + tok.to(tl.int64) * stride_latent_tok + layer * stride_latent_layer
    vals = tl.load(src + offs, mask=dmask, other=0.0)
    # The eager path multiplies by the mask in the latent dtype: x * 1 is x and
    # x * 0 a signed zero either way.
    vals = (vals.to(tl.float32) * keep).to(vals.dtype)
    pool = tl.load(pool_ptrs_ptr + layer).to(tl.pointer_type(vals.dtype))
    tl.store(pool + page * stride_pool_page + off * stride_pool_off + offs, vals, mask=dmask)


def store_context_latents(
    latent: torch.Tensor,
    pools: list[torch.Tensor],
    pool_ptrs: torch.Tensor,
    pages: torch.Tensor,
    offsets: torch.Tensor,
    mask: torch.Tensor,
) -> None:
    """``pools[l][pages[t], 0, 0, offsets[t]] = latent[t, l] * mask[t]`` for every
    token ``t`` and layer ``l``.

    Args:
        latent: ``[N, L, D]`` per-token, per-layer latents (unit inner stride).
        pools: the ``L`` per-layer ``[pages, 1, 1, page_size, D]`` pool views,
            all with the same strides.
        pool_ptrs: ``[L]`` int64 base addresses of ``pools``.
        pages, offsets: ``[N]`` destination page and offset in the page.
        mask: ``[N]`` int8 write mask; 0 stores a zeroed latent.
    """
    num_tokens, num_layers, head_dim = latent.shape
    if num_tokens == 0:
        return
    pool0 = pools[0]
    assert latent.stride(-1) == 1 and pool0.stride(-1) == 1
    assert all(p.stride() == pool0.stride() and p.dtype == latent.dtype for p in pools)
    _store_context_latents_kernel[(num_tokens, num_layers)](
        latent,
        latent.stride(0),
        latent.stride(1),
        pool_ptrs,
        pool0.stride(0),
        pool0.stride(3),
        pages,
        offsets,
        mask,
        head_dim,
        BLOCK_D=triton.next_power_of_2(head_dim),
        num_warps=4,
    )


@triton.jit(
    do_not_specialize=[
        "num_tokens",
        "num_table_rows",
        "max_blocks",
        "stride_k_tok",
        "stride_k_layer",
        "stride_k_head",
        "stride_v_tok",
        "stride_v_layer",
        "stride_v_head",
        "stride_table_row",
        "stride_table_col",
        "stride_pool_layer",
        "stride_pool_page",
        "stride_pool_kv",
        "stride_pool_head",
        "stride_pool_pos",
    ],
    do_not_specialize_on_alignment=[
        "k_ptr",
        "v_ptr",
        "pool_base_ptr",
        "pool_ptrs_ptr",
        "rows_ptr",
        "positions_ptr",
        "table_ptr",
    ],
)
def _store_context_kv_paged_kernel(
    k_ptr,
    v_ptr,
    pool_base_ptr,
    pool_ptrs_ptr,
    rows_ptr,
    positions_ptr,
    table_ptr,
    num_tokens,
    num_table_rows,
    max_blocks,
    stride_k_tok: tl.int64,
    stride_k_layer: tl.int64,
    stride_k_head: tl.int64,
    stride_v_tok: tl.int64,
    stride_v_layer: tl.int64,
    stride_v_head: tl.int64,
    stride_table_row: tl.int64,
    stride_table_col: tl.int64,
    stride_pool_layer: tl.int64,
    stride_pool_page: tl.int64,
    stride_pool_kv: tl.int64,
    stride_pool_head: tl.int64,
    stride_pool_pos: tl.int64,
    NUM_HEADS: tl.constexpr,
    HEAD_DIM: tl.constexpr,
    PAGE_SIZE: tl.constexpr,
    HAS_V: tl.constexpr,
    USE_POOL_PTRS: tl.constexpr,
    BLOCK_T: tl.constexpr,
    BLOCK_D: tl.constexpr,
):
    layer = tl.program_id(2)
    layer_i64 = layer.to(tl.int64)
    tok = tl.program_id(0).to(tl.int64) * BLOCK_T + tl.arange(0, BLOCK_T).to(tl.int64)
    tok_in_bounds = tok < num_tokens
    row = tl.load(rows_ptr + tok, mask=tok_in_bounds, other=-1).to(tl.int64)
    pos = tl.load(positions_ptr + tok, mask=tok_in_bounds, other=-1).to(tl.int64)
    block_idx = pos // PAGE_SIZE
    off = pos % PAGE_SIZE
    pos_valid = (
        tok_in_bounds & (row >= 0) & (row < num_table_rows) & (pos >= 0) & (block_idx < max_blocks)
    )
    page = tl.load(
        table_ptr + row * stride_table_row + block_idx * stride_table_col,
        mask=pos_valid,
        other=-1,
    ).to(tl.int64)
    valid_tok = pos_valid & (page >= 0)

    dim = tl.program_id(1) * BLOCK_D + tl.arange(0, BLOCK_D)
    head = (dim // HEAD_DIM).to(tl.int64)
    col = (dim % HEAD_DIM).to(tl.int64)
    mask = valid_tok[:, None] & (dim[None, :] < NUM_HEADS * HEAD_DIM)

    k_offs = (
        tok[:, None] * stride_k_tok
        + layer_i64 * stride_k_layer
        + head[None, :] * stride_k_head
        + col[None, :]
    )
    k_vals = tl.load(k_ptr + k_offs, mask=mask, other=0)

    if USE_POOL_PTRS:
        pool = tl.load(pool_ptrs_ptr + layer).to(tl.pointer_type(k_vals.dtype))
    else:
        pool = pool_base_ptr + layer_i64 * stride_pool_layer

    dst_base = (
        page[:, None] * stride_pool_page
        + head[None, :] * stride_pool_head
        + off[:, None] * stride_pool_pos
        + col[None, :]
    )
    tl.store(pool + dst_base, k_vals, mask=mask)

    if HAS_V:
        v_offs = (
            tok[:, None] * stride_v_tok
            + layer_i64 * stride_v_layer
            + head[None, :] * stride_v_head
            + col[None, :]
        )
        v_vals = tl.load(v_ptr + v_offs, mask=mask, other=0)
        tl.store(pool + dst_base + stride_pool_kv, v_vals, mask=mask)


def can_store_context_kv_paged(
    k: torch.Tensor,
    v: Optional[torch.Tensor],
    pools: Union[torch.Tensor, Sequence[torch.Tensor], None],
    pool_ptrs: Optional[torch.Tensor],
    rows: torch.Tensor,
    positions: torch.Tensor,
    table: Optional[torch.Tensor],
    page_size: int,
) -> bool:
    """Whether one launch can scatter native context K/V across all draft layers.

    Holds for CUDA FP16/BF16 ``k`` (and matching ``v`` when provided) writing
    into either a 6D private arena ``[L, pages, kv_factor, Hkv, page_size, D]``
    or a sequence of ``L`` identically-strided 5D HND page-pool views accompanied
    by their int64 device pointer table ``pool_ptrs``.
    """
    if (
        not k.is_cuda
        or k.dtype not in (torch.float16, torch.bfloat16)
        or k.dim() != 4
        or k.stride(-1) != 1
        or page_size <= 0
    ):
        return False
    num_tokens, num_layers, num_heads, head_dim = k.shape
    if num_layers <= 0 or num_heads <= 0 or head_dim <= 0:
        return False
    device = k.device
    if v is not None and (
        not v.is_cuda
        or v.device != device
        or v.dtype != k.dtype
        or v.shape != k.shape
        or v.stride(-1) != 1
    ):
        return False
    if (
        not rows.is_cuda
        or rows.device != device
        or rows.dim() != 1
        or rows.shape[0] != num_tokens
        or rows.stride(0) != 1
        or rows.dtype not in (torch.int32, torch.int64)
    ):
        return False
    if (
        not positions.is_cuda
        or positions.device != device
        or positions.dim() != 1
        or positions.shape[0] != num_tokens
        or positions.stride(0) != 1
        or positions.dtype not in (torch.int32, torch.int64)
    ):
        return False
    if (
        table is None
        or not table.is_cuda
        or table.device != device
        or table.dim() != 2
        or table.dtype not in (torch.int32, torch.int64)
    ):
        return False

    min_kv_factor = 2 if v is not None else 1
    if isinstance(pools, torch.Tensor):
        return (
            pools.is_cuda
            and pools.device == device
            and pools.dtype == k.dtype
            and pools.dim() == 6
            and pools.shape[0] == num_layers
            and pools.shape[2] >= min_kv_factor
            and pools.shape[3] == num_heads
            and pools.shape[4] == page_size
            and pools.shape[5] == head_dim
            and pools.stride(-1) == 1
        )
    if not isinstance(pools, Sequence) or len(pools) != num_layers:
        return False
    if (
        pool_ptrs is None
        or not pool_ptrs.is_cuda
        or pool_ptrs.device != device
        or pool_ptrs.dtype != torch.int64
        or pool_ptrs.shape != (num_layers,)
        or pool_ptrs.stride(0) != 1
    ):
        return False
    pool0 = pools[0]
    if (
        not isinstance(pool0, torch.Tensor)
        or not pool0.is_cuda
        or pool0.device != device
        or pool0.dtype != k.dtype
        or pool0.dim() != 5
        or pool0.shape[1] < min_kv_factor
        or pool0.shape[2] != num_heads
        or pool0.shape[3] != page_size
        or pool0.shape[4] != head_dim
        or pool0.stride(-1) != 1
    ):
        return False
    expected_stride = pool0.stride()
    return all(
        isinstance(p, torch.Tensor)
        and p.is_cuda
        and p.device == device
        and p.dtype == k.dtype
        and p.shape[1:] == pool0.shape[1:]
        and p.stride() == expected_stride
        for p in pools[1:]
    )


def store_context_kv_paged(
    k: torch.Tensor,
    v: Optional[torch.Tensor],
    pools: Union[torch.Tensor, Sequence[torch.Tensor]],
    pool_ptrs: Optional[torch.Tensor],
    rows: torch.Tensor,
    positions: torch.Tensor,
    table: torch.Tensor,
    page_size: int,
) -> None:
    """Scatter native context K/V (or single-latent K) across all draft layers in one launch.

    For every token ``t``, layer ``l``, head ``h`` and element ``d``:

    * ``page = table[rows[t], positions[t] // page_size]``
    * ``off = positions[t] % page_size``
    * ``pools[l][page, 0, h, off, d] = k[t, l, h, d]``
    * ``pools[l][page, 1, h, off, d] = v[t, l, h, d]`` (when ``v`` is not None)

    Requires :func:`can_store_context_kv_paged` for the same arguments.
    """
    assert can_store_context_kv_paged(k, v, pools, pool_ptrs, rows, positions, table, page_size)
    num_tokens, num_layers, num_heads, head_dim = k.shape
    if num_tokens == 0:
        return
    use_pool_ptrs = not isinstance(pools, torch.Tensor)
    if use_pool_ptrs:
        pool0 = pools[0]
        stride_pool_layer = 0
        stride_pool_page, stride_pool_kv, stride_pool_head, stride_pool_pos, _ = pool0.stride()
        pool_base = pool0
        ptrs = pool_ptrs
    else:
        (
            stride_pool_layer,
            stride_pool_page,
            stride_pool_kv,
            stride_pool_head,
            stride_pool_pos,
            _,
        ) = pools.stride()
        pool_base = pools
        ptrs = rows

    has_v = v is not None
    v_tensor = v if has_v else k
    stride_v_tok, stride_v_layer, stride_v_head = (
        (v.stride(0), v.stride(1), v.stride(2)) if has_v else (0, 0, 0)
    )
    total_dim = num_heads * head_dim
    block_d = min(256, triton.next_power_of_2(total_dim))
    grid = (
        triton.cdiv(num_tokens, _STORE_KV_BLOCK_T),
        triton.cdiv(total_dim, block_d),
        num_layers,
    )
    _store_context_kv_paged_kernel[grid](
        k,
        v_tensor,
        pool_base,
        ptrs,
        rows,
        positions,
        table,
        num_tokens,
        table.shape[0],
        table.shape[1],
        k.stride(0),
        k.stride(1),
        k.stride(2),
        stride_v_tok,
        stride_v_layer,
        stride_v_head,
        table.stride(0),
        table.stride(1),
        stride_pool_layer,
        stride_pool_page,
        stride_pool_kv if has_v else 0,
        stride_pool_head,
        stride_pool_pos,
        NUM_HEADS=num_heads,
        HEAD_DIM=head_dim,
        PAGE_SIZE=page_size,
        HAS_V=has_v,
        USE_POOL_PTRS=use_pool_ptrs,
        BLOCK_T=_STORE_KV_BLOCK_T,
        BLOCK_D=block_d,
        num_warps=4,
    )
