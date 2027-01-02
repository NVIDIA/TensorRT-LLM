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
* :func:`dflash_drafter_step_inputs` -- the bonus token, the query and context
  positions and the noise block of a DFlash generation step, for a drafter
  whose token embedding is a masked lookup in one whole table.

Launch shapes depend only on host batch sizes, so all of them are CUDA-graph
capturable.
"""

from typing import NamedTuple, Optional

import torch
import triton
import triton.language as tl

_BLOCK_TABLE_BLOCK = 2048
# Rows per program of _strict_accept_kernel. Fixed, like the arguments in its do_not_specialize list, so
# one compiled variant per draft length serves every batch: serving changes the request counts on every
# iteration, and a new variant compiles and loads a module on the sampling path.
_STRICT_ACCEPT_BLOCK_B = 128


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


_INT_DTYPES = (torch.int32, torch.int64)
_TABLE_DTYPES = (torch.float16, torch.bfloat16, torch.float32)
# Positions per request that _drafter_step_inputs_kernel writes in one vector, and
# hidden elements per load. Both fixed, so one compiled variant serves every block
# size and draft length up to this bound.
_STEP_INPUTS_MAX_POSITIONS = 64
_STEP_INPUTS_BLOCK_H = 1024


# The accepted-token row stride, the views that start after the context rows,
# the block size and the draft length follow the step or the config.
# Specializing them (a value of 1 or a multiple of 16, a 16-byte-aligned
# pointer) would compile kernel variants mid-serving. The table, its vocabulary
# and its hidden size are fixed at load.
@triton.jit(
    do_not_specialize=[
        "acc_stride",
        "max_ctx",
        "has_mask_row",
        "mask_id",
        "block_size",
        "tokens_per_request",
    ],
    do_not_specialize_on_alignment=["acc_ptr", "num_accepted_ptr", "slots_ptr"],
)
def _drafter_step_inputs_kernel(
    acc_ptr,
    acc_stride,
    num_accepted_ptr,
    slots_ptr,
    ctx_len_ptr,
    max_ctx,
    table_ptr,
    vocab,
    hidden,
    mask_row_ptr,
    has_mask_row,
    mask_id,
    bonus_ptr,
    query_pos_ptr,
    ctx_pos_ptr,
    noise_ptr,
    block_size,
    tokens_per_request,
    BLOCK_P: tl.constexpr,
    BLOCK_H: tl.constexpr,
):
    r = tl.program_id(0).to(tl.int64)
    j = tl.program_id(1)
    nacc = tl.load(num_accepted_ptr + r).to(tl.int64)
    bonus = tl.load(acc_ptr + r * acc_stride + tl.maximum(nacc - 1, 0)).to(tl.int64)
    if j == 0:
        tl.store(bonus_ptr + r, bonus)
        ctx = tl.load(ctx_len_ptr + tl.load(slots_ptr + r).to(tl.int64))
        p = tl.arange(0, BLOCK_P)
        # The block continues from the context length advanced by this step.
        now = tl.minimum(ctx + nacc, max_ctx)
        tl.store(query_pos_ptr + r * block_size + p, now + p, mask=p < block_size)
        tl.store(ctx_pos_ptr + r * tokens_per_request + p, ctx + p, mask=p < tokens_per_request)

    # Noise row j: the embedding of the bonus token (j = 0) or of the mask token
    # (j > 0), a zero row for an id outside the table; or, for j > 0, the
    # drafter's trained mask row.
    tok = tl.where(j == 0, bonus, mask_id.to(tl.int64))
    valid = (tok >= 0) & (tok < vocab)
    from_mask_row = (j > 0) & (has_mask_row != 0)
    src = table_ptr + tl.where(valid, tok, 0) * hidden
    dst = noise_ptr + (r * block_size + j) * hidden
    for h0 in range(0, hidden, BLOCK_H):
        h = h0 + tl.arange(0, BLOCK_H)
        hmask = h < hidden
        if from_mask_row:
            row = tl.load(mask_row_ptr + h, mask=hmask)
        else:
            row = tl.load(src + h, mask=hmask & valid, other=0.0)
        tl.store(dst + h, row, mask=hmask)


def dflash_drafter_step_inputs(
    accepted_tokens: torch.Tensor,
    num_accepted_tokens: torch.Tensor,
    slots: torch.Tensor,
    ctx_len: torch.Tensor,
    max_ctx: int,
    table: torch.Tensor,
    mask_row: Optional[torch.Tensor],
    mask_token_id: int,
    block_size: int,
    tokens_per_request: int,
) -> Optional[tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]]:
    """The generation inputs of ``DFlashWorker.prepare_1st_drafter_inputs`` in one launch.

    For generation request ``r`` (row ``r`` of ``accepted_tokens``, context slot
    ``s = slots[r]``, ``a = num_accepted_tokens[r]``) returns what the eager
    lines compute:

    * ``bonus [G]`` int64: ``accepted_tokens[r, max(a - 1, 0)]``;
    * ``query_positions [G, block_size]`` int64:
      ``min(ctx_len[s] + a, max_ctx) + j``;
    * ``ctx_positions [G, tokens_per_request]`` int64: ``ctx_len[s] + j``;
    * ``noise [G, block_size, hidden]`` in the table dtype: row 0 is
      ``table[bonus[r]]``, every other row is ``mask_row`` if given, else
      ``table[mask_token_id]``. An id outside ``[0, vocab)`` gives a zero row.
      This is :func:`dflash_noise_block_embedding` through a token embedding
      whose forward is that masked lookup.

    Integer arithmetic and row copies only, so the outputs equal the eager ones
    bit for bit. ``a`` must index a column of ``accepted_tokens``, as the eager
    gather requires.

    Args:
        accepted_tokens: ``[G, width]`` int32 or int64, unit inner stride.
        num_accepted_tokens: ``[G]`` int32 or int64, unit stride.
        slots: ``[G]`` int32 or int64 context slots, unit stride.
        ctx_len: ``[slots]`` int64 context lengths, contiguous.
        max_ctx: context length ceiling.
        table: ``[vocab, hidden]`` float16, bfloat16 or float32 embedding
            table, contiguous.
        mask_row: ``[hidden]`` trained mask row of the table's dtype, or None.
        mask_token_id: the mask token.
        block_size: drafted block positions, 1 to 64.
        tokens_per_request: target tokens per request (``K + 1``), 1 to 64.
    Returns:
        ``(bonus, query_positions, ctx_positions, noise)``, or None (nothing
        launched) for operands the kernel does not take: no generation
        request, tensors that are not CUDA tensors on the table's device, other
        dtypes, layouts or ranks, a ``mask_row`` that does not match the table,
        or a block size or ``tokens_per_request`` outside 1 to 64.
    """
    n = slots.shape[0] if slots.dim() == 1 else 0
    if not (
        n > 0
        and isinstance(max_ctx, int)
        and table.is_cuda
        and table.dim() == 2
        and table.dtype in _TABLE_DTYPES
        and table.is_contiguous()
        and all(
            t.device == table.device for t in (accepted_tokens, num_accepted_tokens, slots, ctx_len)
        )
        and accepted_tokens.dim() == 2
        and accepted_tokens.shape[0] == n
        and accepted_tokens.shape[1] > 0
        and accepted_tokens.stride(1) == 1
        and accepted_tokens.dtype in _INT_DTYPES
        and num_accepted_tokens.dim() == 1
        and num_accepted_tokens.shape[0] == n
        and num_accepted_tokens.stride(0) == 1
        and num_accepted_tokens.dtype in _INT_DTYPES
        and slots.stride(0) == 1
        and slots.dtype in _INT_DTYPES
        and ctx_len.dim() == 1
        and ctx_len.dtype == torch.int64
        and ctx_len.is_contiguous()
        and 0 < block_size <= _STEP_INPUTS_MAX_POSITIONS
        and 0 < tokens_per_request <= _STEP_INPUTS_MAX_POSITIONS
    ):
        return None
    vocab, hidden = table.shape
    if mask_row is not None and not (
        mask_row.dtype == table.dtype
        and mask_row.device == table.device
        and mask_row.shape == (hidden,)
        and mask_row.is_contiguous()
    ):
        return None
    device = table.device
    bonus = torch.empty((n,), dtype=torch.int64, device=device)
    query_positions = torch.empty((n, block_size), dtype=torch.int64, device=device)
    ctx_positions = torch.empty((n, tokens_per_request), dtype=torch.int64, device=device)
    noise = torch.empty((n, block_size, hidden), dtype=table.dtype, device=device)
    _drafter_step_inputs_kernel[(n, block_size)](
        accepted_tokens,
        accepted_tokens.stride(0),
        num_accepted_tokens,
        slots,
        ctx_len,
        max_ctx,
        table,
        vocab,
        hidden,
        table if mask_row is None else mask_row,
        int(mask_row is not None),
        int(mask_token_id),
        bonus,
        query_positions,
        ctx_positions,
        noise,
        block_size,
        tokens_per_request,
        BLOCK_P=_STEP_INPUTS_MAX_POSITIONS,
        BLOCK_H=_STEP_INPUTS_BLOCK_H,
        num_warps=4,
    )
    return bonus, query_positions, ctx_positions, noise
