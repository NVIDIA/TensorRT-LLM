# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Triton kernels for Mistral Large 4 DSpark context scatter and speculative tail bookkeeping."""

from __future__ import annotations

import triton
import triton.language as tl


@triton.jit
def ctx_scatter_table_kernel(
    latent_ptr,
    stride_latent_tok,
    stride_latent_layer,
    pool_ptrs_ptr,
    stride_pool_page,
    stride_pool_off,
    rows_ptr,
    pos_ptr,
    table_ptr,
    stride_table,
    table_rows,
    table_cols,
    num_pages,
    page_size,
    head_dim,
    BLOCK_D: tl.constexpr,
):
    """Bounds-guarded single-latent context scatter resolving pages via ``table``."""
    tok = tl.program_id(0)
    layer = tl.program_id(1)
    row = tl.load(rows_ptr + tok).to(tl.int64)
    pos = tl.load(pos_ptr + tok).to(tl.int64)
    page_idx = pos // page_size
    in_table = (row >= 0) & (row < table_rows) & (pos >= 0) & (page_idx < table_cols)
    page = tl.load(table_ptr + row * stride_table + page_idx, mask=in_table, other=-1).to(tl.int64)
    valid = in_table & (page >= 0) & (page < num_pages)
    off = tl.where(valid, pos % page_size, 0)
    offs = tl.arange(0, BLOCK_D)
    dmask = (offs < head_dim) & valid
    src = (
        latent_ptr + tok.to(tl.int64) * stride_latent_tok + layer.to(tl.int64) * stride_latent_layer
    )
    vals = tl.load(src + offs, mask=dmask, other=0.0)
    pool = tl.load(pool_ptrs_ptr + layer).to(tl.pointer_type(vals.dtype))
    dst_off = tl.maximum(page, 0) * stride_pool_page + off * stride_pool_off
    tl.store(pool + dst_off + offs, vals, mask=dmask)


@triton.jit(do_not_specialize=["num_gens", "max_pos"])
def gen_ctx_positions_kernel(
    slots_ptr,
    ctx_len_ptr,
    out_ptr,
    num_gens,
    max_pos,
    WIDTH: tl.constexpr,
    BLOCK_G: tl.constexpr,
    BLOCK_W: tl.constexpr,
):
    """Compute ``(ctx_len[slots, None] + arange(WIDTH)).reshape(-1)`` with optional ``max_pos`` clamp."""
    g = tl.arange(0, BLOCK_G)
    j = tl.arange(0, BLOCK_W)
    gm = g < num_gens
    slot = tl.load(slots_ptr + g, mask=gm, other=0).to(tl.int64)
    old = tl.load(ctx_len_ptr + slot, mask=gm, other=0).to(tl.int64)
    wmask = gm[:, None] & (j[None, :] < WIDTH)
    pos = old[:, None] + j[None, :]
    if max_pos >= 0:
        pos = tl.minimum(tl.maximum(pos, 0), max_pos)
    tl.store(out_ptr + g[:, None] * WIDTH + j[None, :], pos, mask=wmask)


@triton.jit(do_not_specialize=["batch_size", "stride_acc", "stride_draft"])
def prepare_next_new_tokens_kernel(
    accepted_ptr,
    stride_acc,
    draft_ptr,
    stride_draft,
    num_accepted_ptr,
    out_ptr,
    batch_size,
    DRAFT_LEN: tl.constexpr,
    BLOCK_B: tl.constexpr,
    BLOCK_K: tl.constexpr,
):
    """Assemble ``[accepted[i, max(num_accepted[i] - 1, 0)] | next_draft[i]]`` in one launch."""
    rows = tl.program_id(0) * BLOCK_B + tl.arange(0, BLOCK_B)
    rmask = rows < batch_size
    nacc = tl.load(num_accepted_ptr + rows, mask=rmask, other=1).to(tl.int64)
    last_idx = tl.maximum(nacc - 1, 0)
    last_tok = tl.load(
        accepted_ptr + rows.to(tl.int64) * stride_acc + last_idx, mask=rmask, other=0
    ).to(tl.int32)
    width = DRAFT_LEN + 1
    tl.store(out_ptr + rows.to(tl.int64) * width, last_tok, mask=rmask)
    cols = tl.arange(0, BLOCK_K)
    cmask = rmask[:, None] & (cols[None, :] < DRAFT_LEN)
    draft = tl.load(
        draft_ptr + rows[:, None].to(tl.int64) * stride_draft + cols[None, :],
        mask=cmask,
        other=0,
    ).to(tl.int32)
    tl.store(out_ptr + rows[:, None].to(tl.int64) * width + 1 + cols[None, :], draft, mask=cmask)


@triton.jit(
    do_not_specialize=["n_pos", "n_kv"],
    do_not_specialize_on_alignment=["positions_ptr", "kv_lens_ptr"],
)
def fused_spec_offsets_kernel(
    positions_ptr,
    pos_offsets_ptr,
    kv_lens_ptr,
    kv_offsets_ptr,
    n_pos,
    n_kv,
    BLOCK: tl.constexpr,
):
    """Apply overlap-scheduler position and KV-length offsets in a single kernel launch."""
    offs = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    pos_mask = offs < n_pos
    pos = tl.load(positions_ptr + offs, mask=pos_mask, other=0)
    pos_off = tl.load(pos_offsets_ptr + offs, mask=pos_mask, other=0)
    tl.store(positions_ptr + offs, pos + pos_off, mask=pos_mask)

    kv_mask = offs < n_kv
    kv = tl.load(kv_lens_ptr + offs, mask=kv_mask, other=0)
    kv_off = tl.load(kv_offsets_ptr + offs, mask=kv_mask, other=0)
    tl.store(kv_lens_ptr + offs, kv + kv_off, mask=kv_mask)


@triton.jit(do_not_specialize=["row_offset", "width", "stride_src", "stride_dst"])
def rebase_ctx_block_tables_kernel(
    src_ptr,
    stride_src,
    dst_ptr,
    stride_dst,
    base_pages_ptr,
    row_offset,
    width,
    BLOCK_W: tl.constexpr,
):
    """Single-launch in-place rebase: ``dst[row_offset + i, j] = src[row_offset + i, min(j + base[i], width - 1)]``."""
    i = tl.program_id(0).to(tl.int64)
    col_block = tl.program_id(1)
    j = col_block * BLOCK_W + tl.arange(0, BLOCK_W)
    mask = j < width
    base = tl.load(base_pages_ptr + i).to(tl.int64)
    src_col = tl.minimum(tl.maximum(j.to(tl.int64) + base, 0), width - 1)
    row = row_offset.to(tl.int64) + i
    vals = tl.load(src_ptr + row * stride_src + src_col, mask=mask, other=0)
    tl.store(dst_ptr + row * stride_dst + j.to(tl.int64), vals, mask=mask)
