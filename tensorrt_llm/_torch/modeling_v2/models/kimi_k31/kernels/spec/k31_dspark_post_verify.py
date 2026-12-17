# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Fused Triton post-verify bookkeeping kernel for standalone GQA DSpark generation steps.

Collapses the generation-only (``num_contexts == 0``) eager tensor bookkeeping of
``K31DSparkWorker.prepare_1st_drafter_inputs`` and the ``K31GqaDSparkForCausalLM.dflash_forward``
prologue into a single CUDA-graph-capturable Triton launch (grid ``(num_gens,)``, one CTA per
generation request):

- anchor (bonus) token gather from ``accepted_tokens``;
- block ``query_positions`` (both int64 and int32) and context ``ctx_positions_i32``;
- paged context scatter addresses ``(store_pages_i32, store_offsets_i32, store_mask)``;
- in-place ``ctx_len`` advance (clamped to ``max_ctx``, ``dummy_slot`` zeroed) and optional
  in-place ``ctx_position_offset`` update for unified draft caches;
- advertised ``num_ctx`` capping and in-place ``ctx_block_tables_read`` rebasing;
- in-place ``seq_lens_cuda`` update to ``K + 1``;
- drafter block placement ``(block_pages, block_offsets, seq_lens_after, query_positions_i32)``;
- optional fused noise-block embedding construction for unsharded ``nn.Embedding`` weights.
"""

from __future__ import annotations

from typing import NamedTuple, Optional

import torch

try:
    import triton
    import triton.language as tl

    _TRITON_AVAILABLE = True
except ImportError:
    triton = None  # type: ignore[assignment]
    tl = None  # type: ignore[assignment]
    _TRITON_AVAILABLE = False

#: Tile width along page-table columns when rebasing ``ctx_block_tables_read``.
_REBASE_BLOCK_P = 1024
#: Tile width along hidden dimension when building ``noise_embedding``.
_EMBED_BLOCK_H = 512
#: Target total CTAs when splitting ``page_table_read`` / ``noise_embedding`` across the grid.
_TARGET_PREP_CTAS = 128
_MAX_PREP_TILES = 32


class K31GqaBlockPlacement(NamedTuple):
    """Precomputed drafter block-append operands consumed by ``K31GqaDSparkForCausalLM.dflash_forward``.

    Eliminates per-step index, clamp, gather, and cast launches at the top of ``dflash_forward``.
    """

    block_pages: torch.Tensor  # [B * block_size] int32 (-1 when out of bounds)
    block_offsets: torch.Tensor  # [B * block_size] int32
    seq_lens_after: torch.Tensor  # [B] int32 (num_ctx + block_size)
    query_positions_i32: torch.Tensor  # [B * block_size] int32
    direct_block_tables: bool  # True when ctx_page_table[:B] is already batch-aligned


class K31DSparkPostVerifyPrepared(NamedTuple):
    """Outputs of :func:`k31_dspark_post_verify_prepare` for ``B`` generation requests."""

    bonus: torch.Tensor  # [B] int64
    query_positions: torch.Tensor  # [B, block_size] int64
    ctx_positions_i32: torch.Tensor  # [B * width] int32
    store_pages_i32: torch.Tensor  # [B * width] int32
    store_offsets_i32: torch.Tensor  # [B * width] int32
    store_mask: torch.Tensor  # [B * width] uint8
    num_ctx: torch.Tensor  # [B] int64
    gen_rows: torch.Tensor  # [B] int64 (0 .. B - 1)
    block_placement: K31GqaBlockPlacement
    noise_embedding: Optional[torch.Tensor]  # [B, block_size, H] when embed_weight is passed


def _next_power_of_two(value: int) -> int:
    if value <= 1:
        return 1
    return 1 << (value - 1).bit_length()


if _TRITON_AVAILABLE:

    @triton.jit(
        do_not_specialize=[
            "stride_acc",
            "stride_table",
            "stride_table_read",
            "max_pages",
            "max_ctx",
            "dummy_slot",
            "embed_vocab",
            "hidden_size",
            "stride_embed",
            "num_tiles",
        ]
    )
    def _k31_dspark_post_verify_prepare_kernel(
        num_accepted_ptr,
        accepted_ptr,
        stride_acc,
        slots_ptr,
        ctx_len_ptr,
        pos_offset_ptr,
        base_pages_ptr,
        block_counts_ptr,
        page_table_ptr,
        stride_table,
        page_table_read_ptr,
        stride_table_read,
        max_pages,
        seq_lens_ptr,
        embed_weight_ptr,
        stride_embed,
        mask_row_ptr,
        embed_vocab,
        hidden_size,
        bonus_ptr,
        query_pos_i64_ptr,
        query_pos_i32_ptr,
        ctx_pos_i32_ptr,
        store_pages_i32_ptr,
        store_offsets_i32_ptr,
        store_mask_u8_ptr,
        num_ctx_ptr,
        gen_rows_ptr,
        blk_pages_i32_ptr,
        blk_offsets_i32_ptr,
        blk_seq_lens_i32_ptr,
        noise_out_ptr,
        saved_qkv_ptr,
        mask_qkv_ptr,
        qkv_out_ptr,
        qkv_width: tl.constexpr,
        max_ctx,
        dummy_slot,
        num_tiles,
        PAGE_SIZE: tl.constexpr,
        BLOCK_SIZE: tl.constexpr,
        WIDTH: tl.constexpr,
        BLOCK_W: tl.constexpr,
        BLOCK_P: tl.constexpr,
        BLOCK_H: tl.constexpr,
        USE_BLOCK_TABLES: tl.constexpr,
        HAS_POS_OFFSET: tl.constexpr,
        HAS_EMBED: tl.constexpr,
    ):
        g = tl.program_id(0).to(tl.int64)
        tile = tl.program_id(1).to(tl.int64)
        nacc = tl.load(num_accepted_ptr + g).to(tl.int64)
        slot = tl.load(slots_ptr + g).to(tl.int64)

        b_idx = tl.maximum(nacc - 1, 0)
        bonus = tl.load(accepted_ptr + g * stride_acc + b_idx).to(tl.int64)

        # Helper tiles (tile > 0) never read mutated tensors (ctx_len / pos_offset): they copy
        # disjoint slices of page_table_read when base == 0 (rebase is guaranteed 0) and disjoint
        # hidden-dim slices of noise_embedding.
        if tile == 0:
            is_dummy = slot == dummy_slot

            # Dummy/padding rows always start at length 0 and stay at 0 across steps; reading 0
            # without loading ctx_len[dummy_slot] keeps multi-CTA execution race-free when multiple
            # padding rows share dummy_slot.
            old_len = tl.load(ctx_len_ptr + slot, mask=~is_dummy, other=0).to(tl.int64)

            tl.store(bonus_ptr + g, bonus)
            tl.store(gen_rows_ptr + g, g)
            tl.store(seq_lens_ptr + g, tl.cast(WIDTH, seq_lens_ptr.dtype.element_ty))

            ctx_len_now = tl.minimum(old_len + nacc, max_ctx)
            new_len = tl.where(is_dummy, tl.zeros([], dtype=tl.int64), ctx_len_now)

            j = tl.arange(0, BLOCK_W).to(tl.int64)
            qmask = j < BLOCK_SIZE
            qpos = ctx_len_now + j
            tl.store(query_pos_i64_ptr + g * BLOCK_SIZE + j, qpos, mask=qmask)
            tl.store(query_pos_i32_ptr + g * BLOCK_SIZE + j, qpos.to(tl.int32), mask=qmask)

            wmask = j < WIDTH
            cpos = old_len + j
            tl.store(ctx_pos_i32_ptr + g * WIDTH + j, cpos.to(tl.int32), mask=wmask)

            max_p_idx = tl.maximum(max_pages - 1, 0)
            if USE_BLOCK_TABLES:
                cap = tl.load(block_counts_ptr + g).to(tl.int64) * PAGE_SIZE
                valid_write = (j < nacc) & (cpos < cap)
                col = tl.maximum(tl.minimum(cpos, cap - 1), 0)
                table_row = page_table_ptr + g * stride_table
            else:
                cap = max_ctx
                valid_write = (j < nacc) & (cpos < max_ctx)
                col = tl.maximum(tl.minimum(cpos, tl.maximum(max_ctx - 1, 0)), 0)
                table_row = page_table_ptr + slot * stride_table

            ppos = tl.maximum(tl.minimum(col // PAGE_SIZE, max_p_idx), 0)
            spage = tl.load(table_row + ppos, mask=wmask, other=0).to(tl.int32)
            soff = (col % PAGE_SIZE).to(tl.int32)
            tl.store(store_pages_i32_ptr + g * WIDTH + j, spage, mask=wmask)
            tl.store(store_offsets_i32_ptr + g * WIDTH + j, soff, mask=wmask)
            tl.store(
                store_mask_u8_ptr + g * WIDTH + j,
                tl.where(valid_write, 1, 0).to(tl.uint8),
                mask=wmask,
            )

            if HAS_POS_OFFSET:
                dropped = tl.maximum(old_len + nacc - max_ctx, 0)
                old_off = tl.load(pos_offset_ptr + slot, mask=~is_dummy, other=0).to(tl.int64)
                tl.store(pos_offset_ptr + slot, old_off + dropped, mask=~is_dummy)

            tl.store(ctx_len_ptr + slot, new_len, mask=~is_dummy)
            if g == 0:
                tl.store(ctx_len_ptr + dummy_slot, tl.zeros([], dtype=tl.int64))

            if USE_BLOCK_TABLES:
                alloc_limit = tl.maximum(cap - BLOCK_SIZE, 0)
                nctx = tl.minimum(new_len, alloc_limit)
                base = tl.load(base_pages_ptr + slot).to(tl.int64)
                rebase = tl.minimum(base, nctx // PAGE_SIZE)
                nctx = tl.maximum(nctx - base * PAGE_SIZE, 0)

                table_read_row = page_table_read_ptr + g * stride_table_read
                offs_p = tl.arange(0, BLOCK_P).to(tl.int64)
                if base == 0:
                    # All num_tiles CTAs split the identity copy in parallel across SMs.
                    step_p = num_tiles * BLOCK_P
                    for p_start in range(0, max_pages, step_p):
                        p = p_start + offs_p
                        pmask = p < max_pages
                        pval = tl.load(table_row + p, mask=pmask, other=0)
                        tl.store(table_read_row + p, pval, mask=pmask)
                else:
                    for p_start in range(0, max_pages, BLOCK_P):
                        p = p_start + offs_p
                        pmask = p < max_pages
                        src_p = tl.minimum(p + rebase, max_p_idx)
                        pval = tl.load(table_row + src_p, mask=pmask, other=0)
                        tl.store(table_read_row + p, pval, mask=pmask)
            else:
                rebase = tl.zeros([], dtype=tl.int64)
                nctx = new_len

            tl.store(num_ctx_ptr + g, nctx)
            tl.store(blk_seq_lens_i32_ptr + g, (nctx + BLOCK_SIZE).to(tl.int32))

            apos = nctx + j
            apage_idx = apos // PAGE_SIZE
            in_bounds = (apos >= 0) & (apage_idx < max_pages)
            safe_apage_idx = tl.maximum(tl.minimum(apage_idx, max_p_idx), 0)
            eff_apage_idx = tl.minimum(safe_apage_idx + rebase, max_p_idx)
            gpage = tl.load(table_row + eff_apage_idx, mask=qmask, other=0).to(tl.int32)
            bpage = tl.where(in_bounds, gpage, -1)
            boff = (apos % PAGE_SIZE).to(tl.int32)
            tl.store(blk_pages_i32_ptr + g * BLOCK_SIZE + j, bpage, mask=qmask)
            tl.store(blk_offsets_i32_ptr + g * BLOCK_SIZE + j, boff, mask=qmask)
        else:
            if USE_BLOCK_TABLES:
                base = tl.load(base_pages_ptr + slot).to(tl.int64)
                if base == 0:
                    table_row = page_table_ptr + g * stride_table
                    table_read_row = page_table_read_ptr + g * stride_table_read
                    offs_p = tl.arange(0, BLOCK_P).to(tl.int64)
                    step_p = num_tiles * BLOCK_P
                    for p_start in range(tile * BLOCK_P, max_pages, step_p):
                        p = p_start + offs_p
                        pmask = p < max_pages
                        pval = tl.load(table_row + p, mask=pmask, other=0)
                        tl.store(table_read_row + p, pval, mask=pmask)

        if HAS_EMBED:
            tok_ok = (bonus >= 0) & (bonus < embed_vocab)
            safe_tok = tl.where(tok_ok, bonus, 0)
            emb_row = embed_weight_ptr + safe_tok * stride_embed
            noise_base = noise_out_ptr + g * BLOCK_SIZE * hidden_size
            offs_h = tl.arange(0, BLOCK_H).to(tl.int64)
            step_h = num_tiles * BLOCK_H
            for h_start in range(tile * BLOCK_H, hidden_size, step_h):
                h = h_start + offs_h
                hmask = h < hidden_size
                b_val = tl.load(emb_row + h, mask=hmask & tok_ok, other=0.0)
                tl.store(noise_base + h, b_val, mask=hmask)
                m_val = tl.load(mask_row_ptr + h, mask=hmask, other=0.0)
                for s in tl.static_range(1, BLOCK_SIZE):
                    tl.store(noise_base + s * hidden_size + h, m_val, mask=hmask)

        if qkv_width > 0:
            h = tile * BLOCK_H + tl.arange(0, BLOCK_H).to(tl.int64)
            hm = h < qkv_width
            valid = (bonus >= 0) & (bonus < embed_vocab)
            src = tl.where(valid, bonus, 0)
            v0 = tl.load(saved_qkv_ptr + src * qkv_width + h, mask=hm & valid, other=0)
            vm = tl.load(mask_qkv_ptr + h, mask=hm, other=0)
            dst = qkv_out_ptr + g * BLOCK_SIZE * qkv_width + h
            tl.store(dst, v0, mask=hm)
            for s in tl.static_range(1, BLOCK_SIZE):
                tl.store(dst + s * qkv_width, vm, mask=hm)


def reference_dspark_post_verify_prepare(
    num_accepted_tokens: torch.Tensor,
    accepted_tokens: torch.Tensor,
    slots: torch.Tensor,
    ctx_len: torch.Tensor,
    page_table: torch.Tensor,
    seq_lens_cuda: torch.Tensor,
    *,
    page_size: int,
    block_size: int,
    width: int,
    max_ctx: int,
    dummy_slot: int,
    block_counts: Optional[torch.Tensor] = None,
    base_pages: Optional[torch.Tensor] = None,
    page_table_read: Optional[torch.Tensor] = None,
    ctx_position_offset: Optional[torch.Tensor] = None,
    embed_weight: Optional[torch.Tensor] = None,
    mask_row: Optional[torch.Tensor] = None,
) -> K31DSparkPostVerifyPrepared:
    """Exact PyTorch reference for :func:`k31_dspark_post_verify_prepare` (CPU & CUDA).

    Mutates ``ctx_len``, ``seq_lens_cuda``, and (when provided) ``page_table_read`` and
    ``ctx_position_offset`` in place identically to the Triton kernel.
    """
    num_gens = int(slots.shape[0])
    device = ctx_len.device
    use_block_tables = block_counts is not None and page_table_read is not None
    has_embed = embed_weight is not None and mask_row is not None
    if num_gens == 0:
        noise = (
            embed_weight.new_empty((0, block_size, embed_weight.shape[1])) if has_embed else None
        )
        return K31DSparkPostVerifyPrepared(
            bonus=torch.empty((0,), dtype=torch.int64, device=device),
            query_positions=torch.empty((0, block_size), dtype=torch.int64, device=device),
            ctx_positions_i32=torch.empty((0,), dtype=torch.int32, device=device),
            store_pages_i32=torch.empty((0,), dtype=torch.int32, device=device),
            store_offsets_i32=torch.empty((0,), dtype=torch.int32, device=device),
            store_mask=torch.empty((0,), dtype=torch.uint8, device=device),
            num_ctx=torch.empty((0,), dtype=torch.int64, device=device),
            gen_rows=torch.empty((0,), dtype=torch.int64, device=device),
            block_placement=K31GqaBlockPlacement(
                block_pages=torch.empty((0,), dtype=torch.int32, device=device),
                block_offsets=torch.empty((0,), dtype=torch.int32, device=device),
                seq_lens_after=torch.empty((0,), dtype=torch.int32, device=device),
                query_positions_i32=torch.empty((0,), dtype=torch.int32, device=device),
                direct_block_tables=use_block_tables,
            ),
            noise_embedding=noise,
        )

    nacc = num_accepted_tokens[:num_gens].to(torch.int64)
    slots_l = slots.to(torch.int64)
    is_dummy = slots_l == dummy_slot
    gen_rows = torch.arange(num_gens, dtype=torch.int64, device=device)

    old_len = torch.where(is_dummy, torch.zeros_like(slots_l), ctx_len[slots_l].to(torch.int64))
    bonus_idx = (nacc - 1).clamp_min(0).unsqueeze(1)
    bonus = accepted_tokens[:num_gens].gather(1, bonus_idx).squeeze(1).to(torch.int64)

    ctx_len_now = (old_len + nacc).clamp(max=max_ctx)
    new_len = torch.where(is_dummy, torch.zeros_like(ctx_len_now), ctx_len_now)

    j_block = torch.arange(block_size, dtype=torch.int64, device=device)
    j_width = torch.arange(width, dtype=torch.int64, device=device)
    query_positions = ctx_len_now.unsqueeze(1) + j_block.unsqueeze(0)
    query_positions_i32 = query_positions.reshape(-1).to(torch.int32)
    ctx_positions = old_len.unsqueeze(1) + j_width.unsqueeze(0)
    ctx_positions_i32 = ctx_positions.reshape(-1).to(torch.int32)

    max_pages = int(page_table.shape[1])
    max_p_idx = max(max_pages - 1, 0)
    if use_block_tables:
        cap = block_counts[:num_gens].to(torch.int64) * page_size
        valid_write = (j_width.unsqueeze(0) < nacc.unsqueeze(1)) & (
            ctx_positions < cap.unsqueeze(1)
        )
        col = torch.minimum(ctx_positions, (cap - 1).unsqueeze(1)).clamp_min(0)
        rows_for_store = gen_rows.unsqueeze(1).expand(-1, width).reshape(-1)
    else:
        valid_write = (j_width.unsqueeze(0) < nacc.unsqueeze(1)) & (ctx_positions < max_ctx)
        col = ctx_positions.clamp(min=0, max=max(max_ctx - 1, 0))
        rows_for_store = slots_l.unsqueeze(1).expand(-1, width).reshape(-1)

    col_flat = col.reshape(-1)
    page_pos = (col_flat // page_size).clamp(0, max_p_idx)
    store_pages_i32 = page_table[rows_for_store, page_pos].to(torch.int32)
    store_offsets_i32 = (col_flat % page_size).to(torch.int32)
    store_mask = valid_write.reshape(-1).to(torch.uint8)

    if ctx_position_offset is not None:
        dropped = (old_len + nacc - max_ctx).clamp_min(0)
        dropped = torch.where(is_dummy, torch.zeros_like(dropped), dropped)
        real_mask = ~is_dummy
        if bool(real_mask.any()):
            ctx_position_offset[slots_l[real_mask]] += dropped[real_mask]

    real_mask = ~is_dummy
    if bool(real_mask.any()):
        ctx_len[slots_l[real_mask]] = new_len[real_mask]
    ctx_len[dummy_slot] = 0

    if use_block_tables:
        assert base_pages is not None
        alloc_limit = (cap - block_size).clamp_min(0)
        num_ctx = torch.minimum(new_len, alloc_limit)
        base = base_pages[slots_l].to(torch.int64)
        rebase = torch.minimum(base, num_ctx // page_size)
        num_ctx = (num_ctx - base * page_size).clamp_min(0)
        p_idx = (
            torch.arange(max_pages, dtype=torch.int64, device=device).unsqueeze(0)
            + rebase.unsqueeze(1)
        ).clamp(max=max_p_idx)
        page_table_read[:num_gens] = page_table[:num_gens].gather(1, p_idx)
        active_block_tables = page_table_read[:num_gens]
    else:
        num_ctx = new_len
        active_block_tables = page_table.index_select(0, slots_l)

    seq_lens_cuda[:num_gens] = width
    seq_lens_after = (num_ctx + block_size).to(torch.int32)
    apos = num_ctx.unsqueeze(1) + j_block.unsqueeze(0)
    apage_idx = apos // page_size
    in_bounds = (apos >= 0) & (apage_idx < max_pages)
    safe_apage = apage_idx.clamp(0, max_p_idx)
    gpage = active_block_tables.gather(1, safe_apage).to(torch.int32)
    blk_pages = torch.where(in_bounds, gpage, torch.full_like(gpage, -1)).reshape(-1)
    blk_offsets = (apos % page_size).to(torch.int32).reshape(-1)

    noise_embedding: Optional[torch.Tensor] = None
    if has_embed:
        embed_vocab = embed_weight.shape[0]
        tok_ok = (bonus >= 0) & (bonus < embed_vocab)
        safe_tok = torch.where(tok_ok, bonus, torch.zeros_like(bonus))
        bonus_rows = embed_weight[safe_tok]
        bonus_rows = torch.where(tok_ok.unsqueeze(-1), bonus_rows, torch.zeros_like(bonus_rows))
        noise_embedding = mask_row.expand(num_gens, block_size, -1).clone()
        noise_embedding[:, 0, :] = bonus_rows

    return K31DSparkPostVerifyPrepared(
        bonus=bonus,
        query_positions=query_positions,
        ctx_positions_i32=ctx_positions_i32,
        store_pages_i32=store_pages_i32,
        store_offsets_i32=store_offsets_i32,
        store_mask=store_mask,
        num_ctx=num_ctx,
        gen_rows=gen_rows,
        block_placement=K31GqaBlockPlacement(
            block_pages=blk_pages,
            block_offsets=blk_offsets,
            seq_lens_after=seq_lens_after,
            query_positions_i32=query_positions_i32,
            direct_block_tables=use_block_tables,
        ),
        noise_embedding=noise_embedding,
    )


def k31_dspark_post_verify_prepare(
    num_accepted_tokens: torch.Tensor,
    accepted_tokens: torch.Tensor,
    slots: torch.Tensor,
    ctx_len: torch.Tensor,
    page_table: torch.Tensor,
    seq_lens_cuda: torch.Tensor,
    *,
    page_size: int,
    block_size: int,
    width: int,
    max_ctx: int,
    dummy_slot: int,
    block_counts: Optional[torch.Tensor] = None,
    base_pages: Optional[torch.Tensor] = None,
    page_table_read: Optional[torch.Tensor] = None,
    ctx_position_offset: Optional[torch.Tensor] = None,
    embed_weight: Optional[torch.Tensor] = None,
    mask_row: Optional[torch.Tensor] = None,
    token_projection: Optional[tuple[torch.Tensor, torch.Tensor, torch.Tensor]] = None,
) -> K31DSparkPostVerifyPrepared:
    """Single-launch generation-only post-verify bookkeeping for GQA DSpark.

    Runs :func:`_k31_dspark_post_verify_prepare_kernel` on CUDA when Triton is available and falls
    back to :func:`reference_dspark_post_verify_prepare` on CPU. Launch shapes depend only on host
    dimensions and nothing synchronizes with the host, so it is CUDA-graph capturable.

    Args:
        num_accepted_tokens: ``[>= B]`` int32/int64 accepted counts (generation-only slice).
        accepted_tokens: ``[>= B, >= width]`` int32/int64 accepted tokens, unit inner stride.
        slots: ``[B]`` int64 context slot per generation request (distinct for real requests;
            padding rows may share ``dummy_slot`` whose ``ctx_len[dummy_slot] == 0`` on entry).
        ctx_len: ``[num_slots]`` int64 persistent context lengths (updated in place).
        page_table: ``[>= B, max_pages]`` int32 managed block tables (when ``block_counts`` and
            ``page_table_read`` are given) or ``[num_slots, max_pages]`` int32 private page table.
        seq_lens_cuda: ``[>= B]`` int32/int64 attention sequence lengths (updated in place to
            ``width`` for rows ``0 .. B - 1``).
        page_size: Tokens per KV cache page (positive integer).
        block_size: Drafter block width (query tokens per request).
        width: Target verification tokens per request (``K + 1``).
        max_ctx: Context length ceiling.
        dummy_slot: Scratch slot index for padding rows (kept at length 0).
        block_counts: Optional ``[>= B]`` int64 page counts per batch row (managed pool mode).
        base_pages: Optional ``[num_slots]`` int64 base pages per slot (required in managed mode).
        page_table_read: Optional ``[>= B, max_pages]`` int32 rebased read view written in place.
        ctx_position_offset: Optional ``[num_slots]`` int64 unified draft cache position offsets
            (updated in place with overflow past ``max_ctx``).
        embed_weight: Optional ``[vocab, H]`` contiguous embedding table to build
            ``noise_embedding`` inside the same kernel launch.
        mask_row: Optional ``[H]`` contiguous mask embedding row matching ``embed_weight`` dtype.
    """
    if not (ctx_len.is_cuda and _TRITON_AVAILABLE):
        prepared = reference_dspark_post_verify_prepare(
            num_accepted_tokens,
            accepted_tokens,
            slots,
            ctx_len,
            page_table,
            seq_lens_cuda,
            page_size=page_size,
            block_size=block_size,
            width=width,
            max_ctx=max_ctx,
            dummy_slot=dummy_slot,
            block_counts=block_counts,
            base_pages=base_pages,
            page_table_read=page_table_read,
            ctx_position_offset=ctx_position_offset,
            embed_weight=embed_weight,
            mask_row=mask_row,
        )
        if token_projection is not None:
            table, mask_projection, out = token_projection
            ids = prepared.bonus.long()
            valid = (ids >= 0) & (ids < table.size(0))
            selected = table.index_select(0, ids.clamp(0, table.size(0) - 1))
            dest = out.view(ids.numel(), block_size, table.size(1))
            dest[:, 0].copy_(torch.where(valid[:, None], selected, 0.0))
            dest[:, 1:].copy_(mask_projection)
        return prepared

    num_gens = int(slots.shape[0])
    use_block_tables = block_counts is not None and page_table_read is not None
    has_embed = embed_weight is not None and mask_row is not None
    if num_gens == 0:
        return reference_dspark_post_verify_prepare(
            num_accepted_tokens,
            accepted_tokens,
            slots,
            ctx_len,
            page_table,
            seq_lens_cuda,
            page_size=page_size,
            block_size=block_size,
            width=width,
            max_ctx=max_ctx,
            dummy_slot=dummy_slot,
            block_counts=block_counts,
            base_pages=base_pages,
            page_table_read=page_table_read,
            ctx_position_offset=ctx_position_offset,
            embed_weight=embed_weight,
            mask_row=mask_row,
        )

    assert accepted_tokens.stride(-1) == 1 and page_table.stride(-1) == 1
    max_pages = int(page_table.shape[1])
    assert max_pages >= 1 and page_size >= 1 and block_size >= 1 and width >= 1
    if use_block_tables:
        assert base_pages is not None and page_table_read is not None
        assert page_table_read.stride(-1) == 1 and page_table_read.shape[1] == max_pages
    if has_embed:
        assert embed_weight is not None and mask_row is not None
        assert embed_weight.ndim == 2 and embed_weight.stride(1) == 1
        assert mask_row.ndim == 1 and mask_row.stride(0) == 1
        assert mask_row.shape[0] == embed_weight.shape[1]
        assert mask_row.dtype == embed_weight.dtype

    device = ctx_len.device
    bonus = torch.empty((num_gens,), dtype=torch.int64, device=device)
    query_positions = torch.empty((num_gens, block_size), dtype=torch.int64, device=device)
    query_positions_i32 = torch.empty((num_gens * block_size,), dtype=torch.int32, device=device)
    ctx_positions_i32 = torch.empty((num_gens * width,), dtype=torch.int32, device=device)
    store_pages_i32 = torch.empty((num_gens * width,), dtype=torch.int32, device=device)
    store_offsets_i32 = torch.empty((num_gens * width,), dtype=torch.int32, device=device)
    store_mask = torch.empty((num_gens * width,), dtype=torch.uint8, device=device)
    num_ctx = torch.empty((num_gens,), dtype=torch.int64, device=device)
    gen_rows = torch.empty((num_gens,), dtype=torch.int64, device=device)
    blk_pages = torch.empty((num_gens * block_size,), dtype=torch.int32, device=device)
    blk_offsets = torch.empty((num_gens * block_size,), dtype=torch.int32, device=device)
    blk_seq_lens = torch.empty((num_gens,), dtype=torch.int32, device=device)

    if has_embed:
        assert embed_weight is not None and mask_row is not None
        hidden_size = int(embed_weight.shape[1])
        embed_vocab = int(embed_weight.shape[0])
        stride_embed = int(embed_weight.stride(0))
        noise_embedding: Optional[torch.Tensor] = torch.empty(
            (num_gens, block_size, hidden_size), dtype=embed_weight.dtype, device=device
        )
        emb_arg = embed_weight
        mask_row_arg = mask_row
        noise_arg = noise_embedding
    else:
        hidden_size = 0
        embed_vocab = 0
        stride_embed = 0
        noise_embedding = None
        emb_arg = ctx_len
        mask_row_arg = ctx_len
        noise_arg = ctx_len

    qkv_width = 0
    saved_qkv = mask_qkv = qkv_arg = ctx_len
    if token_projection is not None:
        saved_qkv, mask_qkv, qkv_arg = token_projection
        if (
            not has_embed
            or saved_qkv.shape != (embed_vocab, 512)
            or not saved_qkv.is_contiguous()
            or mask_qkv.shape != (512,)
            or not mask_qkv.is_contiguous()
            or qkv_arg.shape != (num_gens * block_size, 512)
            or not qkv_arg.is_contiguous()
        ):
            raise ValueError(
                "First-layer draft projections require contiguous 512-column rows per embedding"
            )
        qkv_width = 512

    pos_off_arg = ctx_position_offset if ctx_position_offset is not None else ctx_len
    base_arg = base_pages if use_block_tables and base_pages is not None else ctx_len
    counts_arg = block_counts if use_block_tables and block_counts is not None else ctx_len
    read_arg = page_table_read if use_block_tables and page_table_read is not None else page_table
    stride_read = int(read_arg.stride(0))

    block_w = _next_power_of_two(max(width, block_size))
    tiles_p = (max_pages + _REBASE_BLOCK_P - 1) // _REBASE_BLOCK_P if use_block_tables else 1
    tiles_h = (hidden_size + _EMBED_BLOCK_H - 1) // _EMBED_BLOCK_H if has_embed else 1
    max_tiles = max(1, min(_MAX_PREP_TILES, _TARGET_PREP_CTAS // max(num_gens, 1)))
    num_tiles = max(1, min(max(tiles_p, tiles_h), max_tiles))
    _k31_dspark_post_verify_prepare_kernel[(num_gens, num_tiles)](
        num_accepted_tokens,
        accepted_tokens,
        int(accepted_tokens.stride(0)),
        slots,
        ctx_len,
        pos_off_arg,
        base_arg,
        counts_arg,
        page_table,
        int(page_table.stride(0)),
        read_arg,
        stride_read,
        max_pages,
        seq_lens_cuda,
        emb_arg,
        stride_embed,
        mask_row_arg,
        embed_vocab,
        hidden_size,
        bonus,
        query_positions,
        query_positions_i32,
        ctx_positions_i32,
        store_pages_i32,
        store_offsets_i32,
        store_mask,
        num_ctx,
        gen_rows,
        blk_pages,
        blk_offsets,
        blk_seq_lens,
        noise_arg,
        saved_qkv,
        mask_qkv,
        qkv_arg,
        qkv_width,
        int(max_ctx),
        int(dummy_slot),
        int(num_tiles),
        PAGE_SIZE=int(page_size),
        BLOCK_SIZE=int(block_size),
        WIDTH=int(width),
        BLOCK_W=block_w,
        BLOCK_P=_REBASE_BLOCK_P,
        BLOCK_H=_EMBED_BLOCK_H,
        USE_BLOCK_TABLES=use_block_tables,
        HAS_POS_OFFSET=ctx_position_offset is not None,
        HAS_EMBED=has_embed,
        num_warps=8,
    )

    return K31DSparkPostVerifyPrepared(
        bonus=bonus,
        query_positions=query_positions,
        ctx_positions_i32=ctx_positions_i32,
        store_pages_i32=store_pages_i32,
        store_offsets_i32=store_offsets_i32,
        store_mask=store_mask,
        num_ctx=num_ctx,
        gen_rows=gen_rows,
        block_placement=K31GqaBlockPlacement(
            block_pages=blk_pages,
            block_offsets=blk_offsets,
            seq_lens_after=blk_seq_lens,
            query_positions_i32=query_positions_i32,
            direct_block_tables=use_block_tables,
        ),
        noise_embedding=noise_embedding,
    )


__all__ = [
    "K31DSparkPostVerifyPrepared",
    "K31GqaBlockPlacement",
    "k31_dspark_post_verify_prepare",
    "reference_dspark_post_verify_prepare",
]
