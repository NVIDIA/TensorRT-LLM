# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""DFlash rejection verify: the sampler's tail, the forced override and the step's bookkeeping in one launch.

On a rejection-sampled step (sampled drafts, ``SpecWorkerBase._sample_and_accept_draft_tokens_rejection``)
the built-in path spends about 30 launches on integers after ``chain_speculative_sampling``:

* the sampler's tail: ``emitted + 1``, the draft tokens copied over the accepted row
  (forced acceptance), the accepted tokens and counts copied into the step's tensors;
* ``_apply_force_accepted_tokens``: the counter bump, the pool index hash, the draw, the
  compare, the cast, the add, the clamp and the copy;
* the bookkeeping ``dflash_verify_fold`` writes on a strict step (``_seq_lens_cuda``'s
  saved copy, the KV-length rewind and ``kv_lens_cuda += 1``, the bonus token, the
  drafter's positions and embedding ids).

This entry takes the sampler's own outputs (the accepted rows and ``emitted + 1``) and
writes all of the above in one single-program launch, each value after the count it
uses. Integer copies plus the override's one fp32 comparison, so every output is bitwise
the built-in one. Generation-only uniform verify blocks, as ``dflash_verify_fold``.
"""

from __future__ import annotations

from typing import Optional

import torch
import triton
import triton.language as tl

from tensorrt_llm._torch._experimental.modeling_v2.catalog._op import Arch, OpWrapper

from .dflash_accept import COUNTER_STRIDE, FORCE_FIXED, FORCE_FRACTIONAL, FORCE_NONE, SLOT_STRIDE
from .dflash_verify_fold import MAX_REQUESTS, SEQ_BLOCK, VerifyFold


@triton.jit
def _rejection_verify_fold_kernel(
    chain_ptr,
    chain_row_stride,
    given_ptr,
    draft_ptr,
    draft_row_stride,
    accepted_ptr,
    num_accepted_ptr,
    pool_ptr,
    counter_ptr,
    num_gens,
    base_total,
    max_total,
    frac,
    slots_ptr,
    ctx_len_ptr,
    max_ctx,
    kv_lens_ptr,
    seq_lens_ptr,
    seq_lens_copy_ptr,
    seq_lens_numel,
    rewind_ptr,
    gen_rows_ptr,
    bonus_ptr,
    num_accepted_long_ptr,
    query_positions_ptr,
    ctx_positions_ptr,
    offsets_ptr,
    embed_ids_ptr,
    noise_ids_ptr,
    mask_token_id,
    block_size,
    K: tl.constexpr,
    BLOCK: tl.constexpr,
    QBLOCK: tl.constexpr,
    GBLOCK: tl.constexpr,
    FORCE: tl.constexpr,
    COPY_DRAFTS: tl.constexpr,
    COUNTER_STRIDE: tl.constexpr,
    SLOT_STRIDE: tl.constexpr,
    POOL_MASK: tl.constexpr,
    BUMP_KV_LENS: tl.constexpr,
    COPY_SEQ_LENS: tl.constexpr,
    SEQ_BLOCK: tl.constexpr,
):
    """One program; the requests are the rows of one ``[GBLOCK, K + 1]`` tile."""
    cols = tl.arange(0, BLOCK)
    qcols = tl.arange(0, QBLOCK)
    rows = tl.arange(0, GBLOCK)
    row_width = K + 1
    live = rows < num_gens
    in_row = cols < row_width
    tile = live[:, None] & in_row[None, :]
    qtile = live[:, None] & (qcols < block_size)[None, :]
    mask_id = tl.zeros([], dtype=tl.int64) + mask_token_id
    if COPY_SEQ_LENS:
        for start in range(0, seq_lens_numel, SEQ_BLOCK):
            idx = start + tl.arange(0, SEQ_BLOCK)
            keep = idx < seq_lens_numel
            tl.store(seq_lens_copy_ptr + idx, tl.load(seq_lens_ptr + idx, mask=keep), mask=keep)
    tl.store(offsets_ptr + cols, cols.to(tl.int64), mask=in_row)
    tokens32 = tl.load(
        chain_ptr + rows[:, None] * chain_row_stride + cols[None, :], mask=tile, other=0
    ).to(tl.int32)
    if COPY_DRAFTS:
        past = (cols >= 1)[None, :]
        drafts = tl.load(
            draft_ptr + rows[:, None] * draft_row_stride + cols[None, :] - 1,
            mask=tile & past,
            other=0,
        )
        tokens32 = tl.where(past, drafts.to(tl.int32), tokens32)
    tl.store(accepted_ptr + rows[:, None] * row_width + cols[None, :], tokens32, mask=tile)
    if FORCE == 0:
        accepted = tl.load(given_ptr + rows, mask=live, other=1).to(tl.int32)
    elif FORCE == 1:
        accepted = tl.zeros([GBLOCK], dtype=tl.int32) + base_total
    else:
        # _apply_force_accepted_tokens' one bump per call; every lane reads the counter before any lane writes it.
        counter = tl.load(counter_ptr).to(tl.int64) + 1
        tl.debug_barrier()
        tl.store(counter_ptr, counter)
        index = (counter * COUNTER_STRIDE + rows.to(tl.int64) * SLOT_STRIDE) & POOL_MASK
        draw = tl.load(pool_ptr + index, mask=live, other=1.0)
        accepted = tl.minimum(base_total + (draw < frac).to(tl.int32), max_total)
    accepted = accepted.to(tl.int32)
    tl.store(num_accepted_ptr + rows, accepted, mask=live)
    tl.store(rewind_ptr + rows, 1 - accepted, mask=live)
    if BUMP_KV_LENS:
        tl.store(kv_lens_ptr + rows, tl.load(kv_lens_ptr + rows, mask=live) + 1, mask=live)
    tl.store(gen_rows_ptr + rows, rows.to(tl.int64), mask=live)
    bonus_index = tl.maximum(accepted - 1, 0)
    bonus = tl.sum(
        tl.where(tile & (cols[None, :] == bonus_index[:, None]), tokens32, 0), axis=1
    ).to(tl.int64)
    tl.store(bonus_ptr + rows, bonus, mask=live)
    accepted64 = accepted.to(tl.int64)
    tl.store(num_accepted_long_ptr + rows, accepted64, mask=live)
    slot = tl.load(slots_ptr + rows, mask=live, other=0)
    ctx_len = tl.load(ctx_len_ptr + slot, mask=live, other=0).to(tl.int64)
    ctx_now = tl.minimum(ctx_len + accepted64, max_ctx)
    tl.store(
        query_positions_ptr + rows[:, None] * block_size + qcols[None, :],
        ctx_now[:, None] + qcols[None, :].to(tl.int64),
        mask=qtile,
    )
    tl.store(
        ctx_positions_ptr + rows[:, None] * row_width + cols[None, :],
        ctx_len[:, None] + cols[None, :].to(tl.int64),
        mask=tile,
    )
    tl.store(embed_ids_ptr + rows, bonus, mask=live)
    tl.store(
        noise_ids_ptr + rows[:, None] * block_size + qcols[None, :],
        tl.where(qcols[None, :] == 0, bonus[:, None], mask_id),
        mask=qtile,
    )
    tl.store(embed_ids_ptr + num_gens, mask_id)


class RejectionVerifyFold(OpWrapper):
    """The rejection sampler's tail + ``_apply_force_accepted_tokens`` + ``dflash_verify_fold``'s bookkeeping.

    Inputs: the sampler's ``[g, K + 1]`` accepted rows (``chain_tokens``) and ``[g]`` counts
    ``emitted + 1`` (``given_counts``), the ``[g, K]`` int32 drafts it was given, whether the
    built-in copies the drafts over the row (``copy_drafts``: a nonzero forced rate), the
    forced-acceptance plan (``FusedAcceptDFlashWorker._force_plan``), then
    ``dflash_verify_fold``'s worker buffers. Returns a ``VerifyFold``; bumps ``counter`` under
    ``FORCE_FRACTIONAL`` and ``kv_lens`` in place.
    """

    ARCHS = frozenset({Arch.SM_103})

    note = """
    Metadata consumed: as ``dflash_verify_fold`` (``_batch_to_slot`` / ``_ctx_len`` read,
    ``kv_lens_cuda`` read-modify-write, ``_seq_lens_cuda`` read). One Triton program (grid 1,
    1 warp) with the requests (up to ``MAX_REQUESTS``) as the rows of one tile; JIT-compiled per
    (K, block, request tile, force mode, draft copy, buffer flags).

    Call site: ``SpecLoopFoldDFlashWorker._sample_and_accept_draft_tokens_rejection_mk``
    (``MUSESPARK_OPEN_TEP8_MK_REJECTION_FOLD``), right after ``rejection_sampling_one_model``.

    Numerics: integer results, bitwise the built-in chain (the reference), including the
    fractional override's fp32 ``pool[i] < frac`` and its counter progression.

    Hard limits
      K <= 63; block_size <= 64; the pool length is a power of two.
    """

    def __call__(
        self,
        chain_tokens: torch.Tensor,
        given_counts: torch.Tensor,
        draft_tokens: torch.Tensor,
        copy_drafts: bool,
        force_mode: int,
        base_total: int,
        max_total: int,
        frac: float,
        pool: Optional[torch.Tensor],
        counter: Optional[torch.Tensor],
        slots: torch.Tensor,
        ctx_len: torch.Tensor,
        max_ctx: int,
        block_size: int,
        mask_token_id: int,
        kv_lens: Optional[torch.Tensor],
        seq_lens: Optional[torch.Tensor],
    ) -> VerifyFold:
        num_gens, k = draft_tokens.shape
        device = chain_tokens.device
        i32, i64 = torch.int32, torch.int64
        out = VerifyFold(
            accepted=torch.empty((num_gens, k + 1), dtype=i32, device=device),
            num_accepted=torch.empty((num_gens,), dtype=i32, device=device),
            rewind=torch.empty((num_gens,), dtype=i32, device=device),
            gen_rows=torch.empty((num_gens,), dtype=i64, device=device),
            bonus=torch.empty((num_gens,), dtype=i64, device=device),
            num_accepted_long=torch.empty((num_gens,), dtype=i64, device=device),
            query_positions=torch.empty((num_gens, block_size), dtype=i64, device=device),
            ctx_positions=torch.empty((num_gens, k + 1), dtype=i64, device=device),
            offsets=torch.empty((k + 1,), dtype=i64, device=device),
            embed_ids=torch.empty((num_gens + 1,), dtype=i64, device=device),
            noise_ids=torch.empty((num_gens, block_size), dtype=i64, device=device),
            seq_lens_copy=None if seq_lens is None else torch.empty_like(seq_lens),
        )
        fractional = force_mode == FORCE_FRACTIONAL
        dummy = out.num_accepted
        _rejection_verify_fold_kernel[(1,)](
            chain_tokens,
            chain_tokens.stride(0),
            given_counts,
            draft_tokens,
            draft_tokens.stride(0),
            out.accepted,
            out.num_accepted,
            pool if fractional else dummy,
            counter if fractional else dummy,
            num_gens,
            base_total,
            max_total,
            frac,
            slots,
            ctx_len,
            max_ctx,
            dummy if kv_lens is None else kv_lens,
            dummy if seq_lens is None else seq_lens,
            dummy if seq_lens is None else out.seq_lens_copy,
            0 if seq_lens is None else seq_lens.numel(),
            out.rewind,
            out.gen_rows,
            out.bonus,
            out.num_accepted_long,
            out.query_positions,
            out.ctx_positions,
            out.offsets,
            out.embed_ids,
            out.noise_ids,
            mask_token_id,
            block_size,
            K=k,
            BLOCK=triton.next_power_of_2(k + 1),
            QBLOCK=triton.next_power_of_2(block_size),
            FORCE=force_mode,
            COPY_DRAFTS=bool(copy_drafts),
            COUNTER_STRIDE=COUNTER_STRIDE,
            SLOT_STRIDE=SLOT_STRIDE,
            POOL_MASK=(pool.numel() - 1) if fractional else 0,
            BUMP_KV_LENS=kv_lens is not None,
            COPY_SEQ_LENS=seq_lens is not None,
            SEQ_BLOCK=SEQ_BLOCK,
            GBLOCK=triton.next_power_of_2(num_gens),
            num_warps=1,
        )
        return out

    def reference(
        self,
        chain_tokens: torch.Tensor,
        given_counts: torch.Tensor,
        draft_tokens: torch.Tensor,
        copy_drafts: bool,
        force_mode: int,
        base_total: int,
        max_total: int,
        frac: float,
        pool: Optional[torch.Tensor],
        counter: Optional[torch.Tensor],
        slots: torch.Tensor,
        ctx_len: torch.Tensor,
        max_ctx: int,
        block_size: int,
        mask_token_id: int,
        kv_lens: Optional[torch.Tensor],
        seq_lens: Optional[torch.Tensor],
    ) -> VerifyFold:
        """The built-in statements on a generation-only block: the tail of
        ``_sample_and_accept_draft_tokens_rejection`` after ``rejection_sampling_one_model``,
        ``_apply_force_accepted_tokens``' branches, then ``dflash_verify_fold.reference``'s
        bookkeeping lines. Bumps ``counter`` and ``kv_lens`` in place like the op; mutates
        ``chain_tokens`` under ``copy_drafts`` as the built-in does."""
        num_contexts = 0
        num_gens, runtime_draft_len = draft_tokens.shape
        batch_size = num_gens
        device = chain_tokens.device
        gen_accepted, gen_num_accepted = chain_tokens, given_counts
        accepted_tokens = torch.empty(
            (batch_size, runtime_draft_len + 1), dtype=torch.int, device=device
        )
        num_accepted_tokens = torch.ones(batch_size, dtype=torch.int, device=device)
        if copy_drafts:
            gen_accepted[:, 1 : runtime_draft_len + 1].copy_(draft_tokens.to(torch.int32))
        accepted_tokens[num_contexts:] = gen_accepted
        num_accepted_tokens[num_contexts:] = gen_num_accepted
        if force_mode == FORCE_FRACTIONAL:
            counter += 1
            slot_ids = torch.arange(num_gens, device=device, dtype=torch.int64)
            indices = (counter * COUNTER_STRIDE + slot_ids * SLOT_STRIDE) & (pool.numel() - 1)
            rand = pool[indices]
            extra = (rand < frac).to(num_accepted_tokens.dtype)
            num_accepted_tokens[num_contexts:] = (base_total + extra).clamp_(max=max_total)
        elif force_mode == FORCE_FIXED:
            num_accepted_tokens[num_contexts:] = base_total
        seq_lens_copy = None if seq_lens is None else seq_lens.clone()
        rewind = 1 - num_accepted_tokens[num_contexts:batch_size]
        if kv_lens is not None:
            kv_lens[num_contexts:batch_size] += 1
        gen_num_accepted = num_accepted_tokens[num_contexts : num_contexts + num_gens]
        gen_accepted_tokens = accepted_tokens[num_contexts : num_contexts + num_gens, :]
        gen_rows_out = torch.arange(
            num_contexts, num_contexts + num_gens, dtype=torch.long, device=device
        )
        bonus_idx = (gen_num_accepted - 1).clamp_min(0).long().unsqueeze(1)
        bonus = gen_accepted_tokens.gather(1, bonus_idx).squeeze(1).long()
        ctx_len_gen = ctx_len[slots[:num_gens]]
        j_block = torch.arange(block_size, dtype=torch.long, device=device)
        offsets_kp1 = torch.arange(runtime_draft_len + 1, dtype=torch.long, device=device)
        ctx_len_now = (ctx_len_gen + gen_num_accepted.long()).clamp_(max=max_ctx)
        query_position_ids = ctx_len_now.unsqueeze(1) + j_block.unsqueeze(0)
        ctx_position_ids = ctx_len_gen.unsqueeze(1) + offsets_kp1.unsqueeze(0)
        mask_tok = torch.full((1,), int(mask_token_id), dtype=torch.long, device=device)
        embed_ids = torch.cat([bonus, mask_tok], dim=0)
        noise_ids = mask_tok.expand(num_gens, block_size).clone()
        noise_ids[:, 0] = bonus
        return VerifyFold(
            accepted=accepted_tokens,
            num_accepted=num_accepted_tokens,
            rewind=rewind,
            gen_rows=gen_rows_out,
            bonus=bonus,
            num_accepted_long=gen_num_accepted.long(),
            query_positions=query_position_ids.long(),
            ctx_positions=ctx_position_ids,
            offsets=offsets_kp1,
            embed_ids=embed_ids,
            noise_ids=noise_ids,
            seq_lens_copy=seq_lens_copy,
        )

    def is_valid(
        self,
        chain_tokens: torch.Tensor,
        given_counts: torch.Tensor,
        draft_tokens: torch.Tensor,
        copy_drafts: bool,
        force_mode: int,
        base_total: int,
        max_total: int,
        frac: float,
        pool: Optional[torch.Tensor],
        counter: Optional[torch.Tensor],
        slots: torch.Tensor,
        ctx_len: torch.Tensor,
        max_ctx: int,
        block_size: int,
        mask_token_id: int,
        kv_lens: Optional[torch.Tensor],
        seq_lens: Optional[torch.Tensor],
    ) -> None:
        assert draft_tokens.dim() == 2 and draft_tokens.stride(-1) == 1
        assert not draft_tokens.dtype.is_floating_point
        num_gens, k = draft_tokens.shape
        assert 1 <= num_gens <= MAX_REQUESTS, f"1..{MAX_REQUESTS} requests, got {num_gens}"
        assert 1 <= k <= 63, f"K must be in [1, 63], got {k}"
        assert 1 <= block_size <= 64, f"block_size must be in [1, 64], got {block_size}"
        assert chain_tokens.dim() == 2 and tuple(chain_tokens.shape) == (num_gens, k + 1)
        assert chain_tokens.stride(-1) == 1 and not chain_tokens.dtype.is_floating_point
        assert given_counts.dim() == 1 and given_counts.numel() == num_gens
        assert given_counts.is_contiguous() and not given_counts.dtype.is_floating_point
        assert force_mode in (FORCE_NONE, FORCE_FIXED, FORCE_FRACTIONAL)
        assert slots.dtype == torch.int64 and slots.numel() >= num_gens and slots.is_contiguous()
        assert ctx_len.dtype == torch.int64 and ctx_len.is_contiguous()
        if kv_lens is not None:
            assert (
                kv_lens.dtype == torch.int32
                and kv_lens.numel() >= num_gens
                and kv_lens.is_contiguous()
            )
        if seq_lens is not None:
            assert seq_lens.is_contiguous(), "seq_lens is copied as a flat buffer"
        if force_mode == FORCE_FRACTIONAL:
            assert pool is not None and pool.dtype == torch.float32 and pool.dim() == 1
            assert pool.numel() & (pool.numel() - 1) == 0, "the pool length must be a power of two"
            assert counter is not None and counter.dtype == torch.int64 and counter.numel() == 1


rejection_verify_fold = RejectionVerifyFold()


@triton.jit
def _kv_rewind_kernel(kv_lens_ptr, rewind_ptr, n, BLOCK: tl.constexpr):
    idx = tl.arange(0, BLOCK)
    keep = idx < n
    kv = tl.load(kv_lens_ptr + idx, mask=keep) - tl.load(rewind_ptr + idx, mask=keep)
    tl.store(kv_lens_ptr + idx, tl.maximum(kv, 0), mask=keep)


def kv_rewind_(kv_lens: torch.Tensor, rewind: torch.Tensor) -> None:
    """``kv_lens -= rewind; kv_lens.clamp_(min=0)`` (int32, ``[n]`` each) in one launch."""
    n = kv_lens.numel()
    _kv_rewind_kernel[(1,)](
        kv_lens, rewind, n, BLOCK=triton.next_power_of_2(max(n, 1)), num_warps=1
    )


@triton.jit
def _next_new_tokens_kernel(
    accepted_ptr,
    acc_rows,
    acc_cols,
    acc_row_stride,
    acc_col_stride,
    batch_indices_ptr,
    num_accepted_ptr,
    drafts_ptr,
    drafts_row_stride,
    out_ptr,
    KD: tl.constexpr,
    BLOCK: tl.constexpr,
):
    g = tl.program_id(0)
    row = tl.load(batch_indices_ptr + g).to(tl.int64)
    row = tl.where(row < 0, row + acc_rows, row)
    col = tl.load(num_accepted_ptr + g).to(tl.int64) - 1
    col = tl.where(col < 0, col + acc_cols, col)
    first = tl.load(accepted_ptr + row * acc_row_stride + col * acc_col_stride)
    cols = tl.arange(0, BLOCK)
    drafts = tl.load(drafts_ptr + g * drafts_row_stride + cols, mask=cols < KD, other=0)
    dtype = out_ptr.dtype.element_ty
    tl.store(out_ptr + g * (KD + 1), first.to(dtype))
    tl.store(out_ptr + g * (KD + 1) + 1 + cols, drafts.to(dtype), mask=cols < KD)


def next_new_tokens(
    accepted_tokens: torch.Tensor,
    batch_indices: torch.Tensor,
    num_accepted_tokens: torch.Tensor,
    next_draft_tokens: torch.Tensor,
) -> torch.Tensor:
    """``torch.concat([accepted_tokens[batch_indices, num_accepted_tokens - 1].unsqueeze(1), next_draft_tokens], 1)``
    (``SpecWorkerBase._prepare_next_new_tokens``) in one launch; ``batch_indices`` and ``num_accepted_tokens`` are
    ``[g]``, ``next_draft_tokens`` ``[g, KD]`` with unit column stride."""
    g, kd = next_draft_tokens.shape
    out = torch.empty(
        (g, kd + 1),
        dtype=torch.promote_types(accepted_tokens.dtype, next_draft_tokens.dtype),
        device=next_draft_tokens.device,
    )
    _next_new_tokens_kernel[(g,)](
        accepted_tokens,
        accepted_tokens.shape[0],
        accepted_tokens.shape[1],
        accepted_tokens.stride(0),
        accepted_tokens.stride(1),
        batch_indices,
        num_accepted_tokens,
        next_draft_tokens,
        next_draft_tokens.stride(0),
        out,
        KD=kd,
        BLOCK=triton.next_power_of_2(max(kd, 1)),
        num_warps=1,
    )
    return out
