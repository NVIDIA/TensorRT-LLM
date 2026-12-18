# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""DFlash verify: acceptance, the forced override and the step's integer bookkeeping in one launch.

The sm103 TEP target's ``ops/spec/dflash_verify_fold`` (the design and its reference, adopted) for this target's
DFlash worker (``speculative/dflash.py`` at the served tree: the in-place windowed drafter arena, the context hoist),
with every request in one vectorized program instead of a loop over the requests (the TEP entry runs one request per
loop iteration: a chain of dependent loads per request). The built-in statements it replaces, in the served order
(``DFlashWorker._forward_impl`` on a generation-only verify step, no context rows):

* ``_sample_and_accept_draft_tokens_base`` after the sampler: strict acceptance (``1 + cumprod(draft == target).sum``),
  ``accepted_tokens[:, :K + 1] = target``, the forced override (``TLLM_SPEC_DECODE_FORCE_NUM_ACCEPTED_TOKENS``: the
  counter bump, the pool draw ``pool[(counter * 6007 + g * 1009) & (n - 1)] < frac``, ``min(base + draw, K + 1)``);
* ``_prepare_attn_metadata_for_dflash``: the clone of ``_seq_lens_cuda``;
* ``_prepare_kv_for_draft_forward``: ``1 - num_accepted`` (the rewind) and ``kv_lens_cuda[:g] += 1``;
* ``prepare_1st_drafter_inputs``: ``arange(g)``, the bonus token, ``_ctx_len[slots]``, the query positions
  ``min(ctx_len + accepted, max_ctx) + j``, the context positions ``ctx_len + c``, ``arange(K + 1)``, the embedding ids
  ``[bonus..., mask]``, ``accepted.long()``, and the store's indices: the physical columns
  ``ctx_len - ctx_base + c`` (or ``ctx_len + c``) clamped to ``col_max``, the write mask ``c < accepted``, the slot of
  every stored row and its storage column (plus the in-place window offset ``_ctx_off[slot]``).

Integer arithmetic plus the override's one FP32 comparison: every output is bitwise the built-in one. Each value is
written after the value it derives from exists; nothing reads ``_ctx_len``, ``_ctx_base`` or ``_ctx_off`` after a
write (the kernel writes none of them).
"""

from __future__ import annotations

from typing import NamedTuple, Optional

import torch
import triton
import triton.language as tl

from tensorrt_llm._torch._experimental.modeling_v2.catalog._op import Arch, OpWrapper

#: Forced-acceptance modes (as the TEP ``dflash_accept``): none, a fixed count, a fractional rate.
FORCE_NONE, FORCE_FIXED, FORCE_FRACTIONAL = 0, 1, 2
#: The built-in pool hash strides (``speculative/interface.py`` ``_FORCE_ACCEPT_RNG_COUNTER_STRIDE`` /
#: ``_SLOT_STRIDE``).
COUNTER_STRIDE, SLOT_STRIDE = 6007, 1009
#: Requests one launch takes (one vectorized program).
MAX_REQUESTS = 64
#: Elements of ``_seq_lens_cuda`` copied per loop iteration.
SEQ_BLOCK = 128


class VerifyFold(NamedTuple):
    """What one launch writes (``g`` requests, ``K`` drafts, drafter block ``B``)."""

    accepted: torch.Tensor  #: [g, K + 1] int32, the built-in ``accepted_tokens``
    num_accepted: torch.Tensor  #: [g] int32, ``num_accepted_tokens``
    rewind: torch.Tensor  #: [g] int32, ``1 - num_accepted`` (``_kv_rewind_amount``)
    gen_rows: torch.Tensor  #: [g] int64, ``arange(g)``
    bonus: torch.Tensor  #: [g] int64, the last accepted token
    num_accepted_long: torch.Tensor  #: [g] int64
    query_positions: torch.Tensor  #: [g, B] int64
    ctx_positions: torch.Tensor  #: [g, K + 1] int64, ``ctx_len[slot] + c``
    offsets: torch.Tensor  #: [K + 1] int64
    embed_ids: torch.Tensor  #: [g + 1] int64, ``[bonus..., mask_token_id]``
    write_mask: torch.Tensor  #: [g, K + 1] bool, ``c < num_accepted``
    slot_flat: torch.Tensor  #: [g * (K + 1)] int64, each stored row's slot
    col_flat: torch.Tensor  #: [g * (K + 1)] int64, each stored row's storage column
    seq_lens_copy: Optional[torch.Tensor]  #: ``_seq_lens_cuda``'s saved copy


# Integer arguments that change with the batch or the step are not specialized: one build serves every CUDA-graph batch
# size (the build happens at the first eager call, never inside a capture: ``kernels/step_fold``).
@triton.jit(
    do_not_specialize=[
        "draft_row_stride",
        "num_gens",
        "base_total",
        "max_total",
        "max_ctx",
        "col_max",
        "seq_lens_numel",
        "mask_token_id",
        "block_size",
    ]
)
def _d8_verify_fold_kernel(
    target_ptr,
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
    ctx_base_ptr,
    ctx_off_ptr,
    max_ctx,
    col_max,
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
    write_mask_ptr,
    slot_flat_ptr,
    col_flat_ptr,
    mask_token_id,
    block_size,
    K: tl.constexpr,
    BLOCK_G: tl.constexpr,
    BLOCK_C: tl.constexpr,
    BLOCK_Q: tl.constexpr,
    FORCE: tl.constexpr,
    COUNTER_STRIDE: tl.constexpr,
    SLOT_STRIDE: tl.constexpr,
    POOL_MASK: tl.constexpr,
    HAS_BASE: tl.constexpr,
    HAS_OFF: tl.constexpr,
    BUMP_KV_LENS: tl.constexpr,
    COPY_SEQ_LENS: tl.constexpr,
    SEQ_BLOCK: tl.constexpr,
):
    g = tl.arange(0, BLOCK_G)
    c = tl.arange(0, BLOCK_C)
    q = tl.arange(0, BLOCK_Q)
    in_g = g < num_gens
    row_w = K + 1
    in_row = in_g[:, None] & (c[None, :] < row_w)
    g64 = g.to(tl.int64)
    c64 = c.to(tl.int64)
    # _prepare_attn_metadata_for_dflash: the clone of _seq_lens_cuda (a graph input, read only).
    if COPY_SEQ_LENS:
        for start in range(0, seq_lens_numel, SEQ_BLOCK):
            idx = start + tl.arange(0, SEQ_BLOCK)
            keep = idx < seq_lens_numel
            tl.store(seq_lens_copy_ptr + idx, tl.load(seq_lens_ptr + idx, mask=keep), mask=keep)
    # --- acceptance -------------------------------------------------------------------------------------------------
    tokens = tl.load(target_ptr + g64[:, None] * row_w + c64[None, :], mask=in_row, other=0)
    tokens32 = tokens.to(tl.int32)
    tl.store(accepted_ptr + g64[:, None] * row_w + c64[None, :], tokens32, mask=in_row)
    if FORCE == 0:
        in_draft = in_g[:, None] & (c[None, :] < K)
        drafts = tl.load(
            draft_ptr + g64[:, None] * draft_row_stride + c64[None, :], mask=in_draft, other=0
        )
        mismatch = in_draft & (drafts.to(tl.int64) != tokens.to(tl.int64))
        accepted = tl.min(tl.where(mismatch, c[None, :], K), axis=1) + 1
    elif FORCE == 1:
        accepted = tl.zeros([BLOCK_G], dtype=tl.int32) + base_total
    else:
        # One bump per call, before any request's draw (the built-in counter += 1, then the hash).
        counter = tl.load(counter_ptr).to(tl.int64) + 1
        tl.debug_barrier()  # every thread has read the counter before it is written
        tl.store(counter_ptr, counter)
        index = (counter * COUNTER_STRIDE + g64 * SLOT_STRIDE) & POOL_MASK
        draw = tl.load(pool_ptr + index, mask=in_g, other=1.0)
        accepted = tl.minimum(base_total + (draw < frac).to(tl.int32), max_total)
    accepted = accepted.to(tl.int32)
    tl.store(num_accepted_ptr + g, accepted, mask=in_g)
    # --- _prepare_kv_for_draft_forward ------------------------------------------------------------------------------
    tl.store(rewind_ptr + g, 1 - accepted, mask=in_g)
    if BUMP_KV_LENS:
        kv = tl.load(kv_lens_ptr + g, mask=in_g, other=0)
        tl.store(kv_lens_ptr + g, kv + 1, mask=in_g)
    # --- prepare_1st_drafter_inputs: the values before the store ------------------------------------------------------
    tl.store(gen_rows_ptr + g, g64, mask=in_g)
    bonus_index = tl.maximum(accepted - 1, 0)
    bonus = tl.sum(tl.where(in_row & (c[None, :] == bonus_index[:, None]), tokens32, 0), axis=1).to(
        tl.int64
    )
    tl.store(bonus_ptr + g, bonus, mask=in_g)
    tl.store(embed_ids_ptr + g, bonus, mask=in_g)
    tl.store(embed_ids_ptr + num_gens, tl.zeros([], dtype=tl.int64) + mask_token_id)
    acc64 = accepted.to(tl.int64)
    tl.store(num_accepted_long_ptr + g, acc64, mask=in_g)
    tl.store(offsets_ptr + c, c64, mask=c < row_w)
    slot = tl.load(slots_ptr + g, mask=in_g, other=0)
    ctx_len = tl.load(ctx_len_ptr + slot, mask=in_g, other=0).to(tl.int64)
    ctx_now = tl.minimum(ctx_len + acc64, max_ctx)
    in_q = in_g[:, None] & (q[None, :] < block_size)
    tl.store(
        query_positions_ptr + g64[:, None] * block_size + q[None, :],
        ctx_now[:, None] + q[None, :].to(tl.int64),
        mask=in_q,
    )
    tl.store(
        ctx_positions_ptr + g64[:, None] * row_w + c64[None, :],
        ctx_len[:, None] + c64[None, :],
        mask=in_row,
    )
    # The store's indices: physical column (windowed arena: less the window base), clamped; mask; slot; storage column.
    if HAS_BASE:
        phys = ctx_len - tl.load(ctx_base_ptr + slot, mask=in_g, other=0).to(tl.int64)
    else:
        phys = ctx_len
    col = tl.minimum(phys[:, None] + c64[None, :], col_max)
    if HAS_OFF:
        col = col + tl.load(ctx_off_ptr + slot, mask=in_g, other=0).to(tl.int64)[:, None]
    flat = g64[:, None] * row_w + c64[None, :]
    tl.store(write_mask_ptr + flat, (c[None, :] < accepted[:, None]).to(tl.int1), mask=in_row)
    tl.store(
        slot_flat_ptr + flat,
        slot.to(tl.int64)[:, None] + tl.zeros([BLOCK_G, BLOCK_C], dtype=tl.int64),
        mask=in_row,
    )
    tl.store(col_flat_ptr + flat, col, mask=in_row)


class Dep8VerifyFold(OpWrapper):
    """Acceptance + the DFlash worker's integer bookkeeping of a generation-only verify step, one launch.

    Inputs: the ``g * (K + 1)`` sampled target tokens, the ``[g, K]`` drafts, the forced-acceptance plan
    (``force_mode``, ``base_total``, ``max_total``, ``frac``; ``pool`` / ``counter`` under ``FORCE_FRACTIONAL``), the
    worker's ``_batch_to_slot[:g]`` (``slots``), ``_ctx_len``, ``_ctx_base`` (windowed arena, else None),
    ``_ctx_off`` (in-place window offsets, else None), ``_max_ctx``, the store's column bound ``col_max``, the
    drafter block width and ``mask_token_id``; optionally the attention metadata's ``kv_lens_cuda`` (``+= 1`` on its
    first ``g`` entries, in place) and ``_seq_lens_cuda`` (copied). Returns a ``VerifyFold``; bumps ``counter`` in
    place under ``FORCE_FRACTIONAL``.
    """

    ARCHS = frozenset({Arch.SM_103, Arch.SM_107})

    note = """
    Metadata consumed: the worker's ``_batch_to_slot`` / ``_ctx_len`` / ``_ctx_base`` / ``_ctx_off`` (read), the
    attention metadata's ``kv_lens_cuda`` (read-modify-write) and ``_seq_lens_cuda`` (read). One Triton program
    (grid 1, one warp), every request in one ``MAX_REQUESTS`` x ``K + 1`` tile; JIT-compiled per (K, block tile, force
    mode, buffer flags), never per batch size. No PDL.

    Call site: ``kernels/step_fold`` (gen lever ``verify_fold``), the DFlash worker's
    ``_sample_and_accept_draft_tokens_base`` on generation-only verify steps outside the eager CUDA-graph warmup; the
    worker's later methods take its outputs instead of recomputing them.

    Numerics: integer results and the override's FP32 ``pool[i] < frac``: bitwise the built-in chain (``reference``).

    Hard limits: g <= MAX_REQUESTS; K <= 63; block <= 64; the pool length a power of two.
    """

    def __call__(
        self,
        target_tokens: torch.Tensor,
        draft_tokens: torch.Tensor,
        force_mode: int,
        base_total: int,
        max_total: int,
        frac: float,
        pool: Optional[torch.Tensor],
        counter: Optional[torch.Tensor],
        slots: torch.Tensor,
        ctx_len: torch.Tensor,
        ctx_base: Optional[torch.Tensor],
        ctx_off: Optional[torch.Tensor],
        max_ctx: int,
        col_max: int,
        block_size: int,
        mask_token_id: int,
        kv_lens: Optional[torch.Tensor],
        seq_lens: Optional[torch.Tensor],
    ) -> VerifyFold:
        num_gens, k = draft_tokens.shape
        device = target_tokens.device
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
            write_mask=torch.empty((num_gens, k + 1), dtype=torch.bool, device=device),
            slot_flat=torch.empty((num_gens * (k + 1),), dtype=i64, device=device),
            col_flat=torch.empty((num_gens * (k + 1),), dtype=i64, device=device),
            seq_lens_copy=None if seq_lens is None else torch.empty_like(seq_lens),
        )
        fractional = force_mode == FORCE_FRACTIONAL
        dummy = out.num_accepted
        _d8_verify_fold_kernel[(1,)](
            target_tokens,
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
            ctx_len if ctx_base is None else ctx_base,
            ctx_len if ctx_off is None else ctx_off,
            max_ctx,
            col_max,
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
            out.write_mask,
            out.slot_flat,
            out.col_flat,
            mask_token_id,
            block_size,
            K=k,
            BLOCK_G=MAX_REQUESTS,
            BLOCK_C=triton.next_power_of_2(k + 1),
            BLOCK_Q=triton.next_power_of_2(block_size),
            FORCE=force_mode,
            COUNTER_STRIDE=COUNTER_STRIDE,
            SLOT_STRIDE=SLOT_STRIDE,
            POOL_MASK=(pool.numel() - 1) if fractional else 0,
            HAS_BASE=ctx_base is not None,
            HAS_OFF=ctx_off is not None,
            BUMP_KV_LENS=kv_lens is not None,
            COPY_SEQ_LENS=seq_lens is not None,
            SEQ_BLOCK=SEQ_BLOCK,
            num_warps=1,
        )
        return out

    def reference(
        self,
        target_tokens: torch.Tensor,
        draft_tokens: torch.Tensor,
        force_mode: int,
        base_total: int,
        max_total: int,
        frac: float,
        pool: Optional[torch.Tensor],
        counter: Optional[torch.Tensor],
        slots: torch.Tensor,
        ctx_len: torch.Tensor,
        ctx_base: Optional[torch.Tensor],
        ctx_off: Optional[torch.Tensor],
        max_ctx: int,
        col_max: int,
        block_size: int,
        mask_token_id: int,
        kv_lens: Optional[torch.Tensor],
        seq_lens: Optional[torch.Tensor],
    ) -> VerifyFold:
        """The built-in statements (``speculative/interface.py`` / ``speculative/dflash.py``), on a batch with no
        context rows; bumps ``counter`` and ``kv_lens`` in place like the op."""
        num_contexts, batch_size = 0, draft_tokens.shape[0]
        num_gens, k = draft_tokens.shape
        dev = target_tokens.device
        slots = slots[
            :num_gens
        ]  # the worker's _batch_to_slot[num_contexts : num_contexts + num_gens]
        # _sample_and_accept_draft_tokens_base (strict), then _apply_force_accepted_tokens
        accepted_tokens = torch.empty((batch_size, k + 1), dtype=torch.int, device=dev)
        num_accepted_tokens = torch.ones(batch_size, dtype=torch.int, device=dev)
        gen_target_tokens = target_tokens[num_contexts:].reshape(num_gens, k + 1)
        num_accepted_tokens[num_contexts:] += torch.cumprod(
            (draft_tokens == gen_target_tokens[:, :k]).int(), dim=-1
        ).sum(1)
        accepted_tokens[num_contexts:, : k + 1] = gen_target_tokens
        if force_mode == FORCE_FRACTIONAL:
            counter += 1
            slot_ids = torch.arange(num_gens, device=dev, dtype=torch.int64)
            indices = (counter * COUNTER_STRIDE + slot_ids * SLOT_STRIDE) & (pool.numel() - 1)
            extra = (pool[indices] < frac).to(num_accepted_tokens.dtype)
            num_accepted_tokens[num_contexts:] = (base_total + extra).clamp_(max=max_total)
        elif force_mode == FORCE_FIXED:
            num_accepted_tokens[num_contexts:] = base_total
        # _prepare_attn_metadata_for_dflash, _prepare_kv_for_draft_forward
        seq_lens_copy = None if seq_lens is None else seq_lens.clone()
        rewind = 1 - num_accepted_tokens[num_contexts:batch_size]
        if kv_lens is not None:
            kv_lens[num_contexts:batch_size] += 1
        # prepare_1st_drafter_inputs, up to the store's indices
        gen_num_accepted = num_accepted_tokens[num_contexts : num_contexts + num_gens]
        gen_accepted_tokens = accepted_tokens[num_contexts : num_contexts + num_gens, :]
        gen_rows_out = torch.arange(
            num_contexts, num_contexts + num_gens, dtype=torch.long, device=dev
        )
        bonus_idx = (gen_num_accepted - 1).clamp_min(0).long().unsqueeze(1)
        bonus = gen_accepted_tokens.gather(1, bonus_idx).squeeze(1).long()
        ctx_len_gen = ctx_len[slots]
        j_block = torch.arange(block_size, dtype=torch.long, device=dev)
        offsets_kp1 = torch.arange(k + 1, dtype=torch.long, device=dev)
        ctx_len_now = (ctx_len_gen + gen_num_accepted.long()).clamp_(max=max_ctx)
        query_position_ids = ctx_len_now.unsqueeze(1) + j_block.unsqueeze(0)
        ctx_position_ids = ctx_len_gen.unsqueeze(1) + offsets_kp1.unsqueeze(0)
        mask_tok = torch.full((1,), int(mask_token_id), dtype=torch.long, device=dev)
        embed_ids = torch.cat([bonus, mask_tok], dim=0)
        gen_num_accepted_long = gen_num_accepted.long()
        if ctx_base is None:
            col_idx = ctx_len[slots].unsqueeze(1) + offsets_kp1.unsqueeze(0)
        else:
            col_idx = (ctx_len[slots] - ctx_base[slots]).unsqueeze(1) + offsets_kp1.unsqueeze(0)
        write_mask = offsets_kp1.unsqueeze(0) < gen_num_accepted_long.unsqueeze(1)
        col_idx = col_idx.clamp(max=col_max)
        slot_flat = slots.unsqueeze(1).expand(-1, k + 1).reshape(-1)
        col_long = col_idx.reshape(-1).long()
        if ctx_off is not None:
            col_long = col_long + ctx_off[slot_flat.long()]
        return VerifyFold(
            accepted=accepted_tokens,
            num_accepted=num_accepted_tokens,
            rewind=rewind,
            gen_rows=gen_rows_out,
            bonus=bonus,
            num_accepted_long=gen_num_accepted_long,
            query_positions=query_position_ids.long(),
            ctx_positions=ctx_position_ids,
            offsets=offsets_kp1,
            embed_ids=embed_ids,
            write_mask=write_mask,
            slot_flat=slot_flat.long(),
            col_flat=col_long,
            seq_lens_copy=seq_lens_copy,
        )

    def is_valid(
        self,
        target_tokens: torch.Tensor,
        draft_tokens: torch.Tensor,
        force_mode: int,
        base_total: int,
        max_total: int,
        frac: float,
        pool: Optional[torch.Tensor],
        counter: Optional[torch.Tensor],
        slots: torch.Tensor,
        ctx_len: torch.Tensor,
        ctx_base: Optional[torch.Tensor],
        ctx_off: Optional[torch.Tensor],
        max_ctx: int,
        col_max: int,
        block_size: int,
        mask_token_id: int,
        kv_lens: Optional[torch.Tensor],
        seq_lens: Optional[torch.Tensor],
    ) -> None:
        assert draft_tokens.dim() == 2 and draft_tokens.stride(-1) == 1, (
            "draft_tokens: [gens, K], unit column stride"
        )
        num_gens, k = draft_tokens.shape
        assert 1 <= num_gens <= MAX_REQUESTS, f"1..{MAX_REQUESTS} requests, got {num_gens}"
        assert 1 <= k <= 63, f"K must be in [1, 63], got {k}"
        assert 1 <= block_size <= 64, f"block_size must be in [1, 64], got {block_size}"
        assert target_tokens.dim() == 1 and target_tokens.is_contiguous()
        assert target_tokens.numel() == num_gens * (k + 1), (
            "a generation-only block: g * (K + 1) tokens"
        )
        assert (
            not target_tokens.dtype.is_floating_point and not draft_tokens.dtype.is_floating_point
        )
        assert slots.dtype == torch.int64 and slots.numel() >= num_gens and slots.is_contiguous()
        for t in (ctx_len, ctx_base, ctx_off):
            assert t is None or (t.dtype == torch.int64 and t.is_contiguous())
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


dep8_verify_fold = Dep8VerifyFold()
