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
"""Strict linear-draft acceptance (+ synthetic forced acceptance) and the first draft step's bookkeeping, one
Triton launch each.

``fused_strict_accept`` replaces the kernels of ``SpecWorkerBase._sample_and_accept_draft_tokens_base`` after the
target sampling (including ``_apply_force_accepted_tokens``). Outputs are bit-identical to the unfused path:

* ``accepted_tokens[b, j]`` = target token ``j`` of generation request ``b`` (context requests: column 0
  only, the other columns are left untouched);
* ``num_accepted_tokens[b]`` = 1 + number of leading draft tokens equal to the target tokens;
* With ``TLLM_SPEC_DECODE_FORCE_NUM_ACCEPTED_TOKENS`` set to ``f``, rows with real drafts take
  ``min(int(f) + 1 + (pool[(counter' * C + slot * S) & (P - 1)] < frac(f)), k + 1)``.
  Every TP rank uses the same pool and advances the device counter to ``counter' = counter + 1``.
"""

from __future__ import annotations

from typing import Optional

import torch
import triton
import triton.language as tl

from ..distributed.ll_exchange import TPKeyExchange, argmax_exchange_finish, fast_gumbel_key
from ..modules.fla.op import gdc_wait_with_memory_clobber

MAX_DRAFT_LEN = 31  # columns of the accept tile (k + 1 <= 32)


@triton.jit
def _strict_accept_rows(
    target_ptr,  # [num_contexts + num_gens * (K + 1)] sampled target tokens (any int dtype)
    draft_ptr,  # [num_gens, K] draft tokens of the previous step
    accepted_ptr,  # [batch, accepted_stride] int32 out
    num_accepted_ptr,  # [batch] int32 out
    pool_ptr,  # [POOL] float32 forced-acceptance pool
    counter_ptr,  # [1] int64 forced-acceptance counter (bumped in place)
    real_rows_ptr,  # [num_gens] bool or None to force every generation row
    num_contexts,
    num_gens,
    accepted_stride,
    frac,  # fp32: probability of one more forced token
    K: tl.constexpr,
    FORCE: tl.constexpr,  # 0: natural acceptance, 1: forced base only, 2: forced base + random extra
    BASE_TOTAL: tl.constexpr,
    MAX_TOTAL: tl.constexpr,
    COUNTER_STRIDE: tl.constexpr,
    SLOT_STRIDE: tl.constexpr,
    POOL_MASK: tl.constexpr,
    BLOCK_B: tl.constexpr,
    BLOCK_K: tl.constexpr,
):
    """The acceptance of every request, in one program."""
    # ---- context requests: column 0 = their sampled token, one accepted token ----
    ctx = tl.arange(0, BLOCK_B)
    for c0 in range(0, num_contexts, BLOCK_B):
        rows = c0 + ctx
        ok = rows < num_contexts
        tok = tl.load(target_ptr + rows, mask=ok, other=0)
        tl.store(accepted_ptr + rows.to(tl.int64) * accepted_stride, tok.to(tl.int32), mask=ok)
        tl.store(num_accepted_ptr + rows, tl.full([BLOCK_B], 1, tl.int32), mask=ok)

    # ---- generation requests ----
    cols = tl.arange(0, BLOCK_K)
    col_ok = cols < (K + 1)
    draft_col_ok = cols < K
    counter = tl.load(counter_ptr) + 1 if FORCE == 2 else 0
    for g0 in range(0, num_gens, BLOCK_B):
        g = g0 + tl.arange(0, BLOCK_B)
        g_ok = g < num_gens
        tgt = tl.load(
            target_ptr + num_contexts + g[:, None] * (K + 1) + cols[None, :],
            mask=g_ok[:, None] & col_ok[None, :],
            other=0,
        )
        rows = (num_contexts + g).to(tl.int64)
        tl.store(
            accepted_ptr + rows[:, None] * accepted_stride + cols[None, :],
            tgt.to(tl.int32),
            mask=g_ok[:, None] & col_ok[None, :],
        )
        if FORCE == 2:
            idx = (counter * COUNTER_STRIDE + g.to(tl.int64) * SLOT_STRIDE) & POOL_MASK
            rnd = tl.load(pool_ptr + idx, mask=g_ok, other=1.0)
            extra = (rnd < frac).to(tl.int32)
            n_acc = tl.minimum(BASE_TOTAL + extra, MAX_TOTAL)
        else:
            n_acc = tl.full([BLOCK_B], BASE_TOTAL, tl.int32)
        if FORCE == 0 or real_rows_ptr is not None:
            drf = tl.load(
                draft_ptr + g[:, None] * K + cols[None, :],
                mask=g_ok[:, None] & draft_col_ok[None, :],
                other=0,
            )
            match = (drf.to(tl.int64) == tgt.to(tl.int64)) & draft_col_ok[None, :]
            # leading matches = index of the first mismatch among the K draft columns
            first_miss = tl.min(tl.where(match, BLOCK_K, cols[None, :]), axis=1)
            natural = 1 + tl.minimum(first_miss, K)
            if FORCE == 0:
                n_acc = natural
            else:
                real = tl.load(real_rows_ptr + g, mask=g_ok, other=False)
                n_acc = tl.where(real, n_acc, natural)
        tl.store(num_accepted_ptr + rows, n_acc.to(tl.int32), mask=g_ok)
    if FORCE == 2:
        tl.store(counter_ptr, counter)


# The counts change every step: keep them out of the cache key.
@triton.jit(do_not_specialize=["num_contexts", "num_gens"])
def _strict_accept_kernel(
    target_ptr,
    draft_ptr,
    accepted_ptr,
    num_accepted_ptr,
    pool_ptr,
    counter_ptr,
    real_rows_ptr,
    num_contexts,
    num_gens,
    accepted_stride,
    frac,
    K: tl.constexpr,
    FORCE: tl.constexpr,
    BASE_TOTAL: tl.constexpr,
    MAX_TOTAL: tl.constexpr,
    COUNTER_STRIDE: tl.constexpr,
    SLOT_STRIDE: tl.constexpr,
    POOL_MASK: tl.constexpr,
    BLOCK_B: tl.constexpr,
    BLOCK_K: tl.constexpr,
):
    _strict_accept_rows(
        target_ptr,
        draft_ptr,
        accepted_ptr,
        num_accepted_ptr,
        pool_ptr,
        counter_ptr,
        real_rows_ptr,
        num_contexts,
        num_gens,
        accepted_stride,
        frac,
        K,
        FORCE,
        BASE_TOTAL,
        MAX_TOTAL,
        COUNTER_STRIDE,
        SLOT_STRIDE,
        POOL_MASK,
        BLOCK_B,
        BLOCK_K,
    )


@triton.jit(
    do_not_specialize=[
        "m",
        "v_shard",
        "stride_m",
        "rank",
        "vocab_offset",
        "vocab_full",
        "greedy_threshold",
        "num_contexts",
        "num_gens",
        "accepted_stride",
        "frac",
        "split",
    ]
)
def _sample_accept_kernel(
    logits_ptr,
    stride_m,
    v_shard,
    tok_out_ptr,
    scratch_ptr,
    ticket_ptr,
    state_ptr,
    peers_ptr,
    temp_ptr,
    seed_ptr,
    m,
    rank,
    vocab_offset,
    vocab_full,
    greedy_threshold,
    draft_ptr,
    accepted_ptr,
    num_accepted_ptr,
    pool_ptr,
    counter_ptr,
    real_rows_ptr,
    num_contexts,
    num_gens,
    accepted_stride,
    frac,
    split,
    BLOCK_V: tl.constexpr,
    NRANKS: tl.constexpr,
    WORDS: tl.constexpr,
    BLOCK_M: tl.constexpr,
    WAIT: tl.constexpr,
    K: tl.constexpr,
    FORCE: tl.constexpr,
    BASE_TOTAL: tl.constexpr,
    MAX_TOTAL: tl.constexpr,
    COUNTER_STRIDE: tl.constexpr,
    SLOT_STRIDE: tl.constexpr,
    POOL_MASK: tl.constexpr,
    BLOCK_B: tl.constexpr,
    BLOCK_K: tl.constexpr,
):
    """The four-draws Gumbel sample of the TP key exchange (``argmax_logits``) drawn from seed + 1; the
    program that takes the last ticket stores seed + 1 after the exchange and runs the strict acceptance on
    the tokens it wrote. Every program reads the seed before it takes its ticket. ``split`` (programs per row,
    ``ll_exchange._fast_gumbel_split``) follows the row count, so it is a runtime argument: one compiled kernel serves
    every split."""
    pv = tl.load(peers_ptr + tl.arange(0, NRANKS))  # host-written table: ahead of the wait
    if WAIT:
        gdc_wait_with_memory_clobber()
    pid = tl.program_id(0)
    row = pid // split
    key = fast_gumbel_key(
        logits_ptr,
        stride_m,
        v_shard,
        temp_ptr,
        seed_ptr,
        row,
        pid % split,
        vocab_offset,
        vocab_full,
        greedy_threshold,
        split,
        BLOCK_V,
        1,
    )
    last = argmax_exchange_finish(
        key,
        row,
        m,
        tok_out_ptr,
        tok_out_ptr,
        scratch_ptr,
        ticket_ptr,
        state_ptr,
        pv,
        rank,
        split,
        NRANKS,
        WORDS,
        BLOCK_M,
        False,
        True,
    )
    if last:
        tl.store(seed_ptr, tl.load(seed_ptr) + 1)
        tl.debug_barrier()  # the exchange's token stores are visible to every thread of this program
        _strict_accept_rows(
            tok_out_ptr,
            draft_ptr,
            accepted_ptr,
            num_accepted_ptr,
            pool_ptr,
            counter_ptr,
            real_rows_ptr,
            num_contexts,
            num_gens,
            accepted_stride,
            frac,
            K,
            FORCE,
            BASE_TOTAL,
            MAX_TOTAL,
            COUNTER_STRIDE,
            SLOT_STRIDE,
            POOL_MASK,
            BLOCK_B,
            BLOCK_K,
        )


def _force_mode(force: Optional[tuple], k: int, num_accepted: torch.Tensor) -> tuple:
    """(mode, base_total, max_total, frac, pool, counter, counter_stride, slot_stride, pool_mask) of
    ``_strict_accept_rows`` for ``force`` (None: natural acceptance)."""
    if force is None:
        return 0, 1, k + 1, 0.0, num_accepted, num_accepted, 1, 1, 1
    base_total, max_total, frac, pool, counter, c_stride, s_stride, pool_size = force
    mode = 2 if (frac > 0.0 and base_total < max_total) else 1
    if pool is None:
        pool = counter = num_accepted  # unused in mode 1
    return mode, base_total, max_total, frac, pool, counter, c_stride, s_stride, pool_size - 1


def sample_and_strict_accept(
    exchange: TPKeyExchange,
    logits: torch.Tensor,
    vocab_offset: int,
    temperature: torch.Tensor,
    seed: torch.Tensor,
    greedy_threshold: float,
    draft_tokens: torch.Tensor,
    num_contexts: int,
    batch_size: int,
    force: Optional[tuple] = None,
    channel: int = 1,
    real_draft_rows: Optional[torch.Tensor] = None,
) -> Optional[tuple]:
    """``seed += 1``, ``exchange.argmax_logits(logits, ..., seed=seed)`` (four-draws Gumbel) and
    ``fused_strict_accept`` of its tokens in one launch, with the same outputs: ``(accepted_tokens,
    num_accepted_tokens)``, or None where the shapes do not fit (the caller keeps the three launches).
    ``exchange``: a ``TPKeyExchange`` with ``fast_gumbel``; ``logits`` [M, V_shard] this rank's shard."""
    k = draft_tokens.shape[-1]
    num_gens = batch_size - num_contexts
    m = logits.shape[0] if logits.dim() == 2 else 0
    v_shard = logits.shape[-1]
    if (
        not exchange.fast_gumbel
        or logits.dim() != 2
        or logits.stride(-1) != 1
        or v_shard % 4
        or vocab_offset % 4
        or not 1 <= m <= exchange.MAX_ROWS
        or k + 1 > MAX_DRAFT_LEN + 1
        or num_gens < 0
        or m != num_contexts + num_gens * (k + 1)
        or temperature.numel() != m
        or seed.dtype != torch.int64
        or seed.numel() != 1
    ):
        return None
    (grid, split, block_v, scratch, ticket, state, peers, rank, nranks, words, block_m, pdl) = (
        exchange.fast_gumbel_launch(m, v_shard, channel)
    )
    device = logits.device
    tokens = torch.empty(m, dtype=torch.int32, device=device)
    accepted = torch.empty((batch_size, k + 1), dtype=torch.int32, device=device)
    num_accepted = torch.empty((batch_size,), dtype=torch.int32, device=device)
    mode, base_total, max_total, frac, pool, counter, c_stride, s_stride, pool_mask = _force_mode(
        force, k, num_accepted
    )
    _sample_accept_kernel[(grid,)](
        logits,
        logits.stride(0),
        v_shard,
        tokens,
        scratch,
        ticket,
        state,
        peers,
        temperature.reshape(-1),
        seed,
        m,
        rank,
        vocab_offset,
        v_shard * nranks,
        float(greedy_threshold),
        draft_tokens.contiguous() if num_gens > 0 else num_accepted,
        accepted,
        num_accepted,
        pool,
        counter,
        real_draft_rows,
        num_contexts,
        num_gens,
        accepted.stride(0),
        float(frac),
        split=split,
        BLOCK_V=block_v,
        NRANKS=nranks,
        WORDS=words,
        BLOCK_M=block_m,
        WAIT=pdl,
        K=k,
        FORCE=mode,
        BASE_TOTAL=int(base_total),
        MAX_TOTAL=int(max_total),
        COUNTER_STRIDE=int(c_stride),
        SLOT_STRIDE=int(s_stride),
        POOL_MASK=int(pool_mask),
        # The acceptance tile follows the batch (16 / 32 / 64 rows; it loops over row blocks above 64): one compile
        # per tile size, the first time an eager step lands in it. Not one 64-row tile for every batch: the tile
        # sizes this one-launch kernel's registers, so its captured decode steps keep their smaller variants.
        BLOCK_B=max(16, min(64, triton.next_power_of_2(max(num_gens, num_contexts, 1)))),
        BLOCK_K=max(8, triton.next_power_of_2(k + 1)),
        num_warps=4,
        launch_pdl=pdl,
    )
    return accepted, num_accepted


def fused_strict_accept(
    target_tokens: torch.Tensor,
    draft_tokens: torch.Tensor,
    num_contexts: int,
    batch_size: int,
    force: Optional[tuple] = None,
    real_draft_rows: Optional[torch.Tensor] = None,
) -> tuple:
    """``(accepted_tokens [batch, K + 1] int32, num_accepted_tokens [batch] int32)``.

    Only rows marked in ``real_draft_rows`` use forced counts. None selects all generation rows.
    ``draft_tokens``: [num_gens, K]. ``force``: None (natural acceptance) or
    ``(base_total, max_total, frac, pool, counter, counter_stride, slot_stride, pool_size)`` of the
    forced acceptance (``frac == 0`` or ``base_total == max_total`` = deterministic base only)."""
    k = draft_tokens.shape[-1]
    num_gens = batch_size - num_contexts
    assert k + 1 <= MAX_DRAFT_LEN + 1, k
    device = target_tokens.device
    accepted = torch.empty((batch_size, k + 1), dtype=torch.int32, device=device)
    num_accepted = torch.empty((batch_size,), dtype=torch.int32, device=device)
    mode, base_total, max_total, frac, pool, counter, c_stride, s_stride, pool_mask = _force_mode(
        force, k, num_accepted
    )
    draft = draft_tokens.contiguous() if num_gens > 0 else num_accepted
    # One tile for every batch: the kernel loops over row blocks.
    block_b = 64
    _strict_accept_kernel[(1,)](
        target_tokens,
        draft,
        accepted,
        num_accepted,
        pool,
        counter,
        real_draft_rows,
        num_contexts,
        num_gens,
        accepted.stride(0),
        float(frac),
        K=k,
        FORCE=mode,
        BASE_TOTAL=int(base_total),
        MAX_TOTAL=int(max_total),
        COUNTER_STRIDE=int(c_stride),
        SLOT_STRIDE=int(s_stride),
        POOL_MASK=int(pool_mask),
        BLOCK_B=block_b,
        BLOCK_K=max(8, triton.next_power_of_2(k + 1)),
        num_warps=1,
    )
    return accepted, num_accepted


# The counts change every step, and so does pos_row_stride (the token count) under MRoPE: keep them out of
# the cache key.
@triton.jit(do_not_specialize=["pos_row_stride", "num_contexts", "num_ctx_tokens", "batch_size"])
def _step0_epilogue_kernel(
    seq_lens_ptr,
    num_accepted_ptr,
    hid_ptr,
    hid_stride,
    pos_ptr,
    pos_row_stride,
    ids_out_ptr,
    hid_out_ptr,
    pos_out_ptr,
    seq_lens_w_ptr,
    kv_lens_ptr,
    acc_tok_ptr,
    acc_tok_stride,
    last_out_ptr,
    num_contexts,
    num_ctx_tokens,
    batch_size,
    K: tl.constexpr,
    R: tl.constexpr,
    H: tl.constexpr,
    BLOCK_C: tl.constexpr,
    BLOCK_H: tl.constexpr,
    LAST: tl.constexpr,
    COPY_HID: tl.constexpr,
    HAS_IDS: tl.constexpr,
):
    """One program per request ``i`` (every write is to row ``i`` only; ``seq_lens_ptr`` is never written)."""
    i = tl.program_id(0)
    is_ctx = i < num_contexts
    acc = tl.load(num_accepted_ptr + i).to(tl.int64)
    if HAS_IDS:
        gid = tl.load(ids_out_ptr + i)
    else:
        # Sum the prompt lengths in fixed tiles. Generation requests use their last accepted row.
        ctx_end = tl.where(is_ctx, i + 1, 0)
        lens = tl.zeros([BLOCK_C], dtype=tl.int64)
        for c0 in range(0, ctx_end, BLOCK_C):
            offs = c0 + tl.arange(0, BLOCK_C)
            lens += tl.load(seq_lens_ptr + offs, mask=offs < ctx_end, other=0).to(tl.int64)
        gid = tl.where(
            is_ctx,
            tl.sum(lens, axis=0) - 1,
            num_ctx_tokens + (i - num_contexts).to(tl.int64) * (K + 1) + acc - 1,
        )
        tl.store(ids_out_ptr + i, gid)
    dkv = tl.where(is_ctx, 1, acc - K)
    if COPY_HID:
        h = tl.arange(0, BLOCK_H)
        hm = h < H
        v = tl.load(hid_ptr + gid * hid_stride + h, mask=hm)
        tl.store(hid_out_ptr + i.to(tl.int64) * H + h, v, mask=hm)
    for r in tl.static_range(R):
        p = tl.load(pos_ptr + r * pos_row_stride + gid)
        for j in tl.static_range(1, K):
            tl.store(pos_out_ptr + ((j - 1) * R + r) * batch_size + i, p + j)
    tl.store(seq_lens_w_ptr + i, 1)
    kv = tl.load(kv_lens_ptr + i)
    tl.store(kv_lens_ptr + i, kv + dkv.to(kv.dtype))
    if LAST:
        # next_new_tokens[:, 0] = accepted_tokens[i, num_accepted[i] - 1]
        last = tl.load(acc_tok_ptr + i.to(tl.int64) * acc_tok_stride + acc - 1)
        tl.store(last_out_ptr + i, last.to(last_out_ptr.dtype.element_ty))


class Step0Epilogue:
    """Everything the first draft step does after the (k + 1)-token draft forward, besides the head, in one
    launch. ``gather_ids`` and ``hidden`` are the stock step-0 ``gather_ids`` /
    ``hidden_states[gather_ids]``; ``positions(j)`` is the position input of draft pass ``j`` (``1 <= j < K``),
    i.e. the stock ``_select_mtp_position_ids(position_ids, gather_ids) + j``; the kernel also applies the stock
    step-0 -> 1 metadata update to ``seq_lens_cuda[:b] = 1`` and ``kv_lens_cuda`` (contexts ``+= 1``,
    generations ``-= K - num_accepted``)."""

    def __init__(self, gather_ids, hidden, pos_all, pos_prefix):
        self.gather_ids = gather_ids
        self.hidden = hidden
        self._pos_all = pos_all
        self._pos_prefix = pos_prefix

    def positions(self, j: int) -> torch.Tensor:
        b = self.gather_ids.shape[0]
        return self._pos_all[j - 1].view(*self._pos_prefix, b)


def step0_epilogue(
    seq_lens: torch.Tensor,
    num_accepted: torch.Tensor,
    hidden_states: torch.Tensor,
    position_ids: torch.Tensor,
    seq_lens_out: torch.Tensor,
    kv_lens: torch.Tensor,
    num_contexts: int,
    batch_size: int,
    draft_len: int,
    num_ctx_tokens: int,
    accepted_tokens: Optional[torch.Tensor] = None,
    last_out: Optional[torch.Tensor] = None,
    hidden_compact: bool = False,
    kept_ids: torch.Tensor | None = None,
) -> Optional[Step0Epilogue]:
    """``seq_lens`` must not alias ``seq_lens_out`` (read the pre-draft-loop copy). With ``accepted_tokens``
    ``[b, >= draft_len + 1]`` and ``last_out`` (contiguous ``[b]``), also ``last_out[i] =
    accepted_tokens[i, num_accepted[i] - 1]``. ``hidden_compact``: ``hidden_states`` already holds each request's
    row (the draft layer computed only those, speculative/kept_rows.py) and is the step's hidden rows as it is.
    When supplied, ``kept_ids`` contains the original row of each request in gather order (contiguous int64).
    Returns None when the shapes are not supported (caller keeps the stock path)."""
    if (
        seq_lens.data_ptr() == seq_lens_out.data_ptr()
        or hidden_states.dim() != 2
        or hidden_states.stride(-1) != 1
        or position_ids.stride(-1) != 1
        or batch_size < 1
        or batch_size > 1024
        or draft_len < 1
        or (hidden_compact and hidden_states.shape[0] != batch_size)
    ):
        return None
    pos2 = position_ids.reshape(-1, position_ids.shape[-1])
    if pos2.dim() != 2 or (pos2.shape[0] > 1 and pos2.stride(0) < pos2.shape[1]):
        return None
    rows = pos2.shape[0]
    h = hidden_states.shape[1]
    dev = hidden_states.device
    ids = kept_ids
    if ids is None:
        ids = torch.empty((batch_size,), dtype=torch.int64, device=dev)
    elif (
        ids.shape != (batch_size,)
        or ids.dtype != torch.int64
        or not ids.is_contiguous()
        or ids.device != dev
    ):
        return None
    hid = (
        hidden_states
        if hidden_compact
        else torch.empty((batch_size, h), dtype=hidden_states.dtype, device=dev)
    )
    pos_all = torch.empty(
        (max(draft_len - 1, 1), rows, batch_size), dtype=position_ids.dtype, device=dev
    )
    last = accepted_tokens is not None and last_out is not None
    if last:
        assert (
            accepted_tokens.stride(-1) == 1
            and last_out.is_contiguous()
            and last_out.numel() >= batch_size
        )
    _step0_epilogue_kernel[(batch_size,)](
        seq_lens,
        num_accepted,
        hidden_states,
        hidden_states.stride(0),
        pos2,
        pos2.stride(0) if rows > 1 else 0,
        ids,
        hid,
        pos_all,
        seq_lens_out,
        kv_lens,
        accepted_tokens if last else ids,
        accepted_tokens.stride(0) if last else 0,
        last_out if last else ids,
        num_contexts,
        num_ctx_tokens,
        batch_size,
        K=draft_len,
        R=rows,
        H=h,
        # One tile for every context count: the kernel loops over context blocks.
        BLOCK_C=64,
        BLOCK_H=triton.next_power_of_2(h),
        LAST=last,
        COPY_HID=not hidden_compact,
        HAS_IDS=kept_ids is not None,
        num_warps=4,
    )
    return Step0Epilogue(ids, hid, pos_all, tuple(position_ids.shape[:-1]))


__all__ = [
    "MAX_DRAFT_LEN",
    "fused_strict_accept",
    "sample_and_strict_accept",
    "step0_epilogue",
    "Step0Epilogue",
]
