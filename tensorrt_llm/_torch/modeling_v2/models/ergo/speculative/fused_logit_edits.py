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
"""Edit linear verification rows and commit the accepted prefix to request slots."""

from __future__ import annotations

from typing import TYPE_CHECKING

import torch
import triton
import triton.language as tl

from tensorrt_llm._torch.speculative import logit_edits

from . import DEP16_MAX_BATCH, TP_LINEAR_MAX_BATCH

if TYPE_CHECKING:
    from tensorrt_llm._torch.pyexecutor.sampler.penalties import PenaltyState

_ANY_TOKEN = tl.constexpr(logit_edits._ANY_TOKEN)
_LIMIT = tl.constexpr(torch.finfo(torch.float32).max)


@triton.jit
def _edit_rows(
    logits,
    edited,
    slots,
    drafts,
    counts,
    prompt,
    repetition,
    presence,
    frequency,
    active,
    bias_ids,
    bias_values,
    ban_ids,
    ban_valid,
    prefixes,
    tails,
    shift,
    peaks,
    SLOTS: tl.constexpr,
    VOCAB: tl.constexpr,
    DRAFT: tl.constexpr,
    BIASES: tl.constexpr,
    RULES: tl.constexpr,
    TAIL: tl.constexpr,
    HISTORY: tl.constexpr,
    TILE: tl.constexpr,
):
    row = tl.program_id(0)
    peak_ptr = peaks + row * tl.num_programs(1) + tl.program_id(1)
    start = tl.program_id(1) * TILE
    tokens = start + tl.arange(0, TILE)
    valid = tokens < VOCAB
    scores = edited + row * VOCAB
    x = tl.load(logits + row * VOCAB + tokens, valid, 0.0).to(tl.float32)
    tl.store(scores + tokens, x, valid)

    request = row // (DRAFT + 1)
    row = row % (DRAFT + 1)
    drafts += request * DRAFT
    slot = tl.load(slots + request)
    slot = tl.where(slot < 0, slot + SLOTS, slot)
    if (slot < 0) | (slot >= SLOTS):
        tl.store(peak_ptr, -float("inf"))
        return

    # A tile owns all operations on its tokens. Keep the FP32 atomic addition
    # of scatter_add_, including one zero addition for the padding at token 0.
    entries = tl.arange(0, BIASES)
    ids = tl.load(bias_ids + slot * BIASES + entries)
    owned = (ids >= start) & (ids < tl.minimum(start + TILE, VOCAB))
    if tl.max(owned.to(tl.int32), 0) != 0:
        values = tl.load(bias_values + slot * BIASES + entries)
        padding = (ids == 0) & (values == 0.0)
        first = tl.min(tl.where(padding, entries, BIASES), 0)
        tl.debug_barrier()
        tl.atomic_add(
            scores + ids,
            values,
            mask=owned & (~padding | (entries == first)),
            sem="relaxed",
            scope="cta",
        )
        tl.debug_barrier()

    # A slot may acquire penalties after graph capture. Only the device can skip them.
    if tl.load(active + slot) != 0:
        x = tl.load(scores + tokens, valid, 0.0)
        count = tl.load(counts + slot * VOCAB + tokens, valid, 0)
        for j in tl.static_range(DRAFT):
            draft = tl.load(drafts + j)
            count += ((j < row) & (tokens == draft)).to(tl.int32)
        words = tl.load(prompt + slot * ((VOCAB + 31) // 32) + (tokens >> 5), valid, 0)
        seen_prompt = ((words >> (tokens & 31)) & 1) != 0
        seen = count > 0
        p = tl.load(repetition + slot)
        delta = tl.load(presence + slot) + tl.load(frequency + slot) * count.to(tl.float32)
        # Match occurrence_penalized_logits, including nonfinite input and overflow.
        repeated = tl.where(x < 0, x * p, x / p)
        y = tl.where(seen | seen_prompt, repeated, x) - tl.where(seen, delta, 0.0)
        y = tl.maximum(y, -_LIMIT, propagate_nan=tl.PropagateNan.ALL)
        y = tl.minimum(y, _LIMIT, propagate_nan=tl.PropagateNan.ALL)
        finite = (x == x) & (tl.abs(x) != float("inf"))
        tl.store(scores + tokens, tl.where(finite, y, x), valid)

    # Each tile owns its banned tokens. Several rules can end in the same token.
    rules = tl.arange(0, RULES)
    tokens = tl.load(ban_ids + slot * RULES + rules)
    live = tl.load(ban_valid + slot * RULES + rules) != 0
    local = live & (tokens >= start) & (tokens < tl.minimum(start + TILE, VOCAB))
    if tl.max(local.to(tl.int32), 0) != 0:
        pos = tl.arange(0, HISTORY)
        idx = pos + row
        old = tl.load(tails + slot * TAIL + idx, idx < TAIL, 0)
        new = tl.load(drafts + (idx - TAIL), (idx >= TAIL) & (pos < TAIL), 0)
        history = tl.where(idx < TAIL, old, new.to(tl.int32))
        rule = tl.load(
            prefixes + (slot * RULES + rules[:, None]) * TAIL + pos[None, :],
            pos[None, :] < TAIL,
            _ANY_TOKEN,
        )
        matches = (rule == _ANY_TOKEN) | (rule == history[None, :])
        hit = local & (tl.min(matches.to(tl.int32), 1) != 0)
        tl.debug_barrier()
        current = tl.load(scores + tokens, hit, 0.0)
        tl.debug_barrier()
        tl.atomic_xchg(
            (scores + tokens).to(tl.pointer_type(tl.int32)),
            tl.full((RULES,), -float("inf"), tl.float32).to(tl.int32, bitcast=True),
            mask=hit & (current == current),
            sem="relaxed",
            scope="cta",
        )

    # Check the current slot on device so a captured graph can replay at any temperature.
    peak = -float("inf")
    if tl.load(shift + slot) != 0:
        tl.debug_barrier()
        cols = start + tl.arange(0, TILE)
        x = tl.load(scores + cols, cols < VOCAB, -float("inf"))
        # A NaN makes the maximum nonfinite and suppresses the shift for the whole row.
        peak = tl.max(tl.where(x == x, x, float("inf")), 0)
    tl.store(peak_ptr, peak)


@triton.jit
def _shift_tiles(scores, peaks, VOCAB: tl.constexpr, TILE: tl.constexpr, SPLITS: tl.constexpr):
    """Subtract the row maximum unless a nonfinite partial suppresses the shift."""
    row = tl.program_id(0)
    tiles = tl.arange(0, SPLITS)
    n = tl.num_programs(1)
    peak = tl.max(tl.load(peaks + row * n + tiles, tiles < n, -float("inf")), 0)
    if tl.abs(peak) <= _LIMIT:
        cols = tl.program_id(1) * TILE + tl.arange(0, TILE)
        ptr = scores + row * VOCAB + cols
        x = tl.load(ptr, cols < VOCAB, 0.0)
        tl.store(ptr, x - peak, cols < VOCAB)


def edit_linear_requests(
    logits: torch.Tensor,
    drafts: torch.Tensor,
    slots: torch.Tensor | None,
    penalty: PenaltyState | None,
    edits: logit_edits.LogitEditState | None,
) -> torch.Tensor | None:
    """Edit and shift a private FP32 copy, or decline a layout the linear kernel cannot read."""
    if slots is None or penalty is None or edits is None:
        return None
    if (
        not logits.is_cuda
        or logits.ndim != 2
        or not logits.is_contiguous()
        or logits.requires_grad
        or logits.dtype not in (torch.float32, torch.bfloat16, torch.float16)
        or drafts.ndim != 2
        or not 1 <= drafts.shape[0] <= DEP16_MAX_BATCH
        or not 1 <= drafts.shape[1] <= 8
        or drafts.dtype not in (torch.int32, torch.int64)
        or not drafts.is_contiguous()
        or slots.ndim != 1
        or slots.numel() < drafts.shape[0]
        or not slots.is_contiguous()
        or slots.dtype != torch.int64
        or drafts.device != logits.device
        or slots.device != logits.device
    ):
        return None
    rows, vocab = logits.shape
    if (
        rows != drafts.shape[0] * (drafts.shape[1] + 1)
        or not 0 < vocab == edits.vocab_size
        or rows * vocab >= 2**31
    ):
        return None

    capacity = penalty.dummy_row + 1
    rules = logit_edits.MAX_BAD_WORDS
    tail = logit_edits._TAIL_LEN
    biases = logit_edits.MAX_BIAS_TOKENS
    if edits.dummy_row != penalty.dummy_row:
        return None
    for buf, dtype, shape in (
        (penalty.counts, torch.int32, (capacity, vocab)),
        (penalty.prompt_mask, torch.int32, (capacity, (vocab + 31) // 32)),
        (penalty.repetition, torch.float32, (capacity,)),
        (penalty.presence, torch.float32, (capacity,)),
        (penalty.frequency, torch.float32, (capacity,)),
        (penalty.active, torch.bool, (capacity,)),
        (edits.bias_ids, torch.int64, (capacity, biases)),
        (edits.bias_values, torch.float32, (capacity, biases)),
        (edits.ban_tokens, torch.int64, (capacity, rules)),
        (edits.ban_valid, torch.bool, (capacity, rules)),
        (edits.ban_prefixes, torch.int32, (capacity, rules, tail)),
        (edits.tail, torch.int32, (capacity, tail)),
        (edits.shift_rows, torch.bool, (capacity, 1)),
    ):
        if (
            buf.device != logits.device
            or buf.dtype != dtype
            or buf.shape != shape
            or not buf.is_contiguous()
        ):
            return None

    out = torch.empty_like(logits, dtype=torch.float32)
    tile = 8192
    chunks = triton.cdiv(vocab, tile)
    peaks = out.new_empty((rows, chunks))
    # Inductor fuses the frequency multiply with the presence add.
    edit_options: dict[str, int] = dict(num_warps=16, enable_fp_fusion=True)
    shift_options: dict[str, int] = dict(num_warps=8)
    _edit_rows[(rows, chunks)](
        logits,
        out,
        slots,
        drafts,
        penalty.counts,
        penalty.prompt_mask,
        penalty.repetition,
        penalty.presence,
        penalty.frequency,
        penalty.active.view(torch.uint8),
        edits.bias_ids,
        edits.bias_values,
        edits.ban_tokens,
        edits.ban_valid.view(torch.uint8),
        edits.ban_prefixes,
        edits.tail,
        edits.shift_rows.view(torch.uint8),
        peaks,
        SLOTS=capacity,
        VOCAB=vocab,
        DRAFT=drafts.shape[1],
        BIASES=biases,
        RULES=rules,
        TAIL=tail,
        HISTORY=triton.next_power_of_2(tail),
        TILE=tile,
        **edit_options,
    )
    _shift_tiles[(rows, chunks)](
        out, peaks, vocab, tile, triton.next_power_of_2(chunks), **shift_options
    )
    return out


@triton.jit
def _commit_history(
    accepted,
    lengths,
    slots,
    counts,
    active,
    tails,
    SLOTS: tl.constexpr,
    VOCAB: tl.constexpr,
    WIDTH: tl.constexpr,
    TAIL: tl.constexpr,
    BLOCK: tl.constexpr,
):
    request = tl.program_id(0)
    slot = tl.load(slots + request)
    if (slot < 0) | (slot >= SLOTS):
        return
    if slot == SLOTS - 1:
        # Padding rows can share the scratch slot. Give its tail a single writer.
        rows = tl.arange(0, 16)
        duplicates = tl.load(slots + rows, rows < tl.num_programs(0), -1) == slot
        if request != tl.max(tl.where(duplicates, rows, -1), 0):
            return
    accepted += request * WIDTH
    n = tl.minimum(tl.maximum(tl.load(lengths + request), 0), WIDTH)
    positions = tl.arange(0, BLOCK)
    if tl.load(active + slot) != 0:
        tokens = tl.load(accepted + positions, positions < n, -1)
        valid = (tokens >= 0) & (tokens < VOCAB)
        # Repeated accepted IDs each contribute one occurrence.
        tl.atomic_add(counts + slot * VOCAB + tl.where(valid, tokens, 0), 1, mask=valid)

    # The bad-word tail advances even when occurrence penalties are inactive.
    tail = tails + slot * TAIL
    idx = positions + n
    old = tl.load(tail + idx, idx < TAIL, 0)
    new = tl.load(accepted + (idx - TAIL), (idx >= TAIL) & (positions < TAIL), 0)
    tl.debug_barrier()
    tl.store(tail + positions, tl.where(idx < TAIL, old, new), positions < TAIL)


def commit_linear_requests(
    accepted_tokens: torch.Tensor,
    num_accepted_tokens: torch.Tensor,
    slots: torch.Tensor | None,
    penalty: PenaltyState | None,
    edits: logit_edits.LogitEditState | None,
    *,
    max_batch: int = TP_LINEAR_MAX_BATCH,
) -> bool:
    """Update occurrence counts and bad-word tails of the accepted batch.

    Args:
        accepted_tokens: Int32 token IDs of shape [batch, 9], including the emitted token.
        num_accepted_tokens: Int32 accepted prefix length of shape [batch].
        slots: Int64 slot IDs in batch order.
        penalty: Persistent occurrence counts and slot activation flags.
        edits: Persistent logit edits and token history.
        max_batch: Request limit for the bound worker layout.

    Returns:
        True after launch. Unsupported layouts return False without updating state.
    """
    if slots is None or penalty is None or edits is None:
        return False
    if accepted_tokens.ndim != 2:
        return False
    requests = accepted_tokens.shape[0]
    if (
        not accepted_tokens.is_cuda
        or not 1 <= requests <= max_batch <= DEP16_MAX_BATCH
        or slots.ndim != 1
        or not slots.is_contiguous()
        or slots.numel() < requests
        or slots.dtype != torch.int64
        or slots.device != accepted_tokens.device
        or edits.dummy_row != penalty.dummy_row
        or edits.vocab_size <= 0
    ):
        return False
    capacity = penalty.dummy_row + 1
    tail = logit_edits._TAIL_LEN
    for buf, dtype, shape in (
        (accepted_tokens, torch.int32, (requests, 9)),
        (num_accepted_tokens, torch.int32, (requests,)),
        (penalty.counts, torch.int32, (capacity, edits.vocab_size)),
        (penalty.active, torch.bool, (capacity,)),
        (edits.tail, torch.int32, (capacity, tail)),
    ):
        if (
            buf.device != accepted_tokens.device
            or buf.dtype != dtype
            or buf.shape != shape
            or not buf.is_contiguous()
        ):
            return False
    _commit_history[(requests,)](
        accepted_tokens,
        num_accepted_tokens,
        slots,
        penalty.counts,
        penalty.active.view(torch.uint8),
        edits.tail,
        SLOTS=capacity,
        VOCAB=edits.vocab_size,
        WIDTH=accepted_tokens.shape[1],
        TAIL=tail,
        BLOCK=triton.next_power_of_2(max(accepted_tokens.shape[1], tail)),
        num_warps=1,
    )
    return True
