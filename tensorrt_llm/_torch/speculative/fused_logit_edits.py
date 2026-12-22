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
"""Edit a single request's linear verification rows with device-resident slot state."""

from __future__ import annotations

from typing import TYPE_CHECKING

import torch
import triton
import triton.language as tl

from . import logit_edits

if TYPE_CHECKING:
    from ..pyexecutor.sampler.penalties import PenaltyState


@triton.jit
def _edit_rows(
    logits,
    slots,
    drafts,
    counts,
    prompt,
    repetition,
    presence,
    frequency,
    active,
    ban_ids,
    ban_valid,
    prefixes,
    tails,
    SLOTS: tl.constexpr,
    VOCAB: tl.constexpr,
    DRAFT: tl.constexpr,
    RULES: tl.constexpr,
    TAIL: tl.constexpr,
    HISTORY: tl.constexpr,
    TILE: tl.constexpr,
):
    row = tl.program_id(0)
    start = tl.program_id(1) * TILE
    slot = tl.load(slots)
    slot = tl.where(slot < 0, slot + SLOTS, slot)
    if (slot < 0) | (slot >= SLOTS):
        return
    scores = logits + row * VOCAB

    # A slot may acquire penalties after graph capture. Only the device can skip them.
    if tl.load(active + slot) != 0:
        tokens = start + tl.arange(0, TILE)
        valid = tokens < VOCAB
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
        y = tl.maximum(y, -3.4028234663852886e38, propagate_nan=tl.PropagateNan.ALL)
        y = tl.minimum(y, 3.4028234663852886e38, propagate_nan=tl.PropagateNan.ALL)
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
            -1,
        )
        matches = (rule == -1) | (rule == history[None, :])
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


def edit_single_request(
    logits: torch.Tensor,
    drafts: torch.Tensor,
    slots: torch.Tensor | None,
    penalty: PenaltyState | None,
    edits: logit_edits.LogitEditState | None,
) -> torch.Tensor | None:
    """Return a fresh FP32 edit or decline a layout the linear kernel cannot read."""
    if slots is None or penalty is None or edits is None:
        return None
    if (
        logits.ndim != 2
        or not logits.is_contiguous()
        or logits.requires_grad
        or logits.dtype not in (torch.float32, torch.bfloat16, torch.float16)
        or drafts.ndim != 2
        or drafts.shape[0] != 1
        or not 1 <= drafts.shape[1] <= 8
        or drafts.dtype not in (torch.int32, torch.int64)
        or not drafts.is_contiguous()
        or slots.ndim != 1
        or slots.numel() < 1
        or slots.dtype != torch.int64
        or drafts.device != logits.device
        or slots.device != logits.device
    ):
        return None
    rows, vocab = logits.shape
    if rows != drafts.shape[1] + 1 or not 0 < vocab == edits.vocab_size or rows * vocab >= 2**31:
        return None

    capacity = penalty.dummy_row + 1
    rules = logit_edits.MAX_BAD_WORDS
    tail = logit_edits.MAX_BAD_WORD_LEN - 1
    if edits.dummy_row != penalty.dummy_row:
        return None
    for buf, dtype, shape in (
        (penalty.counts, torch.int32, (capacity, vocab)),
        (penalty.prompt_mask, torch.int32, (capacity, (vocab + 31) // 32)),
        (penalty.repetition, torch.float32, (capacity,)),
        (penalty.presence, torch.float32, (capacity,)),
        (penalty.frequency, torch.float32, (capacity,)),
        (penalty.active, torch.bool, (capacity,)),
        (edits.ban_tokens, torch.int64, (capacity, rules)),
        (edits.ban_valid, torch.bool, (capacity, rules)),
        (edits.ban_prefixes, torch.int32, (capacity, rules, tail)),
        (edits.tail, torch.int32, (capacity, tail)),
    ):
        if (
            buf.device != logits.device
            or buf.dtype != dtype
            or buf.shape != shape
            or not buf.is_contiguous()
        ):
            return None

    # Keep the scatter's FP32 atomic addition, including token zero and its padding entries.
    out = logits.to(torch.float32, copy=True)
    logit_edits.apply_embedding_bias(out, edits, slots[:1].expand(rows))
    tile = 4096
    _edit_rows[(rows, triton.cdiv(vocab, tile))](
        out,
        slots,
        drafts,
        penalty.counts,
        penalty.prompt_mask,
        penalty.repetition,
        penalty.presence,
        penalty.frequency,
        penalty.active.view(torch.uint8),
        edits.ban_tokens,
        edits.ban_valid.view(torch.uint8),
        edits.ban_prefixes,
        edits.tail,
        SLOTS=capacity,
        VOCAB=vocab,
        DRAFT=drafts.shape[1],
        RULES=rules,
        TAIL=tail,
        HISTORY=triton.next_power_of_2(tail),
        TILE=tile,
        num_warps=4,
        # Inductor fuses the frequency multiply with the presence add.
        enable_fp_fusion=True,
    )
    return out
