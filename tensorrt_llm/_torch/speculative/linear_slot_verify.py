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
"""Verify a single request against a slot of the proposal buffer."""

from __future__ import annotations

from typing import TYPE_CHECKING

import torch
import triton
import triton.language as tl
from triton.language.extra import libdevice

from .linear_block_emission import sample_block_emission, start_program
from .linear_block_verify import (
    VERIFICATION_FP_OPTIONS,
    _accept_uniforms,
    _place,
    zero_padding_rows_inplace,
)
from .linear_target_probs import target_probs

if TYPE_CHECKING:
    from .interface import SpecMetadata

_FLOAT_MAX = tl.constexpr(3.4028234663852886e38)


@triton.jit
def _proposal_base(
    proposals, slots, lengths, capacity, vocab: tl.constexpr, has_lengths: tl.constexpr
):
    slot = tl.load(slots).to(tl.int64)
    # A graph warmup can precede the first slot upload. Keep the lookup in the pool.
    slot = tl.where((slot >= 0) & (slot < capacity), slot, capacity - 1)
    if has_lengths:
        length = tl.load(lengths)
    else:
        length = tl.full((), 8, tl.int32)
    return proposals + slot * 8 * vocab, length


@triton.jit
def _ratios(target, proposal, tokens, length, vocab: tl.constexpr):
    positions = tl.arange(0, 8)
    ids = tl.load(tokens + positions)
    safe = tl.minimum(tl.maximum(ids, 0), vocab - 1)
    index = positions * vocab + safe
    p = tl.load(target + index)
    q = tl.load(proposal + index, mask=positions < length, other=0.0)
    # Received tokens and unwritten suffixes are point masses.
    q = tl.where(positions < length, q, (ids == safe).to(tl.float32))
    lr = tl.where(q > 0.0, libdevice.log(p) - libdevice.log(q), -float("inf"))
    lr = tl.where(
        lr != lr,
        -float("inf"),
        tl.where(lr == -float("inf"), -_FLOAT_MAX, tl.where(lr == float("inf"), _FLOAT_MAX, lr)),
    )
    running = tl.full((), 0.0, tl.float32)
    weights = tl.full((8,), 0.0, tl.float32)
    for i in tl.static_range(8):
        total = running + tl.max(tl.where(positions == i, lr, -float("inf")), 0)
        running = tl.where(total > 0.0, 0.0, total)
        weights = tl.where(positions == i, libdevice.exp(running), weights)
    return weights


@triton.jit
def _slot_masses(
    target,
    proposals,
    tokens,
    slots,
    lengths,
    capacity,
    masses,
    invalid,
    vocab: tl.constexpr,
    has_lengths: tl.constexpr,
    pdl: tl.constexpr,
):
    start_program(pdl)
    q, length = _proposal_base(proposals, slots, lengths, capacity, vocab, has_lengths)
    w = _ratios(target, q, tokens, length, vocab)
    tile = tl.program_id(0)
    cols = tile * 1024 + tl.arange(0, 1024)
    for row in tl.static_range(8):
        prev = 1.0
        if row > 0:
            prev = tl.max(tl.where(tl.arange(0, 8) == row - 1, w, -float("inf")), 0)
        index = row * vocab + cols
        p = tl.load(target + index)
        proposal = tl.load(q + index, mask=row < length, other=0.0)
        point = (cols == tl.load(tokens + row)).to(tl.float32)
        proposal = tl.where(row < length, proposal, point)
        # Keep separate FP32 roundings for the multiply and subtract.
        value = prev * p - proposal
        residual = tl.where(value < 0.0, 0.0, value)
        bad = (proposal < 0.0) | (proposal > 1.0) | (proposal != proposal)
        tl.store(masses + tile * 8 + row, tl.sum(residual, 0))
        tl.store(invalid + tile * 8 + row, tl.max(bad.to(tl.int32), 0))


@triton.jit
def _slot_decision(
    target,
    proposals,
    tokens,
    slots,
    lengths,
    capacity,
    masses,
    invalid,
    seed_ptr,
    offset_ptr,
    count,
    selected_weight,
    use_residual,
    vocab: tl.constexpr,
    has_lengths: tl.constexpr,
    pdl: tl.constexpr,
):
    start_program(pdl)
    q, length = _proposal_base(proposals, slots, lengths, capacity, vocab, has_lengths)
    w = _ratios(target, q, tokens, length, vocab)
    j = tl.arange(0, 8)
    tiles = tl.arange(0, vocab // 1024)
    index = tiles[:, None] * 8 + j[None, :]
    mass = tl.sum(tl.load(masses + index), 0)
    valid = tl.max(tl.load(invalid + index), 0) == 0
    following = (j + 1) % 8
    lookahead = tl.gather(mass, following, axis=0)
    usable = tl.gather(valid.to(tl.int32), following, axis=0) != 0
    denom = (lookahead + 1.0) - w
    take = usable & (denom > 0.0)
    ratio = tl.div_rn(lookahead, tl.where(take, denom, 1.0))
    h = tl.where(take, ratio, (usable & (denom == 0.0)).to(tl.float32))
    h = tl.where(j == 7, tl.where(valid, w, 0.0), h)
    u = _accept_uniforms(seed_ptr, offset_ptr)
    accepted = tl.max(tl.where(u <= h.to(tl.float64), j + 1, 0), 0)
    keep = (j == accepted) & valid & (mass > 0.0)
    selected = tl.max(tl.where(j == accepted - 1, w, 0.0), 0)
    tl.store(count, accepted + 1)
    tl.store(selected_weight, tl.where(accepted == 0, 1.0, selected))
    tl.store(use_residual, tl.max(keep.to(tl.int32), 0))


@triton.jit
def _slot_emission(
    target,
    proposals,
    tokens,
    slots,
    lengths,
    capacity,
    count,
    selected_weight,
    use_residual,
    out,
    vocab: tl.constexpr,
    has_lengths: tl.constexpr,
    pdl: tl.constexpr,
):
    start_program(pdl)
    q, length = _proposal_base(proposals, slots, lengths, capacity, vocab, has_lengths)
    row = tl.load(count) - 1
    take = tl.load(use_residual) != 0
    cols = tl.program_id(0) * 1024 + tl.arange(0, 1024)
    p = tl.load(target + row * vocab + cols)
    # The bonus token has no corresponding proposal row.
    src = tl.minimum(row, 7)
    proposal = tl.load(q + src * vocab + cols, mask=take & (row < length), other=0.0)
    proposal = tl.where(row < length, proposal, (cols == tl.load(tokens + src)).to(tl.float32))
    value = tl.load(selected_weight) * p - proposal
    residual = tl.where(value < 0.0, 0.0, value)
    tl.store(out + cols, tl.where(take, residual, p))


def _verify_slot(
    tokens: torch.Tensor,
    proposals: torch.Tensor,
    slots: torch.Tensor,
    lengths: torch.Tensor | None,
    target: torch.Tensor,
    seed: torch.Tensor,
    offset: torch.Tensor,
    *,
    pdl: bool,
) -> tuple[torch.Tensor, torch.Tensor] | None:
    """Read the request slot directly and return the accepted token row and its length."""

    vocab = target.shape[-1]
    chunks = vocab // 1024
    masses = target.new_empty((chunks, 8))
    invalid = tokens.new_empty((chunks, 8))
    count = tokens.new_empty((1,))
    selected_weight = target.new_empty((1,))
    use_residual = tokens.new_empty((1,))
    weights = target.new_empty((1, vocab))
    options = dict(num_warps=4, launch_pdl=pdl, **VERIFICATION_FP_OPTIONS)
    common = (
        target,
        proposals,
        tokens,
        slots,
        lengths if lengths is not None else tokens,
        proposals.shape[0],
    )
    args = (vocab, lengths is not None, pdl)
    _slot_masses[(chunks,)](*common, masses, invalid, *args, **options)
    _slot_decision[(1,)](
        *common,
        masses,
        invalid,
        seed,
        offset,
        count,
        selected_weight,
        use_residual,
        *args,
        **options,
    )
    _slot_emission[(chunks,)](
        *common, count, selected_weight, use_residual, weights, *args, **options
    )
    emitted = sample_block_emission(weights, seed, offset, pdl=pdl)
    if emitted is None:
        return None
    accepted = tokens.new_empty((1, 9))
    _place[(1,)](tokens, emitted, count, accepted, vocab, num_warps=1)
    return accepted, count


def verify_linear_rejection(
    logits: torch.Tensor,
    tokens: torch.Tensor,
    metadata: SpecMetadata,
    seed: torch.Tensor,
    offset: torch.Tensor,
    *,
    pdl: bool,
) -> tuple[torch.Tensor, torch.Tensor] | None:
    """Verify a single edited nine-row target block, or decline unsupported layouts.

    Args:
        logits: Private FP32 target logits with eight draft rows and one bonus row.
        tokens: Draft IDs of shape [1, 8].
        metadata: Stable slot IDs, proposal buffers and sampling parameters.
        seed: The request's int64 RNG seed.
        offset: The request's int64 acceptance offset.
        pdl: Use programmatic dependent launch for verification and emission.
    """
    proposals = metadata.draft_probs
    slots = metadata.batch_slot_ids
    lengths = metadata.draft_prob_lens
    if (
        proposals is None
        or slots is None
        or not logits.is_cuda
        or logits.shape != (9, 262144)
        or logits.dtype != torch.float32
        or not logits.is_contiguous()
        or tokens.shape != (1, 8)
        or tokens.dtype not in (torch.int32, torch.int64)
        or tokens.device != logits.device
        or proposals.ndim != 3
        or proposals.shape[1:] != (8, logits.shape[1])
        or proposals.device != logits.device
        or proposals.dtype != torch.float32
        or not proposals.is_contiguous()
        or not 0 < metadata.dummy_slot_row == proposals.shape[0] - 1
        or slots.ndim != 1
        or not slots.numel()
        or slots.dtype != torch.int64
        or slots.device != logits.device
        or not slots.is_contiguous()
    ):
        return None
    for buf in (seed, offset):
        if buf.shape != (1,) or buf.dtype != torch.int64 or buf.device != logits.device:
            return None
    if lengths is not None and (
        lengths.ndim != 1
        or not lengths.numel()
        or lengths.dtype != torch.int32
        or lengths.device != logits.device
        or not lengths.is_contiguous()
    ):
        return None
    if zero_padding_rows_inplace(logits, slots[:1], metadata.dummy_slot_row, 9) is None:
        return None
    target = target_probs(
        logits, metadata.temperatures, metadata.top_ks, metadata.top_ps, metadata.min_ps
    )
    if target is None:
        return None
    return _verify_slot(
        tokens.to(torch.int32).contiguous(),
        proposals,
        slots,
        lengths,
        target,
        seed,
        offset,
        pdl=pdl,
    )
