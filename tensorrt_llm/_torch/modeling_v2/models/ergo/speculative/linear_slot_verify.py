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
"""Verify request blocks against their proposal slots."""

from __future__ import annotations

from collections.abc import Callable
from typing import TYPE_CHECKING

import torch
import triton
import triton.language as tl
from triton.language.extra import libdevice

from . import DEP16_MAX_BATCH, TP_LINEAR_MAX_BATCH
from .linear_block_emission import sample_block_emission, start_program
from .linear_block_verify import (
    VERIFICATION_FP_OPTIONS,
    _accept_uniforms,
    _invalid_proposal,
    _place,
    _positive_residual,
    _select_prefix,
    zero_padding_rows_inplace,
)
from .linear_target_probs import target_probs

if TYPE_CHECKING:
    from tensorrt_llm._torch.speculative.interface import SpecMetadata, SpecWorkerBase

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
    # Padding requests share the final slot. Batched samplers leave its contents untouched.
    length = tl.where(slot == capacity - 1, 0, length)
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
    request = tl.program_id(1)
    tokens += request * 8
    target += request * 9 * vocab
    q, length = _proposal_base(
        proposals, slots + request, lengths + request, capacity, vocab, has_lengths
    )
    w = _ratios(target, q, tokens, length, vocab)
    tile = tl.program_id(0)
    masses += request * (vocab // 1024) * 8
    invalid += request * (vocab // 1024) * 8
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
        residual = _positive_residual(p, proposal, prev)
        tl.store(masses + tile * 8 + row, tl.sum(residual, 0))
        tl.store(invalid + tile * 8 + row, _invalid_proposal(proposal))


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
    request = tl.program_id(1)
    tokens += request * 8
    target += request * 9 * vocab
    q, length = _proposal_base(
        proposals, slots + request, lengths + request, capacity, vocab, has_lengths
    )
    w = _ratios(target, q, tokens, length, vocab)
    j = tl.arange(0, 8)
    tiles = tl.arange(0, vocab // 1024)
    index = (request * (vocab // 1024) + tiles[:, None]) * 8 + j[None, :]
    mass = tl.sum(tl.load(masses + index), 0)
    bad = tl.max(tl.load(invalid + index), 0)
    _, accepted, keep = _select_prefix(
        w, mass, bad, _accept_uniforms(seed_ptr + request, offset_ptr + request)
    )
    selected = tl.max(tl.where(j == accepted - 1, w, 0.0), 0)
    tl.store(count + request, accepted + 1)
    tl.store(selected_weight + request, tl.where(accepted == 0, 1.0, selected))
    tl.store(use_residual + request, keep)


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
    request = tl.program_id(1)
    tokens += request * 8
    target += request * 9 * vocab
    q, length = _proposal_base(
        proposals, slots + request, lengths + request, capacity, vocab, has_lengths
    )
    row = tl.load(count + request) - 1
    take = tl.load(use_residual + request) != 0
    cols = tl.program_id(0) * 1024 + tl.arange(0, 1024)
    p = tl.load(target + row * vocab + cols)
    # The bonus token has no corresponding proposal row.
    src = tl.minimum(row, 7)
    proposal = tl.load(q + src * vocab + cols, mask=take & (row < length), other=0.0)
    proposal = tl.where(row < length, proposal, (cols == tl.load(tokens + src)).to(tl.float32))
    residual = _positive_residual(p, proposal, tl.load(selected_weight + request))
    tl.store(out + request * vocab + cols, tl.where(take, residual, p))


def _verify_slot(
    tokens: torch.Tensor,
    proposals: torch.Tensor,
    slots: torch.Tensor,
    lengths: torch.Tensor | None,
    target: torch.Tensor,
    seed: torch.Tensor,
    offset: torch.Tensor,
    *,
    sample_emitted: Callable[[torch.Tensor], torch.Tensor] | None,
    pdl: bool,
) -> tuple[torch.Tensor, torch.Tensor] | None:
    """Read request slots directly and return accepted tokens and lengths."""

    vocab = target.shape[-1]
    batch = tokens.shape[0]
    chunks = vocab // 1024
    masses = target.new_empty((batch, chunks, 8))
    invalid = tokens.new_empty((batch, chunks, 8))
    count = tokens.new_empty((batch,))
    selected_weight = target.new_empty((batch,))
    use_residual = tokens.new_empty((batch,))
    weights = target.new_empty((batch, vocab))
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
    _slot_masses[(chunks, batch)](*common, masses, invalid, *args, **options)
    _slot_decision[(1, batch)](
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
    _slot_emission[(chunks, batch)](
        *common, count, selected_weight, use_residual, weights, *args, **options
    )
    emitted = (
        sample_emitted(weights)
        if sample_emitted is not None
        else sample_block_emission(weights, seed, offset, pdl=pdl)
    )
    if emitted is None:
        return None
    accepted = tokens.new_empty((batch, 9))
    _place[(batch,)](tokens, emitted, count, accepted, vocab, num_warps=1)
    return accepted, count


def verify_linear_rejection(
    logits: torch.Tensor,
    tokens: torch.Tensor,
    metadata: SpecMetadata,
    seed: torch.Tensor,
    offset: torch.Tensor,
    *,
    pdl: bool,
    worker: SpecWorkerBase | None = None,
    max_batch: int = TP_LINEAR_MAX_BATCH,
) -> tuple[torch.Tensor, torch.Tensor] | None:
    """Verify each edited nine-row target block, or decline unsupported layouts.

    Args:
        logits: Private FP32 target logits with eight draft rows and one bonus row.
        tokens: Draft IDs of shape [batch, 8].
        metadata: Stable slot IDs, proposal buffers and sampling parameters.
        seed: The request's int64 RNG seed.
        offset: The request's int64 acceptance offset.
        pdl: Use programmatic dependent launch for verification and emission.
        worker: The engine sampler for batched generation, if enabled.
        max_batch: Request limit for the bound worker layout.
    """
    if tokens.ndim != 2:
        return None
    batch = tokens.shape[0]
    proposals = metadata.draft_probs
    slots = metadata.batch_slot_ids
    lengths = metadata.draft_prob_lens
    if (
        proposals is None
        or slots is None
        or not logits.is_cuda
        or not 1 <= batch <= (max_batch if worker is not None else 1) <= DEP16_MAX_BATCH
        or logits.shape != (batch * 9, 262144)
        or logits.dtype != torch.float32
        or not logits.is_contiguous()
        or tokens.shape[1] != 8
        or tokens.dtype not in (torch.int32, torch.int64)
        or tokens.device != logits.device
        or proposals.ndim != 3
        or proposals.shape[1:] != (8, logits.shape[1])
        or proposals.device != logits.device
        or proposals.dtype != torch.float32
        or not proposals.is_contiguous()
        or not 0 < metadata.dummy_slot_row == proposals.shape[0] - 1
        or slots.ndim != 1
        or slots.numel() < batch
        or slots.dtype != torch.int64
        or slots.device != logits.device
        or not slots.is_contiguous()
    ):
        return None
    for buf in (seed, offset):
        if (
            buf.shape != (batch,)
            or not buf.is_contiguous()
            or buf.dtype != torch.int64
            or buf.device != logits.device
        ):
            return None
    if lengths is not None and (
        lengths.ndim != 1
        or lengths.numel() < batch
        or lengths.dtype != torch.int32
        or lengths.device != logits.device
        or not lengths.is_contiguous()
    ):
        return None
    if zero_padding_rows_inplace(logits, slots[:batch], metadata.dummy_slot_row, 9) is None:
        return None
    sample_emitted = None
    if worker is None:
        target = target_probs(
            logits, metadata.temperatures, metadata.top_ks, metadata.top_ps, metadata.min_ps
        )
    else:
        stop = batch * 9
        # Batched targets use the same filters and emitted-token draw as the engine.
        target = worker._compute_probs_from_logits(
            metadata.advanced_sampling_mode,
            logits,
            metadata.temperatures[:stop],
            metadata.top_ks[:stop],
            metadata.top_ps[:stop],
            metadata.min_ps[:stop],
        )
        sample_emitted = worker._block_emission_sampler(metadata, seed, offset)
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
        sample_emitted=sample_emitted,
        pdl=pdl,
    )
