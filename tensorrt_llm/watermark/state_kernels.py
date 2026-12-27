# Copyright (c) 2026, NVIDIA CORPORATION. All rights reserved.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#    http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
"""Fused kernels for the per-slot watermark state.

The kernels replace what would otherwise be dozens of tiny torch operations per sampling
step (the context hash alone is a chain of integer operations per context token):

* :func:`plan_windows` derives, for ``B`` requests and ``K1`` consecutive positions each, the
  seed of every position's context (and of the second key), and whether the position takes the
  keyed draw once repeated contexts are sent back to ordinary sampling.
* :func:`plan_draft` plans a single draft position and reuses the seeds of earlier drafts.
* :func:`commit_windows` advances the per-slot state (context tail, repeat ring, position
  count) by the tokens that were committed.

The hash is the one of :mod:`.prf`; the unit tests check both kernels against the plain torch
implementation in ``tensorrt_llm._torch.pyexecutor.sampler.watermark``.
"""

import torch
import triton
import triton.language as tl

from .sampling import _load_slot, _philox_uniform

__all__ = ["plan_windows", "plan_draft", "commit_windows"]


@triton.jit
def _mix64(x):
    x = x ^ (x >> 30)
    x = x * 0xBF58476D1CE4E5B9
    x = x ^ (x >> 27)
    x = x * 0x94D049BB133111EB
    return x ^ (x >> 31)


@triton.jit
def _uses_second_key(route_ptr, slot, index, alpha):
    """Whether the token ``index`` positions after the slot's committed count uses the second key.

    ``route_ptr`` holds ``(seed, offset)`` per slot; the offset turns the committed count into the
    token's index in the request's output. The routing stream is Philox under the seed at that
    index: a function of the request and the token's place in its output only, so plain and
    exact-match speculative decoding make the same choices.
    """
    route_seed = tl.load(route_ptr + 2 * slot)
    position = index + tl.load(route_ptr + 2 * slot + 1)
    key0 = (route_seed & 0xFFFFFFFF).to(tl.uint32)
    key1 = ((route_seed >> 32) & 0xFFFFFFFF).to(tl.uint32)
    return _philox_uniform(position.to(tl.uint32), key0, key1) < alpha


@triton.jit
def _context_seed(
    tail_row_ptr, drafts_row_ptr, position, key, WIDTH: tl.constexpr, K: tl.constexpr
):
    """Seed of the window position ``position``: hash of ``(tail ++ drafts)[position : position + WIDTH]``."""
    seed = key
    for c in tl.static_range(WIDTH):
        index = position + c
        from_tail = index < WIDTH
        token = tl.load(tail_row_ptr + tl.minimum(index, WIDTH - 1), mask=from_tail, other=0)
        if K > 0:
            draft = tl.load(
                drafts_row_ptr + tl.maximum(index - WIDTH, 0), mask=index >= WIDTH, other=0
            )
            token = tl.where(from_tail, token, draft)
        token = token.to(tl.uint64) & 0xFFFFFFFF
        seed = _mix64((seed ^ token) + 0x9E3779B97F4A7C15)
    return seed


@triton.jit
def _plan_draft_kernel(
    slots_ptr,
    slot_count,
    enabled_ptr,
    drafts_ptr,
    prior_seeds_ptr,
    tail_ptr,
    count_ptr,
    ring_ptr,
    skip_ptr,
    keys_ptr,
    seeds_ptr,
    active_ptr,
    stride_slots,
    stride_enabled,
    stride_drafts,
    stride_seeds,
    stride_prior,
    stride_tail,
    stride_ring,
    ring_size,
    WIDTH: tl.constexpr,
    PRIOR: tl.constexpr,
    DEDUPE: tl.constexpr,
    SKIP: tl.constexpr,
    BLOCK: tl.constexpr,
):
    row = tl.program_id(0).to(tl.int64)
    slot = _load_slot(slots_ptr + row * stride_slots, slot_count)
    key = tl.load(keys_ptr).to(tl.uint64)
    tail = tail_ptr + slot * stride_tail
    drafts = drafts_ptr + row * stride_drafts
    seed = _context_seed(tail, drafts, PRIOR, key, WIDTH, PRIOR).to(tl.int64, bitcast=True)
    tl.store(seeds_ptr + row, seed)

    active = tl.load(enabled_ptr + row * stride_enabled) != 0
    if SKIP:
        active = active & (tl.load(skip_ptr + slot) <= PRIOR)
    if DEDUPE:
        for i in tl.static_range(PRIOR):
            earlier = tl.load(prior_seeds_ptr + row * stride_seeds + i * stride_prior)
            active = active & ((earlier != seed) | (PRIOR - i > ring_size))

        # Earlier drafts displace the oldest committed contexts. Scan just the remaining
        # suffix ending at the next write position, wrapping at most once.
        count = tl.load(count_ptr + slot)
        end = (count % ring_size).to(tl.int32)
        remaining = tl.minimum(count, tl.maximum(ring_size - PRIOR, 0)).to(tl.int32)
        length = tl.where(active, remaining, 0)
        seen = tl.zeros([BLOCK], dtype=tl.int32)
        for start in range(0, length, BLOCK):
            offsets = start + tl.arange(0, BLOCK)
            indices = end - length + offsets
            indices = tl.where(indices < 0, indices + ring_size, indices)
            valid = offsets < length
            values = tl.load(ring_ptr + slot * stride_ring + indices, mask=valid, other=0)
            seen |= (valid & (values == seed)).to(tl.int32)
        active = active & (tl.max(seen, axis=0) == 0)
    tl.store(active_ptr + row, active)


def plan_draft(
    slots: torch.Tensor,
    enabled: torch.Tensor,
    drafts: torch.Tensor,
    prior_seeds: torch.Tensor,
    tail: torch.Tensor,
    count: torch.Tensor,
    ring: torch.Tensor | None,
    ring_size: int,
    skip: torch.Tensor | None,
    keys: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Return the next int64 seed and bool activity mask for each of B requests.

    The int64 slots and bool flags have shape [B]. Draft IDs and seeds are [B, i]
    views into the full draft buffers. Each row has i previous positions. The slot
    state and keys have the same layout as in `plan_windows`.
    """
    batch, prior = drafts.shape
    seeds = torch.empty(batch, dtype=torch.int64, device=slots.device)
    active = torch.empty(batch, dtype=torch.bool, device=slots.device)
    with torch.cuda.device(slots.device):
        _plan_draft_kernel[(batch,)](
            slots,
            tail.shape[0],
            enabled,
            drafts,
            prior_seeds,
            tail,
            count,
            ring if ring is not None else tail,
            skip if skip is not None else count,
            keys,
            seeds,
            active,
            slots.stride(0),
            enabled.stride(0),
            drafts.stride(0),
            prior_seeds.stride(0),
            prior_seeds.stride(1),
            tail.stride(0),
            ring.stride(0) if ring is not None else 0,
            ring_size,
            WIDTH=tail.shape[1],
            PRIOR=prior,
            DEDUPE=ring is not None,
            SKIP=skip is not None,
            BLOCK=min(1024, triton.next_power_of_2(ring_size)),
            num_warps=4 if ring is not None else 1,
        )
    return seeds, active


@triton.jit
def _plan_kernel(
    slots_ptr,
    slot_count,
    enabled_ptr,
    tail_ptr,
    drafts_ptr,
    count_ptr,
    ring_ptr,
    skip_ptr,
    seeds_ptr,
    seeds2_ptr,
    active_ptr,
    keys_ptr,
    route_ptr,
    draw_ptr,
    stride_slots,
    stride_enabled,
    stride_tail,
    stride_drafts,
    stride_ring,
    ring_size,
    alpha,
    WIDTH: tl.constexpr,
    K: tl.constexpr,
    DEDUPE: tl.constexpr,
    DUAL: tl.constexpr,
    ROUTE: tl.constexpr,
    SKIP: tl.constexpr,
    BLOCK_RING: tl.constexpr,
):
    request = tl.program_id(0)
    position = tl.program_id(1)
    num_positions = K + 1
    slot = _load_slot(slots_ptr + request.to(tl.int64) * stride_slots, slot_count)
    tail_row = tail_ptr + slot * stride_tail
    drafts_row = drafts_ptr + request.to(tl.int64) * stride_drafts
    key = tl.load(keys_ptr).to(tl.uint64)
    seed = _context_seed(tail_row, drafts_row, position, key, WIDTH, K)
    seed_signed = seed.to(tl.int64, bitcast=True)
    out = request * num_positions + position
    tl.store(seeds_ptr + out, seed_signed)
    if DUAL:
        key2 = tl.load(keys_ptr + 1).to(tl.uint64)
        seed2 = _context_seed(tail_row, drafts_row, position, key2, WIDTH, K)
        seed2_signed = seed2.to(tl.int64, bitcast=True)
        tl.store(seeds2_ptr + out, seed2_signed)
        if ROUTE:
            # The seed this position is drawn with; `seeds` stays the context's identity, which
            # the repeat check and the repeat ring compare.
            index = tl.load(count_ptr + slot) + position
            use_second = _uses_second_key(route_ptr, slot, index, alpha)
            tl.store(draw_ptr + out, tl.where(use_second, seed2_signed, seed_signed))
    active = tl.load(enabled_ptr + request.to(tl.int64) * stride_enabled) != 0
    if SKIP:
        # The first generated tokens of a request stay unwatermarked.
        active = active & (position >= tl.load(skip_ptr + slot))
    if DEDUPE:
        recorded = tl.load(count_ptr + slot)
        filled = tl.minimum(recorded, ring_size)
        ring_row = ring_ptr + slot * stride_ring
        seen = tl.zeros([BLOCK_RING], dtype=tl.int32)
        for start in range(0, ring_size, BLOCK_RING):
            offsets = start + tl.arange(0, BLOCK_RING)
            values = tl.load(ring_row + offsets, mask=offsets < filled, other=0)
            # Position `position` of the window sees the last `ring_size` contexts, so the
            # `position` oldest entries of the ring have expired by then.
            age = (recorded - 1 - offsets) % ring_size
            visible = (offsets < filled) & (age <= ring_size - 1 - position)
            seen |= ((values == seed_signed) & visible).to(tl.int32)
        repeated = tl.max(seen, axis=0) != 0
        # A context equal to the context of an earlier position of the same window.
        for earlier in range(0, position):
            other = _context_seed(tail_row, drafts_row, earlier, key, WIDTH, K)
            repeated = repeated | ((other == seed) & (position - earlier <= ring_size))
        active = active & (~repeated)
    tl.store(active_ptr + out, active.to(tl.int8))


def plan_windows(
    slots: torch.Tensor,
    enabled: torch.Tensor,
    tail: torch.Tensor,
    count: torch.Tensor,
    ring: torch.Tensor | None,
    ring_size: int,
    keys: torch.Tensor,
    dual: bool,
    drafts: torch.Tensor | None,
    skip: torch.Tensor | None = None,
    route_state: torch.Tensor | None = None,
    alpha: float = 0.0,
):
    """Seeds and activity of ``B`` windows of ``K + 1`` positions.

    Args:
        slots: ``[B]`` int64 sequence slots.
        enabled: ``[B]`` bool.
        tail: ``[rows, width]`` int64 per-slot context tail.
        count: ``[rows]`` int64 positions recorded per slot.
        ring: ``[rows, ring_size + 1]`` int64 repeat ring (``None`` disables the repeat check).
        keys: ``[2]`` int64 tensor holding the primary and the second key (bit patterns of
            values in ``[0, 2**64)``); the second is used only when ``dual``.
        dual: whether to also return the seeds of the second key.
        drafts: optional ``[B, K]`` draft tokens the window verifies.
        skip: optional ``[rows]`` int64, generated tokens each slot still leaves unwatermarked.
        route_state: optional ``[rows, 2]`` int64 routing ``(seed, offset)`` per slot (requires
            ``dual``). With it, each position is drawn under the first key or, with probability
            ``alpha``, the second one, see :func:`_uses_second_key`.
        alpha: the probability of the second key.

    Returns:
        ``(seeds [B, K+1] int64, seeds2 [B, K+1] int64 or None, active [B, K+1] bool,
        draw [B, K+1] int64 or None)``; ``draw`` holds the seed each position is drawn with when
        routing, ``seeds`` always the first key's.
    """
    batch = slots.shape[0]
    num_drafts = 0 if drafts is None else drafts.shape[1]
    width = tail.shape[1]
    seeds = torch.empty((batch, num_drafts + 1), dtype=torch.int64, device=slots.device)
    seeds2 = torch.empty_like(seeds) if dual else seeds
    route = route_state is not None
    assert not route or dual, "routing needs the second key"
    draw = torch.empty_like(seeds) if route else seeds
    active = torch.empty((batch, num_drafts + 1), dtype=torch.int8, device=slots.device)
    if drafts is not None:
        drafts = drafts.to(torch.int64).contiguous()
    _plan_kernel[(batch, num_drafts + 1)](
        slots,
        tail.shape[0],
        enabled,
        tail,
        drafts if drafts is not None else tail,
        count,
        ring if ring is not None else tail,
        skip if skip is not None else count,
        seeds,
        seeds2,
        active,
        keys,
        route_state if route else count,
        draw,
        slots.stride(0),
        enabled.stride(0),
        tail.stride(0),
        drafts.stride(0) if drafts is not None else 0,
        ring.stride(0) if ring is not None else 0,
        ring_size,
        alpha,
        WIDTH=width,
        K=num_drafts,
        DEDUPE=ring is not None,
        DUAL=dual,
        ROUTE=route,
        SKIP=skip is not None,
        BLOCK_RING=1024,
    )
    return seeds, (seeds2 if dual else None), active.to(torch.bool), (draw if route else None)


@triton.jit
def _commit_kernel(
    slots_ptr,
    slot_count,
    enabled_ptr,
    accepted_ptr,
    num_accepted_ptr,
    seeds_ptr,
    tail_ptr,
    count_ptr,
    ring_ptr,
    skip_ptr,
    stride_slots,
    stride_enabled,
    stride_accepted,
    stride_tail,
    stride_ring,
    ring_size,
    WIDTH: tl.constexpr,
    BLOCK_WIDTH: tl.constexpr,
    K1: tl.constexpr,
    DEDUPE: tl.constexpr,
    SKIP: tl.constexpr,
):
    request = tl.program_id(0)
    slot = _load_slot(slots_ptr + request.to(tl.int64) * stride_slots, slot_count)
    enabled = tl.load(enabled_ptr + request.to(tl.int64) * stride_enabled) != 0
    committed = tl.where(enabled, tl.load(num_accepted_ptr + request).to(tl.int64), 0)
    # New tail: the last WIDTH tokens of (old tail ++ the committed tokens).
    lane = tl.arange(0, BLOCK_WIDTH)
    lane_mask = lane < WIDTH
    index = committed + lane
    tail_row = tail_ptr + slot * stride_tail
    old = tl.load(
        tail_row + tl.minimum(index, WIDTH - 1), mask=lane_mask & (index < WIDTH), other=0
    )
    new = tl.load(
        accepted_ptr + request.to(tl.int64) * stride_accepted + tl.maximum(index - WIDTH, 0),
        mask=lane_mask & (index >= WIDTH),
        other=0,
    ).to(tl.int64)
    advanced = tl.where(index < WIDTH, old, new)
    count = tl.load(count_ptr + slot)
    tl.store(tail_row + lane, advanced, mask=lane_mask)
    if DEDUPE:
        ring_row = ring_ptr + slot * stride_ring
        for position in tl.static_range(K1):
            seed = tl.load(seeds_ptr + request * K1 + position)
            target = (count + position) % ring_size
            tl.store(ring_row + target, seed, mask=position < committed)
    tl.store(count_ptr + slot, count + committed)
    if SKIP:
        remaining = tl.load(skip_ptr + slot)
        tl.store(skip_ptr + slot, tl.maximum(remaining - committed, 0))


def commit_windows(
    slots: torch.Tensor,
    enabled: torch.Tensor,
    accepted_tokens: torch.Tensor,
    num_accepted: torch.Tensor,
    seeds: torch.Tensor,
    tail: torch.Tensor,
    count: torch.Tensor,
    ring: torch.Tensor | None,
    ring_size: int,
    skip: torch.Tensor | None = None,
) -> None:
    """Advance the per-slot state by the committed tokens of ``B`` windows.

    ``accepted_tokens`` is ``[B, K1]`` (the tokens of each window), ``num_accepted`` ``[B]`` how
    many of them were committed and ``seeds`` the ``[B, K1]`` seeds :func:`plan_windows`
    returned. Requests that are not ``enabled`` leave their slot untouched. Slots must be
    distinct among the enabled requests. ``skip`` (``[rows]``, optional) counts down the generated
    tokens a slot still leaves unwatermarked.
    """
    batch, num_positions = seeds.shape
    accepted_tokens = accepted_tokens.contiguous()
    width = tail.shape[1]
    _commit_kernel[(batch,)](
        slots,
        tail.shape[0],
        enabled,
        accepted_tokens,
        num_accepted,
        seeds,
        tail,
        count,
        ring if ring is not None else tail,
        skip if skip is not None else count,
        slots.stride(0),
        enabled.stride(0),
        accepted_tokens.stride(0),
        tail.stride(0),
        ring.stride(0) if ring is not None else 0,
        ring_size,
        WIDTH=width,
        BLOCK_WIDTH=triton.next_power_of_2(width),
        K1=num_positions,
        DEDUPE=ring is not None,
        SKIP=skip is not None,
    )
