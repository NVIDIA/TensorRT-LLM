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
"""Keyed Gumbel-max token selection.

Given a row's probabilities ``p`` (already filtered by temperature, top-k, top-p and
min-p) and a per-row seed, the token is ``argmin_v (-ln u_v) / p_v`` where
``u_v = philox_uniform(seed, v)``. With ``u_v`` uniform and independent this is an exact
sample from ``p``; with ``u_v`` derived from a secret key it is deterministic given the
context, which is what the detector exploits.

The random numbers are integer-derived and bit-identical to ``prf.philox_uniform``. Only
the argmin involves floating point, and the detector never recomputes it.
"""

from math import gcd
from typing import Optional

import torch
import triton
import triton.language as tl

from .prf import philox_uniform_torch

__all__ = [
    "gumbel_sample_draft_step",
    "gumbel_sample_from_probs",
    "gumbel_sample_reference",
    "keyed_recovery",
]

_BLOCK = 1024
_INT32_MAX = 2147483647


@triton.jit
def _load_slot(slot_ptr, capacity):
    """Guard the address even when Python and Triton debug checks are disabled."""
    slot = tl.load(slot_ptr).to(tl.int64)
    # The unsigned comparison catches negative IDs too. Return the checked ID
    # from the instruction so no dependent address can be used before the trap.
    return tl.inline_asm_elementwise(
        "{ .reg .pred bad; setp.ge.u64 bad, $1, $2; @bad trap; mov.b64 $0, $1; }",
        "=l,l,l",
        [slot, tl.cast(capacity, tl.int64)],
        dtype=tl.int64,
        is_pure=False,
        pack=1,
    )


@triton.jit
def _philox_uniform(token, key0, key1):
    """First Philox4x32-10 output word for counter ``(token, 0, 0, 0)`` mapped to (0, 1)."""
    c0 = token
    c1 = tl.zeros_like(token)
    c2 = tl.zeros_like(token)
    c3 = tl.zeros_like(token)
    k0 = key0
    k1 = key1
    for _ in tl.static_range(10):
        hi0 = tl.umulhi(c0, 0xD2511F53)
        lo0 = c0 * 0xD2511F53
        hi1 = tl.umulhi(c2, 0xCD9E8D57)
        lo1 = c2 * 0xCD9E8D57
        n0 = hi1 ^ c1 ^ k0
        n2 = hi0 ^ c3 ^ k1
        c0 = n0
        c1 = lo1
        c2 = n2
        c3 = lo0
        k0 = k0 + 0x9E3779B9
        k1 = k1 + 0xBB67AE85
    return ((c0 >> 9) * 2 + 1).to(tl.float32) * (1.0 / 16777216.0)


@triton.jit
def _lowest_score_and_index(scores, indices):
    lowest = tl.min(scores, axis=0)
    # The lowest column wins exact ties independently of how the row is partitioned.
    winner = tl.min(tl.where(scores == lowest, indices, 2147483647), axis=0)
    return lowest, winner


@triton.jit
def _gumbel_scan_kernel(
    probs_ptr,
    seeds_ptr,
    active_ptr,
    id_map_ptr,
    out_ptr,
    partial_score_ptr,
    partial_index_ptr,
    vocab_size,
    stride_row,
    chunk,
    num_splits,
    HAS_ACTIVE: tl.constexpr,
    HAS_ID_MAP: tl.constexpr,
    slots_ptr,
    draft_probs_ptr,
    draft_strides,
    slot_count,
    WRITE_PARTIAL: tl.constexpr,
    BLOCK: tl.constexpr,
):
    row = tl.program_id(0)
    split = tl.program_id(1)
    enabled = tl.full((), 1, tl.int1)
    if HAS_ACTIVE:
        enabled = tl.load(active_ptr + row) != 0
    limit = tl.where(enabled, vocab_size, 0)
    if slots_ptr is not None:
        # Real requests have unique slots. Multiple padding rows can share
        # the final scratch slot. Let only the first padding row write it.
        slot = _load_slot(slots_ptr + row, slot_count)
        writer = tl.full((), 1, tl.int1)
        if slot == slot_count - 1:
            for first in range(0, row, BLOCK):
                prior = first + tl.arange(0, BLOCK)
                prior_slots = tl.load(slots_ptr + prior, mask=prior < row, other=-1)
                writer = writer & (tl.max((prior_slots == slot).to(tl.int32), axis=0) == 0)
        # The rejection sampler also needs unwatermarked draft probabilities.
        limit = tl.where(enabled | writer, vocab_size, 0)
    low = split * chunk
    high = tl.minimum(low + chunk, limit)
    seed = tl.load(seeds_ptr + row)
    key0 = (seed & 0xFFFFFFFF).to(tl.uint32)
    key1 = ((seed >> 32) & 0xFFFFFFFF).to(tl.uint32)
    inf = float("inf")
    best_score = tl.full([BLOCK], inf, dtype=tl.float32)
    best_index = tl.zeros([BLOCK], dtype=tl.int32)
    for start in range(low, high, BLOCK):
        offsets = start + tl.arange(0, BLOCK)
        in_range = offsets < high
        prob = tl.load(
            probs_ptr + row.to(tl.int64) * stride_row + offsets, mask=in_range, other=0.0
        )
        draw = enabled
        if slots_ptr is not None:
            tl.store(
                draft_probs_ptr + slot * draft_strides[0] + offsets.to(tl.int64) * draft_strides[1],
                prob,
                mask=in_range & writer,
            )
            # Philox is indexed by column. Skipping a tile that cannot win
            # leaves the counters of every other tile unchanged.
            draw = draw & (tl.max((prob > 0.0).to(tl.int32), axis=0) != 0)
        if draw:
            counters = offsets
            if HAS_ID_MAP:
                counters = tl.load(id_map_ptr + offsets, mask=in_range, other=0)
            uniform = _philox_uniform(counters.to(tl.uint32), key0, key1)
            score = tl.where(in_range & (prob > 0.0), -tl.log(uniform) / prob, inf)
            better = score < best_score
            best_score = tl.where(better, score, best_score)
            best_index = tl.where(better, offsets, best_index)
    lowest, winner = _lowest_score_and_index(best_score, best_index)
    if WRITE_PARTIAL:
        tl.store(partial_score_ptr + row * num_splits + split, lowest)
        tl.store(partial_index_ptr + row * num_splits + split, winner)
    else:
        tl.store(out_ptr + row, tl.where(limit > 0, tl.minimum(winner, vocab_size - 1), -1))


@triton.jit
def _gumbel_reduce_kernel(
    partial_score_ptr,
    partial_index_ptr,
    active_ptr,
    out_ptr,
    num_splits,
    vocab_size,
    draft_tokens_ptr,
    seeds_ptr,
    draft_ids_out_ptr,
    draft_seeds_out_ptr,
    draft_strides,
    HAS_ACTIVE: tl.constexpr,
    BLOCK_SPLITS: tl.constexpr,
):
    row = tl.program_id(0)
    lane = tl.arange(0, BLOCK_SPLITS)
    in_range = lane < num_splits
    score = tl.load(partial_score_ptr + row * num_splits + lane, mask=in_range, other=float("inf"))
    index = tl.load(partial_index_ptr + row * num_splits + lane, mask=in_range, other=2147483647)
    _, winner = _lowest_score_and_index(score, index)
    winner = tl.minimum(winner, vocab_size - 1)
    if HAS_ACTIVE:
        fallback = -1
        if draft_tokens_ptr is not None:
            fallback = tl.load(draft_tokens_ptr + row * draft_strides[0]).to(tl.int32)
        winner = tl.where(tl.load(active_ptr + row) != 0, winner, fallback)
    if draft_tokens_ptr is not None:
        # Even inactive rows advance the draft history with the unkeyed token and its seed.
        tl.store(draft_ids_out_ptr + row * draft_strides[1], winner.to(tl.int64))
        tl.store(draft_seeds_out_ptr + row * draft_strides[2], tl.load(seeds_ptr + row))
    tl.store(out_ptr + row, winner)


_SM_COUNT: dict[int, int] = {}


def _num_splits(device: torch.device, num_rows: int, vocab_size: int) -> int:
    """How many programs share one row, so the scan fills the device even for small batches."""
    index = device.index if device.index is not None else torch.cuda.current_device()
    if index not in _SM_COUNT:
        _SM_COUNT[index] = torch.cuda.get_device_properties(index).multi_processor_count
    target_programs = 2 * _SM_COUNT[index]
    splits = max(1, min(32, -(-target_programs // max(num_rows, 1))))
    return min(splits, max(1, vocab_size // (4 * _BLOCK)))


def _split_shape(device: torch.device, rows: int, vocab: int) -> tuple[int, int]:
    splits = _num_splits(device, rows, vocab)
    chunk = triton.cdiv(triton.cdiv(vocab, splits), _BLOCK) * _BLOCK
    return triton.cdiv(vocab, chunk), chunk


def _draft_scan_shape(rows: int, vocab: int) -> tuple[int, int, int, int]:
    """Return split count, chunk, block and warps for the two speculative scans."""
    # Short tiles skip zeros left by top-p filtering. A single row benefits from
    # wider tiles to fill the device with the same number of split programs.
    block, warps = (_BLOCK, 4) if rows == 1 else (256, 2)
    chunk = _BLOCK
    return triton.cdiv(vocab, chunk), chunk, block, warps


def gumbel_sample_from_probs(
    probs: torch.Tensor,
    seeds: torch.Tensor,
    active: Optional[torch.Tensor] = None,
    id_map: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """Sample one token per row with the keyed Gumbel-max rule.

    Args:
        probs: ``[R, V]`` float32 probabilities (rows sum to 1, zeros allowed).
        seeds: ``[R]`` int64 per-row seeds from ``prf.context_seeds_torch``.
        active: optional ``[R]`` bool; rows that are False are skipped and yield -1.
        id_map: optional ``[V]`` integer tensor giving the id each column takes in the random
            stream (the target-vocabulary id of a draft-vocabulary column). The returned
            tokens are still column indices.

    Returns:
        ``[R]`` int32 token ids.
    """
    return _sample_from_probs(probs, seeds, active, id_map)


def _overlapping_rows(buffer: torch.Tensor) -> bool:
    """Whether any two elements in a two-dimensional writable view share storage."""
    rows, cols = buffer.shape
    row_stride, col_stride = buffer.stride()
    if not rows or not cols:
        return False
    if not row_stride or not col_stride:
        return (rows > 1 and not row_stride) or (cols > 1 and not col_stride)
    if row_stride >= cols * col_stride or col_stride >= rows * row_stride:
        return False
    # The smallest collision spans col_stride / gcd rows and row_stride / gcd columns.
    divisor = gcd(row_stride, col_stride)
    return col_stride // divisor < rows and row_stride // divisor < cols


def gumbel_sample_draft_step(
    probs: torch.Tensor,
    seeds: torch.Tensor,
    active: torch.Tensor,
    draft_tokens: torch.Tensor,
    draft_ids_out: torch.Tensor,
    draft_seeds_out: torch.Tensor,
    slots: Optional[torch.Tensor] = None,
    draft_probs_out: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """Select and record a draft when the draft and target vocabularies coincide.

    When supplied, ``draft_probs_out`` is this step's [slot, vocab] view of the rejection
    buffer. Every real slot is unique. Padding rows share its final slot.
    """
    # These checks use only tensor metadata. Even with optimized Python, never
    # launch a fused store with a short row, a broadcast output or a foreign pointer.
    if probs.ndim != 2 or probs.dtype != torch.float32 or probs.stride(1) != 1:
        raise ValueError("probs must be float32 [rows, vocab] with contiguous columns")
    rows, vocab = probs.shape
    device = probs.device
    shape = (rows,)
    if rows and (not probs.is_cuda or not vocab):
        raise ValueError("Nonempty draft probabilities require CUDA and a positive vocabulary")
    if (
        seeds.shape != shape
        or seeds.dtype != torch.int64
        or active.shape != shape
        or active.dtype != torch.bool
        or draft_tokens.shape != shape
        or draft_tokens.dtype not in (torch.int32, torch.int64)
    ):
        raise ValueError("Expected one int64 seed, bool mask and integer draft token per row")
    if (
        draft_ids_out.shape != shape
        or draft_ids_out.dtype not in (torch.int32, torch.int64)
        or draft_seeds_out.shape != shape
        or draft_seeds_out.dtype != torch.int64
        or (rows > 1 and (draft_ids_out.stride(0) == 0 or draft_seeds_out.stride(0) == 0))
    ):
        raise ValueError("Draft outputs require one writable integer ID and int64 seed per row")
    if not (
        device
        == seeds.device
        == active.device
        == draft_tokens.device
        == draft_ids_out.device
        == draft_seeds_out.device
    ):
        raise ValueError("Draft inputs and outputs must share a device")
    if draft_probs_out is None:
        if slots is not None:
            raise ValueError("slots require draft_probs_out")
    elif (
        slots is None
        or slots.shape != shape
        or slots.dtype not in (torch.int32, torch.int64)
        or slots.device != device
        or draft_probs_out.device != device
        or draft_probs_out.ndim != 2
        or draft_probs_out.dtype != torch.float32
        or draft_probs_out.shape[1] != vocab
        or (rows and not draft_probs_out.shape[0])
        or _overlapping_rows(draft_probs_out)
    ):
        raise ValueError(
            "Expected integer slots [rows] and writable float32 probabilities [slots, vocab]"
        )
    return _sample_from_probs(
        probs,
        seeds.contiguous(),
        active.contiguous(),
        None,
        draft_tokens,
        draft_ids_out,
        draft_seeds_out,
        slots,
        draft_probs_out,
    )


def _sample_from_probs(
    probs: torch.Tensor,
    seeds: torch.Tensor,
    active: Optional[torch.Tensor],
    id_map: Optional[torch.Tensor],
    draft_tokens: Optional[torch.Tensor] = None,
    draft_ids_out: Optional[torch.Tensor] = None,
    draft_seeds_out: Optional[torch.Tensor] = None,
    slots: Optional[torch.Tensor] = None,
    draft_probs_out: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    if draft_tokens is None:
        assert probs.dim() == 2 and probs.dtype == torch.float32
        assert seeds.shape == (probs.shape[0],) and seeds.dtype == torch.int64
        assert probs.stride(1) == 1
        if id_map is not None:
            assert id_map.shape == (probs.shape[1],) and not id_map.dtype.is_floating_point
        if active is not None:
            assert active.shape == seeds.shape and active.dtype == torch.bool
    num_rows, vocab_size = probs.shape
    out = torch.empty(num_rows, dtype=torch.int32, device=probs.device)
    if num_rows == 0:
        return out
    if draft_probs_out is None:
        slot_count = 0
        strides = (0, 0)
        block, warps = _BLOCK, 4
        splits, chunk = _split_shape(probs.device, num_rows, vocab_size)
    else:
        slots = slots.contiguous()
        slot_count = draft_probs_out.shape[0]
        strides = draft_probs_out.stride()
        splits, chunk, block, warps = _draft_scan_shape(num_rows, vocab_size)
    reduce_rows = splits > 1 or draft_tokens is not None
    if reduce_rows:
        partial_score = torch.empty((num_rows, splits), dtype=torch.float32, device=probs.device)
        partial_index = torch.empty((num_rows, splits), dtype=torch.int32, device=probs.device)
    else:
        partial_score = partial_index = out
    _gumbel_scan_kernel[(num_rows, splits)](
        probs,
        seeds,
        active if active is not None else seeds,
        id_map if id_map is not None else seeds,
        out,
        partial_score,
        partial_index,
        vocab_size,
        probs.stride(0),
        chunk,
        splits,
        HAS_ACTIVE=active is not None,
        HAS_ID_MAP=id_map is not None,
        slots_ptr=slots,
        draft_probs_ptr=draft_probs_out,
        draft_strides=strides,
        slot_count=slot_count,
        WRITE_PARTIAL=reduce_rows,
        BLOCK=block,
        num_warps=warps,
    )
    if reduce_rows:
        draft_strides = (0, 0, 0)
        if draft_tokens is not None:
            assert draft_ids_out is not None and draft_seeds_out is not None
            draft_strides = (
                draft_tokens.stride(0),
                draft_ids_out.stride(0),
                draft_seeds_out.stride(0),
            )
        _gumbel_reduce_kernel[(num_rows,)](
            partial_score,
            partial_index,
            active if active is not None else seeds,
            out,
            splits,
            vocab_size,
            draft_tokens,
            seeds,
            draft_ids_out,
            draft_seeds_out,
            draft_strides,
            HAS_ACTIVE=active is not None,
            BLOCK_SPLITS=triton.next_power_of_2(splits),
            num_warps=1,
        )
    return out


def gumbel_sample_reference(
    probs: torch.Tensor, seeds: torch.Tensor, id_map: Optional[torch.Tensor] = None
) -> torch.Tensor:
    """Pure-torch float64 reference of ``gumbel_sample_from_probs`` (test oracle)."""
    vocab = torch.arange(probs.shape[1], device=probs.device) if id_map is None else id_map
    uniform = philox_uniform_torch(seeds, vocab).to(torch.float64)
    scores = -torch.log(uniform) / probs.to(torch.float64)
    scores = torch.where(probs > 0, scores, torch.full_like(scores, float("inf")))
    return scores.argmin(dim=1).to(torch.int32)


@triton.jit
def _recovery_position(counts, row, stride, num_drafts):
    count = tl.load(counts + row * stride).to(tl.int64)
    return tl.minimum(tl.maximum(count - 1, 0), num_drafts)


@triton.jit
def _recovery_scan_kernel(
    target_ptr,
    draft_ptr,
    slots_ptr,
    slot_count,
    counts_ptr,
    seeds_ptr,
    active_ptr,
    scores_ptr,
    indices_ptr,
    target_strides,
    draft_strides,
    count_stride,
    seed_strides,
    active_strides,
    num_drafts,
    vocab,
    chunk,
    BLOCK: tl.constexpr,
):
    row = tl.program_id(0).to(tl.int64)
    split = tl.program_id(1)
    pos = _recovery_position(counts_ptr, row, count_stride, num_drafts)
    active = tl.load(active_ptr + row * active_strides[0] + pos * active_strides[1])
    seed = tl.load(seeds_ptr + row * seed_strides[0] + pos * seed_strides[1])
    key0 = (seed & 0xFFFFFFFF).to(tl.uint32)
    key1 = ((seed >> 32) & 0xFFFFFFFF).to(tl.uint32)
    target_row = target_ptr + row * target_strides[0] + pos * target_strides[1]
    slot = row
    if slots_ptr is not None:
        slot = _load_slot(slots_ptr + row, slot_count)
    draft_row = draft_ptr + slot * draft_strides[0] + pos * draft_strides[1]
    low = split * chunk
    high = tl.where(active, tl.minimum(low + chunk, vocab), 0)
    inf = float("inf")
    best = tl.full([BLOCK], inf, tl.float32)
    index = tl.zeros([BLOCK], tl.int32)
    best_target = tl.full([BLOCK], inf, tl.float32)
    index_target = tl.zeros([BLOCK], tl.int32)
    mass = tl.zeros([BLOCK], tl.int32)
    for start in range(low, high, BLOCK):
        offsets = start + tl.arange(0, BLOCK)
        valid = offsets < high
        p = tl.load(target_row + offsets * target_strides[2], mask=valid, other=0.0)
        q = tl.load(
            draft_row + offsets * draft_strides[2],
            mask=valid & (pos < num_drafts),
            other=0.0,
        )
        residual = p - q
        # For nonnegative summands, sum > 0 iff some value is positive and none is NaN.
        # An infinite score is not evidence of zero mass (tiny probabilities can overflow).
        state = tl.where(residual != residual, 2, (residual > 0.0).to(tl.int32))
        mass = tl.maximum(mass, state)
        if tl.max(((p > 0.0) | (residual > 0.0)).to(tl.int32), axis=0) != 0:
            noise = -tl.log(_philox_uniform(offsets.to(tl.uint32), key0, key1))
            score = tl.where(residual > 0.0, noise / residual, inf)
            target_score = tl.where(p > 0.0, noise / p, inf)
            index = tl.where(score < best, offsets, index)
            best = tl.minimum(best, score)
            index_target = tl.where(target_score < best_target, offsets, index_target)
            best_target = tl.minimum(best_target, target_score)

    # Both candidates share the same random draw. Only the small split summaries
    # reach global memory, even when every draft is accepted or the residual is empty.
    addr = row * tl.num_programs(1) + split
    plane = tl.num_programs(0) * tl.num_programs(1)
    lowest, winner = _lowest_score_and_index(best, index)
    target_lowest, target_winner = _lowest_score_and_index(best_target, index_target)
    tl.store(scores_ptr + addr, lowest)
    tl.store(scores_ptr + plane + addr, target_lowest)
    tl.store(indices_ptr + addr, winner)
    tl.store(indices_ptr + plane + addr, target_winner)
    tl.store(indices_ptr + 2 * plane + addr, tl.max(mass, axis=0))


@triton.jit
def _recovery_reduce_kernel(
    counts_ptr,
    active_ptr,
    scores_ptr,
    indices_ptr,
    accepted_ptr,
    out_ptr,
    count_stride,
    active_strides,
    accepted_strides,
    out_strides,
    num_drafts,
    num_splits,
    num_tokens,
    vocab,
    BLOCK_SPLITS: tl.constexpr,
    BLOCK_TOKENS: tl.constexpr,
):
    row = tl.program_id(0).to(tl.int64)
    lane = tl.arange(0, BLOCK_SPLITS)
    addr = row * num_splits + lane
    plane = tl.num_programs(0) * num_splits
    valid = lane < num_splits
    mass = tl.load(indices_ptr + 2 * plane + addr, mask=valid, other=0)
    # Positives in any split select the residual unless a NaN invalidated the sum.
    base = tl.where(tl.max(mass, axis=0) == 1, 0, plane)
    scores = tl.load(scores_ptr + base + addr, mask=valid, other=float("inf"))
    indices = tl.load(indices_ptr + base + addr, mask=valid, other=2147483647)
    _, winner = _lowest_score_and_index(scores, indices)
    pos = _recovery_position(counts_ptr, row, count_stride, num_drafts)
    active = tl.load(active_ptr + row * active_strides[0] + pos * active_strides[1])
    columns = tl.arange(0, BLOCK_TOKENS)
    valid_token = columns < num_tokens
    accepted = tl.load(
        accepted_ptr + row * accepted_strides[0] + columns * accepted_strides[1],
        mask=valid_token,
        other=0,
    )
    tokens = tl.where(active & (columns == pos), tl.minimum(winner, vocab - 1), accepted)
    tl.store(out_ptr + row * out_strides[0] + columns * out_strides[1], tokens, mask=valid_token)


def keyed_recovery(
    accepted_tokens: torch.Tensor,
    num_accepted: torch.Tensor,
    target_probs: torch.Tensor,
    draft_probs: torch.Tensor,
    seeds: torch.Tensor,
    active: torch.Tensor,
    slots: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """Redraw the token that follows the accepted drafts, as a keyed Gumbel-max draw.

    Rejection sampling accepts a prefix of the draft and then emits one more token: a sample
    from ``norm(max(0, p_target - p_draft))`` at the first rejected position, or from the
    target itself when every draft token was accepted. That token is the last of the
    ``num_accepted`` committed ones. Drawing it with a keyed Gumbel-max rule instead of the
    kernel's inverse-CDF draw watermarks it; the accept decisions are untouched.

    The output distribution stays the target's when ``seeds`` are independent of whatever
    keyed the draft tokens (the accept coins are independent of both), which is why dual-key
    watermarking uses a second key here.

    Args:
        accepted_tokens: ``[B, K + 1]`` int32 tokens from the rejection kernel.
        num_accepted: ``[B]`` committed tokens per request (at least 1).
        target_probs: ``[B, K + 1, V]`` float32 target distributions.
        draft_probs: ``[B, K, V]`` or slot-indexed ``[S, K, V]`` float32 draft distributions.
        seeds: ``[B, K + 1]`` int64 per-position seeds of the key used for this token.
        active: ``[B, K + 1]`` bool. Unmarked positions keep the kernel's token.
        slots: Optional ``[B]`` slot IDs already verified by the slot-indexed acceptance kernel.

    Returns:
        ``[B, K + 1]`` tokens with the last committed token of each request redrawn.
    """
    if target_probs.ndim != 3:
        raise ValueError("target_probs must be [batch, window, vocab]")
    batch, window, vocab = target_probs.shape
    if batch == 0:
        return accepted_tokens.clone()
    if target_probs.dtype != torch.float32 or not target_probs.is_cuda or not window or not vocab:
        raise ValueError("Expected nonempty float32 CUDA target probabilities")
    if (
        accepted_tokens.ndim != 2
        or accepted_tokens.shape[0] != batch
        or accepted_tokens.shape[1] < window
        or accepted_tokens.dtype not in (torch.int32, torch.int64)
        or num_accepted.shape != (batch,)
        or num_accepted.dtype not in (torch.int32, torch.int64)
    ):
        raise ValueError("Expected integer accepted tokens [batch, window] and counts [batch]")
    if (
        seeds.ndim != 2
        or active.ndim != 2
        or seeds.shape[0] < batch
        or active.shape[0] < batch
        or seeds.shape[1] < window
        or active.shape[1] < window
        or seeds.dtype != torch.int64
        or active.dtype != torch.bool
    ):
        raise ValueError("Expected int64 seeds and a bool mask covering [batch, window]")
    if window == 1:
        # No draft storage is required for a bonus-only window.
        draft_probs = target_probs
        slots = None
    if not (
        target_probs.device
        == draft_probs.device
        == accepted_tokens.device
        == num_accepted.device
        == seeds.device
        == active.device
    ):
        raise ValueError("Recovery inputs must share a device")
    if slots is not None and (
        slots.dtype != torch.int64
        or slots.shape != (batch,)
        or not slots.is_contiguous()
        or slots.device != target_probs.device
    ):
        raise ValueError("Expected contiguous int64 slots [batch] on the target device")
    if (
        draft_probs.ndim != 3
        or draft_probs.dtype != torch.float32
        or draft_probs.shape[0] < (1 if slots is not None else batch)
        or draft_probs.shape[1] < window - 1
        or draft_probs.shape[2] < vocab
    ):
        raise ValueError("Draft probabilities must cover every request, draft and vocabulary entry")
    splits, chunk, block, warps = _draft_scan_shape(batch, vocab)
    scores = torch.empty((2, batch, splits), dtype=torch.float32, device=target_probs.device)
    indices = torch.empty((3, batch, splits), dtype=torch.int32, device=target_probs.device)
    out = torch.empty_like(accepted_tokens)
    _recovery_scan_kernel[(batch, splits)](
        target_probs,
        draft_probs,
        slots,
        draft_probs.shape[0],
        num_accepted,
        seeds,
        active,
        scores,
        indices,
        target_probs.stride(),
        draft_probs.stride(),
        num_accepted.stride(0),
        seeds.stride(),
        active.stride(),
        window - 1,
        vocab,
        chunk,
        BLOCK=block,
        num_warps=warps,
    )
    _recovery_reduce_kernel[(batch,)](
        num_accepted,
        active,
        scores,
        indices,
        accepted_tokens,
        out,
        num_accepted.stride(0),
        active.stride(),
        accepted_tokens.stride(),
        out.stride(),
        window - 1,
        splits,
        accepted_tokens.shape[1],
        vocab,
        BLOCK_SPLITS=triton.next_power_of_2(splits),
        BLOCK_TOKENS=triton.next_power_of_2(accepted_tokens.shape[1]),
        num_warps=1,
    )
    return out
