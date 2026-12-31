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
"""Verify a single linear draft block. The caller retains the emitted-token sampler."""

from collections.abc import Callable

import torch
import triton
import triton.language as tl

from tensorrt_llm._torch.speculative.block_verification import _UNIFORM_DOMAIN, _draft_log_ratios

# Keep subnormals and round each FP32 operation separately throughout the
# target, acceptance and emission computations near probability boundaries.
VERIFICATION_FP_OPTIONS: dict[str, bool] = {"enable_fp_fusion": False, "enable_reflect_ftz": False}
_ACCEPT_DOMAIN = tl.constexpr(_UNIFORM_DOMAIN)


@triton.jit
def _mix_u32(x):
    # Unsigned arithmetic wraps after each product, including the high-bit multiplier.
    x = (x ^ (x >> 16)) * tl.full((), 0x7FEB352D, tl.uint32)
    x = (x ^ (x >> 15)) * tl.full((), 0x846CA68B, tl.uint32)
    return x ^ (x >> 16)


@triton.jit
def _accept_uniforms(seed_ptr, offset_ptr):
    j = tl.arange(0, 8)
    seed = tl.load(seed_ptr)
    offset = tl.load(offset_ptr)
    key = _mix_u32(seed.to(tl.uint32) ^ tl.full((), _ACCEPT_DOMAIN, tl.uint32))
    key = _mix_u32(key ^ (seed >> 32).to(tl.uint32))
    key = _mix_u32(key ^ offset.to(tl.uint32))
    key = _mix_u32(key ^ (offset >> 32).to(tl.uint32))
    bits = _mix_u32(_mix_u32(key ^ j.to(tl.uint32)))
    return (bits.to(tl.float64) + 0.5) * 2.3283064365386963e-10


@triton.jit
def _prefix_draws(log_ratios, seed_ptr, offset_ptr, log_weights, uniforms):
    tl.store(uniforms + tl.arange(0, 8), _accept_uniforms(seed_ptr, offset_ptr))

    running = tl.full((), 0.0, tl.float32)
    for pos in tl.static_range(8):
        total = running + tl.load(log_ratios + pos)
        running = tl.where(total > 0.0, 0.0, total)
        tl.store(log_weights + pos, running)


@triton.jit
def _positive_residual(p, q, previous_weight):
    # The product rounds to FP32 before the subtraction. Keep NaNs through the clamp.
    value = previous_weight * p - q
    return tl.where(value < 0.0, 0.0, value)


@triton.jit
def _invalid_proposal(q):
    bad = (q < 0.0) | (q > 1.0) | (q != q)
    return tl.max(bad.to(tl.int32), 0)


@triton.jit
def _residuals(target, draft, weights, rows, invalid, vocab: tl.constexpr, tile: tl.constexpr):
    row = tl.program_id(1)
    block = tl.program_id(0)
    col = block * tile + tl.arange(0, tile)
    idx = row * vocab + col
    p = tl.load(target + idx, mask=col < vocab, other=0.0)
    q = tl.load(draft + idx, mask=col < vocab, other=0.0)
    prev = tl.load(weights + row - 1, mask=row > 0, other=1.0)
    tl.store(rows + idx, _positive_residual(p, q, prev), mask=col < vocab)
    tl.store(invalid + row * tl.num_programs(0) + block, _invalid_proposal(q))


@triton.jit
def _select_prefix(w, mass, bad, uniforms):
    """Apply the block thresholds to the eight draws and select the emission row."""
    j = tl.arange(0, 8)
    following = (j + 1) % 8
    valid = tl.gather(bad, following, axis=0) == 0
    lookahead = tl.gather(mass, following, axis=0)
    denom = (lookahead + 1.0) - w
    take = valid & (denom > 0.0)
    quotient = tl.div_rn(lookahead, tl.where(take, denom, 1.0))
    h = tl.where(take, quotient, (valid & (denom == 0.0)).to(tl.float32))
    # The last draft has no lookahead. Its threshold is always its joint ratio.
    h = tl.where(j == 7, w, h)
    length = tl.max(tl.where(uniforms <= h.to(tl.float64), j + 1, 0), 0)
    keep = (j == length) & (bad == 0) & (mass > 0.0)
    return h, length, tl.max(keep.to(tl.int32), 0)


@triton.jit
def _select(
    mass, invalid, weights, uniforms, count, use_residual, thresholds, splits: tl.constexpr
):
    j = tl.arange(0, 8)
    cols = tl.arange(0, splits)
    bad = tl.max(tl.load(invalid + j[:, None] * splits + cols[None, :]), 1)
    h, length, keep = _select_prefix(
        tl.load(weights + j), tl.load(mass + j), bad, tl.load(uniforms + j)
    )
    tl.store(thresholds + j, h)
    tl.store(count, length + 1)
    tl.store(use_residual, keep)


@triton.jit
def _emission(target, rows, count, use_residual, out, vocab: tl.constexpr, tile: tl.constexpr):
    row = tl.load(count) - 1
    take = tl.load(use_residual) != 0
    col = tl.program_id(0) * tile + tl.arange(0, tile)
    # The bonus slot has no proposal row.
    idx = row * vocab + col
    src = tl.where(take, rows, target)
    tl.store(out + col, tl.load(src + idx, mask=col < vocab, other=0.0), mask=col < vocab)


@triton.jit
def _place(tokens, emitted, count, accepted, vocab: tl.constexpr):
    request = tl.program_id(0)
    tokens += request * 8
    emitted += request
    count += request
    accepted += request * 9
    i = tl.arange(0, 16)
    length = tl.load(count) - 1
    token = tl.minimum(tl.maximum(tl.load(emitted).to(tl.int64), 0), vocab - 1).to(tl.int32)
    prefix = tl.load(tokens + i, mask=i < 8, other=-1)
    out = tl.where(i < length, prefix, tl.where(i == length, token, -1))
    tl.store(accepted + i, out, mask=i < 9)


def _prepare(
    tokens: torch.Tensor,
    draft: torch.Tensor,
    target: torch.Tensor,
    seed: torch.Tensor,
    offset: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    vocab = target.shape[-1]
    tile = 1024
    splits = triton.cdiv(vocab, tile)
    ratios = _draft_log_ratios(tokens, draft, target)
    log_w = torch.empty_like(ratios)
    uniforms = ratios.new_empty((1, 8), dtype=torch.float64)
    _prefix_draws[(1,)](
        ratios, seed, offset, log_w, uniforms, num_warps=1, **VERIFICATION_FP_OPTIONS
    )
    w = log_w.exp()
    rows = target.new_empty((8, 1, vocab))
    invalid = target.new_empty((8, splits), dtype=torch.int32)
    _residuals[(splits, 8)](target, draft, w, rows, invalid, vocab, tile, **VERIFICATION_FP_OPTIONS)
    # Each [1,V] reduction must use ATen's original sum order near an acceptance boundary.
    mass = torch.cat([r.sum(-1) for r in rows.unbind(0)])
    count = tokens.new_empty((1,))
    take = tokens.new_empty((1,))
    thresholds = torch.empty_like(w)
    _select[(1,)](
        mass, invalid, w, uniforms, count, take, thresholds, splits, **VERIFICATION_FP_OPTIONS
    )
    emission = target.new_empty((1, vocab))
    _emission[(splits,)](target, rows, count, take, emission, vocab, tile)
    return count, emission, log_w, thresholds, uniforms


def verify_single_block(
    tokens: torch.Tensor,
    draft: torch.Tensor,
    target: torch.Tensor,
    seed: torch.Tensor,
    offset: torch.Tensor,
    sample_emitted: Callable[[torch.Tensor], torch.Tensor],
) -> tuple[torch.Tensor, torch.Tensor] | None:
    """Return tokens and counts for one eight-token block or decline unsupported layouts."""
    if (
        not target.is_cuda
        or target.ndim != 3
        or target.shape[:2] != (1, 9)
        or target.dtype != torch.float32
        or not target.is_contiguous()
    ):
        return None
    vocab = target.shape[-1]
    # Each position uses a full set of tiles for the validity reduction.
    if not 1024 <= vocab <= 262144 or vocab & (vocab - 1):
        return None
    for tensor, shape, dtype in (
        (tokens, (1, 8), torch.int32),
        (draft, (1, 8, vocab), torch.float32),
        (seed, (1,), torch.int64),
        (offset, (1,), torch.int64),
    ):
        if tensor.shape != shape or tensor.device != target.device or tensor.dtype != dtype:
            return None
        if not tensor.is_contiguous():
            return None
    count, emission, _, _, _ = _prepare(tokens, draft, target, seed, offset)
    emitted = sample_emitted(emission)
    accepted = tokens.new_empty((1, 9))
    _place[(1,)](tokens, emitted, count, accepted, target.shape[-1], num_warps=1)
    return accepted, count


@triton.jit(do_not_specialize=["dummy"], do_not_specialize_on_alignment=["slots"])
def _zero_padding(
    logits, slots, dummy, rows: tl.constexpr, vocab: tl.constexpr, tile: tl.constexpr
):
    row = tl.program_id(0)
    if tl.load(slots + row // rows) == dummy:
        cols = tl.program_id(1) * tile + tl.arange(0, tile)
        tl.store(logits + row * vocab + cols, 0.0, mask=cols < vocab)


def zero_padding_rows_inplace(
    logits: torch.Tensor, slots: torch.Tensor, dummy_slot_row: int, rows_per_request: int
) -> torch.Tensor | None:
    """Zero only dummy rows of private FP32 logits, or decline the layout without writing.

    Each int64 slot selects one group of consecutive rows in the two-dimensional logits.
    """
    if (
        not logits.is_cuda
        or logits.ndim != 2
        or logits.dtype != torch.float32
        or logits.requires_grad
        or not logits.is_contiguous()
        or logits.numel() >= 2**31
        or logits.numel() == 0
        or rows_per_request <= 0
        or dummy_slot_row <= 0
        or slots.ndim != 1
        or slots.device != logits.device
        or slots.dtype != torch.int64
        or not slots.is_contiguous()
        or slots.numel() * rows_per_request != logits.shape[0]
    ):
        return None
    rows, vocab = logits.shape
    tile = 8192
    _zero_padding[(rows, triton.cdiv(vocab, tile))](
        logits, slots, dummy_slot_row, rows_per_request, vocab, tile, num_warps=4
    )
    return logits


@triton.jit(do_not_specialize_on_alignment=["src"])
def _draft_offsets(src, dst, first, span: tl.constexpr, steps: tl.constexpr):
    k = tl.arange(0, steps)
    row = tl.program_id(0)
    base = tl.load(src + row) + first
    tl.store(dst + row * steps + k, base + k.to(tl.int64) * span)


def draft_rng_offsets(
    request_offsets: torch.Tensor,
    start: int,
    end: int,
    repeat: int,
    slot: int,
    span: int,
) -> torch.Tensor | None:
    """Expand each int64 RNG offset to eight draft slots in request order."""
    if (
        request_offsets is None
        or not request_offsets.is_cuda
        or request_offsets.ndim != 1
        or request_offsets.dtype != torch.int64
        or not request_offsets.is_contiguous()
        or not 0 <= start < end <= request_offsets.numel()
        or repeat != 8
        or span <= 0
    ):
        return None
    offsets = request_offsets.new_empty(((end - start) * repeat, 1))
    _draft_offsets[(end - start,)](
        request_offsets[start:end], offsets, slot * span, span, repeat, num_warps=1
    )
    return offsets
