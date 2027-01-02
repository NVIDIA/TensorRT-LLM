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
"""Sample one token from the residual or bonus distribution of a linear draft block.

The two kernels preserve the native sampler's Philox draw and float4 traversal.
FP32 reductions use different trees, which can change the token near a cumulative probability boundary.
"""

from __future__ import annotations

import torch
import triton
import triton.language as tl
from triton.language.extra import libdevice

from .linear_block_verify import VERIFICATION_FP_OPTIONS

__all__ = ["sample_block_emission", "start_program"]


@triton.jit
def start_program(pdl: tl.constexpr):
    """Wait for the producer's writes and allow dependent kernels to start when PDL is active."""
    if pdl:
        # The memory clobber prevents the compiler from moving input loads above the wait.
        tl.inline_asm_elementwise(
            "griddepcontrol.wait; // dummy $0",
            "=r,~{memory}",
            [],
            dtype=tl.int32,
            is_pure=False,
            pack=1,
        )
        tl.extra.cuda.gdc_launch_dependents()


@triton.jit
def _uniform(seed, offset):
    # The per-request subsequence is the offset with bit 63 set.
    lo = offset.to(tl.uint32)
    hi = (offset >> 32).to(tl.uint32) | tl.full((), 0x80000000, tl.uint32)
    zero = tl.full((), 0, tl.uint32)
    word, _, _, _ = tl.philox(seed, zero, zero, lo, hi)
    return word.to(tl.float32) * 2.3283064365386963e-10 + 1.1641532182693481e-10


@triton.jit
def _chunk_max(weights, maxima, indices, tickets, chunk: tl.constexpr, pdl: tl.constexpr):
    start_program(pdl)
    part = tl.program_id(0)
    if part == 0:
        tl.store(tickets, 0)

    best = tl.full((), float("-inf"), tl.float32)
    index = tl.full((), 2147483647, tl.int32)
    for start in tl.static_range(0, chunk, 1024):
        cols = part * chunk + start + tl.arange(0, 1024)
        logits = libdevice.log(tl.load(weights + cols))
        peak = tl.max(logits, 0)
        first = tl.min(tl.where(logits == peak, cols, 2147483647), 0)
        # Include the first -inf so an all-zero row falls back to token zero.
        take = (peak > best) | ((peak == best) & (first < index))
        index = tl.where(take, first, index)
        best = tl.where(take, peak, best)
    tl.store(maxima + part, best)
    tl.store(indices + part, index)


@triton.jit
def _draw_token(
    weights,
    maxima,
    indices,
    partials,
    tickets,
    seed,
    offset,
    token,
    vocab: tl.constexpr,
    chunks: tl.constexpr,
    columns: tl.constexpr,
    width: tl.constexpr,
    vectors: tl.constexpr,
    tile: tl.constexpr,
    pdl: tl.constexpr,
):
    start_program(pdl)
    parts = tl.arange(0, chunks)
    peaks = tl.load(maxima + parts)
    peak = tl.max(peaks, 0)

    # Logical column t owns float4 vectors t, t + 1024, ... in that order.
    col = tl.program_id(0) * width + tl.arange(0, width)
    lanes = tl.arange(0, 4)
    mass = tl.zeros((width,), tl.float32)
    for start in tl.static_range(0, vectors, tile):
        steps = start + tl.arange(0, tile)
        vec = col[None, :] + columns * steps[:, None]
        ids = 4 * vec[:, :, None] + lanes[None, None, :]
        w = tl.load(weights + ids, mask=ids < vocab, other=0.0)
        terms = libdevice.fast_expf(libdevice.log(w) - peak)
        mass += tl.sum(tl.sum(tl.where(ids < vocab, terms, 0.0), 2), 0)
    tl.store(partials + col, mass)

    # Each program publishes its disjoint partials before taking a ticket.
    # The last program acquires all stores and scans the columns in a fixed order.
    tl.debug_barrier()
    ticket = tl.atomic_add(tickets, 1, sem="acq_rel", scope="gpu")
    tl.debug_barrier()
    if ticket == columns // width - 1:
        first = tl.load(indices + parts)
        argmax = tl.min(tl.where(peaks == peak, first, 2147483647), 0)
        argmax = tl.minimum(argmax, vocab - 1)

        cols = tl.arange(0, columns)
        masses = tl.load(partials + cols, volatile=True)
        cumulative = tl.cumsum(masses, 0)
        total = tl.sum(tl.where(cols == columns - 1, cumulative, 0.0), 0)
        target = _uniform(tl.load(seed), tl.load(offset)) * total
        hit = (cumulative > target) & (masses > 0.0)
        selected = tl.min(tl.where(hit, cols, columns), 0)
        found = selected < columns
        selected = tl.where(found, selected, 0)
        base = tl.sum(tl.where(cols == selected - 1, cumulative, 0.0), 0)

        # Walk the selected column in vector order, then in lane order.
        walk_vec = selected + columns * tl.arange(0, vectors)
        walk_ids = 4 * walk_vec[:, None] + lanes[None, :]
        walk_w = tl.load(weights + walk_ids, mask=walk_ids < vocab, other=0.0)
        walk_terms = libdevice.fast_expf(libdevice.log(walk_w) - peak)
        values = tl.reshape(tl.where(walk_ids < vocab, walk_terms, 0.0), [vectors * 4])
        running = base + tl.cumsum(values, 0)
        cross = (running > target) & (values > 0.0)
        picked = tl.min(tl.where(cross, tl.reshape(walk_ids, [vectors * 4]), vocab), 0)
        tl.store(token, tl.where(found & (picked < vocab), picked, argmax))


def sample_block_emission(
    weights: torch.Tensor,
    seed: torch.Tensor | None,
    offset: torch.Tensor | None,
    *,
    pdl: bool = False,
) -> torch.Tensor | None:
    """Return the int32 token of shape [1], or None for an unsupported layout.

    Args:
        weights: Nonnegative FP32 residual or bonus weights of shape [1, vocab].
        seed: Per-request int64 Philox seed of shape [1].
        offset: Per-request int64 acceptance offset of shape [1].
        pdl: Use programmatic dependent launch for both emission kernels.
    """
    if (
        not weights.is_cuda
        or weights.ndim != 2
        or weights.shape[0] != 1
        or weights.dtype != torch.float32
        or not weights.is_contiguous()
        or weights.data_ptr() % 16
    ):
        return None
    vocab = weights.shape[1]
    if not 1024 <= vocab <= 262144 or vocab & (vocab - 1):
        return None
    if seed is None or offset is None:
        return None
    for state in (seed, offset):
        if state.shape != (1,) or state.dtype != torch.int64 or state.device != weights.device:
            return None

    chunk = min(8192, vocab)
    chunks = vocab // chunk
    columns = 1024
    width = 32
    vectors = triton.cdiv(vocab, columns * 4)
    maxima = weights.new_empty((chunks,))
    indices = weights.new_empty((chunks,), dtype=torch.int32)
    partials = weights.new_empty((columns,))
    tickets = weights.new_empty((1,), dtype=torch.int32)
    token = weights.new_empty((1,), dtype=torch.int32)
    options = dict(num_warps=4, launch_pdl=pdl, **VERIFICATION_FP_OPTIONS)
    _chunk_max[(chunks,)](weights, maxima, indices, tickets, chunk, pdl, **options)
    _draw_token[(columns // width,)](
        weights,
        maxima,
        indices,
        partials,
        tickets,
        seed,
        offset,
        token,
        vocab,
        chunks,
        columns,
        width,
        vectors,
        min(vectors, 16),
        pdl,
        **options,
    )
    return token
