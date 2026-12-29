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
"""Fused DSpark Markov logit correction for drafts that return their distributions.

Each block position adds the Markov bias of the previous position's greedy token to the base
logits, as ``VanillaMarkov.sample_block_tokens`` does at temperature zero; the rejection sampler
draws from the corrected distributions with its own Philox state. The bias is the same
``F.linear`` call as the unfused chain, or a row of an optional table of every anchor's bias
built with that call, so the corrected logits and the greedy chain match it bit for bit. On SM103
a batch-one FP32 table chain also selects each position's token in the next position's pass.
"""

from dataclasses import dataclass

import torch
import torch.nn.functional as F
import triton
import triton.language as tl

# Vocabulary columns per program of the bias addition.
_TILE = 256
# Vocabulary columns per program of the merged table chain.
_CHAIN_TILE = 1024


@triton.jit
def _winner(values, indices, size: tl.constexpr):
    # torch.argmax prefers the first NaN. Equal values select the lowest token ID.
    nan_id = tl.min(tl.where(values != values, indices, size), axis=0)
    peak = tl.max(values, axis=0)
    peak_id = tl.min(tl.where(values == peak, indices, size), axis=0)
    has_nan = nan_id < size
    return tl.where(has_nan, float("nan"), peak), tl.where(has_nan, nan_id, peak_id)


@triton.jit
def _gather_anchor(
    anchor,
    anchor_stride,
    weight,
    embedding,
    vocab: tl.constexpr,
    width: tl.constexpr,
):
    row = tl.program_id(0)
    token = tl.load(anchor + row * anchor_stride).to(tl.int64)
    valid = (token >= 0) & (token < vocab)
    cols = tl.arange(0, width)
    # An invalid anchor (rejection pads with -1) contributes the zero embedding.
    values = tl.load(
        weight + tl.where(valid, token, 0) * width + cols, mask=valid & (cols < width), other=0.0
    )
    tl.store(embedding + row * width + cols, values)


@triton.jit
def _add_bias(
    base,
    base_stride,
    bias,
    bias_stride,
    previous,
    previous_stride,
    corrected,
    corrected_stride,
    maxima,
    winners,
    vocab: tl.constexpr,
    groups: tl.constexpr,
    tile: tl.constexpr,
    from_table: tl.constexpr,
):
    group = tl.program_id(0)
    row = tl.program_id(1).to(tl.int64)
    ids = group * tile + tl.arange(0, tile)
    live = ids < vocab
    if from_table:
        anchor = tl.load(previous + row * previous_stride).to(tl.int64)
        # Row ``vocab`` holds the zero embedding's bias for invalid anchors.
        bias_row = bias + tl.where((anchor >= 0) & (anchor < vocab), anchor, vocab) * vocab
    else:
        bias_row = bias + row * bias_stride
    raw = tl.load(base + row * base_stride + ids, mask=live).to(tl.float32) + tl.load(
        bias_row + ids, mask=live
    ).to(tl.float32)
    # Round to the output dtype before comparing; rounding can create ties.
    logits = raw.to(corrected.dtype.element_ty)
    tl.store(corrected + row * corrected_stride + ids, logits, mask=live)
    value, index = _winner(
        tl.where(live, logits.to(tl.float32), -float("inf")), tl.where(live, ids, vocab), vocab
    )
    tl.store(maxima + row * groups + group, value)
    tl.store(winners + row * groups + group, index)


@triton.jit
def _select(
    maxima,
    winners,
    tokens,
    tokens_stride,
    weight,
    embedding,
    vocab: tl.constexpr,
    groups: tl.constexpr,
    padded: tl.constexpr,
    width: tl.constexpr,
    gather: tl.constexpr,
):
    row = tl.program_id(0)
    slots = tl.arange(0, padded)
    values = tl.load(maxima + row * groups + slots, mask=slots < groups, other=-float("inf"))
    indices = tl.load(winners + row * groups + slots, mask=slots < groups, other=vocab)
    _, token = _winner(values, indices, vocab)
    token = token.to(tl.int64)
    tl.store(tokens + row * tokens_stride, token)
    if gather:
        cols = tl.arange(0, width)
        tl.store(embedding + row * width + cols, tl.load(weight + token * width + cols))


@triton.jit
def _table_winner(scores, winners, vocab: tl.constexpr, groups: tl.constexpr, padded: tl.constexpr):
    slots = tl.arange(0, padded)
    # The padding key sorts below negative infinity.
    keys = tl.load(scores + slots, mask=slots < groups, other=-2147483648)
    ids = tl.load(winners + slots, mask=slots < groups, other=vocab)
    peak = tl.max(keys, axis=0)
    return tl.min(tl.where(keys == peak, ids, vocab), axis=0)


@triton.jit
def _add_table_bias_and_merge(
    base,
    bias,
    corrected,
    previous,
    old_scores,
    old_winners,
    scores,
    winners,
    vocab: tl.constexpr,
    tile: tl.constexpr,
    groups: tl.constexpr,
    padded: tl.constexpr,
):
    group = tl.program_id(0)
    ids = group * tile + tl.arange(0, tile)
    live = ids < vocab
    original = tl.load(base + ids, mask=live, other=-float("inf")).to(tl.float32)
    if old_scores is None:
        anchor = tl.load(previous).to(tl.int64)
        row = tl.where((anchor >= 0) & (anchor < vocab), anchor, vocab)
    else:
        # Every program selects the previous position's token; program zero stores it.
        selected = _table_winner(old_scores, old_winners, vocab, groups, padded)
        tl.store(previous, selected.to(tl.int64), mask=group == 0)
        row = selected.to(tl.int64)
    logits = original + tl.load(bias + row * vocab + ids, mask=live, other=0.0)
    tl.store(corrected + ids, logits, mask=live)
    # FP32 bits as ordered integers: both zeros are equal, every NaN ranks above positive infinity.
    bits = logits.to(tl.int32, bitcast=True)
    magnitude = bits & 0x7FFFFFFF
    ordered = tl.where(bits < 0, -magnitude, magnitude)
    keys = tl.where(magnitude > 0x7F800000, 0x7FFFFFFF, ordered)
    peak = tl.max(keys, axis=0)
    tl.store(scores + group, peak)
    tl.store(winners + group, tl.min(tl.where(keys == peak, ids, vocab), axis=0))


@triton.jit
def _finish_table_chain(
    scores, winners, token, vocab: tl.constexpr, groups: tl.constexpr, padded: tl.constexpr
):
    tl.store(token, _table_winner(scores, winners, vocab, groups, padded).to(tl.int64))


def _markov_table_chain(
    base: torch.Tensor,
    anchor: torch.Tensor,
    bias: torch.Tensor,
    tokens: torch.Tensor,
    corrected: torch.Tensor,
) -> None:
    """Batch one on an FP32 table: each position's pass also selects the previous position's token."""
    _, steps, vocab = base.shape
    groups = triton.cdiv(vocab, _CHAIN_TILE)
    padded = triton.next_power_of_2(groups)
    work = torch.empty((2, steps, padded), device=base.device, dtype=torch.int32)
    previous = anchor
    old_scores = old_winners = None
    for step in range(steps):
        scores, winners = work[0, step], work[1, step]
        _add_table_bias_and_merge[(groups,)](
            base[:, step],
            bias,
            corrected[:, step],
            previous,
            old_scores,
            old_winners,
            scores,
            winners,
            vocab,
            _CHAIN_TILE,
            groups,
            padded,
            num_warps=8,
        )
        previous = tokens[:, step]
        old_scores, old_winners = scores, winners
    _finish_table_chain[(1,)](old_scores, old_winners, previous, vocab, groups, padded, num_warps=1)


def _matmul_mode() -> tuple:
    """The global switches that select the reduction of an FP32 ``F.linear``."""
    return (torch.backends.cuda.matmul.allow_tf32, torch.backends.cuda.matmul.fp32_precision)


@dataclass
class MarkovTable:
    """Every anchor's Markov bias ``[V + 1, V]`` (row ``V``: invalid anchors), the matmul
    switches it was built under, and whether batch one runs the merged chain (SM103, FP32 bias)."""

    bias: torch.Tensor
    mode: tuple
    merged: bool = False


@torch.no_grad()
def prepare_markov_table(
    w1: torch.Tensor, w2: torch.Tensor, table: MarkovTable | None = None
) -> MarkovTable | None:
    """Build every anchor's bias with the one-row ``F.linear`` the batch-one chain runs.

    Returns None when the weights do not qualify, the table would take more than half of the free
    device memory, or a new table fails its row check. ``table`` reuses earlier storage on a
    weight reload, since captured graphs hold its address. An FP32 table on SM103 selects the
    merged chain.

    Args:
        w1: Markov embedding ``[V, R]``.
        w2: Markov projection ``[V, R]``, same dtype as ``w1``.
        table: Existing table of the same layout, or None.
    """
    if not (
        w1.is_cuda
        and w1.dim() == 2
        and w1.shape == w2.shape
        and w1.dtype == w2.dtype
        and w1.dtype in (torch.float32, torch.bfloat16, torch.float16)
        and w1.device == w2.device
        and w1.is_contiguous()
        and w2.is_contiguous()
        and not torch.is_autocast_enabled("cuda")
    ):
        if table is not None:
            raise ValueError("DSpark Markov weights changed layout; the table cannot be rebuilt")
        return None
    vocab = w1.shape[0]
    if table is None:
        # Leave at least as much device memory as the table takes to the activations and KV cache.
        free, _ = torch.cuda.mem_get_info(w1.device)
        if 2 * (vocab + 1) * vocab * w1.element_size() > free:
            return None
        try:
            storage = w1.new_empty((vocab + 1, vocab))
        except torch.cuda.OutOfMemoryError:
            return None
    else:
        storage = table.bias
        if not (
            storage.shape == (vocab + 1, vocab)
            and storage.dtype == w1.dtype
            and storage.device == w1.device
            and storage.is_contiguous()
        ):
            raise ValueError("DSpark Markov table layout does not match the reloaded weights")
    # A multi-row product may reduce in another order than the chain's one-row GEMV.
    for row in range(vocab):
        storage[row : row + 1].copy_(F.linear(w1[row : row + 1], w2))
    zero = w1.new_zeros((1, w1.shape[1]))
    storage[vocab:].copy_(F.linear(zero, w2))
    bits = {4: torch.int32, 2: torch.int16}[storage.element_size()]
    for row in (0, vocab // 2, vocab - 1, vocab):
        latent = zero if row == vocab else w1[row : row + 1].clone()
        if not torch.equal(storage[row : row + 1].view(bits), F.linear(latent, w2).view(bits)):
            # Captured graphs read the storage of a rebuilt table, so only a new one can be dropped.
            if table is not None:
                raise RuntimeError(f"DSpark Markov table check failed at row {row}")
            return None
    if table is None:
        merged = storage.dtype == torch.float32 and torch.cuda.get_device_capability(
            storage.device
        ) == (10, 3)
        return MarkovTable(storage, _matmul_mode(), merged)
    table.mode = _matmul_mode()
    return table


def try_markov_logits(
    base: torch.Tensor,
    anchor: torch.Tensor,
    w1: torch.Tensor,
    w2: torch.Tensor,
    *,
    table: MarkovTable | None = None,
) -> tuple[torch.Tensor, torch.Tensor] | None:
    """Return the greedy chain ``[B, K]`` (int64) and the corrected logits, or None to decline.

    Args:
        base: Full-vocabulary base logits ``[B, K, V]`` (BF16, FP16 or FP32), unit stride in V.
        anchor: ``[B]`` signed token IDs before position 0; invalid IDs use the zero embedding.
        w1: Markov embedding ``[V, R]`` with R a power of two.
        w2: Markov projection ``[V, R]``, same dtype as ``w1``.
        table: Optional bias table from :func:`prepare_markov_table`; serves batch one only.
    Returns:
        ``(tokens, corrected)``: corrected is ``[B, K, V]`` in ``promote_types(base, w2)``.
    """
    if not (
        base.dim() == 3
        and base.is_cuda
        and base.shape[0] > 0
        and base.shape[1] > 0
        and base.stride(-1) == 1
        and base.dtype in (torch.bfloat16, torch.float16, torch.float32)
        and anchor.shape == base.shape[:1]
        and anchor.dtype in (torch.int32, torch.int64)
        and w1.dim() == 2
        and w1.shape == w2.shape
        and w1.shape[0] == base.shape[2]
        and w1.shape[1] > 0
        and w1.shape[1] & (w1.shape[1] - 1) == 0
        and w1.dtype == w2.dtype
        and w1.dtype in (torch.bfloat16, torch.float16, torch.float32)
        and w1.is_contiguous()
        and w2.is_contiguous()
        and anchor.device == w1.device == w2.device == base.device
        and not torch.is_autocast_enabled("cuda")
    ):
        return None
    batch, steps, vocab = base.shape
    width = w1.shape[1]
    groups = triton.cdiv(vocab, _TILE)
    padded = triton.next_power_of_2(groups)
    bias_table = merged_bias = None
    if table is not None and batch == 1:
        bias_table = table.bias
        if not (
            bias_table.shape == (vocab + 1, vocab)
            and bias_table.dtype == w2.dtype
            and bias_table.device == base.device
            and table.mode == _matmul_mode()
        ):
            return None
        if table.merged:
            merged_bias = bias_table
    device = base.device
    corrected = torch.empty(
        base.shape, device=device, dtype=torch.promote_types(base.dtype, w2.dtype)
    )
    tokens = torch.empty((batch, steps), device=device, dtype=torch.long)
    if merged_bias is not None:
        _markov_table_chain(base, anchor, merged_bias, tokens, corrected)
        return tokens, corrected
    maxima = torch.empty((batch, groups), device=device, dtype=torch.float32)
    winners = torch.empty((batch, groups), device=device, dtype=torch.int32)
    embedding = None
    if bias_table is None:
        embedding = torch.empty((batch, width), device=device, dtype=w1.dtype)
        _gather_anchor[(batch,)](anchor, anchor.stride(0), w1, embedding, vocab, width, num_warps=1)
    previous, previous_stride = anchor, anchor.stride(0)
    for step in range(steps):
        if bias_table is None:
            bias = F.linear(embedding, w2)
            bias_stride = bias.stride(0)
        else:
            bias, bias_stride = bias_table, 0
        _add_bias[(groups, batch)](
            base[:, step],
            base.stride(0),
            bias,
            bias_stride,
            previous,
            previous_stride,
            corrected[:, step],
            corrected.stride(0),
            maxima,
            winners,
            vocab,
            groups,
            _TILE,
            bias_table is not None,
            num_warps=2,
        )
        gather = bias_table is None and step + 1 < steps
        _select[(batch,)](
            maxima,
            winners,
            tokens[:, step],
            tokens.stride(0),
            w1,
            embedding if gather else maxima,
            vocab,
            groups,
            padded,
            width,
            gather,
            num_warps=4,
        )
        previous, previous_stride = tokens[:, step], tokens.stride(0)
    return tokens, corrected
