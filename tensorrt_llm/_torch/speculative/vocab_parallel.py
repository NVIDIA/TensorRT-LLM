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
"""Token selection over a vocab-sharded LM head without gathering the logits.

A column-parallel LM head leaves every TP rank with a contiguous vocab shard of
the logits. Picking one token per row does not need the gathered
``[rows, vocab]`` logits: each rank reduces its shard to one
``(value, global index)`` pair per row, the pairs are exchanged, and the winner
is taken in ``torch.argmax`` order (``NaN`` beats every number, equal maxima go
to the lowest global index). The selected ids are therefore bit-identical to
``torch.argmax`` over the gathered logits.

Consumers:

* :meth:`VocabParallelHead.argmax` -- greedy target tokens.
* :func:`sharded_greedy_argmax` -- greedy target tokens of the stock
  one-model speculative workers: the TP key exchange where it takes the rows,
  else :func:`shard_argmax`.
* :meth:`VocabParallelHead.sample` -- temperature-only sampling through the
  Gumbel-max trick: ``argmax(logits / T + G)`` with standard Gumbel noise ``G``
  is a draw from ``softmax(logits / T)``, exact up to the 23-bit uniform
  behind ``G``: ``G`` lies in about [-2.8, 16.6], so a token more than ~19.4
  below its row's maximum of ``logits / T`` (probability below ~4e-9) is never
  drawn. The noise of every vocab entry comes from a Philox stream keyed by the
  row's ``(seed, offset)``, so all ranks agree on the winner. Up to that tail
  the distribution matches the gathered sampler; the individual draws do not
  (different random stream).
* :meth:`VocabParallelHead.markov_tokens` -- the DSpark vanilla-Markov greedy
  block chain on shard logits: step ``i`` adds ``markov_w2 @ markov_w1[prev_i]``
  to block position ``i`` and its global argmax becomes ``prev_{i+1}`` and draft
  token ``i``. :func:`markov_chain_logits` runs the same chain on full-vocab
  or shard logits and also returns the biased logits.

The pairs travel through one all-reduce (sum) of a zero-padded float32 buffer in
which each rank writes only its own columns; ``x + 0`` is exact and indices
below ``2**24`` are exact in float32, so the sum acts as an all-gather. Launch
shapes depend only on ``(rows, shard width)`` and nothing synchronizes with the
host, so every path is CUDA-graph capturable.
"""

import os
from typing import TYPE_CHECKING, NamedTuple, Optional

import torch
import torch.nn.functional as F
import triton
import triton.language as tl

from tensorrt_llm.logger import logger
from tensorrt_llm.mapping import Mapping

from ..distributed import AllReduce, AllReduceStrategy, allgather
from ..modules.embedding import Embedding, LMHead
from ..modules.linear import TensorParallelMode
from ..pyexecutor.sampler.ops.vanilla import GREEDY_TEMPERATURE_THRESHOLD

if TYPE_CHECKING:
    from ..distributed.ll_exchange import TPKeyExchange

_INT32_MAX = tl.constexpr(2**31 - 1)
# Index published by a split without valid columns: exact in float32 and above
# every supported vocab id, so it never wins a tie.
_EMPTY_INDEX = tl.constexpr(2**24)
_MAX_VOCAB = 2**24
_LOCAL_BLOCK_V = 2048
_REDUCE_BLOCK_ROWS = 32
# Programs the local reductions aim for (rows x column splits): rows are few in
# decode, so each row is split over several programs.
_TARGET_PROGRAMS = 256
# The pair layout follows the row count, so its offsets, the slot count and the
# row stride of a single shard's pair buffer (2 * splits) change with the batch.
# They are not specialized: a specialization flips when a value becomes 1 or a
# multiple of 16 and would compile a kernel variant mid-serving.
_PAIR_LAYOUT_ARGS = ["stride_out", "slot0", "zero_lo", "zero_hi"]

# "0" turns off the vocab-parallel token selection of the stock one-model
# speculative workers (SpecWorkerBase.enable_vocab_parallel_argmax), which
# restores the behaviour before it: their greedy and temperature-only target
# tokens and their greedy draft tokens come from the gathered logits again,
# except on the models that take the speculative fast paths, whose workers
# already selected their greedy and temperature-only target tokens from the
# shard.
VOCAB_PARALLEL_ARGMAX_ENV_VAR = "TLLM_SPEC_VOCAB_PARALLEL_ARGMAX"
# "1" also lets those workers draw the target tokens of temperature-only batches
# on the shard (Gumbel-max in the TP key exchange); unset, "0" or any other value
# keeps them on the gathered logits and the stock sampler. The Gumbel-max draw
# follows the same distribution but consumes random numbers differently, so an
# unseeded request gets different tokens than from the stock sampler (a request
# with its own seed always takes the latter). The MTP-Eagle fast paths do not
# read it: they draw temperature-only target tokens on the shard regardless.
VOCAB_PARALLEL_TEMPERATURE_ENV_VAR = "TLLM_SPEC_VOCAB_PARALLEL_TEMPERATURE"
EAGLE3_EMBEDDING_EXCHANGE_ENV_VAR = "TLLM_SPEC_EAGLE3_EMBEDDING_EXCHANGE"


def vocab_parallel_argmax_enabled() -> bool:
    """Whether the stock one-model speculative workers take their tokens from
    vocab-sharded logits (``TLLM_SPEC_VOCAB_PARALLEL_ARGMAX``, default on)."""
    return os.environ.get(VOCAB_PARALLEL_ARGMAX_ENV_VAR, "1").strip() != "0"


def vocab_parallel_temperature_enabled() -> bool:
    """Whether those workers also draw the target tokens of temperature-only
    batches from vocab-sharded logits by Gumbel-max
    (``TLLM_SPEC_VOCAB_PARALLEL_TEMPERATURE=1``, default off; it takes effect
    only where :func:`vocab_parallel_argmax_enabled`)."""
    return os.environ.get(VOCAB_PARALLEL_TEMPERATURE_ENV_VAR, "0").strip() == "1"


def _gathers_even_vocab_shards(lm_head: LMHead) -> bool:
    mapping = lm_head.mapping
    return (
        mapping.tp_size > 1
        and not mapping.enable_attention_dp
        and lm_head.tp_mode == TensorParallelMode.COLUMN
        and lm_head.gather_output
        and lm_head.padding_size == 0
        and lm_head.gather_output_sizes is None
        and lm_head.num_embeddings < _MAX_VOCAB
    )


def is_vocab_sharded_lm_head(lm_head: torch.nn.Module) -> bool:
    """Whether ``lm_head(x, gather_output=False)`` is this rank's contiguous
    vocab shard of ``lm_head(x)``: a gathered, evenly vocab-sharded TP
    ``LMHead`` (plain TP, no attention DP, no vocab padding) whose vocab ids
    are exact in float32. Subclasses (an ``Embedding``) do not qualify."""
    return type(lm_head) is LMHead and _gathers_even_vocab_shards(lm_head)


def supports_argmax_embedding_exchange(lm_head: LMHead, embedding: torch.nn.Module | None) -> bool:
    """Whether the draft logits and input embeddings have the same vocab shards."""
    return (
        is_vocab_sharded_lm_head(lm_head)
        and type(embedding) is Embedding
        and embedding.tp_size == 2
        and embedding.tp_mode == TensorParallelMode.COLUMN
        and embedding.mapping.tp_group == lm_head.mapping.tp_group
        and embedding.tp_rank == lm_head.tp_rank
        and embedding.num_embeddings == lm_head.num_embeddings
        and embedding.padding_size == 0
        and embedding.weight.ndim == 2
        and embedding.weight.is_contiguous()
        and embedding.weight.dtype in (torch.float16, torch.bfloat16)
        and embedding.weight.shape[1] % 2 == 0
    )


@triton.jit
def argmax_combine(val_a, idx_a, val_b, idx_b):
    """``tl.reduce`` combine in ``torch.argmax`` order: NaN beats any number,
    equal values go to the lower index."""
    nan_a = val_a != val_a
    nan_b = val_b != val_b
    take_a = tl.where(
        nan_a,
        (~nan_b) | (idx_a < idx_b),
        (~nan_b) & ((val_a > val_b) | ((val_a == val_b) & (idx_a < idx_b))),
    )
    return tl.where(take_a, val_a, val_b), tl.where(take_a, idx_a, idx_b)


@triton.jit
def _pack_argmax_embedding(
    scores,
    local_ids,
    weight,
    packets,
    vocab_offset,
    WORDS: tl.constexpr,
    BLOCK: tl.constexpr,
):
    row = tl.program_id(0)
    offsets = tl.arange(0, BLOCK)
    local_id = tl.load(local_ids + row).to(tl.int32)
    score = tl.load(scores + row).to(tl.float32)
    packet = packets + row * (WORDS + 2)
    tl.store(packet, score.to(tl.int32, bitcast=True))
    tl.store(packet + 1, local_id + vocab_offset)
    weight_row = weight + local_id.to(tl.int64) * WORDS
    packed_embedding = tl.load(weight_row + offsets, offsets < WORDS)
    tl.store(packet + 2 + offsets, packed_embedding, offsets < WORDS)


@triton.jit(do_not_specialize=["rows"])
def _select_argmax_embedding(
    packets,
    tokens,
    embeddings,
    rows,
    shard_size,
    TP_SIZE: tl.constexpr,
    WORDS: tl.constexpr,
    BLOCK: tl.constexpr,
):
    row = tl.program_id(0)
    ranks = tl.arange(0, TP_SIZE)
    offsets = tl.arange(0, BLOCK)
    candidates = packets + (ranks * rows + row) * (WORDS + 2)
    scores = tl.load(candidates).to(tl.float32, bitcast=True)
    ids = tl.load(candidates + 1)
    _, token = tl.reduce((scores, ids), 0, argmax_combine)
    packet = packets + (token // shard_size * rows + row) * (WORDS + 2)
    embedding = tl.load(packet + 2 + offsets, offsets < WORDS)
    tl.store(tokens + row, token)
    tl.store(embeddings + row * WORDS + offsets, embedding, offsets < WORDS)


def shard_argmax_with_embedding(
    logits: torch.Tensor,
    embedding: Embedding,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Select greedy tokens and their input embeddings in one TP all-gather.

    Each rank sends a float32 score, a global token id, and the local winner's
    16-bit embedding packed into int32 words. The winner is resolved in
    ``torch.argmax`` order and its embedding is copied without conversion.
    Callers must first check :func:`supports_argmax_embedding_exchange`.
    """
    rows, shard_size = logits.shape
    assert rows > 0
    scores, local_ids = logits.max(dim=-1)
    weight = embedding.weight.view(torch.int32)
    words = weight.shape[1]
    packets = torch.empty((rows, words + 2), device=logits.device, dtype=torch.int32)
    block_size = triton.next_power_of_2(words)
    _pack_argmax_embedding[(rows,)](
        scores, local_ids, weight, packets, embedding.vocab_start_index, words, block_size
    )
    packets = allgather(packets, embedding.mapping, dim=0)
    tokens = torch.empty((rows,), device=logits.device, dtype=torch.int32)
    embeddings = torch.empty((rows, words), device=logits.device, dtype=torch.int32)
    _select_argmax_embedding[(rows,)](
        packets, tokens, embeddings, rows, shard_size, embedding.tp_size, words, block_size
    )
    return tokens, embeddings.view(embedding.weight.dtype)


@triton.jit
def _gumbel(r):
    # Standard Gumbel sample -log(-log(u)) from 32 random bits. The top 23 bits
    # map to the open interval (0, 1): (k + 0.5) / 2^23 is exact in float32, so
    # u never rounds to 0 or 1, and the sample lies in about [-2.8, 16.6].
    u = ((r >> 9).to(tl.float32) + 0.5) * (1.0 / 8388608.0)
    return -tl.log(-tl.log(u))


@triton.jit
def _gumbel_fine(ra, rb):
    # Standard Gumbel sample -log(E), E = -log(1 - w), from 64 random bits.
    # w = (k_a + (k_b + 0.5) / 2^23) / 2^23 on the top 23 bits of each word
    # lies in (2^-47, 1); the clamp keeps its float32 rounding below 1. Below
    # 1/16, E is its series w + w^2/2 + ... + w^6/6 (relative error < 1e-8),
    # where 1 - w would round away the low bits. The sample lies in about
    # [-2.8, 32.6], so a token whose probability is at least ~4e-16 of the
    # row's largest can win the Gumbel-max.
    frac = ((rb >> 9).to(tl.float32) + 0.5) * (1.0 / 8388608.0)
    w = ((ra >> 9).to(tl.float32) + frac) * (1.0 / 8388608.0)
    w = tl.minimum(w, 0.99999994)
    series = w * (1.0 + w * (0.5 + w * (1.0 / 3.0 + w * (0.25 + w * (0.2 + w * (1.0 / 6.0))))))
    e = tl.where(w < 0.0625, series, -tl.log(1.0 - w))
    return -tl.log(e)


@triton.jit
def _global_index(best_idx, col_base):
    return tl.where(best_idx == _INT32_MAX, _EMPTY_INDEX, col_base + best_idx)


@triton.jit
def _store_pair(
    out_ptr,
    row,
    stride_out,
    slot,
    best_val,
    gidx,
    zero_lo,
    zero_hi,
    fill,
    ZERO_WIDTH: tl.constexpr,
):
    # Publishes (value, global index) at columns [2 * slot, 2 * slot + 1]. With
    # ZERO_WIDTH > 0 the program flagged `fill` also zeroes the row outside
    # [zero_lo, zero_hi), i.e. the other ranks' columns.
    base = out_ptr + row.to(tl.int64) * stride_out
    tl.store(base + 2 * slot, best_val)
    tl.store(base + 2 * slot + 1, gidx.to(tl.float32))
    if ZERO_WIDTH > 0:
        if fill:
            offs = tl.arange(0, ZERO_WIDTH)
            tl.store(
                base + offs,
                tl.zeros([ZERO_WIDTH], tl.float32),
                mask=(offs < zero_lo) | (offs >= zero_hi),
            )


@triton.jit(do_not_specialize=_PAIR_LAYOUT_ARGS)
def _local_argmax_kernel(
    x_ptr,
    stride_x,
    n_cols,
    col_base,
    chunk,
    out_ptr,
    stride_out,
    slot0,
    zero_lo,
    zero_hi,
    ZERO_WIDTH: tl.constexpr,
    BLOCK_V: tl.constexpr,
):
    # Program (row, split) reduces columns [split * chunk, (split + 1) * chunk).
    row = tl.program_id(0)
    split = tl.program_id(1)
    lo = split * chunk
    hi = tl.minimum(lo + chunk, n_cols)
    offs = tl.arange(0, BLOCK_V)
    x_row = x_ptr + row.to(tl.int64) * stride_x
    best_val = tl.full([BLOCK_V], float("-inf"), tl.float32)
    best_idx = tl.full([BLOCK_V], _INT32_MAX, tl.int32)
    for start in range(lo, hi, BLOCK_V):
        cols = start + offs
        mask = cols < hi
        vals = tl.load(x_row + cols, mask=mask, other=float("-inf")).to(tl.float32)
        idx = tl.where(mask, cols, _INT32_MAX)
        best_val, best_idx = argmax_combine(best_val, best_idx, vals, idx)
    val, idx = tl.reduce((best_val, best_idx), 0, argmax_combine)
    _store_pair(
        out_ptr,
        row,
        stride_out,
        slot0 + split,
        val,
        _global_index(idx, col_base),
        zero_lo,
        zero_hi,
        split == 0,
        ZERO_WIDTH,
    )


@triton.jit(do_not_specialize=_PAIR_LAYOUT_ARGS)
def _local_sample_kernel(
    x_ptr,
    stride_x,
    n_cols,
    col_base,
    chunk,
    temp_ptr,
    seed_ptr,
    offset_ptr,
    greedy_threshold,
    out_ptr,
    stride_out,
    slot0,
    zero_lo,
    zero_hi,
    ZERO_WIDTH: tl.constexpr,
    BLOCK_V: tl.constexpr,
):
    # Gumbel-max over one split of this rank's shard. The noise of global vocab
    # index v is output (v % 4) of Philox(seed, counter=(v // 4, offset lo,
    # offset hi, 0)): the same on every rank, distinct per (seed, offset).
    # col_base and chunk are multiples of 4, so a 4-column group never
    # straddles a split or a shard.
    GROUPS: tl.constexpr = BLOCK_V // 4
    row = tl.program_id(0)
    split = tl.program_id(1)
    lo = split * chunk
    hi = tl.minimum(lo + chunk, n_cols)
    offs_g = tl.arange(0, GROUPS)
    offs_l = tl.arange(0, 4)
    x_row = x_ptr + row.to(tl.int64) * stride_x
    temperature = tl.load(temp_ptr + row).to(tl.float32)
    is_greedy = temperature <= greedy_threshold
    inv_t = 1.0 / tl.where(is_greedy, 1.0, temperature)
    seed = tl.load(seed_ptr + row).to(tl.int64)
    offset = tl.load(offset_ptr + row).to(tl.int64)
    c1 = tl.full([GROUPS], 0, tl.uint32) + (offset & 0xFFFFFFFF).to(tl.uint32)
    c2 = tl.full([GROUPS], 0, tl.uint32) + ((offset >> 32) & 0xFFFFFFFF).to(tl.uint32)
    c3 = tl.full([GROUPS], 0, tl.uint32)
    best_val = tl.full([GROUPS, 4], float("-inf"), tl.float32)
    best_idx = tl.full([GROUPS, 4], _INT32_MAX, tl.int32)
    for start in range(lo, hi, BLOCK_V):
        cols = start + offs_g[:, None] * 4 + offs_l[None, :]
        mask = cols < hi
        vals = tl.load(x_row + cols, mask=mask, other=float("-inf")).to(tl.float32)
        if not is_greedy:
            counter = ((col_base + start) // 4 + offs_g).to(tl.uint32)
            r0, r1, r2, r3 = tl.philox(seed, counter, c1, c2, c3)
            # [GROUPS, 2, 2] -> [GROUPS, 4] in lane order r0, r1, r2, r3.
            noise = tl.join(
                tl.join(_gumbel(r0), _gumbel(r2)), tl.join(_gumbel(r1), _gumbel(r3))
            ).reshape([GROUPS, 4])
            vals = vals * inv_t + noise
        idx = tl.where(mask, cols, _INT32_MAX)
        best_val, best_idx = argmax_combine(best_val, best_idx, vals, idx)
    best_val, best_idx = tl.reduce((best_val, best_idx), 1, argmax_combine)
    val, idx = tl.reduce((best_val, best_idx), 0, argmax_combine)
    _store_pair(
        out_ptr,
        row,
        stride_out,
        slot0 + split,
        val,
        _global_index(idx, col_base),
        zero_lo,
        zero_hi,
        split == 0,
        ZERO_WIDTH,
    )


@triton.jit(do_not_specialize=["stride_row", "n_rows", "n_slots"])
def _reduce_pairs_kernel(
    pairs_ptr,
    stride_row,
    n_rows,
    n_slots,
    out_ptr,
    BLOCK_ROWS: tl.constexpr,
    BLOCK_SLOTS: tl.constexpr,
):
    rows = tl.program_id(0) * BLOCK_ROWS + tl.arange(0, BLOCK_ROWS)
    slots = tl.arange(0, BLOCK_SLOTS)
    mask = (rows[:, None] < n_rows) & (slots[None, :] < n_slots)
    ptrs = pairs_ptr + rows[:, None].to(tl.int64) * stride_row + slots[None, :] * 2
    vals = tl.load(ptrs, mask=mask, other=float("-inf"))
    gidx = tl.load(ptrs + 1, mask=mask, other=0.0).to(tl.int32)
    gidx = tl.where(mask, gidx, _INT32_MAX)
    _, best = tl.reduce((vals, gidx), 1, argmax_combine)
    tl.store(out_ptr + rows, best.to(out_ptr.dtype.element_ty), mask=rows < n_rows)


@triton.jit(do_not_specialize=["stride_row", "n_slots"])
def _markov_reduce_embed_kernel(
    pairs_ptr,
    stride_row,
    n_slots,
    anchor_ptr,
    w1_ptr,
    emb_ptr,
    tokens_ptr,
    stride_tokens,
    vocab,
    step,
    RANK: tl.constexpr,
    FROM_ANCHOR: tl.constexpr,
    BLOCK_SLOTS: tl.constexpr,
    BLOCK_R: tl.constexpr,
):
    # Resolves prev_step for one request -- the anchor at step 0, else the
    # global argmax of the previous step, which is also draft token step - 1 --
    # and gathers its markov_w1 row; an out-of-vocab prev gives a zero row.
    req = tl.program_id(0)
    if FROM_ANCHOR:
        prev = tl.load(anchor_ptr + req).to(tl.int64)
    else:
        slots = tl.arange(0, BLOCK_SLOTS)
        smask = slots < n_slots
        ptrs = pairs_ptr + req.to(tl.int64) * stride_row + slots * 2
        vals = tl.load(ptrs, mask=smask, other=float("-inf"))
        gidx = tl.load(ptrs + 1, mask=smask, other=0.0).to(tl.int32)
        gidx = tl.where(smask, gidx, _INT32_MAX)
        _, best = tl.reduce((vals, gidx), 0, argmax_combine)
        prev = best.to(tl.int64)
        tl.store(tokens_ptr + req.to(tl.int64) * stride_tokens + step - 1, prev.to(tl.int32))
    valid = (prev >= 0) & (prev < vocab)
    offs_r = tl.arange(0, BLOCK_R)
    mask_r = offs_r < RANK
    w1_row = tl.load(
        w1_ptr + tl.where(valid, prev, 0) * RANK + offs_r, mask=mask_r & valid, other=0.0
    )
    tl.store(emb_ptr + req * RANK + offs_r, w1_row, mask=mask_r)


@triton.jit(do_not_specialize=_PAIR_LAYOUT_ARGS)
def _markov_add_local_argmax_kernel(
    base_ptr,
    stride_base,
    n_cols,
    col_base,
    chunk,
    bias_ptr,
    stride_bias,
    biased_ptr,
    stride_biased,
    out_ptr,
    stride_out,
    slot0,
    zero_lo,
    zero_hi,
    STORE_BIASED: tl.constexpr,
    ZERO_WIDTH: tl.constexpr,
    BLOCK_V: tl.constexpr,
):
    # base (logits of block position `step`) + bias, both upcast to float32
    # like the gathered reference, optionally stored, then the argmax of one
    # split.
    req = tl.program_id(0)
    split = tl.program_id(1)
    lo = split * chunk
    hi = tl.minimum(lo + chunk, n_cols)
    offs = tl.arange(0, BLOCK_V)
    base_row = base_ptr + req.to(tl.int64) * stride_base
    bias_row = bias_ptr + req.to(tl.int64) * stride_bias
    biased_row = biased_ptr + req.to(tl.int64) * stride_biased
    best_val = tl.full([BLOCK_V], float("-inf"), tl.float32)
    best_idx = tl.full([BLOCK_V], _INT32_MAX, tl.int32)
    for start in range(lo, hi, BLOCK_V):
        cols = start + offs
        mask = cols < hi
        base = tl.load(base_row + cols, mask=mask, other=0.0).to(tl.float32)
        bias = tl.load(bias_row + cols, mask=mask, other=0.0).to(tl.float32)
        if STORE_BIASED:
            tl.store(biased_row + cols, base + bias, mask=mask)
        vals = tl.where(mask, base + bias, float("-inf"))
        idx = tl.where(mask, cols, _INT32_MAX)
        best_val, best_idx = argmax_combine(best_val, best_idx, vals, idx)
    val, idx = tl.reduce((best_val, best_idx), 0, argmax_combine)
    _store_pair(
        out_ptr,
        req,
        stride_out,
        slot0 + split,
        val,
        _global_index(idx, col_base),
        zero_lo,
        zero_hi,
        split == 0,
        ZERO_WIDTH,
    )


class _PairLayout(NamedTuple):
    """Where the local kernels of one exchange publish their pairs."""

    buffer: torch.Tensor  # [rows, width] float32
    slot0: int  # first pair slot owned by this rank
    zero_lo: int  # columns [zero_lo, zero_hi) are this rank's; the rest is zeroed
    zero_hi: int
    zero_width: int  # 0 when there is nothing to zero (a single shard)
    splits: int  # column splits per rank, i.e. pair slots per rank
    chunk: int  # columns per split


class _PairExchange:
    """Lays out and exchanges ``(value, global index)`` pairs across a TP group.

    Each rank owns ``splits`` consecutive pair slots of a zero-padded
    ``[rows, width]`` float32 buffer and one all-reduce sums the buffers. A
    single shard (``all_reduce`` None) publishes its pairs and exchanges nothing.
    """

    def __init__(self, all_reduce: Optional[AllReduce], tp_size: int, tp_rank: int):
        self.all_reduce = all_reduce
        self.tp_size = tp_size
        self.tp_rank = tp_rank

    def layout(self, rows: int, n_cols: int, device: torch.device) -> _PairLayout:
        max_splits = triton.cdiv(n_cols, _LOCAL_BLOCK_V)
        splits = max(1, min(max_splits, triton.cdiv(_TARGET_PROGRAMS, max(rows, 1))))
        chunk = triton.cdiv(triton.cdiv(n_cols, splits), _LOCAL_BLOCK_V) * _LOCAL_BLOCK_V
        splits = max(1, triton.cdiv(n_cols, chunk))
        if self.tp_size == 1:
            buf = torch.empty((rows, 2 * splits), dtype=torch.float32, device=device)
            return _PairLayout(buf, 0, 0, 0, 0, splits, chunk)
        width = triton.next_power_of_2(2 * self.tp_size * splits)
        buf = torch.empty((rows, width), dtype=torch.float32, device=device)
        lo = 2 * self.tp_rank * splits
        return _PairLayout(buf, self.tp_rank * splits, lo, lo + 2 * splits, width, splits, chunk)

    def exchange(self, layout: _PairLayout) -> tuple[torch.Tensor, int]:
        """Every rank's pairs, ``[rows, width]``, and the number of pair slots."""
        if self.all_reduce is None:
            return layout.buffer, layout.splits
        return self.all_reduce(layout.buffer), self.tp_size * layout.splits


def _select_tokens(
    kernel,
    local: torch.Tensor,
    extra_args: tuple,
    col_base: int,
    exchange: _PairExchange,
    out_dtype: torch.dtype,
) -> torch.Tensor:
    """Run a local selection ``kernel`` over ``[rows, n_cols]`` (a shard of the)
    logits, exchange the pairs and reduce them to one global id per row."""
    assert local.dim() == 2 and local.stride(-1) == 1
    rows, n_cols = local.shape
    layout = exchange.layout(rows, n_cols, local.device)
    if rows > 0:
        kernel[(rows, layout.splits)](
            local,
            local.stride(0),
            n_cols,
            col_base,
            layout.chunk,
            *extra_args,
            layout.buffer,
            layout.buffer.stride(0),
            layout.slot0,
            layout.zero_lo,
            layout.zero_hi,
            ZERO_WIDTH=layout.zero_width,
            BLOCK_V=_LOCAL_BLOCK_V,
            num_warps=8,
        )
    pairs, n_slots = exchange.exchange(layout)
    out = torch.empty((rows,), dtype=out_dtype, device=local.device)
    if rows > 0:
        _reduce_pairs_kernel[(triton.cdiv(rows, _REDUCE_BLOCK_ROWS),)](
            pairs,
            pairs.stride(0),
            rows,
            n_slots,
            out,
            BLOCK_ROWS=_REDUCE_BLOCK_ROWS,
            BLOCK_SLOTS=triton.next_power_of_2(n_slots),
            num_warps=4,
        )
    return out


def _markov_chain_tokens(
    block_logits: torch.Tensor,
    first_prev_tokens: torch.Tensor,
    markov_w1: torch.Tensor,
    markov_w2_rows: torch.Tensor,
    col_base: int,
    exchange: _PairExchange,
    biased_out: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """Greedy vanilla-Markov block chain over (a shard of) the block logits.

    Args:
        block_logits: ``[B, K, n_cols]`` logits, unit vocab stride.
        first_prev_tokens: ``[B]`` anchor token ids.
        markov_w1: ``[vocab, rank]``, contiguous.
        markov_w2_rows: ``[n_cols, rank]`` rows of ``markov_w2`` for the columns
            of ``block_logits``.
        col_base: global vocab id of column 0.
        exchange: the TP pair exchange.
        biased_out: optional ``[B, K, n_cols]`` float32 destination of the
            biased logits (unit vocab stride).
    Returns:
        ``[B, K]`` int32 draft tokens.
    """
    num_reqs, block_size, n_cols = block_logits.shape
    device = block_logits.device
    tokens = torch.empty((num_reqs, block_size), dtype=torch.int32, device=device)
    if num_reqs == 0 or block_size == 0:
        return tokens
    assert markov_w1.is_contiguous() and block_logits.stride(-1) == 1
    vocab, rank = markov_w1.shape
    emb = torch.empty((num_reqs, rank), dtype=markov_w1.dtype, device=device)
    layout = exchange.layout(num_reqs, n_cols, device)
    pairs, n_slots = first_prev_tokens, 1
    for step in range(block_size + 1):
        _markov_reduce_embed_kernel[(num_reqs,)](
            pairs,
            pairs.stride(0) if step > 0 else 0,
            n_slots,
            first_prev_tokens,
            markov_w1,
            emb,
            tokens,
            tokens.stride(0),
            vocab,
            step,
            RANK=rank,
            FROM_ANCHOR=step == 0,
            BLOCK_SLOTS=triton.next_power_of_2(n_slots),
            BLOCK_R=triton.next_power_of_2(rank),
            num_warps=4,
        )
        if step == block_size:
            break
        # The same F.linear as the reference chain, on this shard's w2 rows.
        bias = F.linear(emb, markov_w2_rows)
        step_logits = block_logits[:, step]
        step_biased = step_logits if biased_out is None else biased_out[:, step]
        _markov_add_local_argmax_kernel[(num_reqs, layout.splits)](
            step_logits,
            step_logits.stride(0),
            n_cols,
            col_base,
            layout.chunk,
            bias,
            bias.stride(0),
            step_biased,
            step_biased.stride(0),
            layout.buffer,
            layout.buffer.stride(0),
            layout.slot0,
            layout.zero_lo,
            layout.zero_hi,
            STORE_BIASED=biased_out is not None,
            ZERO_WIDTH=layout.zero_width,
            BLOCK_V=_LOCAL_BLOCK_V,
            num_warps=8,
        )
        pairs, n_slots = exchange.exchange(layout)
    return tokens


def tp_pair_exchange(mapping: Mapping, strategy: AllReduceStrategy) -> _PairExchange:
    """The pair exchange over ``mapping``'s TP group, one float32 all-reduce
    with ``strategy``."""
    return _PairExchange(
        AllReduce(mapping, strategy=strategy, dtype=torch.float32),
        mapping.tp_size,
        mapping.tp_rank,
    )


def shard_argmax(
    local: torch.Tensor,
    col_base: int,
    exchange: _PairExchange,
    out_dtype: torch.dtype = torch.int64,
) -> torch.Tensor:
    """Global argmax over the vocab of shard logits ``local`` ``[rows, shard]``
    (unit vocab stride) whose column 0 is global vocab id ``col_base``: the
    ids ``torch.argmax`` gives on the gathered logits."""
    return _select_tokens(_local_argmax_kernel, local, (), col_base, exchange, out_dtype)


def key_exchange_takes(key_exchange: Optional["TPKeyExchange"], rows: int) -> bool:
    """Whether ``key_exchange`` (the TP group's ``ll_exchange.TPKeyExchange``,
    or None) takes a launch of ``rows`` rows."""
    return key_exchange is not None and 1 <= rows <= key_exchange.MAX_ROWS


def sharded_greedy_argmax(
    logits: torch.Tensor,
    vocab_offset: int,
    key_exchange: Optional["TPKeyExchange"],
    pair_exchange: Optional[_PairExchange],
    *,
    channel: int,
) -> torch.Tensor:
    """Global greedy tokens (int32) of this rank's vocab shard ``logits``
    ``[rows, V / tp]`` (unit vocab stride) whose column 0 is global vocab id
    ``vocab_offset``: for logits without NaN, the ids ``torch.argmax`` gives on
    the gathered logits (equal maxima go to the lowest global id); the key
    exchange orders NaN by its bit pattern.

    Collective over the TP group. The key exchange takes the rows where
    :func:`key_exchange_takes` holds (local first maximum, key packing and the
    exchange in one launch on ``channel``); the NCCL pair exchange
    ``pair_exchange`` takes the others and must be given where the key
    exchange cannot take the rows. The choice depends only on the row count
    and on whether the group has a key exchange, which
    ``ll_exchange.create_tp_key_exchange`` makes agree across the group, so
    every rank takes the same path.
    """
    if key_exchange_takes(key_exchange, logits.shape[0]):
        return key_exchange.argmax_logits(logits, vocab_offset=vocab_offset, channel=channel)
    return shard_argmax(logits, vocab_offset, pair_exchange, torch.int32)


def markov_chain_logits(
    base_logits: torch.Tensor,
    first_prev_tokens: torch.Tensor,
    markov_w1: torch.Tensor,
    markov_w2: torch.Tensor,
    tp_exchange: Optional[_PairExchange] = None,
) -> torch.Tensor:
    """The DSpark vanilla-Markov greedy block chain, returning the biased logits.

    Each block position takes three launches: resolve the previous token and
    gather its ``markov_w1`` row, the bias GEMV, add + argmax.

    Args:
        base_logits: ``[B, K, n]`` float32 block logits, unit vocab stride:
            the full vocab, or with ``tp_exchange`` this rank's contiguous
            vocab shard.
        first_prev_tokens: ``[B]`` anchor token ids.
        markov_w1, markov_w2: ``[vocab, rank]`` Markov head weights of one
            dtype, ``markov_w1`` contiguous.
        tp_exchange: the TP group's pair exchange (:func:`tp_pair_exchange`)
            when ``base_logits`` is a vocab shard.
    Returns:
        ``[B, K, n]`` float32 biased logits: (this rank's shard of) the eager
        chain (``modeling_speculative.dspark_markov_chain`` over the raw
        Markov tensors) advanced by a plain argmax of the full vocab. The bias
        is the same ``F.linear`` GEMV over this shard's ``markov_w2`` rows;
        the result is bit-identical on the tested shapes, which cuBLAS does
        not guarantee for every shard width.
    """
    assert base_logits.dtype == torch.float32
    n_cols = base_logits.shape[-1]
    if tp_exchange is None:
        col_base, exchange = 0, _PairExchange(None, 1, 0)
    else:
        assert n_cols * tp_exchange.tp_size == markov_w2.shape[0]
        col_base, exchange = tp_exchange.tp_rank * n_cols, tp_exchange
    biased = torch.empty_like(base_logits)
    _markov_chain_tokens(
        base_logits,
        first_prev_tokens,
        markov_w1,
        markov_w2[col_base : col_base + n_cols],
        col_base,
        exchange,
        biased_out=biased,
    )
    return biased


@triton.jit
def _markov_sample_local_kernel(
    base_ptr,
    stride_base,
    bias_ptr,
    stride_bias,
    out_ptr,
    stride_out_slot,
    slots_ptr,
    n_cols,
    chunk,
    temp_ptr,
    seed_ptr,
    offset_ptr,
    greedy_threshold,
    stats_ptr,
    stride_stats,
    HAS_SLOTS: tl.constexpr,
    BLOCK_V: tl.constexpr,
):
    # One split of one request's row at one block position: x = base + bias
    # rounded to the logits dtype, s = x / T stored to the proposal row, and
    # the split's Gumbel-max winner of s + G plus its softmax statistics
    # (max, sum of exp(s - max)), published as 4 floats at slot `split`. The
    # winner's score is kept as (s - max) + G against the split's max, so the
    # noise is never added to a large s and rounded away.
    # The noise for vocab id v is _gumbel_fine of Philox(seed, (v // 2,
    # offset lo, offset hi, 0)) outputs (2 * (v % 2), 2 * (v % 2) + 1). A
    # greedy row (T <= threshold) takes the plain argmax of x and publishes no
    # statistics.
    GROUPS: tl.constexpr = BLOCK_V // 2
    req = tl.program_id(0)
    split = tl.program_id(1)
    lo = split * chunk
    hi = tl.minimum(lo + chunk, n_cols)
    offs_g = tl.arange(0, GROUPS)
    offs_l = tl.arange(0, 2)
    base_row = base_ptr + req.to(tl.int64) * stride_base
    bias_row = bias_ptr + req.to(tl.int64) * stride_bias
    if HAS_SLOTS:
        out_row = out_ptr + tl.load(slots_ptr + req).to(tl.int64) * stride_out_slot
    else:
        out_row = out_ptr + req.to(tl.int64) * stride_out_slot
    temperature = tl.load(temp_ptr + req).to(tl.float32)
    is_greedy = temperature <= greedy_threshold
    inv_t = 1.0 / tl.where(is_greedy, 1.0, temperature)
    seed = tl.load(seed_ptr + req).to(tl.int64)
    offset = tl.load(offset_ptr + req).to(tl.int64)
    c1 = tl.full([GROUPS], 0, tl.uint32) + (offset & 0xFFFFFFFF).to(tl.uint32)
    c2 = tl.full([GROUPS], 0, tl.uint32) + ((offset >> 32) & 0xFFFFFFFF).to(tl.uint32)
    c3 = tl.full([GROUPS], 0, tl.uint32)
    best_val = tl.full([GROUPS, 2], float("-inf"), tl.float32)
    best_idx = tl.full([GROUPS, 2], _INT32_MAX, tl.int32)
    run_max = tl.full([GROUPS, 2], float("-inf"), tl.float32)
    run_sum = tl.zeros([GROUPS, 2], tl.float32)
    for start in range(lo, hi, BLOCK_V):
        cols = start + offs_g[:, None] * 2 + offs_l[None, :]
        mask = cols < hi
        base = tl.load(base_row + cols, mask=mask, other=0.0)
        bias = tl.load(bias_row + cols, mask=mask, other=0.0).to(tl.float32)
        # As `base + bias` in torch: the sum rounded to the logits dtype.
        x = (base.to(tl.float32) + bias).to(base.dtype).to(tl.float32)
        s = x * inv_t
        tl.store(out_row + cols, s, mask=mask)
        s = tl.where(mask, s, float("-inf"))
        vals = s
        if not is_greedy:
            counter = (start // 2 + offs_g).to(tl.uint32)
            r0, r1, r2, r3 = tl.philox(seed, counter, c1, c2, c3)
            noise = tl.join(_gumbel_fine(r0, r1), _gumbel_fine(r2, r3))
            new_max = tl.maximum(run_max, s)
            shift = tl.where(new_max == float("-inf"), 0.0, run_max - new_max)
            run_sum = run_sum * tl.exp(shift) + tl.where(
                s > float("-inf"), tl.exp(s - new_max), 0.0
            )
            # Scores are relative to the lane's running max: re-centre the kept
            # winner on the new max, then score this block against it.
            best_val = best_val + shift
            vals = tl.where(s > float("-inf"), (s - new_max) + noise, float("-inf"))
            run_max = new_max
        idx = tl.where(mask, cols, _INT32_MAX)
        best_val, best_idx = argmax_combine(best_val, best_idx, vals, idx)
    split_max = tl.max(tl.max(run_max, 1), 0)
    # Lane scores onto the split's max (a greedy row keeps its plain x / T).
    best_val = best_val + tl.where(run_max == float("-inf"), 0.0, run_max - split_max)
    best_val, best_idx = tl.reduce((best_val, best_idx), 1, argmax_combine)
    val, idx = tl.reduce((best_val, best_idx), 0, argmax_combine)
    scale = tl.exp(tl.where(run_max == float("-inf"), float("-inf"), run_max - split_max))
    split_sum = tl.sum(tl.sum(run_sum * scale, 1), 0)
    stats = stats_ptr + req.to(tl.int64) * stride_stats + 4 * split
    tl.store(stats, val)
    tl.store(stats + 1, tl.where(idx == _INT32_MAX, _EMPTY_INDEX, idx).to(tl.float32))
    tl.store(stats + 2, split_max)
    tl.store(stats + 3, split_sum)


@triton.jit
def _markov_sample_reduce_kernel(
    stats_ptr,
    stride_stats,
    n_splits,
    w1_ptr,
    emb_ptr,
    tokens_ptr,
    stride_tokens,
    norm_ptr,
    stride_norm,
    step,
    RANK: tl.constexpr,
    BLOCK_SLOTS: tl.constexpr,
    BLOCK_R: tl.constexpr,
):
    # One request: the Gumbel-max winner over the splits is draft token
    # `step` (and the next position's previous token, whose markov_w1 row is
    # gathered), and the splits' statistics merge into the row's softmax
    # (max, sum), stored for the normalization pass.
    req = tl.program_id(0)
    slots = tl.arange(0, BLOCK_SLOTS)
    smask = slots < n_splits
    ptrs = stats_ptr + req.to(tl.int64) * stride_stats + slots * 4
    vals = tl.load(ptrs, mask=smask, other=float("-inf"))
    gidx = tl.load(ptrs + 1, mask=smask, other=0.0).to(tl.int32)
    gidx = tl.where(smask, gidx, _INT32_MAX)
    split_max = tl.load(ptrs + 2, mask=smask, other=float("-inf"))
    split_sum = tl.load(ptrs + 3, mask=smask, other=0.0)
    row_max = tl.max(split_max, 0)
    # Split scores are relative to their split's max; a greedy row's are not.
    vals = vals + tl.where(split_max == float("-inf"), 0.0, split_max - row_max)
    _, token = tl.reduce((vals, gidx), 0, argmax_combine)
    scale = tl.exp(tl.where(split_max == float("-inf"), float("-inf"), split_max - row_max))
    row_sum = tl.sum(split_sum * scale, 0)
    tl.store(tokens_ptr + req.to(tl.int64) * stride_tokens + step, token)
    norm = norm_ptr + req.to(tl.int64) * stride_norm + 2 * step
    tl.store(norm, row_max)
    tl.store(norm + 1, row_sum)
    offs_r = tl.arange(0, BLOCK_R)
    mask_r = offs_r < RANK
    w1_row = tl.load(w1_ptr + token.to(tl.int64) * RANK + offs_r, mask=mask_r, other=0.0)
    tl.store(emb_ptr + req * RANK + offs_r, w1_row, mask=mask_r)


@triton.jit
def _markov_sample_normalize_kernel(
    out_ptr,
    stride_out_slot,
    stride_out_step,
    slots_ptr,
    n_cols,
    chunk,
    num_steps,
    temp_ptr,
    greedy_threshold,
    norm_ptr,
    stride_norm,
    tokens_ptr,
    stride_tokens,
    HAS_SLOTS: tl.constexpr,
    BLOCK_V: tl.constexpr,
):
    # Turns the stored s = x / T of (request, position) into the proposal
    # softmax(s) = exp(s - max) / sum, the distribution the Gumbel-max draw
    # sampled from; a greedy row becomes the one-hot of its argmax token.
    row = tl.program_id(0)
    split = tl.program_id(1)
    req = row // num_steps
    step = row % num_steps
    lo = split * chunk
    hi = tl.minimum(lo + chunk, n_cols)
    offs = tl.arange(0, BLOCK_V)
    if HAS_SLOTS:
        slot = tl.load(slots_ptr + req).to(tl.int64)
    else:
        slot = req.to(tl.int64)
    out_row = out_ptr + slot * stride_out_slot + step.to(tl.int64) * stride_out_step
    temperature = tl.load(temp_ptr + req).to(tl.float32)
    is_greedy = temperature <= greedy_threshold
    norm = norm_ptr + req.to(tl.int64) * stride_norm + 2 * step
    row_max = tl.load(norm)
    inv_sum = 1.0 / tl.load(norm + 1)
    token = tl.load(tokens_ptr + req.to(tl.int64) * stride_tokens + step)
    for start in range(lo, hi, BLOCK_V):
        cols = start + offs
        mask = cols < hi
        if is_greedy:
            probs = tl.where(cols == token, 1.0, 0.0)
        else:
            s = tl.load(out_row + cols, mask=mask, other=float("-inf"))
            probs = tl.exp(s - row_max) * inv_sum
        tl.store(out_row + cols, probs, mask=mask)


def markov_sampled_chain(
    block_logits: torch.Tensor,
    first_prev_tokens: torch.Tensor,
    markov_w1: torch.Tensor,
    markov_w2: torch.Tensor,
    temperatures: torch.Tensor,
    seeds: torch.Tensor,
    offsets: torch.Tensor,
    probs_out: torch.Tensor,
    slots: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """Ancestral, temperature-only DSpark vanilla-Markov block chain over the full vocab.

    Position ``k`` of request ``b`` draws ``d_k`` from
    ``softmax((base[b, k] + markov_w2 @ markov_w1[d_{k-1}]) / T_b)`` by
    Gumbel-max on 64 Philox bits per entry (``_gumbel_fine``: only a token
    below ~4e-16 of its row's largest probability is never drawn, against
    ~4e-9 for the 23-bit noise of :meth:`VocabParallelHead.sample`), ``d_{-1}``
    being the anchor, and
    that softmax is written to ``probs_out``, so every stored row is the
    distribution its token was drawn from. A row with ``T`` at or below
    ``GREEDY_TEMPERATURE_THRESHOLD`` takes the argmax and stores its one-hot.
    Each position takes three launches (bias GEMV, local sample, reduce +
    gather) and one launch normalizes all rows at the end; nothing
    synchronizes with the host, so the chain is CUDA-graph capturable.

    Args:
        block_logits: ``[B, K, vocab]`` block logits, unit vocab stride.
        first_prev_tokens: ``[B]`` anchor token ids (out of vocab: no bias).
        markov_w1, markov_w2: ``[vocab, rank]`` Markov head weights,
            ``markov_w1`` contiguous.
        temperatures: ``[B]`` float32.
        seeds: ``[B]`` Philox seeds.
        offsets: ``[K, B]`` Philox offsets of each position, rows contiguous.
        probs_out: float32 destination with unit vocab stride, at least
            ``vocab`` wide: ``[slots, >= K, >= vocab]`` indexed by ``slots``,
            or ``[B, >= K, >= vocab]`` without them.
        slots: optional ``[B]`` row of ``probs_out`` per request.
    Returns:
        ``[B, K]`` int32 draft tokens.
    """
    num_reqs, num_steps, vocab = block_logits.shape
    # The kernels read every bias column and gather markov_w1 rows of drawn
    # tokens up to the logits width, so narrower tables would be read past.
    if markov_w1.shape[0] != vocab or markov_w2.shape[0] != vocab:
        raise ValueError(
            f"DSpark Markov head: tables of {markov_w1.shape[0]} / {markov_w2.shape[0]} "
            f"rows do not match the draft logits width {vocab}."
        )
    device = block_logits.device
    tokens = torch.empty((num_reqs, num_steps), dtype=torch.int32, device=device)
    if num_reqs == 0 or num_steps == 0:
        return tokens
    assert vocab < _MAX_VOCAB and block_logits.stride(-1) == 1
    assert markov_w1.is_contiguous() and probs_out.dtype == torch.float32
    assert probs_out.stride(-1) == 1 and probs_out.shape[-1] >= vocab
    assert offsets.shape == (num_steps, num_reqs) and (num_reqs == 1 or offsets.stride(1) == 1)
    rank = markov_w1.shape[1]
    layout = _PairExchange(None, 1, 0).layout(num_reqs, vocab, device)
    stats = torch.empty((num_reqs, 4 * layout.splits), dtype=torch.float32, device=device)
    norm = torch.empty((num_reqs, 2 * num_steps), dtype=torch.float32, device=device)
    emb = torch.empty((num_reqs, rank), dtype=markov_w1.dtype, device=device)
    has_slots = slots is not None
    slots_arg = slots if has_slots else tokens
    block_r = triton.next_power_of_2(rank)
    _markov_reduce_embed_kernel[(num_reqs,)](
        first_prev_tokens,
        0,
        1,
        first_prev_tokens,
        markov_w1,
        emb,
        tokens,
        tokens.stride(0),
        markov_w1.shape[0],
        0,
        RANK=rank,
        FROM_ANCHOR=True,
        BLOCK_SLOTS=1,
        BLOCK_R=block_r,
        num_warps=4,
    )
    for step in range(num_steps):
        bias = F.linear(emb, markov_w2)
        step_logits = block_logits[:, step]
        step_out = probs_out[:, step]
        _markov_sample_local_kernel[(num_reqs, layout.splits)](
            step_logits,
            step_logits.stride(0),
            bias,
            bias.stride(0),
            step_out,
            step_out.stride(0),
            slots_arg,
            vocab,
            layout.chunk,
            temperatures,
            seeds,
            offsets[step],
            GREEDY_TEMPERATURE_THRESHOLD,
            stats,
            stats.stride(0),
            HAS_SLOTS=has_slots,
            BLOCK_V=_LOCAL_BLOCK_V,
            num_warps=8,
            # Left alone the compiler takes ~134 registers, so one 256-thread
            # block per SM; 80 fits three, which is worth the few spills at
            # batch >= 8.
            maxnreg=80,
        )
        _markov_sample_reduce_kernel[(num_reqs,)](
            stats,
            stats.stride(0),
            layout.splits,
            markov_w1,
            emb,
            tokens,
            tokens.stride(0),
            norm,
            norm.stride(0),
            step,
            RANK=rank,
            BLOCK_SLOTS=triton.next_power_of_2(layout.splits),
            BLOCK_R=block_r,
            num_warps=4,
        )
    _markov_sample_normalize_kernel[(num_reqs * num_steps, layout.splits)](
        probs_out,
        probs_out.stride(0),
        probs_out.stride(1),
        slots_arg,
        vocab,
        layout.chunk,
        num_steps,
        temperatures,
        GREEDY_TEMPERATURE_THRESHOLD,
        norm,
        norm.stride(0),
        tokens,
        tokens.stride(0),
        HAS_SLOTS=has_slots,
        BLOCK_V=_LOCAL_BLOCK_V,
        num_warps=8,
    )
    return tokens


class VocabParallelHead:
    """Token selection over a column-parallel LM head from this rank's vocab shard.

    Args:
        lm_head: an ``LMHead`` for which :meth:`supports` holds.
    """

    def __init__(self, lm_head: LMHead):
        self.lm_head = lm_head
        mapping = lm_head.mapping
        self.vocab_size = lm_head.num_embeddings
        self.shard_width = lm_head.out_features
        self.col_base = mapping.tp_rank * self.shard_width
        # The pairs carry token indices as float32 and must sum exactly, so the
        # exchange picks its own exact strategy rather than the model's
        # allreduce_strategy, which may be lossy (LOWPRECISION) or need user
        # buffers (UB).
        self._exchange = _PairExchange(
            AllReduce(mapping, strategy=AllReduceStrategy.AUTO, dtype=torch.float32),
            mapping.tp_size,
            mapping.tp_rank,
        )
        logger.info(
            f"Vocab-parallel LM-head token selection: tp={mapping.tp_size}, "
            f"shard={self.shard_width}, vocab={self.vocab_size}"
        )

    @staticmethod
    def supports(lm_head: torch.nn.Module) -> bool:
        """Whether ``lm_head`` is a gathered, evenly vocab-sharded TP ``LMHead``.

        Each shard must be a multiple of 4 columns (the sampler draws Philox
        noise in 4-column groups of the global vocab) and the vocab below
        ``2**24`` (indices travel as float32).
        """
        return (
            isinstance(lm_head, LMHead)
            and _gathers_even_vocab_shards(lm_head)
            and lm_head.out_features % 4 == 0
        )

    def local_logits(self, hidden_states: torch.Tensor) -> torch.Tensor:
        """This rank's ``[rows, shard]`` logits in the head's output dtype."""
        return self.lm_head.apply_linear(hidden_states, self.lm_head.bias)

    def shard_logits(self, hidden_states: torch.Tensor) -> "VocabShardedLogits":
        """This rank's logits of ``hidden_states``, wrapped for a spec worker."""
        return VocabShardedLogits(self, self.local_logits(hidden_states))

    def gather_logits(self, local: torch.Tensor) -> torch.Tensor:
        """The gathered ``[rows, vocab]`` float32 logits, identical to
        ``LogitsProcessor`` on the gathered head."""
        return allgather(local, self.lm_head.mapping, dim=-1).float()

    def argmax(self, local: torch.Tensor, out_dtype: torch.dtype = torch.int64) -> torch.Tensor:
        """Global argmax over the vocab of shard logits ``[rows, shard]``."""
        return shard_argmax(local, self.col_base, self._exchange, out_dtype)

    def sample(
        self,
        local: torch.Tensor,
        temperatures: torch.Tensor,
        seeds: torch.Tensor,
        offsets: torch.Tensor,
        greedy_threshold: float,
    ) -> torch.Tensor:
        """One temperature-only draw per row of shard logits ``[rows, shard]``.

        Rows whose temperature is at or below ``greedy_threshold`` take the
        argmax. ``temperatures`` / ``seeds`` / ``offsets`` hold one entry per
        row (float32 / int64 / int64).
        """
        return _select_tokens(
            _local_sample_kernel,
            local,
            (temperatures, seeds, offsets, float(greedy_threshold)),
            self.col_base,
            self._exchange,
            torch.int64,
        )

    def markov_tokens(
        self,
        local_block: torch.Tensor,
        first_prev_tokens: torch.Tensor,
        markov_w1: torch.Tensor,
        markov_w2: torch.Tensor,
    ) -> torch.Tensor:
        """Greedy DSpark block draft tokens from shard block logits.

        Args:
            local_block: ``[B, K, shard]`` shard logits of the block positions.
            first_prev_tokens: ``[B]`` anchor token ids (step 0's prev).
            markov_w1, markov_w2: ``[vocab, rank]`` Markov head weights,
                contiguous and of one dtype.
        Returns:
            ``[B, K]`` int32 draft tokens: the per-position argmax of the
            eager chain on the gathered logits (bit-identical as described in
            :func:`markov_chain_logits`).
        """
        w2_rows = markov_w2[self.col_base : self.col_base + self.shard_width]
        return _markov_chain_tokens(
            local_block, first_prev_tokens, markov_w1, w2_rows, self.col_base, self._exchange
        )


class VocabShardedLogits:
    """This rank's vocab shard of the target logits, handed to a spec worker in
    place of the gathered float32 logits.

    The worker selects tokens from it (:meth:`select_tokens`) when the batch's
    sampling allows, and otherwise materializes the gathered logits
    (:meth:`gather`).
    """

    def __init__(self, head: VocabParallelHead, local: torch.Tensor):
        self.head = head
        self.local = local

    @property
    def device(self) -> torch.device:
        return self.local.device

    @property
    def num_rows(self) -> int:
        return self.local.shape[0]

    def gather(self) -> torch.Tensor:
        """The gathered ``[rows, vocab]`` float32 logits."""
        return self.head.gather_logits(self.local)

    def select_tokens(self, spec_metadata) -> torch.Tensor:
        """One target token per row: the argmax for an all-greedy batch, else a
        temperature-only draw (the caller guarantees the sampling mode)."""
        if spec_metadata.is_all_greedy_sample:
            return self.head.argmax(self.local)
        rows = self.num_rows
        return self.head.sample(
            self.local,
            spec_metadata.temperatures[:rows],
            spec_metadata.seeds[:rows],
            spec_metadata.offsets[:rows],
            GREEDY_TEMPERATURE_THRESHOLD,
        )
