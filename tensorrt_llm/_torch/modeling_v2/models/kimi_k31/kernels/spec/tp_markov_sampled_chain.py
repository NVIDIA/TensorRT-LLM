# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""TP-sharded ancestral vanilla-Markov block sampling kernels for DSpark on SM103 TEP.

Each TP rank owns a contiguous vocab shard ``[col_base, col_base + shard)`` of both the draft block
logits and ``markov_w2`` (``1 / tp_size`` of the 168 MiB table: 10.5 MiB on TP16, 21 MiB on TP8).
At every position ``k`` in ``0 .. K - 1``:

1. ``bias = F.linear(emb, markov_w2_shard)`` computes only this rank's shard of the Markov bias.
2. :func:`_tp_markov_sample_local_kernel` adds ``base + bias`` in FP32, scales by ``1 / T``,
   generates the exact 64-bit Philox Gumbel noise keyed by global vocab id ``col_base + col``, and
   publishes per-split ``(val, gidx, split_max, split_sum)`` statistics (4 floats per split).
3. The tiny ``[B, 4 * splits]`` FP32 statistics are all-gathered across the TP group.
4. :func:`_tp_markov_sample_reduce_kernel` merges all ``tp_size * splits`` slots into the exact
   global Gumbel-max token, global softmax normalizer ``(row_max, row_sum)``, and next ``emb`` row
   from ``markov_w1``.
5. When ``probs_out`` is requested (rejection sampling), :func:`_tp_markov_sample_normalize_kernel`
   normalizes each rank's shard, the FP32 probability shards are gathered once at the end, and
   :func:`_scatter_probs_rows_kernel` scatters them into ``probs_out[slots, :K, :V]``.

Every launch shape depends only on static tensor shapes and nothing synchronizes with the host, so
the chain is CUDA-graph capturable.
"""

from __future__ import annotations

import threading
from typing import Callable, Optional

import torch
import torch.nn.functional as F
import triton
import triton.language as tl

from tensorrt_llm._torch.cute_dsl_utils import IS_CUTLASS_DSL_AVAILABLE
from tensorrt_llm._torch.flashinfer_utils import get_env_enable_pdl
from tensorrt_llm._torch.pyexecutor.sampler.ops.vanilla import GREEDY_TEMPERATURE_THRESHOLD
from tensorrt_llm._torch.speculative.vocab_parallel import (
    _EMPTY_INDEX,
    _INT32_MAX,
    _LOCAL_BLOCK_V,
    _MAX_VOCAB,
    _TARGET_PROGRAMS,
    _gumbel_fine,
    _markov_reduce_embed_kernel,
    argmax_combine,
)

if IS_CUTLASS_DSL_AVAILABLE:
    from tensorrt_llm._torch.modeling_v2.models.kimi_k31.kernels.gemm import (
        splitk_chunked as _splitk_chunked,
    )

#: Cap on gathered per-step stats message bytes so the exchange stays within one Lamport round.
DEFAULT_STATS_MAX_BYTES = 1 << 20
#: Maximum total slots ``tp_size * splits`` reduced by one CTA in ``_tp_markov_sample_reduce_kernel``.
_MAX_TOTAL_SLOTS = 256
#: Finer single-block tile for low-batch decode occupancy (e.g., TEP16 shard=10240 -> 16 x 640).
_SMALL_BLOCK_V = 1024
_SMALL_MIN_CHUNK = 512
_SMALL_CHUNK_ALIGN = 128
#: Vocab-sharded ``markov_w2`` shapes served by ``ChunkedSplitK`` at ``M <= 16`` (TP16 / TP32).
_MARKOV_W2_SPLITK_SHAPES = frozenset({(10240, 512), (5120, 512)})
_MARKOV_COMPILE_LOCK = threading.Lock()
_WARMED_MARKOV_KEYS: set[tuple[tuple[int, int, int, int], bool, int]] = set()


def markov_w2_splitk_config(
    num_reqs: int,
    emb: torch.Tensor,
    markov_w2_shard: torch.Tensor,
) -> Optional[tuple[int, int, int, int]]:
    """``ChunkedSplitK`` config for ``emb @ markov_w2_shard.T`` on low-M BF16 SM100/SM103 shards."""
    if not IS_CUTLASS_DSL_AVAILABLE or not 1 <= num_reqs <= 16:
        return None
    if (
        not emb.is_cuda
        or emb.dtype != torch.bfloat16
        or markov_w2_shard.dtype != torch.bfloat16
        or not emb.is_contiguous()
        or not markov_w2_shard.is_contiguous()
        or emb.data_ptr() % 32 != 0
        or markov_w2_shard.data_ptr() % 32 != 0
    ):
        return None
    if tuple(markov_w2_shard.shape) not in _MARKOV_W2_SPLITK_SHAPES:
        return None
    if torch.cuda.get_device_capability(emb.device) not in ((10, 0), (10, 3)):
        return None
    return (64, 8 if num_reqs <= 8 else 16, 1, 4)


def _cdiv(a: int, b: int) -> int:
    return (a + b - 1) // b


def tp_markov_splits(
    num_reqs: int,
    shard_width: int,
    tp_size: int,
    max_stats_bytes: int = DEFAULT_STATS_MAX_BYTES,
) -> tuple[int, int]:
    """Choose ``(splits, chunk)`` for one rank's vocab shard.

    ``chunk`` is always even (a multiple of ``_SMALL_CHUNK_ALIGN`` when ``chunk <= _SMALL_BLOCK_V``
    for low-batch decode occupancy, else a multiple of ``_LOCAL_BLOCK_V``) so global 2-column Philox
    groups never straddle a split, ``tp_size * splits <= _MAX_TOTAL_SLOTS``, and the gathered
    per-step stats tensor fits ``max_stats_bytes`` whenever ``splits >= 1`` allows.
    """
    max_splits_tp = max(1, _MAX_TOTAL_SLOTS // max(tp_size, 1))
    # Each split contributes 4 FP32 words (16 bytes) per request and per rank.
    max_splits_msg = max(1, max_stats_bytes // max(1, num_reqs * 16 * max(tp_size, 1)))
    target_splits = max(
        1,
        min(_cdiv(_TARGET_PROGRAMS, max(num_reqs, 1)), max_splits_tp, max_splits_msg),
    )
    if shard_width >= _SMALL_MIN_CHUNK * 2 and _cdiv(shard_width, target_splits) <= _SMALL_BLOCK_V:
        max_small_splits = max(1, shard_width // _SMALL_MIN_CHUNK)
        splits = min(target_splits, max_small_splits)
        chunk = _cdiv(_cdiv(shard_width, splits), _SMALL_CHUNK_ALIGN) * _SMALL_CHUNK_ALIGN
        if chunk <= _SMALL_BLOCK_V:
            splits = max(1, _cdiv(shard_width, chunk))
            return splits, chunk
    max_splits = max(1, _cdiv(shard_width, _LOCAL_BLOCK_V))
    splits = min(target_splits, max_splits)
    chunk = _cdiv(_cdiv(shard_width, splits), _LOCAL_BLOCK_V) * _LOCAL_BLOCK_V
    splits = max(1, _cdiv(shard_width, chunk))
    return splits, chunk


@triton.jit(
    do_not_specialize=[
        "stride_base",
        "stride_bias",
        "stride_out_slot",
        "col_base",
        "chunk",
        "stride_stats",
        "dummy_slot_row",
        "offset_delta",
    ]
)
def _tp_markov_sample_local_kernel(
    base_ptr,
    stride_base,
    bias_ptr,
    stride_bias,
    out_ptr,
    stride_out_slot,
    slots_ptr,
    pad_slots_ptr,
    n_cols,
    col_base,
    chunk,
    temp_ptr,
    seed_ptr,
    offset_ptr,
    greedy_threshold,
    dummy_slot_row,
    offset_delta,
    stats_ptr,
    stride_stats,
    HAS_SLOTS: tl.constexpr,
    HAS_DUMMY_SLOT: tl.constexpr,
    STORE_SCALED: tl.constexpr,
    SINGLE_BLOCK: tl.constexpr,
    BLOCK_V: tl.constexpr,
):
    # One split of one request's vocab shard at one block position: computes x = base + bias in
    # FP32, optionally stores s = x / T, and publishes this split's Gumbel-max winner of s + G
    # (relative to the split's max) plus its softmax statistics (split_max, split_sum) as 4 FP32
    # values at slot `split`. Philox noise is keyed by global vocab index `col_base + cols`, so
    # every entry draws the exact same 64-bit Gumbel sample as the full-vocab chain.
    GROUPS: tl.constexpr = BLOCK_V // 2
    req = tl.program_id(0)
    split = tl.program_id(1)
    lo = split * chunk
    hi = tl.minimum(lo + chunk, n_cols)
    offs_g = tl.arange(0, GROUPS)
    offs_l = tl.arange(0, 2)
    base_row = base_ptr + req.to(tl.int64) * stride_base
    bias_row = bias_ptr + req.to(tl.int64) * stride_bias
    is_pad = False
    if HAS_DUMMY_SLOT:
        is_pad = tl.load(pad_slots_ptr + req).to(tl.int64) == dummy_slot_row
    if STORE_SCALED:
        if HAS_SLOTS:
            out_row = out_ptr + tl.load(slots_ptr + req).to(tl.int64) * stride_out_slot
        else:
            out_row = out_ptr + req.to(tl.int64) * stride_out_slot
    temperature = tl.load(temp_ptr + req).to(tl.float32)
    is_greedy = temperature <= greedy_threshold
    inv_t = 1.0 / tl.where(is_greedy, 1.0, temperature)
    seed = tl.load(seed_ptr + req).to(tl.int64)
    offset = tl.load(offset_ptr + req).to(tl.int64) + offset_delta.to(tl.int64)
    c1 = tl.full([GROUPS], 0, tl.uint32) + (offset & 0xFFFFFFFF).to(tl.uint32)
    c2 = tl.full([GROUPS], 0, tl.uint32) + ((offset >> 32) & 0xFFFFFFFF).to(tl.uint32)
    c3 = tl.full([GROUPS], 0, tl.uint32)

    if SINGLE_BLOCK:
        cols = lo + offs_g[:, None] * 2 + offs_l[None, :]
        mask = cols < hi
        base = tl.where(
            is_pad,
            0.0,
            tl.load(base_row + cols, mask=mask & (~is_pad), other=0.0).to(tl.float32),
        )
        bias = tl.load(bias_row + cols, mask=mask, other=0.0).to(tl.float32)
        s = (base + bias) * inv_t
        if STORE_SCALED:
            tl.store(out_row + cols, s, mask=mask)
        s = tl.where(mask, s, float("-inf"))
        if not is_greedy:
            counter = ((col_base + lo) // 2 + offs_g).to(tl.uint32)
            r0, r1, r2, r3 = tl.philox(seed, counter, c1, c2, c3)
            noise = tl.join(_gumbel_fine(r0, r1), _gumbel_fine(r2, r3))
            split_max = tl.max(tl.max(s, 1), 0)
            valid_s = s > float("-inf")
            shifted = tl.where(valid_s, s - split_max, float("-inf"))
            vals = tl.where(valid_s, shifted + noise, float("-inf"))
            split_sum = tl.sum(tl.sum(tl.where(valid_s, tl.exp(shifted), 0.0), 1), 0)
        else:
            split_max = tl.full((), float("-inf"), tl.float32)
            vals = s
            split_sum = tl.full((), 0.0, tl.float32)
        idx_2d = tl.where(mask, cols, _INT32_MAX)
        best_val, best_idx = tl.reduce((vals, idx_2d), 1, argmax_combine)
        val, idx = tl.reduce((best_val, best_idx), 0, argmax_combine)
    else:
        best_val = tl.full([GROUPS, 2], float("-inf"), tl.float32)
        best_idx = tl.full([GROUPS, 2], _INT32_MAX, tl.int32)
        run_max = tl.full([GROUPS, 2], float("-inf"), tl.float32)
        run_sum = tl.zeros([GROUPS, 2], tl.float32)
        for start in range(lo, hi, BLOCK_V):
            cols = start + offs_g[:, None] * 2 + offs_l[None, :]
            mask = cols < hi
            base = tl.where(
                is_pad,
                0.0,
                tl.load(base_row + cols, mask=mask & (~is_pad), other=0.0).to(tl.float32),
            )
            bias = tl.load(bias_row + cols, mask=mask, other=0.0).to(tl.float32)
            x = base + bias
            s = x * inv_t
            if STORE_SCALED:
                tl.store(out_row + cols, s, mask=mask)
            s = tl.where(mask, s, float("-inf"))
            vals = s
            if not is_greedy:
                counter = ((col_base + start) // 2 + offs_g).to(tl.uint32)
                r0, r1, r2, r3 = tl.philox(seed, counter, c1, c2, c3)
                noise = tl.join(_gumbel_fine(r0, r1), _gumbel_fine(r2, r3))
                new_max = tl.maximum(run_max, s)
                shift = tl.where(new_max == float("-inf"), 0.0, run_max - new_max)
                run_sum = run_sum * tl.exp(shift) + tl.where(
                    s > float("-inf"), tl.exp(s - new_max), 0.0
                )
                best_val = best_val + shift
                vals = tl.where(s > float("-inf"), (s - new_max) + noise, float("-inf"))
                run_max = new_max
            idx_2d = tl.where(mask, cols, _INT32_MAX)
            best_val, best_idx = argmax_combine(best_val, best_idx, vals, idx_2d)
        split_max = tl.max(tl.max(run_max, 1), 0)
        best_val = best_val + tl.where(run_max == float("-inf"), 0.0, run_max - split_max)
        best_val, best_idx = tl.reduce((best_val, best_idx), 1, argmax_combine)
        val, idx = tl.reduce((best_val, best_idx), 0, argmax_combine)
        scale = tl.exp(tl.where(run_max == float("-inf"), float("-inf"), run_max - split_max))
        split_sum = tl.sum(tl.sum(run_sum * scale, 1), 0)
    stats = stats_ptr + req.to(tl.int64) * stride_stats + 4 * split
    tl.store(stats, val)
    tl.store(stats + 1, tl.where(idx == _INT32_MAX, _EMPTY_INDEX, col_base + idx).to(tl.float32))
    tl.store(stats + 2, split_max)
    tl.store(stats + 3, split_sum)


@triton.jit(do_not_specialize=["stride_stats", "n_splits", "stride_tokens", "stride_norm", "step"])
def _tp_markov_sample_reduce_kernel(
    stats_ptr,
    stride_stats,
    n_splits,
    w1_ptr,
    emb_ptr,
    tokens_ptr,
    stride_tokens,
    norm_ptr,
    stride_norm,
    vocab,
    step,
    RANK: tl.constexpr,
    BLOCK_SLOTS: tl.constexpr,
    BLOCK_R: tl.constexpr,
    WRITE_EMB: tl.constexpr,
):
    # Merges all `tp_size * splits` gathered 4-float summaries for one request into the global
    # Gumbel-max token (draft token `step`), global softmax normalizer `(row_max, row_sum)`, and
    # optionally the next step's `markov_w1[token]` row.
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
    vals = vals + tl.where(split_max == float("-inf"), 0.0, split_max - row_max)
    _, token = tl.reduce((vals, gidx), 0, argmax_combine)
    scale = tl.exp(tl.where(split_max == float("-inf"), float("-inf"), split_max - row_max))
    row_sum = tl.sum(split_sum * scale, 0)
    tl.store(tokens_ptr + req.to(tl.int64) * stride_tokens + step, token)
    norm = norm_ptr + req.to(tl.int64) * stride_norm + 2 * step
    tl.store(norm, row_max)
    tl.store(norm + 1, row_sum)
    if WRITE_EMB:
        valid = (token >= 0) & (token < vocab)
        offs_r = tl.arange(0, BLOCK_R)
        mask_r = offs_r < RANK
        w1_row = tl.load(
            w1_ptr + tl.where(valid, token.to(tl.int64), 0) * RANK + offs_r,
            mask=mask_r & valid,
            other=0.0,
        )
        tl.store(emb_ptr + req.to(tl.int64) * RANK + offs_r, w1_row, mask=mask_r)


@triton.jit(
    do_not_specialize=[
        "stride_out_slot",
        "stride_out_step",
        "col_base",
        "chunk",
        "num_steps",
        "stride_norm",
        "stride_tokens",
    ]
)
def _tp_markov_sample_normalize_kernel(
    out_ptr,
    stride_out_slot,
    stride_out_step,
    slots_ptr,
    n_cols,
    col_base,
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
    # Turns stored s = x / T of this rank's shard into softmax(s) = exp(s - row_max) / row_sum;
    # greedy rows write the one-hot of global `token` at `col_base + cols == token`.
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
            probs = tl.where((col_base + cols) == token, 1.0, 0.0)
        else:
            s = tl.load(out_row + cols, mask=mask, other=float("-inf"))
            probs = tl.exp(s - row_max) * inv_sum
        tl.store(out_row + cols, probs, mask=mask)


@triton.jit(
    do_not_specialize=[
        "stride_src_req",
        "stride_src_step",
        "stride_dst_slot",
        "stride_dst_step",
        "n_cols",
        "chunk",
        "num_steps",
    ]
)
def _scatter_probs_rows_kernel(
    src_ptr,
    stride_src_req,
    stride_src_step,
    dst_ptr,
    stride_dst_slot,
    stride_dst_step,
    slots_ptr,
    n_cols,
    chunk,
    num_steps,
    HAS_SLOTS: tl.constexpr,
    BLOCK_V: tl.constexpr,
):
    row = tl.program_id(0)
    split = tl.program_id(1)
    req = row // num_steps
    step = row % num_steps
    lo = split * chunk
    hi = tl.minimum(lo + chunk, n_cols)
    offs = tl.arange(0, BLOCK_V)
    src_row = src_ptr + req.to(tl.int64) * stride_src_req + step.to(tl.int64) * stride_src_step
    if HAS_SLOTS:
        slot = tl.load(slots_ptr + req).to(tl.int64)
    else:
        slot = req.to(tl.int64)
    dst_row = dst_ptr + slot * stride_dst_slot + step.to(tl.int64) * stride_dst_step
    for start in range(lo, hi, BLOCK_V):
        cols = start + offs
        mask = cols < hi
        vals = tl.load(src_row + cols, mask=mask)
        tl.store(dst_row + cols, vals, mask=mask)


def tp_markov_sampled_chain(
    local_block_logits: torch.Tensor,
    first_prev_tokens: torch.Tensor,
    markov_w1: torch.Tensor,
    markov_w2_shard: torch.Tensor,
    temperatures: torch.Tensor,
    seeds: torch.Tensor,
    offsets: torch.Tensor,
    probs_out: Optional[torch.Tensor],
    slots: Optional[torch.Tensor],
    *,
    tp_size: int,
    tp_rank: int,
    allgather_stats_fn: Optional[Callable[[torch.Tensor], torch.Tensor]] = None,
    allgather_probs_fn: Optional[Callable[[torch.Tensor], torch.Tensor]] = None,
    fused_reduce_step_fn: Optional[
        Callable[
            [
                torch.Tensor,
                torch.Tensor,
                torch.Tensor,
                torch.Tensor,
                torch.Tensor,
                int,
                int,
                bool,
            ],
            None,
        ]
    ] = None,
    greedy_threshold: float = GREEDY_TEMPERATURE_THRESHOLD,
    keep_sharded_probs: bool = False,
    dummy_slot_row: int = 0,
    pad_slots: Optional[torch.Tensor] = None,
    offset_base_delta: int = 0,
    offset_step_span: int = 0,
) -> torch.Tensor:
    """TP-sharded ancestral temperature-only DSpark vanilla-Markov block chain."""
    num_reqs, num_steps, shard_width = local_block_logits.shape
    vocab = shard_width * tp_size
    col_base = tp_rank * shard_width
    device = local_block_logits.device
    tokens = torch.empty((num_reqs, num_steps), dtype=torch.int32, device=device)
    if num_reqs == 0 or num_steps == 0:
        return tokens

    if markov_w1.shape[0] != vocab or markov_w2_shard.shape[0] != shard_width:
        raise ValueError(
            f"DSpark Markov head: w1 rows {markov_w1.shape[0]} / w2 shard rows "
            f"{markov_w2_shard.shape[0]} do not match vocab {vocab} / shard {shard_width}."
        )
    if markov_w1.shape[1] != markov_w2_shard.shape[1]:
        raise ValueError(
            f"DSpark Markov head: rank mismatch between w1 ({markov_w1.shape[1]}) and "
            f"w2 shard ({markov_w2_shard.shape[1]})."
        )
    assert vocab < _MAX_VOCAB and local_block_logits.stride(-1) == 1
    assert shard_width % 2 == 0 and col_base % 2 == 0
    assert markov_w1.is_contiguous()
    offsets_1d = offsets.ndim == 1
    if offsets_1d:
        assert offsets.shape[0] >= num_reqs and (num_reqs == 1 or offsets.stride(0) == 1)
    else:
        assert offsets.shape == (num_steps, num_reqs) and (num_reqs == 1 or offsets.stride(1) == 1)
    if tp_size > 1 and fused_reduce_step_fn is None:
        assert allgather_stats_fn is not None
    if probs_out is not None:
        assert probs_out.dtype == torch.float32
        min_probs_width = shard_width if keep_sharded_probs else vocab
        assert probs_out.stride(-1) == 1 and probs_out.shape[-1] >= min_probs_width
        assert probs_out.shape[1] >= num_steps
        if tp_size > 1 and not keep_sharded_probs:
            assert allgather_probs_fn is not None

    rank = markov_w1.shape[1]
    splits, chunk = tp_markov_splits(num_reqs, shard_width, tp_size)
    total_splits = tp_size * splits
    local_stats = torch.empty((num_reqs, 4 * splits), dtype=torch.float32, device=device)
    norm = torch.empty((num_reqs, 2 * num_steps), dtype=torch.float32, device=device)
    emb = torch.empty((num_reqs, rank), dtype=markov_w1.dtype, device=device)
    block_r = triton.next_power_of_2(rank)
    local_block_v = _SMALL_BLOCK_V if chunk <= _SMALL_BLOCK_V else _LOCAL_BLOCK_V
    local_num_warps = 4 if local_block_v == _SMALL_BLOCK_V else 8
    single_block = chunk <= local_block_v
    has_dummy_slot = dummy_slot_row > 0 and pad_slots is not None
    pad_slots_arg = pad_slots if has_dummy_slot else tokens

    store_scaled = probs_out is not None
    direct_probs = store_scaled and (tp_size == 1 or keep_sharded_probs)
    if direct_probs:
        stage_probs = probs_out
        stage_has_slots = slots is not None
        stage_slots_arg = slots if stage_has_slots else tokens
    elif store_scaled:
        stage_probs = torch.empty(
            (num_reqs, num_steps, shard_width), dtype=torch.float32, device=device
        )
        stage_has_slots = False
        stage_slots_arg = tokens
    else:
        stage_probs = None
        stage_has_slots = False
        stage_slots_arg = tokens

    _markov_reduce_embed_kernel[(num_reqs,)](
        first_prev_tokens,
        0,
        1,
        first_prev_tokens,
        markov_w1,
        emb,
        tokens,
        tokens.stride(0),
        vocab,
        0,
        RANK=rank,
        FROM_ANCHOR=True,
        BLOCK_SLOTS=1,
        BLOCK_R=block_r,
        num_warps=4,
    )

    block_slots = triton.next_power_of_2(total_splits)
    markov_splitk_cfg = markov_w2_splitk_config(num_reqs, emb, markov_w2_shard)
    if markov_splitk_cfg is not None:
        markov_pdl = get_env_enable_pdl()
        markov_w2_t = markov_w2_shard.detach().t()
        markov_bias = torch.empty((num_reqs, shard_width), dtype=torch.bfloat16, device=device)
        dev_idx = emb.device.index if emb.device.index is not None else torch.cuda.current_device()
        warm_key = (markov_splitk_cfg, markov_pdl, dev_idx)
        if warm_key not in _WARMED_MARKOV_KEYS:
            with _MARKOV_COMPILE_LOCK:
                if warm_key not in _WARMED_MARKOV_KEYS:
                    _, _, _, leading_dims = _splitk_chunked._to_cute_swap(
                        emb.detach(), markov_w2_t, markov_bias
                    )
                    _splitk_chunked._compiled(
                        markov_splitk_cfg, markov_pdl, leading_dims, dev_idx, emb.dtype
                    )
                    _WARMED_MARKOV_KEYS.add(warm_key)
    else:
        markov_pdl = False
        markov_w2_t = None
        markov_bias = None

    for step in range(num_steps):
        if markov_splitk_cfg is not None:
            bias = _splitk_chunked.run_chunked_splitk(
                emb.detach(), markov_w2_t, markov_bias, markov_pdl, markov_splitk_cfg
            )
        else:
            bias = F.linear(emb, markov_w2_shard)
        step_logits = local_block_logits[:, step]
        if store_scaled:
            step_out = stage_probs[:, step]
            stride_out_slot = step_out.stride(0)
        else:
            step_out = local_stats
            stride_out_slot = 0
        step_offsets = offsets if offsets_1d else offsets[step]
        step_offset_delta = offset_base_delta + step * offset_step_span if offsets_1d else 0
        _tp_markov_sample_local_kernel[(num_reqs, splits)](
            step_logits,
            step_logits.stride(0),
            bias,
            bias.stride(0),
            step_out,
            stride_out_slot,
            stage_slots_arg,
            pad_slots_arg,
            shard_width,
            col_base,
            chunk,
            temperatures,
            seeds,
            step_offsets,
            float(greedy_threshold),
            int(dummy_slot_row),
            int(step_offset_delta),
            local_stats,
            local_stats.stride(0),
            HAS_SLOTS=stage_has_slots,
            HAS_DUMMY_SLOT=has_dummy_slot,
            STORE_SCALED=store_scaled,
            SINGLE_BLOCK=single_block,
            BLOCK_V=local_block_v,
            num_warps=local_num_warps,
            maxnreg=80,
        )
        write_emb = step + 1 < num_steps
        if fused_reduce_step_fn is not None:
            fused_reduce_step_fn(local_stats, markov_w1, emb, tokens, norm, vocab, step, write_emb)
        else:
            all_stats = local_stats if tp_size == 1 else allgather_stats_fn(local_stats)
            if all_stats.stride(-1) != 1:
                all_stats = all_stats.contiguous()
            _tp_markov_sample_reduce_kernel[(num_reqs,)](
                all_stats,
                all_stats.stride(0),
                total_splits,
                markov_w1,
                emb,
                tokens,
                tokens.stride(0),
                norm,
                norm.stride(0),
                vocab,
                step,
                RANK=rank,
                BLOCK_SLOTS=block_slots,
                BLOCK_R=block_r,
                WRITE_EMB=write_emb,
                num_warps=4,
            )

    if store_scaled:
        _tp_markov_sample_normalize_kernel[(num_reqs * num_steps, splits)](
            stage_probs,
            stage_probs.stride(0),
            stage_probs.stride(1),
            stage_slots_arg,
            shard_width,
            col_base,
            chunk,
            num_steps,
            temperatures,
            float(greedy_threshold),
            norm,
            norm.stride(0),
            tokens,
            tokens.stride(0),
            HAS_SLOTS=stage_has_slots,
            BLOCK_V=local_block_v,
            num_warps=local_num_warps,
        )
        if not direct_probs:
            gathered = allgather_probs_fn(stage_probs.view(num_reqs * num_steps, shard_width))
            if gathered.stride(-1) != 1:
                gathered = gathered.contiguous()
            gathered_3d = gathered.reshape(num_reqs, num_steps, vocab)
            scatter_splits = max(
                1,
                min(
                    _cdiv(vocab, _LOCAL_BLOCK_V),
                    _cdiv(_TARGET_PROGRAMS, max(num_reqs * num_steps, 1)),
                ),
            )
            scatter_chunk = _cdiv(_cdiv(vocab, scatter_splits), _LOCAL_BLOCK_V) * _LOCAL_BLOCK_V
            scatter_splits = max(1, _cdiv(vocab, scatter_chunk))
            has_slots = slots is not None
            slots_arg = slots if has_slots else tokens
            _scatter_probs_rows_kernel[(num_reqs * num_steps, scatter_splits)](
                gathered_3d,
                gathered_3d.stride(0),
                gathered_3d.stride(1),
                probs_out,
                probs_out.stride(0),
                probs_out.stride(1),
                slots_arg,
                vocab,
                scatter_chunk,
                num_steps,
                HAS_SLOTS=has_slots,
                BLOCK_V=_LOCAL_BLOCK_V,
                num_warps=8,
            )

    return tokens
