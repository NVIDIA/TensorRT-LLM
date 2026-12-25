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
"""Write Ergo draft requests into BF16 HND pages without packing the layer views."""

from __future__ import annotations

from typing import TYPE_CHECKING

import torch
import triton
import triton.language as tl

from . import DEP16_MAX_BATCH
from .ergo_draft_book import _check

if TYPE_CHECKING:
    from tensorrt_llm._torch.models.modeling_dflash import DFlashForCausalLM
    from tensorrt_llm._torch.speculative.dflash_attention import DFlashTrtllmGenOps


@triton.jit
def _page_offset(page, pos, pages, HEADS: tl.constexpr):
    # A V2 layer view starts at its own K plane. Its element offsets can exceed 32 bits.
    return page.to(tl.int64) * (2 * HEADS * 32 * 128) + pos % 32 * 128, (page >= 0) & (page < pages)


@triton.jit
def _ctxkv_kernel(
    keys,
    values,
    rows,
    positions,
    table,
    counts,
    accepted,
    indptr,
    pools,
    key_stride,
    key_layer_stride,
    value_stride,
    value_layer_stride,
    row_stride,
    pos_stride,
    accept_stride,
    key_head_stride,
    value_head_stride,
    width,
    pages,
    request_count,
    HEADS: tl.constexpr,
    CONTEXT: tl.constexpr,
):
    token = tl.program_id(0).to(tl.int64)
    layer = tl.program_id(1)
    # Context has one table row per request. Block append gives one index per token.
    request = token // 9 if CONTEXT else token
    row = tl.load(rows + request * row_stride).to(tl.int64)
    pos = tl.load(positions + token * pos_stride).to(tl.int64)
    _check((row >= 0) & (row < request_count))
    if CONTEXT:
        capacity = tl.load(counts + row) * 32
        pos = tl.maximum(tl.minimum(pos, capacity - 1), 0)
        start = row * width
        _check((pos >= 0) & (pos // 32 < width))
    else:
        start = tl.load(indptr + row).to(tl.int64)
        end = tl.load(indptr + row + 1).to(tl.int64)
        _check((start >= 0) & (end <= width) & (pos >= 0) & (start + pos // 32 < end))
    page = tl.load(table + start + pos // 32)
    lanes = tl.arange(0, HEADS * 128)
    head = lanes // 128
    col = lanes % 128
    key = tl.load(
        keys + token * key_stride + layer * key_layer_stride + head * key_head_stride + col
    )
    value = tl.load(
        values + token * value_stride + layer * value_layer_stride + head * value_head_stride + col
    )
    if CONTEXT:
        # A multiply preserves signed zero and non-finite values like the original mask.
        keep = (token % 9 < tl.load(accepted + request * accept_stride)).to(tl.float32)
        key = (key.to(tl.float32) * keep).to(tl.bfloat16)
        value = (value.to(tl.float32) * keep).to(tl.bfloat16)
    dst = head * 32 * 128 + col
    for i in tl.static_range(len(pools)):
        if layer == i:
            offset, valid = _page_offset(page, pos, pages[i], HEADS)
            _check(valid)
            tl.store(pools[i] + offset + dst, key)
            tl.store(pools[i] + offset + HEADS * 32 * 128 + dst, value)


def _pool_supported(pool: torch.Tensor, device: torch.device, heads: int) -> bool:
    return (
        pool.device == device
        and pool.dtype == torch.bfloat16
        and pool.shape[1:] == (2, heads, 32, 128)
        and pool.size(0) > 0
        and pool.is_contiguous()
    )


def store(
    draft_model: DFlashForCausalLM,
    projected: torch.Tensor,
    positions: torch.Tensor,
    accepted: torch.Tensor,
    rows: torch.Tensor,
    cols: torch.Tensor | None,
    table: torch.Tensor,
    pools: list[torch.Tensor] | tuple[torch.Tensor, ...],
    tokens_per_request: int,
    *,
    capacity_counts: torch.Tensor | None = None,
    max_col: int | None = None,
    context_kv: tuple[torch.Tensor, torch.Tensor] | None = None,
) -> bool:
    """Mask each request's nine context rows and store all five layers in the HND pools.

    ``context_kv`` is ``draft_model.precompute_context_kv(projected, positions)`` made earlier.
    """
    dev = projected.device
    if not isinstance(pools, (tuple, list)) or len(pools) != 5 or pools[0].ndim != 5:
        return False
    heads = pools[0].shape[2]
    batch = rows.numel()
    if (
        tokens_per_request != 9
        or batch == 0
        or heads not in (1, 8)
        or projected.shape[0] != batch * 9
        or not projected.is_cuda
        or cols is not None
        or capacity_counts is None
        or max_col is not None
        or not all(_pool_supported(p, dev, heads) for p in pools)
        or positions.shape != (9 * batch,)
        or positions.dtype != torch.int64
        or rows.shape != (batch,)
        or rows.dtype != torch.int64
        or accepted.shape != (batch,)
        or accepted.dtype not in (torch.int32, torch.int64)
        or table.ndim != 2
        or batch > table.shape[0]
        or not table.shape[1]
        or table.dtype != torch.int32
        or not table.is_contiguous()
        or capacity_counts.shape != (table.shape[0],)
        or capacity_counts.dtype != torch.int64
        or not capacity_counts.is_contiguous()
        or any(t.device != dev for t in (rows, positions, table, capacity_counts, accepted))
    ):
        return False
    if context_kv is None:
        context_kv = draft_model.precompute_context_kv(projected, positions)
    keys, values = context_kv
    if values is None or any(
        t.shape != (batch * 9, 5, heads, 128)
        or t.stride(-1) != 1
        or t.dtype != torch.bfloat16
        or t.device != dev
        for t in (keys, values)
    ):
        return False
    _ctxkv_kernel[(batch * 9, 5)](
        keys,
        values,
        rows,
        positions,
        table,
        capacity_counts,
        accepted,
        None,
        tuple(pools),
        keys.stride(0),
        keys.stride(1),
        values.stride(0),
        values.stride(1),
        rows.stride(0),
        positions.stride(0),
        accepted.stride(0),
        keys.stride(2),
        values.stride(2),
        table.shape[1],
        tuple(pool.size(0) for pool in pools),
        table.shape[0],
        HEADS=heads,
        CONTEXT=True,
        num_warps=1 if heads == 1 else 4,
    )
    return True


def block_store(
    keys: torch.Tensor,
    values: torch.Tensor,
    rows: torch.Tensor,
    positions: torch.Tensor,
    indices: torch.Tensor,
    indptr: torch.Tensor,
    cache: torch.Tensor,
    page_size: int,
) -> bool:
    """Append each request's block directly from its strided K and V views."""
    dev = keys.device
    if keys.ndim != 3 or not keys.shape[0] or keys.shape[0] % 8:
        return False
    tokens, heads, _ = keys.shape
    if (
        page_size != 32
        or not keys.is_cuda
        or heads not in (1, 8)
        or not _pool_supported(cache, dev, heads)
        or any(
            t.shape != (tokens, heads, 128)
            or t.stride(-1) != 1
            or t.dtype != torch.bfloat16
            or t.device != dev
            for t in (keys, values)
        )
        or rows.shape != (tokens,)
        or positions.shape != (tokens,)
        or indptr.shape != (tokens // 8 + 1,)
        or not indptr.is_contiguous()
        or indices.ndim != 1
        or not indices.numel()
        or not indices.is_contiguous()
        or any(
            t.device != dev or t.dtype != torch.int32 for t in (rows, positions, indices, indptr)
        )
    ):
        return False
    _ctxkv_kernel[(tokens, 1)](
        keys,
        values,
        rows,
        positions,
        indices,
        None,
        None,
        indptr,
        (cache,),
        keys.stride(0),
        0,
        values.stride(0),
        0,
        rows.stride(0),
        positions.stride(0),
        0,
        keys.stride(1),
        values.stride(1),
        indices.numel(),
        (cache.size(0),),
        tokens // 8,
        HEADS=heads,
        CONTEXT=False,
        num_warps=1 if heads == 1 else 4,
    )
    return True


def decode_table(
    ops: DFlashTrtllmGenOps,
    query: torch.Tensor,
    pools: list[torch.Tensor] | tuple[torch.Tensor, ...],
    table: torch.Tensor,
    lengths: torch.Tensor,
) -> torch.Tensor:
    """Expand this step's shared table once when all five native GQA layers use one layout."""
    from tensorrt_llm._torch.attention.backends.fmha.trtllm_gen_prepared_decode import (
        _expand_shared_gqa_block_table,
        _gqa_pool_layout,
        trtllm_gen_batch_decode_with_kv_cache,
    )
    from tensorrt_llm._torch.attention.backends.fmha.utils import pdl_wait_barrier

    batch = lengths.numel()
    if batch == 1 and query.shape == (8, 4, 128):
        heads = 1
    elif 1 <= batch <= DEP16_MAX_BATCH and query.shape == (8 * batch, 64, 128):
        heads = 8
    else:
        return table
    if (
        ops.batch_decode_with_kv_cache is not trtllm_gen_batch_decode_with_kv_cache
        or query.dtype != torch.bfloat16
        or not isinstance(pools, (list, tuple))
        or len(pools) != 5
        or table.ndim != 2
        or table.shape[0] != batch
        or not table.shape[1]
        or lengths.shape != (batch,)
        or any(
            t.device != query.device or t.dtype != torch.int32 or not t.is_contiguous()
            for t in (table, lengths)
        )
    ):
        return table
    # Pool views may have different page counts and base pointers. The subpage strides must match.
    layout = None
    for pool in pools:
        if pool.shape[1:] != (2, heads, 32, 128) or not pool.is_contiguous():
            return table
        try:
            current = _gqa_pool_layout(query, pool)[1:]
        except ValueError:
            return table
        if layout is not None and current != layout:
            return table
        layout = current
    assert layout is not None
    expanded = _expand_shared_gqa_block_table(table, layout[-2], layout[-1])
    pdl_wait_barrier(expanded)
    return expanded
