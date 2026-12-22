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
"""Write one Ergo draft request into BF16 HND pages without packing the layer views."""

from __future__ import annotations

import torch
import triton
import triton.language as tl

from .ergo_draft_book import _check


@triton.jit
def _page_offset(page, pos, pages):
    # A V2 layer view starts at its own K plane. Its element offsets can exceed 32 bits.
    return page.to(tl.int64) * (2 * 32 * 128) + pos % 32 * 128, (page >= 0) & (page < pages)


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
    width,
    pages,
    request_count,
    CONTEXT: tl.constexpr,
):
    token = tl.program_id(0)
    layer = tl.program_id(1)
    row = tl.load(rows + token * row_stride).to(tl.int64)
    pos = tl.load(positions + token * pos_stride).to(tl.int64)
    _check((row >= 0) & (row < request_count))
    if CONTEXT:
        capacity = tl.load(counts + row) * 32
        pos = tl.maximum(tl.minimum(pos, capacity - 1), 0)
        start = row * width
    else:
        start = tl.load(indptr + row).to(tl.int64)
        _check(start == 0)
    _check((pos >= 0) & (pos // 32 < width))
    page = tl.load(table + start + pos // 32)
    lanes = tl.arange(0, 128)
    key = tl.load(keys + token * key_stride + layer * key_layer_stride + lanes)
    value = tl.load(values + token * value_stride + layer * value_layer_stride + lanes)
    if CONTEXT:
        # Preserve the signed zero and non-finite behavior of the in-place mask.
        keep = (token < tl.load(accepted)).to(tl.float32)
        key = (key.to(tl.float32) * keep).to(tl.bfloat16)
        value = (value.to(tl.float32) * keep).to(tl.bfloat16)
    for i in tl.static_range(len(pools)):
        if layer == i:
            offset, valid = _page_offset(page, pos, pages[i])
            _check(valid)
            tl.store(pools[i] + offset + lanes, key)
            tl.store(pools[i] + offset + 32 * 128 + lanes, value)


def _pool_supported(pool: torch.Tensor, device: torch.device) -> bool:
    return (
        pool.device == device
        and pool.dtype == torch.bfloat16
        and pool.shape[1:] == (2, 1, 32, 128)
        and pool.size(0) > 0
        and pool.is_contiguous()
    )


def store(
    draft_model,
    projected,
    positions,
    accepted,
    rows,
    cols,
    table,
    pools,
    tokens_per_request,
    *,
    capacity_counts=None,
    max_col=None,
) -> bool:
    """Apply the accepted-row mask and store five layers from a single nine-row projection."""
    dev = projected.device
    if (
        tokens_per_request != 9
        or projected.shape[0] != 9
        or not projected.is_cuda
        or cols is not None
        or capacity_counts is None
        or max_col is not None
        or not isinstance(pools, (tuple, list))
        or len(pools) != 5
        or not all(_pool_supported(p, dev) for p in pools)
        or positions.shape != (9,)
        or positions.dtype != torch.int64
        or rows.shape != (1,)
        or rows.dtype != torch.int64
        or accepted.shape != (1,)
        or accepted.dtype not in (torch.int32, torch.int64)
        or table.ndim != 2
        or not table.shape[1]
        or table.dtype != torch.int32
        or not table.is_contiguous()
        or capacity_counts.shape != (table.shape[0],)
        or capacity_counts.dtype != torch.int64
        or not capacity_counts.is_contiguous()
        or any(t.device != dev for t in (rows, positions, table, capacity_counts, accepted))
    ):
        return False
    keys, values = draft_model.precompute_context_kv(projected, positions)
    if values is None or any(
        t.shape != (9, 5, 1, 128)
        or t.stride(-1) != 1
        or t.dtype != torch.bfloat16
        or t.device != dev
        for t in (keys, values)
    ):
        return False
    _ctxkv_kernel[(9, 5)](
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
        0,
        positions.stride(0),
        table.shape[1],
        tuple(pool.size(0) for pool in pools),
        table.shape[0],
        CONTEXT=True,
        num_warps=1,
    )
    return True


def block_store(keys, values, rows, positions, indices, indptr, cache, page_size: int) -> bool:
    """Append an eight-token block directly from its strided K and V views."""
    dev = keys.device
    if (
        page_size != 32
        or not keys.is_cuda
        or not _pool_supported(cache, dev)
        or any(
            t.shape != (8, 1, 128)
            or t.stride(-1) != 1
            or t.dtype != torch.bfloat16
            or t.device != dev
            for t in (keys, values)
        )
        or rows.shape != (8,)
        or positions.shape != (8,)
        or indptr.shape != (2,)
        or not indptr.is_contiguous()
        or indices.ndim != 1
        or not indices.numel()
        or not indices.is_contiguous()
        or any(
            t.device != dev or t.dtype != torch.int32 for t in (rows, positions, indices, indptr)
        )
    ):
        return False
    _ctxkv_kernel[(8, 1)](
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
        indices.numel(),
        (cache.size(0),),
        1,
        CONTEXT=False,
        num_warps=1,
    )
    return True
