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
"""Append compact HND pages and read them with TRTLLM-Gen paged FMHA."""

import torch
import triton
import triton.language as tl

from ....fp8_k_nvfp4_v import split_kv_pages
from ....kernels.nvfp4_quant import _e2m1x2


@triton.jit
def _append(
    q,
    query,
    k,
    v,
    key,
    value,
    scales,
    table,
    rows,
    positions,
    q_stride,
    query_stride,
    k_stride,
    v_stride,
    page_stride,
    table_stride,
    KV_HEADS: tl.constexpr,
    D: tl.constexpr,
    PAGE: tl.constexpr,
):
    token = tl.program_id(0).to(tl.int64)
    head = tl.program_id(1)
    col = tl.arange(0, D)
    # Use the same saturating E4M3 conversion for Q and K, including outliers.
    if head >= KV_HEADS:
        offset = (head - KV_HEADS) * D + col
        queries = tl.load(q + token * q_stride + offset)
        tl.store(query + token * query_stride + offset, queries.to(tl.float32))
        return
    row = tl.load(rows + token)
    pos = tl.load(positions + token)
    if (row < 0) | (pos < 0):
        return
    page = tl.load(table + row.to(tl.int64) * table_stride + pos // PAGE)
    if page < 0:
        return
    base = page.to(tl.int64) * page_stride
    t = pos % PAGE
    lane = head * PAGE + t
    keys = tl.load(k + token * k_stride + head * D + col)
    tl.store(key + base + lane * D + col, keys.to(tl.float32))

    vals = tl.load(v + token * v_stride + head * D + col).to(tl.float32)
    groups: tl.constexpr = D // 16
    blocks = tl.reshape(vals, (groups, 16))
    amax = tl.max(tl.abs(blocks), axis=1)
    sf = tl.minimum(amax / 6.0, 448.0).to(tl.float8e4nv)
    rounded = sf.to(tl.float32)
    inv = tl.where(rounded > 0, 1.0 / rounded, 0.0)
    lo, hi = tl.split(tl.reshape(blocks * inv[:, None], (D // 2, 2)))
    tl.store(value + base + lane * (D // 2) + tl.arange(0, D // 2), _e2m1x2(lo, hi).to(tl.uint8))

    # The four tokens in a scale tile occupy the innermost dimension.
    g = tl.arange(0, groups)
    offset = (head * PAGE + t // 4 * 4) * groups + g * 4 + t % 4
    tl.store(scales + base + offset, sf)


def append_and_attend(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    cache: torch.Tensor,
    table: torch.Tensor,
    rows: torch.Tensor,
    positions: torch.Tensor,
    seq_lens: torch.Tensor,
    qo_indptr: torch.Tensor,
    kv_indptr: torch.Tensor,
    max_q_len: int,
    out: torch.Tensor,
    qk_scale: float,
    workspace: torch.Tensor,
) -> None:
    """Append K/V and run paged attention with unit global scales.

    Q/K/V are [tokens, heads, dim] with query or KV head counts. Inputs are
    BF16 or FP8 and output is BF16 with the Q shape. The E4M3 cache has
    shape [pages, 1, KV heads, 32, packed width]. The int32 table maps
    [batch, logical page] to physical pages. Rows and positions are int32
    per token. seq_lens gives KV lengths per sequence. The two int32
    prefix sums have batch + 1 entries. Decode needs 16-byte aligned uint8 scratch.
    """
    tokens, query_heads, dim = q.shape
    key, value, scales = split_kv_pages(cache, dim)
    _, heads, page, _ = key.shape
    if (
        k.shape != (tokens, heads, dim)
        or v.shape != k.shape
        or any(x.stride(-1) != 1 or x.stride(-2) != dim for x in (q, k, v))
        or rows.numel() != tokens
        or positions.numel() != tokens
        or not rows.is_contiguous()
        or not positions.is_contiguous()
        or not table.is_contiguous()
        or not cache.is_contiguous()
        or out.dtype != torch.bfloat16
    ):
        raise ValueError("Invalid fp8_k_nvfp4_v input geometry or non-BF16 output")
    if not tokens:
        return
    with torch.cuda.device(q.device):
        query = torch.empty(q.shape, dtype=torch.float8_e4m3fn, device=q.device)
        _append[(tokens, heads + query_heads)](
            q,
            query,
            k,
            v,
            key,
            value,
            scales,
            table,
            rows,
            positions,
            q.stride(0),
            query.stride(0),
            k.stride(0),
            v.stride(0),
            key.stride(0),
            table.stride(0),
            KV_HEADS=heads,
            D=dim,
            PAGE=page,
            num_warps=1,
        )
        torch.ops.trtllm.fmha_paged_fp8_k_nvfp4_v(
            query,
            cache[:, 0],
            table,
            seq_lens,
            qo_indptr,
            kv_indptr,
            out,
            max_q_len,
            qk_scale,
            workspace,
        )
