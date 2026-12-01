# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Triton kernels of the Helix sparse MLA prefill (``ops/attention/helix_prefill.py``).

FlashMLA's sparse prefill takes one BF16 KV tensor and the rows of it each query attends. The Helix
prefill builds that tensor per batch, request after request (request ``i`` at ``kv_indptr[i]``):

* :func:`rebase_topk_to_compact_kv` turns the indexer's request-local Top-K positions into rows of
  it;
* :func:`copy_head_rows` copies strided ``[n, heads, D]`` views with 16-byte vector accesses.
"""

from __future__ import annotations

import torch
import triton
import triton.language as tl


@triton.jit
def _rebase_topk_kernel(
    topk_ptr,  # int32 [n, K] request-local positions, < 0 = none
    req_idx_ptr,  # int32 [n] request of each row
    kv_indptr_ptr,  # int64 [num_requests + 1]
    out_ptr,  # int32 [n, K] rows of the compact KV buffer (minus row_lo), -1 = none
    row_lo,
    topk_stride,
    K: tl.constexpr,
    BLOCK_K: tl.constexpr,
):
    t = tl.program_id(0)
    k = tl.program_id(1) * BLOCK_K + tl.arange(0, BLOCK_K)
    km = k < K
    req = tl.load(req_idx_ptr + t)
    start = tl.load(kv_indptr_ptr + req)
    length = tl.load(kv_indptr_ptr + req + 1) - start
    v = tl.load(topk_ptr + t.to(tl.int64) * topk_stride + k, mask=km, other=-1).to(tl.int64)
    ok = (v >= 0) & (v < length)
    out = tl.where(ok, v + start - row_lo, -1)
    tl.store(out_ptr + t.to(tl.int64) * K + k, out.to(tl.int32), mask=km)


def rebase_topk_to_compact_kv(
    topk_local: torch.Tensor,
    req_idx: torch.Tensor,
    kv_indptr: torch.Tensor,
    row_lo: int = 0,
) -> torch.Tensor:
    """Request-local Top-K ``[n, K]`` -> rows of the compact KV that starts at compact row ``row_lo``,
    ``[n, 1, K]`` int32 (-1 = none). Row ``t`` belongs to request ``req_idx[t]``, whose rows are
    ``kv_indptr[req] .. kv_indptr[req + 1]``; positions outside the request become -1."""
    n, k = topk_local.shape
    out = torch.empty(n, 1, k, dtype=torch.int32, device=topk_local.device)
    if n == 0:
        return out
    block_k = 512
    _rebase_topk_kernel[(n, triton.cdiv(k, block_k))](
        topk_local,
        req_idx,
        kv_indptr,
        out,
        row_lo,
        topk_local.stride(0),
        K=k,
        BLOCK_K=block_k,
    )
    return out


@triton.jit
def _copy_head_rows_kernel(
    src_ptr,  # bf16 [n, heads, *] (row = one token's head)
    dst_ptr,  # bf16 [n, *, *]
    num_rows,  # n * heads
    heads,
    src_tok_stride,
    src_head_stride,
    dst_tok_stride,
    dst_head_stride,
    D: tl.constexpr,
    BLOCK_R: tl.constexpr,
):
    r = tl.program_id(0) * BLOCK_R + tl.arange(0, BLOCK_R)
    m = r < num_rows
    t = (r // heads).to(tl.int64)
    h = (r % heads).to(tl.int64)
    d = tl.arange(0, D)
    x = tl.load(
        src_ptr + (t * src_tok_stride + h * src_head_stride)[:, None] + d[None, :], mask=m[:, None]
    )
    tl.store(
        dst_ptr + (t * dst_tok_stride + h * dst_head_stride)[:, None] + d[None, :],
        x,
        mask=m[:, None],
    )


def copy_head_rows(src: torch.Tensor, dst: torch.Tensor) -> None:
    """``dst.copy_(src)`` for ``[n, heads, D]`` views whose last dim is contiguous (strided token / head
    dims): one 16-byte-vectorized pass instead of the generic strided copy."""
    n, heads, d = src.shape
    if d & (d - 1) or src.stride(-1) != 1 or dst.stride(-1) != 1:
        dst.copy_(src)
        return
    rows = n * heads
    if rows == 0:
        return
    block_r = 64
    _copy_head_rows_kernel[(triton.cdiv(rows, block_r),)](
        src,
        dst,
        rows,
        heads,
        src.stride(0),
        src.stride(1),
        dst.stride(0),
        dst.stride(1),
        D=d,
        BLOCK_R=block_r,
    )
