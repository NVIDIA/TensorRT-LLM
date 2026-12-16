# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""DSA top-k rows in ascending key order, remapped to MLA KV-pool rows, by sorting the row (Triton).

The same contract and integers as ``dsa_topk_order_remap_into`` with a block table and ``req_id = None``: row ``r``
holds up to ``K`` distinct request-local key positions (``>= 0``) and unused slots (``< 0``) in any order; it is
rewritten in place as the positions in ascending order, then ``-1`` for every unused slot, each position ``tok`` mapped
to ``block_table[r // rows_per_req, tok >> shift] * stride_factor + layer_id * block_size + (tok & (block_size - 1))``
(``-1`` when the page is past the table row or the table entry is negative).
"""

import torch
import triton
import triton.language as tl


@triton.jit
def _dsa_topk_sorted_remap_kernel(
    idx_ptr,
    row_stride,
    table_ptr,
    table_stride,
    table_w,
    stride_factor,
    layer_term,
    rows_per_req,
    SHIFT: tl.constexpr,
    MASK: tl.constexpr,
    K: tl.constexpr,
    PDL: tl.constexpr,
):
    row = tl.program_id(0).to(tl.int64)
    if PDL:
        tl.extra.cuda.gdc_wait()
        # the dependent (sparse MLA) reads the rows only after its own grid-dependency wait
        tl.extra.cuda.gdc_launch_dependents()
    kk = tl.arange(0, K)
    v = tl.load(idx_ptr + row * row_stride + kk)
    v = tl.where(v < 0, 2147483647, v)
    v = tl.sort(v)
    ok = v != 2147483647
    page = v >> SHIFT
    req = row // rows_per_req
    inb = ok & (page < table_w)
    base = tl.load(table_ptr + req * table_stride + tl.where(inb, page, 0), mask=inb, other=-1)
    res = tl.where(inb & (base >= 0), base * stride_factor + layer_term + (v & MASK), -1)
    tl.store(idx_ptr + row * row_stride + kk, res)


def dsa_topk_sorted_remap_(
    indices: torch.Tensor,
    block_table: torch.Tensor,
    block_size: int,
    stride_factor: int,
    layer_id: int,
    rows_per_req: int = 1,
    use_pdl: bool = True,
) -> torch.Tensor:
    """In place on ``indices`` (int32 ``[rows, K]``, K a power of two, unit inner stride); returns ``indices``."""
    rows, k = indices.shape
    if rows == 0:
        return indices
    assert indices.dtype == torch.int32 and indices.stride(1) == 1 and k & (k - 1) == 0, (
        "int32 rows, K power of two"
    )
    assert block_size > 0 and block_size & (block_size - 1) == 0, "power-of-two pages"
    assert block_table.dtype == torch.int32 and block_table.stride(1) == 1
    _dsa_topk_sorted_remap_kernel[(rows,)](
        indices,
        indices.stride(0),
        block_table,
        block_table.stride(0),
        block_table.shape[1],
        int(stride_factor),
        int(layer_id) * int(block_size),
        max(1, int(rows_per_req)),
        SHIFT=block_size.bit_length() - 1,
        MASK=block_size - 1,
        K=k,
        PDL=use_pdl,
        num_warps=8,
        launch_pdl=use_pdl,
    )
    return indices


__all__ = ["dsa_topk_sorted_remap_"]
