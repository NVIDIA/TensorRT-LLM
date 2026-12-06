# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The union of a sequence's MTP rows' DSA selections, for the union sparse MLA kernel
(``kernels/sparse_mla_union_h64``).

For sequence s with ``rows`` query rows (MTP verify rows t = 0..rows-1) and KV length n (this step's rows
included), row t owns the first clamp(n - rows + t + 1, 0, 2048) entries of its top-k row (the native
positional prefix); its non-negative positions below n are its selection. The union lists every
position some row selected, once, in increasing position order, as the layer-independent base pool row

    block_table[req, p // tokens_per_block] * page_stride + p % tokens_per_block

(a layer adds its own offset), with a byte whose bit t says "row t selected p". Entries past the count are -1 / 0.

``union_build_torch`` is the fixed-shape PyTorch form (sort, first-occurrence scan, scatter; CUDA-graph capturable): the
reference and the first serving form.
"""

from __future__ import annotations

import torch

TOP_K = 2048


def union_capacity(rows: int) -> int:
    return rows * TOP_K


def union_build_torch(
    topk: torch.Tensor,
    kv_lens: torch.Tensor,
    block_table: torch.Tensor,
    req_rows: torch.Tensor,
    *,
    rows: int,
    tokens_per_block: int,
    page_stride: int,
    out_rows: torch.Tensor | None = None,
    out_mask: torch.Tensor | None = None,
    out_count: torch.Tensor | None = None,
):
    """``topk`` [S x rows, 2048] int32 request-local positions, ``kv_lens`` [S] int32,
    ``block_table`` [*, blocks] int32, ``req_rows`` [S] int64/int32 (each sequence's block-table row).
    Returns (union rows [S, rows x 2048] int32, masks [S, rows x 2048] uint8, counts [S] int32), written into
    the ``out_*`` tensors when given."""
    total = topk.shape[0]
    seqs = total // rows
    cap = union_capacity(rows)
    dev = topk.device
    sel = topk.view(seqs, rows, TOP_K)
    n = kv_lens[:seqs].to(torch.int64)
    r = torch.arange(rows, device=dev, dtype=torch.int64)
    j = torch.arange(TOP_K, device=dev, dtype=torch.int64)
    valid = (n[:, None] - rows + r[None, :] + 1).clamp(0, TOP_K)
    pos = sel.to(torch.int64)
    keep = (j[None, None, :] < valid[:, :, None]) & (pos >= 0) & (pos < n[:, None, None])
    big = torch.iinfo(torch.int64).max
    key = torch.where(keep, pos, torch.full_like(pos, big)).view(seqs, cap)
    bits = torch.where(keep, (1 << r)[None, :, None].expand_as(pos), torch.zeros_like(pos)).view(
        seqs, cap
    )
    skey, order = torch.sort(key, dim=1)
    sbits = torch.gather(bits, 1, order)
    live = skey != big
    first = live.clone()
    first[:, 1:] &= skey[:, 1:] != skey[:, :-1]
    uidx = torch.cumsum(first.to(torch.int64), dim=1) - 1
    count = first.sum(dim=1)
    # Every (position, row) pair occurs once, so the sum of a position's row bits is their OR.
    trash = torch.full_like(uidx, cap)
    slot = torch.where(live, uidx.clamp(min=0), trash)
    masks = torch.zeros(seqs, cap + 1, dtype=torch.int64, device=dev)
    masks.scatter_add_(1, slot, sbits)
    fslot = torch.where(first, uidx.clamp(min=0), trash)
    upos = torch.full((seqs, cap + 1), -1, dtype=torch.int64, device=dev)
    upos.scatter_(1, fslot, skey)
    upos = upos[:, :cap]
    page = (upos // tokens_per_block).clamp(min=0)
    req = req_rows[:seqs].to(torch.int64)
    blk = torch.gather(
        block_table[req].to(torch.int64), 1, page.clamp(max=block_table.shape[1] - 1)
    )
    base = blk * page_stride + upos % tokens_per_block
    base = torch.where(upos >= 0, base, torch.full_like(base, -1))
    rows_out = base.to(torch.int32)
    mask_out = masks[:, :cap].to(torch.uint8)
    count_out = count.to(torch.int32)
    if out_rows is not None:
        out_rows[:seqs].copy_(rows_out)
        out_mask[:seqs].copy_(mask_out)
        out_count[:seqs].copy_(count_out)
        return out_rows, out_mask, out_count
    return rows_out, mask_out, count_out
