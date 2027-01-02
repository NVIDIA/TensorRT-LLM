# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Plan each CTA pair's scan once per step, shared across selecting layers."""

import torch
import triton
import triton.language as tl

# Each record holds row0, off0, p0, p1, 32 lengths, two arrays of first-item
# page IDs and the exact live key count. Pad records to 16-byte alignment.
PLAN_LENS = 4
PLAN_BLOCKS = 64
PLAN_BLOCK_IDS = PLAN_LENS + 32
PLAN_LIVE_KEYS = PLAN_BLOCK_IDS + 2 * PLAN_BLOCKS
PLAN_WORDS = PLAN_LIVE_KEYS + 4
_PLAN_WORDS = tl.constexpr(PLAN_WORDS)
_PLAN_LIVE_KEYS = tl.constexpr(PLAN_LIVE_KEYS)
_PLAN_BLOCK_IDS = tl.constexpr(PLAN_BLOCK_IDS)
_PLAN_BLOCKS = tl.constexpr(PLAN_BLOCKS)
# Keys per index tile (a pair step scores two).
_SCAN_TILE = tl.constexpr(128)


@triton.jit
def _scan_plan_kernel(
    lens_ptr,
    plan_ptr,
    bt_ptr,
    bt_stride,
    batch,
    clusters,
    scan_qn: tl.constexpr,
    rows_per_scan_request: tl.constexpr,
    page: tl.constexpr,
    topk: tl.constexpr,
    BLOCK: tl.constexpr,
):
    c = tl.program_id(0)
    s = tl.arange(0, BLOCK)
    valid = s < batch
    # A scan row scans the keys of its last (longest) query row.
    lens = tl.load(lens_ptr + s * scan_qn + scan_qn - 1, mask=valid, other=0)
    live_keys = tl.sum(lens, axis=0)
    n = (((lens + _SCAN_TILE - 1) // _SCAN_TILE + 1) // 2).to(tl.int32)
    n = tl.where(valid & (lens > topk), n, 0)
    incl = tl.cumsum(n, axis=0)
    total = tl.sum(n, axis=0)
    p0 = (c * total) // clusters
    p1 = ((c + 1) * total) // clusters
    start = incl - n
    hit = valid & (n > 0) & (start <= p0) & (p0 < incl)
    row0 = tl.min(tl.where(hit, s, batch), axis=0)
    off0 = tl.sum(tl.where(s == row0, p0 - start, 0), axis=0)
    base = plan_ptr + c * _PLAN_WORDS
    tl.store(base + 0, row0)
    tl.store(base + 1, off0)
    tl.store(base + 2, p0)
    tl.store(base + 3, p1)
    tl.store(base + _PLAN_LIVE_KEYS, live_keys)
    j = tl.arange(0, 32)
    x = tl.minimum(row0 + j, batch - 1)
    tl.store(base + 4 + j, tl.load(lens_ptr + x * scan_qn + scan_qn - 1))
    # The first item (row row0 from step off0): entry i of CTA k is page
    # (2 (off0 + i // ppt) + k) ppt + i % ppt of the row, clamped to its pages.
    r = tl.minimum(row0, batch - 1)
    length = tl.load(lens_ptr + r * scan_qn + scan_qn - 1)
    n_pages = (length + page - 1) // page
    ppt: tl.constexpr = 128 // page
    i = tl.arange(0, _PLAN_BLOCKS)
    req = r // rows_per_scan_request
    for k in tl.static_range(2):
        pg = (2 * (off0 + i // ppt) + k) * ppt + i % ppt
        pg = tl.maximum(tl.minimum(pg, n_pages - 1), 0)
        blk = tl.load(
            bt_ptr + req * bt_stride + pg,
            mask=tl.broadcast_to(row0, (_PLAN_BLOCKS,)) < batch,
            other=0,
        )
        tl.store(base + _PLAN_BLOCK_IDS + k * _PLAN_BLOCKS + i, blk)


def scan_plan(
    ctx_lens: torch.Tensor,
    scan_qn: int,
    clusters: int,
    idx_block_table: torch.Tensor,
    rows_per_request: int,
    page: int,
    topk: int = 2048,
) -> torch.Tensor:
    """Return an int32 plan of shape ``[clusters, PLAN_WORDS]`` without host synchronization.

    Each scan row covers ``scan_qn`` consecutive queries in the int32 ``ctx_lens`` vector.
    Only scan rows longer than topk contribute steps to the partition.
    Each CTA pair gets its first row and step, its range of pair steps, 32 scan lengths
    padded with the last length, and first-item block IDs from ``idx_block_table`` with
    ``page`` keys per block. The sum of scan lengths counts live keys once per request
    when ``scan_qn == rows_per_request``.
    """
    if (
        ctx_lens.ndim != 1
        or ctx_lens.dtype != torch.int32
        or ctx_lens.stride(0) != 1
        or not 1 <= scan_qn <= 32
        or clusters <= 0
        or rows_per_request <= 0
        or rows_per_request % scan_qn
        or not ctx_lens.numel()
        or ctx_lens.numel() % rows_per_request
    ):
        raise ValueError("Expected complete query groups and unit-stride INT32 lengths")
    if (
        idx_block_table.ndim != 2
        or idx_block_table.dtype != torch.int32
        or idx_block_table.device != ctx_lens.device
        or idx_block_table.stride(1) != 1
        or idx_block_table.shape[0] * rows_per_request < ctx_lens.numel()
        or not idx_block_table.shape[1]
        or page not in (32, 64, 128)
    ):
        raise ValueError("Expected a page table covering every request")
    batch = ctx_lens.shape[0] // scan_qn
    plan = torch.empty(clusters, PLAN_WORDS, dtype=torch.int32, device=ctx_lens.device)
    block = max(32, triton.next_power_of_2(batch))
    with torch.cuda.device_of(ctx_lens):
        _scan_plan_kernel[(clusters,)](
            ctx_lens, plan, idx_block_table, idx_block_table.stride(0), batch, clusters,
            scan_qn=scan_qn, rows_per_scan_request=rows_per_request // scan_qn, page=page,
            topk=topk, BLOCK=block,
        )  # fmt: skip
    return plan
