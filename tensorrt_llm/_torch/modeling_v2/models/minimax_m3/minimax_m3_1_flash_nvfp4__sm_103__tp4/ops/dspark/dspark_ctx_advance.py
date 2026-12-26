# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
# MV2-EXCEPTION(kernel): Triton form of the family's ops/dspark/dspark_ctx_advance.py with a one-launch wide copy for
# long read views: the family's CUDA C++ ops copy a long view with one CTA per request, or in a second launch.
"""The DSpark / DFlash drafter's context advance + read view, one launch per step.

It computes, bit for bit, what DFlashWorker's generation branch does after the context store on a bound draft pool
(`_advance_ctx_len`, then the advertised context length and the rebased read view of `dflash_rebased_ctx_view`)::

    ctx_len[slot] = min(ctx_len[slot] + num_accepted, max_ctx)
    ctx_len[dummy_slot] = 0
    num_ctx = min(ctx_len[slot], max(block_counts[row] * page - block_size, 0))
    rebase = min(base_pages[slot], num_ctx // page)
    num_ctx_out = max(num_ctx - base_pages[slot] * page, 0)(int64)
    read[row, j] = tables[row, min(j + rebase, width - 1)](int32)

Read views narrower than `WIDE_MIN_WIDTH` columns run `_advance_kernel`: one program per generation request, so
each request's advance is read back by the same program; rows on the dummy slot (padding) skip the add and read 0,
which the stock path's zeroing after the add makes them read too.

Wider views run `_advance_wide_kernel`: one launch with a (request, column block) grid. Every program computes its
request's advance from the context length as it was before the step, copies its `WIDE_BLOCK` columns of the read
view, then arrives on the request's counter (acq_rel, after a CTA barrier); the program that arrives last (so after
every program of the request has read the old length) stores the context length, the advertised length and the dummy
slot's zero, and re-arms the counter. The same values are stored as by the one-program kernel.

Both launches are programmatic-dependent (PDL): each kernel waits for the previous grid before its first global access
and releases its dependents at once.
"""

from typing import Optional

import torch
import triton
import triton.language as tl

from tensorrt_llm._torch.modules.fla.op import gdc_wait_with_memory_clobber

WIDE_BLOCK = 512  # read-view columns per program of the wide launch
WIDE_MAX_REQUESTS = 64  # capacity: fixed: the wide launch's arrival counters
# Below this many read-view columns the one program's copy is as fast as the wide launch's counter and extra programs.
WIDE_MIN_WIDTH = 4096
_wide_counters = {}


def _wide_arrivals(device: torch.device) -> Optional[torch.Tensor]:
    """The per-request arrival counters (int32 zeros; every launch leaves them at zero), allocated on first use outside
    capture; None inside a capture that never saw them (the one-program kernel runs)."""
    key = device.index if device.index is not None else torch.cuda.current_device()
    buf = _wide_counters.get(key)
    if buf is None and not torch.cuda.is_current_stream_capturing():
        buf = _wide_counters[key] = torch.zeros(WIDE_MAX_REQUESTS, dtype=torch.int32, device=device)
    return buf


@triton.jit
def _advance_kernel(
    slots_ptr,  # [n] int64
    rows_ptr,  # [n] int64: block-table rows of the requests
    nacc_ptr,  # [n] int
    ctx_len_ptr,  # [slots] int64, in / out
    counts_ptr,  # [rows] int64
    base_ptr,  # [slots] int64
    tables_ptr,  # int32 [rows, width]
    read_ptr,  # int32 [rows, width]
    out_ptr,  # [n] int64 advertised context lengths
    width,
    tables_stride,
    read_stride,
    max_ctx,
    dummy_slot,
    page,
    block_size,
    BLOCK: tl.constexpr,
):
    gdc_wait_with_memory_clobber()
    tl.extra.cuda.gdc_launch_dependents()
    r = tl.program_id(0).to(tl.int64)
    slot = tl.load(slots_ptr + r)
    row = tl.load(rows_ptr + r)
    is_dummy = slot == dummy_slot
    old = tl.load(ctx_len_ptr + slot)
    new = tl.minimum(old + tl.load(nacc_ptr + r).to(tl.int64), max_ctx)
    if not is_dummy:
        tl.store(ctx_len_ptr + slot, new)
    if r == 0:
        tl.store(ctx_len_ptr + dummy_slot, tl.zeros((), dtype=tl.int64))
    new = tl.where(is_dummy, 0, new)
    allocated = tl.maximum(tl.load(counts_ptr + row) * page - block_size, 0)
    num_ctx = tl.minimum(new, allocated)
    base = tl.load(base_ptr + slot)
    rebase = tl.minimum(base, num_ctx // page)
    tl.store(out_ptr + r, tl.maximum(num_ctx - base * page, 0))
    for start in range(0, width, BLOCK):
        j = start + tl.arange(0, BLOCK)
        m = j < width
        src = tl.minimum(j + rebase, width - 1)
        v = tl.load(tables_ptr + row * tables_stride + src, mask=m)
        tl.store(read_ptr + row * read_stride + j, v, mask=m)


@triton.jit
def _advance_wide_kernel(
    slots_ptr,  # [n] int64
    rows_ptr,  # [n] int64: block-table rows of the requests
    nacc_ptr,  # [n] int
    ctx_len_ptr,  # [slots] int64, in / out
    counts_ptr,  # [rows] int64
    base_ptr,  # [slots] int64
    tables_ptr,  # int32 [rows, width]
    read_ptr,  # int32 [rows, width]
    out_ptr,  # [n] int64 advertised context lengths
    arrive_ptr,  # [>= n] int32 arrival counters, zero on entry and on exit
    width,
    tables_stride,
    read_stride,
    max_ctx,
    dummy_slot,
    page,
    block_size,
    CHUNKS: tl.constexpr,
    BLOCK: tl.constexpr,
):
    gdc_wait_with_memory_clobber()
    tl.extra.cuda.gdc_launch_dependents()
    r = tl.program_id(0).to(tl.int64)
    c = tl.program_id(1)
    slot = tl.load(slots_ptr + r)
    row = tl.load(rows_ptr + r)
    is_dummy = slot == dummy_slot
    old = tl.load(ctx_len_ptr + slot)
    new = tl.minimum(old + tl.load(nacc_ptr + r).to(tl.int64), max_ctx)
    adv = tl.where(is_dummy, 0, new)
    allocated = tl.maximum(tl.load(counts_ptr + row) * page - block_size, 0)
    num_ctx = tl.minimum(adv, allocated)
    base = tl.load(base_ptr + slot)
    rebase = tl.minimum(base, num_ctx // page)
    j = c * BLOCK + tl.arange(0, BLOCK)
    m = j < width
    src = tl.minimum(j + rebase, width - 1)
    v = tl.load(tables_ptr + row * tables_stride + src, mask=m)
    tl.store(read_ptr + row * read_stride + j, v, mask=m)
    # Every thread of this program has read the old length; the last program of the request to arrive publishes.
    tl.debug_barrier()
    prev = tl.atomic_add(arrive_ptr + r, 1, sem="acq_rel", scope="gpu")
    if prev == CHUNKS - 1:
        if not is_dummy:
            tl.store(ctx_len_ptr + slot, new)
        tl.store(out_ptr + r, tl.maximum(num_ctx - base * page, 0))
        tl.store(arrive_ptr + r, 0)
        if r == 0:
            tl.store(ctx_len_ptr + dummy_slot, tl.zeros((), dtype=tl.int64))


def advance_ctx_and_read_view(
    slots: torch.Tensor,
    rows: torch.Tensor,
    num_accepted: torch.Tensor,
    ctx_len: torch.Tensor,
    max_ctx: int,
    dummy_slot: int,
    block_counts: torch.Tensor,
    base_pages: torch.Tensor,
    tables: torch.Tensor,
    tables_read: torch.Tensor,
    page_size: int,
    block_size: int,
):
    """Advance the generation requests' context lengths and build their read view in one launch: returns the
    advertised context lengths [n] (int64) and writes `tables_read[rows]`; None (nothing written) for a layout the
    kernels do not reproduce, so the caller keeps the stock path."""
    n = slots.shape[0]
    if not (
        slots.dim() == 1
        and rows.shape == (n,)
        and num_accepted.shape == (n,)
        and num_accepted.dtype in (torch.int32, torch.int64)
        and ctx_len.dtype == torch.int64
        and block_counts.dtype == torch.int64
        and base_pages.dtype == torch.int64
        and ctx_len.is_contiguous()
        and block_counts.is_contiguous()
        and base_pages.is_contiguous()
        and tables.dtype == torch.int32
        and tables_read.dtype == torch.int32
        and tables.shape == tables_read.shape
        and tables.stride(1) == 1
        and tables_read.stride(1) == 1
        and page_size >= 1
    ):
        return None
    out = torch.empty(n, dtype=torch.int64, device=ctx_len.device)
    if n == 0:
        ctx_len[dummy_slot] = 0
        return out
    width = tables.shape[1]
    slots = slots.to(torch.int64).contiguous()
    rows = rows.to(torch.int64).contiguous()
    arrive = (
        _wide_arrivals(ctx_len.device)
        if n <= WIDE_MAX_REQUESTS and width >= WIDE_MIN_WIDTH
        else None
    )
    if arrive is not None:
        chunks = triton.cdiv(width, WIDE_BLOCK)
        _advance_wide_kernel[(n, chunks)](
            slots,
            rows,
            num_accepted.contiguous(),
            ctx_len,
            block_counts,
            base_pages,
            tables,
            tables_read,
            out,
            arrive,
            width,
            tables.stride(0),
            tables_read.stride(0),
            int(max_ctx),
            int(dummy_slot),
            int(page_size),
            int(block_size),
            CHUNKS=chunks,
            BLOCK=WIDE_BLOCK,
            num_warps=4,
            launch_pdl=True,
        )
        return out
    _advance_kernel[(n,)](
        slots,
        rows,
        num_accepted.contiguous(),
        ctx_len,
        block_counts,
        base_pages,
        tables,
        tables_read,
        out,
        width,
        tables.stride(0),
        tables_read.stride(0),
        int(max_ctx),
        int(dummy_slot),
        int(page_size),
        int(block_size),
        BLOCK=min(1024, triton.next_power_of_2(width)),
        num_warps=4,
        launch_pdl=True,
    )
    return out
