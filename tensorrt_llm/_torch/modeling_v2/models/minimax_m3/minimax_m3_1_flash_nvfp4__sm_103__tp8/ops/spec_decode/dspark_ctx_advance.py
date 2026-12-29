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
# =============================================================================
# DSpark / DFlash drafter context advance + read view: one launch per step
# =============================================================================
#
# It replaces, bit for bit, what DFlashWorker's generation branch does after the context store on a bound draft pool
# (_advance_ctx_len, then the advertised context length and the rebased read view of dflash_rebased_ctx_view):
# ctx_len[slot] = min(ctx_len[slot] + num_accepted, max_ctx); ctx_len[dummy_slot] = 0 num_ctx = min(ctx_len[slot],
# max(block_counts[row] * page - block_size, 0)) rebase = min(base_pages[slot], num_ctx // page) num_ctx_out =
# max(num_ctx - base_pages[slot] * page, 0) (int64) read[row, j] = tables[row, min(j + rebase, width - 1)] (int32) One
# program per generation request, so each request's advance is read back by the same program; rows on the dummy slot
# (padding) skip the add and read 0, which the stock path's zeroing after the add makes them read too.
#
# Wide launch (`enable_wide_advance`, set by the target before graph capture): one launch with a (request, column
# block) grid. Every program computes its request's advance from the context length as it was before the step, copies
# its _WIDE_BLOCK columns of the read view, then arrives on the request's counter (acq_rel, after a CTA barrier); the
# program that arrives last (so after every program of the request has read the old length) stores the context length,
# the advertised length and the dummy slot's zero, and re-arms the counter. The same values are stored as by the
# one-program kernel.
#
# Fold (`advance_ctx_fold`): the wide launch that also does, in each request's program 0, the generation rows'
# `seq_lens[r] = K + 1` store (int32) and the drafter forward's paged index prelude for request r
# (`dspark_forward_indices`' outputs, with num_ctx = the advertised length every program of the request computes,
# batch_idx = the request's block-table row, pages_per_slot = the read view's width). The same values as the wide
# advance, the stock seq_lens store and `forward_indices` on the advance's result.

from typing import Optional

import torch
import triton
import triton.language as tl

from tensorrt_llm._torch.modules.fla.op import gdc_wait_with_memory_clobber

from . import launch_pdl_kwargs

_WIDE = [False]
_WIDE_BLOCK = 512
_WIDE_MAX_REQUESTS = 64
# Below this many read-view columns the one-program kernel runs (its single copy needs no counter or extra programs).
_WIDE_MIN_WIDTH = 4096
_wide_counters = {}
_wide_logged = [False]


def enable_wide_advance(enabled: bool = True) -> bool:
    """Run the Triton advance + read view as one multi-program launch (`_advance_wide_kernel`; process-wide, call
    before graph capture). Same stored values."""
    _WIDE[0] = bool(enabled)
    return _WIDE[0]


def _wide_arrivals(device: torch.device) -> Optional[torch.Tensor]:
    """The per-request arrival counters (int32 zeros; every launch leaves them at zero), allocated on first use outside
    capture; None inside a capture that never saw them (the one-program kernel runs)."""
    key = device.index if device.index is not None else torch.cuda.current_device()
    buf = _wide_counters.get(key)
    if buf is None and not torch.cuda.is_current_stream_capturing():
        buf = _wide_counters[key] = torch.zeros(
            _WIDE_MAX_REQUESTS, dtype=torch.int32, device=device
        )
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
    USE_PDL: tl.constexpr = False,
):
    if USE_PDL:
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
    USE_PDL: tl.constexpr = False,
):
    if USE_PDL:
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
    kernel does not reproduce, so the caller keeps the stock path."""
    n = slots.shape[0]
    if not (
        slots.dim() == 1
        and rows.shape == (n,)
        and num_accepted.shape == (n,)
        and num_accepted.dtype in (torch.int32, torch.int64)
        and ctx_len.dtype == torch.int64
        and block_counts.dtype == torch.int64
        and base_pages.dtype == torch.int64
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
        if _WIDE[0] and n <= _WIDE_MAX_REQUESTS and width >= _WIDE_MIN_WIDTH
        else None
    )
    if arrive is not None:
        chunks = triton.cdiv(width, _WIDE_BLOCK)
        if not _wide_logged[0]:
            _wide_logged[0] = True
            from tensorrt_llm.logger import logger

            logger.info(
                f"[M3 dispatch] wide ctx advance taken: ctx advance + read view in one launch (width {width}, "
                f"{chunks} programs per request)"
            )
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
            BLOCK=_WIDE_BLOCK,
            num_warps=4,
            **launch_pdl_kwargs(),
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
        **launch_pdl_kwargs(),
    )
    return out


@triton.jit
def _advance_wide_fold_kernel(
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
    seq_ptr,  # [n] int32: the requests' seq_lens entries
    seq_val,  # the value they take
    qpos_ptr,  # [n, block] int32 / int64 query positions, strided
    qpos_s0,
    qpos_s1,
    seqlens_ptr,  # out [n] int32 (forward_indices' outputs, see dspark_forward_indices)
    batch_out_ptr,  # out [n] int32
    after_ptr,  # out [n] int32
    indptr_ptr,  # out [n + 1] int32
    last_ptr,  # out [n] int32
    append_ptr,  # out [n * block] int32
    qflat_ptr,  # out [n * block] int32
    n_req,
    width,
    tables_stride,
    read_stride,
    max_ctx,
    dummy_slot,
    page,
    block_size,
    CHUNKS: tl.constexpr,
    BLOCK: tl.constexpr,
    QB: tl.constexpr,  # next power of two of block_size
    USE_PDL: tl.constexpr = False,
):
    """_advance_wide_kernel, plus in each request's program 0 the seq_lens store and the paged forward's index prelude
    for request r, with _indices_kernel's arithmetic on the advertised length every program of the request computes
    (the value the last one stores in out_ptr)."""
    if USE_PDL:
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
    advertised = tl.maximum(num_ctx - base * page, 0)
    j = c * BLOCK + tl.arange(0, BLOCK)
    m = j < width
    src = tl.minimum(j + rebase, width - 1)
    v = tl.load(tables_ptr + row * tables_stride + src, mask=m)
    tl.store(read_ptr + row * read_stride + j, v, mask=m)
    if c == 0:
        tl.store(seq_ptr + r, tl.zeros((), dtype=tl.int32) + seq_val)
        ri = r.to(tl.int32)
        seqlens = advertised.to(tl.int32)
        tl.store(seqlens_ptr + r, seqlens)
        tl.store(batch_out_ptr + r, row.to(tl.int32))
        after = seqlens + block_size
        tl.store(after_ptr + r, after)
        rem = (after - 1) % page
        rem = tl.where(rem < 0, rem + page, rem)  # torch's floored modulo for a positive divisor
        tl.store(last_ptr + r, rem + 1)
        tl.store(indptr_ptr + r, ri * width)
        if r == n_req - 1:
            tl.store(indptr_ptr + r + 1, (ri + 1) * width)
        t = tl.arange(0, QB)
        mt = t < block_size
        tl.store(append_ptr + r * block_size + t, seqlens + t, mask=mt)
        q = tl.load(qpos_ptr + r * qpos_s0 + t * qpos_s1, mask=mt, other=0).to(tl.int32)
        tl.store(qflat_ptr + r * block_size + t, q, mask=mt)
    # Every thread of this program has read the old length; the last program of the request to arrive publishes.
    tl.debug_barrier()
    prev = tl.atomic_add(arrive_ptr + r, 1, sem="acq_rel", scope="gpu")
    if prev == CHUNKS - 1:
        if not is_dummy:
            tl.store(ctx_len_ptr + slot, new)
        tl.store(out_ptr + r, advertised)
        tl.store(arrive_ptr + r, 0)
        if r == 0:
            tl.store(ctx_len_ptr + dummy_slot, tl.zeros((), dtype=tl.int64))


def advance_ctx_fold(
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
    seq_lens: torch.Tensor,
    seq_len_value: int,
    query_positions: torch.Tensor,
    side: Optional[torch.cuda.Stream] = None,
):
    """`advance_ctx_and_read_view` (its wide launch) that also stores `seq_lens[:] = seq_len_value` (int32, one
    entry per request) and computes the paged forward's index prelude (`forward_indices` with num_ctx = the
    advertised lengths, batch_idx = `rows`, `query_positions` [n, block_size], pages_per_slot = the read view's
    width, page `page_size`) in the same launch. Returns (advertised lengths [n] int64, the seven int32 index
    tensors), or None (nothing written) for operands the wide launch does not take. With `side` the launch runs on
    that stream, after everything issued so far on the current one (the outputs are allocated on the current stream,
    which reads them); the caller orders the current stream after `side` before it reads them."""
    n = slots.shape[0]
    width = tables.shape[1] if tables.dim() == 2 else 0
    if not (
        _WIDE[0]
        and 1 <= n <= _WIDE_MAX_REQUESTS
        and width >= _WIDE_MIN_WIDTH
        and slots.dim() == 1
        and rows.shape == (n,)
        and num_accepted.shape == (n,)
        and num_accepted.dtype in (torch.int32, torch.int64)
        and ctx_len.dtype == torch.int64
        and block_counts.dtype == torch.int64
        and base_pages.dtype == torch.int64
        and tables.dtype == torch.int32
        and tables_read.dtype == torch.int32
        and tables.shape == tables_read.shape
        and tables.stride(1) == 1
        and tables_read.stride(1) == 1
        and page_size >= 1
        and block_size >= 1
        and seq_lens.dim() == 1
        and seq_lens.shape[0] == n
        and seq_lens.is_contiguous()
        and seq_lens.dtype == torch.int32
        and seq_lens.is_cuda
        and -(2**31) <= int(seq_len_value) < 2**31
        and query_positions.dim() == 2
        and tuple(query_positions.shape) == (n, block_size)
        and query_positions.dtype in (torch.int32, torch.int64)
    ):
        return None
    arrive = _wide_arrivals(ctx_len.device)
    if arrive is None:
        return None
    dev = ctx_len.device
    i32 = dict(dtype=torch.int32, device=dev)
    out = torch.empty(n, dtype=torch.int64, device=dev)
    idx = (
        torch.empty(n, **i32),
        torch.empty(n, **i32),
        torch.empty(n, **i32),
        torch.empty(n + 1, **i32),
        torch.empty(n, **i32),
        torch.empty(n * block_size, **i32),
        torch.empty(n * block_size, **i32),
    )
    chunks = triton.cdiv(width, _WIDE_BLOCK)
    if side is not None:
        side.wait_stream(torch.cuda.current_stream(dev))
    with torch.cuda.stream(side if side is not None else torch.cuda.current_stream(dev)):
        _advance_wide_fold_kernel[(n, chunks)](
            slots.to(torch.int64).contiguous(),
            rows.to(torch.int64).contiguous(),
            num_accepted.contiguous(),
            ctx_len,
            block_counts,
            base_pages,
            tables,
            tables_read,
            out,
            arrive,
            seq_lens,
            int(seq_len_value),
            query_positions,
            query_positions.stride(0),
            query_positions.stride(1),
            *idx,
            n,
            width,
            tables.stride(0),
            tables_read.stride(0),
            int(max_ctx),
            int(dummy_slot),
            int(page_size),
            int(block_size),
            CHUNKS=chunks,
            BLOCK=_WIDE_BLOCK,
            QB=triton.next_power_of_2(block_size),
            num_warps=4,
            **launch_pdl_kwargs(),
        )
    return out, idx
