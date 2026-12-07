# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The union of a sequence's MTP rows' DSA selections in one launch (CuTe DSL): one CTA per sequence.

Same output as ``union_build.union_build_torch`` (base pool rows in increasing position order, a byte of row bits per
entry, the count), bit for bit:

1. A bitmap of the sequence's positions [0, n) in SMEM (n <= MAX_POSITIONS, the 1M context): every valid selection of
   every row sets its bit (``red.shared.or``).
2. Each thread owns a contiguous run of bitmap words; its popcount, a CTA exclusive scan, and per-word prefix counts
   (uint16, the union holds at most rows x 2048 <= 16384 entries) give every set position its union index.
3. Each thread walks its words in order and writes the set positions' base rows (``block_table[req, p // tpb] *
   page_stride + p % tpb``).
4. Every valid selection of row r ORs bit r into its entry's mask byte (SMEM words), then the bytes are copied out.

SMEM: 128 KB bitmap + 64 KB prefix + 16 KB masks.
"""

from __future__ import annotations

import cuda.bindings.driver as cuda_driver
import cutlass
import cutlass.cute as cute
import torch
from cutlass.experimental import primitives as prims

THREADS = 512
TOP_K = 2048
MAX_POSITIONS = 1 << 20
MAX_WORDS = MAX_POSITIONS // 32
MAX_ROWS = 8
CAP = MAX_ROWS * TOP_K
_COMPILE_CACHE: dict[tuple, object] = {}


@cute.jit
def _block_exclusive_scan(value, tidx, scan_smem):
    """Exclusive prefix sum of one Int32 per thread over the CTA, and the total."""
    lane = tidx % cutlass.Int32(32)
    warp = tidx // cutlass.Int32(32)
    incl = value
    for off in (1, 2, 4, 8, 16):
        other = prims.shfl_sync(
            thread_mask=0xFFFFFFFF, val=incl, offset=off, mask_and_clamp=0, kind=prims.Shfl.UP
        )
        if lane >= cutlass.Int32(off):
            incl = incl + other
    if lane == cutlass.Int32(31):
        scan_smem[warp] = incl
    prims.barrier_cta_sync(0)
    warp_base = cutlass.Int32(0)
    total = cutlass.Int32(0)
    for w in cutlass.range_constexpr(THREADS // 32):
        wv = scan_smem[w]
        if cutlass.Int32(w) < warp:
            warp_base = warp_base + wv
        total = total + wv
    prims.barrier_cta_sync(0)
    return warp_base + incl - value, total


@cute.kernel
def _union_build_kernel(
    topk: cute.Tensor,
    kv_lens: cute.Tensor,
    block_table: cute.Tensor,
    req_rows: cute.Tensor,
    out_rows: cute.Tensor,
    out_mask: cute.Tensor,
    out_count: cute.Tensor,
    page_stride: cutlass.Int32,
    max_blocks: cutlass.Int32,
    out_stride: cutlass.Int32,
    rows: cutlass.Constexpr[int],
    tokens_per_block: cutlass.Constexpr[int],
) -> None:
    tidx, _, _ = cute.arch.thread_idx()
    seq, _, _ = cute.arch.block_idx()
    bitmap = cutlass.Array(cutlass.Int32, MAX_WORDS, space=cutlass.AddressSpace.smem, alignment=16)
    prefix = cutlass.Array(cutlass.Int16, MAX_WORDS, space=cutlass.AddressSpace.smem, alignment=16)
    masks = cutlass.Array(cutlass.Int32, CAP // 4, space=cutlass.AddressSpace.smem, alignment=16)
    scan_smem = cutlass.Array(
        cutlass.Int32, THREADS // 32, space=cutlass.AddressSpace.smem, alignment=16
    )
    bounds = cutlass.Array(cutlass.Int32, 4, space=cutlass.AddressSpace.smem, alignment=16)
    if tidx == 0:
        prims.griddepcontrol(prims.GridDepAction.WAIT)
        bounds[0] = kv_lens[seq]
        bounds[1] = req_rows[seq]
    prims.barrier_cta_sync(0)
    n = bounds[0]
    req = bounds[1]
    if n > cutlass.Int32(MAX_POSITIONS):
        n = cutlass.Int32(MAX_POSITIONS)
    words = (n + cutlass.Int32(31)) // cutlass.Int32(32)
    for w in cutlass.range(tidx, words, THREADS, unroll=1):
        bitmap[w] = cutlass.Int32(0)
    for w in cutlass.range(tidx, CAP // 4, THREADS, unroll=1):
        masks[w] = cutlass.Int32(0)
    # The selections, all loads issued before any use: entry k of this thread is row k // (2048 / 512).
    n_ld: cutlass.Constexpr[int] = rows * TOP_K // THREADS
    sel = cutlass.Array(cutlass.Int32, n_ld, space=cutlass.AddressSpace.rmem)
    topk_ptr = topk.iterator.raw_ptr()
    for k in cutlass.range_constexpr(n_ld):
        r_k: cutlass.Constexpr[int] = (k * THREADS) // TOP_K
        j = tidx + cutlass.Int32((k * THREADS) % TOP_K)
        sel[k] = (
            topk_ptr + (seq * cutlass.Int32(rows) + cutlass.Int32(r_k)) * cutlass.Int32(TOP_K) + j
        ).load()
    prims.barrier_cta_sync(0)
    for k in cutlass.range_constexpr(n_ld):
        r_k: cutlass.Constexpr[int] = (k * THREADS) // TOP_K
        j = tidx + cutlass.Int32((k * THREADS) % TOP_K)
        valid = n - cutlass.Int32(rows) + cutlass.Int32(r_k + 1)
        if valid > cutlass.Int32(TOP_K):
            valid = cutlass.Int32(TOP_K)
        pos = sel[k]
        if (j < valid) and (pos >= cutlass.Int32(0)) and (pos < n):
            bit = cutlass.Int32(1) << (pos % cutlass.Int32(32))
            prims.inline_ptx_hl(
                "red.shared::cta.or.b32 [{$r0}], {$r1};",
                read_only_args=[bitmap.data_ptr() + pos // cutlass.Int32(32), bit],
            )
    prims.barrier_cta_sync(0)
    # Per-thread runs of words, their popcounts, the CTA scan, and per-word prefix counts.
    seg = (words + cutlass.Int32(THREADS - 1)) // cutlass.Int32(THREADS)
    w0 = tidx * seg
    w1 = w0 + seg
    if w1 > words:
        w1 = words
    count = cutlass.Int32(0)
    for w in cutlass.range(w0, w1, 1, unroll=1):
        count = count + cute.arch.popc(bitmap[w])
    base, total = _block_exclusive_scan(count, tidx, scan_smem)
    run = base
    for w in cutlass.range(w0, w1, 1, unroll=1):
        prefix[w] = cutlass.Int16(run)
        v = bitmap[w]
        run = run + cute.arch.popc(v)
    if tidx == 0:
        out_count[seq] = total
    prims.barrier_cta_sync(0)
    # Row bits: entry of position p is prefix[p / 32] + popc(word & ((1 << p % 32) - 1)).
    for k in cutlass.range_constexpr(n_ld):
        r_k: cutlass.Constexpr[int] = (k * THREADS) // TOP_K
        j = tidx + cutlass.Int32((k * THREADS) % TOP_K)
        valid = n - cutlass.Int32(rows) + cutlass.Int32(r_k + 1)
        if valid > cutlass.Int32(TOP_K):
            valid = cutlass.Int32(TOP_K)
        pos = sel[k]
        if (j < valid) and (pos >= cutlass.Int32(0)) and (pos < n):
            w = pos // cutlass.Int32(32)
            below = bitmap[w] & ((cutlass.Int32(1) << (pos % cutlass.Int32(32))) - cutlass.Int32(1))
            e = (cutlass.Int32(prefix[w]) & cutlass.Int32(0xFFFF)) + cute.arch.popc(below)
            bitv = cutlass.Int32(1 << r_k) << ((e % cutlass.Int32(4)) * cutlass.Int32(8))
            prims.inline_ptx_hl(
                "red.shared::cta.or.b32 [{$r0}], {$r1};",
                read_only_args=[masks.data_ptr() + e // cutlass.Int32(4), bitv],
            )
    prims.barrier_cta_sync(0)
    # The mask bytes as int32 words (``out_mask`` is the uint8 masks viewed as int32); the last word's bytes past
    # the count are written as 0.
    mask_out = out_mask.iterator.raw_ptr() + seq * (out_stride // cutlass.Int32(4))
    for w in cutlass.range(tidx, (total + cutlass.Int32(3)) // cutlass.Int32(4), THREADS, unroll=1):
        (mask_out + w).store(masks[w])
    # The union's positions in order, staged over the prefix array (no longer read), then the base rows: each thread
    # takes entries tidx + 512 k and issues all its block-table loads before any store.
    upos = cutlass.Pointer(prefix.data_ptr(), dtype=cutlass.Int32)
    u = base
    for w in cutlass.range(w0, w1, 1, unroll=1):
        v = bitmap[w]
        while v != cutlass.Int32(0):
            low = v & (cutlass.Int32(0) - v)
            b = cute.arch.popc(low - cutlass.Int32(1))
            (upos + u).store(w * cutlass.Int32(32) + b)
            u = u + cutlass.Int32(1)
            v = v ^ low
    prims.barrier_cta_sync(0)
    rows_out = out_rows.iterator.raw_ptr() + seq * out_stride
    bt = block_table.iterator.raw_ptr() + req * max_blocks
    per_thread: cutlass.Constexpr[int] = rows * TOP_K // THREADS
    pos_r = cutlass.Array(cutlass.Int32, per_thread, space=cutlass.AddressSpace.rmem)
    blk_r = cutlass.Array(cutlass.Int32, per_thread, space=cutlass.AddressSpace.rmem)
    for k in cutlass.range_constexpr(per_thread):
        e = tidx + cutlass.Int32(k * THREADS)
        pos_r[k] = cutlass.Int32(0)
        blk_r[k] = cutlass.Int32(0)
        if e < total:
            pos_r[k] = (upos + e).load()
            blk_r[k] = (bt + pos_r[k] // cutlass.Int32(tokens_per_block)).load()
    for k in cutlass.range_constexpr(per_thread):
        e = tidx + cutlass.Int32(k * THREADS)
        if e < total:
            (rows_out + e).store(
                blk_r[k] * page_stride + pos_r[k] % cutlass.Int32(tokens_per_block)
            )
    if tidx == 0:
        prims.griddepcontrol(prims.GridDepAction.LAUNCH_DEPENDENTS)


@cute.jit
def _launch_union_build(
    topk: cute.Tensor,
    kv_lens: cute.Tensor,
    block_table: cute.Tensor,
    req_rows: cute.Tensor,
    out_rows: cute.Tensor,
    out_mask: cute.Tensor,
    out_count: cute.Tensor,
    page_stride: cutlass.Int32,
    max_blocks: cutlass.Int32,
    out_stride: cutlass.Int32,
    num_seqs: cutlass.Int32,
    stream: cuda_driver.CUstream,
    rows: cutlass.Constexpr[int],
    tokens_per_block: cutlass.Constexpr[int],
) -> None:
    _union_build_kernel(
        topk,
        kv_lens,
        block_table,
        req_rows,
        out_rows,
        out_mask,
        out_count,
        page_stride,
        max_blocks,
        out_stride,
        rows,
        tokens_per_block,
    ).launch(grid=(num_seqs, 1, 1), block=(THREADS, 1, 1), stream=stream, use_pdl=True)


def compile_union_build(rows: int, tokens_per_block: int, device_index: int) -> object:
    key = (device_index, rows, tokens_per_block)
    if key in _COMPILE_CACHE:
        return _COMPILE_CACHE[key]
    if not 1 <= rows <= MAX_ROWS or (rows * TOP_K) % THREADS:
        raise ValueError(f"rows {rows} unsupported")
    make_fake = cute.runtime.make_fake_compact_tensor
    cutlass.cuda.initialize_cuda_context(device_index)
    compiled = cute.compile(
        _launch_union_build,
        make_fake(cutlass.Int32, (cute.sym_int64(), TOP_K), stride_order=(1, 0), assumed_align=16),
        make_fake(cutlass.Int32, (cute.sym_int64(),), stride_order=(0,), assumed_align=4),
        make_fake(
            cutlass.Int32,
            (cute.sym_int64(), cute.sym_int64()),
            stride_order=(1, 0),
            assumed_align=4,
        ),
        make_fake(cutlass.Int32, (cute.sym_int64(),), stride_order=(0,), assumed_align=4),
        make_fake(
            cutlass.Int32,
            (cute.sym_int64(), cute.sym_int64()),
            stride_order=(1, 0),
            assumed_align=16,
        ),
        make_fake(
            cutlass.Int32,
            (cute.sym_int64(), cute.sym_int64()),
            stride_order=(1, 0),
            assumed_align=16,
        ),
        make_fake(cutlass.Int32, (cute.sym_int64(),), stride_order=(0,), assumed_align=4),
        cutlass.Int32(0),
        cutlass.Int32(0),
        cutlass.Int32(0),
        cutlass.Int32(0),
        cute.runtime.make_fake_stream(use_tvm_ffi_env_stream=False),
        rows,
        tokens_per_block,
        options="--enable-tvm-ffi --opt-level 2",
    )
    _COMPILE_CACHE[key] = compiled
    return compiled


def union_build(
    topk: torch.Tensor,
    kv_lens: torch.Tensor,
    block_table: torch.Tensor,
    req_rows: torch.Tensor,
    out_rows: torch.Tensor,
    out_mask: torch.Tensor,
    out_count: torch.Tensor,
    *,
    rows: int,
    tokens_per_block: int,
    page_stride: int,
) -> None:
    """One launch: the union of each sequence's ``rows`` rows into ``out_rows`` / ``out_mask`` [>= S, >= rows x 2048]
    and ``out_count`` [>= S] (``topk`` [S x rows, 2048] int32 request-local positions, ``kv_lens`` [S] int32 with this
    step's rows, ``block_table`` [*, blocks] int32, ``req_rows`` [S] int32 block-table rows). Entries past a count are
    left as they were."""
    seqs = topk.shape[0] // rows
    if (
        out_rows.stride(1) != 1
        or out_mask.stride(1) != 1
        or out_rows.stride(0) != out_mask.stride(0)
    ):
        raise ValueError("out_rows / out_mask must be row-major with the same row stride")
    if out_mask.stride(0) % 4 or out_mask.shape[1] % 4 or not out_mask.is_contiguous():
        raise ValueError("out_mask must be contiguous with rows of a multiple of 4 bytes")
    compiled = compile_union_build(rows, tokens_per_block, topk.device.index or 0)
    stream = cuda_driver.CUstream(torch.cuda.current_stream().cuda_stream)
    compiled(
        topk,
        kv_lens,
        block_table,
        req_rows,
        out_rows,
        out_mask.view(torch.int32),
        out_count,
        int(page_stride),
        int(block_table.shape[1]),
        int(out_rows.stride(0)),
        int(seqs),
        stream,
    )
