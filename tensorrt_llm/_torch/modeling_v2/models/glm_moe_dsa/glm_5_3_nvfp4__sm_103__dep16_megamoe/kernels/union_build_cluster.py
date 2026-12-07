# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The union of a sequence's MTP rows' DSA selections, one cluster of ``CTAS`` CTAs per sequence (CuTe DSL).

Same output as ``union_build.union_build_torch`` and ``union_build_kernel`` (base pool rows in increasing position
order, a byte of row bits per entry, the count), bit for bit. CTA k of a sequence's cluster owns the
positions [k S, (k + 1) S), S = 32 ceil(n / (32 CTAS)): it scans all the rows' selections, sets the bits of its own
positions in an SMEM bitmap, counts them, and the cluster exchanges the counts through DSMEM so that CTA k
writes its entries at sum_{j < k} count_j. A CTA's serial work is 1 / CTAS of the one-CTA builder's.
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
CTAS = 8
SLICE_WORDS = MAX_POSITIONS // 32 // CTAS
MAX_ROWS = 8
CAP = MAX_ROWS * TOP_K
_COMPILE_CACHE: dict[tuple, object] = {}


@cute.jit
def _block_exclusive_scan(value, tidx, scan_smem):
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
def _union_build_cluster_kernel(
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
    cta, seq, _ = cute.arch.block_idx()
    bitmap = cutlass.Array(
        cutlass.Int32, SLICE_WORDS, space=cutlass.AddressSpace.smem, alignment=16
    )
    prefix = cutlass.Array(
        cutlass.Int32, SLICE_WORDS, space=cutlass.AddressSpace.smem, alignment=16
    )
    masks = cutlass.Array(cutlass.Int32, CAP // 4, space=cutlass.AddressSpace.smem, alignment=16)
    upos = cutlass.Array(cutlass.Int32, CAP, space=cutlass.AddressSpace.smem, alignment=16)
    counts = cutlass.Array(cutlass.Int32, CTAS, space=cutlass.AddressSpace.smem, alignment=16)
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
    words_all = (n + cutlass.Int32(31)) // cutlass.Int32(32)
    slice_words = (words_all + cutlass.Int32(CTAS - 1)) // cutlass.Int32(CTAS)
    lo = cta * slice_words * cutlass.Int32(32)
    hi = lo + slice_words * cutlass.Int32(32)
    if hi > n:
        hi = n
    words = (hi - lo + cutlass.Int32(31)) // cutlass.Int32(32)
    if words < cutlass.Int32(0):
        words = cutlass.Int32(0)
    for w in cutlass.range(tidx, words, THREADS, unroll=1):
        bitmap[w] = cutlass.Int32(0)
    for w in cutlass.range(tidx, CAP // 4, THREADS, unroll=1):
        masks[w] = cutlass.Int32(0)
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
    # This CTA's positions: valid selections in [lo, hi).
    for k in cutlass.range_constexpr(n_ld):
        r_k: cutlass.Constexpr[int] = (k * THREADS) // TOP_K
        j = tidx + cutlass.Int32((k * THREADS) % TOP_K)
        valid = n - cutlass.Int32(rows) + cutlass.Int32(r_k + 1)
        if valid > cutlass.Int32(TOP_K):
            valid = cutlass.Int32(TOP_K)
        pos = sel[k]
        if (j < valid) and (pos >= lo) and (pos < hi):
            local = pos - lo
            prims.inline_ptx_hl(
                "red.shared::cta.or.b32 [{$r0}], {$r1};",
                read_only_args=[
                    bitmap.data_ptr() + local // cutlass.Int32(32),
                    cutlass.Int32(1) << (local % cutlass.Int32(32)),
                ],
            )
    prims.barrier_cta_sync(0)
    # Per-word counts: one word per thread per pass (words <= 4096 at the 1M context).
    run = cutlass.Int32(0)
    for w0 in cutlass.range(0, words, THREADS, unroll=1):
        w = w0 + tidx
        c = cutlass.Int32(0)
        if w < words:
            c = cute.arch.popc(bitmap[w])
        ex, tot = _block_exclusive_scan(c, tidx, scan_smem)
        if w < words:
            prefix[w] = run + ex
        run = run + tot
    local_total = run
    # Exchange the counts across the cluster (each CTA writes its count into every peer's table).
    if tidx < cutlass.Int32(CTAS):
        remote = prims.mapa(counts.data_ptr(), tidx)
        remote[cta] = local_total
    prims.barrier_cluster_arrive()
    prims.barrier_cluster_wait()
    base = cutlass.Int32(0)
    total = cutlass.Int32(0)
    for j in cutlass.range_constexpr(CTAS):
        cj = counts[j]
        if cutlass.Int32(j) < cta:
            base = base + cj
        total = total + cj
    if (cta == cutlass.Int32(0)) and (tidx == 0):
        out_count[seq] = total
    # Row bits of this CTA's entries (local entry index = prefix + popc below).
    for k in cutlass.range_constexpr(n_ld):
        r_k: cutlass.Constexpr[int] = (k * THREADS) // TOP_K
        j = tidx + cutlass.Int32((k * THREADS) % TOP_K)
        valid = n - cutlass.Int32(rows) + cutlass.Int32(r_k + 1)
        if valid > cutlass.Int32(TOP_K):
            valid = cutlass.Int32(TOP_K)
        pos = sel[k]
        if (j < valid) and (pos >= lo) and (pos < hi):
            local = pos - lo
            w = local // cutlass.Int32(32)
            below = bitmap[w] & (
                (cutlass.Int32(1) << (local % cutlass.Int32(32))) - cutlass.Int32(1)
            )
            e = prefix[w] + cute.arch.popc(below)
            bitv = cutlass.Int32(1 << r_k) << ((e % cutlass.Int32(4)) * cutlass.Int32(8))
            prims.inline_ptx_hl(
                "red.shared::cta.or.b32 [{$r0}], {$r1};",
                read_only_args=[masks.data_ptr() + e // cutlass.Int32(4), bitv],
            )
        # The position of each local entry, for the row emission below.
    for w in cutlass.range(tidx, words, THREADS, unroll=1):
        v = bitmap[w]
        u = prefix[w]
        while v != cutlass.Int32(0):
            low = v & (cutlass.Int32(0) - v)
            b = cute.arch.popc(low - cutlass.Int32(1))
            upos[u] = lo + w * cutlass.Int32(32) + b
            u = u + cutlass.Int32(1)
            v = v ^ low
    prims.barrier_cta_sync(0)
    # Rows and mask bytes at base + local index; all block-table loads of a thread issued before its stores.
    rows_out = out_rows.iterator.raw_ptr() + seq * out_stride + base
    mask_out = out_mask.iterator.raw_ptr() + seq * out_stride + base
    bt = block_table.iterator.raw_ptr() + req * max_blocks
    per_thread: cutlass.Constexpr[int] = (CAP + THREADS - 1) // THREADS
    for k0 in cutlass.range_constexpr(0, per_thread, 8):
        pos_r = cutlass.Array(cutlass.Int32, 8, space=cutlass.AddressSpace.rmem)
        blk_r = cutlass.Array(cutlass.Int32, 8, space=cutlass.AddressSpace.rmem)
        for k in cutlass.range_constexpr(8):
            e = tidx + cutlass.Int32((k0 + k) * THREADS)
            pos_r[k] = cutlass.Int32(0)
            blk_r[k] = cutlass.Int32(0)
            if e < local_total:
                pos_r[k] = upos[e]
                blk_r[k] = (bt + pos_r[k] // cutlass.Int32(tokens_per_block)).load()
        for k in cutlass.range_constexpr(8):
            e = tidx + cutlass.Int32((k0 + k) * THREADS)
            if e < local_total:
                (rows_out + e).store(
                    blk_r[k] * page_stride + pos_r[k] % cutlass.Int32(tokens_per_block)
                )
                byte = (
                    masks[e // cutlass.Int32(4)] >> ((e % cutlass.Int32(4)) * cutlass.Int32(8))
                ) & cutlass.Int32(0xFF)
                (mask_out + e).store(byte.to(cutlass.Int8))
    if tidx == 0:
        prims.griddepcontrol(prims.GridDepAction.LAUNCH_DEPENDENTS)
    # No CTA leaves while a peer may still write its count table.
    prims.barrier_cluster_arrive()
    prims.barrier_cluster_wait()


@cute.jit
def _launch(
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
    _union_build_cluster_kernel(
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
    ).launch(
        grid=(CTAS, num_seqs, 1),
        block=(THREADS, 1, 1),
        cluster=(CTAS, 1, 1),
        stream=stream,
        use_pdl=True,
    )


def compile_union_build_cluster(rows: int, tokens_per_block: int, device_index: int) -> object:
    key = (device_index, rows, tokens_per_block)
    if key in _COMPILE_CACHE:
        return _COMPILE_CACHE[key]
    make_fake = cute.runtime.make_fake_compact_tensor
    cutlass.cuda.initialize_cuda_context(device_index)
    compiled = cute.compile(
        _launch,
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
            cutlass.Int8,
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


def union_build_cluster(
    topk,
    kv_lens,
    block_table,
    req_rows,
    out_rows,
    out_mask,
    out_count,
    *,
    rows,
    tokens_per_block,
    page_stride,
) -> None:
    """Same contract as ``union_build_kernel.union_build`` (``out_mask`` uint8, same row stride as ``out_rows``)."""
    seqs = topk.shape[0] // rows
    if (
        out_rows.stride(1) != 1
        or out_mask.stride(1) != 1
        or out_rows.stride(0) != out_mask.stride(0)
    ):
        raise ValueError("out_rows / out_mask must be row-major with the same row stride")
    compiled = compile_union_build_cluster(rows, tokens_per_block, topk.device.index or 0)
    stream = cuda_driver.CUstream(torch.cuda.current_stream().cuda_stream)
    compiled(
        topk,
        kv_lens,
        block_table,
        req_rows,
        out_rows,
        out_mask.view(torch.int8),
        out_count,
        int(page_stride),
        int(block_table.shape[1]),
        int(out_rows.stride(0)),
        int(seqs),
        stream,
    )
