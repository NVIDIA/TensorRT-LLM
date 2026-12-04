# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""1-sweep hybrid QSA context index scoring + top-512 selection + 4x token expansion in CuTe DSL.

Three kernels using a single e4m3 tcgen05 MMA sweep over the paged index cache:
  1. `_IndexTableAndGmaxKernel`: scores `[rows, width]` against e4m3 index anchors via tcgen05,
     writing the fp32 score table (64-bit byte-addressed) and per-lane 16-tile running maxima
     `gmax` in one sweep.
  2. `_BoundRadixKernel`: 1 warp/row, 4-pass 8-bit SMEM radix over `gmax` yielding the exact
     512th largest group maximum `lo[row]`.
  3. `_StreamFilterSelectExpandKernel`: 1 CTA (256 threads, 24.5 KiB SMEM -> 8 CTAs/SM) per row,
     streaming `scores[row, :n_vis]` via 2x-unrolled `ld.global.v4.f32` with an `fmax4 > lo`
     guard, compacting candidates into SMEM, running 4-pass radix + 512-element bitonic sort
     (intra-warp `sync_warp` for `j_step <= 32`, 10 CTA barriers total), and writing
     `topk_indices` and `selected_tokens`. If a row exceeds `SMEM_CAND_CAP` candidates, that CTA
     automatically runs the exact same 4-pass radix directly over `scores[row, :n_vis]` with zero
     host synchronization and zero extra device memory.

Output `topk_indices` and `selected_tokens` are bitwise identical to `qsa_index_scores_fp8_launch`
followed by `qsa_topk_expand_decode(..., context=True)`.
"""

from __future__ import annotations

import cutlass
import cutlass.cute as cute
import cutlass.cute.nvgpu.tcgen05 as tcgen05
import cutlass.pipeline as pipeline
import cutlass.utils.blackwell_helpers as sm100_utils
import torch
from cutlass._mlir.dialects import llvm as _llvm
from cutlass._mlir.dialects import nvvm as _nvvm
from cutlass.cute.nvgpu import OperandMajorMode, cpasync
from cutlass.cute.runtime import from_dlpack, make_ptr
from cutlass.cute.typing import Float32, Int32, Int64
from cutlass.cutlass_dsl import T, dsl_user_op

try:
    from cutlass.memory import SmemAllocator
except ImportError:
    from cutlass.utils import SmemAllocator

E4M3 = cutlass.Float8E4M3FN
HEADS = 4
DIM = 128
BM = 128
STAGES = 6
MAX_ITEMS = 64
KEYS_PER_PAGE = 8
K_TOPK = 512
SMEM_CAND_CAP = 2560


@dsl_user_op
def _fence_before(*, loc=None, ip=None):
    _nvvm.tcgen05_fence(_nvvm.Tcgen05FenceKind.BEFORE_THREAD_SYNC, loc=loc, ip=ip)


@dsl_user_op
def _fence_after(*, loc=None, ip=None):
    _nvvm.tcgen05_fence(_nvvm.Tcgen05FenceKind.AFTER_THREAD_SYNC, loc=loc, ip=ip)


@dsl_user_op
def _f32_to_i32(x: Float32, *, loc=None, ip=None) -> Int32:
    v = cutlass.Float32(x)
    bits = _llvm.inline_asm(
        T.i32(),
        [v.ir_value(loc=loc, ip=ip)],
        "mov.b32 $0, $1;",
        "=r,f",
        has_side_effects=False,
        is_align_stack=False,
        asm_dialect=_llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )
    return Int32(bits)


@dsl_user_op
def _i32_to_f32(x: Int32, *, loc=None, ip=None) -> Float32:
    v = cutlass.Int32(x)
    bits = _llvm.inline_asm(
        T.f32(),
        [v.ir_value(loc=loc, ip=ip)],
        "mov.b32 $0, $1;",
        "=f,r",
        has_side_effects=False,
        is_align_stack=False,
        asm_dialect=_llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )
    return Float32(bits)


@dsl_user_op
def _ctz_u32(x: Int32, *, loc=None, ip=None) -> Int32:
    v = cutlass.Int32(x)
    r = _llvm.inline_asm(
        T.i32(),
        [v.ir_value(loc=loc, ip=ip)],
        "{ .reg .u32 rev; brev.b32 rev, $1; clz.b32 $0, rev; }",
        "=r,r",
        has_side_effects=False,
        is_align_stack=False,
        asm_dialect=_llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )
    return Int32(r)


@dsl_user_op
def _stg_f32(addr: Int64, val: Float32, *, loc=None, ip=None):
    _llvm.inline_asm(
        T.i32(),
        [cutlass.Int64(addr).ir_value(loc=loc, ip=ip), cutlass.Float32(val).ir_value(loc=loc, ip=ip)],
        "{ st.global.f32 [$1], $2; mov.u32 $0, 0; }",
        "=r,l,f",
        has_side_effects=True,
        is_align_stack=False,
        asm_dialect=_llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )


@dsl_user_op
def _ldg_f32(addr: Int64, *, loc=None, ip=None) -> Float32:
    r = _llvm.inline_asm(
        T.f32(),
        [cutlass.Int64(addr).ir_value(loc=loc, ip=ip)],
        "ld.global.f32 $0, [$1];",
        "=f,l",
        has_side_effects=False,
        is_align_stack=False,
        asm_dialect=_llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )
    return Float32(r)


@dsl_user_op
def _ldg_v4_f32(addr: Int64, *, loc=None, ip=None):
    res = _llvm.inline_asm(
        _llvm.StructType.get_literal([T.f32()] * 4),
        [cutlass.Int64(addr).ir_value(loc=loc, ip=ip)],
        "ld.global.v4.f32 {$0, $1, $2, $3}, [$4];",
        "=f,=f,=f,=f,l",
        has_side_effects=False,
        is_align_stack=False,
        asm_dialect=_llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )
    return tuple(
        Float32(_llvm.extractvalue(T.f32(), res, [i], loc=loc, ip=ip)) for i in range(4)
    )


class _IndexTableAndGmaxKernel:
    def __init__(
        self,
        *,
        tokens_per_block=32,
        compress_ratio=4,
        chunk_tiles=16,
        load_warps=4,
    ):
        assert tokens_per_block % compress_ratio == 0
        self.tpb = tokens_per_block
        self.cr = compress_ratio
        self.kpp = tokens_per_block // compress_ratio
        assert self.kpp == KEYS_PER_PAGE
        assert load_warps in (2, 4)
        self.qrows = 64
        self.bn = 64 * HEADS
        self.mode = 0
        self.chunk_tiles = chunk_tiles
        self.load_warps = load_warps
        self.load_threads = 32 * load_warps
        self.pages_per_tile = BM // self.kpp
        self.epi_warps = 8
        self.mma_warp = 8
        self.load_warp0 = 9
        self.threads = 32 * (self.epi_warps + 1 + load_warps)
        self.epi_cols = 32
        self.tmem_cols = 512

    @cute.jit
    def __call__(
        self,
        q: cute.Pointer,
        cache: cute.Pointer,
        table: cute.Pointer,
        pos: cute.Pointer,
        req: cute.Pointer,
        scores_t: cute.Tensor,
        gmax_ptr: cute.Pointer,
        rows: Int32,
        width: Int32,
        q_stride_row: Int32,
        cache_stride_page: Int32,
        cache_stride_token: Int32,
        table_stride: Int32,
        scores_stride: Int32,
        gmax_stride: Int32,
        scale: Float32,
        num_ctas: Int32,
        stream,
    ):
        bn: cutlass.Constexpr = self.bn

        def make_mma():
            return sm100_utils.make_trivial_tiled_mma(
                E4M3,
                E4M3,
                OperandMajorMode.K,
                OperandMajorMode.K,
                Float32,
                tcgen05.CtaGroup.ONE,
                (BM, bn),
                tcgen05.OperandSource.SMEM,
            )

        mma, mma_acc = make_mma(), make_mma()
        a_layout = sm100_utils.make_smem_layout_a(mma, (BM, bn, DIM), E4M3, STAGES)
        b_layout = sm100_utils.make_smem_layout_b(mma, (BM, bn, DIM), E4M3, 1)

        @cute.struct
        class SharedStorage:
            k_full: cute.struct.MemRange[Int64, STAGES]
            k_empty: cute.struct.MemRange[Int64, STAGES]
            q_full: cute.struct.MemRange[Int64, 1]
            q_empty: cute.struct.MemRange[Int64, 1]
            acc_full: cute.struct.MemRange[Int64, 2]
            acc_empty: cute.struct.MemRange[Int64, 2]
            tmem_holding: Int32
            vis: cute.struct.MemRange[Int32, 64]
            meta_starts: cute.struct.MemRange[Int64, MAX_ITEMS]
            meta_tot: cute.struct.MemRange[Int32, MAX_ITEMS]
            meta_hi: cute.struct.MemRange[Int32, MAX_ITEMS]
            meta_req: cute.struct.MemRange[Int32, MAX_ITEMS]
            sA: cute.struct.Align[cute.struct.MemRange[E4M3, cute.cosize(a_layout)], 1024]
            sB: cute.struct.Align[cute.struct.MemRange[E4M3, cute.cosize(b_layout)], 1024]

        self.shared_storage = SharedStorage
        self.fused_kernel(
            mma,
            mma_acc,
            a_layout,
            b_layout,
            q,
            cache,
            table,
            pos,
            req,
            scores_t.iterator.toint(),
            gmax_ptr,
            rows,
            width,
            q_stride_row,
            cache_stride_page,
            cache_stride_token,
            table_stride,
            scores_stride,
            gmax_stride,
            scale,
        ).launch(
            grid=[num_ctas, 1, 1],
            block=[self.threads, 1, 1],
            stream=stream,
            min_blocks_per_mp=1,
        )

    @cute.kernel
    def fused_kernel(
        self,
        mma: cute.TiledMma,
        mma_acc: cute.TiledMma,
        a_layout: cute.ComposedLayout,
        b_layout: cute.ComposedLayout,
        q: cute.Pointer,
        cache: cute.Pointer,
        table: cute.Pointer,
        pos: cute.Pointer,
        req: cute.Pointer,
        scores_base: Int64,
        gmax_out: cute.Pointer,
        rows: Int32,
        width: Int32,
        q_stride_row: Int32,
        cache_stride_page: Int32,
        cache_stride_token: Int32,
        table_stride: Int32,
        scores_stride: Int32,
        gmax_stride: Int32,
        scale: Float32,
    ):
        warp_idx = cute.arch.make_warp_uniform(cute.arch.warp_idx())
        tidx, _, _ = cute.arch.thread_idx()
        lane = cute.arch.lane_idx()
        bid, _, _ = cute.arch.block_idx()
        nctas, _, _ = cute.arch.grid_dim()
        mma.set(tcgen05.Field.ACCUMULATE, False)
        mma_acc.set(tcgen05.Field.ACCUMULATE, True)

        smem = SmemAllocator()
        storage = smem.allocate(self.shared_storage)
        k_full = storage.k_full.data_ptr()
        k_empty = storage.k_empty.data_ptr()
        q_full = storage.q_full.data_ptr()
        q_empty = storage.q_empty.data_ptr()
        acc_full = storage.acc_full.data_ptr()
        acc_empty = storage.acc_empty.data_ptr()
        if tidx == 0:
            for i in cutlass.range_constexpr(STAGES):
                cute.arch.mbarrier_init(k_full + i, self.load_threads)
                cute.arch.mbarrier_init(k_empty + i, 1)
            cute.arch.mbarrier_init(q_full, self.load_threads)
            cute.arch.mbarrier_init(q_empty, 1)
            for i in cutlass.range_constexpr(2):
                cute.arch.mbarrier_init(acc_full + i, 1)
                cute.arch.mbarrier_init(acc_empty + i, 32 * self.epi_warps)
        cute.arch.mbarrier_init_fence()

        tmem_users = pipeline.NamedBarrier(barrier_id=1, num_threads=32 * (self.epi_warps + 1))
        if warp_idx == self.mma_warp:
            cute.arch.alloc_tmem(self.tmem_cols, storage.tmem_holding.ptr)
            cute.arch.relinquish_tmem_alloc_permit()
        cute.arch.sync_threads()

        thr = mma.get_slice(0)
        sA = storage.sA.get_tensor(a_layout.outer, swizzle=a_layout.inner)
        sB = storage.sB.get_tensor(b_layout.outer, swizzle=b_layout.inner)
        per_row = cute.make_layout((1 << 30,))
        mReq = cute.make_tensor(req, per_row)
        mPos = cute.make_tensor(pos, per_row)
        sMax = cute.make_tensor(storage.vis.data_ptr(), cute.make_layout((64,)))
        vmax = Int32(0)
        for i in cutlass.range(tidx, rows, self.threads, unroll=4):
            vmax = cutlass.max(vmax, (Int32(mPos[i]) + 1) // self.cr)
        vmax = cute.arch.warp_redux_sync(vmax, "max")
        if lane == 0:
            sMax[warp_idx] = vmax
        cute.arch.sync_threads()
        vmax = Int32(0)
        if lane < self.threads // 32:
            vmax = sMax[lane]
        vmax = cute.arch.warp_redux_sync(vmax, "max")
        table_width = width
        width = cutlass.min(width, vmax)
        cute.arch.sync_threads()

        nrt = (rows + (self.qrows - 1)) // self.qrows
        nch = (width + (BM * self.chunk_tiles - 1)) // (BM * self.chunk_tiles)
        items = nrt * nch
        meta = (
            storage.meta_starts.data_ptr(),
            storage.meta_tot.data_ptr(),
            storage.meta_hi.data_ptr(),
            storage.meta_req.data_ptr(),
        )
        mS = cute.make_tensor(meta[0], cute.make_layout((MAX_ITEMS,)))
        mT = cute.make_tensor(meta[1], cute.make_layout((MAX_ITEMS,)))
        mH = cute.make_tensor(meta[2], cute.make_layout((MAX_ITEMS,)))
        mR = cute.make_tensor(meta[3], cute.make_layout((MAX_ITEMS,)))
        nmine = Int32(0)
        if bid < items:
            nmine = (items - bid + nctas - 1) // nctas
        if nmine <= MAX_ITEMS:
            for li in cutlass.range(warp_idx, nmine, self.threads // 32, unroll=1):
                _, row0, rows_in, c0, c1 = self.item_geometry(bid + li * nctas, nrt, rows, width)
                starts = self.group_starts(mReq, row0, rows_in, lane)
                total = Int32(0)
                hi1 = Int32(0)
                s = Int32(0)
                while s < rows_in:
                    e = self.group_end(starts, s, rows_in)
                    nt, vis = self.group_tiles(mPos, row0, e, c0, c1)
                    if s == 0:
                        hi1 = cutlass.min(vis, c1)
                    total = total + nt
                    s = e
                if lane == 0:
                    mS[li] = starts
                    mT[li] = total
                    mH[li] = hi1
                    mR[li] = Int32(mReq[row0])
        cute.arch.sync_threads()

        if warp_idx >= self.load_warp0:
            self.load_role(
                tidx - 32 * self.load_warp0,
                lane,
                bid,
                nctas,
                items,
                nrt,
                meta,
                sA,
                sB,
                q,
                cache,
                table,
                mReq,
                mPos,
                rows,
                width,
                q_stride_row,
                cache_stride_page,
                cache_stride_token,
                table_stride,
                k_full,
                k_empty,
                q_full,
                q_empty,
            )
        elif warp_idx == self.mma_warp:
            tmem_ptr = cute.arch.retrieve_tmem_ptr(Float32, 16, storage.tmem_holding.ptr)
            self.mma_role(
                mma,
                mma_acc,
                thr,
                sA,
                sB,
                tmem_ptr,
                lane,
                bid,
                nctas,
                items,
                nrt,
                meta,
                mReq,
                mPos,
                rows,
                width,
                k_full,
                k_empty,
                q_full,
                q_empty,
                acc_full,
                acc_empty,
            )
            tmem_users.arrive_and_wait()
            cute.arch.dealloc_tmem(tmem_ptr, self.tmem_cols)
        else:
            tmem_ptr = cute.arch.retrieve_tmem_ptr(Float32, 16, storage.tmem_holding.ptr)
            self.fused_epilogue(
                thr,
                tmem_ptr,
                tidx,
                lane,
                bid,
                nctas,
                items,
                nrt,
                meta,
                mReq,
                mPos,
                storage.vis.data_ptr(),
                scores_base,
                gmax_out,
                rows,
                width,
                table_width,
                scores_stride,
                gmax_stride,
                scale,
                acc_full,
                acc_empty,
            )
            tmem_users.arrive_and_wait()

    @cute.jit
    def item_geometry(self, item: Int32, nrt: Int32, rows: Int32, width: Int32):
        ch = item // nrt
        rt = item - ch * nrt
        row0 = rt * self.qrows
        rows_in = cutlass.min(rows - row0, Int32(self.qrows))
        c0 = ch * (BM * self.chunk_tiles)
        c1 = cutlass.min(c0 + BM * self.chunk_tiles, width)
        return ch, row0, rows_in, c0, c1

    @cute.jit
    def item_meta(self, meta, li: Int32, nmine: Int32, mReq, mPos, row0, rows_in, c0, c1, lane):
        mS = cute.make_tensor(meta[0], cute.make_layout((MAX_ITEMS,)))
        mT = cute.make_tensor(meta[1], cute.make_layout((MAX_ITEMS,)))
        mH = cute.make_tensor(meta[2], cute.make_layout((MAX_ITEMS,)))
        mR = cute.make_tensor(meta[3], cute.make_layout((MAX_ITEMS,)))
        starts = Int64(0)
        total = Int32(0)
        hi1 = Int32(0)
        req1 = Int32(0)
        if nmine <= MAX_ITEMS:
            starts = mS[li]
            total = mT[li]
            hi1 = mH[li]
            req1 = mR[li]
        else:
            starts = self.group_starts(mReq, row0, rows_in, lane)
            s = Int32(0)
            while s < rows_in:
                e = self.group_end(starts, s, rows_in)
                nt, vis = self.group_tiles(mPos, row0, e, c0, c1)
                if s == 0:
                    hi1 = cutlass.min(vis, c1)
                total = total + nt
                s = e
            req1 = Int32(mReq[row0])
        return starts, total, hi1, req1

    @cute.jit
    def group_starts(self, mReq, row0: Int32, rows_in: Int32, lane: Int32):
        starts = Int64(0)
        for half in cutlass.range_constexpr(2):
            j = lane + 32 * half
            flag = cutlass.Boolean(False)
            if j < rows_in:
                if j == 0:
                    flag = True
                else:
                    flag = Int64(mReq[row0 + j]) != Int64(mReq[row0 + j - 1])
            bal = cute.arch.vote_ballot_sync(flag)
            starts = starts | ((Int64(bal) & Int64(0xFFFFFFFF)) << Int64(32 * half))
        return starts

    @cute.jit
    def group_end(self, starts: Int64, s: Int32, rows_in: Int32):
        rest = starts & ~((Int64(2) << Int64(s)) - Int64(1))
        e = rows_in
        if rest != Int64(0):
            low = rest & (Int64(0) - rest)
            m = low - Int64(1)
            e = Int32(cute.arch.popc(Int32(m & Int64(0xFFFFFFFF)))) + Int32(
                cute.arch.popc(Int32(m >> Int64(32)))
            )
        return e

    @cute.jit
    def group_tiles(self, mPos, row0: Int32, e: Int32, c0: Int32, c1: Int32):
        vis = (Int32(mPos[row0 + e - 1]) + 1) // self.cr
        hi = cutlass.min(vis, c1)
        ntiles = Int32(0)
        if hi > c0:
            ntiles = (hi - c0 + (BM - 1)) // BM
        return ntiles, vis

    @cute.kernel
    def kernel(
        self,
        mma: cute.TiledMma,
        mma_acc: cute.TiledMma,
        a_layout: cute.ComposedLayout,
        b_layout: cute.ComposedLayout,
        q: cute.Pointer,
        cache: cute.Pointer,
        table: cute.Pointer,
        pos: cute.Pointer,
        req: cute.Pointer,
        out: cute.Pointer,
        rows: Int32,
        width: Int32,
        q_stride_row: Int32,
        cache_stride_page: Int32,
        cache_stride_token: Int32,
        table_stride: Int32,
        out_stride: Int32,
        scale: Float32,
    ):
        warp_idx = cute.arch.make_warp_uniform(cute.arch.warp_idx())
        tidx, _, _ = cute.arch.thread_idx()
        lane = cute.arch.lane_idx()
        bid, _, _ = cute.arch.block_idx()
        nctas, _, _ = cute.arch.grid_dim()
        mma.set(tcgen05.Field.ACCUMULATE, False)
        mma_acc.set(tcgen05.Field.ACCUMULATE, True)

        smem = SmemAllocator()
        storage = smem.allocate(self.shared_storage)
        k_full = storage.k_full.data_ptr()
        k_empty = storage.k_empty.data_ptr()
        q_full = storage.q_full.data_ptr()
        q_empty = storage.q_empty.data_ptr()
        acc_full = storage.acc_full.data_ptr()
        acc_empty = storage.acc_empty.data_ptr()
        if tidx == 0:
            for i in cutlass.range_constexpr(STAGES):
                cute.arch.mbarrier_init(k_full + i, self.load_threads)
                cute.arch.mbarrier_init(k_empty + i, 1)
            cute.arch.mbarrier_init(q_full, self.load_threads)
            cute.arch.mbarrier_init(q_empty, 1)
            for i in cutlass.range_constexpr(2):
                cute.arch.mbarrier_init(acc_full + i, 1)
                cute.arch.mbarrier_init(acc_empty + i, 32 * self.epi_warps)
        cute.arch.mbarrier_init_fence()

        tmem_users = pipeline.NamedBarrier(barrier_id=1, num_threads=32 * (self.epi_warps + 1))
        if warp_idx == self.mma_warp:
            cute.arch.alloc_tmem(self.tmem_cols, storage.tmem_holding.ptr)
            cute.arch.relinquish_tmem_alloc_permit()
        cute.arch.sync_threads()

        thr = mma.get_slice(0)
        sA = storage.sA.get_tensor(a_layout.outer, swizzle=a_layout.inner)
        sB = storage.sB.get_tensor(b_layout.outer, swizzle=b_layout.inner)
        per_row = cute.make_layout((1 << 30,))
        mReq = cute.make_tensor(req, per_row)
        mPos = cute.make_tensor(pos, per_row)
        sMax = cute.make_tensor(storage.vis.data_ptr(), cute.make_layout((64,)))
        vmax = Int32(0)
        for i in cutlass.range(tidx, rows, self.threads, unroll=4):
            vmax = cutlass.max(vmax, (Int32(mPos[i]) + 1) // self.cr)
        vmax = cute.arch.warp_redux_sync(vmax, "max")
        if lane == 0:
            sMax[warp_idx] = vmax
        cute.arch.sync_threads()
        vmax = Int32(0)
        if lane < self.threads // 32:
            vmax = sMax[lane]
        vmax = cute.arch.warp_redux_sync(vmax, "max")
        table_width = width
        width = cutlass.min(width, vmax)
        cute.arch.sync_threads()

        nrt = (rows + (self.qrows - 1)) // self.qrows
        nch = (width + (BM * self.chunk_tiles - 1)) // (BM * self.chunk_tiles)
        items = nrt * nch
        meta = (
            storage.meta_starts.data_ptr(),
            storage.meta_tot.data_ptr(),
            storage.meta_hi.data_ptr(),
            storage.meta_req.data_ptr(),
        )
        mS = cute.make_tensor(meta[0], cute.make_layout((MAX_ITEMS,)))
        mT = cute.make_tensor(meta[1], cute.make_layout((MAX_ITEMS,)))
        mH = cute.make_tensor(meta[2], cute.make_layout((MAX_ITEMS,)))
        mR = cute.make_tensor(meta[3], cute.make_layout((MAX_ITEMS,)))
        nmine = Int32(0)
        if bid < items:
            nmine = (items - bid + nctas - 1) // nctas
        if nmine <= MAX_ITEMS:
            for li in cutlass.range(warp_idx, nmine, self.threads // 32, unroll=1):
                _, row0, rows_in, c0, c1 = self.item_geometry(bid + li * nctas, nrt, rows, width)
                starts = self.group_starts(mReq, row0, rows_in, lane)
                total = Int32(0)
                hi1 = Int32(0)
                s = Int32(0)
                while s < rows_in:
                    e = self.group_end(starts, s, rows_in)
                    nt, vis = self.group_tiles(mPos, row0, e, c0, c1)
                    if s == 0:
                        hi1 = cutlass.min(vis, c1)
                    total = total + nt
                    s = e
                if lane == 0:
                    mS[li] = starts
                    mT[li] = total
                    mH[li] = hi1
                    mR[li] = Int32(mReq[row0])
        cute.arch.sync_threads()

        if warp_idx >= self.load_warp0:
            self.load_role(
                tidx - 32 * self.load_warp0,
                lane,
                bid,
                nctas,
                items,
                nrt,
                meta,
                sA,
                sB,
                q,
                cache,
                table,
                mReq,
                mPos,
                rows,
                width,
                q_stride_row,
                cache_stride_page,
                cache_stride_token,
                table_stride,
                k_full,
                k_empty,
                q_full,
                q_empty,
            )
        elif warp_idx == self.mma_warp:
            tmem_ptr = cute.arch.retrieve_tmem_ptr(Float32, 16, storage.tmem_holding.ptr)
            self.mma_role(
                mma,
                mma_acc,
                thr,
                sA,
                sB,
                tmem_ptr,
                lane,
                bid,
                nctas,
                items,
                nrt,
                meta,
                mReq,
                mPos,
                rows,
                width,
                k_full,
                k_empty,
                q_full,
                q_empty,
                acc_full,
                acc_empty,
            )
            tmem_users.arrive_and_wait()
            cute.arch.dealloc_tmem(tmem_ptr, self.tmem_cols)
        else:
            tmem_ptr = cute.arch.retrieve_tmem_ptr(Float32, 16, storage.tmem_holding.ptr)
            self.epilogue_role(
                thr,
                tmem_ptr,
                tidx,
                lane,
                bid,
                nctas,
                items,
                nrt,
                meta,
                mReq,
                mPos,
                storage.vis.data_ptr(),
                out,
                rows,
                width,
                table_width,
                out_stride,
                scale,
                acc_full,
                acc_empty,
            )
            tmem_users.arrive_and_wait()

    @cute.jit
    def load_role(
        self,
        lt: Int32,
        lane: Int32,
        bid: Int32,
        nctas: Int32,
        items: Int32,
        nrt: Int32,
        meta,
        sA,
        sB,
        q: cute.Pointer,
        cache: cute.Pointer,
        table: cute.Pointer,
        mReq,
        mPos,
        rows: Int32,
        width: Int32,
        q_stride_row: Int32,
        cache_stride_page: Int32,
        cache_stride_token: Int32,
        table_stride: Int32,
        k_full,
        k_empty,
        q_full,
        q_empty,
    ):
        bn: cutlass.Constexpr = self.bn
        lthr: cutlass.Constexpr = self.load_threads
        atom = cute.make_copy_atom(
            cpasync.CopyG2SOp(cache_mode=cpasync.LoadCacheMode.GLOBAL), E4M3, num_bits_per_copy=128
        )
        sB_c = cute.make_tensor(sB.iterator, cute.make_layout((16, 8, bn), stride=(1, 16, 128)))
        sA_c = cute.make_tensor(
            sA.iterator, cute.make_layout((16, 8, BM, STAGES), stride=(1, 16, 128, BM * 128))
        )
        chunk = lt % 8
        kq = (lt // 8) % KEYS_PER_PAGE
        pgrp = lt // 64
        pstep: cutlass.Constexpr = self.load_warps // 2
        toff = (kq * self.cr + self.cr - 1) * cache_stride_token + chunk * 16
        ring = Int32(0)
        ring_phase = Int32(1)
        q_phase = Int32(1)
        nmine = Int32(0)
        if bid < items:
            nmine = (items - bid + nctas - 1) // nctas
        for li in cutlass.range(0, nmine, 1, unroll=1):
            _, row0, rows_in, c0, c1 = self.item_geometry(bid + li * nctas, nrt, rows, width)
            starts, total, hi1, req1 = self.item_meta(
                meta, li, nmine, mReq, mPos, row0, rows_in, c0, c1, lane
            )
            if total > 0:
                cute.arch.mbarrier_wait(q_empty, q_phase)
                q_phase = q_phase ^ 1
                for it in cutlass.range_constexpr(bn * 8 // lthr):
                    x = lt + lthr * it
                    n = x // 8
                    c = x % 8
                    r = n // HEADS
                    h = n % HEADS
                    if r < rows_in:
                        src = cute.make_tensor(
                            q
                            + cute.assume(
                                Int64(row0 + r) * q_stride_row + h * DIM + c * 16, divby=16
                            ),
                            cute.make_layout((16,)),
                        )
                        cute.copy(atom, src, sB_c[(None, c, n)])
                cute.arch.cp_async_mbarrier_arrive_noinc(q_full)
                s = Int32(0)
                while s < rows_in:
                    e = self.group_end(starts, s, rows_in)
                    nt = total
                    hi = hi1
                    r_id = Int64(req1)
                    if starts != Int64(1):
                        nt, vis = self.group_tiles(mPos, row0, e, c0, c1)
                        hi = cutlass.min(vis, c1)
                        r_id = Int64(mReq[row0 + s])
                    mTable = cute.make_tensor(table, cute.make_layout((1 << 30,)))
                    page_next = self.tile_page(mTable, r_id, table_stride, c0, hi, lane)
                    for j in cutlass.range(0, nt, 1, unroll=1):
                        b0 = c0 + j * BM
                        page = page_next
                        if j + 1 < nt:
                            page_next = self.tile_page(
                                mTable, r_id, table_stride, b0 + BM, hi, lane
                            )
                        cute.arch.mbarrier_wait(k_empty + ring, ring_phase)
                        full = b0 + BM <= hi
                        if full:
                            self.copy_keys(
                                atom, cache, sA_c, page, cache_stride_page, toff, chunk, kq, pgrp, pstep, ring, b0, hi, False
                            )
                        else:
                            self.copy_keys(
                                atom, cache, sA_c, page, cache_stride_page, toff, chunk, kq, pgrp, pstep, ring, b0, hi, True
                            )
                        cute.arch.cp_async_mbarrier_arrive_noinc(k_full + ring)
                        ring = ring + 1
                        if ring == STAGES:
                            ring = Int32(0)
                            ring_phase = ring_phase ^ 1
                    s = e
        for i in cutlass.range_constexpr(STAGES):
            cute.arch.mbarrier_wait(k_empty + ring, ring_phase)
            ring = ring + 1
            if ring == STAGES:
                ring = Int32(0)
                ring_phase = ring_phase ^ 1

    @cute.jit
    def copy_keys(
        self,
        atom,
        cache,
        sA_c,
        page,
        cache_stride_page,
        toff,
        chunk,
        kq,
        pgrp,
        pstep: cutlass.Constexpr,
        ring,
        b0,
        hi,
        bounded: cutlass.Constexpr,
    ):
        for pi in cutlass.range_constexpr(BM // self.kpp // pstep):
            pp = pgrp + pi * pstep
            pg = cute.arch.shuffle_sync(page, offset=pp)
            pbase = Int64(pg) * cache_stride_page
            src = cute.make_tensor(
                cache + cute.assume(pbase + toff, divby=16), cute.make_layout((16,))
            )
            dst = sA_c[(None, chunk, pp * self.kpp + kq, ring)]
            if cutlass.const_expr(bounded):
                if b0 + pp * self.kpp + kq < hi:
                    cute.copy(atom, src, dst)
            else:
                cute.copy(atom, src, dst)

    @cute.jit
    def tile_page(self, mTable, r_id, table_stride: Int32, b0: Int32, hi: Int32, lane: Int32):
        lp0 = (b0 * self.cr + self.cr - 1) // self.tpb
        page = Int32(0)
        if lane < self.pages_per_tile:
            if b0 + lane * self.kpp < hi:
                page = mTable[r_id * table_stride + lp0 + lane]
        return page

    @cute.jit
    def mma_role(
        self,
        mma: cute.TiledMma,
        mma_acc: cute.TiledMma,
        thr,
        sA,
        sB,
        tmem_ptr,
        lane: Int32,
        bid: Int32,
        nctas: Int32,
        items: Int32,
        nrt: Int32,
        meta,
        mReq,
        mPos,
        rows: Int32,
        width: Int32,
        k_full,
        k_empty,
        q_full,
        q_empty,
        acc_full,
        acc_empty,
    ):
        bn: cutlass.Constexpr = self.bn
        tCrA = thr.make_fragment_A(sA)
        tCrB = thr.make_fragment_B(sB)
        tAcc_f = thr.make_fragment_C(thr.partition_shape_C((BM, bn)))
        ring = Int32(0)
        ring_phase = Int32(0)
        q_phase = Int32(0)
        t = Int32(0)
        nmine = Int32(0)
        if bid < items:
            nmine = (items - bid + nctas - 1) // nctas
        for li in cutlass.range(0, nmine, 1, unroll=1):
            _, row0, rows_in, c0, c1 = self.item_geometry(bid + li * nctas, nrt, rows, width)
            starts, total, hi1, req1 = self.item_meta(
                meta, li, nmine, mReq, mPos, row0, rows_in, c0, c1, lane
            )
            if total > 0:
                cute.arch.mbarrier_wait(q_full, q_phase)
                q_phase = q_phase ^ 1
                for j in cutlass.range(0, total, 1, unroll=1):
                    ab = t % 2
                    cute.arch.mbarrier_wait(k_full + ring, ring_phase)
                    cute.arch.mbarrier_wait(acc_empty + ab, ((t // 2) % 2) ^ 1)
                    _fence_after()
                    tAcc = cute.make_tensor(tmem_ptr + ab * bn, tAcc_f.layout)
                    for kb in cutlass.range_constexpr(cute.size(tCrA, mode=[2])):
                        if cutlass.const_expr(kb == 0):
                            cute.gemm(
                                mma, tAcc, tCrA[None, None, kb, ring], tCrB[None, None, kb, 0], tAcc
                            )
                        else:
                            cute.gemm(
                                mma_acc,
                                tAcc,
                                tCrA[None, None, kb, ring],
                                tCrB[None, None, kb, 0],
                                tAcc,
                            )
                    with cute.arch.elect_one():
                        tcgen05.commit(k_empty + ring)
                        tcgen05.commit(acc_full + ab)
                    ring = ring + 1
                    if ring == STAGES:
                        ring = Int32(0)
                        ring_phase = ring_phase ^ 1
                    t = t + 1
                with cute.arch.elect_one():
                    tcgen05.commit(q_empty)

    @cute.jit
    def head_sum(self, v0, v1, v2, v3):
        z = Float32(0.0)
        r0 = cute.arch.fmax(v0, z)
        r1 = cute.arch.fmax(v1, z)
        r2 = cute.arch.fmax(v2, z)
        r3 = cute.arch.fmax(v3, z)
        return (r0 + r1) + (r2 + r3)


    @cute.jit
    def fused_epilogue(
        self,
        thr,
        tmem_ptr,
        tidx: Int32,
        lane: Int32,
        bid: Int32,
        nctas: Int32,
        items: Int32,
        nrt: Int32,
        meta,
        mReq,
        mPos,
        vis_ptr: cute.Pointer,
        scores_base: Int64,
        gmax_out: cute.Pointer,
        rows: Int32,
        width: Int32,
        table_width: Int32,
        scores_stride: Int32,
        gmax_stride: Int32,
        scale: Float32,
        acc_full,
        acc_empty,
    ):
        bn: cutlass.Constexpr = self.bn
        qrows: cutlass.Constexpr = self.qrows
        cols: cutlass.Constexpr = self.epi_cols
        rpc: cutlass.Constexpr = cols // HEADS
        epi_bar = pipeline.NamedBarrier(barrier_id=2, num_threads=32 * self.epi_warps)
        sVis = cute.make_tensor(vis_ptr, cute.make_layout((qrows,)))
        mGmax = cute.make_tensor(gmax_out, cute.make_layout((1 << 30,)))
        tAcc_f = thr.make_fragment_C(thr.partition_shape_C((BM, bn)))
        half = tidx // 128
        tAcc0 = cute.make_tensor(tmem_ptr, tAcc_f.layout)
        tAcc_c = cute.make_tensor(
            tAcc0.iterator, cute.composition(tAcc0.layout, cute.make_layout((BM, cols)))
        )
        cAcc = cute.make_identity_tensor((BM, bn))
        tCcAcc = thr.partition_C(cAcc)
        tCcAcc_c = cute.make_tensor(
            tCcAcc.iterator, cute.composition(tCcAcc.layout, cute.make_layout((BM, cols)))
        )
        load = tcgen05.make_tmem_copy(
            cute.make_copy_atom(tcgen05.copy.Ld32x32bOp(tcgen05.copy.Repetition(cols)), Float32),
            tAcc_c,
        )
        thr_load = load.get_slice(tidx % 128)
        tL = thr_load.partition_S(tAcc_c)
        tLc = thr_load.partition_D(tCcAcc_c)
        m = tLc[0][0]
        sc_row_bytes = Int64(scores_stride) * Int64(4)
        t = Int32(0)
        nmine = Int32(0)
        if bid < items:
            nmine = (items - bid + nctas - 1) // nctas
        for li in cutlass.range(0, nmine, 1, unroll=1):
            ch, row0, rows_in, c0, c1 = self.item_geometry(bid + li * nctas, nrt, rows, width)
            starts, total, hi1, req1 = self.item_meta(
                meta, li, nmine, mReq, mPos, row0, rows_in, c0, c1, lane
            )
            if total > 0:
                min_vis = Int32(0)
                if starts == Int64(1):
                    min_vis = cutlass.min((Int32(mPos[row0]) + 1) // self.cr, table_width)
                whole_tbl = (rows_in == qrows) & (starts == Int64(1)) & (c0 + total * BM <= table_width)
                if (not whole_tbl) | (c0 + total * BM > min_vis):
                    epi_bar.arrive_and_wait()
                    if tidx < qrows:
                        v = Int32(0)
                        if tidx < rows_in:
                            v = cutlass.min((Int32(mPos[row0 + tidx]) + 1) // self.cr, table_width)
                        sVis[tidx] = v
                    epi_bar.arrive_and_wait()
                s = Int32(0)
                while s < rows_in:
                    e = self.group_end(starts, s, rows_in)
                    nt = total
                    if starts != Int64(1):
                        nt, _ = self.group_tiles(mPos, row0, e, c0, c1)
                    rmax = cute.make_rmem_tensor(cute.make_layout((32,)), Float32)
                    rmax.fill(0.0)
                    for j in cutlass.range(0, nt, 1, unroll=1):
                        ab = t % 2
                        b0 = c0 + j * BM
                        b = b0 + m
                        all_vis = whole_tbl & (b0 + BM <= min_vis)
                        cute.arch.mbarrier_wait(acc_full + ab, (t // 2) % 2)
                        _fence_after()
                        for cc in cutlass.range_constexpr(4):
                            rv = cute.make_rmem_tensor(tLc.shape, Float32)
                            col0 = half * (bn // 2) + cc * cols
                            cute.copy(
                                load,
                                cute.make_tensor(tL.iterator + ab * bn + col0, tL.layout),
                                rv,
                            )
                            cute.arch.fence_view_async_tmem_load()
                            if cutlass.const_expr(cc == 3):
                                _fence_before()
                                cute.arch.mbarrier_arrive(acc_empty + ab)
                            r0_loc = cc * rpc
                            r0 = half * 32 + r0_loc
                            base_bytes = scores_base + (Int64(row0) * Int64(scores_stride) + Int64(b)) * Int64(4)
                            if all_vis:
                                for rr in cutlass.range_constexpr(rpc):
                                    val = (
                                        self.head_sum(
                                            rv[HEADS * rr],
                                            rv[HEADS * rr + 1],
                                            rv[HEADS * rr + 2],
                                            rv[HEADS * rr + 3],
                                        )
                                        * scale
                                    )
                                    _stg_f32(base_bytes + Int64(r0 + rr) * sc_row_bytes, val)
                                    rmax[r0_loc + rr] = cute.arch.fmax(rmax[r0_loc + rr], val)
                            else:
                                for rr in cutlass.range_constexpr(rpc):
                                    r = r0 + rr
                                    if r >= s:
                                        if r < e:
                                            if b < sVis[r]:
                                                val = (
                                                    self.head_sum(
                                                        rv[HEADS * rr],
                                                        rv[HEADS * rr + 1],
                                                        rv[HEADS * rr + 2],
                                                        rv[HEADS * rr + 3],
                                                    )
                                                    * scale
                                                )
                                                _stg_f32(base_bytes + Int64(r) * sc_row_bytes, val)
                                                rmax[r0_loc + rr] = cute.arch.fmax(rmax[r0_loc + rr], val)
                        t = t + 1
                    if nt > 0:
                        gcol = ch * BM + m
                        gbase = Int64(row0) * gmax_stride + gcol
                        if whole_tbl:
                            for rr in cutlass.range_constexpr(32):
                                mGmax[gbase + Int64(half * 32 + rr) * gmax_stride] = _f32_to_i32(rmax[rr])
                        else:
                            for rr in cutlass.range_constexpr(32):
                                r = half * 32 + rr
                                if r >= s:
                                    if r < e:
                                        mGmax[gbase + Int64(r) * gmax_stride] = _f32_to_i32(rmax[rr])
                    s = e


class _BoundRadixKernel:
    """1 warp per row (4 warps/CTA = 128 threads): 4-pass 8-bit SMEM radix over gmax[r, :n_g]
    returning the exact 512th largest group max `lo[r]` (or -1 if n_vis <= 512, 0 if n_g < 512)."""

    def __init__(self, chunk_tiles=16):
        self.chunk_tiles = chunk_tiles

    @cute.jit
    def __call__(
        self,
        gmax_ptr: cute.Pointer,
        vis_ptr: cute.Pointer,
        lo_t: cute.Tensor,
        rows: Int32,
        gmax_stride: Int32,
        stream,
    ):
        @cute.struct
        class SharedStorage:
            hist: cute.struct.Align[cute.struct.MemRange[Int32, 4 * 256], 16]

        self.shared_storage = SharedStorage
        grid_x = (rows + 3) // 4
        self.kernel(gmax_ptr, vis_ptr, lo_t.iterator, rows, gmax_stride).launch(
            grid=[grid_x, 1, 1],
            block=[128, 1, 1],
            stream=stream,
        )

    @cute.kernel
    def kernel(
        self,
        gmax_ptr: cute.Pointer,
        vis_ptr: cute.Pointer,
        lo_ptr: cute.Pointer,
        rows: Int32,
        gmax_stride: Int32,
    ):
        tidx, _, _ = cute.arch.thread_idx()
        bid, _, _ = cute.arch.block_idx()
        w = tidx >> 5
        lane = tidx & 31
        r = bid * 4 + w
        smem = SmemAllocator()
        storage = smem.allocate(self.shared_storage)
        sH_ptr = storage.hist.data_ptr()
        sH = cute.make_tensor(sH_ptr, cute.make_layout((4, 256), stride=(256, 1)))
        if r < rows:
            mG = cute.make_tensor(gmax_ptr, cute.make_layout((1 << 30,)))
            mV = cute.make_tensor(vis_ptr, cute.make_layout((1 << 30,)))
            mLo = cute.make_tensor(lo_ptr, cute.make_layout((1 << 30,)))
            n_vis = mV[r]
            if n_vis <= K_TOPK:
                if lane == 0:
                    mLo[r] = Int32(-1)
            else:
                csz: cutlass.Constexpr = BM * self.chunk_tiles
                n_ch = (n_vis + (csz - 1)) // csz
                n_g = cutlass.min(n_ch * BM, gmax_stride)
                if n_g < K_TOPK:
                    if lane == 0:
                        mLo[r] = Int32(0)
                else:
                    gbase = Int64(r) * Int64(gmax_stride)
                    prefix = Int32(0)
                    need = Int32(K_TOPK)
                    for p in cutlass.range_constexpr(4):
                        shift: cutlass.Constexpr = 24 - 8 * p
                        pmask: cutlass.Constexpr = (
                            0 if p == 0 else (-16777216 if p == 1 else (-65536 if p == 2 else -256))
                        )
                        for i in cutlass.range_constexpr(8):
                            sH[w, lane + 32 * i] = Int32(0)
                        cute.arch.sync_warp()
                        idx = lane
                        while idx < n_g:
                            kv = mG[gbase + idx]
                            if (kv & Int32(pmask)) == prefix:
                                b_id = (kv >> Int32(shift)) & Int32(255)
                                cute.arch.atomic_add(sH_ptr + (w * 256 + b_id), Int32(1), scope="cta")
                            idx = idx + 32
                        cute.arch.sync_warp()
                        cum = Int32(0)
                        found = Int32(0)
                        chosen = Int32(0)
                        above_chosen = Int32(0)
                        for c in (7, 6, 5, 4, 3, 2, 1, 0):
                            bin_id = c * 32 + (31 - lane)
                            cnt = sH[w, bin_id]
                            incl = cnt
                            for off in (1, 2, 4, 8, 16):
                                up = cute.arch.shuffle_sync_up(incl, offset=off)
                                if lane >= off:
                                    incl = incl + up
                            ctot = cute.arch.shuffle_sync(incl, offset=31)
                            if found == Int32(0):
                                bal = cute.arch.vote_ballot_sync((cum + incl) >= need)
                                if bal != Int32(0):
                                    hit = _ctz_u32(bal)
                                    chosen = Int32(c * 32 + 31) - hit
                                    above_chosen = cum + cute.arch.shuffle_sync(incl - cnt, offset=hit)
                                    found = Int32(1)
                                cum = cum + ctot
                        prefix = prefix | (chosen << Int32(shift))
                        need = need - above_chosen
                    if lane == 0:
                        mLo[r] = prefix


class _StreamFilterSelectExpandKernel:
    """1 CTA of 256 threads (8 warps) per row — 24.5 KiB SMEM -> 8 CTAs/SM.
    Streams `scores[row, :n_vis]` via 2x-unrolled `ld.global.v4.f32` with an `fmax4 > lo` guard.
    On rare overflow (`sCnt[0] > SMEM_CAND_CAP`), that CTA transparently runs the exact same
    4-pass radix + gather directly over `scores[row, :n_vis]` (zero host sync, zero extra HBM)."""

    def __init__(self, cr=4, out_cols=2051, cand_cap=SMEM_CAND_CAP, sort_topk=False):
        self.cr = cr
        self.out_cols = out_cols
        self.cand_cap = cand_cap
        self.sort_topk = bool(sort_topk)

    @cute.jit
    def __call__(
        self,
        scores_ptr: cute.Pointer,
        lo_ptr: cute.Pointer,
        vis_ptr: cute.Pointer,
        pos_ptr: cute.Pointer,
        seq_ptr: cute.Pointer,
        topk_t: cute.Tensor,
        out_ptr: cute.Pointer,
        rows: Int32,
        scores_stride: Int32,
        out_stride: Int32,
        stream,
    ):
        cap: cutlass.Constexpr = self.cand_cap

        @cute.struct
        class SharedStorage:
            cand_key: cute.struct.Align[cute.struct.MemRange[Int32, cap], 16]
            cand_blk: cute.struct.Align[cute.struct.MemRange[Int32, cap], 16]
            sel: cute.struct.Align[cute.struct.MemRange[Int32, K_TOPK], 16]
            hist: cute.struct.Align[cute.struct.MemRange[Int32, 256], 16]
            cnts: cute.struct.Align[cute.struct.MemRange[Int32, 8], 16]

        self.shared_storage = SharedStorage
        self.kernel(
            scores_ptr.toint(),
            lo_ptr,
            vis_ptr,
            pos_ptr,
            seq_ptr,
            topk_t.iterator,
            out_ptr,
            rows,
            scores_stride,
            out_stride,
        ).launch(
            grid=[rows, 1, 1],
            block=[256, 1, 1],
            stream=stream,
        )

    @cute.jit
    def _radix_scan_desc_w0(self, sH, lane, need):
        cum = Int32(0)
        found = Int32(0)
        chosen = Int32(0)
        above_chosen = Int32(0)
        for c in (7, 6, 5, 4, 3, 2, 1, 0):
            bin_id = c * 32 + (31 - lane)
            cnt = sH[bin_id]
            incl = cnt
            for off in (1, 2, 4, 8, 16):
                up = cute.arch.shuffle_sync_up(incl, offset=off)
                if lane >= off:
                    incl = incl + up
            ctot = cute.arch.shuffle_sync(incl, offset=31)
            if found == Int32(0):
                bal = cute.arch.vote_ballot_sync((cum + incl) >= need)
                if bal != Int32(0):
                    hit = _ctz_u32(bal)
                    chosen = Int32(c * 32 + 31) - hit
                    above_chosen = cum + cute.arch.shuffle_sync(incl - cnt, offset=hit)
                    found = Int32(1)
                cum = cum + ctot
        return chosen, above_chosen

    @cute.kernel
    def kernel(
        self,
        scores_base: Int64,
        lo_ptr: cute.Pointer,
        vis_ptr: cute.Pointer,
        pos_ptr: cute.Pointer,
        seq_ptr: cute.Pointer,
        topk_ptr: cute.Pointer,
        out_ptr: cute.Pointer,
        rows: Int32,
        scores_stride: Int32,
        out_stride: Int32,
    ):
        cap: cutlass.Constexpr = self.cand_cap
        tidx, _, _ = cute.arch.thread_idx()
        r, _, _ = cute.arch.block_idx()
        w = tidx >> 5
        lane = tidx & 31

        smem = SmemAllocator()
        storage = smem.allocate(self.shared_storage)
        sCK = cute.make_tensor(storage.cand_key.data_ptr(), cute.make_layout((cap,)))
        sCB = cute.make_tensor(storage.cand_blk.data_ptr(), cute.make_layout((cap,)))
        sSel = cute.make_tensor(storage.sel.data_ptr(), cute.make_layout((K_TOPK,)))
        sH_ptr = storage.hist.data_ptr()
        sH = cute.make_tensor(sH_ptr, cute.make_layout((256,)))
        sCnt_ptr = storage.cnts.data_ptr()
        sCnt = cute.make_tensor(sCnt_ptr, cute.make_layout((8,)))

        mLo = cute.make_tensor(lo_ptr, cute.make_layout((1 << 30,)))
        mVis = cute.make_tensor(vis_ptr, cute.make_layout((1 << 30,)))
        mPos = cute.make_tensor(pos_ptr, cute.make_layout((1 << 30,)))
        mSeq = cute.make_tensor(seq_ptr, cute.make_layout((1 << 30,)))
        mTopk = cute.make_tensor(topk_ptr, cute.make_layout((1 << 30,)))
        mOut = cute.make_tensor(out_ptr, cute.make_layout((1 << 30,)))

        n_vis = mVis[r]
        vis_tok = Int32(mPos[r]) + Int32(1)
        seqlen = Int32(mSeq[r])
        taken = cutlass.min(n_vis, Int32(K_TOPK))
        row_tk = Int64(r) * Int64(K_TOPK)
        row_out = Int64(r) * Int64(out_stride)
        mask_below = (Int32(1) << lane) - Int32(1)

        if n_vis <= K_TOPK:
            for i in cutlass.range_constexpr(2):
                c = tidx + 256 * i
                mTopk[row_tk + c] = Int32(cutlass.select_(c < n_vis, c, Int32(-1)))
            for i in cutlass.range_constexpr(8):
                col = tidx + 256 * i
                c = col >> 2
                mOut[row_out + col] = Int32(cutlass.select_(c < n_vis, col, Int32(-1)))
            if tidx < 3:
                mOut[row_out + Int64(2048 + tidx)] = Int32(-1)
            cute.arch.sync_threads()
            tail_start = (vis_tok // self.cr) * self.cr
            tail_count = vis_tok - tail_start
            tpos = taken * 4
            if tidx < 3:
                col = tpos + tidx
                if col < self.out_cols:
                    val = Int32(-1)
                    if tidx < tail_count:
                        if tail_start + tidx < seqlen:
                            val = tail_start + tidx
                    mOut[row_out + col] = val
        else:
            if tidx < 8:
                sCnt[tidx] = Int32(0)
            cute.arch.sync_threads()

            lo_r = mLo[r]
            lo_f = _i32_to_f32(lo_r)
            row_sc_bytes = scores_base + Int64(r) * Int64(scores_stride) * Int64(4)

            n_vis4 = n_vis & ~Int32(3)
            if tidx < (n_vis - n_vis4):
                b = n_vis - Int32(1) - tidx
                v = _ldg_f32(row_sc_bytes + Int64(b) * Int64(4))
                if v > lo_f:
                    slot = cute.arch.atomic_add(sCnt_ptr + 0, Int32(1), scope="cta")
                    if slot < cap:
                        sCK[slot] = _f32_to_i32(v)
                        sCB[slot] = b

            n_chunks = (n_vis4 + Int32(1023)) >> 10
            ch = Int32(0)
            while ch + Int32(1) < n_chunks:
                b0 = ch * Int32(1024) + tidx * Int32(4)
                b1 = b0 + Int32(1024)
                v0, v1, v2, v3 = _ldg_v4_f32(row_sc_bytes + Int64(b0) * Int64(4))
                has1 = b1 < n_vis4
                u0 = Float32(-1.0)
                u1 = Float32(-1.0)
                u2 = Float32(-1.0)
                u3 = Float32(-1.0)
                if has1:
                    u0, u1, u2, u3 = _ldg_v4_f32(row_sc_bytes + Int64(b1) * Int64(4))
                mx0 = cute.arch.fmax(cute.arch.fmax(v0, v1), cute.arch.fmax(v2, v3))
                if mx0 > lo_f:
                    if v0 > lo_f:
                        slot = cute.arch.atomic_add(sCnt_ptr + 0, Int32(1), scope="cta")
                        if slot < cap:
                            sCK[slot] = _f32_to_i32(v0)
                            sCB[slot] = b0
                    if v1 > lo_f:
                        slot = cute.arch.atomic_add(sCnt_ptr + 0, Int32(1), scope="cta")
                        if slot < cap:
                            sCK[slot] = _f32_to_i32(v1)
                            sCB[slot] = b0 + Int32(1)
                    if v2 > lo_f:
                        slot = cute.arch.atomic_add(sCnt_ptr + 0, Int32(1), scope="cta")
                        if slot < cap:
                            sCK[slot] = _f32_to_i32(v2)
                            sCB[slot] = b0 + Int32(2)
                    if v3 > lo_f:
                        slot = cute.arch.atomic_add(sCnt_ptr + 0, Int32(1), scope="cta")
                        if slot < cap:
                            sCK[slot] = _f32_to_i32(v3)
                            sCB[slot] = b0 + Int32(3)
                if has1:
                    mx1 = cute.arch.fmax(cute.arch.fmax(u0, u1), cute.arch.fmax(u2, u3))
                    if mx1 > lo_f:
                        if u0 > lo_f:
                            slot = cute.arch.atomic_add(sCnt_ptr + 0, Int32(1), scope="cta")
                            if slot < cap:
                                sCK[slot] = _f32_to_i32(u0)
                                sCB[slot] = b1
                        if u1 > lo_f:
                            slot = cute.arch.atomic_add(sCnt_ptr + 0, Int32(1), scope="cta")
                            if slot < cap:
                                sCK[slot] = _f32_to_i32(u1)
                                sCB[slot] = b1 + Int32(1)
                        if u2 > lo_f:
                            slot = cute.arch.atomic_add(sCnt_ptr + 0, Int32(1), scope="cta")
                            if slot < cap:
                                sCK[slot] = _f32_to_i32(u2)
                                sCB[slot] = b1 + Int32(2)
                        if u3 > lo_f:
                            slot = cute.arch.atomic_add(sCnt_ptr + 0, Int32(1), scope="cta")
                            if slot < cap:
                                sCK[slot] = _f32_to_i32(u3)
                                sCB[slot] = b1 + Int32(3)
                ch = ch + Int32(2)
            if ch < n_chunks:
                b0 = ch * Int32(1024) + tidx * Int32(4)
                if b0 < n_vis4:
                    v0, v1, v2, v3 = _ldg_v4_f32(row_sc_bytes + Int64(b0) * Int64(4))
                    mx0 = cute.arch.fmax(cute.arch.fmax(v0, v1), cute.arch.fmax(v2, v3))
                    if mx0 > lo_f:
                        if v0 > lo_f:
                            slot = cute.arch.atomic_add(sCnt_ptr + 0, Int32(1), scope="cta")
                            if slot < cap:
                                sCK[slot] = _f32_to_i32(v0)
                                sCB[slot] = b0
                        if v1 > lo_f:
                            slot = cute.arch.atomic_add(sCnt_ptr + 0, Int32(1), scope="cta")
                            if slot < cap:
                                sCK[slot] = _f32_to_i32(v1)
                                sCB[slot] = b0 + Int32(1)
                        if v2 > lo_f:
                            slot = cute.arch.atomic_add(sCnt_ptr + 0, Int32(1), scope="cta")
                            if slot < cap:
                                sCK[slot] = _f32_to_i32(v2)
                                sCB[slot] = b0 + Int32(2)
                        if v3 > lo_f:
                            slot = cute.arch.atomic_add(sCnt_ptr + 0, Int32(1), scope="cta")
                            if slot < cap:
                                sCK[slot] = _f32_to_i32(v3)
                                sCB[slot] = b0 + Int32(3)

            cute.arch.sync_threads()
            raw_ac = sCnt[0]
            if raw_ac > Int32(cap):
                # Exact CTA-local global fallback (zero host sync, zero extra memory):
                # 4-pass 8-bit descending radix over all scores[r, :n_vis] with v > lo_f.
                prefix = Int32(0)
                need = Int32(K_TOPK)
                for p in cutlass.range_constexpr(4):
                    shift: cutlass.Constexpr = 24 - 8 * p
                    pmask: cutlass.Constexpr = (
                        0 if p == 0 else (-16777216 if p == 1 else (-65536 if p == 2 else -256))
                    )
                    sH[tidx] = Int32(0)
                    cute.arch.sync_threads()
                    idx = tidx
                    while idx < n_vis:
                        v = _ldg_f32(row_sc_bytes + Int64(idx) * Int64(4))
                        if v > lo_f:
                            kv = _f32_to_i32(v)
                            if (kv & Int32(pmask)) == prefix:
                                cute.arch.atomic_add(
                                    sH_ptr + ((kv >> Int32(shift)) & Int32(255)),
                                    Int32(1),
                                    scope="cta",
                                )
                        idx = idx + Int32(256)
                    cute.arch.sync_threads()
                    if w == Int32(0):
                        chosen, above_chosen = self._radix_scan_desc_w0(sH, lane, need)
                        if lane == Int32(0):
                            sCnt[2] = chosen
                            sCnt[3] = above_chosen
                    cute.arch.sync_threads()
                    prefix = prefix | (sCnt[2] << Int32(shift))
                    need = need - sCnt[3]
                k_star = prefix
                max_tie = Int32(-1)
                idx = tidx
                while idx < n_vis:
                    v = _ldg_f32(row_sc_bytes + Int64(idx) * Int64(4))
                    kv = _f32_to_i32(v)
                    if kv > k_star:
                        ps = cute.arch.atomic_add(sCnt_ptr + 4, Int32(1), scope="cta")
                        if ps < K_TOPK:
                            sSel[ps] = idx
                    elif kv == k_star:
                        max_tie = cutlass.max(max_tie, idx)
                    idx = idx + Int32(256)
                cute.arch.sync_threads()
                out_pos = sCnt[4]
                need_tie = Int32(K_TOPK) - out_pos
                if need_tie == Int32(1):
                    wm = cute.arch.warp_redux_sync(max_tie, "max")
                    if lane == Int32(0):
                        sH[w] = wm
                    cute.arch.sync_threads()
                    if tidx == Int32(0):
                        best = sH[0]
                        for ww in cutlass.range_constexpr(1, 8):
                            best = cutlass.max(best, sH[ww])
                        sSel[out_pos] = best
                    cute.arch.sync_threads()
                elif need_tie > Int32(1):
                    # Walk chunks descending to collect at least need_tie highest-blk ties into sCB
                    ch = ((n_vis + Int32(255)) >> 8) - Int32(1)
                    while ch >= Int32(0):
                        if sCnt[1] < need_tie:
                            idx = ch * Int32(256) + tidx
                            if idx < n_vis:
                                kv = _f32_to_i32(_ldg_f32(row_sc_bytes + Int64(idx) * Int64(4)))
                                if kv == k_star:
                                    ts = cute.arch.atomic_add(sCnt_ptr + 1, Int32(1), scope="cta")
                                    if ts < cap:
                                        sCB[ts] = idx
                        cute.arch.sync_threads()
                        ch = ch - Int32(1)
                    tc = cutlass.min(sCnt[1], Int32(cap))
                    b_pref = Int32(0)
                    b_need = need_tie
                    for p in cutlass.range_constexpr(3):
                        shift: cutlass.Constexpr = 16 - 8 * p
                        pmask: cutlass.Constexpr = 0 if p == 0 else (-65536 if p == 1 else -256)
                        sH[tidx] = Int32(0)
                        cute.arch.sync_threads()
                        idx = tidx
                        while idx < tc:
                            blk = sCB[idx]
                            if (blk & Int32(pmask)) == b_pref:
                                cute.arch.atomic_add(
                                    sH_ptr + ((blk >> Int32(shift)) & Int32(255)),
                                    Int32(1),
                                    scope="cta",
                                )
                            idx = idx + Int32(256)
                        cute.arch.sync_threads()
                        if w == Int32(0):
                            chosen, above_chosen = self._radix_scan_desc_w0(sH, lane, b_need)
                            if lane == Int32(0):
                                sCnt[2] = chosen
                                sCnt[3] = above_chosen
                        cute.arch.sync_threads()
                        b_pref = b_pref | (sCnt[2] << Int32(shift))
                        b_need = b_need - sCnt[3]
                    b_star = b_pref
                    idx = tidx
                    while idx < tc:
                        blk = sCB[idx]
                        if blk >= b_star:
                            ps = cute.arch.atomic_add(sCnt_ptr + 4, Int32(1), scope="cta")
                            if ps < K_TOPK:
                                sSel[ps] = blk
                        idx = idx + Int32(256)
                    cute.arch.sync_threads()
            elif raw_ac > K_TOPK:
                ac = raw_ac
                prefix = Int32(0)
                need = Int32(K_TOPK)
                for p in cutlass.range_constexpr(4):
                    shift: cutlass.Constexpr = 24 - 8 * p
                    pmask: cutlass.Constexpr = (
                        0 if p == 0 else (-16777216 if p == 1 else (-65536 if p == 2 else -256))
                    )
                    sH[tidx] = Int32(0)
                    cute.arch.sync_threads()
                    idx = tidx
                    while idx < ac:
                        kv = sCK[idx]
                        if (kv & Int32(pmask)) == prefix:
                            cute.arch.atomic_add(
                                sH_ptr + ((kv >> Int32(shift)) & Int32(255)),
                                Int32(1),
                                scope="cta",
                            )
                        idx = idx + Int32(256)
                    cute.arch.sync_threads()
                    if w == Int32(0):
                        chosen, above_chosen = self._radix_scan_desc_w0(sH, lane, need)
                        if lane == Int32(0):
                            sCnt[2] = chosen
                            sCnt[3] = above_chosen
                    cute.arch.sync_threads()
                    prefix = prefix | (sCnt[2] << Int32(shift))
                    need = need - sCnt[3]
                k_star = prefix

                max_tie = Int32(-1)
                idx = tidx
                while idx < ac:
                    kv = sCK[idx]
                    blk = sCB[idx]
                    if kv > k_star:
                        ps = cute.arch.atomic_add(sCnt_ptr + 4, Int32(1), scope="cta")
                        if ps < K_TOPK:
                            sSel[ps] = blk
                    if kv == k_star:
                        max_tie = cutlass.max(max_tie, blk)
                    idx = idx + Int32(256)
                cute.arch.sync_threads()
                out_pos = sCnt[4]
                need_tie = Int32(K_TOPK) - out_pos
                if need_tie == Int32(1):
                    wm = cute.arch.warp_redux_sync(max_tie, "max")
                    if lane == Int32(0):
                        sH[w] = wm
                    cute.arch.sync_threads()
                    if tidx == Int32(0):
                        best = sH[0]
                        for ww in cutlass.range_constexpr(1, 8):
                            best = cutlass.max(best, sH[ww])
                        sSel[out_pos] = best
                    cute.arch.sync_threads()
                elif need_tie > Int32(1):
                    b_pref = Int32(0)
                    b_need = need_tie
                    for p in cutlass.range_constexpr(3):
                        shift: cutlass.Constexpr = 16 - 8 * p
                        pmask: cutlass.Constexpr = 0 if p == 0 else (-65536 if p == 1 else -256)
                        sH[tidx] = Int32(0)
                        cute.arch.sync_threads()
                        idx = tidx
                        while idx < ac:
                            if sCK[idx] == k_star:
                                blk = sCB[idx]
                                if (blk & Int32(pmask)) == b_pref:
                                    cute.arch.atomic_add(
                                        sH_ptr + ((blk >> Int32(shift)) & Int32(255)),
                                        Int32(1),
                                        scope="cta",
                                    )
                            idx = idx + Int32(256)
                        cute.arch.sync_threads()
                        if w == Int32(0):
                            chosen, above_chosen = self._radix_scan_desc_w0(sH, lane, b_need)
                            if lane == Int32(0):
                                sCnt[2] = chosen
                                sCnt[3] = above_chosen
                        cute.arch.sync_threads()
                        b_pref = b_pref | (sCnt[2] << Int32(shift))
                        b_need = b_need - sCnt[3]
                    b_star = b_pref
                    idx = tidx
                    while idx < ac:
                        blk = sCB[idx]
                        if (sCK[idx] == k_star) & (blk >= b_star):
                            ps = cute.arch.atomic_add(sCnt_ptr + 4, Int32(1), scope="cta")
                            if ps < K_TOPK:
                                sSel[ps] = blk
                        idx = idx + Int32(256)
                    cute.arch.sync_threads()
            else:
                ac = raw_ac
                idx = tidx
                while idx < ac:
                    sSel[idx] = sCB[idx]
                    idx = idx + Int32(256)
                cute.arch.sync_threads()
                out_pos = ac
                need_tie = Int32(K_TOPK) - out_pos
                if need_tie > Int32(0):
                    if lo_r > Int32(0):
                        if tidx < (n_vis - n_vis4):
                            b = n_vis - Int32(1) - tidx
                            v = _ldg_f32(row_sc_bytes + Int64(b) * Int64(4))
                            if v == lo_f:
                                ts = cute.arch.atomic_add(sCnt_ptr + 1, Int32(1), scope="cta")
                                if ts < cap:
                                    sCB[ts] = b
                        cute.arch.sync_threads()
                        ch = n_chunks - Int32(1)
                        while ch >= Int32(0):
                            if sCnt[1] < need_tie:
                                b0 = ch * Int32(1024) + tidx * Int32(4)
                                if b0 < n_vis4:
                                    v0, v1, v2, v3 = _ldg_v4_f32(row_sc_bytes + Int64(b0) * Int64(4))
                                    if v3 == lo_f:
                                        ts = cute.arch.atomic_add(sCnt_ptr + 1, Int32(1), scope="cta")
                                        if ts < cap:
                                            sCB[ts] = b0 + Int32(3)
                                    if v2 == lo_f:
                                        ts = cute.arch.atomic_add(sCnt_ptr + 1, Int32(1), scope="cta")
                                        if ts < cap:
                                            sCB[ts] = b0 + Int32(2)
                                    if v1 == lo_f:
                                        ts = cute.arch.atomic_add(sCnt_ptr + 1, Int32(1), scope="cta")
                                        if ts < cap:
                                            sCB[ts] = b0 + Int32(1)
                                    if v0 == lo_f:
                                        ts = cute.arch.atomic_add(sCnt_ptr + 1, Int32(1), scope="cta")
                                        if ts < cap:
                                            sCB[ts] = b0
                            cute.arch.sync_threads()
                            ch = ch - Int32(1)
                        tc = cutlass.min(sCnt[1], Int32(cap))
                        b_pref = Int32(0)
                        b_need = need_tie
                        for p in cutlass.range_constexpr(3):
                            shift: cutlass.Constexpr = 16 - 8 * p
                            pmask: cutlass.Constexpr = 0 if p == 0 else (-65536 if p == 1 else -256)
                            sH[tidx] = Int32(0)
                            cute.arch.sync_threads()
                            idx = tidx
                            while idx < tc:
                                blk = sCB[idx]
                                if (blk & Int32(pmask)) == b_pref:
                                    cute.arch.atomic_add(
                                        sH_ptr + ((blk >> Int32(shift)) & Int32(255)),
                                        Int32(1),
                                        scope="cta",
                                    )
                                idx = idx + Int32(256)
                            cute.arch.sync_threads()
                            if w == Int32(0):
                                chosen, above_chosen = self._radix_scan_desc_w0(sH, lane, b_need)
                                if lane == Int32(0):
                                    sCnt[2] = chosen
                                    sCnt[3] = above_chosen
                            cute.arch.sync_threads()
                            b_pref = b_pref | (sCnt[2] << Int32(shift))
                            b_need = b_need - sCnt[3]
                        b_star = b_pref
                        idx = tidx
                        while idx < tc:
                            blk = sCB[idx]
                            if blk >= b_star:
                                ps = out_pos + cute.arch.atomic_add(
                                    sCnt_ptr + 4, Int32(1), scope="cta"
                                )
                                if ps < K_TOPK:
                                    sSel[ps] = blk
                            idx = idx + Int32(256)
                        cute.arch.sync_threads()
                    else:
                        if ac == Int32(0):
                            for i in cutlass.range_constexpr(2):
                                c = tidx + 256 * i
                                sSel[c] = n_vis - Int32(K_TOPK) + c
                            cute.arch.sync_threads()
                        else:
                            b_hi = n_vis - Int32(1)
                            while out_pos < K_TOPK:
                                cand = b_hi - tidx
                                ok = cutlass.Boolean(cand >= Int32(0))
                                if ok:
                                    for k in cutlass.range(0, ac, 1):
                                        if sSel[k] == cand:
                                            ok = cutlass.Boolean(False)
                                bal = cute.arch.vote_ballot_sync(ok)
                                if lane == Int32(0):
                                    sH[w] = cute.arch.popc(bal)
                                cute.arch.sync_threads()
                                woff = Int32(0)
                                tot = Int32(0)
                                for ww in cutlass.range_constexpr(8):
                                    if ww < w:
                                        woff = woff + sH[ww]
                                    tot = tot + sH[ww]
                                if ok:
                                    ps = out_pos + woff + cute.arch.popc(bal & mask_below)
                                    if ps < K_TOPK:
                                        sSel[ps] = cand
                                out_pos = out_pos + tot
                                b_hi = b_hi - Int32(256)
                                cute.arch.sync_threads()

            cute.arch.sync_threads()
            if cutlass.const_expr(self.sort_topk):
                for stage in cutlass.range_constexpr(9):
                    k_len: cutlass.Constexpr = 1 << (stage + 1)
                    for sub in cutlass.range_constexpr(stage + 1):
                        j_step: cutlass.Constexpr = 1 << (stage - sub)
                        lo_i = ((tidx // j_step) * (2 * j_step)) + (tidx % j_step)
                        hi_i = lo_i + j_step
                        asc = (lo_i & k_len) == Int32(0)
                        a = sSel[lo_i]
                        b = sSel[hi_i]
                        swap = (a > b) if asc else (a < b)
                        if swap:
                            sSel[lo_i] = b
                            sSel[hi_i] = a
                        if cutlass.const_expr(j_step >= 64 or (stage >= 5 and sub == stage)):
                            cute.arch.sync_threads()
                        else:
                            cute.arch.sync_warp()

            for i in cutlass.range_constexpr(2):
                c = tidx + 256 * i
                mTopk[row_tk + c] = sSel[c]
            for i in cutlass.range_constexpr(8):
                col = tidx + 256 * i
                b = sSel[col >> 2]
                mOut[row_out + col] = (b << 2) + (col & 3)
            tail_start = (vis_tok // self.cr) * self.cr
            tail_count = vis_tok - tail_start
            if tidx < 3:
                val = Int32(-1)
                if tidx < tail_count:
                    if tail_start + tidx < seqlen:
                        val = tail_start + tidx
                mOut[row_out + Int64(2048 + tidx)] = val


_C_K1: dict = {}
_C_K2: dict = {}
_C_K3: dict = {}
_SMS: dict = {}
_INDEX = {torch.int32: Int32, torch.int64: Int64}


def _compile_k1(tpb, cr, chunk_tiles, load_warps, pos_dtype, req_dtype, scores_t):
    key = (tpb, cr, chunk_tiles, load_warps, pos_dtype, req_dtype)
    fn = _C_K1.get(key)
    if fn is None:
        gm = cute.AddressSpace.gmem
        fn = _C_K1[key] = cute.compile(
            _IndexTableAndGmaxKernel(
                tokens_per_block=tpb,
                compress_ratio=cr,
                chunk_tiles=chunk_tiles,
                load_warps=load_warps,
            ),
            make_ptr(E4M3, 16 * 1024, gm, assumed_align=16),
            make_ptr(E4M3, 16 * 1024, gm, assumed_align=16),
            make_ptr(Int32, 16 * 1024, gm, assumed_align=4),
            make_ptr(_INDEX[pos_dtype], 16 * 1024, gm, assumed_align=4),
            make_ptr(_INDEX[req_dtype], 16 * 1024, gm, assumed_align=4),
            from_dlpack(scores_t, assumed_align=16).mark_layout_dynamic(leading_dim=1),
            make_ptr(Int32, 16 * 1024, gm, assumed_align=16),
            1,
            1,
            16,
            16,
            16,
            8,
            16,
            16,
            1.0,
            1,
            cute.runtime.make_fake_stream(use_tvm_ffi_env_stream=True),
            options="--enable-tvm-ffi",
        )
    return fn


def _compile_k2(chunk_tiles, lo_t):
    fn = _C_K2.get(chunk_tiles)
    if fn is None:
        gm = cute.AddressSpace.gmem
        fn = _C_K2[chunk_tiles] = cute.compile(
            _BoundRadixKernel(chunk_tiles=chunk_tiles),
            make_ptr(Int32, 16 * 1024, gm, assumed_align=16),
            make_ptr(Int32, 16 * 1024, gm, assumed_align=4),
            from_dlpack(lo_t, assumed_align=4).mark_layout_dynamic(leading_dim=0),
            1,
            128,
            cute.runtime.make_fake_stream(use_tvm_ffi_env_stream=True),
            options="--enable-tvm-ffi",
        )
    return fn


def _compile_k3(cr, out_cols, pos_dtype, seq_dtype, topk_t, cand_cap=SMEM_CAND_CAP, sort_topk=False):
    key = (cr, out_cols, pos_dtype, seq_dtype, cand_cap, bool(sort_topk))
    fn = _C_K3.get(key)
    if fn is None:
        gm = cute.AddressSpace.gmem
        fn = _C_K3[key] = cute.compile(
            _StreamFilterSelectExpandKernel(
                cr=cr, out_cols=out_cols, cand_cap=cand_cap, sort_topk=bool(sort_topk)
            ),
            make_ptr(Float32, 16 * 1024, gm, assumed_align=16),
            make_ptr(Int32, 16 * 1024, gm, assumed_align=4),
            make_ptr(Int32, 16 * 1024, gm, assumed_align=4),
            make_ptr(_INDEX[pos_dtype], 16 * 1024, gm, assumed_align=4),
            make_ptr(_INDEX[seq_dtype], 16 * 1024, gm, assumed_align=4),
            from_dlpack(topk_t, assumed_align=16).mark_layout_dynamic(leading_dim=1),
            make_ptr(Int32, 16 * 1024, gm, assumed_align=4),
            1,
            16,
            2051,
            cute.runtime.make_fake_stream(use_tvm_ffi_env_stream=True),
            options="--enable-tvm-ffi",
        )
    return fn


def qsa_index_topk_hybrid_cute_supports(
    q: torch.Tensor,
    index_cache: torch.Tensor,
    block_table: torch.Tensor,
    tokens_per_block: int,
    compress_ratio: int,
    token_topk: int,
    selected: torch.Tensor,
) -> bool:
    """Whether `qsa_index_topk_hybrid_cute` serves this SM10x e4m3 context-index geometry."""
    if not q.is_cuda or q.ndim != 3 or q.shape[0] < 256:
        return False
    if q.shape[1] != HEADS or q.shape[2] != DIM:
        return False
    if tokens_per_block != 32 or compress_ratio != 4 or token_topk != 2048:
        return False
    if index_cache.ndim != 4 or index_cache.shape[2] != 1 or index_cache.shape[3] != DIM:
        return False
    if index_cache.dtype != torch.bfloat16 or index_cache.stride(3) != 1:
        return False
    if block_table.ndim != 2 or block_table.dtype != torch.int32 or block_table.stride(1) != 1:
        return False
    if selected.ndim != 2 or selected.dtype != torch.int32 or selected.stride(1) != 1:
        return False
    if selected.shape[1] != token_topk + compress_ratio - 1:
        return False
    cap = torch.cuda.get_device_capability(q.device)
    return cap[0] == 10


def qsa_index_topk_hybrid_cute(
    q: torch.Tensor,
    index_cache: torch.Tensor,
    block_table: torch.Tensor,
    query_positions: torch.Tensor,
    request_indices: torch.Tensor,
    visible_blocks: torch.Tensor,
    seq_lens_q: torch.Tensor,
    topk_indices: torch.Tensor,
    selected_tokens: torch.Tensor,
    tokens_per_block: int = 32,
    compress_ratio: int = 4,
    *,
    live_cols: int | None = None,
    chunk_tiles: int = 16,
    load_warps: int = 4,
    cand_cap: int = SMEM_CAND_CAP,
    sort_topk: bool = False,
) -> None:
    """Fused 1-sweep CuTe DSL context index scoring + top-512 selection + 4x token expansion."""
    rows = q.shape[0]
    if rows == 0:
        return
    max_blocks = block_table.shape[1] * tokens_per_block // compress_ratio
    width = max_blocks if live_cols is None or live_cols <= 0 else min(max_blocks, int(live_cols))
    if chunk_tiles == 16 and width <= 8192:
        chunk_tiles = 4
    s_stride = ((width + 3) // 4) * 4
    nch = max(1, -(-width // (BM * chunk_tiles)))
    gcols = nch * BM

    q8 = q.to(torch.float8_e4m3fn).contiguous()
    cache8 = index_cache.view(torch.float8_e4m3fn)
    pos_c = query_positions.contiguous()
    req_c = request_indices.contiguous()
    vis_c = visible_blocks.contiguous()
    seq_c = seq_lens_q.contiguous()
    scores = torch.empty((rows, s_stride), dtype=torch.float32, device=q.device)
    gmax = torch.empty((rows, gcols), dtype=torch.int32, device=q.device)
    lo = torch.empty((rows,), dtype=torch.int32, device=q.device)

    dev = q.device.index if q.device.index is not None else 0
    sms = _SMS.get(dev)
    if sms is None:
        sms = _SMS[dev] = torch.cuda.get_device_properties(dev).multi_processor_count

    fn1 = _compile_k1(
        tokens_per_block, compress_ratio, chunk_tiles, load_warps, pos_c.dtype, req_c.dtype, scores
    )
    items = -(-rows // 64) * nch
    fn1(
        q8.data_ptr(),
        cache8.data_ptr(),
        block_table.data_ptr(),
        pos_c.data_ptr(),
        req_c.data_ptr(),
        scores,
        gmax.data_ptr(),
        rows,
        width,
        q8.stride(0),
        cache8.stride(0),
        cache8.stride(1),
        block_table.stride(0),
        scores.stride(0),
        gmax.stride(0),
        float(q.shape[2] ** -0.5),
        max(1, min(items, sms)),
    )
    fn2 = _compile_k2(chunk_tiles, lo)
    fn2(gmax.data_ptr(), vis_c.data_ptr(), lo, rows, gmax.stride(0))
    del gmax
    fn3 = _compile_k3(
        compress_ratio,
        selected_tokens.shape[1],
        pos_c.dtype,
        seq_c.dtype,
        topk_indices,
        cand_cap,
        sort_topk,
    )
    fn3(
        scores.data_ptr(),
        lo.data_ptr(),
        vis_c.data_ptr(),
        pos_c.data_ptr(),
        seq_c.data_ptr(),
        topk_indices,
        selected_tokens.data_ptr(),
        rows,
        scores.stride(0),
        selected_tokens.stride(0),
    )
