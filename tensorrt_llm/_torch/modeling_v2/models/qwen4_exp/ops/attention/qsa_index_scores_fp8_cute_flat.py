# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Flat-grid high-occupancy CuTe DSL FP8 index scorer (opt-in via TRTLLM_QWEN4_EXP_INDEX_CUTE_FLAT=1).

Bitwise-identical (max_diff = 0.0) replacement for the flat Triton index scorer at rpr=4:
- Coalesced page-table loads (`s_pg[8]`) and 3-stage `cp.async.cg.shared.global` L2-streaming ring.
- Optional early PDL anchor prefetch before `griddepcontrol_wait()`.
- Serves up to 128 request groups at rpr=4.
"""

from __future__ import annotations

import os

import cuda.bindings.driver as cuda
import cutlass
import cutlass.cute as cute
import torch
from cutlass import Float32, Int32, Int64, const_expr
from cutlass._mlir.dialects import llvm
from cutlass.cutlass_dsl import T, dsl_user_op

HEAD_DIM = 128
K_LD = 128


@dsl_user_op
def _ldg1(addr: Int64, *, loc=None, ip=None) -> Int32:
    # Coherent ld.global (not ld.global.nc) so post-PDL-wait reads of freshly
    # written q_base stay ordered behind griddepcontrol.wait and bypass the
    # non-coherent read-only cache.
    return Int32(
        llvm.inline_asm(
            T.i32(),
            [addr.ir_value(loc=loc, ip=ip)],
            "ld.global.u32 $0, [$1];",
            "=r,l",
            has_side_effects=True,
            is_align_stack=False,
            asm_dialect=llvm.AsmDialect.AD_ATT,
            loc=loc,
            ip=ip,
        )
    )


@dsl_user_op
def _lds1(saddr: Int32, *, loc=None, ip=None) -> Int32:
    return Int32(
        llvm.inline_asm(
            T.i32(),
            [saddr.ir_value(loc=loc, ip=ip)],
            "ld.shared.u32 $0, [$1];",
            "=r,r",
            has_side_effects=True,
            is_align_stack=False,
            asm_dialect=llvm.AsmDialect.AD_ATT,
            loc=loc,
            ip=ip,
        )
    )


@dsl_user_op
def _sts1(saddr: Int32, v: Int32, *, loc=None, ip=None) -> None:
    llvm.inline_asm(
        None,
        [saddr.ir_value(loc=loc, ip=ip), v.ir_value(loc=loc, ip=ip)],
        "st.shared.u32 [$0], $1;",
        "r,r",
        has_side_effects=True,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )


@dsl_user_op
def _stg2f(addr: Int64, a: Float32, b: Float32, *, loc=None, ip=None) -> None:
    llvm.inline_asm(
        None,
        [addr.ir_value(loc=loc, ip=ip), a.ir_value(loc=loc, ip=ip), b.ir_value(loc=loc, ip=ip)],
        "st.global.v2.f32 [$0], {$1, $2};",
        "l,f,f",
        has_side_effects=True,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )


@dsl_user_op
def _cp16z_cg(saddr: Int32, gaddr: Int64, nbytes: Int32, *, loc=None, ip=None) -> None:
    llvm.inline_asm(
        None,
        [
            saddr.ir_value(loc=loc, ip=ip),
            gaddr.ir_value(loc=loc, ip=ip),
            nbytes.ir_value(loc=loc, ip=ip),
        ],
        "cp.async.cg.shared.global [$0], [$1], 16, $2;",
        "r,l,r",
        has_side_effects=True,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )


@dsl_user_op
def _pf_l2(gaddr: Int64, *, loc=None, ip=None) -> None:
    llvm.inline_asm(
        None,
        [gaddr.ir_value(loc=loc, ip=ip)],
        "prefetch.global.L2::evict_last [$0];",
        "l",
        has_side_effects=True,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )


@dsl_user_op
def _cvt_bf16x4_to_e4m3x4(lo: Int32, hi: Int32, *, loc=None, ip=None) -> Int32:
    return Int32(
        llvm.inline_asm(
            T.i32(),
            [lo.ir_value(loc=loc, ip=ip), hi.ir_value(loc=loc, ip=ip)],
            "{ .reg .b32 f0, f1, f2, f3; .reg .b16 e01, e23; "
            "shl.b32 f0, $1, 16; and.b32 f1, $1, 0xffff0000; "
            "shl.b32 f2, $2, 16; and.b32 f3, $2, 0xffff0000; "
            "cvt.rn.satfinite.e4m3x2.f32 e01, f1, f0; "
            "cvt.rn.satfinite.e4m3x2.f32 e23, f3, f2; "
            "mov.b32 $0, {e01, e23}; }",
            "=r,r,r",
            has_side_effects=False,
            is_align_stack=False,
            asm_dialect=llvm.AsmDialect.AD_ATT,
            loc=loc,
            ip=ip,
        )
    )


@dsl_user_op
def _mma_e4m3_m16n8k32(
    a0: Int32,
    a1: Int32,
    a2: Int32,
    a3: Int32,
    b0: Int32,
    b1: Int32,
    c0: Float32,
    c1: Float32,
    c2: Float32,
    c3: Float32,
    *,
    loc=None,
    ip=None,
):
    res = llvm.inline_asm(
        llvm.StructType.get_literal([T.f32()] * 4),
        [
            a0.ir_value(loc=loc, ip=ip),
            a1.ir_value(loc=loc, ip=ip),
            a2.ir_value(loc=loc, ip=ip),
            a3.ir_value(loc=loc, ip=ip),
            b0.ir_value(loc=loc, ip=ip),
            b1.ir_value(loc=loc, ip=ip),
            c0.ir_value(loc=loc, ip=ip),
            c1.ir_value(loc=loc, ip=ip),
            c2.ir_value(loc=loc, ip=ip),
            c3.ir_value(loc=loc, ip=ip),
        ],
        "mma.sync.aligned.m16n8k32.row.col.f32.e4m3.e4m3.f32 {$0, $1, $2, $3}, {$4, $5, $6, $7}, {$8, $9}, {$10, $11, $12, $13};",  # noqa: E501
        "=f,=f,=f,=f,r,r,r,r,r,r,f,f,f,f",
        has_side_effects=False,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )
    return tuple(Float32(llvm.extractvalue(T.f32(), res, [i], loc=loc, ip=ip)) for i in range(4))


class IdxFp8CuteFlatV2:
    """High-occupancy Flat-Grid CuTe DSL FP8 Index Scorer (`p1216_bn64_s3_w2_cg1` + early PDL L2 prefetch)."""

    def __init__(
        self,
        bn: int = 64,
        stages: int = 2,
        warps: int = 2,
        programs: int = 1216,
        pf_tiles: int = 0,
        tpb: int = 32,
        cr: int = 4,
        pdl: bool = True,
        compact_cache: bool = False,
    ):
        assert bn in (64, 128) and tpb % cr == 0
        self.bn = bn
        self.stages = stages
        self.warps = warps
        self.threads = 32 * warps
        self.programs = programs
        self.pf_tiles = pf_tiles
        self.tpb = tpb
        self.cr = cr
        self.compact_cache = bool(compact_cache)
        self.b_per_page = tpb // cr
        if self.b_per_page <= 0 or bn % self.b_per_page:
            raise ValueError("CuTe FP8 index tiles must contain whole compressed pages")
        self.pages_per_tile = bn // self.b_per_page
        self.pdl = pdl
        self.o_cum = 0
        self.o_pg = 640  # supports up to 64 groups (260 B)
        self.o_ring = -(-(self.o_pg + self.pages_per_tile * 4) // 128) * 128
        self.smem = self.o_ring + stages * bn * K_LD + 128

    @cute.jit
    def __call__(
        self,
        q_base: Int64,
        cache_base: Int64,
        bt_base: Int64,
        pos_base: Int64,
        req_base: Int64,
        out_base: Int64,
        rows: Int32,
        q_stride_row: Int32,
        page_stride_bytes: Int64,
        tok_stride_bytes: Int64,
        out_stride: Int32,
        max_blocks: Int32,
        bt_width: Int32,
        num_requests: Int32,
        pos_elem_bytes: Int32,
        groups: Int32,
        stream: cuda.CUstream,
    ):
        self.kernel(
            q_base,
            cache_base,
            bt_base,
            pos_base,
            req_base,
            out_base,
            rows,
            q_stride_row,
            page_stride_bytes,
            tok_stride_bytes,
            out_stride,
            max_blocks,
            bt_width,
            num_requests,
            pos_elem_bytes,
            groups,
        ).launch(
            grid=[self.programs, 1, 1],
            block=[self.threads, 1, 1],
            smem=self.smem,
            stream=stream,
            use_pdl=self.pdl,
        )

    @cute.jit
    def _issue_tile(
        self,
        tile_idx,
        buf,
        tidx,
        s_pg,
        s_ring,
        cache_base,
        bt_base,
        safe_req,
        bt_width,
        page_stride_bytes,
        tok_stride_bytes,
        max_vis,
    ):
        bn: cutlass.Constexpr = self.bn
        threads: cutlass.Constexpr = self.threads
        b_per_page: cutlass.Constexpr = self.b_per_page
        pages_per_tile: cutlass.Constexpr = self.pages_per_tile
        cr: cutlass.Constexpr = self.cr
        tpb: cutlass.Constexpr = self.tpb
        if tidx < pages_per_tile:
            lp = tile_idx * pages_per_tile + tidx
            pg = Int32(-1)
            if (lp < bt_width) & (lp * b_per_page < max_vis):
                pg = _ldg1(bt_base + (safe_req * Int64(bt_width) + Int64(lp)) * 4)
            _sts1(s_pg + tidx * 4, pg)
        cute.arch.sync_threads()
        q4 = tidx & 3
        dst0 = s_ring + buf * (bn * K_LD)
        rem = cutlass.min(Int32(bn), max_vis - tile_idx * bn)
        for i in cutlass.range_constexpr(bn // (threads // 4)):
            k = (tidx >> 2) + (threads // 4) * i
            pg = _lds1(s_pg + (k // b_per_page) * 4)
            ok = (pg >= 0) & (k < rem)
            nb = Int32(cutlass.select_(ok, Int32(16), Int32(0)))
            tok = (k % b_per_page) if const_expr(self.compact_cache) else ((k * cr + cr - 1) % tpb)
            src = (
                cache_base
                + Int64(cutlass.max(pg, 0)) * page_stride_bytes
                + Int64(tok) * tok_stride_bytes
            )
            swz = k & 7
            c0 = q4
            c1 = q4 + 4
            _cp16z_cg(dst0 + k * K_LD + 16 * (c0 ^ swz), src + 16 * c0, nb)
            _cp16z_cg(dst0 + k * K_LD + 16 * (c1 ^ swz), src + 16 * c1, nb)
        cute.arch.cp_async_commit_group()
        # Synchronize before returning so the next `_issue_tile` cannot overwrite `s_pg` while
        # warps are still reading page indices from it.
        cute.arch.sync_threads()

    @cute.kernel
    def kernel(
        self,
        q_base: Int64,
        cache_base: Int64,
        bt_base: Int64,
        pos_base: Int64,
        req_base: Int64,
        out_base: Int64,
        rows: Int32,
        q_stride_row: Int32,
        page_stride_bytes: Int64,
        tok_stride_bytes: Int64,
        out_stride: Int32,
        max_blocks: Int32,
        bt_width: Int32,
        num_requests: Int32,
        pos_elem_bytes: Int32,
        groups: Int32,
    ):
        tidx, _, _ = cute.arch.thread_idx()
        pid, _, _ = cute.arch.block_idx()
        warp = cute.arch.warp_idx()
        lane = cute.arch.lane_idx()
        g = lane >> 2
        c = lane & 3
        bn: cutlass.Constexpr = self.bn
        stages: cutlass.Constexpr = self.stages
        warps: cutlass.Constexpr = self.warps
        ntw: cutlass.Constexpr = bn // (8 * warps)

        smem = cutlass.utils.SmemAllocator()
        base_t = smem.allocate_tensor(
            cutlass.Int8, cute.make_layout((self.smem - 128,), stride=(1,)), byte_alignment=128
        )
        sbase = Int32(base_t.iterator.toint())
        s_cum = sbase + self.o_cum
        s_pg = sbase + self.o_pg
        s_ring = sbase + self.o_ring

        # Build flat tile prefix sum BEFORE PDL wait (supports up to 128 groups!)
        if warp == 0:
            if lane == 0:
                _sts1(s_cum, Int32(0))
            run_tot = Int32(0)
            for ch in cutlass.range_constexpr(4):
                g_i = lane + ch * 32
                gt = Int32(0)
                if g_i < groups:
                    mv = Int32(0)
                    r0_l = g_i * 4
                    for t in cutlass.range_constexpr(4):
                        r_l = r0_l + t
                        if r_l < rows:
                            p32 = _ldg1(pos_base + Int64(r_l) * Int64(pos_elem_bytes))
                            mv = cutlass.max(mv, (p32 + 1) // self.cr)
                    mv = cutlass.min(mv, max_blocks)
                    gt = (mv + bn - 1) // bn
                incl = gt
                for off in (1, 2, 4, 8, 16):
                    t = cute.arch.shuffle_sync_up(incl, off)
                    if lane >= off:
                        incl = incl + t
                if g_i < groups:
                    _sts1(s_cum + (g_i + 1) * 4, run_tot + incl)
                run_tot = run_tot + cute.arch.shuffle_sync(incl, 31)
        cute.arch.sync_threads()

        total = _lds1(s_cum + groups * 4)
        chunk = cutlass.max((total + Int32(self.programs - 1)) // Int32(self.programs), Int32(1))
        start = pid * chunk
        end = cutlass.min(start + chunk, total)

        # Optional EARLY L2 prefetch of first `pf_tiles` BEFORE PDL wait (page table & anchor lines only!)
        if const_expr(self.pf_tiles > 0):
            if start < end:
                for pfk in cutlass.range_constexpr(self.pf_tiles):
                    gt_p = start + pfk
                    if gt_p < end:
                        gk = Int32(0)
                        for gi in cutlass.range(groups, unroll=1):
                            if _lds1(s_cum + (gi + 1) * 4) <= gt_p:
                                gk = gk + 1
                        bef_p = _lds1(s_cum + gk * 4)
                        tile_p = gt_p - bef_p
                        req_p = Int64(_ldg1(req_base + Int64(cutlass.min(gk * 4, rows - 1)) * 4))
                        sreq_p = cutlass.min(cutlass.max(req_p, Int64(0)), Int64(num_requests - 1))
                        # 64 threads prefetch 64 anchor lines (1 line per thread!)
                        if tidx < bn:
                            lp = tile_p * self.pages_per_tile + (tidx // self.b_per_page)
                            if lp < bt_width:
                                pg = _ldg1(bt_base + (sreq_p * Int64(bt_width) + Int64(lp)) * 4)
                                if pg >= 0:
                                    tok = (
                                        (tidx % self.b_per_page)
                                        if const_expr(self.compact_cache)
                                        else ((tidx * self.cr + self.cr - 1) % self.tpb)
                                    )
                                    _pf_l2(
                                        cache_base
                                        + Int64(pg) * page_stride_bytes
                                        + Int64(tok) * tok_stride_bytes
                                    )

        if const_expr(self.pdl):
            cute.arch.griddepcontrol_wait()
            cute.arch.griddepcontrol_launch_dependents()

        if start < end:
            g_first = Int32(0)
            g_last = Int32(0)
            for gi in cutlass.range(groups, unroll=1):
                c1 = _lds1(s_cum + (gi + 1) * 4)
                if c1 <= start:
                    g_first = g_first + 1
                if c1 <= end - 1:
                    g_last = g_last + 1

            scale = Float32(HEAD_DIM**-0.5)
            zero = Float32(0.0)
            ta = g >> 2
            tb = (g + 8) >> 2
            ha = g & 3

            for grp in cutlass.range(g_first, g_last + 1, unroll=1):
                before = _lds1(s_cum + grp * 4)
                ntiles = _lds1(s_cum + (grp + 1) * 4) - before
                first = cutlass.max(start - before, Int32(0))
                last = cutlass.min(end - before, ntiles)
                n_t = last - first
                if n_t > 0:
                    r0 = grp * 4
                    lead = Int64(_ldg1(req_base + Int64(cutlass.min(r0, rows - 1)) * 4))
                    safe_req = cutlass.min(cutlass.max(lead, Int64(0)), Int64(num_requests - 1))
                    vis = []
                    max_vis = Int32(0)
                    for t in cutlass.range_constexpr(4):
                        r = r0 + t
                        p32 = _ldg1(
                            pos_base + Int64(cutlass.min(r, rows - 1)) * Int64(pos_elem_bytes)
                        )
                        v = Int32(cutlass.select_(r < rows, (p32 + 1) // self.cr, Int32(0)))
                        vis.append(v)
                        max_vis = cutlass.max(max_vis, v)
                    max_vis = cutlass.min(max_vis, max_blocks)

                    ra = cutlass.min(r0 + ta, rows - 1)
                    rb = cutlass.min(r0 + tb, rows - 1)
                    oka = (r0 + ta) < rows
                    okb = (r0 + tb) < rows
                    qa0 = cute.make_rmem_tensor(cute.make_layout((4,)), Int32)
                    qa1 = cute.make_rmem_tensor(cute.make_layout((4,)), Int32)
                    qa2 = cute.make_rmem_tensor(cute.make_layout((4,)), Int32)
                    qa3 = cute.make_rmem_tensor(cute.make_layout((4,)), Int32)
                    for m4 in cutlass.range_constexpr(4):
                        off0 = Int64((32 * m4 + 4 * c) * 2)
                        off1 = Int64((32 * m4 + 16 + 4 * c) * 2)
                        qa_row = (
                            q_base + (Int64(ra) * Int64(q_stride_row) + Int64(ha * HEAD_DIM)) * 2
                        )
                        qb_row = (
                            q_base + (Int64(rb) * Int64(q_stride_row) + Int64(ha * HEAD_DIM)) * 2
                        )
                        qa0[m4] = Int32(
                            cutlass.select_(
                                oka,
                                _cvt_bf16x4_to_e4m3x4(
                                    _ldg1(qa_row + off0), _ldg1(qa_row + off0 + 4)
                                ),
                                Int32(0),
                            )
                        )
                        qa1[m4] = Int32(
                            cutlass.select_(
                                okb,
                                _cvt_bf16x4_to_e4m3x4(
                                    _ldg1(qb_row + off0), _ldg1(qb_row + off0 + 4)
                                ),
                                Int32(0),
                            )
                        )
                        qa2[m4] = Int32(
                            cutlass.select_(
                                oka,
                                _cvt_bf16x4_to_e4m3x4(
                                    _ldg1(qa_row + off1), _ldg1(qa_row + off1 + 4)
                                ),
                                Int32(0),
                            )
                        )
                        qa3[m4] = Int32(
                            cutlass.select_(
                                okb,
                                _cvt_bf16x4_to_e4m3x4(
                                    _ldg1(qb_row + off1), _ldg1(qb_row + off1 + 4)
                                ),
                                Int32(0),
                            )
                        )

                    for s in cutlass.range_constexpr(stages - 1):
                        if s < n_t:
                            self._issue_tile(
                                first + s,
                                s,
                                tidx,
                                s_pg,
                                s_ring,
                                cache_base,
                                bt_base,
                                safe_req,
                                bt_width,
                                page_stride_bytes,
                                tok_stride_bytes,
                                max_vis,
                            )
                        else:
                            cute.arch.cp_async_commit_group()

                    out_a = out_base + Int64(ra) * Int64(out_stride) * 4
                    out_b = out_base + Int64(rb) * Int64(out_stride) * 4
                    vis_a = Int32(cutlass.select_(ta == 0, vis[0], vis[1]))
                    vis_b = Int32(cutlass.select_(tb == 2, vis[2], vis[3]))

                    for j in cutlass.range(n_t):
                        buf = j % stages
                        cute.arch.cp_async_wait_group(stages - 2)
                        cute.arch.sync_threads()
                        if j + stages - 1 < n_t:
                            self._issue_tile(
                                first + j + stages - 1,
                                (j + stages - 1) % stages,
                                tidx,
                                s_pg,
                                s_ring,
                                cache_base,
                                bt_base,
                                safe_req,
                                bt_width,
                                page_stride_bytes,
                                tok_stride_bytes,
                                max_vis,
                            )
                        else:
                            # Keep `stages - 1` cp.async groups in flight so `cp_async_wait_group(stages - 2)`
                            # still waits for the tail tiles to land in `s_ring` before MMA reads them.
                            cute.arch.cp_async_commit_group()
                        tile_base = s_ring + buf * (bn * K_LD)
                        col0_tile = (first + j) * bn
                        for tw in cutlass.range_constexpr(ntw):
                            n_local = (warp * ntw + tw) * 8
                            d0, d1, d2, d3 = zero, zero, zero, zero
                            k_row = n_local + g
                            k_swz = k_row & 7
                            row_s = tile_base + k_row * K_LD
                            for m4 in cutlass.range_constexpr(4):
                                s_off0 = row_s + 16 * ((2 * m4) ^ k_swz)
                                s_off1 = row_s + 16 * ((2 * m4 + 1) ^ k_swz)
                                b0 = _lds1(s_off0 + 4 * c)
                                b1 = _lds1(s_off1 + 4 * c)
                                d0, d1, d2, d3 = _mma_e4m3_m16n8k32(
                                    qa0[m4], qa1[m4], qa2[m4], qa3[m4], b0, b1, d0, d1, d2, d3
                                )
                            s0 = cutlass.max(d0, zero)
                            s1 = cutlass.max(d1, zero)
                            s2 = cutlass.max(d2, zero)
                            s3 = cutlass.max(d3, zero)
                            for off in (4, 8):
                                s0 = s0 + cute.arch.shuffle_sync_bfly(s0, off)
                                s1 = s1 + cute.arch.shuffle_sync_bfly(s1, off)
                                s2 = s2 + cute.arch.shuffle_sync_bfly(s2, off)
                                s3 = s3 + cute.arch.shuffle_sync_bfly(s3, off)
                            if (g & 3) == 0:
                                col = col0_tile + n_local + 2 * c
                                if oka & (col < vis_a):
                                    _stg2f(out_a + Int64(col) * 4, s0 * scale, s1 * scale)
                                if okb & (col < vis_b):
                                    _stg2f(out_b + Int64(col) * 4, s2 * scale, s3 * scale)
                    cute.arch.cp_async_wait_group(0)
                    cute.arch.sync_threads()


_COMPILED_FLAT = {}


#: Tuning knobs for CuTe flat-grid FP8 index scorer (fixed at load; defaults: 4 CTAs/SM,
#: 3 stages, 0 prefetch tiles).
_CUTE_FLAT_CTAS_PER_SM = int(os.environ.get("TRTLLM_QWEN4_EXP_INDEX_CUTE_FLAT_CTAS_PER_SM", "4"))
_CUTE_FLAT_PDL_ENV = os.environ.get("TRTLLM_QWEN4_EXP_INDEX_CUTE_FLAT_PDL", "").strip()
_CUTE_FLAT_PF = int(os.environ.get("TRTLLM_QWEN4_EXP_INDEX_CUTE_FLAT_PF", "0"))
_CUTE_FLAT_STAGES = int(os.environ.get("TRTLLM_QWEN4_EXP_INDEX_CUTE_FLAT_STAGES", "3"))


def qsa_index_scores_fp8_cute_flat(
    q: torch.Tensor,
    index_cache: torch.Tensor,
    block_table: torch.Tensor,
    query_positions: torch.Tensor,
    request_indices: torch.Tensor,
    tokens_per_block: int,
    compress_ratio: int,
    rows_per_request: int = 4,
    early: bool = False,
    out: torch.Tensor | None = None,
) -> torch.Tensor:
    """Drop-in bitwise-exact (`max_diff=0.0`) flat CuTe DSL FP8 index scorer for decode `rpr == 4`."""
    rows, num_heads, head_dim = q.shape
    assert rows_per_request == 4 and num_heads == 4 and head_dim == HEAD_DIM and compress_ratio == 4
    groups = (rows + 3) // 4
    assert groups <= 128
    bt_width = block_table.shape[1]
    num_requests = block_table.shape[0]
    max_blocks = (bt_width * tokens_per_block) // compress_ratio
    if out is None:
        out = torch.empty((rows, max_blocks), dtype=torch.float32, device=q.device)
    compact = (
        index_cache.dtype == torch.float8_e4m3fn
        and index_cache.shape[1] == tokens_per_block // compress_ratio
    )
    cache8 = index_cache if compact else index_cache.view(torch.float8_e4m3fn)
    sm_cnt = torch.cuda.get_device_properties(q.device).multi_processor_count
    progs = _CUTE_FLAT_CTAS_PER_SM * sm_cnt
    use_pdl = (
        (_CUTE_FLAT_PDL_ENV not in ("0", "false", "off", "no"))
        if _CUTE_FLAT_PDL_ENV
        else bool(early)
    )
    pf_t = _CUTE_FLAT_PF if use_pdl else 0
    stg = _CUTE_FLAT_STAGES
    key = (tokens_per_block, progs, pf_t, stg, bool(use_pdl), bool(compact))
    fn = _COMPILED_FLAT.get(key)
    if fn is None:
        kern = IdxFp8CuteFlatV2(
            bn=64,
            stages=stg,
            warps=2,
            programs=progs,
            pf_tiles=pf_t,
            tpb=tokens_per_block,
            cr=compress_ratio,
            pdl=bool(use_pdl),
            compact_cache=bool(compact),
        )
        fn = cute.compile(
            kern,
            Int64(q.data_ptr()),
            Int64(cache8.data_ptr()),
            Int64(block_table.data_ptr()),
            Int64(query_positions.data_ptr()),
            Int64(request_indices.data_ptr()),
            Int64(out.data_ptr()),
            Int32(rows),
            Int32(q.stride(0)),
            Int64(cache8.stride(0)),
            Int64(cache8.stride(1)),
            Int32(out.stride(0)),
            Int32(max_blocks),
            Int32(bt_width),
            Int32(num_requests),
            Int32(query_positions.element_size()),
            Int32(groups),
            cuda.CUstream(0),
        )
        _COMPILED_FLAT[key] = fn
    fn(
        Int64(q.data_ptr()),
        Int64(cache8.data_ptr()),
        Int64(block_table.data_ptr()),
        Int64(query_positions.data_ptr()),
        Int64(request_indices.data_ptr()),
        Int64(out.data_ptr()),
        Int32(rows),
        Int32(q.stride(0)),
        Int64(cache8.stride(0)),
        Int64(cache8.stride(1)),
        Int32(out.stride(0)),
        Int32(max_blocks),
        Int32(bt_width),
        Int32(num_requests),
        Int32(query_positions.element_size()),
        Int32(groups),
        cuda.CUstream(torch.cuda.current_stream().cuda_stream),
    )
    return out


if __name__ == "__main__":
    import json
    import statistics

    from tensorrt_llm._torch.modeling_v2.models.qwen4_exp.ops.attention import (
        qsa_index_scores_fp8 as IDX,
    )

    DEV = "cuda"
    TPB, BT_W, NUM_PAGES = 32, 8192, 16384
    g = torch.Generator(device=DEV).manual_seed(110)
    icaches = [
        torch.randn((NUM_PAGES, TPB, 1, 256), generator=g, device=DEV, dtype=torch.float16)
        .to(torch.float8_e4m3fn)
        .view(torch.bfloat16)
        for _ in range(12)
    ]
    for N_REQ, lens_list in [
        (
            16,
            [
                4800,
                21323,
                35043,
                46571,
                59021,
                70662,
                81936,
                95168,
                110437,
                126691,
                140462,
                155093,
                172178,
                187694,
                205603,
                220800,
            ],
        ),
        (8, [9038, 35043, 65837, 95168, 126691, 155093, 187694, 220800]),
    ]:
        ROWS = N_REQ * 4
        req_lens = torch.tensor(lens_list, device=DEV, dtype=torch.int32)
        pos = torch.cat(
            [torch.arange(int(l) - 4, int(l), device=DEV, dtype=torch.int32) for l in req_lens]  # noqa: E741
        )
        req_idx = torch.arange(N_REQ, device=DEV, dtype=torch.int32).repeat_interleave(4)
        iq = torch.randn((ROWS, 4, 128), generator=g, device=DEV, dtype=torch.bfloat16)
        bt = torch.randint(0, NUM_PAGES, (N_REQ, BT_W), generator=g, device=DEV, dtype=torch.int32)

        def time_12(fn):
            fn(0)
            torch.cuda.synchronize()
            gr = torch.cuda.CUDAGraph()
            with torch.cuda.graph(gr):
                for l in range(12):  # noqa: E741
                    fn(l)  # noqa: E741
            for _ in range(5):
                gr.replay()
            torch.cuda.synchronize()
            ts = []
            for _ in range(25):
                e0, e1 = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
                e0.record()
                gr.replay()
                e1.record()
                e1.synchronize()
                ts.append(e0.elapsed_time(e1) * 1e3 / 12)
            return statistics.median(ts)

        ref_s = IDX.qsa_index_scores_fp8(
            iq, icaches[0], bt, pos, req_idx, TPB, 4, True, False, rows_per_request=4, early=True
        ).clone()
        t_ref = time_12(
            lambda l: IDX.qsa_index_scores_fp8(  # noqa: E741
                iq,
                icaches[l],
                bt,
                pos,
                req_idx,
                TPB,
                4,
                True,
                False,
                rows_per_request=4,
                early=True,
            )
        )
        out_b = torch.zeros_like(ref_s)
        for pf_v in (0, 1, 2):
            os.environ["TRTLLM_QWEN4_EXP_INDEX_CUTE_FLAT_PF"] = str(pf_v)
            out_b.zero_()
            qsa_index_scores_fp8_cute_flat(
                iq, icaches[0], bt, pos, req_idx, TPB, 4, 4, early=True, out=out_b
            )
            torch.cuda.synchronize()
            md = max(
                float(
                    (
                        out_b[r, : min((int(pos[r]) + 1) // 4, ref_s.shape[1])]
                        - ref_s[r, : min((int(pos[r]) + 1) // 4, ref_s.shape[1])]
                    )
                    .abs()
                    .max()
                    .item()
                )
                for r in range(ROWS)
            )
            bm = sum(
                int(
                    (
                        out_b[r, : min((int(pos[r]) + 1) // 4, ref_s.shape[1])].view(torch.int32)
                        != ref_s[r, : min((int(pos[r]) + 1) // 4, ref_s.shape[1])].view(torch.int32)
                    )
                    .sum()
                    .item()
                )
                for r in range(ROWS)
            )
            t = time_12(
                lambda l: qsa_index_scores_fp8_cute_flat(  # noqa: E741
                    iq,
                    icaches[l],
                    bt,
                    pos,
                    req_idx,
                    TPB,
                    4,
                    4,
                    early=True,
                    out=out_b,  # noqa: E741
                )
            )
            print(
                "[prod_idx_flat]",
                json.dumps(
                    {
                        "n_req": N_REQ,
                        "pf": pf_v,
                        "us": round(t, 3),
                        "ref": round(t_ref, 3),
                        "delta": round(t - t_ref, 3),
                        "ms12": round((t - t_ref) * 12 / 1e3, 3),
                        "max_diff": round(md, 6),
                        "bit_mism": bm,
                    }
                ),
                flush=True,
            )
