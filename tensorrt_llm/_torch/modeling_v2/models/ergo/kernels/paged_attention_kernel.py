# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Length-balanced full GQA on SM103. A logical unit is one request and KV head; each partial owns slot CTA + unit."""

from __future__ import annotations

import cuda.bindings.driver as cuda
import cutlass
import cutlass.cute as cute
from cutlass import (
    BFloat16,
    Boolean,
    Float8E4M3FN,
    Float32,
    Int32,
    Int64,
    Uint8,
    Uint32,
    Uint64,
    const_expr,
)
from cutlass._mlir.dialects import nvvm
from cutlass.cute.nvgpu import CopyUniversalOp
from cutlass.experimental.cuda import (
    TensorMap,
    TensorMapFloatOOBFill,
    TensorMapSwizzle,
    create_tensor_map_tiled,
)

from . import paged_attention_ptx as P
from .paged_verify_launch import HEAD_DIM, HEADS, MAX_UNITS, PAGE, PARTIAL_WORDS, QUERY_ROWS

TILE = 128
PPT = TILE // PAGE
MAX_QT = 16
ROW_F = PARTIAL_WORDS
ROW_BYTES = 4 * ROW_F
LSE_OFF = 4 * HEAD_DIM
DEQUANT_WARPS = 4
K_DQ_WARP0 = 4
V_DQ_WARP0 = 8
SCHED_WARP = 12
TMA_K_WARP = 13
TMA_V_WARP = 14
MMA_WARP = 15
WARPS = 16
MERGE_WARPS = 12
MERGE_THREADS = 32 * MERGE_WARPS
REG_SOFTMAX = 224
REG_DEQUANT = 120
REG_TMA_MMA = 48
RESCALE = 16.0
NEG_BIG = -1e30
NEG_INF = float("-inf")
HALF_BYTES = TILE * 128
PAGE_HALF = PAGE * 128
MERGE_UNROLL = 16
# Pages a nonempty unit is charged before its first page for the per-unit setup.
UNIT_OVERHEAD = 24
BAR_TMEM = 1
BAR_SOFTMAX = 2
BAR_MERGE = 3
BAR_PLAN = 8
TMEM_Q = 0
TMEM_S = HEAD_DIM // 2
TMEM_O = TMEM_S + 2 * TILE
META_N = 8
# Merge helper plan words: the grants of the CTA's first and last units. Then the helped unit or
# -1, the helper's merger slot and the helped unit's grant.
PLAN_N = 8


class PagedGlobalAttentionKernel:
    """One resident CTA per SM: E4M3 pages widened to BF16 for QK/PV, with FP32 split accumulation and merge."""

    warps = WARPS
    fp8_stages = 2
    supported_kv_heads = (1, 2)
    # Units whose merges would take several rounds borrow mergers. Only the transposed verify
    # kernel has a schedule warp that posts `_helper_plan`.
    merge_helpers = False

    def __init__(
        self,
        query_rows: int,
        kv_heads: int,
        ctas: int,
        *,
        pdl: bool,
        compensate_pv: bool = False,
        heads_per_kv: int = HEADS,
        boundary_merge: bool = False,
        half_merge: bool = False,
    ) -> None:
        if ctas < 1 or kv_heads not in self.supported_kv_heads or not 1 <= query_rows <= MAX_QT:
            raise ValueError("Unsupported attention geometry")
        if kv_heads == 1 and query_rows not in (1, QUERY_ROWS):
            raise ValueError("Unsupported E4M3 grouped attention geometry")
        if heads_per_kv != HEADS and (heads_per_kv, kv_heads, query_rows) != (4, 1, QUERY_ROWS):
            raise ValueError("Four query heads require a single KV head and nine verification rows")
        self.q_len = query_rows
        self.kv_heads = kv_heads
        self.ctas = ctas
        self.pdl = pdl
        self.compensate_pv = compensate_pv
        # TP16 keeps the eight MMA row slots per token. Only four slots read Q or write results.
        # A second grid merges the partials without inter-CTA polling or persistent counters.
        self.four_heads = heads_per_kv == 4
        self.decode_merge = kv_heads == 1 and not self.four_heads
        # A unit's last contributor merges none of its rows when its range continues into the
        # next unit, whose tiles delay its merge phase.
        self.boundary_merge = boundary_merge and not self.four_heads
        # A unit with a merger for every half row merges half rows (one-request steps).
        self.half_merge = half_merge and self.decode_merge
        self.q_rows = query_rows * HEADS
        self.softmax_warps = (self.q_rows + 31) // 32
        self.softmax_threads = 32 * self.softmax_warps
        self.slot_bytes = self.q_rows * ROW_BYTES

    @cute.jit
    def __call__(
        self,
        q: Int64,
        q_s_tok: Int32,
        out: Int64,
        out_s_tok: Int32,
        kv: Int64,
        kv_rows: Int32,
        tab: Int64,
        tab_s_req: Int32,
        tab_s_kv: Int32,
        seq: Int64,
        batch: Int32,
        ws: Int64,
        cnt: Int64,
        scale_log2: Float32,
        min_pages: Int32,
        stream: cuda.CUstream,
    ):
        tmap = create_tensor_map_tiled(
            kv,
            Uint8,
            [HEAD_DIM, kv_rows],
            [HEAD_DIM // 16],
            [HEAD_DIM, PAGE],
            swizzle=TensorMapSwizzle.s128b,
            oob_fill=TensorMapFloatOOBFill.none,
        )
        self.kernel(
            tmap,
            q,
            q_s_tok,
            out,
            out_s_tok,
            tab,
            tab_s_req,
            tab_s_kv,
            seq,
            batch,
            ws,
            cnt,
            scale_log2,
            min_pages,
        ).launch(
            grid=(self.ctas, 1, 1),
            block=(32 * self.warps, 1, 1),
            stream=stream,
            use_pdl=self.pdl,
            # The in-grid merge waits for peer CTAs. All must be able to run together.
            cooperative=not self.four_heads,
            min_blocks_per_mp=1,
        )
        if const_expr(self.four_heads):
            self.merge(out, out_s_tok, seq, batch, ws, min_pages).launch(
                grid=(self.ctas, 1, 1), block=(MERGE_THREADS, 1, 1), stream=stream, use_pdl=self.pdl
            )

    @cute.jit
    def _schedule(self, seq: Int64, batch: Int32, table, meta, cta: Int32, min_pages: Int32):
        """One warp: the unit table (first flat page, KV length) and this CTA's range into SMEM."""
        lane = cute.arch.lane_idx()
        units = batch * self.kv_heads
        carry = Int32(0)
        ends = []
        starts = []
        for j in cutlass.range_constexpr(MAX_UNITS // 32):
            u = lane + 32 * j
            L = Int32(0)
            if u < units:
                L = P.ld_g_s32_nc(seq + Int64(4) * Int64(u // self.kv_heads))
            n = (L + PAGE - 1) // PAGE
            # Charge nonempty ranges for the per-unit setup before balancing flat pages.
            ov = Int32(0)
            if const_expr(not self.four_heads):
                ov = cutlass.select_(n > Int32(0), Int32(UNIT_OVERHEAD), Int32(0))
            nv = n + ov
            incl = nv
            for k in cutlass.range_constexpr(5):
                v = cute.arch.shuffle_sync_up(incl, 1 << k)
                incl = incl + cutlass.select_(lane >= Int32(1 << k), v, Int32(0))
            first = carry + incl - nv + ov
            if u < units:
                table[2 * u] = first
                table[2 * u + 1] = L
            ends.append(cutlass.select_(u < units, first + n, Int32(-1)))
            starts.append(cutlass.select_(u < units, first, Int32(-1)))
            carry = carry + cute.arch.shuffle_sync(incl, 31)
        pt = carry
        na = cutlass.min(Int32(self.ctas), cutlass.max(Int32(1), (pt + min_pages - 1) // min_pages))
        a = pt
        b = pt
        if cta < na:
            a = cta * pt // na
            b = (cta + 1) * pt // na
        u0 = Int32(0)
        u1 = Int32(0)
        for j in cutlass.range_constexpr(MAX_UNITS // 32):
            e = ends[j]
            u0 = u0 + cute.arch.popc(cute.arch.vote_ballot_sync((e >= Int32(0)) & (e <= a)))
            st = starts[j]
            u1 = u1 + cute.arch.popc(cute.arch.vote_ballot_sync((st >= Int32(0)) & (st <= b - 1)))
        u1 = u1 - 1
        if a >= b:
            u1 = u0 - 1
        if lane == Int32(0):
            meta[0] = a
            meta[1] = b
            meta[2] = u0
            meta[3] = u1
            meta[4] = pt
            meta[5] = na
            meta[6] = units

    @cute.jit
    def _seg(self, table, u, a, b):
        """Segment of unit u in this CTA's range [a, b): (first page, end page) in the unit, KV length, pages."""
        first = table[2 * u]
        L = table[2 * u + 1]
        n = (L + PAGE - 1) // PAGE
        s0 = cutlass.max(a, first) - first
        s1 = cutlass.min(b, first + n) - first
        return (s0, s1, L, n, first)

    @cute.jit
    def _contrib(self, first, n, pt, na):
        """(first contributing CTA, contributors) of a unit at flat pages [first, first + n)."""
        c0 = ((first + 1) * na - 1) // pt
        c1 = ((first + n) * na - 1) // pt
        return (c0, c1 - c0 + 1)

    @cute.jit
    def _clear_padding(self, pt, cta, warp, lane, batch, out, out_s_tok) -> None:
        # With no live pages, no softmax warp will clear the padded rows.
        # The four-head specialization clears them in its separate merge grid.
        if const_expr(not self.four_heads):
            if pt == Int32(0):
                if const_expr(self.pdl):
                    cute.arch.griddepcontrol_wait()
                heads = self.kv_heads * HEADS
                for row in range(
                    cta * self.warps + warp, batch * self.q_len * heads, self.ctas * self.warps
                ):
                    dst = out + Int64(2) * (
                        Int64(row // heads) * Int64(out_s_tok)
                        + Int64((row % heads) * HEAD_DIM + 4 * lane)
                    )
                    P.st_g_v2b32(dst, Uint32(0), Uint32(0))

    @cute.kernel
    def kernel(
        self,
        kv_tmap: cutlass.GridConstant[TensorMap],
        q: Int64,
        q_s_tok: Int32,
        out: Int64,
        out_s_tok: Int32,
        tab: Int64,
        tab_s_req: Int32,
        tab_s_kv: Int32,
        seq: Int64,
        batch: Int32,
        ws: Int64,
        cnt: Int64,
        scale_log2: Float32,
        min_pages: Int32,
    ):
        """Partition pages, widen K/V and compute the attention partials."""
        thread_idx, _, _ = cute.arch.thread_idx()
        cta, _, _ = cute.arch.block_idx()
        warp = cute.arch.make_warp_uniform(cute.arch.warp_idx())
        lane = cute.arch.lane_idx()
        if const_expr(self.pdl):
            cute.arch.griddepcontrol_launch_dependents()
        alloc = cutlass.memory.SmemAllocator()
        tile_elems = TILE * HEAD_DIM
        ring = alloc.allocate_tensor(
            Float8E4M3FN, cute.make_layout((tile_elems, 2, 2)), byte_alignment=1024
        )
        k_smem = alloc.allocate_tensor(
            BFloat16, cute.make_layout((tile_elems, 2)), byte_alignment=1024
        )
        v_smem = alloc.allocate_tensor(
            BFloat16, cute.make_layout((tile_elems, 2)), byte_alignment=1024
        )
        table = alloc.allocate_tensor(Int32, cute.make_layout(2 * MAX_UNITS), byte_alignment=16)
        meta = alloc.allocate_tensor(Int32, cute.make_layout(META_N), byte_alignment=16)
        s_tmem_base = alloc.allocate_tensor(Int32, cute.make_layout(1), byte_alignment=8)
        mb = alloc.allocate_array(Int64, 64, byte_alignment=8)
        fp8_k_full = mb + 0
        fp8_k_empty = mb + 4
        fp8_v_full = mb + 8
        fp8_v_empty = mb + 12
        k_full = mb + 16
        k_empty = mb + 20
        v_tma_full = mb + 24
        v_full = mb + 28
        v_empty = mb + 32
        s_full = mb + 36
        p_lo_full = mb + 38
        p_hi_full = mb + 40
        o_done = mb + 42
        q_full = mb + 44
        o_free = mb + 45
        if warp == Int32(SCHED_WARP):
            self._schedule(seq, batch, table, meta, cta, min_pages)
            with cute.arch.elect_one():
                P.tma_prefetch_desc(kv_tmap.get_ptr().toint())
        if warp == Int32(MMA_WARP):
            with cute.arch.elect_one():
                for s in cutlass.range_constexpr(2):
                    cute.arch.mbarrier_init(fp8_k_full + s, 1)
                    cute.arch.mbarrier_init(fp8_k_empty + s, DEQUANT_WARPS * 32)
                    cute.arch.mbarrier_init(fp8_v_full + s, 1)
                    cute.arch.mbarrier_init(fp8_v_empty + s, DEQUANT_WARPS * 32)
                for s in cutlass.range_constexpr(2):
                    cute.arch.mbarrier_init(k_full + s, DEQUANT_WARPS * 32)
                    cute.arch.mbarrier_init(k_empty + s, 1)
                for s in cutlass.range_constexpr(2):
                    cute.arch.mbarrier_init(v_tma_full + s, 1)
                    cute.arch.mbarrier_init(v_full + s, DEQUANT_WARPS * 32)
                    cute.arch.mbarrier_init(v_empty + s, 1)
                for b2 in cutlass.range_constexpr(2):
                    cute.arch.mbarrier_init(s_full + b2, 1)
                    cute.arch.mbarrier_init(p_lo_full + b2, self.softmax_threads)
                    cute.arch.mbarrier_init(p_hi_full + b2, self.softmax_threads)
                    cute.arch.mbarrier_init(o_done + b2, 1)
                cute.arch.mbarrier_init(q_full, self.softmax_threads)
                cute.arch.mbarrier_init(o_free, self.softmax_threads)
                cute.arch.mbarrier_init_fence()
        cute.arch.barrier()
        a = meta[0]
        b = meta[1]
        u0 = meta[2]
        u1 = meta[3]
        pt = meta[4]
        na = meta[5]
        if a >= b:
            self._clear_padding(pt, cta, warp, lane, batch, out, out_s_tok)
            nvvm.exit()
        tmem_bar_threads = self.softmax_threads + 32
        bars = dict(
            fp8_k_full=fp8_k_full,
            fp8_k_empty=fp8_k_empty,
            fp8_v_full=fp8_v_full,
            fp8_v_empty=fp8_v_empty,
            k_full=k_full,
            k_empty=k_empty,
            v_tma_full=v_tma_full,
            v_full=v_full,
            v_empty=v_empty,
            s_full=s_full,
            p_lo_full=p_lo_full,
            p_hi_full=p_hi_full,
            o_done=o_done,
            q_full=q_full,
            o_free=o_free,
        )
        sched = (table, a, b, u0, u1, pt, na, meta[6])
        if warp >= Int32(SCHED_WARP):
            cute.arch.setmaxregister_decrease(REG_TMA_MMA)
            if warp == Int32(TMA_K_WARP):
                self._tma_loop(kv_tmap, ring, k_smem, tab, tab_s_req, Int32(0), sched, bars, 0)
            elif warp == Int32(TMA_V_WARP):
                self._tma_loop(kv_tmap, ring, v_smem, tab, tab_s_req, tab_s_kv, sched, bars, 1)
            elif warp == Int32(MMA_WARP):
                if const_expr(self.pdl):
                    cute.arch.griddepcontrol_wait()
                P.tmem_alloc(s_tmem_base.iterator)
                cute.arch.relinquish_tmem_alloc_permit()
                P.fence_before_thread_sync()
                cute.arch.barrier_arrive(barrier_id=BAR_TMEM, number_of_threads=tmem_bar_threads)
                cute.arch.sync_warp()
                P.fence_after_thread_sync()
                self._mma_loop(k_smem, v_smem, s_tmem_base[0], sched, bars)
        elif warp >= Int32(V_DQ_WARP0):
            cute.arch.setmaxregister_decrease(REG_DEQUANT)
            self._dequant_loop(ring, v_smem, warp - Int32(V_DQ_WARP0), lane, sched, bars, 1)
            self._merge_phase(
                table,
                meta,
                a,
                b,
                u0,
                u1,
                pt,
                na,
                ring,
                k_smem,
                out,
                out_s_tok,
                ws,
                cnt,
                cta,
                warp,
                lane,
                thread_idx,
            )
        elif warp >= Int32(K_DQ_WARP0):
            cute.arch.setmaxregister_decrease(REG_DEQUANT)
            self._dequant_loop(ring, k_smem, warp - Int32(K_DQ_WARP0), lane, sched, bars, 0)
            self._merge_phase(
                table,
                meta,
                a,
                b,
                u0,
                u1,
                pt,
                na,
                ring,
                k_smem,
                out,
                out_s_tok,
                ws,
                cnt,
                cta,
                warp,
                lane,
                thread_idx,
            )
        else:
            cute.arch.setmaxregister_increase(REG_SOFTMAX)
            if warp < Int32(self.softmax_warps):
                if const_expr(self.pdl):
                    cute.arch.griddepcontrol_wait()
                self._softmax_loop(
                    s_tmem_base,
                    q,
                    q_s_tok,
                    out,
                    out_s_tok,
                    ws,
                    cnt,
                    cta,
                    warp,
                    lane,
                    thread_idx,
                    scale_log2,
                    sched,
                    bars,
                )
            self._merge_phase(
                table,
                meta,
                a,
                b,
                u0,
                u1,
                pt,
                na,
                ring,
                k_smem,
                out,
                out_s_tok,
                ws,
                cnt,
                cta,
                warp,
                lane,
                thread_idx,
            )

    @cute.jit
    def _tma_loop(
        self, kv_tmap, ring, stage_smem, tab, tab_s_req, tab_s_kv, sched, bars, kv: int
    ) -> None:
        """Fetch up to four physical K or V pages per tile into the corresponding E4M3 ring."""
        table, a, b, u0, u1, pt, na, units = sched
        lane = cute.arch.lane_idx()
        full = bars["fp8_k_full"] if const_expr(kv == 0) else bars["fp8_v_full"]
        empty = bars["fp8_k_empty"] if const_expr(kv == 0) else bars["fp8_v_empty"]
        stages = self.fp8_stages
        page_bytes = PAGE_HALF
        tmap_addr = kv_tmap.get_ptr().toint()
        waited = Int32(0)
        g = Int32(0)
        for u in range(u0, u1 + 1):
            s0, s1, L, n, first = self._seg(table, u, a, b)
            r = u // self.kv_heads
            hk = u % self.kv_heads
            row_tab = tab + Int64(4) * (Int64(r) * Int64(tab_s_req) + Int64(tab_s_kv))
            new_from = L - self.q_len
            ntiles = (s1 - s0 + PPT - 1) // PPT
            cur = Int32(0)
            if s0 + lane < s1:
                cur = P.ld_g_s32_nc(row_tab + Int64(4) * Int64(s0 + lane))
            nxt = Int32(0)
            if s0 + 32 + lane < s1:
                nxt = P.ld_g_s32_nc(row_tab + Int64(4) * Int64(s0 + 32 + lane))
            nn = Int32(0)
            if s0 + 64 + lane < s1:
                nn = P.ld_g_s32_nc(row_tab + Int64(4) * Int64(s0 + 64 + lane))
            # TP8 and TP16 stage one KV head in the two-stage E4M3 ring.
            # Only TP4 prefetches six tiles ahead for its two KV heads.
            if const_expr(self.kv_heads == 2):
                for t in cutlass.range_constexpr(1, 6):
                    for p in cutlass.range_constexpr(PPT):
                        pb0 = cute.arch.shuffle_sync(cur, PPT * t + p)
                        if s0 + PPT * t + p < s1:
                            self._prefetch_page(tmap_addr, pb0, hk)
            for i in range(ntiles):
                p0 = s0 + PPT * i
                off = PPT * i & 31
                if i > 0 and off == Int32(0):
                    cur = nxt
                    nxt = nn
                    nn = Int32(0)
                    if p0 + 64 + lane < s1:
                        nn = P.ld_g_s32_nc(row_tab + Int64(4) * Int64(p0 + 64 + lane))
                if const_expr(self.kv_heads == 2):
                    for p in cutlass.range_constexpr(PPT):
                        idx = off + PPT * 6 + p
                        b_lo = cute.arch.shuffle_sync(cur, idx & 31)
                        b_hi = cute.arch.shuffle_sync(nxt, idx & 31)
                        pb1 = cutlass.select_(idx < Int32(32), b_lo, b_hi)
                        if p0 + PPT * 6 + p < s1:
                            self._prefetch_page(tmap_addr, pb1, hk)
                npg = cutlass.min(Int32(PPT), s1 - p0)
                if const_expr(self.pdl):
                    if waited == Int32(0):
                        if (p0 + npg) * PAGE > new_from:
                            cute.arch.griddepcontrol_wait()
                            waited = Int32(1)
                st = g % stages
                if g >= stages:
                    cute.arch.mbarrier_wait(empty + st, g // stages - 1 & 1)
                with cute.arch.elect_one():
                    cute.arch.mbarrier_arrive_and_expect_tx(full + st, npg * page_bytes)
                for p in cutlass.range_constexpr(PPT):
                    blk = cute.arch.shuffle_sync(cur, off + p)
                    if Int32(p) < npg:
                        row = (blk * self.kv_heads + hk) * PAGE
                        with cute.arch.elect_one():
                            dst = ring[None, kv, st].iterator.toint() + p * PAGE_HALF
                            P.tma_load_2d_hint(
                                Int32(dst), tmap_addr, Int32(0), row, (full + st).toint()
                            )
                g = g + 1

    @cute.jit
    def _prefetch_page(self, tmap_addr, blk, hk) -> None:
        row = (blk * self.kv_heads + hk) * PAGE
        with cute.arch.elect_one():
            P.tma_prefetch_l2_2d(tmap_addr, Int32(0), row)

    @cute.jit
    def _dequant_loop(self, ring, dst_smem, dw, lane, sched, bars, kv: int) -> None:
        """Widen each SW128 E4M3 page into the BF16 MMA stage; fill V beyond the visible tail with zero."""
        table, a, b, u0, u1, pt, na, units = sched
        if const_expr(kv == 0):
            fp8_full, fp8_empty, full, empty = (
                bars["fp8_k_full"],
                bars["fp8_k_empty"],
                bars["k_full"],
                bars["k_empty"],
            )
            stages = 2
        else:
            fp8_full, fp8_empty, full, empty = (
                bars["fp8_v_full"],
                bars["fp8_v_empty"],
                bars["v_full"],
                bars["v_empty"],
            )
            stages = 2
        fs = 2

        def chunks(ptr, n):
            return cute.make_tensor(
                cute.recast_ptr(ptr, dtype=Uint32),
                cute.make_layout((4, 8, TILE, 2, n), stride=(1, 4, 32, 32 * TILE, 64 * TILE)),
            )

        src = chunks(ring.iterator, fs)[None, None, None, kv, None]
        dst = chunks(dst_smem.iterator, stages)
        cp16 = cute.make_copy_atom(CopyUniversalOp(), Uint32, num_bits_per_copy=128)
        c8 = lane & 7
        half = c8 >> 2
        rk = lane >> 3 ^ half
        c2 = (c8 & 3) << 1
        key0 = 32 * dw + rk
        fp8 = cute.make_rmem_tensor(cute.make_layout((4, 8)), Uint32)
        bf16 = cute.make_rmem_tensor(cute.make_layout((4,)), Uint32)
        g = Int32(0)
        for u in range(u0, u1 + 1):
            s0, s1, L, n, first = self._seg(table, u, a, b)
            key_end = cutlass.min(s1 * PAGE, L)
            ntiles = (s1 - s0 + PPT - 1) // PPT
            for i in range(ntiles):
                tile_start = (s0 + PPT * i) * PAGE
                valid = key_end - tile_start
                f = g % fs
                st = g % stages
                cute.arch.mbarrier_wait(fp8_full + f, g // fs & 1)
                for j in cutlass.range_constexpr(8):
                    key = key0 + 4 * j
                    ch = c8 ^ rk ^ 4 * (j & 1)
                    cute.copy(cp16, src[None, ch, key, f], fp8[None, j])
                cute.arch.mbarrier_arrive(fp8_empty + f)
                if g >= stages:
                    cute.arch.mbarrier_wait(empty + st, g // stages - 1 & 1)
                d = dst[None, None, None, half, st]
                if valid >= Int32(TILE):
                    self._store_bf16(cp16, fp8, bf16, d, key0, rk, c2, valid, False)
                else:
                    self._store_bf16(cp16, fp8, bf16, d, key0, rk, c2, valid, True)
                cute.arch.fence_view_async_shared()
                cute.arch.mbarrier_arrive(full + st)
                g = g + 1

    def _store_bf16(self, cp16, fp8, bf16, dst, key0, rk, c2, valid, zero_tail: bool) -> None:
        for j in range(8):
            key = key0 + 4 * j
            rx = rk ^ 4 * (j & 1)
            ok = key < valid
            for h in range(2):
                for k in range(2):
                    w = fp8[2 * h + k, j]
                    if zero_tail:
                        w = Uint32(cutlass.select_(ok, w, Uint32(0)))
                    bf16[2 * k], bf16[2 * k + 1] = P.e4m3x4_to_bf16x4(w)
                cute.copy(cp16, bf16, dst[None, c2 + h ^ rx, key])

    @cute.jit
    def _mma_loop(self, k_smem, v_smem, tbase, sched, bars) -> None:
        table, a, b, u0, u1, pt, na, units = sched
        g = Int32(0)
        e = Int32(0)
        for u in range(u0, u1 + 1):
            s0, s1, L, n, first = self._seg(table, u, a, b)
            ntiles = (s1 - s0 + PPT - 1) // PPT
            if ntiles > Int32(0):
                cute.arch.mbarrier_wait(bars["q_full"], e & 1)
                P.fence_after_thread_sync()
                self._issue_qk(k_smem, tbase, g, bars)
                for i in range(ntiles - 1):
                    self._issue_qk(k_smem, tbase, g + i + 1, bars)
                    self._issue_pv(v_smem, tbase, g + i, i == Int32(0), e, bars)
                last_keys = TILE
                if const_expr(self.compensate_pv):
                    last_keys = cutlass.min(L, s1 * PAGE) - s0 * PAGE - (ntiles - 1) * TILE
                self._issue_pv(
                    v_smem, tbase, g + ntiles - 1, ntiles == Int32(1), e, bars, last_keys
                )
                g = g + ntiles
                e = e + 1
        cute.arch.mbarrier_wait(bars["o_free"], e - 1 & 1)
        P.fence_after_thread_sync()
        P.tmem_dealloc()

    @cute.jit
    def _issue_qk(self, k_smem, tbase, g, bars) -> None:
        """Multiply BF16 Q by the transposed BF16 key tile and accumulate scores in FP32."""
        ks = g % 2
        bb = g % 2
        cute.arch.mbarrier_wait(bars["k_full"] + ks, g // 2 & 1)
        P.fence_after_thread_sync()
        idesc = P.make_bf16_idesc(TILE, TILE)
        k_stage = Int32(k_smem[None, ks].iterator.toint())
        s_tmem = tbase + TMEM_S + bb * TILE
        for h in cutlass.range_constexpr(2):
            k_desc = P.make_sdesc_128b_swizzle(0) | Uint64(k_stage + h * HALF_BYTES >> 4 & 16383)
            for k in cutlass.range_constexpr(4):
                acc = Int32(1) if const_expr(h > 0 or k > 0) else Int32(0)
                P.mma_ts_f16(s_tmem, tbase + TMEM_Q + 32 * h + 8 * k, k_desc + 2 * k, idesc, acc)
        P.commit(bars["k_empty"] + ks)
        P.commit(bars["s_full"] + bb)

    @cute.jit
    def _issue_pv(self, v_smem, tbase, g, first, e, bars, live_keys=TILE) -> None:
        """PV over keys [0, 64) as soon as softmax has stored them, then [64, 128). The first PV of a segment
        overwrites O (after softmax has read the previous segment's O)."""
        vs = g % 2
        bb = g % 2
        phase_p = g // 2 & 1
        if first:
            if e > Int32(0):
                cute.arch.mbarrier_wait(bars["o_free"], e - 1 & 1)
        cute.arch.mbarrier_wait(bars["p_lo_full"] + bb, phase_p)
        cute.arch.mbarrier_wait(bars["v_full"] + vs, g // 2 & 1)
        P.fence_after_thread_sync()
        idesc = P.make_bf16_idesc(TILE, TILE, transpose_b=True)
        v_stage = Int32(v_smem[None, vs].iterator.toint())
        v_desc = P.make_sdesc_128b_swizzle(HALF_BYTES) | Uint64(v_stage >> 4 & 16383)
        p_tmem = tbase + TMEM_S + bb * TILE
        acc0 = cutlass.select_(first, Int32(0), Int32(1))
        for k in cutlass.range_constexpr(4):
            acc = Int32(1) if const_expr(k > 0) else acc0
            if const_expr(self.compensate_pv):
                self._compensated_product(tbase + TMEM_O, p_tmem, v_desc, idesc, k, acc, live_keys)
            else:
                P.mma_ts_f16(tbase + TMEM_O, p_tmem + 8 * k, v_desc + 128 * k, idesc, acc)
        cute.arch.mbarrier_wait(bars["p_hi_full"] + bb, phase_p)
        P.fence_after_thread_sync()
        for k in cutlass.range_constexpr(4, 8):
            if const_expr(self.compensate_pv):
                self._compensated_product(
                    tbase + TMEM_O, p_tmem, v_desc, idesc, k, Int32(1), live_keys
                )
            else:
                P.mma_ts_f16(tbase + TMEM_O, p_tmem + 8 * k, v_desc + 128 * k, idesc, Int32(1))
        P.commit(bars["v_empty"] + vs)
        P.commit(bars["o_done"] + bb)

    @cute.jit
    def _compensated_product(self, dst, probs, values, idesc, k, acc, live_keys):
        v = values + 128 * k
        # Each group of 32 scores becomes 16 words of probabilities and 16 of residuals.
        block = probs + 32 * (k // 2) + 8 * (k % 2)
        if live_keys > 16 * k:
            P.mma_ts_f16(dst, block, v, idesc, acc)
            P.mma_ts_f16(dst, block + 16, v, idesc, Int32(1))

    @cute.jit
    def _update_max(
        self,
        tmax,
        tmem_lane0,
        tbase,
        i,
        g,
        valid_row,
        neg_max,
        row_sum,
        bars,
        o_col0=TMEM_O,
        prev=None,
        ochunks: int = 4,
    ):
        """Lazy online softmax (vLLM / FA4): move the running max only when some row of the warp grows by more than
        2^RESCALE (always on the segment's first tile). Returns (shift to add to this tile's scores, neg_max,
        row_sum)."""
        delta = Float32(0.0)
        need = tmax > Float32(RESCALE) if i > 0 else Boolean(True)
        if not valid_row:
            need = Boolean(False)
        if cute.arch.vote_any_sync(need):
            if i == 0:
                m_new = cute.arch.fmax(tmax, Float32(NEG_BIG))
                delta = -m_new
                neg_max = delta
            else:
                m_cur = -neg_max
                m_new = cute.arch.fmax(m_cur + tmax, m_cur)
                delta = m_cur - m_new
                c_scale = P.ex2_approx(delta)
                neg_max = -m_new
                row_sum = row_sum * c_scale
                if const_expr(prev is None):
                    cute.arch.mbarrier_wait(bars["o_done"] + (g - 1) % 2, (g - 1) // 2 & 1)
                else:
                    cute.arch.mbarrier_wait(prev[0], prev[1])
                P.fence_after_thread_sync()
                for c in cutlass.range_constexpr(ochunks):
                    o_col = tbase + o_col0 + 32 * c
                    o_vals = P.tmem_ld(tmem_lane0, o_col, "32x32b", 32)
                    P.wait_ld()
                    P.tmem_st(tmem_lane0, o_col, "32x32b", 32, o_vals * c_scale)
                P.wait_st()
        return (delta, neg_max, row_sum)

    @cute.jit
    def _masked_max_rolled(self, tmem_lane0, s_col, neg_max, scale_log2, tile_start, row_lim):
        """Masked tile's max of S scale + neg_max over the keys this row sees (bottom-right causal + segment end),
        4 trips of 32 keys re-read from TMEM (max: order-independent, so the same as the straight-line pass)."""
        tmax = Float32(NEG_INF)
        for c in range(4):
            x = P.tmem_ld(tmem_lane0, s_col + 32 * c, "32x32b", 32)
            P.wait_ld()
            k0 = tile_start + 32 * c
            for e in cutlass.range_constexpr(0, 32, 2):
                x0, x1 = cute.arch.fma_packed_f32x2(
                    (x[e], x[e + 1]), (scale_log2, scale_log2), (neg_max, neg_max)
                )
                x0 = cutlass.select_(k0 + e <= row_lim, x0, Float32(NEG_INF))
                x1 = cutlass.select_(k0 + e + 1 <= row_lim, x1, Float32(NEG_INF))
                tmax = cute.arch.fmax(tmax, cute.arch.fmax(x0, x1))
        return tmax

    @cute.jit
    def _exp_store_rolled(
        self,
        tmem_lane0,
        s_col,
        row_sum,
        neg_max,
        scale_log2,
        p_lo_full_mbar,
        masked: bool = False,
        delta=None,
        tile_start=None,
        row_lim=None,
    ):
        """Read 32 scores per iteration, accumulate probabilities in FP32, and publish BF16 pairs to PV."""
        words = 32 if self.compensate_pv else 16
        pw = cute.make_rmem_tensor(cute.make_layout((words,)), Uint32)
        sum0 = Float32(0.0)
        sum1 = Float32(0.0)
        for c in range(4):
            x = P.tmem_ld(tmem_lane0, s_col + 32 * c, "32x32b", 32)
            P.wait_ld()
            for e in cutlass.range_constexpr(0, 32, 2):
                x0, x1 = cute.arch.fma_packed_f32x2(
                    (x[e], x[e + 1]), (scale_log2, scale_log2), (neg_max, neg_max)
                )
                if const_expr(masked):
                    k0 = tile_start + 32 * c
                    x0 = cutlass.select_(k0 + e <= row_lim, x0, Float32(NEG_INF))
                    x1 = cutlass.select_(k0 + e + 1 <= row_lim, x1, Float32(NEG_INF))
                    x0, x1 = cute.arch.add_packed_f32x2((x0, x1), (delta, delta))
                p0 = P.ex2_approx(x0)
                p1 = P.ex2_approx(x1)
                sum0, sum1 = cute.arch.add_packed_f32x2((sum0, sum1), (p0, p1))
                pw[e // 2] = P.pack_bf16x2(p0, p1)
                if const_expr(self.compensate_pv):
                    rounded = cute.recast_tensor(pw, BFloat16)
                    pw[16 + e // 2] = P.pack_bf16x2(
                        p0 - Float32(rounded[e]), p1 - Float32(rounded[e + 1])
                    )
            P.tmem_st(tmem_lane0, s_col + words * c, "32x32b", words, pw)
            if c == 1:
                P.wait_st()
                P.fence_before_thread_sync()
                cute.arch.mbarrier_arrive(p_lo_full_mbar)
        return row_sum + (sum0 + sum1)

    @cute.jit
    def _softmax_loop(
        self,
        s_tmem_base,
        q,
        q_s_tok,
        out,
        out_s_tok,
        ws,
        cnt,
        cta,
        warp,
        lane,
        thread_idx,
        scale_log2,
        sched,
        bars,
    ) -> None:
        """Each softmax lane owns one query row and applies the bottom-right causal mask."""
        table, a, b, u0, u1, pt, na, units = sched
        r = 32 * warp + lane
        tmem_lane0 = 32 * warp
        valid_row = r < Int32(self.q_rows)
        rr = cutlass.min(r, Int32(self.q_rows - 1))
        token = rr // HEADS
        head = rr % HEADS
        live_head = valid_row
        if const_expr(self.four_heads):
            # Keep inactive query slots at zero for the warp-wide softmax decisions.
            live_head = valid_row & (head < Int32(4))
        elif warp == Int32(0):
            for uz in range(cta, units, na):
                if table[2 * uz + 1] == Int32(0):
                    rq = uz // self.kv_heads
                    hz = uz % self.kv_heads
                    for rz in range(self.q_rows):
                        dz = out + Int64(2) * (
                            Int64(rq * self.q_len + rz // HEADS) * Int64(out_s_tok)
                            + Int64((hz * HEADS + rz % HEADS) * HEAD_DIM + 4 * lane)
                        )
                        P.st_g_v2b32(dz, Uint32(0), Uint32(0))
        output_tile = cute.make_rmem_tensor(cute.make_layout((HEAD_DIM,)), Float32)
        buf = cute.make_rmem_tensor(cute.make_layout((16,)), Uint32)
        qbuf = cute.make_rmem_tensor(cute.make_layout((64,)), Uint32)
        tbase = Int32(0)
        g = Int32(0)
        e = Int32(0)
        for u in range(u0, u1 + 1):
            s0, s1, L, n, first = self._seg(table, u, a, b)
            req = u // self.kv_heads
            hk = u % self.kv_heads
            ntiles = (s1 - s0 + PPT - 1) // PPT
            if ntiles > Int32(0):
                key_end = cutlass.min(s1 * PAGE, L)
                new_from = L - self.q_len
                lim_all = cutlass.min(new_from, key_end)
                row_lim = cutlass.min(new_from + token, key_end - 1)
                q_row = q + Int64(2) * (
                    Int64(req * self.q_len + token) * Int64(q_s_tok)
                    + Int64((hk * HEADS + head) * HEAD_DIM)
                )
                for c in cutlass.range_constexpr(4):
                    for k4 in cutlass.range_constexpr(4):
                        w0 = Uint32(0)
                        w1 = Uint32(0)
                        w2 = Uint32(0)
                        w3 = Uint32(0)
                        if live_head:
                            w0, w1, w2, w3 = P.ld_g_v4b32_cg(q_row + Int64(64 * c + 16 * k4))
                        qbuf[16 * c + 4 * k4] = w0
                        qbuf[16 * c + 4 * k4 + 1] = w1
                        qbuf[16 * c + 4 * k4 + 2] = w2
                        qbuf[16 * c + 4 * k4 + 3] = w3
                if e == Int32(0):
                    cute.arch.barrier(
                        barrier_id=BAR_TMEM, number_of_threads=self.softmax_threads + 32
                    )
                    P.fence_after_thread_sync()
                    tbase = s_tmem_base[0]
                for c in cutlass.range_constexpr(4):
                    for k in cutlass.range_constexpr(16):
                        buf[k] = qbuf[16 * c + k]
                    P.tmem_st(tmem_lane0, tbase + TMEM_Q + 16 * c, "32x32b", 16, buf)
                P.wait_st()
                P.fence_before_thread_sync()
                cute.arch.mbarrier_arrive(bars["q_full"])
                neg_max = Float32(0.0)
                row_sum = Float32(0.0)
                for i in range(ntiles):
                    bb = g % 2
                    s_col = tbase + TMEM_S + bb * TILE
                    cute.arch.mbarrier_wait(bars["s_full"] + bb, g // 2 & 1)
                    P.fence_after_thread_sync()
                    tile_start = (s0 + PPT * i) * PAGE
                    if tile_start + TILE > lim_all:
                        neg_old = neg_max
                        tmax = self._masked_max_rolled(
                            tmem_lane0, s_col, neg_old, scale_log2, tile_start, row_lim
                        )
                        delta, neg_max, row_sum = self._update_max(
                            tmax, tmem_lane0, tbase, i, g, valid_row, neg_max, row_sum, bars
                        )
                        row_sum = self._exp_store_rolled(
                            tmem_lane0,
                            s_col,
                            row_sum,
                            neg_old,
                            scale_log2,
                            bars["p_lo_full"] + bb,
                            masked=True,
                            delta=delta,
                            tile_start=tile_start,
                            row_lim=row_lim,
                        )
                    else:
                        _, m0 = P.tmem_ld_red_max(tmem_lane0, s_col, 64)
                        _, m1 = P.tmem_ld_red_max(tmem_lane0, s_col + 64, 64)
                        P.wait_ld()
                        raw_max = cute.arch.fmax(m0, m1)
                        _, neg_max, row_sum = self._update_max(
                            raw_max * scale_log2 + neg_max,
                            tmem_lane0,
                            tbase,
                            i,
                            g,
                            valid_row,
                            neg_max,
                            row_sum,
                            bars,
                        )
                        row_sum = self._exp_store_rolled(
                            tmem_lane0, s_col, row_sum, neg_max, scale_log2, bars["p_lo_full"] + bb
                        )
                    P.wait_st()
                    P.fence_before_thread_sync()
                    cute.arch.mbarrier_arrive(bars["p_hi_full"] + bb)
                    g = g + 1
                last = g - 1
                cute.arch.mbarrier_wait(bars["o_done"] + last % 2, last // 2 & 1)
                P.fence_after_thread_sync()
                ovs = [
                    P.tmem_ld(tmem_lane0, tbase + TMEM_O + 64 * c, "32x32b", 64) for c in range(2)
                ]
                P.wait_ld()
                P.fence_before_thread_sync()
                cute.arch.mbarrier_arrive(bars["o_free"])
                inv = cutlass.select_(
                    row_sum > Float32(0.0), P.div_rn(Float32(1.0), row_sum), Float32(0.0)
                )
                for c in cutlass.range_constexpr(2):
                    cute.local_tile(output_tile, (64,), (c,)).store(ovs[c] * inv)
                c0, nc = self._contrib(first, n, pt, na)
                if nc == Int32(1):
                    if live_head:
                        dst = out + Int64(2) * (
                            Int64(req * self.q_len + token) * Int64(out_s_tok)
                            + Int64((hk * HEADS + head) * HEAD_DIM)
                        )
                        for e8 in cutlass.range_constexpr(16):
                            k = 8 * e8
                            P.st_g_v4b32(
                                dst + Int64(2 * k),
                                P.pack_bf16x2(output_tile[k], output_tile[k + 1]),
                                P.pack_bf16x2(output_tile[k + 2], output_tile[k + 3]),
                                P.pack_bf16x2(output_tile[k + 4], output_tile[k + 5]),
                                P.pack_bf16x2(output_tile[k + 6], output_tile[k + 7]),
                            )
                else:
                    if live_head:
                        slot = cta + u
                        dst = (
                            ws + Int64(slot) * Int64(self.slot_bytes) + Int64(r) * Int64(ROW_BYTES)
                        )
                        for e4 in cutlass.range_constexpr(32):
                            k = 4 * e4
                            P.st_g_v4f32(
                                dst + Int64(4 * k),
                                output_tile[k],
                                output_tile[k + 1],
                                output_tile[k + 2],
                                output_tile[k + 3],
                            )
                        lse = cutlass.select_(
                            row_sum > Float32(0.0),
                            P.lg2_approx(row_sum) - neg_max,
                            Float32(NEG_BIG),
                        )
                        P.st_g_f32(dst + Int64(LSE_OFF), lse)
                    if const_expr(not self.four_heads):
                        P.bar_sync(BAR_SOFTMAX, self.softmax_threads)
                        if thread_idx == Int32(0):
                            if const_expr(not self.decode_merge):
                                P.fence_acq_rel_gpu()
                            P.red_release_add_u32(cnt + Int64(8) * Int64(u), Uint32(1))
                e = e + 1

    @cute.jit
    def _merge_phase(
        self,
        table,
        plan,
        a,
        b,
        u0,
        u1,
        pt,
        na,
        ring,
        k_smem,
        out,
        out_s_tok,
        ws,
        cnt,
        cta,
        warp,
        lane,
        thread_idx,
    ) -> None:
        """Only the two boundary units of a CTA can need contributions from another CTA; a helper
        also merges rows of the unit in its `plan`."""
        if const_expr(not self.four_heads):
            scratch = Int32(ring.iterator.toint())
            P.bar_sync(BAR_MERGE, MERGE_THREADS)
            g0 = Int32(0)
            g1 = Int32(0)
            if const_expr(self.merge_helpers):
                P.bar_sync(BAR_PLAN, MERGE_THREADS + 32)
                g0 = plan[0]
                g1 = plan[1]
                hv = plan[2]
                # The helped unit has fewer contributors than the helper's own: it is usually
                # ready first.
                if hv >= Int32(0):
                    self._merge_unit(
                        table,
                        hv,
                        pt,
                        na,
                        out,
                        out_s_tok,
                        ws,
                        cnt,
                        cta,
                        warp,
                        lane,
                        thread_idx,
                        scratch,
                        plan[4],
                        plan[3],
                    )
            for u in range(u0, u1 + 1):
                if u == u0 or u == u1:
                    self._merge_unit(
                        table,
                        u,
                        pt,
                        na,
                        out,
                        out_s_tok,
                        ws,
                        cnt,
                        cta,
                        warp,
                        lane,
                        thread_idx,
                        scratch,
                        cutlass.select_(u == u0, g0, g1),
                    )

    @cute.jit
    def _helper_plan(self, table, meta, plan, cta: Int32) -> None:
        """One warp while the tiles stream: short units borrow interior CTAs of the longest unit as
        mergers. Every share is then one round, and each row keeps its one warp and merge order."""
        lane = cute.arch.lane_idx()
        u0 = meta[2]
        u1 = meta[3]
        pt = meta[4]
        na = meta[5]
        units = meta[6]
        one_round = (self.q_rows + MERGE_WARPS - 1) // MERGE_WARPS
        if lane == Int32(0):
            plan[0] = Int32(0)
            plan[1] = Int32(0)
            plan[2] = Int32(-1)
        cute.arch.sync_warp()
        # A single unit has no other unit to lend it mergers.
        if units > Int32(1):
            best = Int32(-1)
            small = Int32(0)
            ncs = []
            for j in cutlass.range_constexpr(MAX_UNITS // 32):
                u = lane + 32 * j
                key = Int32(-1)
                nc = Int32(0)
                if u < units:
                    cn = self._contrib(table[2 * u], (table[2 * u + 1] + PAGE - 1) // PAGE, pt, na)
                    nc = cn[1]
                    key = nc * MAX_UNITS + (MAX_UNITS - 1 - u)
                ncs.append(nc)
                best = cutlass.max(best, key)
                small = small | cutlass.select_(
                    (nc > Int32(1)) & (nc < Int32(one_round)), Int32(1), Int32(0)
                )
            for k in cutlass.range_constexpr(5):
                best = cutlass.max(best, cute.arch.shuffle_sync_bfly(best, offset=1 << k))
            if cute.arch.vote_ballot_sync(small != Int32(0)) != Uint32(0):
                big = MAX_UNITS - 1 - best % MAX_UNITS
                nc_big = best // MAX_UNITS
                cb = self._contrib(table[2 * big], (table[2 * big + 1] + PAGE - 1) // PAGE, pt, na)
                # Its interior CTAs have that unit alone and merge one round of it.
                pool = cutlass.select_(nc_big >= Int32(one_round), nc_big - 2, Int32(0))
                k_help = cta - cb[0] - 1
                carry = Int32(0)
                for j in cutlass.range_constexpr(MAX_UNITS // 32):
                    u = lane + 32 * j
                    nc = ncs[j]
                    need = cutlass.select_(
                        (nc > Int32(1)) & (nc < Int32(one_round)), Int32(one_round) - nc, Int32(0)
                    )
                    incl = need
                    for k in cutlass.range_constexpr(5):
                        v = cute.arch.shuffle_sync_up(incl, 1 << k)
                        incl = incl + cutlass.select_(lane >= Int32(1 << k), v, Int32(0))
                    off = carry + incl - need
                    grant = cutlass.min(need, cutlass.max(pool - off, Int32(0)))
                    if u < units:
                        if u == u0:
                            plan[0] = grant
                        if u == u1:
                            plan[1] = grant
                        if (k_help >= off) & (k_help < off + grant):
                            plan[2] = u
                            plan[3] = nc + k_help - off
                            plan[4] = grant
                    carry = carry + cute.arch.shuffle_sync(incl, 31)
        cute.arch.barrier_arrive(barrier_id=BAR_PLAN, number_of_threads=MERGE_THREADS + 32)

    @cute.jit
    def _merge_unit(
        self,
        table,
        u,
        pt,
        na,
        out,
        out_s_tok,
        ws,
        cnt,
        cta,
        warp,
        lane,
        thread_idx,
        scratch,
        helpers=0,
        slot=-1,
    ) -> None:
        """Weight FP32 partials by their log-sum-exp and round the merged output once to BF16.
        `helpers` CTAs take the merger slots after the contributors'; a helper passes its `slot`."""
        first = table[2 * u]
        L = table[2 * u + 1]
        n = (L + PAGE - 1) // PAGE
        c0, nc = self._contrib(first, n, pt, na)
        if nc > Int32(1):
            j = cta - c0
            readers = nc
            if const_expr(self.merge_helpers):
                j = cutlass.select_(Int32(slot) >= Int32(0), Int32(slot), j)
                readers = nc + Int32(helpers)
            R = self.q_rows
            mergers = nc
            if const_expr(self.boundary_merge):
                # The last contributor continues if its range reaches the next nonempty unit. It is
                # left out only while the others still merge the unit's rows in one round each.
                late = (c0 + nc) * pt // na > first + n + Int32(UNIT_OVERHEAD)
                late = late & ((nc - 1) * Int32(MERGE_WARPS) >= Int32(R))
                mergers = nc - cutlass.select_(late, Int32(1), Int32(0))
            if const_expr(self.merge_helpers):
                mergers = mergers + Int32(helpers)
            if const_expr(self.boundary_merge or self.merge_helpers):
                r0 = R * j // mergers
                r1 = cutlass.select_(j < mergers, R * (j + 1) // mergers, r0)
            else:
                r0 = R * j // nc
                r1 = R * (j + 1) // nc
            halves = Int32(0)
            if const_expr(self.half_merge):
                # With a merger for every half row, each merges at most one half: half the partial
                # loads per merging CTA, the same per-element arithmetic and partial grouping.
                halves = cutlass.select_(Int32(2 * R) <= mergers, Int32(1), Int32(0))
                v0 = 2 * R * j // mergers
                v1 = cutlass.select_(j < mergers, 2 * R * (j + 1) // mergers, v0)
                r0 = cutlass.select_(halves != Int32(0), v0, r0)
                r1 = cutlass.select_(halves != Int32(0), v1, r1)
            nrows = r1 - r0
            req = u // self.kv_heads
            hk = u % self.kv_heads
            if nrows > Int32(0):
                if const_expr(not self.four_heads):
                    if thread_idx == Int32(0):
                        cur = P.ld_acquire_u32(cnt + Int64(8) * Int64(u))
                        while cur < Uint32(nc):
                            P.nanosleep(64)
                            cur = P.ld_acquire_u32(cnt + Int64(8) * Int64(u))
                    P.bar_sync(BAR_MERGE, MERGE_THREADS)
                if const_expr(self.half_merge):
                    if halves != Int32(0):
                        self._merge_half(r0, nc, c0, u, out, out_s_tok, ws, warp, lane, scratch)
                wpr = cutlass.max(Int32(1), Int32(MERGE_WARPS) // nrows)
                rpr = Int32(MERGE_WARPS) // wpr
                rounds = (nrows + rpr - 1) // rpr
                if const_expr(self.half_merge):
                    rounds = rounds * (Int32(1) - halves)
                wr = warp // wpr
                grp = warp % wpr
                for rd in range(rounds):
                    row = r0 + rd * rpr + wr
                    active = (wr < rpr) & (row < r1)
                    if const_expr(self.four_heads):
                        active = active & (row % HEADS < Int32(4))
                    m = Float32(NEG_BIG)
                    ssum = Float32(0.0)
                    acc0 = Float32(0.0)
                    acc1 = Float32(0.0)
                    acc2 = Float32(0.0)
                    acc3 = Float32(0.0)
                    if active:
                        cnt_w = (nc - grp + wpr - 1) // wpr
                        for kb in range(0, cnt_w, MERGE_UNROLL):
                            lses = []
                            vals = []
                            for t in cutlass.range_constexpr(MERGE_UNROLL):
                                kk = grp + (kb + t) * wpr
                                okk = kb + t < cnt_w
                                kc = cutlass.select_(okk, kk, grp)
                                slot = c0 + kc + u
                                base = (
                                    ws
                                    + Int64(slot) * Int64(self.slot_bytes)
                                    + Int64(row) * Int64(ROW_BYTES)
                                )
                                if const_expr(self.decode_merge):
                                    pk = Int32(okk)
                                    lses.append(P.ld_g_f32_cg_p(base + Int64(LSE_OFF), pk, NEG_BIG))
                                    vals.append(
                                        P.ld_g_v4f32_cg_p(base + Int64(16) * Int64(lane), pk)
                                    )
                                else:
                                    lv = P.ld_g_f32_cg(base + Int64(LSE_OFF))
                                    lses.append(cutlass.select_(okk, lv, Float32(NEG_BIG)))
                                    vals.append(P.ld_g_v4f32_cg(base + Int64(16) * Int64(lane)))
                            for t in cutlass.range_constexpr(MERGE_UNROLL):
                                okk = kb + t < cnt_w
                                m_new = cute.arch.fmax(m, lses[t])
                                sc = P.ex2_approx(m - m_new)
                                w = cutlass.select_(
                                    okk, P.ex2_approx(lses[t] - m_new), Float32(0.0)
                                )
                                v = vals[t]
                                acc0 = acc0 * sc + v[0] * w
                                acc1 = acc1 * sc + v[1] * w
                                acc2 = acc2 * sc + v[2] * w
                                acc3 = acc3 * sc + v[3] * w
                                ssum = ssum * sc + w
                                m = m_new
                    sbase = scratch + warp * (4 * ROW_F)
                    P.st_s_v4f32(sbase + 16 * lane, acc0, acc1, acc2, acc3)
                    if lane == Int32(0):
                        P.st_s_f32(sbase + 4 * HEAD_DIM, m)
                        P.st_s_f32(sbase + 4 * HEAD_DIM + 4, ssum)
                    P.bar_sync(BAR_MERGE, MERGE_THREADS)
                    if active & (grp == Int32(0)):
                        mx = Float32(NEG_BIG)
                        for q2 in range(wpr):
                            mx = cute.arch.fmax(
                                mx, P.ld_s_f32(scratch + (warp + q2) * (4 * ROW_F) + 4 * HEAD_DIM)
                            )
                        r0_ = Float32(0.0)
                        r1_ = Float32(0.0)
                        r2_ = Float32(0.0)
                        r3_ = Float32(0.0)
                        tot = Float32(0.0)
                        for q2 in range(wpr):
                            sb = scratch + (warp + q2) * (4 * ROW_F)
                            mq = P.ld_s_f32(sb + 4 * HEAD_DIM)
                            sq = P.ld_s_f32(sb + 4 * HEAD_DIM + 4)
                            f = P.ex2_approx(mq - mx)
                            x0, x1, x2, x3 = P.ld_s_v4f32(sb + 16 * lane)
                            r0_ = r0_ + x0 * f
                            r1_ = r1_ + x1 * f
                            r2_ = r2_ + x2 * f
                            r3_ = r3_ + x3 * f
                            tot = tot + sq * f
                        inv = cutlass.select_(
                            tot > Float32(0.0), P.div_rn(Float32(1.0), tot), Float32(0.0)
                        )
                        token = row // HEADS
                        head = row % HEADS
                        dst = out + Int64(2) * (
                            Int64(req * self.q_len + token) * Int64(out_s_tok)
                            + Int64((hk * HEADS + head) * HEAD_DIM + 4 * lane)
                        )
                        P.st_g_v2b32(
                            dst,
                            P.pack_bf16x2(r0_ * inv, r1_ * inv),
                            P.pack_bf16x2(r2_ * inv, r3_ * inv),
                        )
                    P.bar_sync(BAR_MERGE, MERGE_THREADS)
            if const_expr(not self.four_heads):
                if thread_idx == Int32(0):
                    # The last CTA must observe all completions before it resets the counters.
                    old = P.atom_acq_rel_add_u32(cnt + Int64(8) * Int64(u) + Int64(4), Uint32(1))
                    if old == Uint32(readers - 1):
                        P.st_g_u32(cnt + Int64(8) * Int64(u), Uint32(0))
                        P.st_g_u32(cnt + Int64(8) * Int64(u) + Int64(4), Uint32(0))

    @cute.jit
    def _merge_half(self, v, nc, c0, u, out, out_s_tok, ws, warp, lane, scratch) -> None:
        """`_merge_unit`'s one-row merge (one partial group per warp) of half row v: row v // 2, dims
        64 (v % 2) on; each lane takes two dims."""
        row = v // 2
        dim = HEAD_DIM // 2 * (v % 2) + 2 * lane
        grp = warp
        m = Float32(NEG_BIG)
        ssum = Float32(0.0)
        acc0 = Float32(0.0)
        acc1 = Float32(0.0)
        cnt_w = (nc - grp + MERGE_WARPS - 1) // MERGE_WARPS
        for kb in range(0, cnt_w, MERGE_UNROLL):
            lses = []
            vals = []
            for t in cutlass.range_constexpr(MERGE_UNROLL):
                kk = grp + (kb + t) * MERGE_WARPS
                okk = kb + t < cnt_w
                kc = cutlass.select_(okk, kk, grp)
                slot = c0 + kc + u
                base = ws + Int64(slot) * Int64(self.slot_bytes) + Int64(row) * Int64(ROW_BYTES)
                pk = Int32(okk)
                lses.append(P.ld_g_f32_cg_p(base + Int64(LSE_OFF), pk, NEG_BIG))
                vals.append(P.ld_g_v2f32_cg_p(base + Int64(4) * Int64(dim), pk))
            for t in cutlass.range_constexpr(MERGE_UNROLL):
                okk = kb + t < cnt_w
                m_new = cute.arch.fmax(m, lses[t])
                sc = P.ex2_approx(m - m_new)
                w = cutlass.select_(okk, P.ex2_approx(lses[t] - m_new), Float32(0.0))
                v2 = vals[t]
                acc0 = acc0 * sc + v2[0] * w
                acc1 = acc1 * sc + v2[1] * w
                ssum = ssum * sc + w
                m = m_new
        sbase = scratch + warp * (4 * ROW_F)
        P.st_s_v2f32(sbase + 8 * lane, acc0, acc1)
        if lane == Int32(0):
            P.st_s_f32(sbase + 4 * HEAD_DIM, m)
            P.st_s_f32(sbase + 4 * HEAD_DIM + 4, ssum)
        P.bar_sync(BAR_MERGE, MERGE_THREADS)
        if grp == Int32(0):
            mx = Float32(NEG_BIG)
            for q2 in range(MERGE_WARPS):
                mx = cute.arch.fmax(mx, P.ld_s_f32(scratch + q2 * (4 * ROW_F) + 4 * HEAD_DIM))
            r0_ = Float32(0.0)
            r1_ = Float32(0.0)
            tot = Float32(0.0)
            for q2 in range(MERGE_WARPS):
                sb = scratch + q2 * (4 * ROW_F)
                mq = P.ld_s_f32(sb + 4 * HEAD_DIM)
                sq = P.ld_s_f32(sb + 4 * HEAD_DIM + 4)
                f = P.ex2_approx(mq - mx)
                x0, x1 = P.ld_s_v2f32(sb + 8 * lane)
                r0_ = r0_ + x0 * f
                r1_ = r1_ + x1 * f
                tot = tot + sq * f
            inv = cutlass.select_(tot > Float32(0.0), P.div_rn(Float32(1.0), tot), Float32(0.0))
            req = u // self.kv_heads
            hk = u % self.kv_heads
            token = row // HEADS
            head = row % HEADS
            dst = out + Int64(2) * (
                Int64(req * self.q_len + token) * Int64(out_s_tok)
                + Int64((hk * HEADS + head) * HEAD_DIM + dim)
            )
            P.st_g_u32(dst, P.pack_bf16x2(r0_ * inv, r1_ * inv))
        P.bar_sync(BAR_MERGE, MERGE_THREADS)

    @cute.kernel
    def merge(
        self, out: Int64, out_s_tok: Int32, seq: Int64, batch: Int32, ws: Int64, min_pages: Int32
    ):
        """Merge one TP16 request. Recompute the page partition before waiting for the partials."""
        tid, _, _ = cute.arch.thread_idx()
        cta, _, _ = cute.arch.block_idx()
        warp = cute.arch.make_warp_uniform(cute.arch.warp_idx())
        lane = cute.arch.lane_idx()
        if const_expr(self.pdl):
            cute.arch.griddepcontrol_launch_dependents()
        alloc = cutlass.memory.SmemAllocator()
        table = alloc.allocate_tensor(Int32, cute.make_layout(2 * MAX_UNITS), byte_alignment=16)
        meta = alloc.allocate_tensor(Int32, cute.make_layout(META_N), byte_alignment=16)
        scratch = alloc.allocate_tensor(
            Float32, cute.make_layout(MERGE_WARPS * ROW_F), byte_alignment=16
        )
        if warp == Int32(0):
            self._schedule(seq, batch, table, meta, cta, min_pages)
        cute.arch.barrier()
        if meta[0] < meta[1]:
            if const_expr(self.pdl):
                cute.arch.griddepcontrol_wait()
            self._merge_unit(
                table,
                Int32(0),
                meta[4],
                meta[5],
                out,
                out_s_tok,
                ws,
                Int64(0),
                cta,
                warp,
                lane,
                tid,
                Int32(scratch.iterator.toint()),
            )
        # A padding request owns no pages, so all CTAs of the first grid exit without stores.
        elif (cta == Int32(0)) & (meta[4] == Int32(0)):
            if const_expr(self.pdl):
                cute.arch.griddepcontrol_wait()
            for row in range(warp, self.q_len * 4, MERGE_WARPS):
                dst = out + Int64(2) * (
                    Int64(row // 4) * Int64(out_s_tok) + Int64((row % 4) * HEAD_DIM + 4 * lane)
                )
                P.st_g_v2b32(dst, Uint32(0), Uint32(0))


PagedGlobalAttentionKernel.kernel.set_name_prefix(
    PagedGlobalAttentionKernel.__name__, remove_cutlass_symbol=True, keep_mangled_name=False
)
PagedGlobalAttentionKernel.merge.set_name_prefix(
    PagedGlobalAttentionKernel.__name__, remove_cutlass_symbol=True, keep_mangled_name=False
)
