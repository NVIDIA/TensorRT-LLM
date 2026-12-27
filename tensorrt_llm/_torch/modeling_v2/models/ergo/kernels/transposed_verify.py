# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Transpose the two attention products to keep one key or output dimension per TMEM lane.

The 12 softmax warps split the nine tokens into three groups of four warps.
Each group owns all eight query heads for three tokens. The transposed products
and parallel softmax change the FP32 accumulation and reduction order.
The kernel rounds probabilities and final outputs to BF16.
"""

from __future__ import annotations

import cutlass
import cutlass.cute as cute
from cutlass import Boolean, Float8E4M3FN, Float32, Int32, Int64, Uint32, Uint64, const_expr
from cutlass._mlir.dialects import nvvm
from cutlass.experimental.cuda import TensorMap

from . import paged_attention_ptx as P
from .paged_attention_kernel import (
    BAR_SOFTMAX,
    BAR_TMEM,
    LSE_OFF,
    META_N,
    NEG_BIG,
    NEG_INF,
    PLAN_N,
    PPT,
    RESCALE,
    ROW_BYTES,
    TILE,
    PagedGlobalAttentionKernel,
)
from .paged_verify_launch import HEAD_DIM, HEADS, MAX_UNITS, PAGE, QUERY_ROWS

BAR_SMX = 4
BAR_SMXA = 7
NQ_MAX = 80
TM_K = 0
TM_V = 128
TM_S = 256
DQ_THREADS = 128
W_KDQ0, W_VDQ0 = 12, 16
W_TMAK, W_TMAV, W_MMA, W_SCHED = 20, 21, 22, 23
REG_SOFTMAX, REG_DEQUANT, REG_OTHER = 112, 56, 32


def _sum_schedule(n: int) -> tuple[list[tuple[int, int, int]], int]:
    """Each shuffle halves the number of values that a lane holds."""
    steps = []
    for bit in (16, 8, 4, 2, 1):
        half = (n + 1) // 2
        steps.append((bit, n, half))
        n = half
    return steps, n


class TransposedVerifyKernel(PagedGlobalAttentionKernel):
    """Stage four E4M3 tiles and use two TMEM buffers for each of K and V."""

    warps = 24
    fp8_stages = 4
    supported_kv_heads = (1, 8)
    tile_columns = NQ_MAX
    tokens_per_group = QUERY_ROWS // 3
    output_col = TM_S + 2 * tile_columns
    query_half = tile_columns * 128
    prob_stride = (tile_columns // 16) * 256
    prob_bytes = 16 * prob_stride

    def __init__(
        self,
        kv_heads: int,
        ctas: int,
        *,
        pdl: bool,
        boundary_merge: bool = False,
        half_merge: bool = False,
        merge_helpers: bool = False,
    ) -> None:
        super().__init__(
            QUERY_ROWS,
            kv_heads,
            ctas,
            pdl=pdl,
            boundary_merge=boundary_merge,
            half_merge=half_merge,
        )
        self.softmax_warps = 12
        self.softmax_threads = 32 * self.softmax_warps
        self.merge_helpers = merge_helpers and self.decode_merge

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
        thread_idx, _, _ = cute.arch.thread_idx()
        cta, _, _ = cute.arch.block_idx()
        warp = cute.arch.make_warp_uniform(cute.arch.warp_idx())
        lane = cute.arch.lane_idx()
        if const_expr(self.pdl):
            cute.arch.griddepcontrol_launch_dependents()
        alloc = cutlass.memory.SmemAllocator()
        tile_elems = TILE * HEAD_DIM
        ring = alloc.allocate_tensor(
            Float8E4M3FN, cute.make_layout((tile_elems, 2, self.fp8_stages)), byte_alignment=1024
        )
        q_s = alloc.allocate_tensor(
            Uint32, cute.make_layout(2 * self.query_half // 4), byte_alignment=1024
        )
        p_s = alloc.allocate_tensor(
            Uint32, cute.make_layout(2 * self.prob_bytes // 4), byte_alignment=1024
        )
        table = alloc.allocate_tensor(Int32, cute.make_layout(2 * MAX_UNITS), byte_alignment=16)
        meta = alloc.allocate_tensor(Int32, cute.make_layout(META_N), byte_alignment=16)
        s_tmem_base = alloc.allocate_tensor(Int32, cute.make_layout(1), byte_alignment=8)
        mb = alloc.allocate_array(Int64, 64, byte_alignment=8)
        sm = alloc.allocate_tensor(Float32, cute.make_layout(9 * NQ_MAX), byte_alignment=16)
        vfl = alloc.allocate_tensor(Int32, cute.make_layout(24), byte_alignment=16)
        plan = meta
        if const_expr(self.merge_helpers):
            plan = alloc.allocate_tensor(Int32, cute.make_layout(PLAN_N), byte_alignment=16)
        q_base = Int32(q_s.iterator.toint())
        p_base = Int32(p_s.iterator.toint())
        sm_base = Int32(sm.iterator.toint())
        fp8_k_full = mb + 0
        fp8_k_empty = mb + 5
        fp8_v_full = mb + 10
        fp8_v_empty = mb + 15
        kt_full = mb + 20
        kt_empty = mb + 22
        vt_full = mb + 24
        vt_empty = mb + 26
        s_full = mb + 28
        p_full = mb + 30
        o_done = mb + 32
        q_full = mb + 34
        o_free = mb + 35
        s_empty = mb + 36
        vbar = mb + 38
        if warp == Int32(W_SCHED):
            self._schedule(seq, batch, table, meta, cta, min_pages)
            with cute.arch.elect_one():
                P.tma_prefetch_desc(kv_tmap.get_ptr().toint())
        if warp == Int32(W_MMA):
            with cute.arch.elect_one():
                for s in cutlass.range_constexpr(self.fp8_stages):
                    cute.arch.mbarrier_init(fp8_k_full + s, 1)
                    cute.arch.mbarrier_init(fp8_k_empty + s, DQ_THREADS)
                    cute.arch.mbarrier_init(fp8_v_full + s, 1)
                    cute.arch.mbarrier_init(fp8_v_empty + s, DQ_THREADS)
                for b2 in cutlass.range_constexpr(2):
                    cute.arch.mbarrier_init(kt_full + b2, DQ_THREADS)
                    cute.arch.mbarrier_init(kt_empty + b2, 1)
                    cute.arch.mbarrier_init(vt_full + b2, DQ_THREADS)
                    cute.arch.mbarrier_init(vt_empty + b2, 1)
                    cute.arch.mbarrier_init(s_full + b2, 1)
                    cute.arch.mbarrier_init(p_full + b2, self.softmax_threads)
                    cute.arch.mbarrier_init(o_done + b2, 1)
                cute.arch.mbarrier_init(q_full, self.softmax_threads)
                cute.arch.mbarrier_init(o_free, self.softmax_threads)
                for b2 in cutlass.range_constexpr(2):
                    cute.arch.mbarrier_init(s_empty + b2, self.softmax_warps)
                for v6 in cutlass.range_constexpr(6):
                    cute.arch.mbarrier_init(vbar + v6, 4)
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
        # Q, P, and E4M3 tiles occupy shared memory. Each of K, V and S has two TMEM slots.
        tmem_bar_threads = self.softmax_threads + 2 * DQ_THREADS + 32
        bars = dict(
            fp8_k_full=fp8_k_full,
            fp8_k_empty=fp8_k_empty,
            fp8_v_full=fp8_v_full,
            fp8_v_empty=fp8_v_empty,
            kt_full=kt_full,
            kt_empty=kt_empty,
            vt_full=vt_full,
            vt_empty=vt_empty,
            s_full=s_full,
            p_full=p_full,
            o_done=o_done,
            q_full=q_full,
            o_free=o_free,
            s_empty=s_empty,
            vbar=vbar,
        )
        sched = (table, a, b, u0, u1, pt, na, meta[6])
        if warp >= Int32(W_TMAK):
            cute.arch.setmaxregister_decrease(REG_OTHER)
            if warp == Int32(W_TMAK):
                self._tma_loop(kv_tmap, ring, ring, tab, tab_s_req, Int32(0), sched, bars, 0)
            elif warp == Int32(W_TMAV):
                self._tma_loop(kv_tmap, ring, ring, tab, tab_s_req, tab_s_kv, sched, bars, 1)
            elif warp == Int32(W_MMA):
                if const_expr(self.pdl):
                    cute.arch.griddepcontrol_wait()
                P.tmem_alloc(s_tmem_base.iterator)
                cute.arch.relinquish_tmem_alloc_permit()
                P.fence_before_thread_sync()
                cute.arch.barrier_arrive(barrier_id=BAR_TMEM, number_of_threads=tmem_bar_threads)
                cute.arch.sync_warp()
                P.fence_after_thread_sync()
                self._mma_lookahead(q_base, p_base, s_tmem_base[0], sched, bars)
            elif warp == Int32(W_SCHED):
                if const_expr(self.merge_helpers):
                    self._helper_plan(table, meta, plan, cta)
        elif warp >= Int32(W_VDQ0):
            cute.arch.setmaxregister_decrease(REG_DEQUANT)
            cute.arch.barrier(barrier_id=BAR_TMEM, number_of_threads=tmem_bar_threads)
            P.fence_after_thread_sync()
            tb = s_tmem_base[0]
            self._dequantize_values(ring, tb, warp - Int32(W_VDQ0), lane, sched, bars)
        elif warp >= Int32(W_KDQ0):
            cute.arch.setmaxregister_decrease(REG_DEQUANT)
            cute.arch.barrier(barrier_id=BAR_TMEM, number_of_threads=tmem_bar_threads)
            P.fence_after_thread_sync()
            tb = s_tmem_base[0]
            self._dequantize_keys(ring, tb, warp - Int32(W_KDQ0), lane, sched, bars)
        else:
            cute.arch.setmaxregister_increase(REG_SOFTMAX)
            if const_expr(self.pdl):
                cute.arch.griddepcontrol_wait()
            self._softmax(
                s_tmem_base,
                tmem_bar_threads,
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
                q_base,
                p_base,
                sm_base,
                Int32(vfl.iterator.toint()),
                meta,
            )
            self._merge_phase(
                table,
                plan,
                a,
                b,
                u0,
                u1,
                pt,
                na,
                ring,
                ring,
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
    def _dequantize_keys(self, ring, tbase, dw, lane, sched, bars) -> None:
        """Widen K into TMEM. Each lane owns one key."""
        table, a, b, u0, u1, pt, na, units = sched
        key = 32 * dw + lane
        sw = key & 7
        fs = self.fp8_stages
        words = cute.make_rmem_tensor(cute.make_layout((32,)), Uint32)
        g = Int32(0)
        for u in range(u0, u1 + 1):
            s0, s1, L, n, first = self._seg(table, u, a, b)
            key_end = cutlass.min(s1 * PAGE, L)
            ntiles = (s1 - s0 + PPT - 1) // PPT
            for i in range(ntiles):
                tile_start = (s0 + PPT * i) * PAGE
                valid = key_end - tile_start
                ok = key < valid
                partial = valid < Int32(TILE)
                f = g % fs
                kb = g % 2
                cute.arch.mbarrier_wait(bars["fp8_k_full"] + f, g // fs & 1)
                row = Int32(ring[None, 0, f].iterator.toint()) + key * 128
                if g >= 2:
                    cute.arch.mbarrier_wait(bars["kt_empty"] + kb, g // 2 - 1 & 1)
                for h in cutlass.range_constexpr(2):
                    raw = []
                    for c4 in cutlass.range_constexpr(4):
                        raw.append(P.ld_s_v4b32(row + ((Int32(4 * h + c4) ^ sw) << 4)))
                    if const_expr(h == 1):
                        cute.arch.mbarrier_arrive(bars["fp8_k_empty"] + f)
                    for c4 in cutlass.range_constexpr(4):
                        w4 = raw[c4]
                        for k in cutlass.range_constexpr(4):
                            lo, hi = P.e4m3x4_to_bf16x4(w4[k])
                            words[8 * c4 + 2 * k] = lo
                            words[8 * c4 + 2 * k + 1] = hi
                    if partial:
                        for j in cutlass.range_constexpr(32):
                            words[j] = Uint32(cutlass.select_(ok, words[j], Uint32(0)))
                    P.tmem_st(32 * dw, tbase + TM_K + 64 * kb + 32 * h, "32x32b", 32, words)
                P.wait_st()
                P.fence_before_thread_sync()
                cute.arch.mbarrier_arrive(bars["kt_full"] + kb)
                g = g + 1

    @cute.jit
    def _dequantize_values(self, ring, tbase, dw, lane, sched, bars) -> None:
        """Transpose V on load. Each TMEM lane holds one output dimension."""
        table, a, b, u0, u1, pt, na, units = sched
        fs = self.fp8_stages
        q4 = lane & 3
        vals = cute.make_rmem_tensor(cute.make_layout((32,)), Uint32)
        g = Int32(0)
        for u in range(u0, u1 + 1):
            s0, s1, L, n, first = self._seg(table, u, a, b)
            key_end = cutlass.min(s1 * PAGE, L)
            ntiles = (s1 - s0 + PPT - 1) // PPT
            for i in range(ntiles):
                tile_start = (s0 + PPT * i) * PAGE
                valid = key_end - tile_start
                f = g % fs
                vb = g % 2
                cute.arch.mbarrier_wait(bars["fp8_v_full"] + f, g // fs & 1)
                vbase = Int32(ring[None, 1, f].iterator.toint())
                if g >= 2:
                    cute.arch.mbarrier_wait(bars["vt_empty"] + vb, g // 2 - 1 & 1)
                partial = valid < Int32(TILE)
                for dh in cutlass.range_constexpr(2):
                    regs = []
                    for kb in cutlass.range_constexpr(4):
                        rk = 32 * kb + lane
                        chk = 2 * dw + dh ^ rk & 7
                        regs.append(P.ldsm_x2_trans_b8(vbase + rk * 128 + (chk << 4)))
                    if const_expr(dh == 1):
                        cute.arch.mbarrier_arrive(bars["fp8_v_empty"] + f)
                    for kb in cutlass.range_constexpr(4):
                        r = regs[kb]
                        for m in cutlass.range_constexpr(2):
                            for dd in cutlass.range_constexpr(2):
                                lo, hi = P.e4m3x4_to_bf16x4(r[2 * m + dd])
                                vals[8 * kb + 4 * m + 2 * dd] = lo
                                vals[8 * kb + 4 * m + 2 * dd + 1] = hi
                    if partial:
                        for kb in cutlass.range_constexpr(4):
                            for m in cutlass.range_constexpr(2):
                                k0 = 32 * kb + 16 * m + 4 * q4
                                for dd in cutlass.range_constexpr(2):
                                    j = 8 * kb + 4 * m + 2 * dd
                                    vals[j] = Uint32(vals[j] & self._pair_mask(k0, valid))
                                    vals[j + 1] = Uint32(
                                        vals[j + 1] & self._pair_mask(k0 + 2, valid)
                                    )
                    P.tmem_st(32 * dw + 16 * dh, tbase + TM_V + 64 * vb, "16x256b", 8, vals)
                P.wait_st()
                P.fence_before_thread_sync()
                cute.arch.mbarrier_arrive(bars["vt_full"] + vb)
                g = g + 1

    def _pair_mask(self, k0: Int32, valid: Int32) -> Uint32:
        m_lo = cutlass.select_(k0 < valid, Uint32(0x0000FFFF), Uint32(0))
        m_hi = cutlass.select_(k0 + 1 < valid, Uint32(0xFFFF0000), Uint32(0))
        return m_lo | m_hi

    @cute.jit
    def _mma_lookahead(self, q_base, p_base, tbase, sched, bars) -> None:
        """Run K times Q transpose two tiles ahead of V transpose times P transpose."""
        table, a, b, u0, u1, pt, na, units = sched
        g = Int32(0)
        e = Int32(0)
        for u in range(u0, u1 + 1):
            s0, s1, L, n, first = self._seg(table, u, a, b)
            ntiles = (s1 - s0 + PPT - 1) // PPT
            if ntiles > Int32(0):
                cute.arch.mbarrier_wait(bars["q_full"], e & 1)
                P.fence_after_thread_sync()
                self._issue_score(q_base, tbase, g, bars)
                if ntiles > Int32(1):
                    self._issue_score(q_base, tbase, g + 1, bars)
                for i in range(ntiles):
                    if i + 2 < ntiles:
                        self._issue_score(q_base, tbase, g + i + 2, bars)
                    self._issue_values(p_base, tbase, g + i, i == Int32(0), e, bars)
                g = g + ntiles
                e = e + 1
        cute.arch.mbarrier_wait(bars["o_free"], e - 1 & 1)
        P.fence_after_thread_sync()
        P.tmem_dealloc()

    @cute.jit
    def _issue_score(self, q_base, tbase, g, bars) -> None:
        if g >= Int32(2):
            cute.arch.mbarrier_wait(bars["s_empty"] + g % 2, (g - 2) // 2 & 1)
        kb = g % 2
        cute.arch.mbarrier_wait(bars["kt_full"] + kb, g // 2 & 1)
        P.fence_after_thread_sync()
        idesc = P.make_bf16_idesc(128, self.tile_columns)
        s_tm = tbase + TM_S + kb * self.tile_columns
        for h in cutlass.range_constexpr(2):
            q_desc = P.make_sdesc_128b_swizzle(0) | Uint64(
                q_base + h * self.query_half >> 4 & 16383
            )
            for k in cutlass.range_constexpr(4):
                acc = Int32(1) if const_expr(h > 0 or k > 0) else Int32(0)
                P.mma_ts_f16(
                    s_tm, tbase + TM_K + 64 * kb + 32 * h + 8 * k, q_desc + 2 * k, idesc, acc
                )
        P.commit(bars["kt_empty"] + kb)
        P.commit(bars["s_full"] + kb)

    @cute.jit
    def _issue_values(self, p_base, tbase, g, first, e, bars) -> None:
        bb = g % 2
        if first:
            if e > Int32(0):
                cute.arch.mbarrier_wait(bars["o_free"], e - 1 & 1)
        cute.arch.mbarrier_wait(bars["p_full"] + bb, g // 2 & 1)
        cute.arch.mbarrier_wait(bars["vt_full"] + bb, g // 2 & 1)
        P.fence_after_thread_sync()
        idesc = P.make_bf16_idesc(128, self.tile_columns, transpose_b=True)
        p_desc = P.make_sdesc_sw32(256, self.prob_stride) | Uint64(
            p_base + bb * self.prob_bytes >> 4 & 16383
        )
        acc0 = cutlass.select_(first, Int32(0), Int32(1))
        for k in cutlass.range_constexpr(8):
            acc = Int32(1) if const_expr(k > 0) else acc0
            P.mma_ts_f16(
                tbase + self.output_col,
                tbase + TM_V + 64 * bb + 8 * k,
                p_desc + (2 * self.prob_stride >> 4) * k,
                idesc,
                acc,
            )
        P.commit(bars["vt_empty"] + bb)
        P.commit(bars["o_done"] + bb)

    def _load_group(self, lane0: Int32, col: Int32, ch: Int32) -> list[Float32]:
        # A warp group holds three tokens, each with eight query heads.
        start = col + 24 * ch
        low = P.tmem_ld(lane0, start, "32x32b", 16)
        high = P.tmem_ld(lane0, start + 16, "32x32b", 8)
        return [low[j] for j in range(16)] + [high[j] for j in range(8)]

    @cute.jit
    def _softmax(
        self,
        s_tmem_base,
        tmem_bar_threads: cutlass.Constexpr,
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
        q_base,
        p_base,
        sm_base,
        vfl,
        meta_t,
    ) -> None:
        """Each group votes to rescale its own query rows while it publishes the preceding probability tile."""
        table, a, b, u0, u1, pt, na, units = sched
        R = self.q_rows
        NQ = self.tile_columns
        NV = 8 * self.tokens_per_group
        SMT = self.softmax_threads
        th = thread_idx
        q4 = warp % 4
        ch = warp // 4
        key = 32 * q4 + lane
        lane0 = 32 * q4
        # Byte offsets for row state, four warp reductions and the normalized result.
        s_negm = sm_base
        s_delta = sm_base + 4 * NQ_MAX
        s_cfac = sm_base + 8 * NQ_MAX
        s_xb = sm_base + 12 * NQ_MAX
        s_inv = sm_base + 28 * NQ_MAX
        s_lse = sm_base + 32 * NQ_MAX
        if warp == Int32(0):
            for uz in range(cta, units, na):
                if table[2 * uz + 1] == Int32(0):
                    rq = uz // self.kv_heads
                    hz = uz % self.kv_heads
                    for rz in range(R):
                        dz = out + Int64(2) * (
                            Int64(rq * self.q_len + rz // HEADS) * Int64(out_s_tok)
                            + Int64((hz * HEADS + rz % HEADS) * HEAD_DIM + 4 * lane)
                        )
                        P.st_g_v2b32(dz, Uint32(0), Uint32(0))
        for idx in range(th, (NQ - R) * 16, SMT):
            rowz = R + idx // 16
            c16 = idx % 16
            P.st_s_v4b32(
                q_base + c16 // 8 * self.query_half + rowz * 128 + ((c16 % 8 ^ rowz % 8) << 4),
                Uint32(0),
                Uint32(0),
                Uint32(0),
                Uint32(0),
            )
        if ch == Int32(0):
            for bz in cutlass.range_constexpr(2):
                for cz in cutlass.range_constexpr(R // 8, NQ // 8):
                    P.st_s_v4b32(
                        self._probability_address(p_base + bz * self.prob_bytes, key, Int32(cz)),
                        Uint32(0),
                        Uint32(0),
                        Uint32(0),
                        Uint32(0),
                    )
        for zr in range(th, 9 * NQ_MAX, SMT):
            P.st_s_f32(sm_base + 4 * zr, Float32(0.0))
        cute.arch.barrier(barrier_id=BAR_SMXA, number_of_threads=SMT)
        cute.arch.barrier(barrier_id=BAR_TMEM, number_of_threads=tmem_bar_threads)
        P.fence_after_thread_sync()
        tbase = s_tmem_base[0]
        lsum = cute.make_rmem_tensor(cute.make_layout((NV,)), Float32)
        x = cute.make_rmem_tensor(cute.make_layout((NV,)), Float32)
        negr = cute.make_rmem_tensor(cute.make_layout((NV,)), Float32)
        bar_h = Int32(BAR_SMX) + ch
        vf = vfl + 32 * ch
        vb = bars["vbar"] + 2 * ch
        g = Int32(0)
        for u in range(u0, u1 + 1):
            s0, s1, L, n, first = self._seg(table, u, a, b)
            req = u // self.kv_heads
            hk = u % self.kv_heads
            ntiles = (s1 - s0 + PPT - 1) // PPT
            if ntiles > Int32(0):
                key_end = cutlass.min(s1 * PAGE, L)
                new_from = L - self.q_len
                lim_all = cutlass.min(new_from, key_end)
                self._stage_query(q, q_s_tok, req, hk, th, q_base)
                cute.arch.fence_view_async_shared()
                cute.arch.mbarrier_arrive(bars["q_full"])
                for r in cutlass.range_constexpr(NV):
                    lsum[r] = Float32(0.0)
                    negr[r] = Float32(0.0)
                if th < Int32(R):
                    P.st_s_f32(s_negm + 4 * th, Float32(0.0))
                cute.arch.barrier(barrier_id=BAR_SMXA, number_of_threads=SMT)
                d_full = lim_all - s0 * PAGE
                nfull = cutlass.min(ntiles, cutlass.max(d_full, Int32(0)) // TILE)
                for ph in cutlass.range_constexpr(2):
                    t_lo = Int32(0) if const_expr(ph == 0) else nfull
                    t_hi = nfull if const_expr(ph == 0) else ntiles
                    for i in range(t_lo, t_hi):
                        bb = g % 2
                        cute.arch.mbarrier_wait(bars["s_full"] + bb, g // 2 & 1)
                        P.fence_after_thread_sync()
                        tile_start = (s0 + PPT * i) * PAGE
                        sv = self._load_group(lane0, tbase + TM_S + bb * NQ, ch)
                        P.wait_ld()
                        P.fence_before_thread_sync()
                        if lane == Int32(0):
                            cute.arch.mbarrier_arrive(bars["s_empty"] + bb)
                        kabs = tile_start + key
                        self._scale(x, sv, negr, scale_log2)
                        if const_expr(ph == 1):
                            self._mask(x, kabs, new_from, key_end, ch)
                        tmax = self._maximum(x, NV)
                        need = cutlass.select_(
                            (tmax > Float32(RESCALE)) | (i == Int32(0)), Int32(1), Int32(0)
                        )
                        anyv = cute.arch.vote_any_sync(need != Int32(0))
                        # One writer per warp. Use alternating slots until every warp has read the votes.
                        flags = vf + 16 * bb
                        if lane == Int32(0):
                            P.st_s_s32(flags + 4 * q4, cutlass.select_(anyv, Int32(1), Int32(0)))
                            cute.arch.mbarrier_arrive(vb + bb)
                        if i > Int32(0):
                            cute.arch.fence_view_async_shared()
                            cute.arch.mbarrier_arrive(bars["p_full"] + (g - 1) % 2)
                        cute.arch.mbarrier_wait(vb + bb, g // 2 & 1)
                        v0, v1, v2, v3 = P.ld_s_v4b32(flags)
                        if (v0 | v1 | v2 | v3) != Uint32(0):
                            self._rescale(
                                x,
                                lsum,
                                negr,
                                i,
                                g,
                                lane,
                                ch,
                                q4,
                                th,
                                lane0,
                                tbase,
                                bars,
                                s_negm,
                                s_delta,
                                s_cfac,
                                s_xb,
                                bar_h,
                            )
                        if g >= Int32(2):
                            cute.arch.mbarrier_wait(bars["o_done"] + bb, (g - 2) // 2 & 1)
                        self._store_probabilities(x, lsum, p_base + bb * self.prob_bytes, key, ch)
                        g = g + 1
                cute.arch.fence_view_async_shared()
                cute.arch.mbarrier_arrive(bars["p_full"] + (g - 1) % 2)
                # Reload the segment geometry to keep it out of the tile loop's register set.
                _, _, _, nx, firstx = self._seg(table, u, a, b)
                ctax, _, _ = cute.arch.block_idx()
                self._finish_segment(
                    lsum,
                    g - 1,
                    u // self.kv_heads,
                    u % self.kv_heads,
                    u,
                    firstx,
                    nx,
                    meta_t[4],
                    meta_t[5],
                    ctax,
                    lane,
                    ch,
                    q4,
                    th,
                    key,
                    lane0,
                    tbase,
                    out,
                    out_s_tok,
                    ws,
                    cnt,
                    bars,
                    s_negm,
                    s_xb,
                    s_inv,
                    s_lse,
                )

    @cute.jit
    def _probability_address(self, pbuf, key, c):
        # The SW32 layout swizzles the two eight-head chunks in each 16-row atom.
        return (
            pbuf
            + (key >> 3) * self.prob_stride
            + c // 2 * 256
            + (key & 7) * 32
            + ((c % 2 ^ key >> 2 & 1) << 4)
        )

    @cute.jit
    def _stage_query(self, q, q_s_tok, req, hk, th, q_base) -> None:
        R = self.q_rows
        SMT = self.softmax_threads
        nck = R * 16
        per = (nck + SMT - 1) // SMT
        ld = []
        for j in cutlass.range_constexpr(per):
            ci = th + SMT * j
            cic = cutlass.min(ci, Int32(nck - 1))
            row = cic // 16
            c16 = cic % 16
            src = q + Int64(2) * (
                Int64(req * self.q_len + row // HEADS) * Int64(q_s_tok)
                + Int64((hk * HEADS + row % HEADS) * HEAD_DIM + 8 * c16)
            )
            ld.append(P.ld_g_v4b32_cg(src))
        for j in cutlass.range_constexpr(per):
            ci = th + SMT * j
            if ci < Int32(nck):
                row = ci // 16
                c16 = ci % 16
                w0, w1, w2, w3 = ld[j]
                P.st_s_v4b32(
                    q_base + c16 // 8 * self.query_half + row * 128 + ((c16 % 8 ^ row % 8) << 4),
                    w0,
                    w1,
                    w2,
                    w3,
                )

    def _scale(
        self, x: cute.Tensor, sv: list[Float32], negr: cute.Tensor, scale_log2: Float32
    ) -> None:
        for j in range(self.tokens_per_group):
            for p2 in range(4):
                r = 8 * j + 2 * p2
                x0, x1 = cute.arch.fma_packed_f32x2(
                    (sv[r], sv[r + 1]), (scale_log2, scale_log2), (negr[r], negr[r + 1])
                )
                x[r] = x0
                x[r + 1] = x1

    def _mask(
        self, x: cute.Tensor, kabs: Int32, new_from: Int32, key_end: Int32, ch: Int32
    ) -> None:
        """Causal visibility ends at the query position or the last key of this segment."""
        for j in range(self.tokens_per_group):
            c = 3 * ch + j
            ok = kabs <= cutlass.min(new_from + c, key_end - 1)
            for k in range(8):
                x[8 * j + k] = cutlass.select_(ok, x[8 * j + k], Float32(NEG_INF))

    def _maximum(self, x: cute.Tensor, n: int) -> Float32:
        m = [x[r] for r in range(n)]
        while len(m) > 1:
            nxt = []
            k = 0
            while k + 2 < len(m):
                nxt.append(P.fmax3(m[k], m[k + 1], m[k + 2]))
                k += 3
            if len(m) - k == 2:
                nxt.append(cute.arch.fmax(m[k], m[k + 1]))
            elif len(m) - k == 1:
                nxt.append(m[k])
            m = nxt
        return m[0]

    @cute.jit
    def _rescale(
        self,
        x,
        lsum,
        negr,
        i,
        g,
        lane,
        ch,
        q4,
        th,
        lane0,
        tbase,
        bars,
        s_negm,
        s_delta,
        s_cfac,
        s_xb,
        bar_h,
    ) -> None:
        """Update row offsets and multiply both the previous sum and the previous output by the same factor."""
        R = self.q_rows
        wm = []
        for r in cutlass.range_constexpr(8 * self.tokens_per_group):
            wm.append(cute.arch.warp_redux_sync(x[r], "fmax"))
        if lane == Int32(0):
            for j in cutlass.range_constexpr(self.tokens_per_group):
                c = 3 * ch + j
                for h4 in cutlass.range_constexpr(2):
                    P.st_s_v4f32(
                        s_xb + 4 * (NQ_MAX * q4 + 8 * c + 4 * h4),
                        wm[8 * j + 4 * h4],
                        wm[8 * j + 4 * h4 + 1],
                        wm[8 * j + 4 * h4 + 2],
                        wm[8 * j + 4 * h4 + 3],
                    )
        P.bar_sync_dyn(bar_h, 128)
        lt = th % 128
        r = 8 * (3 * ch + lt // 8) + lt % 8
        if (lt < Int32(8 * self.tokens_per_group)) & (r < Int32(R)):
            tm = P.ld_s_f32(s_xb + 4 * r)
            for w in cutlass.range_constexpr(1, 4):
                tm = cute.arch.fmax(tm, P.ld_s_f32(s_xb + 4 * (NQ_MAX * w + r)))
            negm = P.ld_s_f32(s_negm + 4 * r)
            delta = Float32(0.0)
            if i == Int32(0):
                delta = -cute.arch.fmax(tm, Float32(NEG_BIG))
            else:
                delta = -cute.arch.fmax(tm, Float32(0.0))
            P.st_s_f32(s_delta + 4 * r, delta)
            P.st_s_f32(s_cfac + 4 * r, P.ex2_approx(delta))
            P.st_s_f32(s_negm + 4 * r, negm + delta)
        P.bar_sync_dyn(bar_h, 128)
        for j in cutlass.range_constexpr(self.tokens_per_group):
            c = 3 * ch + j
            for h4 in cutlass.range_constexpr(2):
                d0, d1, d2, d3 = P.ld_s_v4f32(s_delta + 32 * c + 16 * h4)
                n0, n1, n2, n3 = P.ld_s_v4f32(s_negm + 32 * c + 16 * h4)
                ds = (d0, d1, d2, d3)
                ns = (n0, n1, n2, n3)
                for k in cutlass.range_constexpr(4):
                    x[8 * j + 4 * h4 + k] = x[8 * j + 4 * h4 + k] + ds[k]
                    negr[8 * j + 4 * h4 + k] = ns[k]
        if i > Int32(0):
            cute.arch.mbarrier_wait(bars["o_done"] + (g - 1) % 2, (g - 1) // 2 & 1)
            P.fence_after_thread_sync()
            rescaled = cute.make_rmem_tensor(cute.make_layout((8,)), Float32)
            for j in cutlass.range_constexpr(self.tokens_per_group):
                c = 3 * ch + j
                a0, a1, a2, a3 = P.ld_s_v4f32(s_cfac + 32 * c)
                b0, b1, b2, b3 = P.ld_s_v4f32(s_cfac + 32 * c + 16)
                cs = (a0, a1, a2, a3, b0, b1, b2, b3)
                for k in cutlass.range_constexpr(8):
                    lsum[8 * j + k] = lsum[8 * j + k] * cs[k]
                ov = P.tmem_ld(lane0, tbase + self.output_col + 8 * c, "32x32b", 8)
                P.wait_ld()
                for k in cutlass.range_constexpr(8):
                    rescaled[k] = ov[k] * cs[k]
                P.tmem_st(lane0, tbase + self.output_col + 8 * c, "32x32b", 8, rescaled)
            P.wait_st()
            # Order the rescaled TMEM output before the MMA warp consumes the last tile.
            P.fence_before_thread_sync()

    @cute.jit
    def _store_probabilities(self, x, lsum, pbuf, key, ch) -> None:
        for j in cutlass.range_constexpr(self.tokens_per_group):
            c = 3 * ch + j
            self._exp_heads(x, lsum, pbuf, key, j, c)

    def _exp_heads(
        self, x: cute.Tensor, lsum: cute.Tensor, pbuf: Int32, key: Int32, j: int, c: Int32
    ) -> None:
        pw = []
        for p2 in range(4):
            r = 8 * j + 2 * p2
            p0 = P.ex2_approx(x[r])
            p1 = P.ex2_approx(x[r + 1])
            lsum[r], lsum[r + 1] = cute.arch.add_packed_f32x2((lsum[r], lsum[r + 1]), (p0, p1))
            pw.append(P.pack_bf16x2(p0, p1))
        P.st_s_v4b32(self._probability_address(pbuf, key, c), pw[0], pw[1], pw[2], pw[3])

    def _reduce_sums(
        self, vals: list[Float32], lane: Int32
    ) -> list[tuple[Float32, Int32, Boolean]]:
        """Reduce 24 lane-local row sums with five butterfly shuffles. Each valid row finishes on one lane."""
        n = len(vals)
        steps, m = _sum_schedule(n)
        cur = list(vals)
        for s, nk, hk in steps:
            bit = lane & s != Int32(0)
            new = []
            for j in range(hk):
                lo = cur[j]
                hi = cur[j + hk] if j + hk < nk else Float32(0.0)
                send = cutlass.select_(bit, lo, hi)
                keep = cutlass.select_(bit, hi, lo)
                recv = cute.arch.shuffle_sync_bfly(send, offset=s)
                new.append(keep + recv)
            cur = new
        res = []
        for j in range(m):
            p = Int32(j)
            ok = Boolean(True)
            for s, nk, hk in reversed(steps):
                bit = lane & s != Int32(0)
                p = p + cutlass.select_(bit, Int32(hk), Int32(0))
                ok = ok & (p < Int32(nk))
            res.append((cur[j], p, ok))
        return res

    @cute.jit
    def _finish_segment(
        self,
        lsum,
        last,
        req,
        hk,
        u,
        first,
        n,
        pt,
        na,
        cta,
        lane,
        ch,
        q4,
        th,
        key,
        lane0,
        tbase,
        out,
        out_s_tok,
        ws,
        cnt,
        bars,
        s_negm,
        s_xb,
        s_inv,
        s_lse,
    ) -> None:
        """Store BF16 output for a complete request, or normalized FP32 partials and log normalizers for the merge."""
        R = self.q_rows
        SMT = self.softmax_threads
        held = self._reduce_sums([lsum[r] for r in range(8 * self.tokens_per_group)], lane)
        for v, p, ok in held:
            row = 8 * (3 * ch + p // 8) + p % 8
            if ok & (row < Int32(R)):
                P.st_s_f32(s_xb + 4 * (NQ_MAX * q4 + row), v)
        cute.arch.barrier(barrier_id=BAR_SMXA, number_of_threads=SMT)
        if th < Int32(R):
            lt = P.ld_s_f32(s_xb + 4 * th)
            for w in cutlass.range_constexpr(1, 4):
                lt = lt + P.ld_s_f32(s_xb + 4 * (NQ_MAX * w + th))
            negm = P.ld_s_f32(s_negm + 4 * th)
            pos = lt > Float32(0.0)
            P.st_s_f32(
                s_inv + 4 * th, cutlass.select_(pos, P.div_rn(Float32(1.0), lt), Float32(0.0))
            )
            P.st_s_f32(
                s_lse + 4 * th, cutlass.select_(pos, P.lg2_approx(lt) - negm, Float32(NEG_BIG))
            )
        cute.arch.barrier(barrier_id=BAR_SMXA, number_of_threads=SMT)
        cute.arch.mbarrier_wait(bars["o_done"] + last % 2, last // 2 & 1)
        P.fence_after_thread_sync()
        ov = self._load_group(lane0, tbase + self.output_col, ch)
        P.wait_ld()
        P.fence_before_thread_sync()
        cute.arch.mbarrier_arrive(bars["o_free"])
        c0, nc = self._contrib(first, n, pt, na)
        d = key
        slot = cta + u
        base = ws + Int64(slot) * Int64(self.slot_bytes)
        even = lane & 1 == Int32(0)
        for j in cutlass.range_constexpr(self.tokens_per_group):
            c = 3 * ch + j
            a0, a1, a2, a3 = P.ld_s_v4f32(s_inv + 32 * c)
            b0, b1, b2, b3 = P.ld_s_v4f32(s_inv + 32 * c + 16)
            iv = (a0, a1, a2, a3, b0, b1, b2, b3)
            for k in cutlass.range_constexpr(8):
                v = ov[8 * j + k] * iv[k]
                r = 8 * c + k
                if nc == Int32(1):
                    w = cute.arch.shuffle_sync_bfly(v, offset=1)
                    if even:
                        dst = out + Int64(2) * (
                            Int64(req * self.q_len + c) * Int64(out_s_tok)
                            + Int64((hk * HEADS + k) * HEAD_DIM)
                            + Int64(d)
                        )
                        P.st_g_u32(dst, P.pack_bf16x2(v, w))
                else:
                    P.st_g_f32(base + Int64(r) * Int64(ROW_BYTES) + Int64(4) * Int64(d), v)
        if nc != Int32(1):
            if th < Int32(R):
                P.st_g_f32(
                    base + Int64(th) * Int64(ROW_BYTES) + Int64(LSE_OFF), P.ld_s_f32(s_lse + 4 * th)
                )
            P.bar_sync(BAR_SOFTMAX, SMT)
            if th == Int32(0):
                P.red_release_add_u32(cnt + Int64(8) * Int64(u), Uint32(1))


TransposedVerifyKernel.kernel.set_name_prefix(
    TransposedVerifyKernel.__name__, remove_cutlass_symbol=True, keep_mangled_name=False
)
