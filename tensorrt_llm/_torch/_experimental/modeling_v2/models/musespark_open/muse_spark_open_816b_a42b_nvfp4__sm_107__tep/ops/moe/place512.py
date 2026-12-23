# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
# ruff: noqa: E501
"""Place512: a multi-CTA, lane-parallel TEP8 wide-META placement for
257..512 decode rows, in CuTe DSL with embedded PTX.

Served reference: ``ops/moe/ring_buddy_assign._ring_buddy_assign_wide_meta_kernel`` (ONE Triton program over rows x 8 slots).
Every integer output equals the served program's (local ids, BF16 weights, stats, srcmask, nnc / tnp, c2b / c2m, each
expert's set of permuted rows); only the ORDER of an expert's rows differs, which the served program already leaves free (CTA
atomics). Here the order is deterministic: an expert's rows are in slot (token) order.

Grid G CTAs x NT threads (G * NT >= slots; CTA k owns slots [k SL, (k + 1) SL), SL a multiple of 32 and <= NT).
Phase 0, redundant in every CTA (no cross-CTA exchange, no global scratch):
  - zero the shared histograms (before the PDL wait);
  - load every slot id (16-byte loads, L2-resident), census into a [G chunk][256 expert] shared histogram (one red.shared per
    slot; the chunk is the owning CTA) and, for this CTA's own slots, a [warp][256] histogram;
  - per expert e (thread e, warp b = block b, lane = local index): count = sum over chunks, before = sum over the chunks of
    lower CTAs; per-warp exclusive prefix of the own-slot histogram;
  - the served placement, the pex kernel's lane-parallel ring flow (integer-identical): presence ballot, block loads / tile costs (redux.sync),
    the lane-parallel ring flow (both flows in one pass), the tile rule's movers (suffix sum) and the busiest-rank comparison;
    runner and local id per expert; window counts;
  - every warp scans the 64 window counts itself (tiles, first tile) in registers: no extra barrier.
Phase 1, slot-parallel: thread t of CTA k = slot k SL + t: local id, BF16 weight, srcmask (8-lane OR), permuted row =
  first tile x TILE + before[e] + own-warp prefix[e] + in-warp rank (match.any), e2p / p2t. The c2b / c2m and the
  ``prerouted_p2t_spread_pad`` rows are spread over all CTAs; CTA 0 stores nnc / tnp / stats.
PDL: ``griddepcontrol.wait`` after the smem zeroing; TRIGGER = launch_dependents right after it (the served TRIGGER).
Used by ``router_row_split`` (``MUSESPARK_OPEN_LOWFRONT2_RRS_MODE``, rows 257..512); default off.
"""

from __future__ import annotations

import functools
from typing import Dict, Optional

import cutlass
import torch
from cutlass import BFloat16, Float32, Int32, Int64, Uint32, cute
from cutlass._mlir.dialects import llvm
from cutlass.cutlass_dsl import T, dsl_user_op

EXPERTS, RANKS, BLOCK, TOP_K = 256, 8, 32, 8
MAX_SLOTS = 4096
WIN = 2 * BLOCK


# ----------------------------------------------------------------------------------------------------------------- PTX
def _asm(res, operands, text, constraints, *, pure=False, loc=None, ip=None):
    return llvm.inline_asm(
        res,
        operands,
        text,
        constraints,
        has_side_effects=not pure,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )


@dsl_user_op
def ld_u32(addr: Int64, *, loc=None, ip=None) -> Uint32:
    return Uint32(
        _asm(
            T.i32(),
            [Int64(addr).ir_value(loc=loc, ip=ip)],
            "ld.global.u32 $0, [$1];",
            "=r,l",
            loc=loc,
            ip=ip,
        )
    )


@dsl_user_op
def ld_v4_u32(addr: Int64, *, loc=None, ip=None):
    res = _asm(
        llvm.StructType.get_literal([T.i32()] * 4),
        [Int64(addr).ir_value(loc=loc, ip=ip)],
        "ld.global.v4.u32 {$0, $1, $2, $3}, [$4];",
        "=r,=r,=r,=r,l",
        loc=loc,
        ip=ip,
    )
    return [Uint32(llvm.extractvalue(T.i32(), res, [i], loc=loc, ip=ip)) for i in range(4)]


@dsl_user_op
def ld_f32(addr: Int64, *, loc=None, ip=None) -> Float32:
    return Float32(
        _asm(
            T.f32(),
            [Int64(addr).ir_value(loc=loc, ip=ip)],
            "ld.global.f32 $0, [$1];",
            "=f,l",
            loc=loc,
            ip=ip,
        )
    )


@dsl_user_op
def st_u32(addr: Int64, value: Uint32, *, loc=None, ip=None):
    _asm(
        None,
        [Int64(addr).ir_value(loc=loc, ip=ip), Uint32(value).ir_value(loc=loc, ip=ip)],
        "st.global.u32 [$0], $1;",
        "l,r",
        loc=loc,
        ip=ip,
    )


@dsl_user_op
def st_bf16_of_f32(addr: Int64, x: Float32, *, loc=None, ip=None):
    """FP32 -> BF16 round-to-nearest-even (Triton's ``.to(tl.bfloat16)``: cvt.rn.bf16.f32, no satfinite), 2-byte store."""
    _asm(
        None,
        [Int64(addr).ir_value(loc=loc, ip=ip), Float32(x).ir_value(loc=loc, ip=ip)],
        "{\n.reg .b16 h;\ncvt.rn.bf16.f32 h, $1;\nst.global.b16 [$0], h;\n}",
        "l,f",
        loc=loc,
        ip=ip,
    )


@dsl_user_op
def sts_u32(a: Int32, v: Uint32, *, loc=None, ip=None):
    _asm(
        None,
        [Int32(a).ir_value(loc=loc, ip=ip), Uint32(v).ir_value(loc=loc, ip=ip)],
        "st.shared.u32 [$0], $1;",
        "r,r",
        loc=loc,
        ip=ip,
    )


@dsl_user_op
def sts_v4_zero(a: Int32, *, loc=None, ip=None):
    _asm(
        None,
        [Int32(a).ir_value(loc=loc, ip=ip)],
        "st.shared.v4.u32 [$0], {0, 0, 0, 0};",
        "r",
        loc=loc,
        ip=ip,
    )


@dsl_user_op
def lds_u32(a: Int32, *, loc=None, ip=None) -> Uint32:
    return Uint32(
        _asm(
            T.i32(),
            [Int32(a).ir_value(loc=loc, ip=ip)],
            "ld.shared.u32 $0, [$1];",
            "=r,r",
            loc=loc,
            ip=ip,
        )
    )


@dsl_user_op
def red_add_shared(a: Int32, v: Uint32, *, loc=None, ip=None):
    _asm(
        None,
        [Int32(a).ir_value(loc=loc, ip=ip), Uint32(v).ir_value(loc=loc, ip=ip)],
        "red.shared.add.u32 [$0], $1;",
        "r,r",
        loc=loc,
        ip=ip,
    )


@dsl_user_op
def ballot(p: Int32, *, loc=None, ip=None) -> Uint32:
    return Uint32(
        _asm(
            T.i32(),
            [Int32(p).ir_value(loc=loc, ip=ip)],
            "{\n.reg .pred q;\nsetp.ne.s32 q, $1, 0;\nvote.sync.ballot.b32 $0, q, 0xffffffff;\n}",
            "=r,r",
            loc=loc,
            ip=ip,
        )
    )


@dsl_user_op
def match_any(x: Uint32, *, loc=None, ip=None) -> Uint32:
    return Uint32(
        _asm(
            T.i32(),
            [Uint32(x).ir_value(loc=loc, ip=ip)],
            "match.any.sync.b32 $0, $1, 0xffffffff;",
            "=r,r",
            loc=loc,
            ip=ip,
        )
    )


@dsl_user_op
def lanemask_lt(*, loc=None, ip=None) -> Uint32:
    return Uint32(_asm(T.i32(), [], "mov.u32 $0, %lanemask_lt;", "=r", loc=loc, ip=ip))


@dsl_user_op
def redux_add(x: Uint32, *, loc=None, ip=None) -> Uint32:
    return Uint32(
        _asm(
            T.i32(),
            [Uint32(x).ir_value(loc=loc, ip=ip)],
            "redux.sync.add.u32 $0, $1, 0xffffffff;",
            "=r,r",
            loc=loc,
            ip=ip,
        )
    )


@dsl_user_op
def redux_max(x: Int32, *, loc=None, ip=None) -> Int32:
    return Int32(
        _asm(
            T.i32(),
            [Int32(x).ir_value(loc=loc, ip=ip)],
            "redux.sync.max.s32 $0, $1, 0xffffffff;",
            "=r,r",
            loc=loc,
            ip=ip,
        )
    )


@dsl_user_op
def popc(x: Uint32, *, loc=None, ip=None) -> Int32:
    return Int32(
        _asm(
            T.i32(),
            [Uint32(x).ir_value(loc=loc, ip=ip)],
            "popc.b32 $0, $1;",
            "=r,r",
            pure=True,
            loc=loc,
            ip=ip,
        )
    )


@dsl_user_op
def shfl_bfly(x: Uint32, m: int, *, loc=None, ip=None) -> Uint32:
    return Uint32(
        _asm(
            T.i32(),
            [Uint32(x).ir_value(loc=loc, ip=ip)],
            f"shfl.sync.bfly.b32 $0, $1, {int(m)}, 31, 0xffffffff;",
            "=r,r",
            loc=loc,
            ip=ip,
        )
    )


@dsl_user_op
def shfl_idx(x: Uint32, src: Int32, *, loc=None, ip=None) -> Uint32:
    return Uint32(
        _asm(
            T.i32(),
            [Uint32(x).ir_value(loc=loc, ip=ip), Int32(src).ir_value(loc=loc, ip=ip)],
            "shfl.sync.idx.b32 $0, $1, $2, 31, 0xffffffff;",
            "=r,r,r",
            loc=loc,
            ip=ip,
        )
    )


@dsl_user_op
def shfl_down(x: Uint32, d: int, *, loc=None, ip=None) -> Uint32:
    return Uint32(
        _asm(
            T.i32(),
            [Uint32(x).ir_value(loc=loc, ip=ip)],
            f"shfl.sync.down.b32 $0, $1, {int(d)}, 31, 0xffffffff;",
            "=r,r",
            loc=loc,
            ip=ip,
        )
    )


@dsl_user_op
def shfl_up(x: Uint32, d: int, *, loc=None, ip=None) -> Uint32:
    return Uint32(
        _asm(
            T.i32(),
            [Uint32(x).ir_value(loc=loc, ip=ip)],
            f"shfl.sync.up.b32 $0, $1, {int(d)}, 0, 0xffffffff;",
            "=r,r",
            loc=loc,
            ip=ip,
        )
    )


@dsl_user_op
def stamp(addr: Int64, *, loc=None, ip=None):
    _asm(
        None,
        [Int64(addr).ir_value(loc=loc, ip=ip)],
        "{\n.reg .u64 c;\nmov.u64 c, %globaltimer;\nst.global.u64 [$0], c;\n}",
        "l",
        loc=loc,
        ip=ip,
    )


# ------------------------------------------------------------------------------------------------------------- kernel
class Place512:
    """One compiled configuration: ``ctas`` x ``threads``, table tile, tile rule (``tilew`` with ``cost`` on
    ``cost_tile``-token tiles), ``p2t_spread`` / ``srcmask`` / ``pdl`` / ``trigger`` as the served constexprs."""

    def __init__(
        self,
        ctas: int,
        threads: int,
        tile: int,
        tilew: bool,
        cost,
        cost_tile: int,
        p2t_spread: bool,
        srcmask: bool,
        pdl: bool,
        trigger: bool,
        stamps: bool = False,
    ):
        assert (
            threads in (512, 1024) and ctas * threads >= 257 * TOP_K // 8
        )  # warps 8-15 carry the prefix work
        assert tile in (8, 16, 32, 64, 128) and cost_tile in (8, 16, 32, 64, 128)
        self.G, self.NT, self.TILE = int(ctas), int(threads), int(tile)
        self.TILEW, self.CA, self.CB, self.CT = (
            bool(tilew),
            int(cost[0]),
            int(cost[1]),
            int(cost_tile),
        )
        self.SPREAD, self.SRC, self.PDL, self.TRIG, self.STAMPS = (
            bool(p2t_spread),
            bool(srcmask),
            bool(pdl),
            bool(trigger),
            bool(stamps),
        )
        self.WMAX = self.NT // 32
        self.MAXT = (MAX_SLOTS // TOP_K + self.TILE - 1) // self.TILE
        self.NV = (MAX_SLOTS // 4 + self.NT - 1) // self.NT
        # shared words
        self.H0 = 0
        self.WH0 = self.H0 + self.G * EXPERTS
        self.WC0 = self.WH0 + self.WMAX * EXPERTS  # 64 window counts (zeroed with the histograms)
        self.ZERO = self.WC0 + 64  # words zeroed before the wait (multiple of 4)
        self.OWN0 = self.ZERO
        self.BEF0 = self.OWN0 + self.NT
        self.RUN0 = self.BEF0 + EXPERTS
        self.LOC0 = self.RUN0 + EXPERTS
        self.BLK0 = self.LOC0 + EXPERTS  # load[8] wload[8] out_t[8] out_c[8] xs[8]
        self.WORDS = self.BLK0 + 64
        assert self.ZERO % 4 == 0

    @cute.jit
    def __call__(
        self,
        sel: cute.Tensor,
        w: cute.Tensor,
        lid: cute.Tensor,
        wb: cute.Tensor,
        stats: cute.Tensor,
        e2p: cute.Tensor,
        p2t: cute.Tensor,
        c2b: cute.Tensor,
        c2m: cute.Tensor,
        nnc: cute.Tensor,
        tnp: cute.Tensor,
        srcm: cute.Tensor,
        st: cute.Tensor,
        rank: Int32,
        rows: Int32,
        sl: Int32,
        stream,
    ):
        self.kernel(
            sel, w, lid, wb, stats, e2p, p2t, c2b, c2m, nnc, tnp, srcm, st, rank, rows, sl
        ).launch(grid=(self.G, 1, 1), block=(self.NT, 1, 1), stream=stream, use_pdl=self.PDL)

    @cute.jit
    def _imax(self, a, b):
        r = a
        if b > a:
            r = b
        return r

    @cute.jit
    def _ring_lp(self, base, b, lane):
        """The count flow (pex_kernel ``_ring_lp``): x[b] of the count flow on the 8 words at
        ``base`` and, under TILEW, of the cost flow on the 8 words at ``base + 32``. Lane = (ring position r = lane / 4,
        q = lane % 4) holds arcs n = 2q + 1, 2q + 2 ending at r; t = warp max of the needs; x[r] = max(0, arc - n t)."""
        r = lane // 4
        q = lane % 4
        acc = Int32(0)
        wacc = Int32(0)
        a1 = Int32(0)
        a2 = Int32(0)
        w1 = Int32(0)
        w2 = Int32(0)
        for j in cutlass.range_constexpr(RANKS):
            pos = (r + (RANKS - j)) % RANKS
            acc = acc + Int32(lds_u32(base + pos * 4))
            if cutlass.const_expr(self.TILEW):
                wacc = wacc + Int32(lds_u32(base + RANKS * 4 + pos * 4))
            if cutlass.const_expr(j % 2 == 0):
                if q == j // 2:
                    a1 = acc
                    w1 = wacc
            else:
                if q == j // 2:
                    a2 = acc
                    w2 = wacc
        need = Int32(0)
        wneed = Int32(0)
        for qq in cutlass.range_constexpr(4):
            if q == qq:
                need = self._imax(
                    (a1 + (2 * qq + 1)) // (2 * qq + 2),
                    (a2 + (2 * qq + 2 if qq < 3 else RANKS - 1))
                    // (2 * qq + 3 if qq < 3 else RANKS),
                )
                if cutlass.const_expr(self.TILEW):
                    wneed = self._imax(
                        (w1 + (2 * qq + 1)) // (2 * qq + 2),
                        (w2 + (2 * qq + 2 if qq < 3 else RANKS - 1))
                        // (2 * qq + 3 if qq < 3 else RANKS),
                    )
        need = redux_max(need)
        if cutlass.const_expr(self.TILEW):
            wneed = redux_max(wneed)
        n1 = 2 * q + 1
        best = self._imax(self._imax(a1 - n1 * need, a2 - (n1 + 1) * need), Int32(0))
        wbest = Int32(0)
        if cutlass.const_expr(self.TILEW):
            wbest = self._imax(self._imax(w1 - n1 * wneed, w2 - (n1 + 1) * wneed), Int32(0))
        for d in cutlass.range_constexpr(2):
            best = self._imax(best, Int32(shfl_bfly(Uint32(best), 1 << d)))
            if cutlass.const_expr(self.TILEW):
                wbest = self._imax(wbest, Int32(shfl_bfly(Uint32(wbest), 1 << d)))
        x_b = Int32(shfl_idx(Uint32(best), b * 4))
        wx_b = Int32(0)
        if cutlass.const_expr(self.TILEW):
            wx_b = Int32(shfl_idx(Uint32(wbest), b * 4))
        return x_b, wx_b

    @cute.kernel
    def kernel(
        self,
        sel: cute.Tensor,
        w: cute.Tensor,
        lid: cute.Tensor,
        wb: cute.Tensor,
        stats: cute.Tensor,
        e2p: cute.Tensor,
        p2t: cute.Tensor,
        c2b: cute.Tensor,
        c2m: cute.Tensor,
        nnc: cute.Tensor,
        tnp: cute.Tensor,
        srcm: cute.Tensor,
        st: cute.Tensor,
        rank: Int32,
        rows: Int32,
        sl: Int32,
    ):
        tid, _, _ = cute.arch.thread_idx()
        cta, _, _ = cute.arch.block_idx()
        warp = cute.arch.make_warp_uniform(cute.arch.warp_idx())
        lane = cute.arch.lane_idx()
        G, NT, TILE = self.G, self.NT, self.TILE
        smem = cutlass.utils.SmemAllocator()
        sW = smem.allocate_tensor(Uint32, cute.make_layout(self.WORDS), byte_alignment=16)
        sb = Int32(sW.iterator.toint())
        sel_a = sel.iterator.toint()
        w_a = w.iterator.toint()
        lid_a = lid.iterator.toint()
        wb_a = wb.iterator.toint()
        e2p_a = e2p.iterator.toint()
        p2t_a = p2t.iterator.toint()
        slots = rows * TOP_K
        # 0. zero the histograms + window counts (own shared memory: before the wait)
        for i in cutlass.range_constexpr((self.ZERO // 4 + NT - 1) // NT):
            v = tid + i * NT
            if v < self.ZERO // 4:
                sts_v4_zero(sb + v * 16)
        if cutlass.const_expr(self.PDL):
            cute.arch.griddepcontrol_wait()
            if cutlass.const_expr(self.TRIG):
                cute.arch.griddepcontrol_launch_dependents()
        if cutlass.const_expr(self.STAMPS):
            if tid == 0:
                stamp(st.iterator.toint() + Int64(cta * 32))
        cute.arch.sync_threads()
        base = cta * sl
        own_n = slots - base
        if own_n > sl:
            own_n = sl
        mine = Int32(0)
        if tid < own_n:
            mine = Int32(1)
        wf = Float32(0.0)
        if mine != 0:
            wf = ld_f32(w_a + Int64(base + tid) * 4)
        # 1. census: chunk histogram (all slots) + own-warp histogram (own slots)
        for i in cutlass.range_constexpr(self.NV):
            v = tid + i * NT
            if v * 4 < slots:
                ids = ld_v4_u32(sel_a + Int64(v) * 16)
                # SL is a multiple of 32, so the 4 slots of one 16-byte load share a chunk and an own warp: one division
                hrow = sb + (self.H0 + ((v * 4) // sl) * EXPERTS) * 4
                d0 = v * 4 - base
                own = Int32(0)
                if (d0 >= 0) & (d0 < own_n):
                    own = Int32(1)
                wrow = sb + (self.WH0 + (d0 >> 5) * EXPERTS) * 4
                for j in cutlass.range_constexpr(4):
                    g = Int32(ids[j])
                    red_add_shared(hrow + g * 4, Uint32(1))
                    if own != 0:
                        sts_u32(sb + (self.OWN0 + d0 + j) * 4, Uint32(g))
                        red_add_shared(wrow + g * 4, Uint32(1))
        cute.arch.sync_threads()
        if cutlass.const_expr(self.STAMPS):
            if tid == 0:
                stamp(st.iterator.toint() + Int64(cta * 32 + 8))
        # 2. per expert (thread e = 32 b + lane; warps >= 8 repeat warps 0-7 and store nothing)
        e = tid % EXPERTS
        b = warp % RANKS
        lead = Int32(0)
        if tid < EXPERTS:
            lead = Int32(1)
        c = Int32(0)
        bef = Int32(0)
        for k in cutlass.range_constexpr(G):
            h = Int32(lds_u32(sb + (self.H0 + k * EXPERTS + e) * 4))
            c = c + h
            if k < cta:
                bef = bef + h
        pres = Int32(0)
        if c > 0:
            pres = Int32(1)
        word = ballot(pres)
        cost = Int32(0)
        if cutlass.const_expr(self.TILEW):
            if pres != 0:
                cost = self.CA + self.CB * ((c + (self.CT - 1)) // self.CT - 1)
        wl = Int32(redux_add(Uint32(cost)))
        if (lead != 0) & (lane == 0):
            sts_u32(sb + (self.BLK0 + b) * 4, Uint32(popc(word)))
            sts_u32(sb + (self.BLK0 + RANKS + b) * 4, Uint32(wl))
        cute.arch.sync_threads()
        # warps 8.. (idle in the placement) write before[e] and the own-warp exclusive prefix while warps 0-7 place
        x_b = Int32(0)
        wx_b = Int32(0)
        move_c = Int32(0)
        move_t = Int32(0)
        if lead == 0:
            if tid < 2 * EXPERTS:
                sts_u32(sb + (self.BEF0 + e) * 4, Uint32(bef))
                run = Int32(0)
                for q in cutlass.range_constexpr(self.WMAX):
                    hv = Int32(lds_u32(sb + (self.WH0 + q * EXPERTS + e) * 4))
                    sts_u32(sb + (self.WH0 + q * EXPERTS + e) * 4, Uint32(run))
                    run = run + hv
        else:
            x_b, wx_b = self._ring_lp(sb + self.BLK0 * 4, b, lane)
            above = popc((word >> Uint32(lane)) >> Uint32(1))
            if (pres != 0) & (above < x_b):
                move_c = Int32(1)
            if cutlass.const_expr(self.TILEW):
                after = Uint32(cost)
                for d in cutlass.range_constexpr(5):
                    vd = shfl_down(after, 1 << d)
                    if lane + (1 << d) < 32:
                        after = after + vd
                aft = Int32(after)
                if (cost > 0) & (aft - cost < wx_b) & (2 * wx_b >= 2 * aft - cost):
                    move_t = Int32(1)
                out_t = Int32(redux_add(Uint32(cost * move_t)))
                out_c = Int32(redux_add(Uint32(cost * move_c)))
                if lane == 0:
                    sts_u32(sb + (self.BLK0 + 2 * RANKS + b) * 4, Uint32(out_t))
                    sts_u32(sb + (self.BLK0 + 3 * RANKS + b) * 4, Uint32(out_c))
        if cutlass.const_expr(self.TILEW):
            cute.arch.sync_threads()
        if lead != 0:
            move = move_c
            if cutlass.const_expr(self.TILEW):
                # lane & 7 = rank, every 8-lane group holds all 8 ranks -> one redux.sync each
                rr = lane % RANKS
                rp = (rr + (RANKS - 1)) % RANKS
                wlr = Int32(lds_u32(sb + (self.BLK0 + RANKS + rr) * 4))
                mt = (
                    wlr
                    - Int32(lds_u32(sb + (self.BLK0 + 2 * RANKS + rr) * 4))
                    + Int32(lds_u32(sb + (self.BLK0 + 2 * RANKS + rp) * 4))
                )
                mc = (
                    wlr
                    - Int32(lds_u32(sb + (self.BLK0 + 3 * RANKS + rr) * 4))
                    + Int32(lds_u32(sb + (self.BLK0 + 3 * RANKS + rp) * 4))
                )
                mt = redux_max(mt)
                mc = redux_max(mc)
                if mt < mc:
                    move = move_t
            xs = x_b
            if cutlass.const_expr(self.TILEW):
                xs = popc(ballot(move))
            runner = (b + move) % RANKS
            local = 2 * BLOCK + e % (EXPERTS - 2 * BLOCK)
            if runner == rank:
                local = lane
                if b != rank:
                    local = lane + BLOCK
            sts_u32(sb + (self.RUN0 + e) * 4, Uint32(runner))
            sts_u32(sb + (self.LOC0 + e) * 4, Uint32(local))
            if lane == 0:
                sts_u32(sb + (self.BLK0 + 4 * RANKS + b) * 4, Uint32(xs))
            if (pres != 0) & (runner == rank):
                sts_u32(sb + (self.WC0 + local) * 4, Uint32(c))
        cute.arch.sync_threads()
        if cutlass.const_expr(self.STAMPS):
            if tid == 0:
                stamp(st.iterator.toint() + Int64(cta * 32 + 16))
        # 3. every warp: the 64 window counts -> tiles and first tiles, in registers (lane holds window lane, lane + 32)
        wlo = Int32(lds_u32(sb + (self.WC0 + lane) * 4))
        whi = Int32(lds_u32(sb + (self.WC0 + 32 + lane) * 4))
        tlo = (wlo + (TILE - 1)) // TILE
        thi = (whi + (TILE - 1)) // TILE  # codespell:ignore
        ilo = Uint32(tlo)
        ihi = Uint32(thi)  # codespell:ignore
        for d in cutlass.range_constexpr(5):
            vlo = shfl_up(ilo, 1 << d)
            vhi = shfl_up(ihi, 1 << d)
            if lane >= (1 << d):
                ilo = ilo + vlo
                ihi = ihi + vhi
        totlo = Int32(shfl_idx(ilo, Int32(31)))
        olo = Int32(ilo) - tlo
        ohi = Int32(ihi) - thi + totlo  # codespell:ignore
        ntiles = Int32(shfl_idx(ihi, Int32(31))) + totlo
        # 4. own slots: thread t = slot base + t
        g = Int32(0)
        if mine != 0:
            g = Int32(lds_u32(sb + (self.OWN0 + tid) * 4))
        key = Uint32(0x10000) + Uint32(lane)
        if mine != 0:
            key = Uint32(g)
        mm = match_any(key)
        inw = popc(mm & lanemask_lt())
        loc_g = Int32(lds_u32(sb + (self.LOC0 + g) * 4))
        run_g = Int32(lds_u32(sb + (self.RUN0 + g) * 4))
        oL = Int32(shfl_idx(Uint32(olo), loc_g % 32))
        oH = Int32(shfl_idx(Uint32(ohi), loc_g % 32))
        first = oL
        if loc_g >= BLOCK:
            first = oH
        valid = Int32(0)
        if (mine != 0) & (loc_g < WIN):
            valid = Int32(1)
        p = Int32(-1)
        if valid != 0:
            p = (
                first * TILE
                + Int32(lds_u32(sb + (self.BEF0 + g) * 4))
                + Int32(lds_u32(sb + (self.WH0 + warp * EXPERTS + g) * 4))
                + inw
            )
        s = base + tid
        if mine != 0:
            st_u32(lid_a + Int64(s) * 4, Uint32(loc_g))
            st_bf16_of_f32(wb_a + Int64(s) * 2, wf)
            st_u32(e2p_a + Int64(s) * 4, Uint32(p))
        if valid != 0:
            st_u32(p2t_a + Int64(p) * 4, Uint32(s // TOP_K))
        if cutlass.const_expr(self.SRC):
            bit = Uint32(0)
            if mine != 0:
                bit = Uint32(1) << Uint32(run_g)
            bit = bit | shfl_bfly(bit, 1)
            bit = bit | shfl_bfly(bit, 2)
            bit = bit | shfl_bfly(bit, 4)
            if (mine != 0) & (lane % 8 == 0):
                st_u32(srcm.iterator.toint() + Int64(s // TOP_K) * 4, bit)
        # 5. c2b / c2m over all CTAs: pair i = (window expert ev, tile tt)
        gi = cta * NT + tid
        for jj in cutlass.range_constexpr((WIN * self.MAXT + G * NT - 1) // (G * NT)):
            i = gi + jj * G * NT
            ev = i // self.MAXT
            tt = i % self.MAXT
            evl = ev % 32
            cL = Int32(shfl_idx(Uint32(wlo), evl))
            cH = Int32(shfl_idx(Uint32(whi), evl))
            fL = Int32(shfl_idx(Uint32(olo), evl))
            fH = Int32(shfl_idx(Uint32(ohi), evl))
            cn = cL
            fo = fL  # codespell:ignore
            if ev >= BLOCK:
                cn = cH
                fo = fH  # codespell:ignore
            tl_ = (cn + (TILE - 1)) // TILE
            if (ev < WIN) & (tt < tl_):
                ct = fo + tt  # codespell:ignore
                lim = (ct + 1) * TILE
                if fo * TILE + cn < lim:  # codespell:ignore
                    lim = fo * TILE + cn  # codespell:ignore
                st_u32(c2b.iterator.toint() + Int64(ct) * 4, Uint32(ev))
                st_u32(c2m.iterator.toint() + Int64(ct) * 4, Uint32(lim))
        if cutlass.const_expr(self.SPREAD):
            # prerouted_p2t_spread_pad: the padded rows of every expert's last tile name token (row % tokens)
            for jj in cutlass.range_constexpr((WIN * TILE + G * NT - 1) // (G * NT)):
                i = gi + jj * G * NT
                ev = i // TILE
                pr = i % TILE
                evl = ev % 32
                cL = Int32(shfl_idx(Uint32(wlo), evl))
                cH = Int32(shfl_idx(Uint32(whi), evl))
                fL = Int32(shfl_idx(Uint32(olo), evl))
                fH = Int32(shfl_idx(Uint32(ohi), evl))
                cn = cL
                fo = fL  # codespell:ignore
                if ev >= BLOCK:
                    cn = cH
                    fo = fH  # codespell:ignore
                tl_ = (cn + (TILE - 1)) // TILE
                if (ev < WIN) & (tl_ > 0):
                    if (tl_ - 1) * TILE + pr >= cn:
                        prow = (fo + tl_ - 1) * TILE + pr  # codespell:ignore
                        st_u32(p2t_a + Int64(prow) * 4, Uint32(prow % rows))
        # 6. CTA 0: nnc, tnp, stats
        if cta == 0:
            if tid == 0:
                st_u32(nnc.iterator.toint(), Uint32(ntiles))
                st_u32(tnp.iterator.toint(), Uint32(ntiles * TILE))
            if tid < RANKS:
                ld_ = Int32(lds_u32(sb + (self.BLK0 + tid) * 4))
                xr = Int32(lds_u32(sb + (self.BLK0 + 4 * RANKS + tid) * 4))
                xp = Int32(lds_u32(sb + (self.BLK0 + 4 * RANKS + (tid + RANKS - 1) % RANKS) * 4))
                st_u32(stats.iterator.toint() + Int64(tid) * 4, Uint32(ld_))
                st_u32(stats.iterator.toint() + Int64(RANKS + tid) * 4, Uint32(ld_ - xr + xp))
        if cutlass.const_expr(self.STAMPS):
            if tid == 0:
                stamp(st.iterator.toint() + Int64(cta * 32 + 24))


class Noop512:
    """Edge probe: the same grid / block / shared footprint as ``Place512``, ``griddepcontrol.wait`` then exit (and one
    word store from CTA 0 so the kernel is not empty). RA_noop - R = the launch + completion edge of ANY separate
    placement kernel in this chain (the floor of the separate-kernel design)."""

    def __init__(self, ctas: int, threads: int, words: int, pdl: bool):
        self.G, self.NT, self.WORDS, self.PDL = int(ctas), int(threads), int(words), bool(pdl)

    @cute.jit
    def __call__(self, nnc: cute.Tensor, stream):
        self.kernel(nnc).launch(
            grid=(self.G, 1, 1), block=(self.NT, 1, 1), stream=stream, use_pdl=self.PDL
        )

    @cute.kernel
    def kernel(self, nnc: cute.Tensor):
        tid, _, _ = cute.arch.thread_idx()
        cta, _, _ = cute.arch.block_idx()
        smem = cutlass.utils.SmemAllocator()
        sW = smem.allocate_tensor(Uint32, cute.make_layout(self.WORDS), byte_alignment=16)
        sb = Int32(sW.iterator.toint())
        sts_u32(sb + tid * 4, Uint32(tid))
        if cutlass.const_expr(self.PDL):
            cute.arch.griddepcontrol_wait()
        cute.arch.sync_threads()
        if (cta == 0) & (tid == 0):
            st_u32(nnc.iterator.toint(), lds_u32(sb + 4))


@functools.lru_cache(maxsize=None)
def _compiled_noop(ctas, threads, words, pdl):
    stream = cute.runtime.make_fake_stream(use_tvm_ffi_env_stream=True)
    t = cute.runtime.make_fake_compact_tensor(Int32, (1,), stride_order=(0,), assumed_align=4)
    return cute.compile(Noop512(ctas, threads, words, pdl), t, stream, options="--enable-tvm-ffi")


def place512_noop(selected: torch.Tensor, pdl: bool = True, ctas: int = 8, threads: int = 512):
    """The edge probe at the geometry ``place512`` would use for ``selected``'s rows."""
    g, nt, _ = geometry(selected.shape[0], ctas, threads)
    words = Place512(g, nt, 64, True, (20, 11), 64, True, True, pdl, False).WORDS
    d = torch.empty(1, dtype=torch.int32, device=selected.device)
    _compiled_noop(g, nt, words, bool(pdl))(d)
    return d


# --------------------------------------------------------------------------------------------------------------- host
@functools.lru_cache(maxsize=None)
def _compiled(
    ctas, threads, tile, tilew, cost, cost_tile, p2t_spread, srcmask, pdl, trigger, stamps
):
    N8, P, C, R, S = cute.sym_int(), cute.sym_int(), cute.sym_int(), cute.sym_int(), cute.sym_int()

    def t1(dt, n, al=4):
        return cute.runtime.make_fake_compact_tensor(dt, (n,), stride_order=(0,), assumed_align=al)

    args = (
        t1(Int32, N8, 16),
        t1(Float32, N8),
        t1(Int32, N8),
        t1(BFloat16, N8, 2),
        t1(Int32, 16),
        t1(Int32, N8),
        t1(Int32, P),
        t1(Int32, C),
        t1(Int32, C),
        t1(Int32, 1),
        t1(Int32, 1),
        t1(Int32, R),
        t1(Int64, S, 8),
        Int32(0),
        Int32(0),
        Int32(0),
    )
    stream = cute.runtime.make_fake_stream(use_tvm_ffi_env_stream=True)
    return cute.compile(
        Place512(
            ctas, threads, tile, tilew, cost, cost_tile, p2t_spread, srcmask, pdl, trigger, stamps
        ),
        *args,
        stream,
        options="--enable-tvm-ffi",
    )


def geometry(rows: int, ctas: int = 8, threads: int = 512):
    """(G, NT, SL): SL = ceil(slots / G) rounded up to 32, at most NT (G grows if needed)."""
    slots = rows * TOP_K
    g = max(int(ctas), (slots + threads - 1) // threads)
    sl = ((slots + g - 1) // g + 31) // 32 * 32
    assert sl <= threads and g * sl >= slots
    return g, threads, sl


def meta_sizes(rows: int, window: int, tile: int) -> Dict[str, int]:
    slots = rows * TOP_K
    filled = min(window, slots)
    ctas = filled + (slots - filled) // tile
    return dict(e2p=slots, p2t=ctas * tile + 1, c2b=ctas, c2m=ctas, nnc=1, tnp=1)


_DUMMY = {}


def place512(
    selected: torch.Tensor,
    weights: torch.Tensor,
    rank: int,
    meta_tile: int,
    *,
    tilew: bool,
    cost=(20, 11),
    cost_tile: Optional[int] = None,
    p2t_spread: bool = False,
    srcmask: bool = False,
    pdl: bool = True,
    trigger: bool = False,
    ctas: int = 8,
    threads: int = 512,
    out=None,
    stamps: Optional[torch.Tensor] = None,
):
    """Drop-in for the served wide-META call ``ring_buddy_assign(selected, weights, rank, True, None, ranks=8,
    meta_tile=meta_tile)``: returns ``(local_ids, weights_bf16, stats, meta)`` with the same fields."""
    rows = selected.shape[0]
    assert selected.dtype == torch.int32 and selected.is_contiguous() and selected.shape[1] == TOP_K
    assert (
        weights.dtype == torch.float32
        and weights.is_contiguous()
        and weights.shape == selected.shape
    )
    assert 257 <= rows <= 512 and selected.data_ptr() % 16 == 0, (rows, selected.data_ptr() % 16)
    dev = selected.device
    if out is None:
        sizes = meta_sizes(rows, WIN, meta_tile)
        meta = {k: torch.empty(n, dtype=torch.int32, device=dev) for k, n in sizes.items()}
        meta["e2p"] = meta["e2p"].view(rows, TOP_K)
        meta["rows"], meta["tile"] = rows, meta_tile
        if srcmask:
            meta["srcmask"] = torch.empty(rows, dtype=torch.int32, device=dev)
        out = (
            torch.empty_like(selected),
            torch.empty(selected.shape, dtype=torch.bfloat16, device=dev),
            torch.empty(2 * RANKS, dtype=torch.int32, device=dev),
            meta,
        )
    lid, wb, stats, meta = out
    g, nt, sl = geometry(rows, ctas, threads)
    d = _DUMMY.get(dev)
    if d is None:
        d = _DUMMY[dev] = (
            torch.zeros(1, dtype=torch.int32, device=dev),
            torch.zeros(4, dtype=torch.int64, device=dev),
        )
    sm = meta["srcmask"] if srcmask else d[0]
    stt = stamps if stamps is not None else d[1]
    fn = _compiled(
        g,
        nt,
        int(meta_tile),
        bool(tilew),
        tuple(int(c) for c in cost),
        int(cost_tile or meta_tile),
        bool(p2t_spread),
        bool(srcmask),
        bool(pdl),
        bool(trigger),
        stamps is not None,
    )
    fn(
        selected.view(-1),
        weights.view(-1),
        lid.view(-1),
        wb.view(-1),
        stats,
        meta["e2p"].view(-1),
        meta["p2t"],
        meta["c2b"],
        meta["c2m"],
        meta["nnc"],
        meta["tnp"],
        sm,
        stt,
        Int32(int(rank)),
        Int32(rows),
        Int32(sl),
    )
    return lid, wb, stats, meta
