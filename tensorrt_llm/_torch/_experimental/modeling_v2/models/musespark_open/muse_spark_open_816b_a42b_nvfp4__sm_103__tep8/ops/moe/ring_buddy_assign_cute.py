# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""CuTe DSL build of ``ring_buddy_assign``'s table-writing program (TEP8 ring, 9..128 rows).

``MUSESPARK_OPEN_TEP8_RB_CUTE=1`` serves the calls ``ring_buddy`` makes for the prerouted decode MoE
(``meta_tile``, balanced, 8 ranks of 32-expert blocks, no half window / trigger; the count rule or the tile
placement) with this kernel instead of the Triton ``_ring_buddy_assign_kernel``. Same integers: local ids, BF16
weights (``cvt.rn.bf16.f32``), per-rank stats, and the two-window call's routing tables (``e2p``, ``p2t``, ``c2b``,
``c2m``, ``nnc``, ``tnp``). Inside an expert the permuted rows are in token order (the Triton program's
atomics give arrival order; the expert calls read the rows through ``e2p``/``p2t`` either way).

One CTA, one thread per slot (``warps = ceil(slots / 32)``, at least 8 for the tile placement):

* count rule: per block a ``redux.sync.or`` of the slot bits in each warp, one shared ``red.or`` per block and
  warp; the ring flow on lanes ``r = lane % 8`` of every warp (arcs by shuffles, the smallest feasible max by a
  butterfly max, the pointwise smallest flow); a slot moves when fewer than ``x[b]`` present experts of its block
  sit above it;
* tile placement: per-expert slot counts (shared ``red.add``); warp ``b`` holds block ``b`` (lane = local index):
  costs, the block's presence word (ballot), its loads (``redux.add``); both ring flows per warp; the cost movers
  from a reverse warp scan of the costs, the count movers from the presence word; each block's stay / out costs;
  the step takes the cost movers where their busiest rank costs less (the Triton program's integer rule);
* tables: per local expert a token mask in shared memory (``red.or`` of ``1 << token``); an expert's count is the
  mask's population count, a slot's position the population count of the tokens before its own; the CTA
  offsets are one packed warp scan of the 64 experts' tile counts, redundant per warp.

The first CTA barrier comes before the dependency wait (``MUSESPARK_OPEN_TEP8_RB_PDL``).
"""

from __future__ import annotations

import functools

import torch

try:
    import cuda.bindings.driver as cuda
    import cutlass
    import cutlass.cute as cute
    import cutlass.utils as cutlass_utils
    from cutlass import Int32, Int64
    from cutlass._mlir.dialects import llvm
    from cutlass.cutlass_dsl import T, dsl_user_op

    HAS_CUTE_DSL = True
except ImportError:  # pragma: no cover - the served image has the CuTe DSL
    HAS_CUTE_DSL = False

#: The ring this build serves: 8 ranks of 32-expert blocks, a 64-expert two-window call, top 8.
RANKS = 8
BLOCK = 32
WIN = 2 * BLOCK
EXPERTS = RANKS * BLOCK
TOP_K = 8
#: Rows of the largest build (32 warps).
MAX_ROWS = 128
TILES = (8, 16, 32, 64)


#: Slots per thread by row count, ``(max rows, slots per thread)``: a CTA of many warps is issue-bound (GB300, us per
#: call at 1 / 2 / 4 slots per thread: tile placement 64 rows 2.76 / 2.50 / 2.95, 96 rows 3.21 / 2.82 / 2.95, 128 rows
#: 4.08 / 3.14 / 2.95; count rule 40 rows 2.05 / 2.05 / 2.25, 96 rows 2.70 / 2.36 / 2.56).
SPT_BY_ROWS = ((48, 1), (96, 2), (MAX_ROWS, 4))


def spt_for(rows: int) -> int:
    """Slots per thread of the build that serves ``rows`` rows."""
    for limit, spt in SPT_BY_ROWS:
        if rows <= limit:
            return spt
    return SPT_BY_ROWS[-1][1]


def warps_for(rows: int, spt: int = 1) -> int:
    """Warps of the build that serves ``rows`` rows at ``spt`` slots per thread."""
    return (rows * TOP_K + 32 * spt - 1) // (32 * spt)


if HAS_CUTE_DSL:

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

    def _v(x, loc, ip):
        return x.ir_value(loc=loc, ip=ip)

    @dsl_user_op
    def _ld_b32(addr: Int64, *, loc=None, ip=None) -> Int32:
        """Plain global load (the routing kernel, a PDL predecessor, wrote it)."""
        return Int32(
            _asm(
                T.i32(),
                [_v(Int64(addr), loc, ip)],
                "ld.global.b32 $0, [$1];",
                "=r,l",
                loc=loc,
                ip=ip,
            )
        )

    @dsl_user_op
    def _st_b32(addr: Int64, value: Int32, *, loc=None, ip=None):
        _asm(
            None,
            [_v(Int64(addr), loc, ip), _v(Int32(value), loc, ip)],
            "st.global.b32 [$0], $1;",
            "l,r",
            loc=loc,
            ip=ip,
        )

    @dsl_user_op
    def _st_bf16_of_f32(addr: Int64, bits: Int32, *, loc=None, ip=None):
        """Store the FP32 ``bits`` rounded to BF16 (``cvt.rn``, the Triton ``.to(tl.bfloat16)``)."""
        _asm(
            None,
            [_v(Int64(addr), loc, ip), _v(Int32(bits), loc, ip)],
            "{\n.reg .f32 f;\n.reg .b16 h;\nmov.b32 f, $1;\ncvt.rn.bf16.f32 h, f;\nst.global.b16 [$0], h;\n}",
            "l,r",
            loc=loc,
            ip=ip,
        )

    @dsl_user_op
    def _lds(addr: Int32, *, loc=None, ip=None) -> Int32:
        return Int32(
            _asm(
                T.i32(),
                [_v(Int32(addr), loc, ip)],
                "ld.shared.b32 $0, [$1];",
                "=r,r",
                loc=loc,
                ip=ip,
            )
        )

    @dsl_user_op
    def _sts(addr: Int32, value: Int32, *, loc=None, ip=None):
        _asm(
            None,
            [_v(Int32(addr), loc, ip), _v(Int32(value), loc, ip)],
            "st.shared.b32 [$0], $1;",
            "r,r",
            loc=loc,
            ip=ip,
        )

    @dsl_user_op
    def _red_or_shared(addr: Int32, value: Int32, *, loc=None, ip=None):
        _asm(
            None,
            [_v(Int32(addr), loc, ip), _v(Int32(value), loc, ip)],
            "red.shared.or.b32 [$0], $1;",
            "r,r",
            loc=loc,
            ip=ip,
        )

    @dsl_user_op
    def _redux_or(x: Int32, *, loc=None, ip=None) -> Int32:
        return Int32(
            _asm(
                T.i32(),
                [_v(Int32(x), loc, ip)],
                "redux.sync.or.b32 $0, $1, 0xffffffff;",
                "=r,r",
                loc=loc,
                ip=ip,
            )
        )

    @dsl_user_op
    def _popc(x: Int32, *, loc=None, ip=None) -> Int32:
        return Int32(
            _asm(
                T.i32(),
                [_v(Int32(x), loc, ip)],
                "popc.b32 $0, $1;",
                "=r,r",
                pure=True,
                loc=loc,
                ip=ip,
            )
        )

    @dsl_user_op
    def _shl(x: Int32, n: Int32, *, loc=None, ip=None) -> Int32:
        """``x << n`` (PTX: 0 for ``n >= 32``)."""
        return Int32(
            _asm(
                T.i32(),
                [_v(Int32(x), loc, ip), _v(Int32(n), loc, ip)],
                "shl.b32 $0, $1, $2;",
                "=r,r,r",
                pure=True,
                loc=loc,
                ip=ip,
            )
        )

    @dsl_user_op
    def _shr(x: Int32, n: Int32, *, loc=None, ip=None) -> Int32:
        """Logical ``x >> n`` (PTX: 0 for ``n >= 32``)."""
        return Int32(
            _asm(
                T.i32(),
                [_v(Int32(x), loc, ip), _v(Int32(n), loc, ip)],
                "shr.b32 $0, $1, $2;",
                "=r,r,r",
                pure=True,
                loc=loc,
                ip=ip,
            )
        )

    @dsl_user_op
    def _shfl_idx(x: Int32, src: Int32, *, loc=None, ip=None) -> Int32:
        return Int32(
            _asm(
                T.i32(),
                [_v(Int32(x), loc, ip), _v(Int32(src), loc, ip)],
                "shfl.sync.idx.b32 $0, $1, $2, 31, 0xffffffff;",
                "=r,r,r",
                loc=loc,
                ip=ip,
            )
        )

    @dsl_user_op
    def _shfl_up(x: Int32, delta: int, *, loc=None, ip=None) -> Int32:
        return Int32(
            _asm(
                T.i32(),
                [_v(Int32(x), loc, ip)],
                f"shfl.sync.up.b32 $0, $1, {int(delta)}, 0, 0xffffffff;",
                "=r,r",
                loc=loc,
                ip=ip,
            )
        )

    @dsl_user_op
    def _shfl_bfly(x: Int32, mask: int, *, loc=None, ip=None) -> Int32:
        return Int32(
            _asm(
                T.i32(),
                [_v(Int32(x), loc, ip)],
                f"shfl.sync.bfly.b32 $0, $1, {int(mask)}, 31, 0xffffffff;",
                "=r,r",
                loc=loc,
                ip=ip,
            )
        )

    @dsl_user_op
    def _shfl_down(x: Int32, delta: int, *, loc=None, ip=None) -> Int32:
        return Int32(
            _asm(
                T.i32(),
                [_v(Int32(x), loc, ip)],
                f"shfl.sync.down.b32 $0, $1, {int(delta)}, 31, 0xffffffff;",
                "=r,r",
                loc=loc,
                ip=ip,
            )
        )

    @dsl_user_op
    def _ballot(pred: Int32, *, loc=None, ip=None) -> Int32:
        """``vote.sync.ballot`` of ``pred != 0`` over the full warp."""
        return Int32(
            _asm(
                T.i32(),
                [_v(Int32(pred), loc, ip)],
                "{\n.reg .pred p;\nsetp.ne.s32 p, $1, 0;\nvote.sync.ballot.b32 $0, p, 0xffffffff;\n}",
                "=r,r",
                loc=loc,
                ip=ip,
            )
        )

    @dsl_user_op
    def _redux_add(x: Int32, *, loc=None, ip=None) -> Int32:
        return Int32(
            _asm(
                T.i32(),
                [_v(Int32(x), loc, ip)],
                "redux.sync.add.s32 $0, $1, 0xffffffff;",
                "=r,r",
                loc=loc,
                ip=ip,
            )
        )

    @dsl_user_op
    def _red_add_shared(addr: Int32, value: Int32, *, loc=None, ip=None):
        _asm(
            None,
            [_v(Int32(addr), loc, ip), _v(Int32(value), loc, ip)],
            "red.shared.add.u32 [$0], $1;",
            "r,r",
            loc=loc,
            ip=ip,
        )

    def _flow(load, r):
        """The ring flow of ``load`` (lanes ``r = lane % 8`` hold block r's load; every lane gets the same answer for
        its r): the smallest feasible max T over every arc, then x[r] = max_n(arc(r, n) - n * T, 0)."""
        arcs = [load]
        for k in range(1, RANKS):
            arcs.append(arcs[k - 1] + _shfl_idx(load, (r + RANKS - k) % RANKS))
        need = Int32(0)
        for n in range(1, RANKS + 1):
            if n == RANKS:
                need = cutlass.max(need, (arcs[n - 1] + RANKS - 1) // RANKS)
            else:
                need = cutlass.max(need, (arcs[n - 1] + n) // (n + 1))
        for m in range(3):
            need = cutlass.max(need, _shfl_bfly(need, 1 << m))
        x = Int32(0)
        for n in range(1, RANKS + 1):
            x = cutlass.max(x, arcs[n - 1] - n * need)
        return x

    class _RingBuddyAssignCute:
        """One build: ``warps`` warps (one thread per slot, rows <= 4 * warps), ``tile``-token tables, PDL or plain
        launch, and the placement rule: the count rule, or with ``tilew`` the tile placement on expert costs
        ``cost_a + cost_b * (tiles - 1)`` (``cost_tile``-token tiles, 0.1 us)."""

        def __init__(
            self,
            warps: int,
            tile: int,
            pdl: bool,
            tilew: bool = False,
            cost_a: int = 20,
            cost_b: int = 11,
            cost_tile: int = 8,
            spt: int = 1,
        ):
            assert 1 <= warps <= MAX_ROWS * TOP_K // 32 and tile in TILES and spt in (1, 2, 4)
            assert not tilew or warps >= RANKS, "tile placement: one warp per block"
            self.warps = warps
            self.threads = 32 * warps
            self.tile = tile
            self.pdl = pdl
            self.tilew = tilew
            self.cost_a, self.cost_b, self.cost_tile = cost_a, cost_b, cost_tile
            #: Slots per thread: slot t + q * threads for q < spt.
            self.spt = spt
            rows_max = self.threads * spt // TOP_K
            #: Token-mask words per local expert (tokens 0..31, 32..63, ...).
            self.mask_words = (rows_max + 31) // 32
            #: Tiles of an expert every row selects.
            self.max_tiles = (rows_max + tile - 1) // tile
            # shared words: census words; per block: load, cost load, stay/out (tile, count), mover words (tile,
            # count); per expert slot counts (tile placement); per local expert token masks
            self.o_words = 0
            self.o_load = 8
            self.o_wload = 16
            self.o_stay_t, self.o_out_t, self.o_stay_c, self.o_out_c = 24, 32, 40, 48
            self.o_mt, self.o_mc = 56, 64
            self.o_cnt = 72
            self.o_masks = self.o_cnt + (EXPERTS if tilew else 0)
            self.smem_words = self.o_masks + WIN * self.mask_words

        @cute.jit
        def __call__(
            self,
            sel: Int64,  # [slots] int32 global expert ids
            wts: Int64,  # [slots] fp32 routing weights
            ids: Int64,  # [slots] int32 out: local ids
            wbf: Int64,  # [slots] bf16 out
            stats: Int64,  # [2 * RANKS] int32 out
            e2p: Int64,  # [slots] int32 out
            p2t: Int64,  # [ctas * tile + 1] int32 out
            c2b: Int64,  # [ctas] int32 out
            c2m: Int64,  # [ctas] int32 out
            nnc: Int64,  # [1] int32 out
            tnp: Int64,  # [1] int32 out
            rank: Int32,
            num_slots: Int32,
            stream,
        ):
            self.kernel(
                sel, wts, ids, wbf, stats, e2p, p2t, c2b, c2m, nnc, tnp, rank, num_slots
            ).launch(
                grid=[1, 1, 1],
                block=[self.threads, 1, 1],
                smem=self.smem_words * 4 + 16,
                stream=stream,
                use_pdl=self.pdl,
            )

        @cute.kernel
        def kernel(
            self,
            sel: Int64,
            wts: Int64,
            ids: Int64,
            wbf: Int64,
            stats: Int64,
            e2p: Int64,
            p2t: Int64,
            c2b: Int64,
            c2m: Int64,
            nnc: Int64,
            tnp: Int64,
            rank: Int32,
            num_slots: Int32,
        ):
            tidx, _, _ = cute.arch.thread_idx()
            t = Int32(tidx)
            lane = t % 32
            warp = t // 32
            r = lane % RANKS
            smem = cutlass_utils.SmemAllocator()
            buf = smem.allocate_tensor(
                Int32, cute.make_layout((self.smem_words,)), byte_alignment=16
            )
            base = Int32(buf.iterator.toint())
            words = base + self.o_words * 4
            masks = base + self.o_masks * 4

            # Zero the shared words; nothing here reads the predecessor's output.
            for k in cutlass.range_constexpr((self.smem_words + self.threads - 1) // self.threads):
                if t + k * self.threads < self.smem_words:
                    _sts(base + (t + k * self.threads) * 4, Int32(0))
            cute.arch.sync_threads()
            if cutlass.const_expr(self.pdl):
                cute.arch.griddepcontrol_wait()

            # This thread's slots t + q * threads (the last slot's id where there is none; such a slot counts nowhere).
            SPT = self.spt
            sl, valid, g, wbits, blk, i = [], [], [], [], [], []
            for q in cutlass.range_constexpr(SPT):
                sl.append(t + q * self.threads)
                valid.append(sl[q] < num_slots)
                sq = cutlass.min(sl[q], num_slots - 1)
                g.append(_ld_b32(sel + Int64(sq) * 4))
                wbits.append(_ld_b32(wts + Int64(sq) * 4))
                blk.append(g[q] // BLOCK)
                i.append(g[q] % BLOCK)

            mv = [Int32(0)] * SPT  # 1 when the slot's expert runs on its owner's successor
            load = Int32(0)  # lane r: block r's present experts
            xs = Int32(0)  # lane r: block r's experts that move
            if cutlass.const_expr(not self.tilew):
                # Census: block b's presence word, OR over the warp, then over the warps in shared memory.
                bit = []
                for q in cutlass.range_constexpr(SPT):
                    bit.append(cutlass.select_(valid[q], _shl(Int32(1), i[q]), Int32(0)))
                mine = Int32(0)
                for b in cutlass.range_constexpr(RANKS):
                    v = Int32(0)
                    for q in cutlass.range_constexpr(SPT):
                        v = v | cutlass.select_(blk[q] == b, bit[q], Int32(0))
                    wb = _redux_or(v)
                    mine = cutlass.select_(lane == b, wb, mine)
                if lane < RANKS:
                    _red_or_shared(words + lane * 4, mine)
                cute.arch.sync_threads()
                # Count rule: the x[b] present experts of block b with the highest local index move.
                word = _lds(words + r * 4)
                load = _popc(word)
                xs = _flow(load, r)
                for q in cutlass.range_constexpr(SPT):
                    above = _popc(_shr(_shr(_shfl_idx(word, blk[q]), i[q]), Int32(1)))
                    mv[q] = cutlass.select_(above < _shfl_idx(xs, blk[q]), Int32(1), Int32(0))
            else:
                # Tile placement. Slot counts per expert, then warp b = block b, lane = local index.
                for q in cutlass.range_constexpr(SPT):
                    if valid[q]:
                        _red_add_shared(base + (self.o_cnt + g[q]) * 4, Int32(1))
                cute.arch.sync_threads()
                cnt_e = Int32(0)
                cost = Int32(0)
                pres = Int32(0)
                wl = Int32(0)
                if warp < RANKS:
                    cnt_e = _lds(base + (self.o_cnt + warp * BLOCK + lane) * 4)
                    tiles_e = (cnt_e + self.cost_tile - 1) // self.cost_tile
                    cost = cutlass.select_(
                        cnt_e > 0, self.cost_a + self.cost_b * (tiles_e - 1), Int32(0)
                    )
                    pres = _ballot(cutlass.select_(cnt_e > 0, Int32(1), Int32(0)))
                    wl = _redux_add(cost)
                    if lane == 0:
                        _sts(base + (self.o_load + warp) * 4, _popc(pres))
                        _sts(base + (self.o_wload + warp) * 4, wl)
                cute.arch.sync_threads()
                load = _lds(base + (self.o_load + r) * 4)
                x = _flow(load, r)
                wx = _flow(_lds(base + (self.o_wload + r) * 4), r)
                if warp < RANKS:
                    # movers of block ``warp``: by cost (descending local index while the moved cost stays short of
                    # the outflow, the last one only if it lands closer) and by count
                    wx_b = _shfl_idx(wx, warp)
                    x_b = _shfl_idx(x, warp)
                    after = cost
                    for d in cutlass.range_constexpr(5):
                        dn = _shfl_down(after, 1 << d)
                        after = after + cutlass.select_(lane + (1 << d) < 32, dn, Int32(0))
                    before = after - cost
                    move_t = (cost > 0) & (before < wx_b) & (2 * wx_b >= before + after)
                    above_n = _popc(_shr(_shr(pres, lane), Int32(1)))
                    move_c = (cnt_e > 0) & (above_n < x_b)
                    out_t = _redux_add(cutlass.select_(move_t, cost, Int32(0)))
                    out_c = _redux_add(cutlass.select_(move_c, cost, Int32(0)))
                    mt = _ballot(cutlass.select_(move_t, Int32(1), Int32(0)))
                    mc = _ballot(cutlass.select_(move_c, Int32(1), Int32(0)))
                    if lane == 0:
                        _sts(base + (self.o_stay_t + warp) * 4, wl - out_t)
                        _sts(base + (self.o_out_t + warp) * 4, out_t)
                        _sts(base + (self.o_stay_c + warp) * 4, wl - out_c)
                        _sts(base + (self.o_out_c + warp) * 4, out_c)
                        _sts(base + (self.o_mt + warp) * 4, mt)
                        _sts(base + (self.o_mc + warp) * 4, mc)
                cute.arch.sync_threads()
                # The step takes the cost movers only where their busiest rank costs less than the count movers'.
                rp = (r + RANKS - 1) % RANKS
                busy_t = _lds(base + (self.o_stay_t + r) * 4) + _lds(base + (self.o_out_t + rp) * 4)
                busy_c = _lds(base + (self.o_stay_c + r) * 4) + _lds(base + (self.o_out_c + rp) * 4)
                for m in cutlass.range_constexpr(3):
                    busy_t = cutlass.max(busy_t, _shfl_bfly(busy_t, 1 << m))
                    busy_c = cutlass.max(busy_c, _shfl_bfly(busy_c, 1 << m))
                moved = cutlass.select_(
                    busy_t < busy_c,
                    _lds(base + (self.o_mt + r) * 4),
                    _lds(base + (self.o_mc + r) * 4),
                )
                xs = _popc(moved)
                for q in cutlass.range_constexpr(SPT):
                    mv[q] = _shr(_shfl_idx(moved, blk[q]), i[q]) & 1

            # Placement of each slot's expert and its local id.
            local = []
            for q in cutlass.range_constexpr(SPT):
                er = (blk[q] + mv[q]) % RANKS
                other = cutlass.select_(g[q] >= EXPERTS - WIN, g[q] - (EXPERTS - WIN), g[q])
                local.append(
                    cutlass.select_(
                        er == rank, cutlass.select_(blk[q] == rank, i[q], BLOCK + i[q]), WIN + other
                    )
                )
                if valid[q]:
                    _st_b32(ids + Int64(sl[q]) * 4, local[q])
                    _st_bf16_of_f32(wbf + Int64(sl[q]) * 2, wbits[q])

            # Stats from warp 0: loads before, after (experts moved out of r and into r).
            xs_prev = _shfl_idx(xs, (r + RANKS - 1) % RANKS)
            if t < RANKS:
                _st_b32(stats + Int64(t) * 4, load)
                _st_b32(stats + Int64(RANKS + t) * 4, load - xs + xs_prev)

            # Tables: per local expert the mask of the tokens that send it a slot.
            mine_e, token = [], []
            for q in cutlass.range_constexpr(SPT):
                mine_e.append(valid[q] & (local[q] < WIN))
                token.append(sl[q] // TOP_K)
                if mine_e[q]:
                    _red_or_shared(
                        masks + (local[q] * self.mask_words + token[q] // 32) * 4,
                        _shl(Int32(1), token[q] % 32),
                    )
            cute.arch.sync_threads()

            # Experts lane and lane + 32: counts, tiles, CTA offsets (one packed scan, both halves).
            cnt0 = Int32(0)
            cnt1 = Int32(0)
            for w in cutlass.range_constexpr(self.mask_words):
                cnt0 = cnt0 + _popc(_lds(masks + (lane * self.mask_words + w) * 4))
                cnt1 = cnt1 + _popc(_lds(masks + ((lane + 32) * self.mask_words + w) * 4))
            tiles0 = (cnt0 + self.tile - 1) // self.tile
            tiles1 = (cnt1 + self.tile - 1) // self.tile
            scan = tiles0 + tiles1 * 65536
            for d in cutlass.range_constexpr(5):
                up = _shfl_up(scan, 1 << d)
                scan = scan + cutlass.select_(lane >= (1 << d), up, Int32(0))
            total = _shfl_idx(scan, Int32(31))
            total0 = total % 65536
            off0 = scan % 65536 - tiles0
            off1 = total0 + scan // 65536 - tiles1
            ctas = total0 + total // 65536

            # Each slot's permuted row: its expert's first row plus the expert's slots of earlier tokens.
            offp = off0 + off1 * 65536
            for q in cutlass.range_constexpr(SPT):
                e = cutlass.select_(mine_e[q], local[q], Int32(0))
                offs = _shfl_idx(offp, e % 32)
                off_e = cutlass.select_(e >= 32, offs // 65536, offs % 65536)
                tw = token[q] // 32
                pos = Int32(0)
                for w in cutlass.range_constexpr(self.mask_words):
                    mw = _lds(masks + (e * self.mask_words + w) * 4)
                    lowmask = cutlass.select_(
                        tw > w,
                        Int32(-1),
                        cutlass.select_(tw == w, _shl(Int32(1), token[q] % 32) - 1, Int32(0)),
                    )
                    pos = pos + _popc(mw & lowmask)
                row = off_e * self.tile + pos
                if valid[q]:
                    _st_b32(e2p + Int64(sl[q]) * 4, cutlass.select_(mine_e[q], row, Int32(-1)))
                if mine_e[q]:
                    _st_b32(p2t + Int64(row) * 4, token[q])

            # CTA tables: (expert, tile) pairs over the threads; expert e = lane + 32 * half.
            for k in cutlass.range_constexpr(
                (WIN * self.max_tiles + self.threads - 1) // self.threads
            ):
                idx = t + k * self.threads
                half = (idx // 32) % 2
                tt = idx // WIN
                off_h = cutlass.select_(half == 1, off1, off0)
                cnt_h = cutlass.select_(half == 1, cnt1, cnt0)
                tiles_h = cutlass.select_(half == 1, tiles1, tiles0)
                if tt < tiles_h:
                    cta = off_h + tt
                    _st_b32(c2b + Int64(cta) * 4, lane + 32 * half)
                    _st_b32(
                        c2m + Int64(cta) * 4,
                        cutlass.min((cta + 1) * self.tile, off_h * self.tile + cnt_h),
                    )
            if t == 0:
                _st_b32(nnc, ctas)
                _st_b32(tnp, ctas * self.tile)

    @functools.lru_cache(maxsize=64)
    def _compiled(
        device_index: int, warps: int, tile: int, pdl: bool, tilew: bool, cost: tuple, spt: int = 1
    ):
        kernel = _RingBuddyAssignCute(warps, tile, pdl, tilew, *(cost or (20, 11, 8)), spt=spt)
        with torch.cuda.device(device_index):
            stream = cuda.CUstream(torch.cuda.current_stream().cuda_stream)
            return cute.compile(
                kernel,
                *[Int64(0)] * 11,
                Int32(0),
                Int32(1),
                stream,
                options="--enable-tvm-ffi",
            )


#: Builds compiled so far; a call under CUDA-graph capture only launches one of these.
_compiled_keys: set = set()


def takes(rows: int, tile: int) -> bool:
    return HAS_CUTE_DSL and 0 < rows <= MAX_ROWS and tile in TILES


def launch(
    selected: torch.Tensor,
    weights: torch.Tensor,
    local_ids: torch.Tensor,
    weights_bf16: torch.Tensor,
    stats: torch.Tensor,
    meta: dict,
    rank: int,
    tile: int,
    pdl: bool,
    tilew: bool = False,
    cost: tuple = (20, 11, 8),
) -> bool:
    """Launch the build for ``selected`` ([rows, 8] int32); False (nothing launched) when the build is not
    compiled yet and the stream is capturing. ``cost`` = (A, B, cost tile) of the tile placement (``tilew``)."""
    rows = selected.shape[0]
    spt = spt_for(rows)
    warps = warps_for(rows, spt)
    if tilew:
        warps = max(warps, RANKS)
    key = (selected.device.index, warps, int(tile), bool(pdl), bool(tilew),
           tuple(int(c) for c in cost) if tilew else (), spt)  # fmt: skip
    if key not in _compiled_keys:
        if torch.cuda.is_current_stream_capturing():
            return False
        _compiled(*key)
        _compiled_keys.add(key)
    fn = _compiled(*key)
    fn(
        selected.data_ptr(),
        weights.data_ptr(),
        local_ids.data_ptr(),
        weights_bf16.data_ptr(),
        stats.data_ptr(),
        meta["e2p"].data_ptr(),
        meta["p2t"].data_ptr(),
        meta["c2b"].data_ptr(),
        meta["c2m"].data_ptr(),
        meta["nnc"].data_ptr(),
        meta["tnp"].data_ptr(),
        int(rank),
        selected.numel(),
        cuda.CUstream(torch.cuda.current_stream(selected.device).cuda_stream),
    )
    return True
