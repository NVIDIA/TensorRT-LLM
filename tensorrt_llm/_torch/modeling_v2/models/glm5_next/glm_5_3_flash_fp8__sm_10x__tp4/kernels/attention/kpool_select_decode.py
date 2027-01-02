# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Pool selection of GLM-5.3-Flash sparse MLA rows that each have their own block table, one CTA of 512 or 1024 threads
per row (CuTe DSL): ``kpool_select``'s output for these rows, bit for bit.

Row ``r`` sees ``kv = kv_lens[r]`` positions, ``n = kv // 4`` complete pools:

* ``n <= 512``: every pool, in order.
* otherwise the 512 highest scores of ``scores[r, :n]`` in the order of their FP32 values (the order keys of
  ``kpool_select``: larger float, larger key), the scores tied at the 512th highest going to the lower pool ids,
  in ascending pool order.

Each thread holds four keys per group in registers. On GB300 with up to 32 rows and a
score width of up to 18432, a 1024-thread block takes 12 bits per pass from the most significant
bit down. Otherwise a 512-thread block skips the common high bits and takes 11 bits per pass.
The radix passes alternate two shared-memory histograms until the threshold's bin
holds exactly the scores still missing or every bit is fixed. Each warp then scans its counts of keys above and at
the threshold per group of pools, one warp scans the (group, warp) totals in pool order, and every selected
pool gets its place: the keys above the threshold and the first ones equal to it.

Each selected pool becomes its four latent-cache rows ``base_row + slot * rows_per_slot + p % tokens_per_block``
(``slot = tables[r, p // tokens_per_block]``, read once per page into shared memory), then come the rows of the
incomplete trailing pool and -1 padding; a row with no visible key gets the dummy id 0, length 1 and ``nonempty``
False, as in ``kpool_select``.

With programmatic dependent launch the row's visible length is read before the grid-dependency wait and the
scores and tables after it; dependents may launch once the wait has passed.
"""

from __future__ import annotations

import cuda.bindings.driver as cuda
import cutlass
import cutlass.cute as cute
import torch
from cutlass import Int32, Int64

#: Pools a row selects and positions per pool: the kernel is compiled for these.
SELECT_K = 512
KPOOL = 4
NUM_THREADS = 512
#: Pools of one key group: four per thread.
GROUP = 4 * NUM_THREADS
#: Key bits a radix pass fixes, and its histogram.
DIGIT_BITS = 11
#: Radix passes at most (32 key bits).
PASSES = (32 + DIGIT_BITS - 1) // DIGIT_BITS
#: Widest score row the kernel takes, in key groups held in registers.
MAX_GROUPS = 17
#: Key groups read before the row's length is known (8,192 positions of context).
EARLY_GROUPS = 1


# --------------------------------------------------------------------------------------------------------------
# PTX helpers
# --------------------------------------------------------------------------------------------------------------
def _ld_cg_s64(addr):
    return cute.arch.inline_ptx(
        "ld.global.cg.s64 {$w0}, [{$r0}];", write_only_types=[Int64], read_only_args=[addr]
    )


def _ld_cg_s64_if(addr, pred):
    """The int64 at ``addr`` if ``pred`` (an Int32), else 0."""
    return cute.arch.inline_ptx(
        "{ .reg .pred p; setp.ne.s32 p, {$r1}, 0; mov.b64 {$w0}, 0;"
        " @p ld.global.cg.s64 {$w0}, [{$r0}]; }",
        write_only_types=[Int64],
        read_only_args=[addr, pred],
    )


def _ld_cg_v4_if(addr, pred):
    """The four words at ``addr`` if ``pred`` (an Int32), else zeros."""
    return cute.arch.inline_ptx(
        "{ .reg .pred p; setp.ne.s32 p, {$r1}, 0; mov.b32 {$w0}, 0; mov.b32 {$w1}, 0; mov.b32 {$w2}, 0;"
        " mov.b32 {$w3}, 0; @p ld.global.cg.v4.b32 {{$w0}, {$w1}, {$w2}, {$w3}}, [{$r0}]; }",
        write_only_types=[Int32] * 4,
        read_only_args=[addr, pred],
    )


def _st_b32(addr, v):
    cute.arch.inline_ptx("st.global.b32 [{$r0}], {$r1};", read_only_args=[addr, v])


def _st_u8(addr, v):
    cute.arch.inline_ptx(
        "{ .reg .b16 t; cvt.u16.u32 t, {$r1}; st.global.u8 [{$r0}], t; }",
        read_only_args=[addr, v],
    )


def _st_v4_b32(addr, a, b, c, d):
    cute.arch.inline_ptx(
        "st.global.v4.b32 [{$r0}], {{$r1}, {$r2}, {$r3}, {$r4}};",
        read_only_args=[addr, a, b, c, d],
    )


def _ld_shared(addr):
    return cute.arch.inline_ptx(
        "ld.shared.b32 {$w0}, [{$r0}];", write_only_types=[Int32], read_only_args=[addr]
    )


def _ld_shared_if(addr, pred):
    """The word at shared ``addr`` if ``pred`` (an Int32), else 0."""
    return cute.arch.inline_ptx(
        "{ .reg .pred p; setp.ne.s32 p, {$r1}, 0; mov.b32 {$w0}, 0; @p ld.shared.b32 {$w0}, [{$r0}]; }",
        write_only_types=[Int32],
        read_only_args=[addr, pred],
    )


def _ld_shared_v4(addr):
    return cute.arch.inline_ptx(
        "ld.shared.v4.b32 {{$w0}, {$w1}, {$w2}, {$w3}}, [{$r0}];",
        write_only_types=[Int32] * 4,
        read_only_args=[addr],
    )


def _st_shared(addr, v):
    cute.arch.inline_ptx("st.shared.b32 [{$r0}], {$r1};", read_only_args=[addr, v])


def _st_shared_if(addr, v, pred):
    """Store ``v`` at shared ``addr`` if ``pred`` (an Int32)."""
    cute.arch.inline_ptx(
        "{ .reg .pred p; setp.ne.s32 p, {$r2}, 0; @p st.shared.b32 [{$r0}], {$r1}; }",
        read_only_args=[addr, v, pred],
    )


def _st_shared_v4(addr, a, b, c, d):
    cute.arch.inline_ptx(
        "st.shared.v4.b32 [{$r0}], {{$r1}, {$r2}, {$r3}, {$r4}};",
        read_only_args=[addr, a, b, c, d],
    )


def _red_add_shared_if(addr, v, pred):
    """Add ``v`` at shared ``addr`` if ``pred`` (an Int32)."""
    cute.arch.inline_ptx(
        "{ .reg .pred p; setp.ne.s32 p, {$r2}, 0; @p red.shared.add.u32 [{$r0}], {$r1}; }",
        read_only_args=[addr, v, pred],
    )


def _shr(x, s):
    """Logical ``x >> s``; 0 for ``s >= 32``."""
    return cute.arch.inline_ptx(
        "shr.b32 {$w0}, {$r0}, {$r1};", write_only_types=[Int32], read_only_args=[x, s]
    )


def _shl(x, s):
    """``x << s``; 0 for ``s >= 32``."""
    return cute.arch.inline_ptx(
        "shl.b32 {$w0}, {$r0}, {$r1};", write_only_types=[Int32], read_only_args=[x, s]
    )


def _gt_u32(a, b):
    """1 if ``a > b`` as unsigned integers, else 0."""
    return cute.arch.inline_ptx(
        "{ .reg .pred p; setp.gt.u32 p, {$r0}, {$r1}; selp.s32 {$w0}, 1, 0, p; }",
        write_only_types=[Int32],
        read_only_args=[a, b],
    )


def _min_u32(a, b):
    return cute.arch.inline_ptx(
        "min.u32 {$w0}, {$r0}, {$r1};", write_only_types=[Int32], read_only_args=[a, b]
    )


def _max_u32(a, b):
    return cute.arch.inline_ptx(
        "max.u32 {$w0}, {$r0}, {$r1};", write_only_types=[Int32], read_only_args=[a, b]
    )


def _min_s32(a, b):
    return cute.arch.inline_ptx(
        "min.s32 {$w0}, {$r0}, {$r1};", write_only_types=[Int32], read_only_args=[a, b]
    )


def _max_s32(a, b):
    return cute.arch.inline_ptx(
        "max.s32 {$w0}, {$r0}, {$r1};", write_only_types=[Int32], read_only_args=[a, b]
    )


def _selp(c, x, y):
    """``x if c != 0 else y``."""
    return cute.arch.inline_ptx(
        "{ .reg .pred p; setp.ne.s32 p, {$r0}, 0; selp.b32 {$w0}, {$r1}, {$r2}, p; }",
        write_only_types=[Int32],
        read_only_args=[c, x, y],
    )


def _clz(x):
    return cute.arch.inline_ptx(
        "clz.b32 {$w0}, {$r0};", write_only_types=[Int32], read_only_args=[x]
    )


def _order_key(bits):
    """The order key of the FP32 value with these bits: ``~bits`` for a set sign bit, else ``bits | 2^31``."""
    return cute.arch.inline_ptx(
        "{ .reg .pred p; .reg .b32 n, o; setp.lt.s32 p, {$r0}, 0; not.b32 n, {$r0};"
        " or.b32 o, {$r0}, 0x80000000; selp.b32 {$w0}, n, o, p; }",
        write_only_types=[Int32],
        read_only_args=[bits],
    )


def _redux_min_u32(x):
    return cute.arch.inline_ptx(
        "redux.sync.min.u32 {$w0}, {$r0}, 0xffffffff;", write_only_types=[Int32], read_only_args=[x]
    )


def _redux_max_u32(x):
    return cute.arch.inline_ptx(
        "redux.sync.max.u32 {$w0}, {$r0}, 0xffffffff;", write_only_types=[Int32], read_only_args=[x]
    )


def _warp_scan(v):
    """Inclusive sum of ``v`` over the warp's lanes in order (all lanes call it)."""
    step = "shfl.sync.up.b32 t|p, a, {}, 0, 0xffffffff; @p add.s32 a, a, t; "
    return cute.arch.inline_ptx(
        "{ .reg .b32 a, t; .reg .pred p; mov.b32 a, {$r0}; "
        + "".join(step.format(off) for off in (1, 2, 4, 8, 16))
        + "mov.b32 {$w0}, a; }",
        write_only_types=[Int32],
        read_only_args=[v],
    )


def _ballot(p):
    return cute.arch.inline_ptx(
        "{ .reg .pred q; setp.ne.s32 q, {$r0}, 0; vote.sync.ballot.b32 {$w0}, q, 0xffffffff; }",
        write_only_types=[Int32],
        read_only_args=[p],
    )


def _bfind(x):
    """Position of the most significant set bit of ``x``."""
    return cute.arch.inline_ptx(
        "bfind.u32 {$w0}, {$r0};", write_only_types=[Int32], read_only_args=[x]
    )


def _redux_add(x):
    return cute.arch.inline_ptx(
        "redux.sync.add.s32 {$w0}, {$r0}, 0xffffffff;", write_only_types=[Int32], read_only_args=[x]
    )


# --------------------------------------------------------------------------------------------------------------
# Kernel
# --------------------------------------------------------------------------------------------------------------
@cute.kernel
def _kpool_select_decode_kernel(
    scores_addr: Int64,
    score_stride: Int32,
    score_width: Int32,
    kv_addr: Int64,
    bt_addr: Int64,
    bt_stride: Int32,
    packed_addr: Int64,
    lengths_addr: Int64,
    nonempty_addr: Int64,
    base_row: Int32,
    rows_per_slot: Int32,
    OUT_W: cutlass.Constexpr[int],
    TPB: cutlass.Constexpr[int],
    GROUPS: cutlass.Constexpr[int],
    PAGES: cutlass.Constexpr[int],
    WIDE: cutlass.Constexpr[bool],
):
    num_threads = 1024 if WIDE else NUM_THREADS
    num_warps = num_threads // 32
    digit_bits = 12 if WIDE else DIGIT_BITS
    bins = 1 << digit_bits
    group_size = 4 * num_threads
    tidx, _, _ = cute.arch.thread_idx()
    bidx, _, _ = cute.arch.block_idx()
    lane = cute.arch.lane_idx()
    warp = cute.arch.make_warp_uniform(cute.arch.warp_idx())
    page_iters = (PAGES + num_threads - 1) // num_threads

    @cute.struct
    class SharedStorage:
        hist: cute.struct.Align[cute.struct.MemRange[Int32, 2 * bins], 16]
        sel: cute.struct.Align[cute.struct.MemRange[Int32, SELECT_K], 16]
        page_rows: cute.struct.Align[cute.struct.MemRange[Int32, page_iters * num_threads], 16]
        tab: cute.struct.Align[cute.struct.MemRange[Int32, GROUPS * num_warps + 32], 16]
        wa: cute.struct.MemRange[Int32, 32]
        wb: cute.struct.MemRange[Int32, 32]

    smem = cutlass.utils.SmemAllocator()
    storage = smem.allocate(SharedStorage)
    s_hist = storage.hist.data_ptr().toint()
    s_sel = storage.sel.data_ptr().toint()
    s_page = storage.page_rows.data_ptr().toint()
    s_tab = storage.tab.data_ptr().toint()
    s_wa = storage.wa.data_ptr().toint()
    s_wb = storage.wb.data_ptr().toint()

    row = Int64(bidx)
    kv_len = Int32(_ld_cg_s64(kv_addr + row * 8))
    cute.arch.griddepcontrol_wait()
    cute.arch.griddepcontrol_launch_dependents()
    bt_row = bt_addr + row * Int64(bt_stride) * 8
    srow = scores_addr + row * Int64(score_stride) * 4
    # Every load first. The first key groups and table entries are read whatever the row's length (within
    # the score row and the table), so they do not wait for it; the rest only as far as the row reaches.
    vals = []
    for k in cutlass.range_constexpr(min(GROUPS, EARLY_GROUPS)):
        q = tidx + k * num_threads
        vals.append(_ld_cg_v4_if(srow + Int64(q) * 16, Int32(q * 4 < score_width)))
    slots = [_ld_cg_s64_if(bt_row + Int64(tidx) * 8, Int32(tidx < PAGES))]
    num_cand = kv_len // KPOOL
    tail = kv_len - num_cand * KPOOL
    pages = (kv_len + TPB - 1) // TPB
    for k in cutlass.range_constexpr(min(GROUPS, EARLY_GROUPS), GROUPS):
        q = tidx + k * num_threads
        vals.append(_ld_cg_v4_if(srow + Int64(q) * 16, Int32(q * 4 < num_cand)))
    for j in cutlass.range_constexpr(1, page_iters):
        p = tidx + j * num_threads
        slots.append(_ld_cg_s64_if(bt_row + Int64(p) * 8, Int32(p < pages)))
    _st_shared_v4(s_hist + tidx * 16, Int32(0), Int32(0), Int32(0), Int32(0))
    # Values of the radix passes, defined on every path (the passes run in a loop of the long-row branch).
    width = Int32(0)
    lo = Int32(0)
    mask = Int32(0)
    hist = Int32(0)
    nxt = Int32(0)
    top = Int32(0)
    h0 = Int32(0)
    h1 = Int32(0)
    h2 = Int32(0)
    h3 = Int32(0)
    count = Int32(0)
    incl = Int32(0)
    above = Int32(0)
    b = Int32(0)
    h = Int32(0)
    rest = Int32(0)
    total = Int32(0)
    crossing = Int32(0)
    acc = Int32(0)
    g0 = Int32(0)
    g1 = Int32(0)
    g2 = Int32(0)
    g3 = Int32(0)
    step1 = Int32(0)
    step2 = Int32(0)
    step3 = Int32(0)
    lane_b = Int32(0)
    lane_h = Int32(0)
    lane_rest = Int32(0)
    owner = Int32(0)
    n_sel = num_cand
    if num_cand > SELECT_K:
        n_sel = Int32(SELECT_K)
        keys = []
        if cutlass.const_expr(WIDE):
            for k in cutlass.range_constexpr(GROUPS):
                for m in cutlass.range_constexpr(4):
                    keys.append(_order_key(vals[k][m]))
            cute.arch.barrier()
            bits = Int32(0)
            prefix = Int32(0)
        else:
            kmin = Int32(-1)
            kmax = Int32(0)
            for k in cutlass.range_constexpr(GROUPS):
                for m in cutlass.range_constexpr(4):
                    keys.append(_order_key(vals[k][m]))
                if k * group_size < num_cand:
                    for m in cutlass.range_constexpr(4):
                        live = Int32((tidx + k * num_threads) * 4 + m < num_cand)
                        kmin = _min_u32(kmin, _selp(live, keys[4 * k + m], Int32(-1)))
                        kmax = _max_u32(kmax, _selp(live, keys[4 * k + m], Int32(0)))
            kmin = _redux_min_u32(kmin)
            kmax = _redux_max_u32(kmax)
            if lane == 0:
                _st_shared(s_wa + warp * 4, kmin)
                _st_shared(s_wb + warp * 4, kmax)
            cute.arch.barrier()
            in_range = lane < num_warps
            gmin = _redux_min_u32(
                _selp(Int32(in_range), _ld_shared_if(s_wa + lane * 4, Int32(in_range)), Int32(-1))
            )
            gmax = _redux_max_u32(
                _selp(Int32(in_range), _ld_shared_if(s_wb + lane * 4, Int32(in_range)), Int32(0))
            )
            # The high key bits every key shares are the threshold's; 32 when all keys are equal.
            bits = _clz(gmin ^ gmax)
            prefix = _shr(gmax, 32 - bits)
        need = Int32(SELECT_K)
        done = Int32(0)
        if bits == 32:
            done = Int32(1)
        for pi in cutlass.range(PASSES):
            if done == 0:
                width = _min_s32(Int32(digit_bits), 32 - bits)
                lo = 32 - bits - width
                mask = _shl(Int32(1), width) - 1
                hist = s_hist + (pi & 1) * (bins * 4)
                nxt = s_hist + ((pi + 1) & 1) * (bins * 4)
                for k in cutlass.range_constexpr(GROUPS):
                    if k * group_size < num_cand:
                        for m in cutlass.range_constexpr(4):
                            digit = _shr(keys[4 * k + m], lo) & mask
                            hit = Int32((tidx + k * num_threads) * 4 + m < num_cand) & Int32(
                                _shr(keys[4 * k + m], 32 - bits) == prefix
                            )
                            _red_add_shared_if(hist + digit * 4, Int32(1), hit)
                cute.arch.barrier()
                # Thread t holds bins [bins - 4 (t + 1), bins - 4 t), so warp w the 128 bins below warp w - 1's.
                top = bins - tidx * 4
                h0, h1, h2, h3 = _ld_shared_v4(hist + (top - 4) * 4)
                count = h0 + h1 + h2 + h3
                total = _redux_add(count)
                if lane == 0:
                    _st_shared(s_wa + warp * 4, total)
                # The other histogram's last readers, the previous pass's search, are past this pass's first barrier.
                _st_shared_v4(nxt + tidx * 16, Int32(0), Int32(0), Int32(0), Int32(0))
                cute.arch.barrier()
                # The warp whose bins hold the threshold, counting from the top; every warp finds it.
                if cutlass.const_expr(WIDE):
                    wc = _ld_shared(s_wa + lane * 4)
                    incl = _warp_scan(wc)
                    crossing = _bfind(_ballot(Int32(incl - wc < need) & Int32(incl >= need)))
                    above = cute.arch.shuffle_sync(incl - wc, crossing)
                else:
                    crossing = Int32(-1)
                    above = Int32(0)
                    acc = Int32(0)
                    for w4 in cutlass.range_constexpr(num_warps // 4):
                        t0, t1, t2, t3 = _ld_shared_v4(s_wa + w4 * 16)
                        for j, t in enumerate((t0, t1, t2, t3)):
                            first = Int32(crossing < 0) & Int32(acc + t >= need)
                            crossing = _selp(first, Int32(4 * w4 + j), crossing)
                            above = _selp(first, acc, above)
                            acc = acc + t
                # Lane l reads the bins thread 32 crossing + l holds, top - 1 (g3) down to top - 4 (g0).
                top = bins - (crossing * 32 + lane) * 4
                g0, g1, g2, g3 = _ld_shared_v4(hist + (top - 4) * 4)
                count = g0 + g1 + g2 + g3
                incl = _warp_scan(count) + above
                rest = need - (incl - count)
                step1 = Int32(rest > g3)
                step2 = step1 & Int32(rest - g3 > g2)
                step3 = step2 & Int32(rest - g3 - g2 > g1)
                lane_b = top - 1 - step1 - step2 - step3
                lane_h = _selp(step3, g0, _selp(step2, g1, _selp(step1, g2, g3)))
                lane_rest = rest - _selp(step1, g3, Int32(0)) - _selp(step2, g2, Int32(0))
                lane_rest = lane_rest - _selp(step3, g1, Int32(0))
                # One lane's range holds the threshold: the first whose inclusive count reaches need.
                owner = _bfind(_ballot(Int32(incl - count < need) & Int32(incl >= need)))
                b = cute.arch.shuffle_sync(lane_b, owner)
                h = cute.arch.shuffle_sync(lane_h, owner)
                need = cute.arch.shuffle_sync(lane_rest, owner)
                prefix = _shl(prefix, width) | b
                bits = bits + width
                if h == need:
                    done = Int32(1)
                if bits == 32:
                    done = Int32(1)
        # Keys whose top ``bits`` bits exceed ``prefix`` are selected, and the first ``need`` equal to it.
        shift = 32 - bits
        # Per group of pools, each lane's count above (low half) and at (high half) the threshold,
        # scanned over the warp.
        entries = (num_cand + group_size - 1) // group_size * num_warps
        before = []
        for k in cutlass.range_constexpr(GROUPS):
            before_k = Int32(0)
            if k * group_size < num_cand:
                mine = Int32(0)
                for m in cutlass.range_constexpr(4):
                    live = Int32((tidx + k * num_threads) * 4 + m < num_cand)
                    kp = _shr(keys[4 * k + m], shift)
                    mine = mine + (live & _gt_u32(kp, prefix))
                    mine = mine + _shl(live & Int32(kp == prefix), 16)
                incl = _warp_scan(mine)
                if lane == 31:
                    _st_shared(s_tab + (k * num_warps + warp) * 4, incl)
                before_k = incl - mine
            before.append(before_k)
        cute.arch.barrier()
        # One warp turns the (group, warp) totals, in pool order, into exclusive offsets.
        if warp == 0:
            per_lane = (GROUPS * num_warps + 31) // 32
            parts = []
            run = Int32(0)
            for j in cutlass.range_constexpr(per_lane):
                e = lane * per_lane + j
                parts.append(_ld_shared_if(s_tab + e * 4, Int32(e < entries)))
                run = run + parts[j]
            off = _warp_scan(run) - run
            for j in cutlass.range_constexpr(per_lane):
                e = lane * per_lane + j
                _st_shared_if(s_tab + e * 4, off, Int32(e < entries))
                off = off + parts[j]
        cute.arch.barrier()
        for k in cutlass.range_constexpr(GROUPS):
            if k * group_size < num_cand:
                base = _ld_shared(s_tab + (k * num_warps + warp) * 4) + before[k]
                gt_before = base & 0xFFFF
                eq_before = _shr(base, 16)
                for m in cutlass.range_constexpr(4):
                    i = (tidx + k * num_threads) * 4 + m
                    live = Int32(i < num_cand)
                    kp = _shr(keys[4 * k + m], shift)
                    gt = live & _gt_u32(kp, prefix)
                    eq = live & Int32(kp == prefix)
                    _st_shared_if(s_sel + (gt_before + _min_s32(eq_before, need)) * 4, i, gt)
                    gt_before = gt_before + gt
                    _st_shared_if(
                        s_sel + (gt_before + eq_before) * 4, i, eq & Int32(eq_before < need)
                    )
                    eq_before = eq_before + eq
    # The first row of each page, which the expansion reads; the slots have long arrived.
    for j in cutlass.range_constexpr(page_iters):
        p = tidx + j * num_threads
        first = Int32(Int64(base_row) + slots[j] * Int64(rows_per_slot))
        _st_shared_if(s_page + p * 4, first, Int32(p < pages))
    cute.arch.barrier()

    # Packed latent rows: selected pool c in columns [4 c, 4 c + 4), the trailing pool's rows after them.
    length = n_sel * KPOOL + tail
    for c in cutlass.range(tidx, OUT_W // 4, num_threads):
        v0 = Int32(-1)
        v1 = Int32(-1)
        v2 = Int32(-1)
        v3 = Int32(-1)
        if c < n_sel:
            pool = c
            if num_cand > SELECT_K:
                pool = _ld_shared(s_sel + c * 4)
            pos = pool * KPOOL
            page = pos // TPB
            v0 = _ld_shared(s_page + page * 4) + (pos - page * TPB)
            v1 = v0 + 1
            v2 = v0 + 2
            v3 = v0 + 3
        if c == n_sel:
            if tail > 0:
                tpos = num_cand * KPOOL
                tpage = tpos // TPB
                t0 = _ld_shared(s_page + tpage * 4) + (tpos - tpage * TPB)
                v0 = t0
                if tail > 1:
                    v1 = t0 + 1
                if tail > 2:
                    v2 = t0 + 2
            if length == 0:
                v0 = Int32(0)
        _st_v4_b32(packed_addr + (row * OUT_W + Int64(c) * 4) * 4, v0, v1, v2, v3)
    if tidx == 0:
        _st_b32(lengths_addr + row * 4, _max_s32(length, Int32(1)))
        _st_u8(nonempty_addr + row, Int32(length > 0))


@cute.jit
def _launch(
    scores_addr: Int64,
    score_stride: Int32,
    score_width: Int32,
    kv_addr: Int64,
    bt_addr: Int64,
    bt_stride: Int32,
    packed_addr: Int64,
    lengths_addr: Int64,
    nonempty_addr: Int64,
    base_row: Int32,
    rows_per_slot: Int32,
    rows: Int32,
    OUT_W: cutlass.Constexpr[int],
    TPB: cutlass.Constexpr[int],
    GROUPS: cutlass.Constexpr[int],
    PAGES: cutlass.Constexpr[int],
    WIDE: cutlass.Constexpr[bool],
    USE_PDL: cutlass.Constexpr[bool],
    stream: cuda.CUstream,
):
    _kpool_select_decode_kernel(
        scores_addr,
        score_stride,
        score_width,
        kv_addr,
        bt_addr,
        bt_stride,
        packed_addr,
        lengths_addr,
        nonempty_addr,
        base_row,
        rows_per_slot,
        OUT_W,
        TPB,
        GROUPS,
        PAGES,
        WIDE,
    ).launch(
        grid=(rows, 1, 1),
        block=(1024 if WIDE else NUM_THREADS, 1, 1),
        stream=stream,
        use_pdl=USE_PDL,
    )


# --------------------------------------------------------------------------------------------------------------
# Host
# --------------------------------------------------------------------------------------------------------------
_compiled: dict = {}


def supports(
    scores: torch.Tensor,
    kv_lens: torch.Tensor,
    block_tables: torch.Tensor,
    tokens_per_block: int,
    select_k: int,
    kpool: int,
    out_width: int,
) -> bool:
    """Whether the kernel takes a ``kpool_select`` call of rows with their own block tables."""
    width = -(-out_width // 64) * 64
    return (
        scores.is_cuda
        and scores.dtype == torch.float32
        and scores.dim() == 2
        and scores.stride(1) == 1
        and scores.stride(0) % 4 == 0
        and scores.data_ptr() % 16 == 0
        and 0 < scores.shape[1] <= MAX_GROUPS * GROUP
        and kv_lens.dtype == torch.int64
        and kv_lens.dim() == 1
        and kv_lens.is_contiguous()
        and kv_lens.shape[0] == scores.shape[0]
        and block_tables.dtype == torch.int64
        and block_tables.dim() == 2
        and block_tables.stride(1) == 1
        and block_tables.shape[0] == scores.shape[0]
        and select_k == SELECT_K
        and kpool == KPOOL
        and tokens_per_block > 0
        and tokens_per_block % KPOOL == 0
        and width >= SELECT_K * KPOOL + KPOOL
        and torch.cuda.get_device_capability(scores.device)[0] == 10
    )


def kpool_select_decode(
    scores: torch.Tensor,
    kv_lens: torch.Tensor,
    block_tables: torch.Tensor,
    tokens_per_block: int,
    *,
    base_row: int,
    rows_per_slot: int,
    out_width: int,
    use_pdl: bool,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """``kpool_select(scores, kv_lens, block_tables, tokens_per_block, select_k=512, kpool=4, ...)`` without
    ``request_ids`` (a call ``supports`` admits), on the current stream. Rows read ``kv_lens[r] // 4`` scores
    and ``kv_lens[r] / tokens_per_block`` table entries, none past ``scores.shape[1]`` or
    ``block_tables.shape[1]``. The first call per output width, block size, score and table width and PDL
    setting compiles, which must happen before CUDA graph capture."""
    rows = scores.shape[0]
    width = -(-out_width // 64) * 64
    device = scores.device
    packed = torch.empty((rows, width), dtype=torch.int32, device=device)
    lengths = torch.empty(rows, dtype=torch.int32, device=device)
    nonempty = torch.empty(rows, dtype=torch.bool, device=device)
    if rows == 0:
        return packed, lengths, nonempty
    args = (
        Int64(scores.data_ptr()),
        Int32(scores.stride(0)),
        Int32(scores.shape[1]),
        Int64(kv_lens.data_ptr()),
        Int64(block_tables.data_ptr()),
        Int32(block_tables.stride(0)),
        Int64(packed.data_ptr()),
        Int64(lengths.data_ptr()),
        Int64(nonempty.data_ptr()),
        Int32(base_row),
        Int32(rows_per_slot),
        Int32(rows),
    )
    wide = (
        rows <= 32
        and scores.shape[1] <= 9 * GROUP
        and torch.cuda.get_device_capability(device) == (10, 3)
    )
    group_size = GROUP * 2 if wide else GROUP
    groups = -(-scores.shape[1] // group_size)
    pages = int(block_tables.shape[1])
    stream = cuda.CUstream(torch.cuda.current_stream().cuda_stream)
    key = (width, int(tokens_per_block), groups, pages, wide, bool(use_pdl))
    fn = _compiled.get(key)
    if fn is None:
        if torch.cuda.is_current_stream_capturing():
            raise RuntimeError(f"compile kpool_select_decode {key} before CUDA graph capture")
        fn = cute.compile(
            _launch,
            *args,
            OUT_W=width,
            TPB=int(tokens_per_block),
            GROUPS=groups,
            PAGES=pages,
            WIDE=wide,
            USE_PDL=bool(use_pdl),
            stream=stream,
        )
        _compiled[key] = fn
    fn(*args, stream)
    return packed, lengths, nonempty
