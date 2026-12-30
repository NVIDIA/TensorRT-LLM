# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""DeepSeek-V4 one-request decode routing folded into the CuTe FC1 prologue (``moe_lowm_fc1(route_fold=...)``): dynamic
EP over 2 or 4 ranks, 384 experts held, tile 8, <= 8 rows, top-6, with the stock routing's output bits."""

from __future__ import annotations

import cutlass
import cutlass.cute as cute
from cutlass import Float32, Int32, Int64
from cutlass.cutlass_dsl import T, dsl_user_op

from tensorrt_llm._torch.kernels.blackwell.moe_decode_front import (
    _asm,
    _i32,
    _ld_shared,
    _red_or_shared,
    _st_shared,
)

NEXP = 384
TOPK = 6
KPAD = 512
NWORDS = NEXP // 32
MAX_ROWS = 8
MAX_PICKS = MAX_ROWS * TOPK
TILE_SHIFT = 3
# 12-input Batcher odd-even sorting network (0-1 principle verified): key[a] >= key[b] after each pair (a, b).
NET = (
    (0, 1), (2, 3), (0, 2), (1, 3), (1, 2), (4, 5), (6, 7), (4, 6), (5, 7), (5, 6), (0, 4), (2, 6), (2, 4), (1, 5),
    (3, 7), (3, 5), (1, 2), (3, 4), (5, 6), (8, 9), (10, 11), (8, 10), (9, 11), (9, 10), (0, 8), (4, 8), (2, 10),
    (6, 10), (2, 4), (6, 8), (1, 9), (5, 9), (3, 11), (7, 11), (3, 5), (7, 9), (1, 2), (3, 4), (5, 6), (7, 8), (9, 10),
)  # fmt: skip
# Shared-memory words of the fold: picks [48], used experts [16], this CTA's entries [12], writer counts [384].
PICK_OFF, BITS_OFF, MINE_OFF, CNT_OFF = 0, MAX_PICKS, MAX_PICKS + 16, MAX_PICKS + 16 + 12
SMEM_WORDS = CNT_OFF + NEXP


def _i64v(x, loc=None, ip=None):
    return Int64(x).ir_value(loc=loc, ip=ip)


@dsl_user_op
def _ldcg_s32(addr, *, loc=None, ip=None) -> Int32:
    return Int32(
        _asm(
            T.i32(),
            [_i64v(addr, loc, ip)],
            "ld.global.cg.s32 $0, [$1];",
            "=r,l,~{memory}",
            loc=loc,
            ip=ip,
        )
    )


@dsl_user_op
def _ldcg_f32(addr, *, loc=None, ip=None) -> Float32:
    return Float32(
        _asm(
            T.f32(),
            [_i64v(addr, loc, ip)],
            "ld.global.cg.f32 $0, [$1];",
            "=f,l,~{memory}",
            loc=loc,
            ip=ip,
        )
    )


@dsl_user_op
def _key(h, e, *, loc=None, ip=None) -> Int64:
    """((int64)h << 32) | (unsigned)(KPAD - 1 - e): the stock route key."""
    return Int64(
        _asm(
            T.i64(),
            [_i32(h, loc, ip), _i32(e, loc, ip)],
            "{ .reg .b32 lo; sub.s32 lo, 511, $2; mov.b64 $0, {lo, $1}; }",
            "=l,r,r",
            False,
            loc=loc,
            ip=ip,
        )
    )


@dsl_user_op
def _max_s64(a, b, *, loc=None, ip=None) -> Int64:
    return Int64(
        _asm(
            T.i64(),
            [_i64v(a, loc, ip), _i64v(b, loc, ip)],
            "max.s64 $0, $1, $2;",
            "=l,l,l",
            False,
            loc=loc,
            ip=ip,
        )
    )


@dsl_user_op
def _min_s64(a, b, *, loc=None, ip=None) -> Int64:
    return Int64(
        _asm(
            T.i64(),
            [_i64v(a, loc, ip), _i64v(b, loc, ip)],
            "min.s64 $0, $1, $2;",
            "=l,l,l",
            False,
            loc=loc,
            ip=ip,
        )
    )


@dsl_user_op
def _warp_max_key(k, *, loc=None, ip=None) -> Int64:
    """The warp's largest 64-bit key (high word signed, then the low word unsigned), in every lane (stock
    ``warp_max_key``)."""
    return Int64(
        _asm(
            T.i64(),
            [_i64v(k, loc, ip)],
            "{ .reg .b32 h, l, lm, top, low; .reg .pred p; mov.b64 {l, h}, $1;"
            " redux.sync.max.s32 top, h, 0xffffffff; setp.eq.s32 p, h, top; selp.b32 lm, l, 0, p;"
            " redux.sync.max.u32 low, lm, 0xffffffff; mov.b64 $0, {low, top}; }",
            "=l,l",
            loc=loc,
            ip=ip,
        )
    )


@dsl_user_op
def _pop_sel(k0, win, nxt, cur, *, loc=None, ip=None) -> Int64:
    """k0 == win ? nxt : cur."""
    return Int64(
        _asm(
            T.i64(),
            [_i64v(k0, loc, ip), _i64v(win, loc, ip), _i64v(nxt, loc, ip), _i64v(cur, loc, ip)],
            "{ .reg .pred p; setp.eq.s64 p, $1, $2; selp.b64 $0, $3, $4, p; }",
            "=l,l,l,l,l",
            False,
            loc=loc,
            ip=ip,
        )
    )


@dsl_user_op
def _pop_none(k0, win, cur, *, loc=None, ip=None) -> Int64:
    """k0 == win ? KEY_NONE : cur."""
    return Int64(
        _asm(
            T.i64(),
            [_i64v(k0, loc, ip), _i64v(win, loc, ip), _i64v(cur, loc, ip)],
            "{ .reg .pred p; .reg .b64 n; mov.b64 n, 0x8000000000000000; setp.eq.s64 p, $1, $2; selp.b64 $0, n, $3, p; }",  # noqa: E501
            "=l,l,l,l",
            False,
            loc=loc,
            ip=ip,
        )
    )


@dsl_user_op
def _key_expert(win, *, loc=None, ip=None) -> Int32:
    return Int32(
        _asm(
            T.i32(),
            [_i64v(win, loc, ip)],
            "{ .reg .b32 l, h; mov.b64 {l, h}, $1; sub.s32 $0, 511, l; }",
            "=r,l",
            False,
            loc=loc,
            ip=ip,
        )  # fmt: skip
    )


@dsl_user_op
def _sel(c, a, b, *, loc=None, ip=None) -> Int32:
    """c != 0 ? a : b (int32)."""
    return Int32(
        _asm(
            T.i32(),
            [_i32(c, loc, ip), _i32(a, loc, ip), _i32(b, loc, ip)],
            "{ .reg .pred q; setp.ne.s32 q, $1, 0; selp.b32 $0, $2, $3, q; }",
            "=r,r,r,r",
            False,
            loc=loc,
            ip=ip,
        )
    )


@dsl_user_op
def _self(c, a, b, *, loc=None, ip=None) -> Float32:
    """c != 0 ? a : b (fp32)."""
    return Float32(
        _asm(
            T.f32(),
            [
                _i32(c, loc, ip),
                Float32(a).ir_value(loc=loc, ip=ip),
                Float32(b).ir_value(loc=loc, ip=ip),
            ],
            "{ .reg .pred q; setp.ne.s32 q, $1, 0; selp.f32 $0, $2, $3, q; }",
            "=f,r,f,f",
            False,
            loc=loc,
            ip=ip,
        )
    )


def _cmp(op: str):
    @dsl_user_op
    def f(a, b, *, loc=None, ip=None) -> Int32:
        return Int32(
            _asm(
                T.i32(),
                [_i32(a, loc, ip), _i32(b, loc, ip)],
                f"{{ .reg .pred q; setp.{op}.s32 q, $1, $2; selp.b32 $0, 1, 0, q; }}",
                "=r,r,r",
                False,
                loc=loc,
                ip=ip,
            )
        )

    return f


_lt, _ge, _eq, _ne = _cmp("lt"), _cmp("ge"), _cmp("eq"), _cmp("ne")


@dsl_user_op
def _ballot(c, *, loc=None, ip=None) -> Int32:
    return Int32(
        _asm(
            T.i32(),
            [_i32(c, loc, ip)],
            "{ .reg .pred q; setp.ne.s32 q, $1, 0; vote.sync.ballot.b32 $0, q, 0xffffffff; }",
            "=r,r",
            loc=loc,
            ip=ip,
        )
    )


@dsl_user_op
def _popc(x, *, loc=None, ip=None) -> Int32:
    return Int32(
        _asm(T.i32(), [_i32(x, loc, ip)], "popc.b32 $0, $1;", "=r,r", False, loc=loc, ip=ip)
    )


@dsl_user_op
def _shfl_up(v, off: int, *, loc=None, ip=None) -> Int32:
    return Int32(
        _asm(
            T.i32(),
            [_i32(v, loc, ip)],
            f"shfl.sync.up.b32 $0, $1, {off}, 0, 0xffffffff;",
            "=r,r",
            loc=loc,
            ip=ip,
        )
    )


@dsl_user_op
def _shfl_idx(v, src, *, loc=None, ip=None) -> Int32:
    return Int32(
        _asm(
            T.i32(),
            [_i32(v, loc, ip), _i32(src, loc, ip)],
            "shfl.sync.idx.b32 $0, $1, $2, 31, 0xffffffff;",
            "=r,r,r",
            loc=loc,
            ip=ip,
        )
    )


@dsl_user_op
def _match_any(v, *, loc=None, ip=None) -> Int32:
    return Int32(
        _asm(
            T.i32(),
            [_i32(v, loc, ip)],
            "match.any.sync.b32 $0, $1, 0xffffffff;",
            "=r,r",
            loc=loc,
            ip=ip,
        )
    )


@dsl_user_op
def _syncwarp(*, loc=None, ip=None) -> None:
    _asm(None, [], "bar.warp.sync 0xffffffff;", "~{memory}", loc=loc, ip=ip)


@dsl_user_op
def _st_global_s32(addr, v, *, loc=None, ip=None) -> None:
    _asm(
        None,
        [_i64v(addr, loc, ip), _i32(v, loc, ip)],
        "st.global.s32 [$0], $1;",
        "l,r,~{memory}",
        loc=loc,
        ip=ip,
    )


@dsl_user_op
def _st_global_u16(addr, v, *, loc=None, ip=None) -> None:
    _asm(None, [_i64v(addr, loc, ip), _i32(v, loc, ip)], "{ .reg .b16 t; cvt.u16.u32 t, $1; st.global.u16 [$0], t; }",
         "l,r,~{memory}", loc=loc, ip=ip)  # fmt: skip


@dsl_user_op
def _flag_release(addr, v, *, loc=None, ip=None) -> None:
    _asm(None, [_i64v(addr, loc, ip), _i32(v, loc, ip)], "fence.acq_rel.gpu; st.release.gpu.global.s32 [$0], $1;",
         "l,r,~{memory}", loc=loc, ip=ip)  # fmt: skip


@dsl_user_op
def _ld_acquire_s32(addr, *, loc=None, ip=None) -> Int32:
    return Int32(_asm(T.i32(), [_i64v(addr, loc, ip)], "ld.acquire.gpu.global.s32 $0, [$1];", "=r,l,~{memory}",
                      loc=loc, ip=ip))  # fmt: skip


@dsl_user_op
def _atom_add_acq_rel(addr, v, *, loc=None, ip=None) -> Int32:
    return Int32(_asm(T.i32(), [_i64v(addr, loc, ip), _i32(v, loc, ip)], "atom.add.acq_rel.gpu.global.s32 $0, [$1], $2;",  # noqa: E501
                      "=r,l,r,~{memory}", loc=loc, ip=ip))  # fmt: skip


@dsl_user_op
def _st_relaxed_s32(addr, v, *, loc=None, ip=None) -> None:
    _asm(None, [_i64v(addr, loc, ip), _i32(v, loc, ip)], "st.relaxed.gpu.global.s32 [$0], $1;", "l,r,~{memory}",
         loc=loc, ip=ip)  # fmt: skip


@dsl_user_op
def _add_rn(a, b, *, loc=None, ip=None) -> Float32:
    return Float32(_asm(T.f32(), [Float32(a).ir_value(loc=loc, ip=ip), Float32(b).ir_value(loc=loc, ip=ip)],
                        "add.rn.f32 $0, $1, $2;", "=f,f,f", False, loc=loc, ip=ip))  # fmt: skip


@dsl_user_op
def _mul_rn(a, b, *, loc=None, ip=None) -> Float32:
    return Float32(_asm(T.f32(), [Float32(a).ir_value(loc=loc, ip=ip), Float32(b).ir_value(loc=loc, ip=ip)],
                        "mul.rn.f32 $0, $1, $2;", "=f,f,f", False, loc=loc, ip=ip))  # fmt: skip


@dsl_user_op
def _div_rn(a, b, *, loc=None, ip=None) -> Float32:
    return Float32(_asm(T.f32(), [Float32(a).ir_value(loc=loc, ip=ip), Float32(b).ir_value(loc=loc, ip=ip)],
                        "div.rn.f32 $0, $1, $2;", "=f,f,f", False, loc=loc, ip=ip))  # fmt: skip


@dsl_user_op
def _bf16_bits(x, *, loc=None, ip=None) -> Int32:
    return Int32(_asm(T.i32(), [Float32(x).ir_value(loc=loc, ip=ip)],
                      "{ .reg .b16 t; cvt.rn.bf16.f32 t, $1; cvt.u32.u16 $0, t; }", "=r,f", False, loc=loc, ip=ip))  # noqa: E501 # fmt: skip


def _shr(width: int):
    @dsl_user_op
    def f(x, *, loc=None, ip=None) -> Int32:
        return Int32(
            _asm(
                T.i32(),
                [_i32(x, loc, ip)],
                f"shr.b32 $0, $1, {width};",
                "=r,r",
                False,
                loc=loc,
                ip=ip,
            )
        )

    return f


_SHR = {w: _shr(w) for w in (2, 4, 8, 16)}


@cute.jit
def _nth_bit(x: Int32, k: Int32) -> Int32:
    """The 0-based k-th set bit of x (k < popc(x)): a 5-step popc search (logical shifts)."""
    pos = Int32(0)
    for half in cutlass.range_constexpr(4):
        width = 16 >> half
        c = _popc(x & Int32((1 << width) - 1))
        go = _ge(k, c)
        k = k - _sel(go, c, Int32(0))
        x = _sel(go, _SHR[width](x), x)
        pos = pos + _sel(go, Int32(width), Int32(0))
    return pos + _sel(_ge(k, x & Int32(1)), Int32(1), Int32(0))


@cute.jit
def _lanemask_lt(lane: Int32) -> Int32:
    return (Int32(1) << lane) - Int32(1)


@cute.jit
def fold_rows(hi_addr: Int64, m: Int32, smem_base: Int32, warp: Int32, lane: Int32):
    """Warps 0..m-1: row ``warp``'s exact top-6 into the picks (stock order) and its experts into the used words
    (zeroed before the dependency wait)."""
    if warp < m:
        row = warp
        rbase = hi_addr + Int64(row * NEXP + lane) * Int64(4)
        h = [_ldcg_s32(rbase + Int64(128 * i)) for i in range(NEXP // 32)]
        key = [_key(h[i], lane + Int32(32 * i)) for i in range(NEXP // 32)]
        for c in cutlass.range_constexpr(len(NET)):
            a, b = NET[c]
            ka = _max_s64(key[a], key[b])
            kb = _min_s64(key[a], key[b])
            key[a] = ka
            key[b] = kb
        my_e = Int32(0)
        for k in cutlass.range_constexpr(TOPK):
            win = _warp_max_key(key[0])
            my_e = _sel(_eq(lane, Int32(k)), _key_expert(win), my_e)
            k0 = key[0]
            nk = [_pop_sel(k0, win, key[j + 1], key[j]) for j in range(TOPK - 1)]
            nk.append(_pop_none(k0, win, key[TOPK - 1]))
            for j in cutlass.range_constexpr(TOPK):
                key[j] = nk[j]
        if lane < TOPK:
            _st_shared(smem_base + (PICK_OFF + row * TOPK + lane) * 4, my_e)
            _red_or_shared(smem_base + (BITS_OFF + (my_e >> 5)) * 4, Int32(1) << (my_e & 31))


@cute.jit
def _split(lane: Int32, m: Int32, rank: Int32, smem_base: Int32):
    """The used-expert scan and the N = 2 split (stock home_first, owner rule verbatim) of the picks in shared memory:
    -> (bits, excl, pop, own0, own1, n_ctas, e_lo, e_hi) for this lane."""
    n = m * TOPK
    lw = cutlass.min(lane, Int32(15))
    bits = _sel(_lt(lane, Int32(NWORDS)), _ld_shared(smem_base + (BITS_OFF + lw) * 4), Int32(0))
    e_lo = _sel(
        _lt(lane, n),
        _ld_shared(smem_base + (PICK_OFF + cutlass.min(lane, Int32(MAX_PICKS - 1))) * 4),
        Int32(-1),
    )
    hi_i = lane + Int32(32)
    e_hi = _sel(
        _lt(hi_i, n),
        _ld_shared(smem_base + (PICK_OFF + cutlass.min(hi_i, Int32(MAX_PICKS - 1))) * 4),
        Int32(-1),
    )
    pop = _popc(bits)
    incl = pop
    for o in cutlass.range_constexpr(4):
        t = _shfl_up(incl, 1 << o)
        incl = incl + _sel(_ge(lane, Int32(1 << o)), t, Int32(0))
    excl = incl - pop
    total = _shfl_idx(incl, Int32(NWORDS - 1))
    s = _shfl_idx(excl, Int32(NWORDS // 2))  # used experts below 192: the start of home 1
    cap = (total + Int32(1)) >> 1
    k0 = cutlass.min(s, cap)
    k1 = cutlass.min(total - s, cap)
    f1 = cap - k0
    o1 = s - k0
    own = []
    for q in cutlass.range_constexpr(2):
        j = lane + Int32(32 * q)
        home = _ge(j, s)
        idx = j - _sel(home, s, Int32(0))
        moved = _ge(idx, cap)
        pos = _sel(home, o1, Int32(0)) + idx - cap
        taker = _ge(pos, f1)
        owner = _sel(moved, taker, home)
        own.append(_ballot(_lt(j, total) & _eq(owner, rank)))
    nct = _popc(own[0]) + _popc(own[1])
    _ = k1
    return bits, excl, pop, own[0], own[1], nct, e_lo, e_hi


@cute.jit
def _split4(lane: Int32, m: Int32, rank: Int32, smem_base: Int32):
    """``_split`` for the N = 4 dynamic split (TEP16): the stock home_first owner rule over 4 homes of 96 experts, with
    the same outputs as ``_split``; a rank's CTAs are its experts in ascending order."""
    n = m * TOPK
    lw = cutlass.min(lane, Int32(15))
    bits = _sel(_lt(lane, Int32(NWORDS)), _ld_shared(smem_base + (BITS_OFF + lw) * 4), Int32(0))
    e_lo = _sel(
        _lt(lane, n),
        _ld_shared(smem_base + (PICK_OFF + cutlass.min(lane, Int32(MAX_PICKS - 1))) * 4),
        Int32(-1),
    )
    hi_i = lane + Int32(32)
    e_hi = _sel(
        _lt(hi_i, n),
        _ld_shared(smem_base + (PICK_OFF + cutlass.min(hi_i, Int32(MAX_PICKS - 1))) * 4),
        Int32(-1),
    )
    pop = _popc(bits)
    incl = pop
    for o in cutlass.range_constexpr(4):
        t = _shfl_up(incl, 1 << o)
        incl = incl + _sel(_ge(lane, Int32(1 << o)), t, Int32(0))
    excl = incl - pop
    total = _shfl_idx(incl, Int32(NWORDS - 1))
    # the used experts below experts 96, 192, 288 (words 3, 6, 9): the starts of homes 1..3
    s1 = _shfl_idx(excl, Int32(3))
    s2 = _shfl_idx(excl, Int32(6))
    s3 = _shfl_idx(excl, Int32(9))
    cap = (total + Int32(3)) >> 2
    u0 = s1
    u1 = s2 - s1
    u2 = s3 - s2
    k0 = cutlass.min(u0, cap)
    k1 = cutlass.min(u1, cap)
    k2 = cutlass.min(u2, cap)
    # spare capacity below ranks 1..3, overflow below homes 1..3
    f1 = cap - k0
    f2 = f1 + (cap - k1)
    f3 = f2 + (cap - k2)
    o1 = u0 - k0
    o2 = o1 + (u1 - k1)
    o3 = o2 + (u2 - k2)
    own = []
    for q in cutlass.range_constexpr(2):
        j = lane + Int32(32 * q)
        h1 = _ge(j, s1)
        h2 = _ge(j, s2)
        h3 = _ge(j, s3)
        home = h1 + h2 + h3
        start = _sel(h3, s3, _sel(h2, s2, _sel(h1, s1, Int32(0))))
        over = _sel(h3, o3, _sel(h2, o2, _sel(h1, o1, Int32(0))))
        idx = j - start
        moved = _ge(idx, cap)
        pos = over + idx - cap
        taker = _ge(pos, f1) + _ge(pos, f2) + _ge(pos, f3)
        owner = _sel(moved, taker, home)
        own.append(_ballot(_lt(j, total) & _eq(owner, rank)))
    nct = _popc(own[0]) + _popc(own[1])
    return bits, excl, pop, own[0], own[1], nct, e_lo, e_hi


@cute.jit
def fold_mine(m: Int32, rank: Int32, y0: Int32, smem_base: Int32, lane: Int32, nranks):
    """One warp: this CTA's entries (n_ctas, expert of token tile y0 or -1, row limit, the tokens of its rows).
    ``nranks`` (compile time): the dynamic split's N, 2 or 4."""
    if cutlass.const_expr(nranks == 4):
        bits, excl, pop, own0, own1, nct, e_lo, e_hi = _split4(lane, m, rank, smem_base)
    else:
        bits, excl, pop, own0, own1, nct, e_lo, e_hi = _split(lane, m, rank, smem_base)
    lt = _lanemask_lt(lane)
    c0 = _popc(own0)
    r0 = _popc(own0 & lt)
    r1 = c0 + _popc(own1 & lt)
    hit0 = _ballot(((own0 >> lane) & Int32(1)) & _eq(r0, y0))
    hit1 = _ballot(((own1 >> lane) & Int32(1)) & _eq(r1, y0))
    f0 = _popc((hit0 & (Int32(0) - hit0)) - Int32(1))
    f1 = _popc((hit1 & (Int32(0) - hit1)) - Int32(1))
    jstar = _sel(hit0, f0, _sel(hit1, f1 + Int32(32), Int32(-1)))
    wm = _ballot(_lt(lane, Int32(NWORDS)) & _ge(jstar, excl) & _lt(jstar, excl + pop))
    w = _sel(wm, _popc((wm & (Int32(0) - wm)) - Int32(1)), Int32(0))
    bw = _shfl_idx(bits, w)
    ew = _shfl_idx(excl, w)
    kk = cutlass.max(jstar - ew, Int32(0))
    e0 = _sel(_ge(jstar, Int32(0)), w * Int32(32) + _nth_bit(bw, kk), Int32(-1))
    m0 = _ballot(_ge(e0, Int32(0)) & _eq(e_lo, e0))
    m1 = _ballot(_ge(e0, Int32(0)) & _eq(e_hi, e0))
    k0c = _popc(m0)
    if lane < 8:
        _st_shared(smem_base + (MINE_OFF + 4 + lane) * 4, Int32(0))
    _syncwarp()
    if e0 >= 0:
        if e_lo == e0:
            _st_shared(smem_base + (MINE_OFF + 4 + _popc(m0 & lt)) * 4, (lane * Int32(43691)) >> 18)
        if e_hi == e0:
            _st_shared(
                smem_base + (MINE_OFF + 4 + k0c + _popc(m1 & lt)) * 4,
                ((lane + Int32(32)) * Int32(43691)) >> 18,
            )
    if lane == 0:
        _st_shared(smem_base + MINE_OFF * 4, nct)
        _st_shared(smem_base + (MINE_OFF + 1) * 4, e0)
        _st_shared(smem_base + (MINE_OFF + 2) * 4, (y0 << TILE_SHIFT) + k0c + _popc(m1))
    _syncwarp()


@cute.jit
def fold_writer(
    m: Int32,
    rank: Int32,
    rsf: Float32,
    sc_addr: Int64,
    smem_base: Int32,
    tables_addr: Int64,
    width: Int32,
    ids_addr: Int64,
    wts_addr: Int64,
    flag_addr: Int64,
    warp: Int32,
    lane: Int32,
    nranks,
):
    """The grid's last (idle) CTA: the full tables (stock [5, width] layout) and the FC2 flag first, then the BF16
    weights and ids in the stock formula and order; ``nranks`` is the split's N (2 or 4)."""
    if warp == 0:
        n = m * TOPK
        if cutlass.const_expr(nranks == 4):
            bits, excl, pop, own0, own1, nct, e_lo, e_hi = _split4(lane, m, rank, smem_base)
        else:
            bits, excl, pop, own0, own1, nct, e_lo, e_hi = _split(lane, m, rank, smem_base)
        lt = _lanemask_lt(lane)
        c0 = _popc(own0)
        # a pick's row inside its expert's block = its expert's picks before it in expanded order
        g0 = _match_any(e_lo)
        g1 = _match_any(e_hi)
        r0 = _popc(g0 & lt)
        r1l = _popc(g1 & lt)
        if e_hi >= 0:
            _st_shared(smem_base + (CNT_OFF + e_hi) * 4, Int32(0))
        _syncwarp()
        if e_lo >= 0:
            if r0 == 0:
                _st_shared(smem_base + (CNT_OFF + e_lo) * 4, _popc(g0))
        _syncwarp()
        base1 = _sel(
            _ge(e_hi, Int32(0)),
            _ld_shared(smem_base + (CNT_OFF + cutlass.max(e_hi, Int32(0))) * 4),
            Int32(0),
        )
        _syncwarp()
        if e_hi >= 0:
            if r1l == 0:
                _st_shared(smem_base + (CNT_OFF + e_hi) * 4, base1 + _popc(g1))
        _syncwarp()
        for hh in cutlass.range_constexpr(2):
            e = e_lo if hh == 0 else e_hi
            i = lane + Int32(32 * hh)
            r = r0 if hh == 0 else base1 + r1l
            ec = cutlass.max(e, Int32(0))
            cnt = _ld_shared(smem_base + (CNT_OFF + ec) * 4)
            wd = ec >> 5
            bw = _shfl_idx(bits, wd)
            ew = _shfl_idx(excl, wd)
            j = ew + _popc(bw & ((Int32(1) << (ec & 31)) - Int32(1)))
            jh = _ge(j, Int32(32))
            jl = j & Int32(31)
            mine = (_sel(jh, own1, own0) >> jl) & Int32(1)
            c = _sel(
                jh,
                c0 + _popc(own1 & ((Int32(1) << jl) - Int32(1))),
                _popc(own0 & ((Int32(1) << jl) - Int32(1))),
            )
            if i < n:
                if mine != 0:
                    pp = (c << TILE_SHIFT) + r
                    _st_global_s32(tables_addr + Int64(i) * Int64(4), pp)
                    _st_global_s32(
                        tables_addr + Int64(width + pp) * Int64(4), (i * Int32(43691)) >> 18
                    )
                    if r == 0:
                        _st_global_s32(tables_addr + Int64(2 * width + c) * Int64(4), e)
                        _st_global_s32(
                            tables_addr + Int64(3 * width + c) * Int64(4), (c << TILE_SHIFT) + cnt
                        )
                else:
                    _st_global_s32(tables_addr + Int64(i) * Int64(4), Int32(-1))
        if lane == 0:
            _st_global_s32(tables_addr + Int64(4 * width) * Int64(4), nct)
            _st_global_s32(tables_addr + Int64(4 * width + 1) * Int64(4), nct << TILE_SHIFT)
        _syncwarp()
        if lane == 0:
            # the call's generation (the router GEMM bumped it, complete before this grid's wait): flag = generation
            _flag_release(flag_addr, _ldcg_s32(flag_addr + Int64(4)))
    row = _sel(_eq(warp, Int32(0)), Int32(MAX_ROWS - 1), warp - Int32(1))
    if row < m:
        p = [
            _ldcg_f32(
                sc_addr
                + Int64(row * NEXP + _ld_shared(smem_base + (PICK_OFF + row * TOPK + k) * 4))
                * Int64(4)
            )
            for k in range(TOPK)
        ]
        sk = p[0]
        for k in cutlass.range_constexpr(1, TOPK):
            sk = _self(_eq(lane, Int32(k)), p[k], sk)
        tot = _add_rn(_add_rn(_add_rn(p[0], p[4]), _add_rn(p[2], Float32(0.0))),
                      _add_rn(_add_rn(p[1], p[5]), _add_rn(p[3], Float32(0.0))))  # fmt: skip
        wgt = _mul_rn(_div_rn(sk, _add_rn(tot, Float32(1e-20))), rsf)
        if lane < TOPK:
            i = row * TOPK + lane
            _st_global_u16(wts_addr + Int64(i) * Int64(2), _bf16_bits(wgt))
            _st_global_s32(
                ids_addr + Int64(i) * Int64(4), _ld_shared(smem_base + (PICK_OFF + i) * 4)
            )


@cute.jit
def fold_flag_wait(flag_addr: Int64, tidx: Int32):
    """FC2's first step: thread 0 waits until the writer's flag equals this call's generation (bumped by the router GEMM
    two grids back, so ordered before this grid); no reset or atomics, as every call has its own generation."""
    if tidx == 0:
        gen = _ldcg_s32(flag_addr + Int64(4))
        while _ld_acquire_s32(flag_addr) != gen:
            cute.arch.inline_ptx("nanosleep.u32 32;")
