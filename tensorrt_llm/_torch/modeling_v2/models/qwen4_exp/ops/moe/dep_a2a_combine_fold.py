# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The NVLink one-sided sentinel combine (`moe_a2a_combine` on a sentinel step) with the routed
experts' finalize folded into its push (`fin`) and the next hyper-connection site's shared-expert
combine, injection and grouped norm folded into its receive (`inject`): one CuTe DSL launch over
the `NVLinkOneSided` workspace in place of the runner's finalize, the combine and
`qwen4_exp_hc_inject_norm`.

The sentinel combine (`moeAlltoAllSentinel.h`, phases C1..C4) of a step with `T` token slots a
rank: every received row `(src, t)` (bit `src` of the slot's receive-source mask, which the
dispatch wrote) is this rank's partial of rank `src`'s token `t`; C2 pushes it into `src`'s combine
landing row `(rank, t)`; C3 polls this rank's own landing rows of the slot's target ranks (the
dispatch's `topkTargetRanks` row: each rank at its first top-k slot, in slot order), re-arms them
and sums them in the fence combine's order (groups of 8 sources: `s0 + s1` for two or fewer, else
the pairwise tree, zero-filled; the groups joined in order), with one rounding to bf16; C4 re-arms
the slot's expert-id rows and advances the round's epoch.

This launch runs the whole round, C1..C4, with the same statements and the same bytes on the wire,
so a rank running it and a rank running the stock combine exchange the same rows:
- the partial it pushes (and its own) is the runner's finalized row: with `fin` it forms it from
  the runner's unfinalized output -- the permuted FC2 rows, the routing weights and the expanded ->
  permuted map -- with the finalize's statements (`dep_lamport_rs_inject._finalized`: an fp32
  accumulator from +0 over the row's picks in this rank's window in top-k slot order, `fma(w, x,
  acc)`, one rounding), only for the rows this rank received; without it, it reads the finalized
  rows. Either way the vector is canonicalized as C2 does (a bf16 lane 0xFFFF becomes 0x7FFF).
- the poll reloads every source still pending each spin (as `pollUntilArrived`); the sum is the
  fence combine's tree in fp32 with `add.rn` (no flush to zero, as the stock kernel is built) and
  `cvt.rn` to bf16.
- with `inject` the rounded row is `routed` of `qwen4_exp_hc_inject_norm(hc, routed, inject,
  norm_weight, eps, C, shared, gate_logits)`, and the launch runs `dep_lamport_rs_inject`'s tail
  (that op's statements and its sum-of-squares tree, which it certifies bitwise against the Triton
  kernel's eight-warp form below 512 rows): `(hc_out, normed)`, `routed` never stored.
- C4 as the stock kernel: CTA 0 of a slot re-arms the slot's expert-id rows of the round's landing
  set (read at its start); the epoch advance runs once the grid completed (`_epoch_kernel`).

The op's host-side round (opened by the dispatch, closed only by `moe_a2a_combine`) is closed by a
"closer": the stock combine of the same geometry over a layout whose round state, target-rank table
and expert-id rows sit in the fence transport's (unused) dispatch payload region, armed with masks 0
and target ranks -1. It pushes and polls nothing and touches no transport state, so it runs on its
own stream behind the dispatch's predecessors, concurrently with the dispatch. C4's epoch advance
is a one-thread kernel on the same stream behind the fold, which the next dispatch joins.

Grid `(C, T)` of `hidden / 8` threads (a thread a 16-byte vector of the row), the `C` CTAs of a slot
one cluster: peer ordinal `j` (rank `(rank + j) % W`) is pushed by CTA `(j - 1) % C`; with `inject`
every CTA of the slot polls the same rows and forms the row, and holds `C_hc / C` streams, and CTA 0
re-arms them after a cluster barrier; without it CTA 0 alone receives and re-arms. Every CTA pushes
before it polls, so the whole grid must be resident at once on
every rank (`resident`); it is compiled for `CTAS_PER_SM` CTAs an SM.

Collective: every rank of the group launches a combine (this one or the stock one) of the same
dispatch at the same point.
"""

from __future__ import annotations

import os
from dataclasses import dataclass

import cuda.bindings.driver as cuda
import cutlass
import cutlass.cute as cute
import torch
from cutlass.cute.runtime import make_fake_stream
from cutlass.cutlass_dsl import T, dsl_user_op

from tensorrt_llm._torch.modeling_v2.models.qwen4_exp.ops.hc import qwen4_exp_hc_inject_norm as _hn
from tensorrt_llm._torch.modeling_v2.models.qwen4_exp.ops.moe import _dep_a2a_config
from tensorrt_llm._torch.modeling_v2.models.qwen4_exp.ops.moe import dep_lamport_rs_inject as _rs

_A2A_FOLD_XLAYER_PF = os.environ.get(
    "TRTLLM_QWEN4_EXP_A2A_FOLD_XLAYER_PF", "1"
).strip().lower() not in (
    "0",
    "false",
    "no",
    "off",
)


def _unpack_pf_cfg(pf_cfg):
    if not _A2A_FOLD_XLAYER_PF or pf_cfg is None:
        return 0, 0, 0, 0, 0
    if len(pf_cfg) == 2:
        m, spans = pf_cfg
        if not spans:
            return 0, 0, 0, 0, 0
        p0, n0 = spans[0]
        p1, n1 = spans[1] if len(spans) >= 2 else (0, 0)
    else:
        m, p0, n0, p1, n1 = pf_cfg
    m = int(m)
    if m not in (1, 2, 3, 4):
        return 0, 0, 0, 0, 0

    def _clean(p, n):
        p_i, n_i = int(p), int(n)
        if p_i <= 0 or n_i < 16:
            return 0, 0
        if m in (1, 2):
            if p_i % 16 != 0:
                return 0, 0
            n_i = (n_i // 16) * 16
            if n_i < 16:
                return 0, 0
        return p_i, n_i

    p0, n0 = _clean(p0, n0)
    p1, n1 = _clean(p1, n1)
    if n0 == 0 and n1 == 0:
        return 0, 0, 0, 0, 0
    return m, p0, n0, p1, n1


@cute.jit
def _issue_xlayer_pf(
    pf0_base: cutlass.Int64,
    pf0_bytes: cutlass.Int32,
    pf1_base: cutlass.Int64,
    pf1_bytes: cutlass.Int32,
    cta_id: cutlass.Int32,
    n_ctas: cutlass.Int32,
    tidx: cutlass.Int32,
    bdim: cutlass.Constexpr[int],
    PF_MODE: cutlass.Constexpr[int],
):
    """Cross-layer L2 prefetch of next layer weights during combine-fold wait (pure L2 hint, 0 bit diff)."""
    if cutlass.const_expr(PF_MODE != 0):
        _PF_CHUNK: cutlass.Constexpr = 16384
        if cutlass.const_expr(PF_MODE == 1 or PF_MODE == 2):
            if tidx == cutlass.Int32(0):
                pol = _rs._pf_policy_evl() if cutlass.const_expr(PF_MODE == 2) else cutlass.Int64(0)
                for pbase, pnb in ((pf0_base, pf0_bytes), (pf1_base, pf1_bytes)):
                    if pbase != cutlass.Int64(0) and pnb > cutlass.Int32(0):
                        nchunks = (pnb + cutlass.Int32(_PF_CHUNK - 1)) // cutlass.Int32(_PF_CHUNK)
                        idx = cta_id
                        while idx < nchunks:
                            off = cutlass.Int64(idx) * cutlass.Int64(_PF_CHUNK)
                            rem = pnb - cutlass.Int32(off)
                            sz = cutlass.Int32(_PF_CHUNK)
                            if rem < cutlass.Int32(_PF_CHUNK):
                                sz = rem
                            sz = sz & cutlass.Int32(-16)
                            if sz >= cutlass.Int32(16):
                                if cutlass.const_expr(PF_MODE == 1):
                                    _rs._pf_bulk(pbase + off, sz)
                                else:
                                    _rs._pf_bulk_evl(pbase + off, sz, pol)
                            idx = idx + n_ctas
        else:
            tid_g = cta_id * cutlass.Int32(bdim) + tidx
            str_g = n_ctas * cutlass.Int32(bdim)
            for pbase, pnb in ((pf0_base, pf0_bytes), (pf1_base, pf1_bytes)):
                if pbase != cutlass.Int64(0) and pnb > cutlass.Int32(0):
                    nlines = (pnb + cutlass.Int32(127)) // cutlass.Int32(128)
                    idx = tid_g
                    while idx < nlines:
                        off = cutlass.Int64(idx) * cutlass.Int64(128)
                        if cutlass.const_expr(PF_MODE == 3):
                            _rs._pf_line(pbase + off)
                        else:
                            _rs._pf_line_evl(pbase + off)
                        idx = idx + str_g


_VEC = 8
_SPLIT_T = _rs._SPLIT_T
_RED_W = _rs._RED_W
#: Rows a rank the `inject` form serves (the inject-norm kernel's eight-warp form).
MAX_ROWS = _rs.MAX_ROWS
#: CTAs an SM the launch is compiled for (`min_blocks_per_mp`): 320 threads at up to 96 registers.
CTAS_PER_SM = 2
#: Sources a slot sums in one group (the stock combine's).
_GROUP = 8
_NOMINAL_CLOCK_HZ = 2_000_000_000
_DEFAULT_TIMEOUT_SEC = 300
_raw_stream = torch._C._cuda_getCurrentRawStream


def _timeout_cycles() -> int:
    """Current MoE A2A timeout budget in SM cycles at the nominal 2 GHz clock."""
    try:
        sec = int(torch.ops.trtllm.moe_a2a_get_timeout())
    except Exception:  # noqa: BLE001 - fallback when native op is unavailable
        sec = 0
    return (sec if sec > 0 else _DEFAULT_TIMEOUT_SEC) * _NOMINAL_CLOCK_HZ


# ------------------------------------------------------------------------------ PTX helpers
@dsl_user_op
def _ldv_v4(addr, pred, *, loc=None, ip=None):
    """16 bytes a peer may be writing (volatile), or zeros where `pred` is 0 (nothing read)."""
    return _hn._asm4(
        [cutlass.Int64(addr), cutlass.Int32(pred)],
        "{ .reg .pred p; setp.ne.b32 p, $5, 0; mov.b32 $0, 0; mov.b32 $1, 0; mov.b32 $2, 0; "
        "mov.b32 $3, 0; @p ld.volatile.global.v4.b32 {$0, $1, $2, $3}, [$4]; }",
        "=r,=r,=r,=r,l,r",
        loc,
        ip,
        side_effects=True,
    )


@dsl_user_op
def _stv_v4(addr, pred, a, b, c, d, *, loc=None, ip=None):
    """16 bytes, volatile (a peer polls them), where `pred` is not 0."""
    _hn._asm(
        T.i32(),
        [cutlass.Int64(addr), cutlass.Int32(pred)] + [cutlass.Int32(v) for v in (a, b, c, d)],
        "{ .reg .pred p; setp.ne.b32 p, $2, 0; @p st.volatile.global.v4.b32 [$1], "
        "{$3, $4, $5, $6}; mov.u32 $0, 0; }",
        "=r,l,r,r,r,r,r",
        loc,
        ip,
        side_effects=True,
    )


@dsl_user_op
def _ld_mask(addr, pred, *, loc=None, ip=None):
    """The 64-bit receive-source mask at `addr` as its two 32-bit halves (0 where `pred` is 0)."""
    ty = T.i32()
    res = _hn._asm(
        _hn.llvm.StructType.get_literal([ty] * 2),
        [cutlass.Int64(addr), cutlass.Int32(pred)],
        "{ .reg .pred p; .reg .b64 m; setp.ne.b32 p, $3, 0; mov.b64 m, 0; @p ld.global.b64 m, [$2]; "
        "mov.b64 {$0, $1}, m; }",
        "=r,=r,l,r",
        loc,
        ip,
        side_effects=True,
    )
    return [cutlass.Int32(_hn.llvm.extractvalue(ty, res, [i], loc=loc, ip=ip)) for i in range(2)]


@dsl_user_op
def _ld_s32p(addr, pred, *, loc=None, ip=None):
    """The int32 at `addr`, or -1 where `pred` is 0."""
    return cutlass.Int32(
        _hn._asm(
            T.i32(),
            [cutlass.Int64(addr), cutlass.Int32(pred)],
            "{ .reg .pred p; setp.ne.b32 p, $2, 0; mov.b32 $0, -1; @p ld.global.b32 $0, [$1]; }",
            "=r,l,r",
            loc,
            ip,
            side_effects=True,
        )
    )


@dsl_user_op
def _ld_bf16_f32p(addr, pred, *, loc=None, ip=None):
    """A bf16 in memory as fp32 (exact), or +0 where `pred` is 0."""
    return cutlass.Float32(
        _hn._asm(
            T.f32(),
            [cutlass.Int64(addr), cutlass.Int32(pred)],
            "{ .reg .pred p; .reg .b16 h; setp.ne.b32 p, $2, 0; mov.b16 h, 0; "
            "@p ld.global.b16 h, [$1]; cvt.f32.bf16 $0, h; }",
            "=f,l,r",
            loc,
            ip,
            side_effects=True,
        )
    )


@dsl_user_op
def _bit(lo, hi, r, *, loc=None, ip=None):
    """Bit `r` (0..63) of the mask `(lo, hi)` as 0 / 1."""
    return cutlass.Int32(
        _hn._asm(
            T.i32(),
            [cutlass.Int32(lo), cutlass.Int32(hi), cutlass.Int32(r)],
            "{ .reg .b64 m; .reg .b32 s; mov.b64 m, {$1, $2}; shr.b64 m, m, $3; cvt.u32.u64 s, m; "
            "and.b32 $0, s, 1; }",
            "=r,r,r,r",
            loc,
            ip,
        )
    )


@dsl_user_op
def _canon(w, *, loc=None, ip=None):
    """C2's `canonicalizeBf16Lanes`: each bf16 lane 0xFFFF of the word becomes 0x7FFF."""
    return cutlass.Int32(
        _hn._asm(
            T.i32(),
            [cutlass.Int32(w)],
            "{ .reg .b32 t, l, h; .reg .pred p, q; mov.b32 t, $1; and.b32 l, t, 0xFFFF; "
            "setp.eq.b32 p, l, 0xFFFF; shr.u32 h, t, 16; setp.eq.b32 q, h, 0xFFFF; "
            "@p and.b32 t, t, 0xFFFF0000; @p or.b32 t, t, 0x7FFF; "
            "@q and.b32 t, t, 0x0000FFFF; @q or.b32 t, t, 0x7FFF0000; mov.b32 $0, t; }",
            "=r,r",
            loc,
            ip,
        )
    )


@dsl_user_op
def _pending(pred, a, b, c, d, *, loc=None, ip=None):
    """1 where `pred` is set and a word of the vector is still the sentinel 0xFFFFFFFF."""
    return cutlass.Int32(
        _hn._asm(
            T.i32(),
            [cutlass.Int32(pred)] + [cutlass.Int32(v) for v in (a, b, c, d)],
            "{ .reg .pred p, s; setp.eq.b32 s, $2, -1; setp.eq.or.b32 s, $3, -1, s; "
            "setp.eq.or.b32 s, $4, -1, s; setp.eq.or.b32 s, $5, -1, s; setp.ne.and.b32 p, $1, 0, s; "
            "selp.b32 $0, 1, 0, p; }",
            "=r,r,r,r,r,r",
            loc,
            ip,
        )
    )


@dsl_user_op
def _sel_f(p, a, b, *, loc=None, ip=None):
    """`p ? a : b` (p an int)."""
    return cutlass.Float32(
        _hn._asm(
            T.f32(),
            [cutlass.Int32(p), cutlass.Float32(a), cutlass.Float32(b)],
            "{ .reg .pred q; setp.ne.b32 q, $1, 0; selp.f32 $0, $2, $3, q; }",
            "=f,r,f,f",
            loc,
            ip,
        )
    )


@dsl_user_op
def _sel_i(p, a, b, *, loc=None, ip=None):
    return cutlass.Int32(
        _hn._asm(
            T.i32(),
            [cutlass.Int32(p), cutlass.Int32(a), cutlass.Int32(b)],
            "{ .reg .pred q; setp.ne.b32 q, $1, 0; selp.b32 $0, $2, $3, q; }",
            "=r,r,r,r",
            loc,
            ip,
        )
    )


@dsl_user_op
def _flag(a, b, op: str, *, loc=None, ip=None):
    """`a <op> b` (signed) as 0 / 1."""
    return cutlass.Int32(
        _hn._asm(
            T.i32(),
            [cutlass.Int32(a), cutlass.Int32(b)],
            "{ .reg .pred q; setp." + op + ".s32 q, $1, $2; selp.b32 $0, 1, 0, q; }",
            "=r,r,r",
            loc,
            ip,
        )
    )


@dsl_user_op
def _stamp(dbg, idx, pred, *, loc=None, ip=None):
    """Test aid (`dbg` != 0): `%globaltimer` into `dbg[idx]` (int64) where `pred` is not 0."""
    _hn._asm(
        T.i32(),
        [cutlass.Int64(dbg), cutlass.Int64(idx), cutlass.Int32(pred)],
        "{ .reg .pred p; .reg .b64 t, a; setp.ne.b32 p, $3, 0; mov.u64 t, %globaltimer; "
        "mad.lo.s64 a, $2, 8, $1; @p st.global.b64 [a], t; mov.u32 $0, 0; }",
        "=r,l,l,r",
        loc,
        ip,
        side_effects=True,
    )


def _dbg_point(DBG: bool, dbg, cta, t, C: int, idx: int, sync: bool):
    """Test aid: CTA (cta, t)'s thread 0 stamps point `idx` (after a CTA barrier where `sync`)."""
    if DBG:
        if sync:
            cute.arch.sync_threads()
        tidx, _, _ = cute.arch.thread_idx()
        _stamp(
            dbg,
            (cutlass.Int64(t) * C + cutlass.Int64(cta)) * 8 + idx,
            _flag(tidx, cutlass.Int32(0), "eq"),
        )


@dsl_user_op
def _ballot_rank(pred, *, loc=None, ip=None):
    """(the warp's ballot of `pred`, this lane's count of set lanes below it) as two words."""
    ty = T.i32()
    res = _hn._asm(
        _hn.llvm.StructType.get_literal([ty] * 2),
        [cutlass.Int32(pred)],
        "{ .reg .pred p; .reg .b32 m, lt; setp.ne.b32 p, $2, 0; vote.sync.ballot.b32 m, p, 0xffffffff; "
        "mov.b32 lt, %lanemask_lt; and.b32 lt, lt, m; popc.b32 $1, lt; mov.b32 $0, m; }",
        "=r,=r,r",
        loc,
        ip,
        side_effects=True,
    )
    return [cutlass.Int32(_hn.llvm.extractvalue(ty, res, [i], loc=loc, ip=ip)) for i in range(2)]


@dsl_user_op
def _popc(x, *, loc=None, ip=None):
    return cutlass.Int32(_hn._asm(T.i32(), [cutlass.Int32(x)], "popc.b32 $0, $1;", "=r,r", loc, ip))


@dsl_user_op
@dsl_user_op
def _atom_add_acqrel_gpu(
    addr: cutlass.Int64, val: cutlass.Int32, *, loc=None, ip=None
) -> cutlass.Int32:
    return cutlass.Int32(
        llvm.inline_asm(
            T.i32(),
            [addr.ir_value(loc=loc, ip=ip), val.ir_value(loc=loc, ip=ip)],
            "atom.acq_rel.gpu.global.add.s32 $0, [$1], $2;",
            "=r,l,r",
            has_side_effects=True,
            is_align_stack=False,
            asm_dialect=llvm.AsmDialect.AD_ATT,
            loc=loc,
            ip=ip,
        )
    )


def _ld_epoch_set(addr, *, loc=None, ip=None):
    """The round's landing set: the epoch word at `addr` (volatile) & 1."""
    return cutlass.Int32(
        _hn._asm(
            T.i32(),
            [cutlass.Int64(addr)],
            "{ .reg .b32 e; ld.volatile.global.s32 e, [$1]; and.b32 $0, e, 1; }",
            "=r,l",
            loc,
            ip,
            side_effects=True,
        )
    )


@dsl_user_op
def _epoch_add(state, *, loc=None, ip=None):
    """C4's epoch advance: word 0 of the round state += 1."""
    _hn._asm(
        T.i32(),
        [cutlass.Int64(state)],
        "{ red.global.add.u32 [$1], 1; mov.u32 $0, 0; }",
        "=r,l",
        loc,
        ip,
        side_effects=True,
    )


@dsl_user_op
def _clock64(*, loc=None, ip=None):
    return cutlass.Int64(
        _hn._asm(T.i64(), [], "mov.u64 $0, %clock64;", "=l", loc, ip, side_effects=True)
    )


@dsl_user_op
def _trap(*, loc=None, ip=None):
    _hn._asm(T.i32(), [], "{ trap; mov.u32 $0, 0; }", "=r", loc, ip, side_effects=True)


def _any_pending(*rw):
    """1 where any of the (pred, 4 words) groups is still pending (traced inline)."""
    acc = cutlass.Int32(0)
    for j in range(len(rw) // 5):
        acc = acc | _pending(*rw[5 * j : 5 * j + 5])
    return acc


@cute.jit
def _poll_all(
    a0,
    a1,
    a2,
    a3,
    a4,
    a5,
    a6,
    a7,
    a8,
    a9,
    r0,
    r1,
    r2,
    r3,
    r4,
    r5,
    r6,
    r7,
    r8,
    r9,
    w00,
    w01,
    w02,
    w03,
    w10,
    w11,
    w12,
    w13,
    w20,
    w21,
    w22,
    w23,
    w30,
    w31,
    w32,
    w33,
    w40,
    w41,
    w42,
    w43,
    w50,
    w51,
    w52,
    w53,
    w60,
    w61,
    w62,
    w63,
    w70,
    w71,
    w72,
    w73,
    w80,
    w81,
    w82,
    w83,
    w90,
    w91,
    w92,
    w93,
    timeout_cycles: cutlass.Int64,
):
    """C3's poll of up to 10 landing vectors together (`a*` addresses, `r*` 1 where polled, `w*`
    their first probes): every spin reloads every vector still holding the sentinel, as the stock
    kernel's `pollUntilArrived` does, so late sources cost one round trip, not one each. Explicit
    scalars: the DSL carries named values through its `while`."""
    t0 = _clock64()
    spins = cutlass.Int32(0)
    while (
        _any_pending(
            r0,
            w00,
            w01,
            w02,
            w03,
            r1,
            w10,
            w11,
            w12,
            w13,
            r2,
            w20,
            w21,
            w22,
            w23,
            r3,
            w30,
            w31,
            w32,
            w33,
            r4,
            w40,
            w41,
            w42,
            w43,
            r5,
            w50,
            w51,
            w52,
            w53,
            r6,
            w60,
            w61,
            w62,
            w63,
            r7,
            w70,
            w71,
            w72,
            w73,
            r8,
            w80,
            w81,
            w82,
            w83,
            r9,
            w90,
            w91,
            w92,
            w93,
        )
        == 1
    ):
        p0 = _pending(r0, w00, w01, w02, w03)
        p1 = _pending(r1, w10, w11, w12, w13)
        p2 = _pending(r2, w20, w21, w22, w23)
        p3 = _pending(r3, w30, w31, w32, w33)
        p4 = _pending(r4, w40, w41, w42, w43)
        p5 = _pending(r5, w50, w51, w52, w53)
        p6 = _pending(r6, w60, w61, w62, w63)
        p7 = _pending(r7, w70, w71, w72, w73)
        p8 = _pending(r8, w80, w81, w82, w83)
        p9 = _pending(r9, w90, w91, w92, w93)
        n00, n01, n02, n03 = _ldv_v4(a0, p0)
        n10, n11, n12, n13 = _ldv_v4(a1, p1)
        n20, n21, n22, n23 = _ldv_v4(a2, p2)
        n30, n31, n32, n33 = _ldv_v4(a3, p3)
        n40, n41, n42, n43 = _ldv_v4(a4, p4)
        n50, n51, n52, n53 = _ldv_v4(a5, p5)
        n60, n61, n62, n63 = _ldv_v4(a6, p6)
        n70, n71, n72, n73 = _ldv_v4(a7, p7)
        n80, n81, n82, n83 = _ldv_v4(a8, p8)
        n90, n91, n92, n93 = _ldv_v4(a9, p9)
        w00 = _sel_i(p0, n00, w00)
        w01 = _sel_i(p0, n01, w01)
        w02 = _sel_i(p0, n02, w02)
        w03 = _sel_i(p0, n03, w03)
        w10 = _sel_i(p1, n10, w10)
        w11 = _sel_i(p1, n11, w11)
        w12 = _sel_i(p1, n12, w12)
        w13 = _sel_i(p1, n13, w13)
        w20 = _sel_i(p2, n20, w20)
        w21 = _sel_i(p2, n21, w21)
        w22 = _sel_i(p2, n22, w22)
        w23 = _sel_i(p2, n23, w23)
        w30 = _sel_i(p3, n30, w30)
        w31 = _sel_i(p3, n31, w31)
        w32 = _sel_i(p3, n32, w32)
        w33 = _sel_i(p3, n33, w33)
        w40 = _sel_i(p4, n40, w40)
        w41 = _sel_i(p4, n41, w41)
        w42 = _sel_i(p4, n42, w42)
        w43 = _sel_i(p4, n43, w43)
        w50 = _sel_i(p5, n50, w50)
        w51 = _sel_i(p5, n51, w51)
        w52 = _sel_i(p5, n52, w52)
        w53 = _sel_i(p5, n53, w53)
        w60 = _sel_i(p6, n60, w60)
        w61 = _sel_i(p6, n61, w61)
        w62 = _sel_i(p6, n62, w62)
        w63 = _sel_i(p6, n63, w63)
        w70 = _sel_i(p7, n70, w70)
        w71 = _sel_i(p7, n71, w71)
        w72 = _sel_i(p7, n72, w72)
        w73 = _sel_i(p7, n73, w73)
        w80 = _sel_i(p8, n80, w80)
        w81 = _sel_i(p8, n81, w81)
        w82 = _sel_i(p8, n82, w82)
        w83 = _sel_i(p8, n83, w83)
        w90 = _sel_i(p9, n90, w90)
        w91 = _sel_i(p9, n91, w91)
        w92 = _sel_i(p9, n92, w92)
        w93 = _sel_i(p9, n93, w93)
        spins = spins + 1
        if (spins & cutlass.Int32(1023)) == cutlass.Int32(0):
            if _clock64() - t0 > timeout_cycles:
                _trap()
    return (
        w00,
        w01,
        w02,
        w03,
        w10,
        w11,
        w12,
        w13,
        w20,
        w21,
        w22,
        w23,
        w30,
        w31,
        w32,
        w33,
        w40,
        w41,
        w42,
        w43,
        w50,
        w51,
        w52,
        w53,
        w60,
        w61,
        w62,
        w63,
        w70,
        w71,
        w72,
        w73,
        w80,
        w81,
        w82,
        w83,
        w90,
        w91,
        w92,
        w93,
    )


def _peer(cta, i, ME: int, W: int, C: int):
    """(rank, 1 where CTA `cta` has a peer row i) of a CTA's peer row i (peer ordinal
    `cta + 1 + C i`, rank `(ME + ordinal) % W`); `i` an int or an Int32. Traced inline."""
    j = cta + 1 + C * i
    v = ME + j
    return _sel_i(_flag(v, cutlass.Int32(W), "ge"), v - W, v), _flag(j, cutlass.Int32(W), "lt")


def _ld_lane(arr, lane, n: int):
    """`arr[lane]` (smem) for lane < n, else -1 (traced inline)."""
    ok = _flag(lane, cutlass.Int32(n), "lt")
    return _sel_i(ok, arr[lane * ok], cutlass.Int32(-1))


def _fin_picks(acc, xs, s_cw, base, j0: int, j1: int, cnt):
    """The finalize's chain over picks j0 .. j1 - 1 of a row (loaded vectors `xs`): `fma(w, x,
    acc)` where the pick exists (j < cnt), in order (traced inline)."""
    acc = list(acc)
    for j in range(j0, j1):
        p = _flag(cutlass.Int32(j), cnt, "lt")
        xv = _hn._vals(xs[j - j0])
        wj = s_cw[base + j]
        for e in range(_VEC):
            acc[e] = _sel_f(p, _hn._fma(wj, xv[e], acc[e]), acc[e])
    return acc


def _fin_more(acc, s_cs, s_cw, base, j0: int, j1: int, cnt, src_base, col, N: int):
    """`_fin_picks` over picks j0 .. j1 - 1, loading them (traced inline)."""
    xs = [
        _hn._ldg_v4(
            src_base + (cutlass.Int64(s_cs[base + j]) * N + col) * 2,
            _flag(cutlass.Int32(j), cnt, "lt"),
        )
        for j in range(j0, j1)
    ]
    return _fin_picks(acc, xs, s_cw, base, j0, j1, cnt)


def _tree_sum(vals, n, KMAX: int):
    """C3's sum of the slot-ordered source vectors `vals` (fp32 lanes; missing sources +0) over `n`
    sources: per group of 8, `s0 + s1` for n <= 2 else the pairwise tree; groups joined in order;
    rounded to bf16 (as fp32). Traced inline."""
    zero = cutlass.Float32(0.0)
    vals = vals + [[zero] * _VEC for _ in range(2 * _GROUP - len(vals))]
    out = []
    for e in range(_VEC):
        v = [vals[j][e] for j in range(2 * _GROUP)]
        small = _hn._add(v[0], v[1])
        tree0 = _hn._add(
            _hn._add(_hn._add(v[0], v[1]), _hn._add(v[2], v[3])),
            _hn._add(_hn._add(v[4], v[5]), _hn._add(v[6], v[7])),
        )
        g0 = _sel_f(_flag(n, cutlass.Int32(2), "le"), small, tree0)
        if KMAX > _GROUP:
            g1 = _hn._add(
                _hn._add(_hn._add(v[8], v[9]), _hn._add(v[10], v[11])),
                _hn._add(_hn._add(v[12], v[13]), _hn._add(v[14], v[15])),
            )
            g0 = _sel_f(_flag(n, cutlass.Int32(_GROUP), "gt"), _hn._add(g0, g1), g0)
        out.append(_hn._round_bf16(g0))
    return out


@cute.kernel
def _a2a_fold_kernel(
    mInj: cute.Tensor,
    mGate: cute.Tensor,
    ws_base: cutlass.Int64,
    ws_stride: cutlass.Int64,
    land_off: cutlass.Int64,
    mask_base: cutlass.Int64,
    tgt_base: cutlass.Int64,
    src_base: cutlass.Int64,
    e2p_base: cutlass.Int64,
    fw_base: cutlass.Int64,
    out_base: cutlass.Int64,
    hc_base: cutlass.Int64,
    w_base: cutlass.Int64,
    sh_base: cutlass.Int64,
    hco_base: cutlass.Int64,
    nrm_base: cutlass.Int64,
    slots: cutlass.Int32,
    local: cutlass.Int32,
    s_hc: cutlass.Int32,
    s_sh: cutlass.Int32,
    eps: cutlass.Float32,
    dbg: cutlass.Int64,
    rs_base: cutlass.Int64,
    ids_base: cutlass.Int64,
    ids_set: cutlass.Int64,
    timeout_cycles: cutlass.Int64,
    pf0_base: cutlass.Int64,
    pf0_bytes: cutlass.Int32,
    pf1_base: cutlass.Int64,
    pf1_bytes: cutlass.Int32,
    N: cutlass.Constexpr[int],
    ME: cutlass.Constexpr[int],
    W: cutlass.Constexpr[int],
    TOPK: cutlass.Constexpr[int],
    HC: cutlass.Constexpr[int],
    C: cutlass.Constexpr[int],
    FIN: cutlass.Constexpr[bool],
    INJECT: cutlass.Constexpr[bool],
    PDL: cutlass.Constexpr[bool],
    FAST: cutlass.Constexpr[int],
    DBG: cutlass.Constexpr[bool],
    PF_MODE: cutlass.Constexpr[int] = 0,
):
    """Grid `(C, T)`, `N / 8` threads; the module docstring."""
    if cutlass.const_expr(PDL):
        # Nothing is read before the predecessors (the runner) complete.
        cute.arch.griddepcontrol_wait()
    tidx, _, _ = cute.arch.thread_idx()
    cta, t, _ = cute.arch.block_idx()
    _dbg_point(DBG, dbg, cta, t, C, 0, False)
    SPP = HC // C
    KMAX = min(TOPK, W)
    one = cutlass.Int32(1)
    t64 = cutlass.Int64(t)
    T64 = cutlass.Int64(slots)
    col = cutlass.Int64(tidx * _VEC)
    rowb = cutlass.Int64(N * 2)
    me_ws = ws_base + cutlass.Int64(ME) * ws_stride
    # Rows this CTA forms: peer ordinal j = cta + 1 + C i (i < MP; rank (ME + j) % W), then this
    # rank's own row (i = MP), which the receive needs (every CTA with `inject`, else CTA 0).
    MP = (W - 1 + C - 1) // C
    NR = MP + 1
    s_lst = cutlass.Array(cutlass.Int32, 16, space=cutlass.AddressSpace.smem, alignment=16)
    s_m = cutlass.Array(cutlass.Int32, 4, space=cutlass.AddressSpace.smem, alignment=16)
    s_raw = cutlass.Array(cutlass.Int32, 16, space=cutlass.AddressSpace.smem, alignment=16)
    s_sl = cutlass.Array(cutlass.Int32, NR * TOPK, space=cutlass.AddressSpace.smem, alignment=16)
    s_sw = cutlass.Array(cutlass.Float32, NR * TOPK, space=cutlass.AddressSpace.smem, alignment=16)
    s_cn = cutlass.Array(cutlass.Int32, max(16, NR), space=cutlass.AddressSpace.smem, alignment=16)
    s_cs = cutlass.Array(cutlass.Int32, NR * TOPK, space=cutlass.AddressSpace.smem, alignment=16)
    s_cw = cutlass.Array(cutlass.Float32, NR * TOPK, space=cutlass.AddressSpace.smem, alignment=16)
    in_tok = _flag(t, local, "lt")
    need_own = in_tok * (one if cutlass.const_expr(INJECT) else _flag(cta, cutlass.Int32(0), "eq"))
    own_g = cutlass.Int64(ME) * T64 + t64

    # ---- C1 and the finalize's operands, every load in one round trip: the slot's receive-source
    # mask and target ranks, and with `fin` each row's top-k slots (expanded -> permuted) and weights.
    NS = NR * TOPK if cutlass.const_expr(FIN) else 0
    if cutlass.const_expr(FIN):
        if tidx < NS:
            i = tidx // TOPK
            k = tidx % TOPK
            src, ok = _peer(cta, i, ME, W, C)
            is_own = _flag(i, cutlass.Int32(MP), "eq")
            act = _sel_i(is_own, need_own, ok)
            # The own row is row (ME, t): the peer formula with rank ME.
            gg = cutlass.Int64(_sel_i(is_own, cutlass.Int32(ME), src)) * T64 + t64
            s_sl[tidx] = _ld_s32p(e2p_base + (gg * TOPK + k) * 4, act)
            s_sw[tidx] = _ld_bf16_f32p(fw_base + (gg * TOPK + k) * 2, act)
    if tidx >= NS and tidx < NS + TOPK:
        k = tidx - NS
        s_raw[k] = _ld_s32p(tgt_base + (t64 * TOPK + cutlass.Int64(k)) * 4, in_tok)
    if tidx == NS + TOPK:
        lo, hi = _ld_mask(mask_base + t64 * 8, one)
        s_m[0] = lo
        s_m[1] = hi
    if tidx == NS + TOPK + 1:
        # C1's read of the round's landing set (the epoch advances only once every CTA counted).
        s_m[3] = _ld_epoch_set(rs_base)
    cute.arch.sync_threads()
    _dbg_point(DBG, dbg, cta, t, C, 1, False)
    # ---- compaction (smem): the slot's target ranks in top-k slot order (C1's list) and with
    # `fin` each row's picks in this rank's window, in slot order (the finalize's order).
    # One warp a list: lane k keeps entry k where it is valid, at its rank among the valid lanes.
    num_warps: cutlass.Constexpr = (N // _VEC) // 32
    warp_i = tidx // 32
    lane = tidx % 32
    for base in cutlass.range_constexpr(0, NR + 1, num_warps):
        li = base + warp_i
        if li == NR:
            r = _ld_lane(s_raw, lane, TOPK)
            keep = _flag(r, cutlass.Int32(0), "ge")
            m, pos = _ballot_rank(keep)
            if keep == 1:
                s_lst[pos] = r
            if lane == 0:
                s_m[2] = _popc(m)
        if cutlass.const_expr(FIN):
            if li < NR:
                ok_l = _flag(lane, cutlass.Int32(TOPK), "lt")
                idx = li * TOPK + lane * ok_l
                sl = _sel_i(ok_l, s_sl[idx], cutlass.Int32(-1))
                wv = s_sw[idx]
                m, pos = _ballot_rank(_flag(sl, cutlass.Int32(0), "ge"))
                if sl >= 0:
                    s_cs[li * TOPK + pos] = sl
                    s_cw[li * TOPK + pos] = wv
                if lane == 0:
                    s_cn[li] = _popc(m)
    cute.arch.sync_threads()
    _dbg_point(DBG, dbg, cta, t, C, 2, False)
    mlo = s_m[0]
    mhi = s_m[1]

    # ---- C2 (+ the own row): every row's loads in flight together, then the pushes.
    land_me = land_off + (cutlass.Int64(ME) * T64 + t64) * rowb + col * 2
    peers = [_peer(cta, i, ME, W, C) for i in range(MP)]
    acts = [ok for _, ok in peers] + [need_own]
    gs_ = [cutlass.Int64(src) * T64 + t64 for src, _ in peers] + [own_g]
    words = []
    if cutlass.const_expr(FIN):
        # `_rs._finalized`'s statements over each row's compacted picks: fp32 from +0, `fma(w, x,
        # acc)` over the picks in slot order, one rounding. FAST picks of every row in flight.
        cnts = [s_cn[i] * acts[i] for i in range(NR)]
        xs = [
            [
                _hn._ldg_v4(
                    src_base + (cutlass.Int64(s_cs[i * TOPK + j]) * N + col) * 2,
                    _flag(cutlass.Int32(j), cnts[i], "lt"),
                )
                for j in range(FAST)
            ]
            for i in range(NR)
        ]
        for i in cutlass.range_constexpr(NR):
            a0, a1, a2, a3, a4, a5, a6, a7 = _fin_picks(
                [cutlass.Float32(0.0)] * _VEC, xs[i], s_cw, i * TOPK, 0, FAST, cnts[i]
            )
            if cnts[i] > FAST:
                # A row with more picks in this window than FAST (rare): the rest, in order.
                a0, a1, a2, a3, a4, a5, a6, a7 = _fin_more(
                    [a0, a1, a2, a3, a4, a5, a6, a7],
                    s_cs,
                    s_cw,
                    i * TOPK,
                    FAST,
                    TOPK,
                    cnts[i],
                    src_base,
                    col,
                    N,
                )
            r = [_hn._round_bf16(x) for x in (a0, a1, a2, a3, a4, a5, a6, a7)]
            words.append([_hn._bf16x2(r[2 * q], r[2 * q + 1]) for q in range(4)])
    else:
        words = [_hn._ldg_v4(src_base + (gs_[i] * N + col) * 2, acts[i]) for i in range(NR)]
    for i in cutlass.range_constexpr(MP):
        src, ok = peers[i]
        _stv_v4(
            ws_base + cutlass.Int64(src) * ws_stride + land_me,
            ok * _bit(mlo, mhi, src),
            *[_canon(x) for x in words[i]],
        )
    _dbg_point(DBG, dbg, cta, t, C, 3, True)
    cute.arch.griddepcontrol_launch_dependents()

    # ---- the site's operands (inject), issued before the poll.
    if cutlass.const_expr(INJECT):
        row64 = t64
        xw = []
        ww = []
        gs = []
        for j in cutlass.range_constexpr(SPP):
            stream = cta * SPP + j
            xw.append(_hn._ldg_v4(hc_base + (row64 * s_hc + stream * N) * 2 + col * 2, in_tok))
            ww.append(_hn._ldg_v4(w_base + cutlass.Int64(stream * N) * 2 + col * 2, one))
            gs.append(mInj[t, stream].to(cutlass.Float32))
        shw = _hn._ldg_v4(sh_base + (row64 * s_sh) * 2 + col * 2, in_tok)
        gate_v = mGate[t].to(cutlass.Float32)

    if cutlass.const_expr(PF_MODE != 0):
        _issue_xlayer_pf(
            pf0_base,
            pf0_bytes,
            pf1_base,
            pf1_bytes,
            t * cutlass.Int32(C) + cta,
            slots * cutlass.Int32(C),
            tidx,
            N // _VEC,
            PF_MODE,
        )
    # ---- C3: poll this rank's landing rows of the slot's target ranks, in slot order.
    recv = need_own
    n = s_m[2] * recv
    own = [_canon(x) for x in words[MP]]
    addrs = []
    rems = []
    owns = []
    probes = []
    for j in cutlass.range_constexpr(KMAX):
        r = s_lst[j]
        valid = _flag(cutlass.Int32(j), n, "lt")
        is_me = valid * _flag(r, cutlass.Int32(ME), "eq")
        rem = valid - is_me
        a = me_ws + land_off + (cutlass.Int64(r) * T64 + t64) * rowb + col * 2
        addrs.append(a)
        rems.append(rem)
        owns.append(is_me)
        probes.append(_ldv_v4(a, rem))
    z64 = cutlass.Int64(0)
    z32 = cutlass.Int32(0)
    pad = 10 - KMAX
    flat = _poll_all(
        *(addrs + [z64] * pad),
        *(rems + [z32] * pad),
        *[x for pr in probes for x in pr],
        *([z32] * (4 * pad)),
        timeout_cycles,
    )
    vals = []
    for j in cutlass.range_constexpr(KMAX):
        got = flat[4 * j : 4 * j + 4]
        vals.append(_hn._vals([_sel_i(owns[j], own[q], x) for q, x in enumerate(got)]))
    routed = _tree_sum(vals, n, KMAX)
    _dbg_point(DBG, dbg, cta, t, C, 4, True)

    # ---- re-arm the polled rows (CTA 0, once every CTA of the slot has polled them).
    if cutlass.const_expr(C > 1 and INJECT):
        cute.arch.cluster_arrive()
        cute.arch.cluster_wait()
    neg = cutlass.Int32(-1)
    if cta == 0:
        for j in cutlass.range_constexpr(KMAX):
            _stv_v4(addrs[j], rems[j], neg, neg, neg, neg)
        if cutlass.const_expr(not INJECT):
            _hn._stg_v4(
                out_base + (t64 * N + col) * 2,
                in_tok,
                *[_hn._bf16x2(routed[2 * i], routed[2 * i + 1]) for i in range(4)],
            )

    if cutlass.const_expr(INJECT):
        # ---- `dep_lamport_rs_inject`'s tail: the combine, the injection, the norm.
        n_b = N // _VEC - _SPLIT_T
        pb = cutlass.Array(
            cutlass.Float32, 2 * SPP * n_b, space=cutlass.AddressSpace.smem, alignment=16
        )
        red = cutlass.Array(
            cutlass.Float32, SPP * _RED_W, space=cutlass.AddressSpace.smem, alignment=16
        )
        width = HC * N
        sg = _hn._sigmoid(gate_v)
        sh = _hn._vals(shw)
        bv = [_hn._round_bf16(_hn._fma(sg, sh[e], routed[e])) for e in range(_VEC)]
        ras = []
        p0s = []
        p1s = []
        for j in cutlass.range_constexpr(SPP):
            stream = cta * SPP + j
            xv = _hn._vals(xw[j])
            ra = [_hn._round_bf16(_hn._fma(gs[j], bv[e], xv[e])) for e in range(_VEC)]
            _hn._stg_v4(
                hco_base + (row64 * width + stream * N) * 2 + col * 2,
                in_tok,
                *[_hn._bf16x2(ra[2 * i], ra[2 * i + 1]) for i in range(4)],
            )
            ras.append(ra)
            p0 = _hn._add(
                _hn._fma(ra[0], ra[0], _hn._mul(ra[2], ra[2])),
                _hn._fma(ra[4], ra[4], _hn._mul(ra[6], ra[6])),
            )
            p1 = _hn._add(
                _hn._fma(ra[1], ra[1], _hn._mul(ra[3], ra[3])),
                _hn._fma(ra[5], ra[5], _hn._mul(ra[7], ra[7])),
            )
            p0s.append(p0)
            p1s.append(p1)
            if tidx >= _SPLIT_T:
                pb[(2 * j) * n_b + (tidx - _SPLIT_T)] = p0
                pb[(2 * j + 1) * n_b + (tidx - _SPLIT_T)] = p1
        cute.arch.sync_threads()
        warp = tidx // 32
        for j in cutlass.range_constexpr(SPP):
            q0 = cutlass.Float32(0.0)
            q1 = cutlass.Float32(0.0)
            if tidx < n_b:
                q0 = pb[(2 * j) * n_b + tidx]
                q1 = pb[(2 * j + 1) * n_b + tidx]
            v = _hn._add(_hn._add(p0s[j], q0), _hn._add(p1s[j], q1))
            for off in cutlass.range_constexpr(5):
                v = _hn._add(v, cute.arch.shuffle_sync_bfly(v, offset=16 >> off))
            if tidx % 32 == 0:
                red[j * _RED_W + warp] = v
        cute.arch.sync_threads()
        for j in cutlass.range_constexpr(SPP):
            stream = cta * SPP + j
            v = red[j * _RED_W + tidx % (_SPLIT_T // 32)]
            for off in cutlass.range_constexpr(3):
                v = _hn._add(v, cute.arch.shuffle_sync_bfly(v, offset=4 >> off))
            rstd = _hn._rstd(v, eps, _rs._hidden_hex(N))
            wv = _hn._vals(ww[j])
            ra = ras[j]
            ya = [
                _hn._mul(_hn._mul(rstd, ra[e]), _hn._add(wv[e], cutlass.Float32(1.0)))
                for e in range(_VEC)
            ]
            _hn._stg_v4(
                nrm_base + (row64 * width + stream * N) * 2 + col * 2,
                in_tok,
                *[_hn._bf16x2(ya[2 * i], ya[2 * i + 1]) for i in range(4)],
            )

    # ---- C4's re-arm: CTA 0 of the slot re-arms the slot's expert-id rows of the round's landing
    # set (row (src, t) = t * W + src, every source but this rank, whose rows go to the receive
    # buffers). The epoch advance is `_epoch_kernel`'s, behind this grid (`A2aFold.run`).
    IDSV = (TOPK + 3) // 4
    c4_src = tidx // IDSV
    c4_vec = tidx % IDSV
    c4_ok = (
        _flag(cta, cutlass.Int32(0), "eq")
        * _flag(tidx, cutlass.Int32(W * IDSV), "lt")
        * _flag(c4_src, cutlass.Int32(ME), "ne")
    )
    ids_word = cutlass.Int32(-2004318072)  # 0x88888888
    _stv_v4(
        ids_base
        + cutlass.Int64(s_m[3]) * ids_set
        + (t64 * W + cutlass.Int64(c4_src)) * (16 * IDSV)
        + cutlass.Int64(c4_vec) * 16,
        c4_ok,
        ids_word,
        ids_word,
        ids_word,
        ids_word,
    )
    _dbg_point(DBG, dbg, cta, t, C, 5, True)


@cute.kernel
def _epoch_kernel(rs_base: cutlass.Int64):
    """One thread: the round's epoch advance, after the fold grid completed (every CTA 0 read the
    epoch at its start) and before the next dispatch reads it (`A2aFold.join`)."""
    tidx, _, _ = cute.arch.thread_idx()
    if tidx == 0:
        _epoch_add(rs_base)


@cute.jit
def _epoch(rs_base: cutlass.Int64, stream: cuda.CUstream) -> None:
    _epoch_kernel(rs_base).launch(grid=(1, 1, 1), block=(32, 1, 1), stream=stream)


@cute.jit
def _a2a_fold(
    inj_ptr: cute.Pointer,
    gate_ptr: cute.Pointer,
    ws_base: cutlass.Int64,
    ws_stride: cutlass.Int64,
    land_off: cutlass.Int64,
    mask_base: cutlass.Int64,
    tgt_base: cutlass.Int64,
    src_base: cutlass.Int64,
    e2p_base: cutlass.Int64,
    fw_base: cutlass.Int64,
    out_base: cutlass.Int64,
    hc_base: cutlass.Int64,
    w_base: cutlass.Int64,
    sh_base: cutlass.Int64,
    hco_base: cutlass.Int64,
    nrm_base: cutlass.Int64,
    slots: cutlass.Int32,
    local: cutlass.Int32,
    s_inj: cutlass.Int32,
    s_gate: cutlass.Int32,
    s_hc: cutlass.Int32,
    s_sh: cutlass.Int32,
    eps: cutlass.Float32,
    dbg: cutlass.Int64,
    rs_base: cutlass.Int64,
    ids_base: cutlass.Int64,
    ids_set: cutlass.Int64,
    timeout_cycles: cutlass.Int64,
    pf0_base: cutlass.Int64,
    pf0_bytes: cutlass.Int32,
    pf1_base: cutlass.Int64,
    pf1_bytes: cutlass.Int32,
    stream: cuda.CUstream,
    N: cutlass.Constexpr[int],
    ME: cutlass.Constexpr[int],
    W: cutlass.Constexpr[int],
    TOPK: cutlass.Constexpr[int],
    HC: cutlass.Constexpr[int],
    C: cutlass.Constexpr[int],
    FIN: cutlass.Constexpr[bool],
    INJECT: cutlass.Constexpr[bool],
    PDL: cutlass.Constexpr[bool],
    FAST: cutlass.Constexpr[int],
    DBG: cutlass.Constexpr[bool],
    PF_MODE: cutlass.Constexpr[int] = 0,
) -> None:
    inj = cute.make_tensor(inj_ptr, cute.make_layout((slots, HC), stride=(s_inj, 1)))
    gate = cute.make_tensor(gate_ptr, cute.make_layout((slots,), stride=(s_gate,)))
    kernel = _a2a_fold_kernel(
        inj,
        gate,
        ws_base,
        ws_stride,
        land_off,
        mask_base,
        tgt_base,
        src_base,
        e2p_base,
        fw_base,
        out_base,
        hc_base,
        w_base,
        sh_base,
        hco_base,
        nrm_base,
        slots,
        local,
        s_hc,
        s_sh,
        eps,
        dbg,
        rs_base,
        ids_base,
        ids_set,
        timeout_cycles,
        pf0_base,
        pf0_bytes,
        pf1_base,
        pf1_bytes,
        N,
        ME,
        W,
        TOPK,
        HC,
        C,
        FIN,
        INJECT,
        PDL,
        FAST,
        DBG,
        PF_MODE,
    )
    if cutlass.const_expr(C > 1):
        kernel.launch(
            grid=(C, slots, 1),
            block=(N // _VEC, 1, 1),
            cluster=(C, 1, 1),
            stream=stream,
            use_pdl=PDL,
            min_blocks_per_mp=CTAS_PER_SM,
        )
    else:
        kernel.launch(
            grid=(C, slots, 1),
            block=(N // _VEC, 1, 1),
            stream=stream,
            use_pdl=PDL,
            min_blocks_per_mp=CTAS_PER_SM,
        )


@cute.kernel
def _a2a_fold_strided_kernel(
    mInj: cute.Tensor,
    mGate: cute.Tensor,
    ws_base: cutlass.Int64,
    ws_stride: cutlass.Int64,
    land_off: cutlass.Int64,
    mask_base: cutlass.Int64,
    tgt_base: cutlass.Int64,
    src_base: cutlass.Int64,
    e2p_base: cutlass.Int64,
    fw_base: cutlass.Int64,
    out_base: cutlass.Int64,
    hc_base: cutlass.Int64,
    w_base: cutlass.Int64,
    sh_base: cutlass.Int64,
    hco_base: cutlass.Int64,
    nrm_base: cutlass.Int64,
    slots: cutlass.Int32,
    local: cutlass.Int32,
    s_hc: cutlass.Int32,
    s_sh: cutlass.Int32,
    eps: cutlass.Float32,
    dbg: cutlass.Int64,
    rs_base: cutlass.Int64,
    ids_base: cutlass.Int64,
    ids_set: cutlass.Int64,
    timeout_cycles: cutlass.Int64,
    pf0_base: cutlass.Int64,
    pf0_bytes: cutlass.Int32,
    pf1_base: cutlass.Int64,
    pf1_bytes: cutlass.Int32,
    N: cutlass.Constexpr[int],
    ME: cutlass.Constexpr[int],
    W: cutlass.Constexpr[int],
    TOPK: cutlass.Constexpr[int],
    HC: cutlass.Constexpr[int],
    SPC: cutlass.Constexpr[int],
    FIN: cutlass.Constexpr[bool],
    INJECT: cutlass.Constexpr[bool],
    PDL: cutlass.Constexpr[bool],
    FAST: cutlass.Constexpr[int],
    DBG: cutlass.Constexpr[bool],
    PF_MODE: cutlass.Constexpr[int] = 0,
):
    """2-phase strided combine fold for slots > CTAS_PER_SM * sm_count (C = 1, grid = (1, ceil(slots/SPC), 1)).
    Phase 1 pushes all SPC slots for this CTA before Phase 2 polls any slot, guaranteeing deadlock-freedom."""
    if cutlass.const_expr(PDL):
        cute.arch.griddepcontrol_wait()
    tidx, _, _ = cute.arch.thread_idx()
    _, bid_y, _ = cute.arch.block_idx()
    _, grid_y, _ = cute.arch.grid_dim()
    cta = cutlass.Int32(0)
    SPP = HC
    KMAX = min(TOPK, W)
    one = cutlass.Int32(1)
    T64 = cutlass.Int64(slots)
    col = cutlass.Int64(tidx * _VEC)
    rowb = cutlass.Int64(N * 2)
    me_ws = ws_base + cutlass.Int64(ME) * ws_stride
    MP = W - 1
    NR = MP + 1
    s_lst = cutlass.Array(cutlass.Int32, 16, space=cutlass.AddressSpace.smem, alignment=16)
    s_m = cutlass.Array(cutlass.Int32, 4, space=cutlass.AddressSpace.smem, alignment=16)
    s_raw = cutlass.Array(cutlass.Int32, 16, space=cutlass.AddressSpace.smem, alignment=16)
    s_sl = cutlass.Array(cutlass.Int32, NR * TOPK, space=cutlass.AddressSpace.smem, alignment=16)
    s_sw = cutlass.Array(cutlass.Float32, NR * TOPK, space=cutlass.AddressSpace.smem, alignment=16)
    s_cn = cutlass.Array(cutlass.Int32, max(16, MP), space=cutlass.AddressSpace.smem, alignment=16)
    s_cs = cutlass.Array(cutlass.Int32, NR * TOPK, space=cutlass.AddressSpace.smem, alignment=16)
    s_cw = cutlass.Array(cutlass.Float32, NR * TOPK, space=cutlass.AddressSpace.smem, alignment=16)
    if cutlass.const_expr(INJECT):
        n_b = N // _VEC - _SPLIT_T
        pb = cutlass.Array(
            cutlass.Float32, 2 * SPP * n_b, space=cutlass.AddressSpace.smem, alignment=16
        )
        red = cutlass.Array(
            cutlass.Float32, SPP * _RED_W, space=cutlass.AddressSpace.smem, alignment=16
        )

    if tidx == 0:
        s_m[3] = _ld_epoch_set(rs_base)
    cute.arch.sync_threads()
    epoch_set = s_m[3]

    # ---- PHASE 1 (v9b 4-PEER BATCHED STREAMING): 4x MLP, <=48 regs/thread -> ZERO spill! ----
    NS_P = MP * TOPK if cutlass.const_expr(FIN) else 0
    warp_i = tidx // 32
    lane = tidx % 32
    for step in cutlass.range_constexpr(SPC):
        t = bid_y + cutlass.Int32(step) * grid_y
        t64 = cutlass.Int64(t)
        act_t = _flag(t, slots, "lt")
        if cutlass.const_expr(FIN):
            if tidx < NS_P:
                i = tidx // TOPK
                k = tidx % TOPK
                src, ok = _peer(cta, i, ME, W, 1)
                act = act_t * ok
                gg = cutlass.Int64(src) * T64 + t64
                s_sl[tidx] = _ld_s32p(e2p_base + (gg * TOPK + k) * 4, act)
                s_sw[tidx] = _ld_bf16_f32p(fw_base + (gg * TOPK + k) * 2, act)
        if tidx == 0:
            lo, hi = _ld_mask(mask_base + t64 * 8, act_t)
            s_m[0] = lo
            s_m[1] = hi
        cute.arch.sync_threads()
        if cutlass.const_expr(FIN):
            nwarps = N // _VEC // 32
            for base_w in cutlass.range_constexpr(0, MP, nwarps):
                ri = base_w + warp_i
                if ri < MP:
                    ok_l = _flag(lane, cutlass.Int32(TOPK), "lt")
                    idx = ri * TOPK + lane * ok_l
                    sl = _sel_i(ok_l, s_sl[idx], cutlass.Int32(-1))
                    wv = s_sw[idx]
                    m, pos = _ballot_rank(_flag(sl, cutlass.Int32(0), "ge"))
                    if sl >= 0:
                        s_cs[ri * TOPK + pos] = sl
                        s_cw[ri * TOPK + pos] = wv
                    if lane == 0:
                        s_cn[ri] = _popc(m)
            cute.arch.sync_threads()
        mlo = s_m[0]
        mhi = s_m[1]
        land_me = land_off + (cutlass.Int64(ME) * T64 + t64) * rowb + col * 2
        # Process peers in batches of 4: overlaps 4 independent DRAM loads while keeping peak regs <= 48!
        BATCH: cutlass.Constexpr = 4
        for b0 in cutlass.range_constexpr(0, MP, BATCH):
            b1: cutlass.Constexpr = min(b0 + BATCH, MP)
            # Issue first-pick loads for all peers in [b0, b1) concurrently!
            b_src = []
            b_ok = []
            b_cnt = []
            b_x0 = []
            for i in cutlass.range_constexpr(b0, b1):
                src, ok = _peer(cta, i, ME, W, 1)
                so = act_t * ok * _bit(mlo, mhi, src)
                b_src.append(src)
                b_ok.append(so)
                if cutlass.const_expr(FIN):
                    ci = s_cn[i] * so
                    b_cnt.append(ci)
                    b_x0.append(
                        _hn._ldg_v4(
                            src_base + (cutlass.Int64(s_cs[i * TOPK]) * N + col) * 2,
                            _flag(cutlass.Int32(0), ci, "lt"),
                        )
                    )
                else:
                    gg_i = cutlass.Int64(src) * T64 + t64
                    b_x0.append(_hn._ldg_v4(src_base + (gg_i * N + col) * 2, so))
            for bi in cutlass.range_constexpr(b1 - b0):
                i: cutlass.Constexpr = b0 + bi
                src = b_src[bi]
                so = b_ok[bi]
                if cutlass.const_expr(FIN):
                    ci = b_cnt[bi]
                    a0, a1, a2, a3, a4, a5, a6, a7 = _fin_picks(
                        [cutlass.Float32(0.0)] * _VEC, [b_x0[bi]], s_cw, i * TOPK, 0, 1, ci
                    )
                    if ci > 1:
                        a0, a1, a2, a3, a4, a5, a6, a7 = _fin_more(
                            [a0, a1, a2, a3, a4, a5, a6, a7],
                            s_cs,
                            s_cw,
                            i * TOPK,
                            1,
                            TOPK,
                            ci,
                            src_base,
                            col,
                            N,
                        )
                    _stv_v4(
                        ws_base + cutlass.Int64(src) * ws_stride + land_me,
                        so,
                        _canon(_hn._bf16x2(a0, a1)),
                        _canon(_hn._bf16x2(a2, a3)),
                        _canon(_hn._bf16x2(a4, a5)),
                        _canon(_hn._bf16x2(a6, a7)),
                    )
                else:
                    v = b_x0[bi]
                    _stv_v4(
                        ws_base + cutlass.Int64(src) * ws_stride + land_me,
                        so,
                        _canon(v[0]),
                        _canon(v[1]),
                        _canon(v[2]),
                        _canon(v[3]),
                    )
        cute.arch.sync_threads()

    cute.arch.griddepcontrol_launch_dependents()

    # ---- PHASE 2: C3 poll + sum + inject + C4 re-arm for ALL SPC slots ----
    neg = cutlass.Int32(-1)
    IDSV = (TOPK + 3) // 4
    c4_src = tidx // IDSV
    c4_vec = tidx % IDSV
    c4_base_ok = _flag(tidx, cutlass.Int32(W * IDSV), "lt") * _flag(c4_src, cutlass.Int32(ME), "ne")
    ids_word = cutlass.Int32(-2004318072)  # 0x88888888
    for step in cutlass.range_constexpr(SPC):
        t = bid_y + cutlass.Int32(step) * grid_y
        t64 = cutlass.Int64(t)
        act_t = _flag(t, slots, "lt")
        in_tok = _flag(t, local, "lt")
        if tidx < TOPK:
            s_raw[tidx] = _ld_s32p(tgt_base + (t64 * TOPK + cutlass.Int64(tidx)) * 4, in_tok)
        cute.arch.sync_threads()
        if warp_i == 0:
            r = _ld_lane(s_raw, lane, TOPK)
            keep = _flag(r, cutlass.Int32(0), "ge")
            m, pos = _ballot_rank(keep)
            if keep == 1:
                s_lst[pos] = r
            if lane == 0:
                s_m[2] = _popc(m)
        cute.arch.sync_threads()
        if cutlass.const_expr(INJECT):
            row64 = t64
            xw = []
            ww = []
            gs = []
            for j in cutlass.range_constexpr(SPP):
                xw.append(_hn._ldg_v4(hc_base + (row64 * s_hc + j * N) * 2 + col * 2, in_tok))
                ww.append(_hn._ldg_v4(w_base + cutlass.Int64(j * N) * 2 + col * 2, one))
                gs.append(mInj[t, j].to(cutlass.Float32) if in_tok == 1 else cutlass.Float32(0.0))
            shw = _hn._ldg_v4(sh_base + (row64 * s_sh) * 2 + col * 2, in_tok)
            gate_v = mGate[t].to(cutlass.Float32) if in_tok == 1 else cutlass.Float32(0.0)
        n = s_m[2] * in_tok
        own_g2 = cutlass.Int64(ME) * T64 + t64
        if cutlass.const_expr(FIN):
            if tidx < TOPK:
                s_sl[tidx] = _ld_s32p(e2p_base + (own_g2 * TOPK + tidx) * 4, in_tok)
                s_sw[tidx] = _ld_bf16_f32p(fw_base + (own_g2 * TOPK + tidx) * 2, in_tok)
            cute.arch.sync_threads()
            if warp_i == 0:
                ok_l = _flag(lane, cutlass.Int32(TOPK), "lt")
                sl = _sel_i(ok_l, s_sl[lane * ok_l], cutlass.Int32(-1))
                wv = s_sw[lane * ok_l]
                m_o, pos_o = _ballot_rank(_flag(sl, cutlass.Int32(0), "ge"))
                if sl >= 0:
                    s_cs[pos_o] = sl
                    s_cw[pos_o] = wv
                if lane == 0:
                    s_cn[0] = _popc(m_o)
            cute.arch.sync_threads()
            cnt_o = s_cn[0] * in_tok
            o0 = cutlass.Float32(0.0)
            o1 = cutlass.Float32(0.0)
            o2 = cutlass.Float32(0.0)
            o3 = cutlass.Float32(0.0)
            o4 = cutlass.Float32(0.0)
            o5 = cutlass.Float32(0.0)
            o6 = cutlass.Float32(0.0)
            o7 = cutlass.Float32(0.0)
            if cnt_o > 0:
                o0, o1, o2, o3, o4, o5, o6, o7 = _fin_more(
                    [o0, o1, o2, o3, o4, o5, o6, o7],
                    s_cs,
                    s_cw,
                    0,
                    0,
                    TOPK,
                    cnt_o,
                    src_base,
                    col,
                    N,
                )
            own = [
                _canon(_hn._bf16x2(o0, o1)),
                _canon(_hn._bf16x2(o2, o3)),
                _canon(_hn._bf16x2(o4, o5)),
                _canon(_hn._bf16x2(o6, o7)),
            ]
        else:
            ov = _hn._ldg_v4(src_base + (own_g2 * N + col) * 2, in_tok)
            own = [_canon(ov[0]), _canon(ov[1]), _canon(ov[2]), _canon(ov[3])]
        addrs = []
        rems = []
        owns = []
        probes = []
        for j in cutlass.range_constexpr(KMAX):
            r = s_lst[j]
            valid = _flag(cutlass.Int32(j), n, "lt")
            is_me = valid * _flag(r, cutlass.Int32(ME), "eq")
            rem = valid - is_me
            a = me_ws + land_off + (cutlass.Int64(r) * T64 + t64) * rowb + col * 2
            addrs.append(a)
            rems.append(rem)
            owns.append(is_me)
            probes.append(_ldv_v4(a, rem))
        z64 = cutlass.Int64(0)
        z32 = cutlass.Int32(0)
        pad = 10 - KMAX
        flat = _poll_all(
            *(addrs + [z64] * pad),
            *(rems + [z32] * pad),
            *[x for pr in probes for x in pr],
            *([z32] * (4 * pad)),
            timeout_cycles,
        )
        vals = []
        for j in cutlass.range_constexpr(KMAX):
            got = flat[4 * j : 4 * j + 4]
            vals.append(_hn._vals([_sel_i(owns[j], own[q], x) for q, x in enumerate(got)]))
        routed = _tree_sum(vals, n, KMAX)
        for j in cutlass.range_constexpr(KMAX):
            _stv_v4(addrs[j], rems[j], neg, neg, neg, neg)
        if cutlass.const_expr(not INJECT):
            _hn._stg_v4(
                out_base + (t64 * N + col) * 2,
                in_tok,
                *[_hn._bf16x2(routed[2 * i], routed[2 * i + 1]) for i in range(4)],
            )
        else:
            width = HC * N
            sg = _hn._sigmoid(gate_v)
            sh = _hn._vals(shw)
            bv = [_hn._round_bf16(_hn._fma(sg, sh[e], routed[e])) for e in range(_VEC)]
            ras = []
            p0s = []
            p1s = []
            for j in cutlass.range_constexpr(SPP):
                xv = _hn._vals(xw[j])
                ra = [_hn._round_bf16(_hn._fma(gs[j], bv[e], xv[e])) for e in range(_VEC)]
                _hn._stg_v4(
                    hco_base + (row64 * width + j * N) * 2 + col * 2,
                    in_tok,
                    *[_hn._bf16x2(ra[2 * i], ra[2 * i + 1]) for i in range(4)],
                )
                ras.append(ra)
                p0 = _hn._add(
                    _hn._fma(ra[0], ra[0], _hn._mul(ra[2], ra[2])),
                    _hn._fma(ra[4], ra[4], _hn._mul(ra[6], ra[6])),
                )
                p1 = _hn._add(
                    _hn._fma(ra[1], ra[1], _hn._mul(ra[3], ra[3])),
                    _hn._fma(ra[5], ra[5], _hn._mul(ra[7], ra[7])),
                )
                p0s.append(p0)
                p1s.append(p1)
                if tidx >= _SPLIT_T:
                    pb[(2 * j) * n_b + (tidx - _SPLIT_T)] = p0
                    pb[(2 * j + 1) * n_b + (tidx - _SPLIT_T)] = p1
            cute.arch.sync_threads()
            warp = tidx // 32
            for j in cutlass.range_constexpr(SPP):
                q0 = cutlass.Float32(0.0)
                q1 = cutlass.Float32(0.0)
                if tidx < n_b:
                    q0 = pb[(2 * j) * n_b + tidx]
                    q1 = pb[(2 * j + 1) * n_b + tidx]
                v = _hn._add(_hn._add(p0s[j], q0), _hn._add(p1s[j], q1))
                for off in cutlass.range_constexpr(5):
                    v = _hn._add(v, cute.arch.shuffle_sync_bfly(v, offset=16 >> off))
                if tidx % 32 == 0:
                    red[j * _RED_W + warp] = v
            cute.arch.sync_threads()
            for j in cutlass.range_constexpr(SPP):
                v = red[j * _RED_W + tidx % (_SPLIT_T // 32)]
                for off in cutlass.range_constexpr(3):
                    v = _hn._add(v, cute.arch.shuffle_sync_bfly(v, offset=4 >> off))
                rstd = _hn._rstd(v, eps, _rs._hidden_hex(N))
                wv = _hn._vals(ww[j])
                ra = ras[j]
                ya = [
                    _hn._mul(_hn._mul(rstd, ra[e]), _hn._add(wv[e], cutlass.Float32(1.0)))
                    for e in range(_VEC)
                ]
                _hn._stg_v4(
                    nrm_base + (row64 * width + j * N) * 2 + col * 2,
                    in_tok,
                    *[_hn._bf16x2(ya[2 * i], ya[2 * i + 1]) for i in range(4)],
                )
        _stv_v4(
            ids_base
            + cutlass.Int64(epoch_set) * ids_set
            + (t64 * W + cutlass.Int64(c4_src)) * (16 * IDSV)
            + cutlass.Int64(c4_vec) * 16,
            act_t * c4_base_ok,
            ids_word,
            ids_word,
            ids_word,
            ids_word,
        )
        cute.arch.sync_threads()


@cute.jit
def _a2a_fold_strided(
    inj_ptr: cute.Pointer,
    gate_ptr: cute.Pointer,
    ws_base: cutlass.Int64,
    ws_stride: cutlass.Int64,
    land_off: cutlass.Int64,
    mask_base: cutlass.Int64,
    tgt_base: cutlass.Int64,
    src_base: cutlass.Int64,
    e2p_base: cutlass.Int64,
    fw_base: cutlass.Int64,
    out_base: cutlass.Int64,
    hc_base: cutlass.Int64,
    w_base: cutlass.Int64,
    sh_base: cutlass.Int64,
    hco_base: cutlass.Int64,
    nrm_base: cutlass.Int64,
    slots: cutlass.Int32,
    local: cutlass.Int32,
    s_inj: cutlass.Int32,
    s_gate: cutlass.Int32,
    s_hc: cutlass.Int32,
    s_sh: cutlass.Int32,
    eps: cutlass.Float32,
    dbg: cutlass.Int64,
    rs_base: cutlass.Int64,
    ids_base: cutlass.Int64,
    ids_set: cutlass.Int64,
    timeout_cycles: cutlass.Int64,
    pf0_base: cutlass.Int64,
    pf0_bytes: cutlass.Int32,
    pf1_base: cutlass.Int64,
    pf1_bytes: cutlass.Int32,
    stream: cuda.CUstream,
    N: cutlass.Constexpr[int],
    ME: cutlass.Constexpr[int],
    W: cutlass.Constexpr[int],
    TOPK: cutlass.Constexpr[int],
    HC: cutlass.Constexpr[int],
    SPC: cutlass.Constexpr[int],
    FIN: cutlass.Constexpr[bool],
    INJECT: cutlass.Constexpr[bool],
    PDL: cutlass.Constexpr[bool],
    FAST: cutlass.Constexpr[int],
    DBG: cutlass.Constexpr[bool],
    PF_MODE: cutlass.Constexpr[int] = 0,
) -> None:
    inj = cute.make_tensor(inj_ptr, cute.make_layout((slots, HC), stride=(s_inj, 1)))
    gate = cute.make_tensor(gate_ptr, cute.make_layout((slots,), stride=(s_gate,)))
    grid_y = (slots + SPC - 1) // SPC
    kernel = _a2a_fold_strided_kernel(
        inj,
        gate,
        ws_base,
        ws_stride,
        land_off,
        mask_base,
        tgt_base,
        src_base,
        e2p_base,
        fw_base,
        out_base,
        hc_base,
        w_base,
        sh_base,
        hco_base,
        nrm_base,
        slots,
        local,
        s_hc,
        s_sh,
        eps,
        dbg,
        rs_base,
        ids_base,
        ids_set,
        timeout_cycles,
        pf0_base,
        pf0_bytes,
        pf1_base,
        pf1_bytes,
        N,
        ME,
        W,
        TOPK,
        HC,
        SPC,
        FIN,
        INJECT,
        PDL,
        FAST,
        DBG,
        PF_MODE,
    )
    kernel.launch(
        grid=(1, grid_y, 1),
        block=(N // _VEC, 1, 1),
        stream=stream,
        use_pdl=PDL,
        min_blocks_per_mp=1 if SPC >= 3 else CTAS_PER_SM,
    )


_COMPILED: dict = {}


def _compile_epoch(device_index: int):
    key = ("epoch", device_index)
    fn = _COMPILED.get(key)
    if fn is None:
        cutlass.cuda.initialize_cuda_context(device_index)
        fn = cute.compile(
            _epoch, cutlass.Int64(1 << 20), make_fake_stream(), options="--enable-tvm-ffi"
        )
        _COMPILED[key] = fn
    return fn


def _compile(key):
    if len(key) == 12:
        key = (*key, 0)
    fn = _COMPILED.get(key)
    if fn is not None:
        return fn
    rank, world, device_index, hidden, topk, hc, ctas, fin, inject, pdl, fast, dbg, pf_mode = key
    cutlass.cuda.initialize_cuda_context(device_index)
    from tensorrt_llm._torch.kernels.blackwell.utils import make_ptr

    gm = cute.AddressSpace.gmem
    bf = cutlass.BFloat16
    p = 1 << 20
    i64 = cutlass.Int64(p)
    entry = _a2a_fold_strided if ctas < 0 else _a2a_fold
    c_arg = -ctas if ctas < 0 else ctas
    fn = cute.compile(
        entry,
        make_ptr(bf, p, gm, assumed_align=2),
        make_ptr(bf, p, gm, assumed_align=2),
        *([i64] * 14),
        cutlass.Int32(1),
        cutlass.Int32(1),
        cutlass.Int32(1),
        cutlass.Int32(1),
        cutlass.Int32(1),
        cutlass.Int32(1),
        cutlass.Float32(1e-6),
        cutlass.Int64(0),
        cutlass.Int64(p),
        cutlass.Int64(p),
        cutlass.Int64(p),
        cutlass.Int64(_DEFAULT_TIMEOUT_SEC * _NOMINAL_CLOCK_HZ),
        cutlass.Int64(0),
        cutlass.Int32(0),
        cutlass.Int64(0),
        cutlass.Int32(0),
        make_fake_stream(),
        hidden,
        rank,
        world,
        topk,
        hc,
        c_arg,
        bool(fin),
        bool(inject),
        bool(pdl),
        fast,
        bool(dbg),
        int(pf_mode),
        options="--enable-tvm-ffi",
    )
    _COMPILED[key] = fn
    return fn


def supported(hidden: int, hc_count: int, topk: int, world: int) -> bool:
    """The geometry: `dep_lamport_rs_inject`'s (a hidden in (2048, 4096], up to 8 streams), at most
    16 target ranks a token (two source groups) and 64 ranks."""
    return (
        _dep_a2a_config.supports_fusion(world)
        and _rs.supported(hidden, hc_count)
        and min(topk, world) <= 2 * _GROUP
        and world <= 64
    )


def ctas_per_slot(slots: int, hc_count: int, sm_count: int):
    """CTAs a token slot (4, 2 or 1 dividing the streams; the most whose grid is one resident wave
    of `CTAS_PER_SM` CTAs an SM), or -2 for 2-phase strided 2-slots/CTA (cap < slots <= 2*cap)."""
    cap = CTAS_PER_SM * sm_count
    for c in (4, 2, 1):
        if hc_count % c == 0 and slots * c <= cap:
            return c
    if slots <= 3 * cap:
        want = 2
        if want == 3 and slots > cap:
            return -3
        if slots <= 2 * cap:
            return -2
        return -3
    return None


def fast_picks(world: int, ctas: int) -> int:
    """Picks a row the `fin` push loads together: 3 where a CTA forms up to 3 rows (its peers' and
    its own), else 2 (registers, at `CTAS_PER_SM` CTAs an SM)."""
    return 3 if ctas > 0 and (world - 1 + ctas - 1) // ctas + 1 <= 3 else 2


def finalize_reference(g2, w, e2p) -> torch.Tensor:
    return _rs.finalize_reference(g2, w, e2p)


def _al(n: int) -> int:
    """`alignOffset(n, kWorkspaceAlignment)` of the workspace layout (256 bytes)."""
    return (n + 255) // 256 * 256


#: Optional push-CTA count override for 2-kernel combine-fold (empty: world - 1).
_FOLD2K_CPUSH_RAW = os.environ.get("TRTLLM_QWEN4_EXP_FOLD2K_CPUSH", "").strip()
_FOLD2K_CPUSH = int(_FOLD2K_CPUSH_RAW) if _FOLD2K_CPUSH_RAW else None
#: Fold epoch advance into the last finishing fold_poll CTA (default on; set =0 to disable).
_FOLD2K_INLINE_EPOCH = os.environ.get("TRTLLM_QWEN4_EXP_FOLD2K_INLINE_EPOCH", "1") != "0"


@dataclass
class A2aFold:
    """One rank's fold launches over an `NVLinkOneSided` sentinel workspace, and its closer."""

    comm: object
    rank: int
    world: int
    hidden: int
    topk: int
    hc_count: int
    pdl: bool
    #: Picks of each row whose loads the `fin` push keeps in flight together (0: by the CTA count).
    fast: int
    sm_count: int
    ws_base: int
    ws_stride: int
    #: Offsets in this rank's slice: combine landing rows, the round state (its masks at +128),
    #: the dispatch's target-rank table and the expert-id landing rows (set 0; set 1 at +ids_set).
    land_off: int
    state_off: int
    tgt_off: int
    ids_off: int
    ids_set: int
    #: The layout the closer runs on: the real one with the round state, the target-rank table and
    #: the expert-id rows moved into the fence transport's dispatch payload region (unused by a
    #: sentinel step), which the build armed: masks 0, target ranks -1.
    closer_meta: torch.Tensor
    #: The stream the closer runs on, and whether one is not joined yet.
    closer: torch.cuda.Stream
    #: Maximum sentinel slots per rank (`SENTINEL_MAX_NUM_TOKENS`) and closer scratch coordinates.
    smax: int = 0
    ws_mine: object = None
    scratch_off: int = 0
    scratch_a: int = 0
    scratch_b: int = 0
    pending: bool = False
    #: Test aid: an int64 buffer `[T * C * 8]` the launch stamps its phases into (0: off).
    dbg: int = 0
    _epoch_done_cnt: object = None

    def compiled(self, ctas: int, fin: bool, inject: bool, pf_mode: int = 0):
        return _compile(
            (
                self.rank,
                self.world,
                torch.cuda.current_device(),
                self.hidden,
                self.topk,
                self.hc_count,
                ctas,
                bool(fin),
                bool(inject),
                self.pdl,
                self.fast or fast_picks(self.world, ctas),
                bool(self.dbg),
                int(pf_mode),
            )
        )

    def ensure_pf_compiled(self, pf_mode: int, slots_list=(), fold_rows=None):
        if not pf_mode or not _A2A_FOLD_XLAYER_PF:
            return
        dev_idx = torch.cuda.current_device()
        modes = (0, int(pf_mode))
        for sl in slots_list:
            fset = fold_rows.get(sl, ("fin", "inject")) if fold_rows else ("fin", "inject")
            pairs = []
            if "fin" in fset:
                pairs.append((True, False))
            if "inject" in fset:
                pairs.append((False, True))
            if "fin" in fset and "inject" in fset:
                pairs.append((True, True))
            if _dep_a2a_config.use_two_kernels(self.world, sl):
                for f, inj in pairs:
                    for m in modes:
                        _compile_poll_2k(
                            (
                                self.rank,
                                self.world,
                                dev_idx,
                                self.hidden,
                                self.topk,
                                self.hc_count,
                                f,
                                inj,
                                self.pdl,
                                m,
                            )
                        )
            else:
                ct = self.ctas(sl)
                if ct is not None:
                    c_modes = (0,) if ct < 0 else modes
                    for f, inj in pairs:
                        for m in c_modes:
                            self.compiled(ct, f, inj, pf_mode=m)

    def ctas(self, slots: int):
        return ctas_per_slot(slots, self.hc_count, self.sm_count)

    def run(
        self,
        slots,
        local,
        src,
        fin=None,
        site=None,
        operands=None,
        eps=1e-6,
        pre=None,
        close_cpp=True,
        pf_cfg=None,
    ):
        """After a sentinel dispatch of `slots` token slots a rank (`local` this rank's own): the
        fold launch on the current stream (the whole round: C1..C4), then the closer. `src`: the
        finalized rows in the workspace payload `[W * slots, H]` (None with `fin`); `fin`: the
        runner's unfinalized output `(g2, w, e2p)`; `site`: the next site's `(hc, inject, norm
        weight)` and `operands` the shared expert's `(shared, gate logits)` (both or neither);
        `pre`: an event recorded before the dispatch, behind which the closer may run.
        Returns `(hc_out, normed)` with `site`, else the `[local, H]` routed rows."""
        if self.smax > 0:
            assert slots <= self.smax, f"fold slots={slots} exceeds sentinel_max_tokens={self.smax}"
        if close_cpp:
            comm = self.comm
            st = comm._dispatch_state
            assert st.get("phase") == "dispatched" and st.get("sentinel"), (
                "not after a sentinel dispatch"
            )
            assert (
                int(st["runtime_max_tokens_per_rank"]) == slots
                and int(st["local_num_tokens"]) == local
            )
        if _dep_a2a_config.use_two_kernels(self.world, slots):
            _cp = _FOLD2K_CPUSH if _FOLD2K_CPUSH is not None else (self.world - 1)
            return run_2k(
                self,
                slots,
                local,
                src,
                fin=fin,
                site=site,
                operands=operands,
                eps=eps,
                c_push=_cp,
                close_cpp=close_cpp,
                pf_cfg=pf_cfg,
            )
        ctas = self.ctas(slots)
        assert ctas is not None, f"{slots} slots: the grid is not one resident wave"
        inject = site is not None
        pf_mode, pf0_base, pf0_bytes, pf1_base, pf1_bytes = (
            (0, 0, 0, 0, 0) if ctas < 0 else _unpack_pf_cfg(pf_cfg)
        )
        fn = self.compiled(ctas, fin is not None, inject, pf_mode=int(pf_mode))
        dev = torch.device("cuda", torch.cuda.current_device())
        H = self.hidden
        bf = torch.bfloat16
        if inject:
            hc, inj, norm = site
            shared, gate = operands
            assert local == slots and hc.shape == (slots, self.hc_count * H)
            hc_out = torch.empty_like(hc)
            normed = torch.empty_like(hc)
            gate2 = gate.reshape(slots, -1) if gate.dim() == 1 else gate
            out = None
        else:
            out = torch.empty((local, H), dtype=bf, device=dev)
        g2, w, e2p = fin if fin is not None else (src, None, None)
        stream = _raw_stream(dev.index)
        ws = self.ws_base + self.rank * self.ws_stride
        fn(
            inj.data_ptr() if inject else 0,
            gate2.data_ptr() if inject else 0,
            self.ws_base,
            self.ws_stride,
            self.land_off,
            ws + self.state_off + 128,
            ws + self.tgt_off,
            g2.data_ptr(),
            0 if e2p is None else e2p.data_ptr(),
            0 if w is None else w.data_ptr(),
            0 if out is None else out.data_ptr(),
            hc.data_ptr() if inject else 0,
            norm.data_ptr() if inject else 0,
            shared.data_ptr() if inject else 0,
            hc_out.data_ptr() if inject else 0,
            normed.data_ptr() if inject else 0,
            slots,
            local,
            inj.stride(0) if inject else 0,
            gate2.stride(0) if inject else 0,
            hc.stride(0) if inject else 0,
            shared.stride(0) if inject else 0,
            float(eps),
            self.dbg,
            ws + self.state_off,
            ws + self.ids_off,
            self.ids_set,
            _timeout_cycles(),
            int(pf0_base),
            int(pf0_bytes),
            int(pf1_base),
            int(pf1_bytes),
            stream,
        )
        # The closer first (behind `pre`, beside the dispatch), then C4's epoch advance: one thread
        # on `closer` behind this grid (an event, not PDL: nothing of it waits on an SM); the next
        # dispatch joins it (`join`).
        if close_cpp:
            self.close(slots, local, pre)
            post = torch.cuda.Event()
            post.record()
            self.closer.wait_event(post)
            with torch.cuda.stream(self.closer):
                _compile_epoch(dev.index)(ws + self.state_off, _raw_stream(dev.index))
        else:
            _compile_epoch(dev.index)(ws + self.state_off, stream)
        return (hc_out, normed) if inject else out

    def close(self, slots, local, pre=None) -> None:
        """Close the op's host-side round (`moe_a2a_combine` is the only op that does): the stock
        combine of the same geometry on `closer`, over `closer_meta`. There every slot's mask is 0
        and every target rank -1, so it pushes and polls nothing, and its ids re-arm and epoch
        advance land in the armed scratch region: it touches no state of the transport (the fold
        ran C4). So it may run anywhere: behind `pre` (before the dispatch), else behind the fold."""
        comm = self.comm
        st = comm._dispatch_state
        if pre is not None:
            self.closer.wait_event(pre)
        else:
            self.closer.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(self.closer):
            # Re-arm the closer's zero masks and -1 target ranks before every close so an
            # intervening eager fence dispatch (which uses DISPATCH_PAYLOAD_OFFSET) cannot
            # corrupt a subsequent sentinel close.
            if self.ws_mine is not None and self.scratch_a > 0:
                s0 = self.scratch_off
                self.ws_mine[s0 : s0 + self.scratch_a].zero_()
                self.ws_mine[s0 + self.scratch_a : s0 + self.scratch_a + self.scratch_b].fill_(0xFF)
            payload = comm.get_combine_payload_tensor_in_workspace(
                slots, self.hidden, torch.bfloat16
            )
            torch.ops.trtllm.moe_a2a_combine(
                payload.view(self.world, slots, self.hidden),
                int(local),
                comm.workspace,
                self.closer_meta,
                int(slots),
                comm.ep_rank,
                comm.ep_size,
                comm.top_k,
                int(st["combine_payload_offset"]),
                True,
                use_low_precision=False,
                enable_rank_mask=False,
                active_rank_mask=None,
                use_sentinel=True,
            )
        comm.reset_state()
        self.pending = True

    def join(self) -> None:
        """Before the next dispatch (it reads the epoch the last round's epoch kernel advances) and
        before a capture ends: the current stream waits for `closer` (the epoch kernels and the
        closers, which run long before)."""
        if self.pending:
            torch.cuda.current_stream().wait_stream(self.closer)
            self.pending = False


def build(comm, rank: int, world: int, hidden: int, topk: int, hc_count: int, pdl: bool, fast=0):
    """This rank's fold over `comm` (an `NVLinkOneSided` with an NVFP4 sentinel workspace): the
    landing offsets (the layout's own arithmetic, checked against its next region), the closer's
    layout and its scratch region armed (masks 0, target ranks -1). Rank-local: it compiles
    nothing (`A2aFold.compiled` does; call that outside graph capture) and exchanges nothing.
    Call it with no round in flight."""
    if not _dep_a2a_config.supports_fusion(world):
        raise ValueError(f"Fused combine with {world} ranks requires TRTLLM_QWEN4_EXP_COMM_2K=1")
    from tensorrt_llm._torch.moe.fused_moe.communication import nvlink_one_sided as _nos

    thop = _nos._tllm_internal.thop
    meta = comm.moe_a2a_metainfo
    ix = lambda name: int(getattr(thop, f"MOE_A2A_{name}_INDEX"))  # noqa: E731
    ws = comm.workspace
    assert ws.dim() == 2 and ws.shape[0] == world, tuple(ws.shape)
    smax = int(meta[ix("SENTINEL_MAX_NUM_TOKENS")])
    assert smax > 0, "no sentinel regions"
    assert int(meta[ix("SENTINEL_PAYLOAD_FORMAT")]) == int(thop.MOE_A2A_SENTINEL_FORMAT_NVFP4)
    assert int(meta[ix("SENTINEL_HIDDEN_SIZE")]) == hidden and int(meta[ix("TOP_K")]) == topk
    # `sentinelRegionBytes` / `sentinelLandingLayout` (moeAlltoAllOp.cpp), NVFP4 rows.
    rows = world * smax
    topk_row = 16 * ((topk + 3) // 4)
    before_ids = _al(rows * hidden // 2) + _al(rows * hidden // 16) + _al(rows * topk_row)
    ids_set = _al(rows * topk_row)
    landing = int(meta[ix("SENTINEL_LANDING_OFFSET")])
    ids_off = landing + before_ids
    combine_off = int(meta[ix("SENTINEL_COMBINE_LANDING_OFFSET")])
    assert ids_off + 2 * ids_set == combine_off, (ids_off, ids_set, combine_off)
    # The closer's scratch: [round state 128 + masks | target ranks | two expert-id sets].
    scratch = int(meta[ix("DISPATCH_PAYLOAD_OFFSET")])
    a = _al(128 + smax * 8)
    b = _al(smax * topk * 4)
    need = a + b + 2 * ids_set
    have = int(meta[ix("DISPATCH_PAYLOAD_SIZE")])
    assert need <= have, (
        f"the closer's scratch needs {need} bytes, the fence payload region has {have}"
    )
    mine = ws[rank]
    mine[scratch : scratch + a].zero_()
    mine[scratch + a : scratch + a + b].fill_(0xFF)
    closer_meta = meta.clone()
    closer_meta[ix("SENTINEL_STATE_OFFSET")] = scratch
    closer_meta[ix("TOPK_TARGET_RANKS_OFFSET")] = scratch + a
    closer_meta[ix("SENTINEL_LANDING_OFFSET")] = scratch + a + b - before_ids
    dev = torch.device("cuda", torch.cuda.current_device())
    torch.cuda.synchronize(dev)
    return A2aFold(
        comm=comm,
        rank=rank,
        world=world,
        hidden=hidden,
        topk=topk,
        hc_count=hc_count,
        pdl=bool(pdl),
        fast=int(fast),
        sm_count=torch.cuda.get_device_properties(dev).multi_processor_count,
        ws_base=ws.data_ptr(),
        ws_stride=ws.stride(0) * ws.element_size(),
        land_off=combine_off,
        state_off=int(meta[ix("SENTINEL_STATE_OFFSET")]),
        tgt_off=int(meta[ix("TOPK_TARGET_RANKS_OFFSET")]),
        ids_off=ids_off,
        ids_set=ids_set,
        closer_meta=closer_meta,
        closer=torch.cuda.Stream(device=dev),
        smax=smax,
        ws_mine=mine,
        scratch_off=scratch,
        scratch_a=a,
        scratch_b=b,
        _epoch_done_cnt=torch.zeros((1,), dtype=torch.int32, device=dev),
    )


from cutlass._mlir.dialects import llvm as llvm  # noqa: E402

# ==============================================================================================
# 2-KERNEL PDL-OVERLAPPED COMBINE+FINALIZE+INJECT (100% DEADLOCK-FREE AT ANY SLOTS = 384..4096!)
# ==============================================================================================


@cute.kernel
def _a2a_fold_push_kernel(
    ws_base: cutlass.Int64,
    ws_stride: cutlass.Int64,
    land_off: cutlass.Int64,
    mask_base: cutlass.Int64,
    src_base: cutlass.Int64,
    e2p_base: cutlass.Int64,
    fw_base: cutlass.Int64,
    slots: cutlass.Int32,
    N: cutlass.Constexpr[int],
    ME: cutlass.Constexpr[int],
    W: cutlass.Constexpr[int],
    TOPK: cutlass.Constexpr[int],
    C_PUSH: cutlass.Constexpr[int],
    FIN: cutlass.Constexpr[bool],
    PDL: cutlass.Constexpr[bool],
):
    """Kernel 1 (PUSH ONLY): grid = `(C_PUSH, slots, 1)`, block = `(N // _VEC, 1, 1)`.
    Each CTA handles `MP = ceil((W-1) / C_PUSH)` remote peers of slot `t = bid_y`.
    `griddepcontrol_launch_dependents()` is issued after each branch's `griddepcontrol_wait()` so
    `fold_poll` never races with local-expert producer writes at small `slots` while still
    overlapping with `fold_push`'s remote pushes."""
    tidx, _, _ = cute.arch.thread_idx()
    cta, t, _ = cute.arch.block_idx()
    one = cutlass.Int32(1)
    T64 = cutlass.Int64(slots)
    t64 = cutlass.Int64(t)
    col = cutlass.Int64(tidx * _VEC)
    rowb = cutlass.Int64(N * 2)
    MP: cutlass.Constexpr = (W - 1 + C_PUSH - 1) // C_PUSH
    s_m = cutlass.Array(cutlass.Int32, 4, space=cutlass.AddressSpace.smem, alignment=16)
    s_sl = cutlass.Array(cutlass.Int32, MP * TOPK, space=cutlass.AddressSpace.smem, alignment=16)
    s_sw = cutlass.Array(cutlass.Float32, MP * TOPK, space=cutlass.AddressSpace.smem, alignment=16)
    s_cn = cutlass.Array(cutlass.Int32, max(16, MP), space=cutlass.AddressSpace.smem, alignment=16)
    s_cs = cutlass.Array(cutlass.Int32, MP * TOPK, space=cutlass.AddressSpace.smem, alignment=16)
    s_cw = cutlass.Array(cutlass.Float32, MP * TOPK, space=cutlass.AddressSpace.smem, alignment=16)

    # Proven `fold_push_v1` (1024749: 16.822 ms, fold_poll=0.882 ms, 51.55 us/L!):
    # Only tidx == 0 reads mask_base (avoids 320x L1 broadcast traffic across 5,760 CTAs!), then early-exits empty peers!  # noqa: E501
    if tidx == 0:
        lo, hi = _ld_mask(mask_base + t64 * 8, one)
        s_m[0] = lo
        s_m[1] = hi
    cute.arch.sync_threads()
    mlo = s_m[0]
    mhi = s_m[1]
    if cutlass.const_expr(MP == 1):
        src0, ok0 = _peer(cta, 0, ME, W, C_PUSH)
        if (ok0 * _bit(mlo, mhi, src0)) != 0:
            if cutlass.const_expr(FIN):
                warp_i = tidx // 32
                lane = tidx % 32
                if warp_i == 0:
                    ok_l = _flag(lane, cutlass.Int32(TOPK), "lt")
                    gg0 = cutlass.Int64(src0) * T64 + t64
                    sl = _ld_s32p(e2p_base + (gg0 * TOPK + lane * ok_l) * 4, ok_l)
                    sl = _sel_i(ok_l, sl, cutlass.Int32(-1))
                    wv = _ld_bf16_f32p(fw_base + (gg0 * TOPK + lane * ok_l) * 2, ok_l)
                    m_p, pos_p = _ballot_rank(_flag(sl, cutlass.Int32(0), "ge"))
                    if sl >= 0:
                        s_cs[pos_p] = sl
                        s_cw[pos_p] = wv
                    if lane == 0:
                        s_cn[0] = _popc(m_p)
                cute.arch.sync_threads()
                if cutlass.const_expr(PDL):
                    cute.arch.griddepcontrol_wait()
                    cute.arch.griddepcontrol_launch_dependents()
                ci = s_cn[0]
                a0 = cutlass.Float32(0.0)
                a1 = cutlass.Float32(0.0)
                a2 = cutlass.Float32(0.0)
                a3 = cutlass.Float32(0.0)
                a4 = cutlass.Float32(0.0)
                a5 = cutlass.Float32(0.0)
                a6 = cutlass.Float32(0.0)
                a7 = cutlass.Float32(0.0)
                if ci > 0:
                    a0, a1, a2, a3, a4, a5, a6, a7 = _fin_more(
                        [a0, a1, a2, a3, a4, a5, a6, a7],
                        s_cs,
                        s_cw,
                        0,
                        0,
                        TOPK,
                        ci,
                        src_base,
                        col,
                        N,
                    )
                land_me = land_off + (cutlass.Int64(ME) * T64 + t64) * rowb + col * 2
                _stv_v4(
                    ws_base + cutlass.Int64(src0) * ws_stride + land_me,
                    one,
                    _canon(_hn._bf16x2(a0, a1)),
                    _canon(_hn._bf16x2(a2, a3)),
                    _canon(_hn._bf16x2(a4, a5)),
                    _canon(_hn._bf16x2(a6, a7)),
                )
            else:
                if cutlass.const_expr(PDL):
                    cute.arch.griddepcontrol_wait()
                    cute.arch.griddepcontrol_launch_dependents()
                gg0 = cutlass.Int64(src0) * T64 + t64
                v = _hn._ldg_v4(src_base + (gg0 * N + col) * 2, one)
                land_me = land_off + (cutlass.Int64(ME) * T64 + t64) * rowb + col * 2
                _stv_v4(
                    ws_base + cutlass.Int64(src0) * ws_stride + land_me,
                    one,
                    _canon(v[0]),
                    _canon(v[1]),
                    _canon(v[2]),
                    _canon(v[3]),
                )
        else:
            if cutlass.const_expr(PDL):
                cute.arch.griddepcontrol_wait()
                cute.arch.griddepcontrol_launch_dependents()
    else:
        if cutlass.const_expr(PDL):
            cute.arch.griddepcontrol_wait()
            cute.arch.griddepcontrol_launch_dependents()
        NS_P: cutlass.Constexpr = MP * TOPK if FIN else 0
        if cutlass.const_expr(FIN):
            if tidx < NS_P:
                i = tidx // TOPK
                k = tidx % TOPK
                src, ok = _peer(cta, i, ME, W, C_PUSH)
                so = ok * _bit(mlo, mhi, src)
                gg = cutlass.Int64(src) * T64 + t64
                s_sl[tidx] = _ld_s32p(e2p_base + (gg * TOPK + k) * 4, so)
                s_sw[tidx] = _ld_bf16_f32p(fw_base + (gg * TOPK + k) * 2, so)
            cute.arch.sync_threads()
            warp_i = tidx // 32
            lane = tidx % 32
            nwarps: cutlass.Constexpr = N // _VEC // 32
            for base_w in cutlass.range_constexpr(0, MP, nwarps):
                ri = base_w + warp_i
                if ri < MP:
                    ok_l = _flag(lane, cutlass.Int32(TOPK), "lt")
                    idx = ri * TOPK + lane * ok_l
                    sl = _sel_i(ok_l, s_sl[idx], cutlass.Int32(-1))
                    wv = s_sw[idx]
                    m, pos = _ballot_rank(_flag(sl, cutlass.Int32(0), "ge"))
                    if sl >= 0:
                        s_cs[ri * TOPK + pos] = sl
                        s_cw[ri * TOPK + pos] = wv
                    if lane == 0:
                        s_cn[ri] = _popc(m)
            cute.arch.sync_threads()

        land_me = land_off + (cutlass.Int64(ME) * T64 + t64) * rowb + col * 2
        BATCH: cutlass.Constexpr = 5 if MP <= 5 else 4
        for b0 in cutlass.range_constexpr(0, MP, BATCH):
            b1: cutlass.Constexpr = min(b0 + BATCH, MP)
            b_src = []
            b_ok = []
            b_cnt = []
            b_x0 = []
            for i in cutlass.range_constexpr(b0, b1):
                src, ok = _peer(cta, i, ME, W, C_PUSH)
                so = ok * _bit(mlo, mhi, src)
                b_src.append(src)
                b_ok.append(so)
                if cutlass.const_expr(FIN):
                    ci = s_cn[i] * so
                    b_cnt.append(ci)
                    b_x0.append(
                        _hn._ldg_v4(
                            src_base + (cutlass.Int64(s_cs[i * TOPK]) * N + col) * 2,
                            _flag(cutlass.Int32(0), ci, "lt"),
                        )
                    )
                else:
                    gg_i = cutlass.Int64(src) * T64 + t64
                    b_x0.append(_hn._ldg_v4(src_base + (gg_i * N + col) * 2, so))
            for bi in cutlass.range_constexpr(b1 - b0):
                i: cutlass.Constexpr = b0 + bi
                src = b_src[bi]
                so = b_ok[bi]
                if cutlass.const_expr(FIN):
                    ci = b_cnt[bi]
                    a0, a1, a2, a3, a4, a5, a6, a7 = _fin_picks(
                        [cutlass.Float32(0.0)] * _VEC, [b_x0[bi]], s_cw, i * TOPK, 0, 1, ci
                    )
                    if ci > 1:
                        a0, a1, a2, a3, a4, a5, a6, a7 = _fin_more(
                            [a0, a1, a2, a3, a4, a5, a6, a7],
                            s_cs,
                            s_cw,
                            i * TOPK,
                            1,
                            TOPK,
                            ci,
                            src_base,
                            col,
                            N,
                        )
                    _stv_v4(
                        ws_base + cutlass.Int64(src) * ws_stride + land_me,
                        so,
                        _canon(_hn._bf16x2(a0, a1)),
                        _canon(_hn._bf16x2(a2, a3)),
                        _canon(_hn._bf16x2(a4, a5)),
                        _canon(_hn._bf16x2(a6, a7)),
                    )
                else:
                    v = b_x0[bi]
                    _stv_v4(
                        ws_base + cutlass.Int64(src) * ws_stride + land_me,
                        so,
                        _canon(v[0]),
                        _canon(v[1]),
                        _canon(v[2]),
                        _canon(v[3]),
                    )


@cute.kernel
def _a2a_fold_poll_kernel(
    mInj: cute.Tensor,
    mGate: cute.Tensor,
    ws_base: cutlass.Int64,
    ws_stride: cutlass.Int64,
    land_off: cutlass.Int64,
    tgt_base: cutlass.Int64,
    src_base: cutlass.Int64,
    e2p_base: cutlass.Int64,
    fw_base: cutlass.Int64,
    out_base: cutlass.Int64,
    hc_base: cutlass.Int64,
    w_base: cutlass.Int64,
    sh_base: cutlass.Int64,
    hco_base: cutlass.Int64,
    nrm_base: cutlass.Int64,
    slots: cutlass.Int32,
    local: cutlass.Int32,
    s_hc: cutlass.Int32,
    s_sh: cutlass.Int32,
    eps: cutlass.Float32,
    rs_base: cutlass.Int64,
    ids_base: cutlass.Int64,
    ids_set: cutlass.Int64,
    done_cnt_base: cutlass.Int64,
    timeout_cycles: cutlass.Int64,
    pf0_base: cutlass.Int64,
    pf0_bytes: cutlass.Int32,
    pf1_base: cutlass.Int64,
    pf1_bytes: cutlass.Int32,
    N: cutlass.Constexpr[int],
    ME: cutlass.Constexpr[int],
    W: cutlass.Constexpr[int],
    TOPK: cutlass.Constexpr[int],
    HC: cutlass.Constexpr[int],
    FIN: cutlass.Constexpr[bool],
    INJECT: cutlass.Constexpr[bool],
    PDL: cutlass.Constexpr[bool],
    PF_MODE: cutlass.Constexpr[int] = 0,
):
    """Kernel 2 (POLL + OWN + INJECT + C4 RE-ARM): grid = `(1, slots, 1)`, block = `(N // _VEC, 1, 1)`.
    Calls `griddepcontrol_wait()` before reading this rank's own `src_base`, `e2p_base`, and `fw_base`
    so predecessor FC2 stores are visible before the local finalize/own-row reads."""
    tidx, _, _ = cute.arch.thread_idx()
    _, t, _ = cute.arch.block_idx()
    if cutlass.const_expr(PF_MODE != 0):
        _issue_xlayer_pf(
            pf0_base, pf0_bytes, pf1_base, pf1_bytes, t, slots, tidx, N // _VEC, PF_MODE
        )
    if cutlass.const_expr(PDL):
        cute.arch.griddepcontrol_wait()
    SPP: cutlass.Constexpr = HC
    KMAX: cutlass.Constexpr = min(TOPK, W)
    one = cutlass.Int32(1)
    T64 = cutlass.Int64(slots)
    t64 = cutlass.Int64(t)
    in_tok = _flag(t, local, "lt")
    col = cutlass.Int64(tidx * _VEC)
    rowb = cutlass.Int64(N * 2)
    me_ws = ws_base + cutlass.Int64(ME) * ws_stride
    warp_i = tidx // 32
    lane = tidx % 32

    s_lst = cutlass.Array(cutlass.Int32, 16, space=cutlass.AddressSpace.smem, alignment=16)
    s_m = cutlass.Array(cutlass.Int32, 4, space=cutlass.AddressSpace.smem, alignment=16)
    s_raw = cutlass.Array(cutlass.Int32, 16, space=cutlass.AddressSpace.smem, alignment=16)
    s_sl = cutlass.Array(cutlass.Int32, TOPK, space=cutlass.AddressSpace.smem, alignment=16)
    s_sw = cutlass.Array(cutlass.Float32, TOPK, space=cutlass.AddressSpace.smem, alignment=16)
    s_cs = cutlass.Array(cutlass.Int32, TOPK, space=cutlass.AddressSpace.smem, alignment=16)
    s_cw = cutlass.Array(cutlass.Float32, TOPK, space=cutlass.AddressSpace.smem, alignment=16)
    if cutlass.const_expr(INJECT):
        n_b: cutlass.Constexpr = N // _VEC - _SPLIT_T
        pb = cutlass.Array(
            cutlass.Float32, 2 * SPP * n_b, space=cutlass.AddressSpace.smem, alignment=16
        )
        red = cutlass.Array(
            cutlass.Float32, SPP * _RED_W, space=cutlass.AddressSpace.smem, alignment=16
        )

    own_g2 = cutlass.Int64(ME) * T64 + t64
    if tidx == 0:
        s_m[3] = _ld_epoch_set(rs_base)
    if tidx < TOPK:
        s_raw[tidx] = _ld_s32p(tgt_base + (t64 * TOPK + cutlass.Int64(tidx)) * 4, in_tok)
        if cutlass.const_expr(FIN):
            s_sl[tidx] = _ld_s32p(e2p_base + (own_g2 * TOPK + tidx) * 4, in_tok)
            s_sw[tidx] = _ld_bf16_f32p(fw_base + (own_g2 * TOPK + tidx) * 2, in_tok)
    cute.arch.sync_threads()

    epoch_set = s_m[3]
    if warp_i == 0:
        r = _ld_lane(s_raw, lane, TOPK)
        keep = _flag(r, cutlass.Int32(0), "ge")
        m, pos = _ballot_rank(keep)
        if keep == 1:
            s_lst[pos] = r
        if lane == 0:
            s_m[2] = _popc(m)
    if cutlass.const_expr(FIN):
        if warp_i == 1:
            ok_l = _flag(lane, cutlass.Int32(TOPK), "lt")
            sl = _sel_i(ok_l, s_sl[lane * ok_l], cutlass.Int32(-1))
            wv = s_sw[lane * ok_l]
            m_o, pos_o = _ballot_rank(_flag(sl, cutlass.Int32(0), "ge"))
            if sl >= 0:
                s_cs[pos_o] = sl
                s_cw[pos_o] = wv
            if lane == 0:
                s_m[0] = _popc(m_o)
    cute.arch.sync_threads()

    # Move `hc/w/sh/gate` loads AFTER `_poll_all` to cut peak live registers from 104 -> ~56 (2x SM occupancy!)
    if cutlass.const_expr(FIN):
        cnt_o = s_m[0] * in_tok
        o0 = cutlass.Float32(0.0)
        o1 = cutlass.Float32(0.0)
        o2 = cutlass.Float32(0.0)
        o3 = cutlass.Float32(0.0)
        o4 = cutlass.Float32(0.0)
        o5 = cutlass.Float32(0.0)
        o6 = cutlass.Float32(0.0)
        o7 = cutlass.Float32(0.0)
        if cnt_o > 0:
            o0, o1, o2, o3, o4, o5, o6, o7 = _fin_more(
                [o0, o1, o2, o3, o4, o5, o6, o7],
                s_cs,
                s_cw,
                0,
                0,
                TOPK,
                cnt_o,
                src_base,
                col,
                N,
            )
        own = [
            _canon(_hn._bf16x2(o0, o1)),
            _canon(_hn._bf16x2(o2, o3)),
            _canon(_hn._bf16x2(o4, o5)),
            _canon(_hn._bf16x2(o6, o7)),
        ]
    else:
        ov = _hn._ldg_v4(src_base + (own_g2 * N + col) * 2, in_tok)
        own = [_canon(ov[0]), _canon(ov[1]), _canon(ov[2]), _canon(ov[3])]

    n = s_m[2] * in_tok
    neg = cutlass.Int32(-1)
    addrs = []
    rems = []
    owns = []
    probes = []
    for j in cutlass.range_constexpr(KMAX):
        k = _flag(cutlass.Int32(j), n, "lt")
        r = _sel_i(k, s_lst[j], cutlass.Int32(0))
        is_me = k * _flag(r, cutlass.Int32(ME), "eq")
        rem = k * (one - is_me)
        a = me_ws + land_off + (cutlass.Int64(r) * T64 + t64) * rowb + col * 2
        addrs.append(a)
        rems.append(rem)
        owns.append(is_me)
        probes.append(_ldv_v4(a, rem))
    z64 = cutlass.Int64(0)
    z32 = cutlass.Int32(0)
    pad: cutlass.Constexpr = 10 - KMAX
    flat = _poll_all(
        *(addrs + [z64] * pad),
        *(rems + [z32] * pad),
        *[x for pr in probes for x in pr],
        *([z32] * (4 * pad)),
        timeout_cycles,
    )
    vals = []
    for j in cutlass.range_constexpr(KMAX):
        got = flat[4 * j : 4 * j + 4]
        vals.append([_sel_i(owns[j], own[w], _sel_i(rems[j], got[w], z32)) for w in range(4)])
    for j in cutlass.range_constexpr(KMAX):
        _stv_v4(addrs[j], rems[j], neg, neg, neg, neg)

    # C4: re-arm ids region for all W-1 peers!
    IDSV: cutlass.Constexpr = (TOPK + 3) // 4
    c4_src = tidx // IDSV
    c4_vec = tidx % IDSV
    c4_base_ok = _flag(tidx, cutlass.Int32(W * IDSV), "lt") * _flag(c4_src, cutlass.Int32(ME), "ne")
    ids_word = cutlass.Int32(-2004318072)
    _stv_v4(
        ids_base
        + cutlass.Int64(epoch_set) * ids_set
        + (t64 * W + cutlass.Int64(c4_src)) * (16 * IDSV)
        + cutlass.Int64(c4_vec) * 16,
        c4_base_ok,
        ids_word,
        ids_word,
        ids_word,
        ids_word,
    )

    acc = _tree_sum([_hn._vals(vals[j]) for j in range(KMAX)], n, KMAX)
    out_w = [_hn._bf16x2(acc[2 * i], acc[2 * i + 1]) for i in range(4)]

    if cutlass.const_expr(not INJECT):
        _hn._stg_v4(out_base + (t64 * N + col) * 2, in_tok, *out_w)
    else:
        row64 = t64
        width = cutlass.Int64(HC * N)
        xw = []
        ww = []
        gs = []
        for j in cutlass.range_constexpr(SPP):
            xw.append(_hn._ldg_v4(hc_base + (row64 * s_hc + j * N) * 2 + col * 2, in_tok))
            ww.append(_hn._ldg_v4(w_base + cutlass.Int64(j * N) * 2 + col * 2, one))
            gs.append(mInj[t, j].to(cutlass.Float32) if in_tok == 1 else cutlass.Float32(0.0))
        shw = _hn._ldg_v4(sh_base + (row64 * s_sh) * 2 + col * 2, in_tok)
        gate_v = mGate[t].to(cutlass.Float32) if in_tok == 1 else cutlass.Float32(0.0)
        bv = _hn._vals(out_w)
        sv = _hn._vals(shw)
        sig = _hn._sigmoid(gate_v)
        bv = [_hn._round_bf16(_hn._fma(sig, sv[e], bv[e])) for e in range(_VEC)]
        ras = []
        p0s = []
        p1s = []
        for j in cutlass.range_constexpr(SPP):
            xv = _hn._vals(xw[j])
            g = gs[j]
            ra = [_hn._round_bf16(_hn._fma(g, bv[e], xv[e])) for e in range(_VEC)]
            ras.append(ra)
            _hn._stg_v4(
                hco_base + (row64 * width + j * N) * 2 + col * 2,
                in_tok,
                *[_hn._bf16x2(ra[2 * i], ra[2 * i + 1]) for i in range(4)],
            )
            p0 = _hn._add(
                _hn._fma(ra[0], ra[0], _hn._mul(ra[2], ra[2])),
                _hn._fma(ra[4], ra[4], _hn._mul(ra[6], ra[6])),
            )
            p1 = _hn._add(
                _hn._fma(ra[1], ra[1], _hn._mul(ra[3], ra[3])),
                _hn._fma(ra[5], ra[5], _hn._mul(ra[7], ra[7])),
            )
            p0s.append(p0)
            p1s.append(p1)
        if tidx >= _SPLIT_T:
            bi = tidx - _SPLIT_T
            for j in cutlass.range_constexpr(SPP):
                pb[(2 * j) * n_b + bi] = p0s[j]
                pb[(2 * j + 1) * n_b + bi] = p1s[j]
        cute.arch.sync_threads()
        if tidx < _SPLIT_T:
            warp = tidx // 32
            for j in cutlass.range_constexpr(SPP):
                q0 = cutlass.Float32(0.0)
                q1 = cutlass.Float32(0.0)
                if tidx < n_b:
                    q0 = pb[(2 * j) * n_b + tidx]
                    q1 = pb[(2 * j + 1) * n_b + tidx]
                v = _hn._add(_hn._add(p0s[j], q0), _hn._add(p1s[j], q1))
                for off in cutlass.range_constexpr(5):
                    v = _hn._add(v, cute.arch.shuffle_sync_bfly(v, offset=16 >> off))
                if tidx % 32 == 0:
                    red[j * _RED_W + warp] = v
        cute.arch.sync_threads()
        for j in cutlass.range_constexpr(SPP):
            v = red[j * _RED_W + tidx % (_SPLIT_T // 32)]
            for off in cutlass.range_constexpr(3):
                v = _hn._add(v, cute.arch.shuffle_sync_bfly(v, offset=4 >> off))
            rstd = _hn._rstd(v, eps, _rs._hidden_hex(N))
            wv = _hn._vals(ww[j])
            ra = ras[j]
            ya = [
                _hn._mul(_hn._mul(rstd, ra[e]), _hn._add(wv[e], cutlass.Float32(1.0)))
                for e in range(_VEC)
            ]
            _hn._stg_v4(
                nrm_base + (row64 * width + j * N) * 2 + col * 2,
                in_tok,
                *[_hn._bf16x2(ya[2 * i], ya[2 * i + 1]) for i in range(4)],
            )
    if cutlass.const_expr(PDL):
        cute.arch.griddepcontrol_launch_dependents()
    # T1: fold C4 epoch advance into the last finishing CTA of fold_poll (eliminates 48x `_epoch_kernel` = -0.030 ms!)
    if done_cnt_base != 0:
        cute.arch.sync_threads()
        if tidx == 0:
            prev_c = _atom_add_acqrel_gpu(done_cnt_base, one)
            if prev_c == slots - 1:
                _atom_add_acqrel_gpu(done_cnt_base, z32 - slots)
                _epoch_add(rs_base)


@cute.jit
def _a2a_fold_push_entry(
    ws_base: cutlass.Int64,
    ws_stride: cutlass.Int64,
    land_off: cutlass.Int64,
    mask_base: cutlass.Int64,
    src_base: cutlass.Int64,
    e2p_base: cutlass.Int64,
    fw_base: cutlass.Int64,
    slots: cutlass.Int32,
    stream: cuda.CUstream,
    N: cutlass.Constexpr[int],
    ME: cutlass.Constexpr[int],
    W: cutlass.Constexpr[int],
    TOPK: cutlass.Constexpr[int],
    C_PUSH: cutlass.Constexpr[int],
    FIN: cutlass.Constexpr[bool],
    PDL: cutlass.Constexpr[bool],
):
    _a2a_fold_push_kernel(
        ws_base,
        ws_stride,
        land_off,
        mask_base,
        src_base,
        e2p_base,
        fw_base,
        slots,
        N,
        ME,
        W,
        TOPK,
        C_PUSH,
        FIN,
        PDL,
    ).launch(grid=(C_PUSH, slots, 1), block=(N // _VEC, 1, 1), stream=stream, use_pdl=PDL)


@cute.jit
def _a2a_fold_poll_entry(
    inj_ptr: cute.Pointer,
    gate_ptr: cute.Pointer,
    ws_base: cutlass.Int64,
    ws_stride: cutlass.Int64,
    land_off: cutlass.Int64,
    tgt_base: cutlass.Int64,
    src_base: cutlass.Int64,
    e2p_base: cutlass.Int64,
    fw_base: cutlass.Int64,
    out_base: cutlass.Int64,
    hc_base: cutlass.Int64,
    w_base: cutlass.Int64,
    sh_base: cutlass.Int64,
    hco_base: cutlass.Int64,
    nrm_base: cutlass.Int64,
    slots: cutlass.Int32,
    local: cutlass.Int32,
    s_inj: cutlass.Int32,
    s_gate: cutlass.Int32,
    s_hc: cutlass.Int32,
    s_sh: cutlass.Int32,
    eps: cutlass.Float32,
    rs_base: cutlass.Int64,
    ids_base: cutlass.Int64,
    ids_set: cutlass.Int64,
    done_cnt_base: cutlass.Int64,
    timeout_cycles: cutlass.Int64,
    pf0_base: cutlass.Int64,
    pf0_bytes: cutlass.Int32,
    pf1_base: cutlass.Int64,
    pf1_bytes: cutlass.Int32,
    stream: cuda.CUstream,
    N: cutlass.Constexpr[int],
    ME: cutlass.Constexpr[int],
    W: cutlass.Constexpr[int],
    TOPK: cutlass.Constexpr[int],
    HC: cutlass.Constexpr[int],
    FIN: cutlass.Constexpr[bool],
    INJECT: cutlass.Constexpr[bool],
    PDL: cutlass.Constexpr[bool],
    PF_MODE: cutlass.Constexpr[int] = 0,
):
    mInj = cute.make_tensor(inj_ptr, cute.make_layout((slots, HC), stride=(s_inj, 1)))
    mGate = cute.make_tensor(gate_ptr, cute.make_layout((slots,), stride=(s_gate,)))
    _a2a_fold_poll_kernel(
        mInj,
        mGate,
        ws_base,
        ws_stride,
        land_off,
        tgt_base,
        src_base,
        e2p_base,
        fw_base,
        out_base,
        hc_base,
        w_base,
        sh_base,
        hco_base,
        nrm_base,
        slots,
        local,
        s_hc,
        s_sh,
        eps,
        rs_base,
        ids_base,
        ids_set,
        done_cnt_base,
        timeout_cycles,
        pf0_base,
        pf0_bytes,
        pf1_base,
        pf1_bytes,
        N,
        ME,
        W,
        TOPK,
        HC,
        FIN,
        INJECT,
        PDL,
        PF_MODE,
    ).launch(grid=(1, slots, 1), block=(N // _VEC, 1, 1), stream=stream, use_pdl=PDL)


_COMPILED_2K = {}


def _compile_push_2k(key):
    fn = _COMPILED_2K.get(("push", key))
    if fn is not None:
        return fn
    rank, world, dev_idx, hidden, topk, c_push, fin, pdl = key
    cutlass.cuda.initialize_cuda_context(dev_idx)
    p = 1 << 20
    fn = cute.compile(
        _a2a_fold_push_entry,
        *([cutlass.Int64(p)] * 7),
        cutlass.Int32(1),
        make_fake_stream(),
        hidden,
        rank,
        world,
        topk,
        c_push,
        bool(fin),
        bool(pdl),
        options="--enable-tvm-ffi",
    )
    _COMPILED_2K[("push", key)] = fn
    return fn


def _compile_poll_2k(key):
    if len(key) == 9:
        key = (*key, 0)
    fn = _COMPILED_2K.get(("poll", key))
    if fn is not None:
        return fn
    rank, world, dev_idx, hidden, topk, hc, fin, inject, pdl, pf_mode = key
    cutlass.cuda.initialize_cuda_context(dev_idx)
    from tensorrt_llm._torch.kernels.blackwell.utils import make_ptr

    gm = cute.AddressSpace.gmem
    bf = cutlass.BFloat16
    p = 1 << 20
    fn = cute.compile(
        _a2a_fold_poll_entry,
        make_ptr(bf, p, gm, assumed_align=2),
        make_ptr(bf, p, gm, assumed_align=2),
        *([cutlass.Int64(p)] * 13),
        cutlass.Int32(1),
        cutlass.Int32(1),
        cutlass.Int32(1),
        cutlass.Int32(1),
        cutlass.Int32(1),
        cutlass.Int32(1),
        cutlass.Float32(1e-6),
        cutlass.Int64(p),
        cutlass.Int64(p),
        cutlass.Int64(p),
        cutlass.Int64(p),
        cutlass.Int64(_DEFAULT_TIMEOUT_SEC * _NOMINAL_CLOCK_HZ),
        cutlass.Int64(0),
        cutlass.Int32(0),
        cutlass.Int64(0),
        cutlass.Int32(0),
        make_fake_stream(),
        hidden,
        rank,
        world,
        topk,
        hc,
        bool(fin),
        bool(inject),
        bool(pdl),
        int(pf_mode),
        options="--enable-tvm-ffi",
    )
    _COMPILED_2K[("poll", key)] = fn
    return fn


def run_2k(
    fold,
    slots,
    local,
    src,
    fin=None,
    site=None,
    operands=None,
    eps=1e-6,
    c_push=3,
    close_cpp=False,
    pf_cfg=None,
):
    """2-kernel PDL-overlapped combine + finalize + inject (grid=(C_PUSH, slots) + grid=(1, slots))."""
    dev = torch.device("cuda", torch.cuda.current_device())
    H = fold.hidden
    bf = torch.bfloat16
    inject = site is not None
    if inject:
        hc, inj, norm = site
        shared, gate = operands
        hc_out = torch.empty_like(hc)
        normed = torch.empty_like(hc)
        gate2 = gate.reshape(slots, -1) if gate.dim() == 1 else gate
        out = None
    else:
        out = torch.empty((local, H), dtype=bf, device=dev)
    g2, w, e2p = fin if fin is not None else (src, None, None)
    stream = _raw_stream(dev.index)
    ws = fold.ws_base + fold.rank * fold.ws_stride
    f_push = _compile_push_2k(
        (fold.rank, fold.world, dev.index, H, fold.topk, int(c_push), fin is not None, fold.pdl)
    )
    pf_mode, pf0_base, pf0_bytes, pf1_base, pf1_bytes = _unpack_pf_cfg(pf_cfg)
    f_poll = _compile_poll_2k(
        (
            fold.rank,
            fold.world,
            dev.index,
            H,
            fold.topk,
            fold.hc_count,
            fin is not None,
            inject,
            fold.pdl,
            int(pf_mode),
        )
    )
    f_push(
        fold.ws_base,
        fold.ws_stride,
        fold.land_off,
        ws + fold.state_off + 128,
        g2.data_ptr(),
        0 if e2p is None else e2p.data_ptr(),
        0 if w is None else w.data_ptr(),
        slots,
        stream,
    )
    _inline_ep = (not close_cpp) and _FOLD2K_INLINE_EPOCH
    if _inline_ep and fold._epoch_done_cnt is None:
        fold._epoch_done_cnt = torch.zeros((1,), dtype=torch.int32, device=dev)
    done_ptr = fold._epoch_done_cnt.data_ptr() if _inline_ep else 0
    f_poll(
        inj.data_ptr() if inject else 0,
        gate2.data_ptr() if inject else 0,
        fold.ws_base,
        fold.ws_stride,
        fold.land_off,
        ws + fold.tgt_off,
        g2.data_ptr(),
        0 if e2p is None else e2p.data_ptr(),
        0 if w is None else w.data_ptr(),
        0 if out is None else out.data_ptr(),
        hc.data_ptr() if inject else 0,
        norm.data_ptr() if inject else 0,
        shared.data_ptr() if inject else 0,
        hc_out.data_ptr() if inject else 0,
        normed.data_ptr() if inject else 0,
        slots,
        local,
        inj.stride(0) if inject else 0,
        gate2.stride(0) if inject else 0,
        hc.stride(0) if inject else 0,
        shared.stride(0) if inject else 0,
        float(eps),
        ws + fold.state_off,
        ws + fold.ids_off,
        fold.ids_set,
        done_ptr,
        _timeout_cycles(),
        int(pf0_base),
        int(pf0_bytes),
        int(pf1_base),
        int(pf1_bytes),
        stream,
    )
    if close_cpp:
        fold.close(slots, local, None)
        post = torch.cuda.Event()
        post.record()
        fold.closer.wait_event(post)
        with torch.cuda.stream(fold.closer):
            _compile_epoch(dev.index)(ws + fold.state_off, _raw_stream(dev.index))
    elif not _inline_ep:
        _compile_epoch(dev.index)(ws + fold.state_off, stream)
    return (hc_out, normed) if inject else out
