# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Single-CTA top-8 routing and replica lookup for Ergo decode batches.

Each token warp picks experts in descending score order, with the lower ID
breaking ties. A final warp balances routes between adjacent owners while
the token warps compute their normalized weights. Two shared arrays hold
expert counts and local slots. A slot of 255 denotes a remote route.

Dynamic plans read a per-layer replica table instead of the fixed ring: entry `e` is
the slot of expert `e` on its owner's clockwise neighbor, or -1 when only the owner
holds it. Only replicated experts move. They also add each expert's tiles and the
peak rank load before and after balancing to a per-layer statistics row.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass

import cuda.bindings.driver as cuda
import cutlass
import cutlass.cute as cute
import torch
from cutlass import Float32, Int32, Int64, const_expr
from cutlass._mlir.dialects import llvm
from cutlass.cutlass_dsl import T, dsl_user_op
from cutlass.utils import SmemAllocator

from tensorrt_llm._torch.kernels.blackwell.utils import set_smem_carveout

EXPERTS = 256
TOP_K = 8
NCAND = 8
SENTINEL = 255
LOG2E = 1.4426950408889634
#: shared memory: counts [256] int32, slot table [256] int32
SMEM_BYTES = 2048
#: Statistics row of a dynamic plan: tiles per expert, then peak rank tiles before and after
#: balancing, total tiles and steps.
STATS_PEAK_BEFORE, STATS_PEAK_AFTER, STATS_TILES, STATS_STEPS = range(EXPERTS, EXPERTS + 4)
STATS_WORDS = EXPERTS + 4


def _asm(ret, args, text, cons, side, loc, ip):
    return llvm.inline_asm(
        ret,
        args,
        text,
        cons,
        has_side_effects=side,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )


def _i(x, loc, ip):
    return Int32(x).ir_value(loc=loc, ip=ip)


def _l(x, loc, ip):
    return Int64(x).ir_value(loc=loc, ip=ip)


def _f(x, loc, ip):
    return Float32(x).ir_value(loc=loc, ip=ip)


@dsl_user_op
def bar_sync(bid, nthreads, *, loc=None, ip=None) -> None:
    _asm(
        None,
        [_i(bid, loc, ip), _i(nthreads, loc, ip)],
        "bar.sync $0, $1;",
        "r,r,~{memory}",
        True,
        loc,
        ip,
    )


@dsl_user_op
def griddep_wait(*, loc=None, ip=None) -> None:
    _asm(None, [], "griddepcontrol.wait;", "~{memory}", True, loc, ip)


@dsl_user_op
def griddep_launch(*, loc=None, ip=None) -> None:
    _asm(None, [], "griddepcontrol.launch_dependents;", "~{memory}", True, loc, ip)


@dsl_user_op
def ld_g_cg_v4b32(addr, *, loc=None, ip=None):
    """L2-only 16-B load (the logits were written by the predecessor on other SMs)."""
    out = _asm(
        llvm.StructType.get_literal([T.i32()] * 4),
        [_l(addr, loc, ip)],
        "ld.global.cg.v4.b32 {$0, $1, $2, $3}, [$4];",
        "=r,=r,=r,=r,l,~{memory}",
        True,
        loc,
        ip,
    )
    return tuple(Int32(llvm.extractvalue(T.i32(), out, [i], loc=loc, ip=ip)) for i in range(4))


@dsl_user_op
def ld_g_nc_v4b32(addr, *, loc=None, ip=None):
    """Read-only 16-B load (the router bias: written once at weight load)."""
    out = _asm(
        llvm.StructType.get_literal([T.i32()] * 4),
        [_l(addr, loc, ip)],
        "ld.global.nc.v4.b32 {$0, $1, $2, $3}, [$4];",
        "=r,=r,=r,=r,l,~{memory}",
        True,
        loc,
        ip,
    )
    return tuple(Int32(llvm.extractvalue(T.i32(), out, [i], loc=loc, ip=ip)) for i in range(4))


@dsl_user_op
def st_g_s32(addr, v, *, loc=None, ip=None) -> None:
    _asm(
        None,
        [_l(addr, loc, ip), _i(v, loc, ip)],
        "st.global.s32 [$0], $1;",
        "l,r,~{memory}",
        True,
        loc,
        ip,
    )


@dsl_user_op
def st_g_v4b32(addr, a, b, c, d, *, loc=None, ip=None) -> None:
    _asm(
        None,
        [_l(addr, loc, ip), _i(a, loc, ip), _i(b, loc, ip), _i(c, loc, ip), _i(d, loc, ip)],
        "st.global.v4.b32 [$0], {$1, $2, $3, $4};",
        "l,r,r,r,r,~{memory}",
        True,
        loc,
        ip,
    )


@dsl_user_op
def st_g_f32(addr, v, *, loc=None, ip=None) -> None:
    _asm(
        None,
        [_l(addr, loc, ip), _f(v, loc, ip)],
        "st.global.f32 [$0], $1;",
        "l,f,~{memory}",
        True,
        loc,
        ip,
    )


@dsl_user_op
def st_s_s32(addr, v, *, loc=None, ip=None) -> None:
    _asm(
        None,
        [_i(addr, loc, ip), _i(v, loc, ip)],
        "st.shared.s32 [$0], $1;",
        "r,r,~{memory}",
        True,
        loc,
        ip,
    )


@dsl_user_op
def ld_s_s32(addr, *, loc=None, ip=None) -> Int32:
    return Int32(
        _asm(
            T.i32(), [_i(addr, loc, ip)], "ld.shared.s32 $0, [$1];", "=r,r,~{memory}", True, loc, ip
        )
    )


@dsl_user_op
def red_add_shared(addr, v, *, loc=None, ip=None) -> None:
    _asm(
        None,
        [_i(addr, loc, ip), _i(v, loc, ip)],
        "red.shared.add.u32 [$0], $1;",
        "r,r,~{memory}",
        True,
        loc,
        ip,
    )


@dsl_user_op
def red_add_global(addr, v, *, loc=None, ip=None) -> None:
    _asm(
        None,
        [_l(addr, loc, ip), _i(v, loc, ip)],
        "red.relaxed.gpu.global.add.u32 [$0], $1;",
        "l,r,~{memory}",
        True,
        loc,
        ip,
    )


@dsl_user_op
def red_release_add_global(addr, v, *, loc=None, ip=None) -> None:
    _asm(
        None,
        [_l(addr, loc, ip), _i(v, loc, ip)],
        "red.release.gpu.global.add.u32 [$0], $1;",
        "l,r,~{memory}",
        True,
        loc,
        ip,
    )


@dsl_user_op
def ld_acquire_s32(addr, *, loc=None, ip=None) -> Int32:
    return Int32(
        _asm(
            T.i32(),
            [_l(addr, loc, ip)],
            "ld.acquire.gpu.global.s32 $0, [$1];",
            "=r,l,~{memory}",
            True,
            loc,
            ip,
        )
    )


@dsl_user_op
def nanosleep(ns, *, loc=None, ip=None) -> None:
    _asm(None, [_i(ns, loc, ip)], "nanosleep.u32 $0;", "r,~{memory}", True, loc, ip)


@dsl_user_op
def bits_f32(x, *, loc=None, ip=None) -> Float32:
    return Float32(_asm(T.f32(), [_i(x, loc, ip)], "mov.b32 $0, $1;", "=f,r", False, loc, ip))


def _unary(op):
    @dsl_user_op
    def f(x, *, loc=None, ip=None) -> Float32:
        return Float32(_asm(T.f32(), [_f(x, loc, ip)], f"{op} $0, $1;", "=f,f", False, loc, ip))

    return f


def _binary(op):
    @dsl_user_op
    def f(a, b, *, loc=None, ip=None) -> Float32:
        return Float32(
            _asm(
                T.f32(),
                [_f(a, loc, ip), _f(b, loc, ip)],
                f"{op} $0, $1, $2;",
                "=f,f,f",
                False,
                loc,
                ip,
            )
        )

    return f


neg_f32 = _unary("neg.f32")
ex2_approx = _unary("ex2.approx.f32")  # no .ftz: Triton's fp32 exp lowering
max_f32 = _binary("max.f32")
mul_rn = _binary("mul.rn.f32")
add_rn = _binary("add.rn.f32")
div_rn = _binary("div.rn.f32")
div_full = _binary("div.full.f32")  # Triton's fp32 '/'


@dsl_user_op
def lt_i32(a, b, *, loc=None, ip=None) -> Int32:
    """1 if a < b else 0 (signed)."""
    return Int32(
        _asm(
            T.i32(),
            [_i(a, loc, ip), _i(b, loc, ip)],
            "{\n\t.reg .pred p;\n\tsetp.lt.s32 p, $1, $2;\n\tselp.s32 $0, 1, 0, p;\n\t}",
            "=r,r,r",
            False,
            loc,
            ip,
        )
    )


@dsl_user_op
def eq_i32(a, b, *, loc=None, ip=None) -> Int32:
    return Int32(
        _asm(
            T.i32(),
            [_i(a, loc, ip), _i(b, loc, ip)],
            "{\n\t.reg .pred p;\n\tsetp.eq.s32 p, $1, $2;\n\tselp.s32 $0, 1, 0, p;\n\t}",
            "=r,r,r",
            False,
            loc,
            ip,
        )
    )


@dsl_user_op
def sel_i32(p, a, b, *, loc=None, ip=None) -> Int32:
    """p != 0 ? a : b."""
    return Int32(
        _asm(
            T.i32(),
            [_i(p, loc, ip), _i(a, loc, ip), _i(b, loc, ip)],
            "{\n\t.reg .pred q;\n\tsetp.ne.s32 q, $1, 0;\n\tselp.b32 $0, $2, $3, q;\n\t}",
            "=r,r,r,r",
            False,
            loc,
            ip,
        )
    )


@dsl_user_op
def max_i32(a, b, *, loc=None, ip=None) -> Int32:
    return Int32(
        _asm(
            T.i32(),
            [_i(a, loc, ip), _i(b, loc, ip)],
            "max.s32 $0, $1, $2;",
            "=r,r,r",
            False,
            loc,
            ip,
        )
    )


@dsl_user_op
def min_i32(a, b, *, loc=None, ip=None) -> Int32:
    return Int32(
        _asm(
            T.i32(),
            [_i(a, loc, ip), _i(b, loc, ip)],
            "min.s32 $0, $1, $2;",
            "=r,r,r",
            False,
            loc,
            ip,
        )
    )


@dsl_user_op
def shr_s32(a, b, *, loc=None, ip=None) -> Int32:
    return Int32(
        _asm(
            T.i32(),
            [_i(a, loc, ip), _i(b, loc, ip)],
            "shr.s32 $0, $1, $2;",
            "=r,r,r",
            False,
            loc,
            ip,
        )
    )


@dsl_user_op
def shl_s32(a, b, *, loc=None, ip=None) -> Int32:
    return Int32(
        _asm(
            T.i32(),
            [_i(a, loc, ip), _i(b, loc, ip)],
            "shl.b32 $0, $1, $2;",
            "=r,r,r",
            False,
            loc,
            ip,
        )
    )


@dsl_user_op
def shfl_xor_i32(x, d, *, loc=None, ip=None) -> Int32:
    return Int32(
        _asm(
            T.i32(),
            [_i(x, loc, ip), _i(d, loc, ip)],
            "shfl.sync.bfly.b32 $0, $1, $2, 31, -1;",
            "=r,r,r",
            True,
            loc,
            ip,
        )
    )


@dsl_user_op
def shfl_idx_i32(x, src, *, loc=None, ip=None) -> Int32:
    return Int32(
        _asm(
            T.i32(),
            [_i(x, loc, ip), _i(src, loc, ip)],
            "shfl.sync.idx.b32 $0, $1, $2, 31, -1;",
            "=r,r,r",
            True,
            loc,
            ip,
        )
    )


@dsl_user_op
def shfl_idx_f32(x, src, *, loc=None, ip=None) -> Float32:
    return Float32(
        _asm(
            T.f32(),
            [_f(x, loc, ip), _i(src, loc, ip)],
            "shfl.sync.idx.b32 $0, $1, $2, 31, -1;",
            "=f,f,r",
            True,
            loc,
            ip,
        )
    )


@dsl_user_op
def shfl_xor_f32(x, d, *, loc=None, ip=None) -> Float32:
    return Float32(
        _asm(
            T.f32(),
            [_f(x, loc, ip), _i(d, loc, ip)],
            "shfl.sync.bfly.b32 $0, $1, $2, 31, -1;",
            "=f,f,r",
            True,
            loc,
            ip,
        )
    )


def _x(v, i, ty, loc, ip):
    return llvm.extractvalue(ty, v, [i], loc=loc, ip=ip)


@dsl_user_op
def mk_key(ranked, lo, *, loc=None, ip=None) -> Int64:
    """Key of a ranked score: both signed zeros -> +0, ordered = bits < 0 ? ~bits : bits ^ 0x80000000
    (as bits ^ ((bits >> 31) | 0x80000000)), key = (ordered << 32) | lo."""
    return Int64(
        _asm(
            T.i64(),
            [_f(ranked, loc, ip), _i(lo, loc, ip)],
            "{\n\t.reg .pred z;\n\t.reg .b32 b, m, t, o;\n\tmov.b32 b, $1;\n\tand.b32 m, b, 0x7fffffff;\n\t"
            "setp.eq.u32 z, m, 0;\n\tselp.b32 b, 0, b, z;\n\tshr.s32 t, b, 31;\n\tor.b32 t, t, 0x80000000;\n\t"
            "xor.b32 o, b, t;\n\tmov.b64 $0, {$2, o};\n\t}",
            "=l,f,r",
            False,
            loc,
            ip,
        )
    )


@dsl_user_op
def ce64(a, b, *, loc=None, ip=None):
    """Compare-exchange of two keys, descending (unsigned): -> (larger, smaller)."""
    ty = llvm.StructType.get_literal([T.i64(), T.i64()])
    v = _asm(
        ty,
        [_l(a, loc, ip), _l(b, loc, ip)],
        "{\n\t.reg .pred p;\n\tsetp.gt.u64 p, $3, $2;\n\tselp.b64 $0, $3, $2, p;\n\tselp.b64 $1, $2, $3, p;\n\t}",
        "=l,=l,l,l",
        False,
        loc,
        ip,
    )
    return Int64(_x(v, 0, T.i64(), loc, ip)), Int64(_x(v, 1, T.i64(), loc, ip))


@dsl_user_op
def round64(head, *, loc=None, ip=None):
    """One warp round on the lanes' head keys: -> (the best key's low word = 255 - id, 1 on the lane holding it)."""
    ty = llvm.StructType.get_literal([T.i32(), T.i32()])
    v = _asm(
        ty,
        [_l(head, loc, ip)],
        "{\n\t.reg .pred t, w;\n\t.reg .b32 lo, hi, mh, c;\n\tmov.b64 {lo, hi}, $2;\n\t"
        "redux.sync.max.u32 mh, hi, -1;\n\tsetp.eq.u32 t, hi, mh;\n\tselp.b32 c, lo, 0, t;\n\t"
        "redux.sync.max.u32 $0, c, -1;\n\tsetp.eq.and.u32 w, lo, $0, t;\n\tselp.u32 $1, 1, 0, w;\n\t}",
        "=r,=r,l",
        True,
        loc,
        ip,
    )
    return Int32(_x(v, 0, T.i32(), loc, ip)), Int32(_x(v, 1, T.i32(), loc, ip))


@dsl_user_op
def pop_keys(k, win, *, loc=None, ip=None):
    """win ? (k1, .., k7, 0) : k."""
    ty = llvm.StructType.get_literal([T.i64()] * 8)
    body = "".join(f"selp.b64 ${c}, ${9 + c}, ${8 + c}, p;\n\t" for c in range(7))
    v = _asm(
        ty,
        [_l(x, loc, ip) for x in k] + [_i(win, loc, ip)],
        "{\n\t.reg .pred p;\n\t.reg .b64 z;\n\tmov.b64 z, 0;\n\tsetp.ne.s32 p, $16, 0;\n\t"
        + body
        + "selp.b64 $7, z, $15, p;\n\t}",
        ",".join(["=l"] * 8 + ["l"] * 8 + ["r"]),
        False,
        loc,
        ip,
    )
    return [Int64(_x(v, c, T.i64(), loc, ip)) for c in range(8)]


_NET8 = (
    (0, 1),
    (2, 3),
    (4, 5),
    (6, 7),
    (0, 2),
    (1, 3),
    (4, 6),
    (5, 7),
    (1, 2),
    (5, 6),
    (0, 4),
    (1, 5),
    (2, 6),
    (3, 7),
    (2, 4),
    (3, 5),
    (1, 2),
    (3, 4),
    (5, 6),
)  # Batcher odd-even merge sort, n = 8


def _sigmoid(x):
    """Triton's `tl.sigmoid(x)` for fp32: 1 / (1 + exp(-x)), exp as ex2.approx(x * log2 e), '/' as div.full."""
    e = ex2_approx(mul_rn(neg_f32(x), Float32(LOG2E)))
    return div_full(Float32(1.0), add_rn(Float32(1.0), e))


def _sum_top8(p: Float32) -> Float32:
    """Match the Triton router's FP32 reduction tree in lanes 0 through 7."""
    total = add_rn(p, shfl_xor_f32(p, 1))
    total = add_rn(total, shfl_xor_f32(total, 4))
    return add_rn(total, shfl_xor_f32(total, 2))


def _ring_flow(
    pr: list[Int32], um: Int32, lane: Int32, ro: Int32, mv: list[Int32] | None = None
) -> tuple[Int32, Int32]:
    """Return the tile budget that owner ro can hand off and the peak load before moving; no
    owner hands off more than its movable tiles `mv` (all of `pr` by default)."""
    R = len(pr)
    if mv is None:
        mv = pr
    LGR = R.bit_length() - 1
    zero = Int32(0)
    tot = pr[0]
    pm = pr[0]
    for k in range(1, R):
        tot = tot + pr[k]
        pm = max_i32(pm, pr[k])
    lo = max_i32(shr_s32(tot + (R - 1), Int32(LGR)), um)  # (total + R - 1) // R, total >= 0
    cg = lane % NCAND  # this lane's candidate (lanes 8.. repeat lanes 0..7)
    num = (pm - lo - 4) * (cg - 3)
    q4 = shr_s32(
        num + (shr_s32(num, Int32(31)) & 3), Int32(2)
    )  # C-style num / 4 (rounds toward zero)
    lc = sel_i32(lt_i32(cg, Int32(4)), lo + cg, lo + 4 + q4)
    lc = min_i32(lc, max_i32(pm, lo))
    # RANKS Jacobi sweeps from zero, out = max(0, d[r] + out[r - 1]), d = P - L, in closed form: after n
    # sweeps out[r] = max(0, max over m = 1..n of the sum of d over the m ranks ending at r); n = RANKS by
    # log2(RANKS) doublings of (window sum, best prefix). Integers: the same values as the sweeps.
    sm = [pr[k] - lc for k in range(R)]
    bm = [pr[k] - lc for k in range(R)]
    wnd = 1
    for _st in range(LGR):
        bm = [max_i32(bm[k], sm[k] + bm[(k - wnd) % R]) for k in range(R)]
        sm = [sm[k] + sm[(k - wnd) % R] for k in range(R)]
        wnd *= 2
    fl = [max_i32(bm[k], zero) for k in range(R)]
    bad = lt_i32(mv[0], fl[0])
    for k in range(1, R):
        bad = bad | lt_i32(mv[k], fl[k])
    idx = sel_i32(bad, Int32(NCAND), cg)
    for dd in range(3):
        idx = min_i32(idx, shfl_xor_i32(idx, 1 << dd))
    found = lt_i32(idx, Int32(NCAND))
    src = min_i32(idx, Int32(NCAND - 1))
    outr = zero
    for k in range(R):
        sk = shfl_idx_i32(fl[k], src)
        outr = sel_i32(eq_i32(ro, Int32(k)), sk, outr)
    outr = sel_i32(found, outr, zero)
    return outr, pm


class _ReplicaRouter:
    """One CTA with interleaved token warps and one placement warp."""

    def __init__(self, ranks: int, tpw: int, warps: int, pdl: bool, dynamic: bool = False):
        assert ranks in (8, 16) and EXPERTS % ranks == 0
        assert tpw in (1, 2)
        self.ranks, self.tpw, self.pdl = ranks, tpw, pdl
        self.warps = warps
        self.dynamic = dynamic
        self.le = EXPERTS // ranks  # experts a rank (16 at TEP16)
        self.lpr = self.le // 8  # lanes a rank in the placement warp (2 at TEP16, 4 at TEP8)

    @cute.jit
    def __call__(
        self,
        logits: Int64,
        bias: Int64,
        ids: Int64,
        wts: Int64,
        idsx: Int64,
        table: Int64,
        stats: Int64,
        scale: Float32,
        num_tokens: Int32,
        rank: Int32,
        nt_log2: Int32,
        stream: cuda.CUstream,
    ) -> None:
        self.kernel(
            logits, bias, ids, wts, idsx, table, stats, scale, num_tokens, rank, nt_log2
        ).launch(
            grid=[1, 1, 1],
            block=[(self.warps + 1) * 32, 1, 1],
            smem=SMEM_BYTES + 128,
            stream=stream,
            use_pdl=self.pdl,
        )

    @cute.kernel
    def kernel(
        self,
        logits: Int64,
        bias: Int64,
        ids: Int64,
        wts: Int64,
        idsx: Int64,
        table: Int64,
        stats: Int64,
        scale: Float32,
        num_tokens: Int32,
        rank: Int32,
        nt_log2: Int32,
    ) -> None:
        tid_, _, _ = cute.arch.thread_idx()
        tid = Int32(tid_)
        w = tid // 32
        lane = tid % 32
        nwarps = Int32(self.warps)
        nthr = (nwarps + 1) * 32
        TPW: cutlass.Constexpr = self.tpw
        R: cutlass.Constexpr = self.ranks
        LE: cutlass.Constexpr = self.le
        LPR: cutlass.Constexpr = self.lpr
        zero = Int32(0)
        smem = SmemAllocator()
        buf = smem.allocate(SMEM_BYTES, 128)
        base = Int32(buf.toint())
        cnt = base
        slot_s = base + 1024
        placement_warp = w == nwarps

        # before the wait: the placement warp zeroes the counts; the token warps load their lanes' 8 router biases
        if placement_warp:
            for c in cutlass.range_constexpr(8):
                st_s_s32(cnt + 4 * (8 * lane + c), zero)
        b0, b1, b2, b3 = ld_g_nc_v4b32(bias + Int64(32) * Int64(lane))
        b4, b5, b6, b7 = ld_g_nc_v4b32(bias + Int64(32) * Int64(lane) + 16)
        bw = [b0, b1, b2, b3, b4, b5, b6, b7]
        # The replica slots of this lane's eight experts (host updates precede the graph replay).
        rs = []
        if const_expr(self.dynamic):
            t0, t1, t2, t3 = ld_g_cg_v4b32(table + Int64(32) * Int64(lane))
            t4, t5, t6, t7 = ld_g_cg_v4b32(table + Int64(32) * Int64(lane) + 16)
            rs = [t0, t1, t2, t3, t4, t5, t6, t7]
            # Only this layer's launch of the previous step wrote its statistics row, so the
            # placement warp adds with plain loads and stores: atomics would delay grid completion.
            tiles_lo = ld_g_cg_v4b32(stats + Int64(32) * Int64(lane))
            tiles_hi = ld_g_cg_v4b32(stats + Int64(32) * Int64(lane) + 16)
            summary = ld_g_cg_v4b32(stats + Int64(4 * STATS_PEAK_BEFORE))
        bar_sync(1, nthr)
        if const_expr(self.pdl):
            griddep_wait()
            griddep_launch()

        # this warp's tokens' logits (the placement warp's slots are past T: it reads row 0 and stores nothing)
        toks = []
        valid = []
        raw = []
        for j in cutlass.range_constexpr(TPW):
            t = w + nwarps * j
            v = lt_i32(t, num_tokens)
            tr = sel_i32(v, t, zero)  # an idle slot reads row 0 (always present) and stores nothing
            row = logits + Int64(4) * (Int64(tr) * EXPERTS + Int64(8 * lane))
            la = ld_g_cg_v4b32(row)
            lb = ld_g_cg_v4b32(row + 16)
            toks.append(t)
            valid.append(v)
            raw.append(list(la) + list(lb))
        mine = [zero for _ in range(TPW)]
        if w < nwarps:
            # route this warp's tokens: keys, lane sort, 8 redux rounds; ids + counts
            keys = []
            for j in cutlass.range_constexpr(TPW):
                kj = []
                for c in cutlass.range_constexpr(8):
                    # ranked = score + bias; both signed zeros sort as +0 (`tl.where(ranked == 0.0, 0.0, ranked)`)
                    ranked = add_rn(_sigmoid(bits_f32(raw[j][c])), bits_f32(bw[c]))
                    kj.append(
                        mk_key(ranked, Int32(255 - c) - 8 * lane)
                    )  # lo = 255 - expert, expert = 8 lane + c
                for a_, b_ in _NET8:
                    kj[a_], kj[b_] = ce64(kj[a_], kj[b_])
                keys.append(kj)
            for r in cutlass.range_constexpr(TOP_K):
                for j in cutlass.range_constexpr(TPW):
                    ml, win = round64(keys[j][0])
                    mine[j] = sel_i32(eq_i32(lane, Int32(r)), Int32(255) - ml, mine[j])
                    if const_expr(r < TOP_K - 1):
                        keys[j] = pop_keys(keys[j], win)
            for j in cutlass.range_constexpr(TPW):
                if (valid[j] & lt_i32(lane, Int32(TOP_K))) != zero:
                    st_g_s32(ids + Int64(4) * Int64(toks[j] * TOP_K + lane), mine[j])
                    red_add_shared(cnt + 4 * mine[j], 1)
        bar_sync(1, nthr)

        if w < nwarps:
            # the weights (beside the placement warp): lane k < 8 recomputes pick k's score from its logit (shuffled
            # from the owning lane: the same ops on the same input as the key's, so `tl.gather(scores, ids)`'s bits)
            for j in cutlass.range_constexpr(TPW):
                src = mine[j] // 8
                cc = mine[j] % 8
                xk = shfl_idx_i32(raw[j][0], src)
                for c in cutlass.range_constexpr(1, 8):
                    xk = sel_i32(eq_i32(cc, Int32(c)), shfl_idx_i32(raw[j][c], src), xk)
                logit = bits_f32(xk)
                my_p = _sigmoid(logit)
                psum = _sum_top8(my_p)
                # Only lanes 0 through 7 hold picks. All lanes must enter the shuffles together.
                if shfl_idx_f32(psum, 0) < Float32(1.1754943508222875e-38):
                    # At this magnitude log(sigmoid(x)) rounds to x in FP32.
                    peak = max_f32(logit, shfl_xor_f32(logit, 1))
                    peak = max_f32(peak, shfl_xor_f32(peak, 2))
                    peak = max_f32(peak, shfl_xor_f32(peak, 4))
                    my_p = ex2_approx(mul_rn(add_rn(logit, neg_f32(peak)), Float32(LOG2E)))
                    psum = _sum_top8(my_p)
                wv = mul_rn(div_rn(my_p, psum), scale)
                if (valid[j] & lt_i32(lane, Int32(TOP_K))) != zero:
                    st_g_f32(wts + Int64(4) * Int64(toks[j] * TOP_K + lane), wv)
        else:
            # The placement warp handles eight consecutive experts per lane.
            u = []
            for c in cutlass.range_constexpr(8):
                cv = ld_s_s32(cnt + 4 * (8 * lane + c))
                # (counts + n_tile - 1) // n_tile, n_tile = 2 ** nt_log2, counts >= 0
                u.append(shr_s32(cv + shl_s32(Int32(1), nt_log2) - 1, nt_log2))
            # Tiles an owner may hand to its clockwise neighbor: those of replicated experts.
            mv = u
            if const_expr(self.dynamic):
                mv = [sel_i32(lt_i32(rs[c], zero), zero, u[c]) for c in range(8)]
            ploc = u[0]
            mloc = mv[0]
            umx = u[0]
            for c in cutlass.range_constexpr(1, 8):
                ploc = ploc + u[c]
                mloc = mloc + mv[c]
                umx = max_i32(umx, u[c])
            pg = ploc + shfl_xor_i32(ploc, 1)  # P of rank lane // LPR
            if const_expr(LPR == 4):
                pg = pg + shfl_xor_i32(pg, 2)
            pr = []
            for k in cutlass.range_constexpr(R):
                pr.append(shfl_idx_i32(pg, k * LPR))  # P of rank k
            mg = pg
            mr = pr
            if const_expr(self.dynamic):
                mg = mloc + shfl_xor_i32(mloc, 1)
                if const_expr(LPR == 4):
                    mg = mg + shfl_xor_i32(mg, 2)
                mr = [shfl_idx_i32(mg, k * LPR) for k in range(R)]
            um = umx
            for dd in cutlass.range_constexpr(5):
                um = max_i32(um, shfl_xor_i32(um, 16 >> dd))
            ro = lane // LPR
            outr, peak = _ring_flow(pr, um, lane, ro, mr)
            hpos = lane % LPR
            ex = zero
            for dl in cutlass.range_constexpr(1, LPR):
                vv = shfl_idx_i32(mloc, max_i32(lane - dl, zero))
                ex = ex + sel_i32(lt_i32(Int32(dl - 1), hpos), vv, zero)
            left = (rank + (R - 1)) % R
            acc = ex
            out = zero
            for c in cutlass.range_constexpr(8):
                acc = acc + mv[c]
                suffix = mg - acc + mv[c]
                moved = lt_i32(zero, mv[c]) & (1 - lt_i32(outr, suffix))
                e = 8 * lane + c
                own = eq_i32(ro, rank) & (1 - moved)
                rep = moved & eq_i32(ro, left)
                replica = LE + e - LE * left
                if const_expr(self.dynamic):
                    replica = rs[c]
                    out = out + moved * u[c]
                sl = sel_i32(own, e - LE * rank, sel_i32(rep, replica, Int32(-1)))
                st_s_s32(slot_s + 4 * e, sl)
            if const_expr(self.dynamic):
                # Peak rank tiles after the handoff: each rank keeps P - out and gains its left neighbor's out.
                out = out + shfl_xor_i32(out, 1)
                if const_expr(LPR == 4):
                    out = out + shfl_xor_i32(out, 2)
                after = pg - out + shfl_idx_i32(out, ((ro + (R - 1)) % R) * LPR)
                total = pr[0]
                for k in cutlass.range_constexpr(1, R):
                    total = total + pr[k]
                for dd in cutlass.range_constexpr(5):
                    after = max_i32(after, shfl_xor_i32(after, 16 >> dd))
                lane_stats = stats + Int64(32) * Int64(lane)
                st_g_v4b32(lane_stats, *[tiles_lo[c] + u[c] for c in range(4)])
                st_g_v4b32(lane_stats + 16, *[tiles_hi[c] + u[4 + c] for c in range(4)])
                if lane == zero:
                    st_g_v4b32(
                        stats + Int64(4 * STATS_PEAK_BEFORE),
                        summary[0] + peak,
                        summary[1] + after,
                        summary[2] + total,
                        summary[3] + 1,
                    )
        bar_sync(1, nthr)

        # each route's slot on this rank (SENTINEL: another rank's)
        if w < nwarps:
            for j in cutlass.range_constexpr(TPW):
                if (valid[j] & lt_i32(lane, Int32(TOP_K))) != zero:
                    sv = ld_s_s32(slot_s + 4 * mine[j])
                    st_g_s32(
                        idsx + Int64(4) * Int64(toks[j] * TOP_K + lane),
                        sel_i32(lt_i32(sv, zero), Int32(SENTINEL), sv),
                    )


_ReplicaRouter.kernel.set_name_prefix(
    _ReplicaRouter.__name__, remove_cutlass_symbol=True, keep_mangled_name=False
)


def _compile(ranks: int, tpw: int, warps: int, pdl: bool, dynamic: bool) -> Callable:
    kernel = _ReplicaRouter(ranks, tpw, warps, pdl, dynamic)
    z = Int64(0)
    stream = cuda.CUstream(torch.cuda.current_stream().cuda_stream)
    return cute.compile(
        kernel, z, z, z, z, z, z, z, Float32(1.0), Int32(1), Int32(0), Int32(3), stream
    )


def _check_table(table: torch.Tensor | None, stats: torch.Tensor | None, dynamic: bool) -> None:
    if not dynamic:
        if table is not None or stats is not None:
            raise ValueError("A fixed-ring plan takes no replica table")
        return
    if (
        table is None
        or stats is None
        or table.shape != (EXPERTS,)
        or stats.shape != (STATS_WORDS,)
        or table.dtype != torch.int32
        or stats.dtype != torch.int32
        or not table.is_contiguous()
        or not stats.is_contiguous()
        or table.data_ptr() % 16
        or stats.data_ptr() % 16
    ):
        raise ValueError("A dynamic plan needs a 16-byte aligned int32 table and statistics row")


@dataclass(frozen=True)
class ReplicaRouterPlan:
    """Build outside capture. Each token warp handles one or two interleaved rows."""

    ranks: int
    single: Callable
    verify: Callable
    pair: Callable
    dynamic: bool = False

    @classmethod
    def build(
        cls, device: torch.device, ranks: int, pdl: bool, dynamic: bool = False
    ) -> "ReplicaRouterPlan":
        with torch.cuda.device(device):
            if ranks not in (8, 16) or torch.cuda.get_device_capability() != (10, 3):
                raise ValueError("Replica router requires SM103 and EP8 or EP16")
            if torch.cuda.is_current_stream_capturing():
                raise RuntimeError("Prepare replica routing before CUDA graph capture")
            return cls(
                ranks,
                _compile(ranks, 1, 1, pdl, dynamic),
                _compile(ranks, 1, 9, pdl, dynamic),
                _compile(ranks, 2, 18, pdl, dynamic),
                dynamic,
            )

    def run(
        self,
        logits: torch.Tensor,
        bias: torch.Tensor,
        scale: float,
        rank: int,
        table: torch.Tensor | None = None,
        stats: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        _check_table(table, stats, self.dynamic)
        tokens = logits.shape[0]
        # The common one-token and nine-token launches need no inactive token warps.
        # A fixed two-row program covers the remaining verification batches up to 36 rows.
        fn = self.single if tokens == 1 else self.verify if tokens <= 9 else self.pair
        ids = torch.empty((tokens, TOP_K), device=logits.device, dtype=torch.int32)
        weights = torch.empty_like(ids, dtype=torch.float32)
        slots = torch.empty_like(ids)
        stream = cuda.CUstream(torch.cuda.current_stream().cuda_stream)
        fn(
            Int64(logits.data_ptr()),
            Int64(bias.data_ptr()),
            Int64(ids.data_ptr()),
            Int64(weights.data_ptr()),
            Int64(slots.data_ptr()),
            Int64(table.data_ptr() if table is not None else 0),
            Int64(stats.data_ptr() if stats is not None else 0),
            Float32(scale),
            Int32(tokens),
            Int32(rank),
            Int32(3),
            stream,
        )
        return slots, weights


@dsl_user_op
def _load_id(addr, *, loc=None, ip=None) -> Int32:
    return Int32(
        _asm(
            T.i32(),
            [_l(addr, loc, ip)],
            "ld.global.cg.s32 $0, [$1];",
            "=r,l,~{memory}",
            True,
            loc,
            ip,
        )
    )


#: Threads of the balanced slot assignment; each thread holds up to `_BALANCE_ROUNDS` routes.
_BALANCE_THREADS = 768
_BALANCE_ROUNDS = 2
#: The most routes one balanced slot assignment takes (192 tokens).
BALANCE_ROUTES = _BALANCE_THREADS * _BALANCE_ROUNDS


class _BalancedSlots:
    """One CTA per verification batch. Every rank computes the same eight transfer masks."""

    def __init__(self, dynamic: bool = False, on_ready: bool = False):
        self.dynamic = dynamic
        # Start on `expected` release-adds to `ready` from the routing CTAs; wait for their whole
        # grid only before storing the slots.
        self.on_ready = on_ready
        # Histogram and owner totals, maxima and masks; dynamic plans add movable totals and the table.
        self.words = EXPERTS + 24 + (8 + EXPERTS if dynamic else 0)

    @cute.jit
    def __call__(
        self,
        ids: Int64,
        out: Int64,
        table: Int64,
        stats: Int64,
        routes: Int32,
        rank: Int32,
        tile: Int32,
        ready: Int64,
        expected: Int32,
        stream: cuda.CUstream,
    ) -> None:
        self.kernel(ids, out, table, stats, routes, rank, tile, ready, expected).launch(
            grid=(1, 1, 1),
            block=(_BALANCE_THREADS, 1, 1),
            smem=max(SMEM_BYTES, 4 * self.words + 128),
            stream=stream,
            use_pdl=True,
        )

    @cute.kernel
    def kernel(
        self,
        ids: Int64,
        out: Int64,
        table: Int64,
        stats: Int64,
        routes: Int32,
        rank: Int32,
        tile: Int32,
        ready: Int64,
        expected: Int32,
    ) -> None:
        t, _, _ = cute.arch.thread_idx()
        tid = Int32(t)
        lane, warp = tid % 32, tid // 32
        zero = Int32(0)
        smem = SmemAllocator()
        # 256 histogram entries, followed by each owner's total, maximum and mask.
        buf = smem.allocate(4 * self.words, 128)
        counts = Int32(buf.toint())
        totals = counts + 4 * EXPERTS
        peaks = totals + 32
        masks = peaks + 32
        mtotals = masks + 32
        tab = mtotals + 32
        if tid < EXPERTS:
            st_s_s32(counts + 4 * tid, zero)
            if const_expr(self.dynamic):
                st_s_s32(tab + 4 * tid, _load_id(table + Int64(tid) * 4))
        if const_expr(self.on_ready):
            griddep_launch()
            if tid == 0:
                count = ld_acquire_s32(ready)
                while count < expected:
                    nanosleep(32)
                    count = ld_acquire_s32(ready)
                # The next routing launch counts only after this grid ends.
                st_g_s32(ready, zero)
        else:
            griddep_wait()
            griddep_launch()
        cute.arch.sync_threads()
        # Thread t holds routes t, t + 768, ...
        experts = []
        for k in cutlass.range_constexpr(_BALANCE_ROUNDS):
            route = tid + Int32(k * _BALANCE_THREADS)
            expert = zero
            if route < routes:
                expert = _load_id(ids + Int64(route) * 4)
                if (expert >= 0) & (expert < EXPERTS):
                    red_add_shared(counts + 4 * expert, 1)
            experts.append(expert)
        cute.arch.sync_threads()

        # Warp r owns 32 experts. Round each expert's route count up to whole tiles.
        if tid < EXPERTS:
            units = (ld_s_s32(counts + 4 * tid) + tile - 1) // tile
            st_s_s32(counts + 4 * tid, units)
            total, peak = units, units
            movable = units
            if const_expr(self.dynamic):
                movable = sel_i32(lt_i32(ld_s_s32(tab + 4 * tid), zero), zero, units)
                if lt_i32(zero, units) != zero:
                    red_add_global(stats + Int64(4) * Int64(tid), units)
            for k in cutlass.range_constexpr(5):
                total = total + shfl_xor_i32(total, 1 << k)
                peak = max_i32(peak, shfl_xor_i32(peak, 1 << k))
                if const_expr(self.dynamic):
                    movable = movable + shfl_xor_i32(movable, 1 << k)
            if lane == 0:
                st_s_s32(totals + 4 * warp, total)
                st_s_s32(peaks + 4 * warp, peak)
                if const_expr(self.dynamic):
                    st_s_s32(mtotals + 4 * warp, movable)
        cute.arch.sync_threads()

        if warp == 0:
            loads = [ld_s_s32(totals + 4 * r) for r in range(8)]
            movable_loads = loads
            if const_expr(self.dynamic):
                movable_loads = [ld_s_s32(mtotals + 4 * r) for r in range(8)]
            largest = zero
            for r in cutlass.range_constexpr(8):
                largest = max_i32(largest, ld_s_s32(peaks + 4 * r))
            budget, old_peak = _ring_flow(loads, largest, lane, lane, movable_loads)
            mask, moved = zero, zero
            if lane < 8:
                # First fit in descending local ID order. Skip an expert that does not fit.
                for i in cutlass.range_constexpr(32):
                    j = 31 - i
                    cost = ld_s_s32(counts + 4 * (32 * lane + j))
                    take = lt_i32(zero, cost) & (1 - lt_i32(budget, cost))
                    if const_expr(self.dynamic):
                        take = take & (1 - lt_i32(ld_s_s32(tab + 4 * (32 * lane + j)), zero))
                    bit = Int32(-2147483648) if i == 0 else Int32(1 << j)
                    mask = mask | sel_i32(take, bit, zero)
                    budget = budget - take * cost
                    moved = moved + take * cost
            incoming = shfl_idx_i32(moved, (lane + 7) % 8)
            new_peak = zero
            if lane < 8:
                new_peak = ld_s_s32(totals + 4 * lane) - moved + incoming
            for k in cutlass.range_constexpr(5):
                new_peak = max_i32(new_peak, shfl_xor_i32(new_peak, 1 << k))
            improved = lt_i32(new_peak, old_peak)
            if lane < 8:
                # All lanes discard their transfers if the realized peak did not improve.
                st_s_s32(masks + 4 * lane, sel_i32(improved, mask, zero))
            if const_expr(self.dynamic):
                if lane == 0:
                    total = loads[0]
                    for r in cutlass.range_constexpr(1, 8):
                        total = total + loads[r]
                    red_add_global(stats + Int64(4 * STATS_PEAK_BEFORE), old_peak)
                    red_add_global(
                        stats + Int64(4 * STATS_PEAK_AFTER), sel_i32(improved, new_peak, old_peak)
                    )
                    red_add_global(stats + Int64(4 * STATS_TILES), total)
                    red_add_global(stats + Int64(4 * STATS_STEPS), Int32(1))
        cute.arch.sync_threads()

        if const_expr(self.on_ready):
            # `out` may reuse memory the routing grid still reads; the experts read its other outputs.
            griddep_wait()
        for k in cutlass.range_constexpr(_BALANCE_ROUNDS):
            route = tid + Int32(k * _BALANCE_THREADS)
            expert = experts[k]
            if route < routes:
                slot = Int32(SENTINEL)
                if (expert >= 0) & (expert < EXPERTS):
                    owner, local = expert // 32, expert % 32
                    transfer = shr_s32(ld_s_s32(masks + 4 * owner), local) & 1
                    if (owner + transfer) % 8 == rank:
                        if const_expr(self.dynamic):
                            slot = sel_i32(transfer, ld_s_s32(tab + 4 * expert), local)
                        else:
                            slot = local + transfer * 32
                st_g_s32(out + Int64(route) * 4, slot)


_BalancedSlots.kernel.set_name_prefix(
    _BalancedSlots.__name__, remove_cutlass_symbol=True, keep_mangled_name=False
)


@dataclass(frozen=True)
class BalancedSlotPlan:
    """Compile on the paged TP8 decoder before graph capture."""

    launch: Callable
    # The variant that starts on a routing launch's ready count (`run(ready=...)`).
    ready_launch: Callable
    dynamic: bool = False

    @classmethod
    def build(cls, device: torch.device, dynamic: bool = False) -> "BalancedSlotPlan":
        """Use the full shared-memory carveout: an SM takes CTAs of the cooperative routed-expert
        grid that follows beside the balancer's CTA only if the balancer uses that carveout too."""
        with torch.cuda.device(device):
            stream = cuda.CUstream(torch.cuda.current_stream().cuda_stream)
            z = Int64(0)

            def compile_(on_ready: bool) -> Callable:
                launch = cute.compile(
                    _BalancedSlots(dynamic, on_ready),
                    *(z, z, z, z, Int32(1), Int32(0), Int32(16), z, Int32(0)),
                    stream,
                )
                set_smem_carveout(launch, 100)
                return launch

            return cls(compile_(False), compile_(True), dynamic)

    def run(
        self,
        ids: torch.Tensor,
        rank: int,
        table: torch.Tensor | None = None,
        stats: torch.Tensor | None = None,
        tile: int = 16,
        ready: tuple[torch.Tensor, int] | None = None,
    ) -> torch.Tensor:
        """`ready`: the routing launch's counter and its routing CTAs, which wrote `ids`."""
        _check_table(table, stats, self.dynamic)
        if ids.numel() > BALANCE_ROUTES:
            raise ValueError(f"Balanced slot assignment takes up to {BALANCE_ROUTES} routes")
        counter, expected = ready if ready is not None else (None, 0)
        slots = torch.empty_like(ids)
        (self.launch if ready is None else self.ready_launch)(
            Int64(ids.data_ptr()),
            Int64(slots.data_ptr()),
            Int64(table.data_ptr() if table is not None else 0),
            Int64(stats.data_ptr() if stats is not None else 0),
            Int32(ids.numel()),
            Int32(rank),
            Int32(tile),
            Int64(counter.data_ptr() if counter is not None else 0),
            Int32(expected),
            cuda.CUstream(torch.cuda.current_stream().cuda_stream),
        )
        return slots
