# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Tensor-parallel BF16 sums with an FP32 residual join on SM103.

Each CTA cycles through three regions: publish in the current region, clear the one two
steps ahead, and wait for every peer before advancing. One-shot transport broadcasts each
partial; two-shot transport assigns each column tile to an owner that broadcasts its sum.
A model's invocations must be ordered on device, in the same sequence on every rank.
"""

import cuda.bindings.driver as cuda
import cutlass
import cutlass.cute as cute
import cutlass.utils
from cutlass import Float32, Int32, Int64, const_expr
from cutlass._mlir.dialects import llvm
from cutlass.cutlass_dsl import T, dsl_user_op

from tensorrt_llm._torch.kernels.blackwell import mnnvl_allreduce_norm as _m
from tensorrt_llm._torch.kernels.blackwell import mnnvl_slot_allreduce_norm as _s
from tensorrt_llm._torch.kernels.blackwell.utils import (
    griddepcontrol_launch_dependents,
    griddepcontrol_wait,
)

HIDDEN = 8192
CTAS = 8
VEC = 8
THREADS = HIDDEN // VEC // CTAS
WARPS = THREADS // 32
TOPK = 8
STATE_STRIDE = 128
SPIN_NS = 30_000_000_000
NEG0 = -2147483648
KIND_ATTN = 0
KIND_MOE = 1

_add, _mul, _fma, _div_rn, _rsqrt = _m._add, _m._mul, _m._fma, _m._div_rn, _m._rsqrt
_lo, _hi, _pack_bf16, _sanitize, _e4m3x2 = _m._lo, _m._hi, _m._pack_bf16, _m._sanitize, _m._e4m3x2
_ld_v4, _ld_volatile_v4, _st_v4, _st_v2 = _m._ld_v4, _m._ld_volatile_v4, _m._st_v4, _m._st_v2
_ld_s32, _ld_s64, _st_s32 = _m._ld_s32, _m._ld_s64, _m._st_s32
_shfl_bfly, _smem_addr = _m._shfl_bfly, _m._smem_addr
_st_shared_f32, _ld_shared_f32, _cluster_sync = (
    _m._st_shared_f32,
    _m._ld_shared_f32,
    _m._cluster_sync,
)
_ld_cg_s32, _mbar_init, _mbar_expect_tx = _s._ld_cg_s32, _s._mbar_init, _s._mbar_expect_tx
_mbar_try_wait, _st_async_f32, _tree_sum_smem = (
    _s._mbar_try_wait,
    _s._st_async_f32,
    _s._tree_sum_smem,
)


def _asm(res, operands, text, constraints, side=True, *, loc=None, ip=None):
    return llvm.inline_asm(
        res,
        operands,
        text,
        constraints,
        has_side_effects=side,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )


@dsl_user_op
def as_f32(w: Int32, *, loc=None, ip=None) -> Float32:
    return Float32(
        _asm(
            T.f32(),
            [Int32(w).ir_value(loc=loc, ip=ip)],
            "mov.b32 $0, $1;",
            "=f,r",
            False,
            loc=loc,
            ip=ip,
        )
    )


@dsl_user_op
def as_i32(x: Float32, *, loc=None, ip=None) -> Int32:
    return Int32(
        _asm(
            T.i32(),
            [Float32(x).ir_value(loc=loc, ip=ip)],
            "mov.b32 $0, $1;",
            "=r,f",
            False,
            loc=loc,
            ip=ip,
        )
    )


@dsl_user_op
def fmax(a: Float32, b: Float32, *, loc=None, ip=None) -> Float32:
    return Float32(
        _asm(
            T.f32(),
            [Float32(a).ir_value(loc=loc, ip=ip), Float32(b).ir_value(loc=loc, ip=ip)],
            "max.f32 $0, $1, $2;",
            "=f,f,f",
            False,
            loc=loc,
            ip=ip,
        )
    )


@dsl_user_op
def fabs(a: Float32, *, loc=None, ip=None) -> Float32:
    return Float32(
        _asm(
            T.f32(),
            [Float32(a).ir_value(loc=loc, ip=ip)],
            "abs.f32 $0, $1;",
            "=f,f",
            False,
            loc=loc,
            ip=ip,
        )
    )


@dsl_user_op
def clamp448(a: Float32, *, loc=None, ip=None) -> Float32:
    """``tl.maximum(tl.minimum(q, 448.0), -448.0)``."""
    return Float32(
        _asm(
            T.f32(),
            [Float32(a).ir_value(loc=loc, ip=ip)],
            "{\n\t.reg .f32 t;\n\tmin.f32 t, $1, 0f43E00000;\n\tmax.f32 $0, t, 0fC3E00000;\n\t}",
            "=f,f",
            False,
            loc=loc,
            ip=ip,
        )
    )


@dsl_user_op
def mxfp8_scale(vmax: Float32, *, loc=None, ip=None) -> Int32:
    """FlashInfer's block scale code of a block max: ``ue8m0_round_up(mul.rn(vmax, rcp.approx.ftz(448)))``
    (linear UE8M0 scales), an int32 in [0, 254]."""
    return Int32(
        _asm(
            T.i32(),
            [Float32(vmax).ir_value(loc=loc, ip=ip)],
            "{\n\t.reg .f32 r, sf;\n\t.reg .b32 b, e, mn, nr, sb;\n\t.reg .pred pm, ps, pz;\n\t"
            "rcp.approx.ftz.f32 r, 0f43E00000;\n\tmul.rn.f32 sf, $1, r;\n\tmov.b32 b, sf;\n\t"
            "shr.u32 e, b, 23;\n\tand.b32 e, e, 255;\n\tand.b32 mn, b, 8388607;\n\t"
            "setp.ne.u32 pm, mn, 0;\n\tselp.u32 nr, 1, 0, pm;\n\tadd.u32 nr, e, nr;\n\tmin.u32 nr, nr, 254;\n\t"
            "setp.gt.u32 ps, mn, 4194304;\n\tselp.u32 sb, 1, 0, ps;\n\tsetp.eq.u32 pz, e, 0;\n\t"
            "selp.u32 $0, sb, nr, pz;\n\t}",
            "=r,f",
            False,
            loc=loc,
            ip=ip,
        )
    )


@dsl_user_op
def mxfp8_inv(code: Int32, *, loc=None, ip=None) -> Float32:
    """``ue8m0_inverse_scale``: ``2^(127 - code)``, 0.0 for code 0."""
    return Float32(
        _asm(
            T.f32(),
            [Int32(code).ir_value(loc=loc, ip=ip)],
            "{\n\t.reg .b32 t;\n\t.reg .pred p;\n\tsub.s32 t, 254, $1;\n\tmax.s32 t, t, 0;\n\tshl.b32 t, t, 23;\n\t"
            "setp.eq.s32 p, $1, 0;\n\tselp.b32 t, 0, t, p;\n\tmov.b32 $0, t;\n\t}",
            "=f,r",
            False,
            loc=loc,
            ip=ip,
        )
    )


@dsl_user_op
def st_u8(addr: Int64, value: Int32, *, loc=None, ip=None) -> None:
    _asm(
        None,
        [Int64(addr).ir_value(loc=loc, ip=ip), Int32(value).ir_value(loc=loc, ip=ip)],
        "{\n\t.reg .b16 h;\n\tcvt.u16.u32 h, $1;\n\tst.global.u8 [$0], h;\n\t}",
        "l,r,~{memory}",
        loc=loc,
        ip=ip,
    )


@dsl_user_op
def globaltimer(*, loc=None, ip=None) -> Int64:
    return Int64(_asm(T.i64(), [], "mov.u64 $0, %globaltimer;", "=l", loc=loc, ip=ip))


@dsl_user_op
def trap(*, loc=None, ip=None) -> None:
    _asm(None, [], "membar.sys;\n\ttrap;", "", loc=loc, ip=ip)


def ld8f(addr):
    """Eight FP32 at a 16-byte aligned address."""
    a = _ld_v4(addr)
    b = _ld_v4(addr + Int64(16))
    return [as_f32(w) for w in a] + [as_f32(w) for w in b]


def st8f(addr, v):
    _st_v4(addr, as_i32(v[0]), as_i32(v[1]), as_i32(v[2]), as_i32(v[3]))
    _st_v4(addr + Int64(16), as_i32(v[4]), as_i32(v[5]), as_i32(v[6]), as_i32(v[7]))


def unpack8(words):
    out = []
    for w in words:
        out.append(_lo(w))
        out.append(_hi(w))
    return out


def pack8(v):
    return [_pack_bf16(v[2 * i], v[2 * i + 1]) for i in range(4)]


def sumsq(v):
    """Sum of squares of this thread's elements in element order (FMA chain from +0.0)."""
    acc = Float32(0.0)
    for e in range(len(v)):
        acc = _fma(v[e], v[e], acc)
    return acc


def absmax(v):
    m = fabs(v[0])
    for e in range(1, len(v)):
        m = fmax(m, fabs(v[e]))
    return m


def warp_sum(v):
    for k in range(5):
        v = _add(v, _shfl_bfly(v, Int32(16 >> k)))
    return v


class ErgoCollectiveResidualKernel:
    """Exchange rank partials and join the FP32 residual, one eight-CTA cluster per token."""

    def __init__(
        self,
        kind: int,
        two_shot: bool,
        fold: bool,
        quant: bool,
        eps: float,
        region_bytes: int,
        scatter_bytes: int,
        local_offset: int,
        local_experts: int,
        ranks: int,
        sum_out: bool = False,
        enable_pdl: bool = False,
    ):
        assert ranks in (CTAS, 2 * CTAS)
        self.ranks = ranks
        self.kind = kind
        self.nr = 1 if kind == KIND_ATTN else 2
        self.nph = 2 if kind == KIND_ATTN else 3
        self.two_shot = two_shot
        self.fold = fold
        self.quant = quant
        self.eps = eps
        self.region_bytes = region_bytes
        self.scatter_bytes = scatter_bytes
        self.local_offset = local_offset
        self.local_experts = local_experts
        self.sum_out = sum_out
        self.use_pdl = enable_pdl and ranks == 16 and two_shot
        self.sink_words = THREADS if self.use_pdl else 0

    def smem_bytes(self) -> int:
        def up16(n):
            return (n + 15) // 16 * 16

        need = up16(4 * self.nph * WARPS) + up16(4 * self.nph * CTAS) + 32 + 8 * (self.nph + 1)
        need += 4 * self.sink_words
        if self.fold:
            need += up16(4 * TOPK * WARPS) + up16(4 * TOPK * CTAS)
        return max(1024, up16(need) + 64)

    @cute.jit
    def __call__(
        self,
        x: Int64,
        s: Int64,
        res: Int64,
        postw: Int64,
        bcw: Int64,
        rcw: Int64,
        nextw: Int64,
        sharedw: Int64,
        hout: Int64,
        xout: Int64,
        xq: Int64,
        xsf: Int64,
        rows: Int64,
        e2p: Int64,
        ids: Int64,
        topw: Int64,
        enorm: Int64,
        own: Int64,
        mcast: Int64,
        ctl: Int64,
        peers: Int64,
        dbg: Int64,
        sout: Int64,
        rank: Int32,
        num_rows: Int32,
        rows_stride: Int32,
        grid: Int32,
        stream: cuda.CUstream,
    ):
        self.kernel(
            x,
            s,
            res,
            postw,
            bcw,
            rcw,
            nextw,
            sharedw,
            hout,
            xout,
            xq,
            xsf,
            rows,
            e2p,
            ids,
            topw,
            enorm,
            own,
            mcast,
            ctl,
            peers,
            dbg,
            sout,
            rank,
            num_rows,
            rows_stride,
            grid,
        ).launch(
            grid=(grid, 1, 1),
            block=(THREADS, 1, 1),
            cluster=(CTAS, 1, 1),
            smem=self.smem_bytes(),
            stream=stream,
            use_pdl=self.use_pdl,
        )

    @cute.jit
    def creduce(
        self,
        v: Float32,
        red_addr: Int32,
        csum_addr: Int32,
        mbar_addr: Int32,
        part: Int32,
        tidx: Int32,
    ) -> Float32:
        """The cluster sum of one value per thread: warp butterfly, CTA butterfly over the warps (every thread),
        then the CTA sums in CTA order (st.async into every CTA's slot ``part``)."""
        lane = tidx % Int32(32)
        warp = tidx // Int32(32)
        v = warp_sum(v)
        if lane == Int32(0):
            _st_shared_f32(red_addr + Int32(4) * warp, v)
        cute.arch.sync_threads()
        total = _tree_sum_smem(red_addr, WARPS)
        if tidx < Int32(CTAS):
            _st_async_f32(csum_addr + Int32(4) * part, mbar_addr, tidx, total)
        ready = _mbar_try_wait(mbar_addr, Int32(0))
        while ready == Int32(0):
            ready = _mbar_try_wait(mbar_addr, Int32(0))
        out = Float32(0.0)
        for p in cutlass.range_constexpr(CTAS):
            out = _add(out, _ld_shared_f32(csum_addr + Int32(4 * p)))
        return out

    @cute.jit
    def poll(
        self,
        base: Int64,
        stride: Int64,
        count: cutlass.Constexpr,
        got,
        dbg: Int64,
        code: Int32,
        bid: Int32,
        n: Int32,
    ):
        """Spin until none of the ``count`` vectors at ``base + j * stride`` holds the sentinel word; their words
        land in ``got[4 j ..]``."""
        neg0 = Int32(NEG0)
        t0 = globaltimer()
        pending = Int32(1)
        while pending != Int32(0):
            pending = Int32(0)
            for j in cutlass.range_constexpr(count):
                a, b, c, d = _ld_volatile_v4(base + Int64(j) * stride)
                got[4 * j + 0] = a
                got[4 * j + 1] = b
                got[4 * j + 2] = c
                got[4 * j + 3] = d
                if a == neg0:
                    pending = Int32(1)
                if b == neg0:
                    pending = Int32(1)
                if c == neg0:
                    pending = Int32(1)
                if d == neg0:
                    pending = Int32(1)
            if pending != Int32(0):
                if globaltimer() - t0 > Int64(SPIN_NS):
                    _st_s32(dbg, code)
                    _st_s32(dbg + Int64(4), bid)
                    _st_s32(dbg + Int64(8), n)
                    trap()

    @cute.kernel
    def kernel(
        self,
        x: Int64,
        s: Int64,
        res: Int64,
        postw: Int64,
        bcw: Int64,
        rcw: Int64,
        nextw: Int64,
        sharedw: Int64,
        hout: Int64,
        xout: Int64,
        xq: Int64,
        xsf: Int64,
        rows: Int64,
        e2p: Int64,
        ids: Int64,
        topw: Int64,
        enorm: Int64,
        own: Int64,
        mcast: Int64,
        ctl: Int64,
        peers: Int64,
        dbg: Int64,
        sout: Int64,
        rank: Int32,
        num_rows: Int32,
        rows_stride: Int32,
        grid: Int32,
    ):
        W: cutlass.Constexpr = self.ranks
        NR: cutlass.Constexpr = self.nr
        NPH: cutlass.Constexpr = self.nph
        REGION: cutlass.Constexpr = self.region_bytes
        SCATTER: cutlass.Constexpr = self.scatter_bytes
        tidx, _, _ = cute.arch.thread_idx()
        bid, _, _ = cute.arch.block_idx()
        tok = bid // Int32(CTAS)
        part = bid % Int32(CTAS)
        vi = part * Int32(THREADS) + tidx
        col = Int64(vi) * Int64(VEC)
        rowe = (
            Int64(tok) * Int64(HIDDEN) + col
        )  # element offset of this thread's vector in a [T, H] tensor

        smem = cutlass.utils.SmemAllocator()
        red = smem.allocate_tensor(Float32, cute.make_layout((NPH * WARPS,)), byte_alignment=16)
        csum = smem.allocate_tensor(Float32, cute.make_layout((NPH * CTAS,)), byte_alignment=16)
        fl = smem.allocate_tensor(
            Int32, cute.make_layout((8 + self.sink_words,)), byte_alignment=16
        )
        mb = smem.allocate_tensor(Int64, cute.make_layout((NPH + 1,)), byte_alignment=8)
        red_addr = _smem_addr(red.iterator)
        csum_addr = _smem_addr(csum.iterator)
        mb_addr = _smem_addr(mb.iterator)
        redf_addr = Int32(0)
        csumf_addr = Int32(0)
        if const_expr(self.fold):
            redf = smem.allocate_tensor(
                Float32, cute.make_layout((TOPK * WARPS,)), byte_alignment=16
            )
            csumf = smem.allocate_tensor(
                Float32, cute.make_layout((TOPK * CTAS,)), byte_alignment=16
            )
            redf_addr = _smem_addr(redf.iterator)
            csumf_addr = _smem_addr(csumf.iterator)
        # mbarrier j < NPH: cluster reduction j (4 * CTAS bytes); NPH: the fold's (4 * CTAS * TOPK bytes).
        # Initialized cluster-wide before any CTA can send.
        if tidx == Int32(0):
            for j in cutlass.range_constexpr(NPH + 1):
                _mbar_init(mb_addr + Int32(8 * j), Int32(1))
        _cluster_sync()
        if tidx == Int32(0):
            for j in cutlass.range_constexpr(NPH):
                _mbar_expect_tx(mb_addr + Int32(8 * j), Int32(4 * CTAS))
            if const_expr(self.fold):
                _mbar_expect_tx(mb_addr + Int32(8 * NPH), Int32(4 * CTAS * TOPK))

        # Static channel weights are independent of the token row.
        pw = ld8f(postw + col * Int64(4))
        bcv = ld8f(bcw + col * Int64(4))
        rcv = ld8f(rcw + col * Int64(4))
        nwv = ld8f(nextw + col * Int64(4))
        swv = pw
        if const_expr(self.kind == KIND_MOE):
            swv = ld8f(sharedw + col * Int64(4))

        if const_expr(self.use_pdl):
            griddepcontrol_wait()

        # ---- inputs (written by earlier kernels) ----
        r0, r1, r2, r3 = _ld_v4(res + rowe * Int64(4))
        r4, r5, r6, r7 = _ld_v4(res + rowe * Int64(4) + Int64(16))
        rsv = [as_f32(w) for w in (r0, r1, r2, r3, r4, r5, r6, r7)]
        if tidx == Int32(0):
            fl[0] = _ld_cg_s32(ctl + Int64(bid) * Int64(STATE_STRIDE))
        msg = []  # this rank's message words: NR rows x 4 words
        if const_expr(self.kind == KIND_ATTN):
            a0, a1, a2, a3 = _ld_v4(x + rowe * Int64(2))
            msg = [a0, a1, a2, a3]
        else:
            h0, h1, h2, h3 = _ld_v4(s + rowe * Int64(2))
            if const_expr(not self.fold):
                f0, f1, f2, f3 = _ld_v4(x + rowe * Int64(2))
                msg = [f0, f1, f2, f3, h0, h1, h2, h3]
            else:
                # ---- the MoE combine, folded: this rank's routes of the token ----
                rv = cute.make_rmem_tensor((TOPK * 4,), Int32)
                en = cute.make_rmem_tensor((TOPK * VEC,), Float32)
                wk = cute.make_rmem_tensor((TOPK,), Float32)
                ok = cute.make_rmem_tensor((TOPK,), Int32)
                for k in cutlass.range_constexpr(TOPK):
                    slot = Int64(tok) * Int64(TOPK) + Int64(k)
                    idx = _ld_s32(e2p + slot * Int64(4))
                    ok[k] = Int32(0)
                    wk[k] = Float32(0.0)
                    for i in cutlass.range_constexpr(4):
                        rv[4 * k + i] = Int32(0)
                    for e in cutlass.range_constexpr(VEC):
                        en[VEC * k + e] = Float32(0.0)
                    if idx >= Int32(0):
                        if idx < num_rows:
                            ok[k] = Int32(1)
                            ex = _ld_s32(ids + slot * Int64(4)) - Int32(self.local_offset)
                            ex = _m._max0(_m._min_s32(ex, Int32(self.local_experts - 1)))
                            wk[k] = as_f32(_ld_s32(topw + slot * Int64(4)))
                            q0, q1, q2, q3 = _ld_v4(
                                rows + (Int64(idx) * Int64(rows_stride) + col) * Int64(2)
                            )
                            rv[4 * k + 0] = q0
                            rv[4 * k + 1] = q1
                            rv[4 * k + 2] = q2
                            rv[4 * k + 3] = q3
                            ev = ld8f(enorm + (Int64(ex) * Int64(HIDDEN) + col) * Int64(4))
                            for e in cutlass.range_constexpr(VEC):
                                en[VEC * k + e] = ev[e]
                # per-route sums of squares over the cluster (one reduction for all routes)
                lane = tidx % Int32(32)
                warp = tidx // Int32(32)
                tk = []
                for k in cutlass.range_constexpr(TOPK):
                    v = unpack8([rv[4 * k + i] for i in range(4)])
                    tk.append(warp_sum(sumsq(v)))
                if lane == Int32(0):
                    for k in cutlass.range_constexpr(TOPK):
                        _st_shared_f32(redf_addr + Int32(4 * k * WARPS) + Int32(4) * warp, tk[k])
                cute.arch.sync_threads()
                if tidx < Int32(CTAS * TOPK):
                    kk = tidx % Int32(TOPK)
                    tot = _tree_sum_smem(redf_addr + Int32(4 * WARPS) * kk, WARPS)
                    _st_async_f32(
                        csumf_addr + Int32(4) * (part * Int32(TOPK) + kk),
                        mb_addr + Int32(8 * NPH),
                        tidx // Int32(TOPK),
                        tot,
                    )
                ready = _mbar_try_wait(mb_addr + Int32(8 * NPH), Int32(0))
                while ready == Int32(0):
                    ready = _mbar_try_wait(mb_addr + Int32(8 * NPH), Int32(0))
                acc = [Float32(0.0)] * VEC
                for k in cutlass.range_constexpr(TOPK):
                    tot = Float32(0.0)
                    for p in cutlass.range_constexpr(CTAS):
                        tot = _add(tot, _ld_shared_f32(csumf_addr + Int32(4 * (p * TOPK + k))))
                    rk = _rsqrt(_add(_div_rn(tot, Float32(float(HIDDEN))), Float32(self.eps)))
                    v = unpack8([rv[4 * k + i] for i in range(4)])
                    keep = ok[k] - Int32(1)  # 0: a local route (take it), -1: not this rank's
                    for e in cutlass.range_constexpr(VEC):
                        t = _mul(_mul(v[e], rk), en[VEC * k + e])
                        acc[e] = _m._sel_ge0(keep, _fma(t, wk[k], acc[e]), acc[e])
                fw = pack8(acc)
                msg = [fw[0], fw[1], fw[2], fw[3], h0, h1, h2, h3]
        cute.arch.sync_threads()
        n = fl[0]
        pq = (n + Int32(2)) % Int32(3)
        neg0 = Int32(NEG0)
        vb = Int64(THREADS * 16)  # bytes per (rank, row) slot row of vectors
        got = cute.make_rmem_tensor((W * NR * 4,), Int32)
        sumw = cute.make_rmem_tensor((NR * 4,), Int32)
        words = [_sanitize(w) for w in msg]

        if const_expr(not self.two_shot):
            # ---- one-shot: one multicast store into slot [cta][rank][row] of region n on every rank ----
            blk: cutlass.Constexpr = W * NR * THREADS * 16
            data = Int64(n) * Int64(REGION) + Int64(bid) * Int64(blk) + Int64(tidx) * Int64(16)
            for row in cutlass.range_constexpr(NR):
                _st_v4(
                    mcast + data + (Int64(rank) * Int64(NR) + Int64(row)) * vb,
                    words[4 * row],
                    words[4 * row + 1],
                    words[4 * row + 2],
                    words[4 * row + 3],
                )
            if tidx == Int32(0):
                _st_s32(ctl + Int64(bid) * Int64(STATE_STRIDE), (n + Int32(1)) % Int32(3))
            clr = Int64(pq) * Int64(REGION) + Int64(bid) * Int64(blk) + Int64(tidx) * Int64(16)
            for j in cutlass.range_constexpr(W * NR):
                _st_v4(own + clr + Int64(j) * vb, neg0, neg0, neg0, neg0)
            self.poll(own + data, vb, W * NR, got, dbg, Int32(1), bid, n)
            for row in cutlass.range_constexpr(NR):
                for i in cutlass.range_constexpr(4):
                    lo = Float32(0.0)
                    hi = Float32(0.0)
                    for r in cutlass.range_constexpr(W):
                        w = got[(r * NR + row) * 4 + i]
                        lo = _add(lo, _lo(w))
                        hi = _add(hi, _hi(w))
                    sumw[4 * row + i] = _sanitize(_pack_bf16(lo, hi))
        else:
            # On TP16 the first and second halves of each CTA send to ranks 2p and
            # 2p+1. Only the owner of that half clears and polls its scatter slots.
            owners_per_cta: cutlass.Constexpr = W // CTAS
            owner = part * Int32(owners_per_cta) + tidx // Int32(THREADS // owners_per_cta)
            peer = _ld_s64(peers + Int64(owner) * Int64(8))
            sc = (
                Int64(n) * Int64(REGION)
                + (Int64(tok) * Int64(W * NR)) * vb
                + Int64(tidx) * Int64(16)
            )
            bc = (
                Int64(n) * Int64(REGION)
                + Int64(SCATTER)
                + (Int64(bid) * Int64(NR)) * vb
                + Int64(tidx) * Int64(16)
            )
            for row in cutlass.range_constexpr(NR):
                _st_v4(
                    peer + sc + (Int64(rank) * Int64(NR) + Int64(row)) * vb,
                    words[4 * row],
                    words[4 * row + 1],
                    words[4 * row + 2],
                    words[4 * row + 3],
                )
            if const_expr(self.use_pdl):
                # Consume each input before a dependent grid can reuse its storage.
                sink = [r0 ^ r4 ^ msg[0], r1 ^ r5 ^ msg[1], r2 ^ r6 ^ msg[2], r3 ^ r7 ^ msg[3]]
                if const_expr(self.kind == KIND_MOE):
                    sink = [sink[i] ^ msg[4 + i] for i in range(4)]
                addr = _smem_addr(fl.iterator) + Int32(32) + Int32(4) * tidx
                _m._sink4(addr, sink[0], sink[1], sink[2], sink[3])
                cute.arch.sync_threads()
                griddepcontrol_launch_dependents()
            if tidx == Int32(0):
                _st_s32(ctl + Int64(bid) * Int64(STATE_STRIDE), (n + Int32(1)) % Int32(3))
            bclr = (
                Int64(pq) * Int64(REGION)
                + Int64(SCATTER)
                + (Int64(bid) * Int64(NR)) * vb
                + Int64(tidx) * Int64(16)
            )
            for row in cutlass.range_constexpr(NR):
                _st_v4(own + bclr + Int64(row) * vb, neg0, neg0, neg0, neg0)
            if owner == rank:
                sclr = (
                    Int64(pq) * Int64(REGION)
                    + (Int64(tok) * Int64(W * NR)) * vb
                    + Int64(tidx) * Int64(16)
                )
                for j in cutlass.range_constexpr(W * NR):
                    _st_v4(own + sclr + Int64(j) * vb, neg0, neg0, neg0, neg0)
                self.poll(own + sc, vb, W * NR, got, dbg, Int32(2), bid, n)
                for row in cutlass.range_constexpr(NR):
                    for i in cutlass.range_constexpr(4):
                        lo = Float32(0.0)
                        hi = Float32(0.0)
                        for r in cutlass.range_constexpr(W):
                            w = got[(r * NR + row) * 4 + i]
                            lo = _add(lo, _lo(w))
                            hi = _add(hi, _hi(w))
                        sumw[4 * row + i] = _sanitize(_pack_bf16(lo, hi))
                for row in cutlass.range_constexpr(NR):
                    _st_v4(
                        mcast + bc + Int64(row) * vb,
                        sumw[4 * row],
                        sumw[4 * row + 1],
                        sumw[4 * row + 2],
                        sumw[4 * row + 3],
                    )
            else:
                self.poll(own + bc, vb, NR, got, dbg, Int32(3), bid, n)
                for j in cutlass.range_constexpr(NR * 4):
                    sumw[j] = got[j]

        if const_expr(self.sum_out):
            ntok = grid // Int32(CTAS)
            for row in cutlass.range_constexpr(NR):
                so = sout + (Int64(row) * Int64(ntok) * Int64(HIDDEN) + rowe) * Int64(2)
                _st_v4(so, sumw[4 * row], sumw[4 * row + 1], sumw[4 * row + 2], sumw[4 * row + 3])

        # ---- the join on the summed row(s) ----
        if const_expr(self.kind == KIND_MOE):
            rt = unpack8([sumw[i] for i in range(4)])
            sh = unpack8([sumw[4 + i] for i in range(4)])
            tS = self.creduce(
                sumsq(sh),
                red_addr + Int32(4 * WARPS * 2),
                csum_addr + Int32(4 * CTAS * 2),
                mb_addr + Int32(16),
                part,
                tidx,
            )
            rS = _rsqrt(_add(_div_rn(tS, Float32(float(HIDDEN))), Float32(self.eps)))
            # (routed + rmsnorm(shared)) rounded to BF16, as the composition rounds it
            br = [_m._bf16r(_fma(_mul(sh[e], rS), swv[e], rt[e])) for e in range(VEC)]
        else:
            br = unpack8([sumw[i] for i in range(4)])
        t1 = self.creduce(sumsq(br), red_addr, csum_addr, mb_addr, part, tidx)
        r1 = _rsqrt(_add(_div_rn(t1, Float32(float(HIDDEN))), Float32(self.eps)))
        upd = [_fma(bcv[e], _mul(_mul(br[e], r1), pw[e]), _mul(rcv[e], rsv[e])) for e in range(VEC)]
        st8f(hout + rowe * Int64(4), upd)
        t2 = self.creduce(
            sumsq(upd),
            red_addr + Int32(4 * WARPS),
            csum_addr + Int32(4 * CTAS),
            mb_addr + Int32(8),
            part,
            tidx,
        )
        r2 = _rsqrt(_add(_div_rn(t2, Float32(float(HIDDEN))), Float32(self.eps)))
        y = [_mul(_mul(upd[e], r2), nwv[e]) for e in range(VEC)]
        yw = pack8(y)
        _st_v4(xout + rowe * Int64(2), yw[0], yw[1], yw[2], yw[3])
        if const_expr(self.quant):
            # FlashInfer's mxfp8_quantize of the stored BF16 row: a 32-value block = 4 adjacent threads
            yb = unpack8(yw)
            amax = absmax(yb)
            amax = fmax(amax, _shfl_bfly(amax, Int32(1)))
            amax = fmax(amax, _shfl_bfly(amax, Int32(2)))
            code = mxfp8_scale(amax)
            inv = mxfp8_inv(code)
            q = [clamp448(_mul(yb[e], inv)) for e in range(VEC)]
            q01 = _e4m3x2(q[0], q[1])
            q23 = _e4m3x2(q[2], q[3])
            q45 = _e4m3x2(q[4], q[5])
            q67 = _e4m3x2(q[6], q[7])
            _st_v2(xq + rowe, q01 | (q23 << Int32(16)), q45 | (q67 << Int32(16)))
            if tidx % Int32(4) == Int32(0):
                st_u8(xsf + Int64(tok) * Int64(HIDDEN // 32) + Int64(vi // Int32(4)), code)


ErgoCollectiveResidualKernel.kernel.set_name_prefix(
    ErgoCollectiveResidualKernel.__name__, remove_cutlass_symbol=True, keep_mangled_name=False
)
