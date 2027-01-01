# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Split-boundary coefficients of up to 8 rows in one launch.

Use TF32-rounded weights to match DeepGEMM's TF32 mixer, or the original FP32 weights to match
an FP32 FMA mixer. With TF32 weights, BF16 products are exact in FP32; accumulation order can
still differ from the reference backend.
"""

import functools
from collections.abc import Callable
from typing import Optional

import cuda.bindings.driver as cuda
import cutlass
import cutlass.cute as cute
import torch
from cutlass._mlir import ir
from cutlass._mlir.dialects import llvm
from cutlass.cutlass_dsl import T, dsl_user_op
from cutlass.utils import SmemAllocator

from ..utils import (
    SM107_DECODE_SMEM_CARVEOUT,
    TRTLLM_ENABLE_PDL,
    griddepcontrol_launch_dependents,
    griddepcontrol_wait,
    make_ptr,
    set_smem_carveout,
)
from .mhc_boundary import bf16x2_hi, bf16x2_lo

Int32, Int64, Uint32, Float32 = cutlass.Int32, cutlass.Int64, cutlass.Uint32, cutlass.Float32

MULT = 4
MIXES = 24  # pre (4) + post (4) + comb (16)
PART = MIXES + 1  # floats per token and CTA partial: the mixes, then the sum of squares
COLUMNS = 256  # residual columns per CTA
TF32_COLUMNS = 640  # 80 columns per warp
WARPS = 8
MAX_ROWS = 8
NEG_LOG2E = "0fBFB8AA3B"
LOG2E = "0f3FB8AA3B"

_ATT = llvm.AsmDialect.AD_ATT


def _f32_asm(text, *values, loc=None, ip=None):
    return Float32(
        llvm.inline_asm(
            T.f32(),
            [Float32(v).ir_value(loc=loc, ip=ip) for v in values],
            text,
            ",".join(["=f"] + ["f"] * len(values)),
            has_side_effects=False,
            is_align_stack=False,
            asm_dialect=_ATT,
            loc=loc,
            ip=ip,
        )
    )


def _void_asm(text, operands, constraints, loc=None, ip=None):
    llvm.inline_asm(
        None,
        operands,
        text,
        constraints,
        has_side_effects=True,
        is_align_stack=False,
        asm_dialect=_ATT,
        loc=loc,
        ip=ip,
    )


@dsl_user_op
def _fma(a, b, c, *, loc=None, ip=None):
    return _f32_asm("fma.rn.ftz.f32 $0, $1, $2, $3;", a, b, c, loc=loc, ip=ip)


@dsl_user_op
def _add(a, b, *, loc=None, ip=None):
    return _f32_asm("add.ftz.f32 $0, $1, $2;", a, b, loc=loc, ip=ip)


@dsl_user_op
def _sub(a, b, *, loc=None, ip=None):
    return _f32_asm("sub.ftz.f32 $0, $1, $2;", a, b, loc=loc, ip=ip)


@dsl_user_op
def _mul(a, b, *, loc=None, ip=None):
    return _f32_asm("mul.ftz.f32 $0, $1, $2;", a, b, loc=loc, ip=ip)


@dsl_user_op
def _max(a, b, *, loc=None, ip=None):
    return _f32_asm("max.ftz.f32 $0, $1, $2;", a, b, loc=loc, ip=ip)


@dsl_user_op
def _rcp(a, *, loc=None, ip=None):
    return _f32_asm("rcp.approx.ftz.f32 $0, $1;", a, loc=loc, ip=ip)


@dsl_user_op
def _div(a, b, *, loc=None, ip=None):
    return _f32_asm("div.approx.ftz.f32 $0, $1, $2;", a, b, loc=loc, ip=ip)


@dsl_user_op
def _rsqrt(a, *, loc=None, ip=None):
    return _f32_asm("rsqrt.approx.ftz.f32 $0, $1;", a, loc=loc, ip=ip)


@dsl_user_op
def _exp(x, *, negate: bool = False, loc=None, ip=None):
    """``expf(x)`` (or ``expf(-x)``) of a fast-math build: ``ex2.approx.ftz(x * (-)log2(e))``."""
    k = NEG_LOG2E if negate else LOG2E
    return _f32_asm(
        f"{{\n.reg .f32 t;\nmul.ftz.f32 t, $1, {k};\nex2.approx.ftz.f32 $0, t;\n}}",
        x,
        loc=loc,
        ip=ip,
    )


@dsl_user_op
def _sigmoid_of_exp(e, *, loc=None, ip=None):
    return _f32_asm(
        "{\n.reg .f32 t;\nadd.ftz.f32 t, $1, 0f3F800000;\nrcp.approx.ftz.f32 $0, t;\n}",
        e,
        loc=loc,
        ip=ip,
    )


@dsl_user_op
def _zero(*, loc=None, ip=None):
    return Float32(
        llvm.inline_asm(
            T.f32(),
            [],
            "mov.b32 $0, 0f00000000;",
            "=f",
            has_side_effects=False,
            is_align_stack=False,
            asm_dialect=_ATT,
        )
    )


@dsl_user_op
def _shfl_xor(value, mask, *, loc=None, ip=None):
    return Float32(
        llvm.inline_asm(
            T.f32(),
            [Float32(value).ir_value(loc=loc, ip=ip), Int32(mask).ir_value(loc=loc, ip=ip)],
            "shfl.sync.bfly.b32 $0, $1, $2, 0x1f, 0xffffffff;",
            "=f,f,r",
            has_side_effects=True,
            is_align_stack=False,
            asm_dialect=_ATT,
            loc=loc,
            ip=ip,
        )
    )


@dsl_user_op
def _ld_weight(addr, *, loc=None, ip=None):
    return Float32(
        llvm.inline_asm(
            T.f32(),
            [Int64(addr).ir_value(loc=loc, ip=ip)],
            "ld.global.nc.f32 $0, [$1];",
            "=f,l,~{memory}",
            has_side_effects=True,
            is_align_stack=False,
            asm_dialect=_ATT,
            loc=loc,
            ip=ip,
        )
    )


@dsl_user_op
def _ld_bf16(addr, *, loc=None, ip=None):
    """A BF16 residual value as FP32 (exact); ordered after the dependency wait."""
    word = Uint32(
        llvm.inline_asm(
            T.i32(),
            [Int64(addr).ir_value(loc=loc, ip=ip)],
            "ld.global.b16 $0, [$1];",
            "=r,l,~{memory}",
            has_side_effects=True,
            is_align_stack=False,
            asm_dialect=_ATT,
            loc=loc,
            ip=ip,
        )
    )
    return Float32(llvm.bitcast(T.f32(), (word << 16).ir_value(loc=loc, ip=ip)))


@dsl_user_op
def _ld_partial(addr, *, loc=None, ip=None):
    """A float other CTAs of this launch stored: from L2."""
    return Float32(
        llvm.inline_asm(
            T.f32(),
            [Int64(addr).ir_value(loc=loc, ip=ip)],
            "ld.global.cg.f32 $0, [$1];",
            "=f,l,~{memory}",
            has_side_effects=True,
            is_align_stack=False,
            asm_dialect=_ATT,
            loc=loc,
            ip=ip,
        )
    )


@dsl_user_op
def _st_f32(addr, value, *, loc=None, ip=None):
    # No memory clobber: the kernel never reads these back; the barrier and the ticket order them.
    _void_asm(
        "st.global.f32 [$0], $1;",
        [Int64(addr).ir_value(loc=loc, ip=ip), Float32(value).ir_value(loc=loc, ip=ip)],
        "l,f",
        loc=loc,
        ip=ip,
    )


@dsl_user_op
def _st_s32(addr, value, *, loc=None, ip=None):
    _void_asm(
        "st.global.b32 [$0], $1;",
        [Int64(addr).ir_value(loc=loc, ip=ip), Int32(value).ir_value(loc=loc, ip=ip)],
        "l,r,~{memory}",
        loc=loc,
        ip=ip,
    )


@dsl_user_op
def _ticket(addr, *, loc=None, ip=None):
    return Int32(
        llvm.inline_asm(
            T.i32(),
            [Int64(addr).ir_value(loc=loc, ip=ip), Int32(1).ir_value(loc=loc, ip=ip)],
            "atom.add.acq_rel.gpu.global.s32 $0, [$1], $2;",
            "=r,l,r,~{memory}",
            has_side_effects=True,
            is_align_stack=False,
            asm_dialect=_ATT,
            loc=loc,
            ip=ip,
        )
    )


@dsl_user_op
def _weight4(addr: Int64, *, loc=None, ip=None) -> tuple[Float32, Float32, Float32, Float32]:
    result = llvm.inline_asm(
        ir.Type.parse("!llvm.struct<(f32, f32, f32, f32)>"),
        [addr.ir_value(loc=loc, ip=ip)],
        "ld.global.L1::no_allocate.v4.f32 {$0,$1,$2,$3}, [$4];",
        "=f,=f,=f,=f,l,~{memory}",
        has_side_effects=True,
        is_align_stack=False,
        asm_dialect=_ATT,
        loc=loc,
        ip=ip,
    )
    return tuple(Float32(llvm.extractvalue(T.f32(), result, [i], loc=loc, ip=ip)) for i in range(4))


@dsl_user_op
def _residual4(addr: Int64, *, loc=None, ip=None) -> tuple[Float32, Float32, Float32, Float32]:
    """Load four BF16 residuals after the dependency wait."""
    result = llvm.inline_asm(
        ir.Type.parse("!llvm.struct<(i32, i32)>"),
        [addr.ir_value(loc=loc, ip=ip)],
        "ld.global.ca.v2.u32 {$0,$1}, [$2];",
        "=r,=r,l,~{memory}",
        has_side_effects=True,
        is_align_stack=False,
        asm_dialect=_ATT,
        loc=loc,
        ip=ip,
    )
    words = [Uint32(llvm.extractvalue(T.i32(), result, [i], loc=loc, ip=ip)) for i in range(2)]
    return tuple(f(w, loc=loc, ip=ip) for w in words for f in (bf16x2_lo, bf16x2_hi))


@dsl_user_op
def _mma8(
    a0: Float32,
    a1: Float32,
    a2: Float32,
    a3: Float32,
    b0: Float32,
    b1: Float32,
    c0: Float32,
    c1: Float32,
    c2: Float32,
    c3: Float32,
    *,
    loc=None,
    ip=None,
) -> tuple[Float32, Float32, Float32, Float32]:
    inputs = [
        llvm.bitcast(T.i32(), v.ir_value(loc=loc, ip=ip), loc=loc, ip=ip)
        for v in (a0, a1, a2, a3, b0, b1)
    ]
    acc = [v.ir_value(loc=loc, ip=ip) for v in (c0, c1, c2, c3)]
    result = llvm.inline_asm(
        ir.Type.parse("!llvm.struct<(f32, f32, f32, f32)>"),
        inputs + acc,
        "mma.sync.aligned.m16n8k8.row.col.f32.tf32.tf32.f32 "
        "{$0,$1,$2,$3}, {$4,$5,$6,$7}, {$8,$9}, {$10,$11,$12,$13};",
        "=f,=f,=f,=f,r,r,r,r,r,r,f,f,f,f",
        has_side_effects=False,
        is_align_stack=False,
        asm_dialect=_ATT,
        loc=loc,
        ip=ip,
    )
    return tuple(Float32(llvm.extractvalue(T.f32(), result, [i], loc=loc, ip=ip)) for i in range(4))


class MhcCoefficientFmaKernel:
    """``(pre, post, comb)`` of ``rows`` tokens from the residual ``[rows, 4 * hidden]``: a CTA per
    256 columns; the last CTA to arrive sums the partials in CTA order and runs bigfuse's tail.
    With ``release`` set, dependents may launch once every CTA has passed the dependency wait."""

    columns = COLUMNS

    def __init__(self, rows: int, hidden: int, sinkhorn_iters: int, use_pdl: bool) -> None:
        assert 1 <= rows <= MAX_ROWS and self.supports(hidden) and sinkhorn_iters >= 1
        self.rows = rows
        self.k = MULT * hidden
        self.ctas = self.k // self.columns
        self.sums = rows * PART  # (token, value) sums of the last CTA, one thread each
        self.sinkhorn_iters = sinkhorn_iters
        self.use_pdl = use_pdl

    @staticmethod
    def supports(hidden: int) -> bool:
        return (MULT * hidden) % COLUMNS == 0

    @cute.jit
    def __call__(
        self,
        residual,
        weight,
        scale,
        base,
        partials,
        counter,
        pre_out,
        post_out,
        comb_out,
        rms_eps: Float32,
        hc_eps: Float32,
        sinkhorn_eps: Float32,
        post_mult: Float32,
        release: Int32,
        stream,
    ):
        self.kernel(
            residual,
            weight,
            scale,
            base,
            partials,
            counter,
            pre_out,
            post_out,
            comb_out,
            rms_eps,
            hc_eps,
            sinkhorn_eps,
            post_mult,
            release,
        ).launch(
            grid=[self.ctas, 1, 1],
            block=[32 * WARPS, 1, 1],
            stream=stream,
            use_pdl=self.use_pdl,
        )

    @cute.kernel
    def kernel(
        self,
        residual,
        weight,
        scale,
        base,
        partials,
        counter,
        pre_out,
        post_out,
        comb_out,
        rms_eps: Float32,
        hc_eps: Float32,
        sinkhorn_eps: Float32,
        post_mult: Float32,
        release: Int32,
    ) -> None:
        self.compute(
            residual,
            weight,
            scale,
            base,
            partials,
            counter,
            pre_out,
            post_out,
            comb_out,
            rms_eps,
            hc_eps,
            sinkhorn_eps,
            post_mult,
            release,
        )

    @cute.jit
    def compute(
        self,
        residual,
        weight,
        scale,
        base,
        partials,
        counter,
        pre_out,
        post_out,
        comb_out,
        rms_eps: Float32,
        hc_eps: Float32,
        sinkhorn_eps: Float32,
        post_mult: Float32,
        release: Int32,
    ) -> None:
        # Load the weights after the wait to avoid contention with the producer.
        if cutlass.const_expr(self.use_pdl):
            griddepcontrol_wait()
            if release != Int32(0):
                # The dependents' griddepcontrol.wait covers every prerequisite grid, this one too.
                griddepcontrol_launch_dependents()
        NS = self.sums
        tid = cute.arch.thread_idx()[0]
        cta = cute.arch.block_idx()[0]
        warp = tid // 32
        lane = tid % 32
        res_addr = residual.toint()
        part_addr = partials.toint()
        counter_addr = counter.toint()

        smem = SmemAllocator()
        s_hc = smem.allocate_tensor(Float32, cute.make_layout(MIXES + 3), 16)
        s_sum = smem.allocate_tensor(Float32, cute.make_layout(MAX_ROWS * PART), 16)
        s_ticket = smem.allocate_tensor(Int32, cute.make_layout(1), 16)

        v = cute.make_rmem_tensor(cute.make_layout(self.ctas), Float32)
        if tid < MIXES:
            s_hc[tid] = _ld_weight(base.toint() + Int64(4) * Int64(tid))
        if (tid >= MIXES) & (tid < MIXES + 3):
            s_hc[tid] = _ld_weight(scale.toint() + Int64(4) * Int64(tid - MIXES))

        self.partials(cta, tid, warp, lane, weight.toint(), res_addr, part_addr, smem)

        cute.arch.sync_threads()
        if tid == 0:
            s_ticket[0] = _ticket(counter_addr)
        cute.arch.sync_threads()
        if s_ticket[0] == Int32(self.ctas - 1):
            if tid < NS:
                for c in cutlass.range_constexpr(self.ctas):
                    v[c] = _ld_partial(part_addr + Int64(4) * (Int64(c) * NS + tid))
                acc = _add(v[0], _zero())
                for c in cutlass.range_constexpr(1, self.ctas):
                    acc = _add(acc, v[c])
                s_sum[tid] = acc
            cute.arch.sync_threads()
            if warp == 0:
                self.token_tail(
                    lane,
                    s_sum,
                    s_hc,
                    pre_out,
                    post_out,
                    comb_out,
                    rms_eps,
                    hc_eps,
                    sinkhorn_eps,
                    post_mult,
                )
            if tid == 0:
                _st_s32(counter_addr, Int32(0))  # the next launch's ticket

    @cute.jit
    def partials(
        self,
        cta: Int32,
        tid: Int32,
        warp: Int32,
        lane: Int32,
        weight_addr: Int64,
        res_addr: Int64,
        part_addr: Int64,
        smem: SmemAllocator,
    ) -> None:
        M = self.rows
        K = self.k
        k0 = cta * COLUMNS + lane
        w = cute.make_rmem_tensor(cute.make_layout((3, 8), stride=(8, 1)), Float32)
        x = cute.make_rmem_tensor(cute.make_layout((M, 8), stride=(8, 1)), Float32)
        for j in cutlass.range_constexpr(3):
            for i in cutlass.range_constexpr(8):
                w[j, i] = _ld_weight(
                    weight_addr + Int64(4) * (Int64(3 * warp + j) * K + k0 + 32 * i)
                )
        for r in cutlass.range_constexpr(M):
            for i in cutlass.range_constexpr(8):
                x[r, i] = _ld_bf16(res_addr + Int64(2) * (Int64(r) * K + k0 + 32 * i))
        for r in cutlass.range_constexpr(M):
            zero = _zero()
            a0 = zero
            a1 = zero
            a2 = zero
            sq = zero
            for i in cutlass.range_constexpr(8):
                xi = x[r, i]
                a0 = _fma(xi, w[0, i], a0)
                a1 = _fma(xi, w[1, i], a1)
                a2 = _fma(xi, w[2, i], a2)
                sq = _fma(xi, xi, sq)
            for o in cutlass.range_constexpr(5):
                a0 = _add(a0, _shfl_xor(a0, 16 >> o))
                a1 = _add(a1, _shfl_xor(a1, 16 >> o))
                a2 = _add(a2, _shfl_xor(a2, 16 >> o))
                sq = _add(sq, _shfl_xor(sq, 16 >> o))
            if lane == 0:
                p = part_addr + Int64(4) * ((Int64(cta) * M + r) * PART + 3 * warp)
                _st_f32(p, a0)
                _st_f32(p + Int64(4), a1)
                _st_f32(p + Int64(8), a2)
                if warp == 0:
                    _st_f32(p + Int64(4 * MIXES), sq)

    @cute.jit
    def token_tail(
        self,
        lane: Int32,
        s_sum,
        s_hc,
        pre_out,
        post_out,
        comb_out,
        rms_eps: Float32,
        hc_eps: Float32,
        sinkhorn_eps: Float32,
        post_mult: Float32,
    ):
        """Bigfuse's coefficients of token ``lane // 4``, ``comb`` row ``lane % 4``; xor-1, xor-2
        shuffles sum a column as bigfuse's ``(c0 + c1) + (c2 + c3)``. Extra lanes store nothing."""
        M = self.rows
        token = lane // 4
        r = lane % 4
        valid = token < M
        tc = token % M
        b = tc * PART
        y_pre = s_sum[b + r]
        y_post = s_sum[b + MULT + r]
        y_comb = cute.make_rmem_tensor(cute.make_layout(MULT), Float32)
        base_comb = cute.make_rmem_tensor(cute.make_layout(MULT), Float32)
        for k in cutlass.range_constexpr(MULT):
            y_comb[k] = s_sum[b + 2 * MULT + MULT * r + k]
            base_comb[k] = s_hc[2 * MULT + MULT * r + k]
        rstd = _rsqrt(_add(rms_eps, _div(s_sum[b + MIXES], Float32(float(self.k)))))
        pre = _add(
            hc_eps,
            _sigmoid_of_exp(_exp(_fma(s_hc[MIXES], _mul(rstd, y_pre), s_hc[r]), negate=True)),
        )
        post = _mul(
            post_mult,
            _sigmoid_of_exp(
                _exp(_fma(s_hc[MIXES + 1], _mul(rstd, y_post), s_hc[MULT + r]), negate=True)
            ),
        )
        out = Int64(4) * (tc * MULT + r)
        if valid:
            _st_f32(pre_out.toint() + out, pre)
            _st_f32(post_out.toint() + out, post)
        c = cute.make_rmem_tensor(cute.make_layout(MULT), Float32)
        e = cute.make_rmem_tensor(cute.make_layout(MULT), Float32)
        for k in cutlass.range_constexpr(MULT):
            c[k] = _fma(s_hc[MIXES + 2], _mul(rstd, y_comb[k]), base_comb[k])
        row_max = _max(_max(c[0], c[1]), _max(c[2], c[3]))
        for k in cutlass.range_constexpr(MULT):
            e[k] = _exp(_sub(c[k], row_max))
        inv = _rcp(_add(_add(_add(e[0], e[1]), e[2]), e[3]))
        for k in cutlass.range_constexpr(MULT):
            c[k] = _fma(inv, e[k], sinkhorn_eps)
        self.normalize_columns(c, sinkhorn_eps)
        for _ in cutlass.range_constexpr(self.sinkhorn_iters - 1):
            inv = _rcp(_add(sinkhorn_eps, _add(_add(_add(c[0], c[1]), c[2]), c[3])))
            for k in cutlass.range_constexpr(MULT):
                c[k] = _mul(inv, c[k])
            self.normalize_columns(c, sinkhorn_eps)
        if valid:
            comb = comb_out.toint() + Int64(4) * ((tc * MULT + r) * MULT)
            for k in cutlass.range_constexpr(MULT):
                _st_f32(comb + Int64(4 * k), c[k])

    @cute.jit
    def normalize_columns(self, c, sinkhorn_eps: Float32):
        for k in cutlass.range_constexpr(MULT):
            t1 = _add(c[k], _shfl_xor(c[k], 1))
            t2 = _add(t1, _shfl_xor(t1, 2))
            c[k] = _mul(_rcp(_add(sinkhorn_eps, t2)), c[k])


class MhcCoefficientTf32Kernel(MhcCoefficientFmaKernel):
    """Use two TF32 MMAs per K step with TF32-rounded mixer weights."""

    columns = TF32_COLUMNS

    def __init__(self, rows: int, hidden: int, sinkhorn_iters: int, use_pdl: bool) -> None:
        # Each lane writes a pair of tokens. Each CTA must cover a full tile.
        assert rows % 2 == 0 and (MULT * hidden) % TF32_COLUMNS == 0
        super().__init__(rows, hidden, sinkhorn_iters, use_pdl)

    # A separate entry point gives the MMA launch its own profiler name.
    @cute.kernel
    def kernel(
        self,
        residual,
        weight,
        scale,
        base,
        partials,
        counter,
        pre_out,
        post_out,
        comb_out,
        rms_eps: Float32,
        hc_eps: Float32,
        sinkhorn_eps: Float32,
        post_mult: Float32,
        release: Int32,
    ) -> None:
        self.compute(
            residual,
            weight,
            scale,
            base,
            partials,
            counter,
            pre_out,
            post_out,
            comb_out,
            rms_eps,
            hc_eps,
            sinkhorn_eps,
            post_mult,
            release,
        )

    @cute.jit
    def partials(
        self,
        cta: Int32,
        tid: Int32,
        warp: Int32,
        lane: Int32,
        weight_addr: Int64,
        res_addr: Int64,
        part_addr: Int64,
        smem: SmemAllocator,
    ) -> None:
        M = self.rows
        K = self.k
        NS = self.sums
        s_mix = smem.allocate_tensor(Float32, cute.make_layout(WARPS * NS), 16)
        group = lane // 4
        token = (lane % 4) * 2
        row = group % M
        start = cta * TF32_COLUMNS + warp * (TF32_COLUMNS // WARPS) + (lane % 4) * 4
        w_addr = weight_addr + Int64(4) * (Int64(group) * K + start)
        x_addr = res_addr + Int64(2) * (Int64(row) * K + start)
        a0, a1, a2, a3 = _zero(), _zero(), _zero(), _zero()
        b0, b1, b2, b3 = _zero(), _zero(), _zero(), _zero()
        # Each lane loads four adjacent K values. Apply the same permutation to both
        # operands so each pair of MMA operations covers all 16 columns.
        for j in cutlass.range_constexpr(TF32_COLUMNS // (WARPS * 16)):
            lo = _weight4(w_addr + Int64(4 * 16 * j))
            mid = _weight4(w_addr + Int64(4 * (16 * j + K * 8)))
            hi = _weight4(w_addr + Int64(4 * (16 * j + K * 16)))
            values = _residual4(x_addr + Int64(2 * 16 * j))
            for t in cutlass.range_constexpr(2):
                k = t * 2
                a0, a1, a2, a3 = _mma8(
                    lo[k], mid[k], lo[k + 1], mid[k + 1], values[k], values[k + 1], a0, a1, a2, a3
                )
                b0, b1, b2, b3 = _mma8(
                    hi[k],
                    values[k],
                    hi[k + 1],
                    values[k + 1],
                    values[k],
                    values[k + 1],
                    b0,
                    b1,
                    b2,
                    b3,
                )
        # The second MMA computes eight mixer rows and X @ X.T. Keep only the
        # diagonal of the Gram matrix for the sums of squares.
        idx = warp * NS + token * PART + group
        if token < M:
            s_mix[idx] = a0
            s_mix[idx + PART] = a1
            s_mix[idx + 8] = a2
            s_mix[idx + 8 + PART] = a3
            s_mix[idx + 16] = b0
            s_mix[idx + 16 + PART] = b1
            if group == token:
                s_mix[warp * NS + token * PART + MIXES] = b2
            if group == token + 1:
                s_mix[warp * NS + (token + 1) * PART + MIXES] = b3
        cute.arch.sync_threads()
        if tid < NS:
            tot = s_mix[tid]
            for w in cutlass.range_constexpr(1, WARPS):
                tot = _add(tot, s_mix[w * NS + tid])
            _st_f32(part_addr + Int64(4) * (Int64(cta) * NS + tid), tot)


def prepare_fma_weight(fn: torch.Tensor) -> torch.Tensor:
    """``fn`` rounded to TF32 (nearest even), as DeepGEMM's TF32 ``hc_prenorm`` GEMM rounds it."""
    bits = fn.contiguous().view(torch.int32)
    low = bits & 0x1FFF
    up = (low > 0x1000) | ((low == 0x1000) & ((bits & 0x2000) != 0))
    rounded = (bits & -0x2000) + up.to(torch.int32) * 0x2000
    special = (bits & 0x7F800000) == 0x7F800000
    return torch.where(special, bits, rounded).view(torch.float32)


def fma_counter(device) -> torch.Tensor:
    """A zeroed arrival ticket for ``mhc_coefficients_fma``; the kernel leaves it zeroed. Launches
    sharing it must not overlap."""
    return torch.zeros(1, dtype=torch.int32, device=device)


MhcCoefficientFmaKernel.kernel.set_name_prefix(
    MhcCoefficientFmaKernel.__name__,
    remove_cutlass_symbol=True,
    keep_mangled_name=False,
)

MhcCoefficientTf32Kernel.kernel.set_name_prefix(
    MhcCoefficientTf32Kernel.__name__, remove_cutlass_symbol=True, keep_mangled_name=False
)

_COMPILED = set()


def _ptr(dtype, address: int = 0):
    alignment = 2 if dtype == cutlass.BFloat16 else 4
    return make_ptr(dtype, address, cute.AddressSpace.gmem, assumed_align=alignment)


@functools.cache
def _compile(
    rows: int,
    hidden: int,
    sinkhorn_iters: int,
    device: int,
    tf32: bool,
    smem_carveout: int = SM107_DECODE_SMEM_CARVEOUT,
) -> Callable:
    # The driver applies the shared memory preference to the loaded kernel on one device.
    with torch.cuda.device(device):
        cls = MhcCoefficientTf32Kernel if tf32 else MhcCoefficientFmaKernel
        fn = cute.compile(
            cls(rows, hidden, sinkhorn_iters, TRTLLM_ENABLE_PDL),
            _ptr(cutlass.BFloat16),
            _ptr(Float32),
            _ptr(Float32),
            _ptr(Float32),
            _ptr(Float32),
            _ptr(Int32),
            _ptr(Float32),
            _ptr(Float32),
            _ptr(Float32),
            Float32(0.0),
            Float32(0.0),
            Float32(0.0),
            Float32(0.0),
            Int32(0),
            cuda.CUstream(torch.cuda.current_stream().cuda_stream),
            options="--opt-level 2",
        )
        set_smem_carveout(fn, smem_carveout)
    _COMPILED.add((rows, hidden, sinkhorn_iters, device, tf32, smem_carveout))
    return fn


def _carveout(smem_carveout: Optional[int]) -> int:
    return SM107_DECODE_SMEM_CARVEOUT if smem_carveout is None else smem_carveout


def compile_all(
    hidden: int,
    sinkhorn_iters: int,
    *,
    device: int | None = None,
    tf32_rows: int | None = None,
    smem_carveout: Optional[int] = None,
) -> None:
    """Prewarm FMA for each row count except the optional TF32 MMA shape."""
    if device is None:
        device = torch.cuda.current_device()
    for rows in range(1, MAX_ROWS + 1):
        _compile(rows, hidden, sinkhorn_iters, device, rows == tf32_rows, _carveout(smem_carveout))


def compiled(
    rows: int,
    hidden: int,
    sinkhorn_iters: int,
    *,
    tf32: bool = False,
    smem_carveout: Optional[int] = None,
) -> bool:
    """Check whether the requested variant is ready for graph capture on this device."""
    key = (
        rows,
        hidden,
        sinkhorn_iters,
        torch.cuda.current_device(),
        tf32,
        _carveout(smem_carveout),
    )
    return key in _COMPILED


def mhc_coefficients_fma(
    residual: torch.Tensor,
    weight: torch.Tensor,
    scale: torch.Tensor,
    base: torch.Tensor,
    rms_eps: float,
    hc_eps: float,
    sinkhorn_eps: float,
    post_mult: float,
    sinkhorn_iters: int,
    counter: torch.Tensor,
    release_after_wait: bool = False,
    *,
    tf32: bool = False,
    smem_carveout: Optional[int] = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """``(pre, post, comb)`` of a boundary from its BF16 residual ``[M, 4 * hidden]`` (``M <= 8``);
    ``weight`` is FP32 with the reference mixer's precision (``prepare_fma_weight`` for TF32),
    and ``counter`` is ``fma_counter``'s. ``release_after_wait``
    lets dependents launch from the dependency wait on, for consumers that read the coefficients
    after their own wait. Set tf32 only for weights rounded by prepare_fma_weight.
    ``smem_carveout``: launch carveout (%), None: the decode default."""
    rows, k = residual.shape
    dev = residual.device
    kernel = _compile(
        rows, k // MULT, sinkhorn_iters, residual.get_device(), tf32, _carveout(smem_carveout)
    )
    pre, post = torch.empty(2, rows, MULT, dtype=torch.float32, device=dev)
    comb = torch.empty(rows, MULT * MULT, dtype=torch.float32, device=dev)
    columns = TF32_COLUMNS if tf32 else COLUMNS
    partials = torch.empty(k // columns, rows, PART, dtype=torch.float32, device=dev)
    kernel(
        _ptr(cutlass.BFloat16, residual.data_ptr()),
        _ptr(Float32, weight.data_ptr()),
        _ptr(Float32, scale.data_ptr()),
        _ptr(Float32, base.data_ptr()),
        _ptr(Float32, partials.data_ptr()),
        _ptr(Int32, counter.data_ptr()),
        _ptr(Float32, pre.data_ptr()),
        _ptr(Float32, post.data_ptr()),
        _ptr(Float32, comb.data_ptr()),
        Float32(rms_eps),
        Float32(hc_eps),
        Float32(sinkhorn_eps),
        Float32(post_mult),
        Int32(int(release_after_wait)),
        cuda.CUstream(torch.cuda.current_stream(dev).cuda_stream),
    )
    return pre, post, comb
