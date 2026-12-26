# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Split-boundary coefficients of up to 8 rows in one launch.

Use TF32-rounded weights to match DeepGEMM's TF32 mixer, or the original FP32 weights to match
an FP32 FMA mixer. With TF32 weights, BF16 products are exact in FP32; accumulation order can
still differ from the reference backend.
"""

import contextlib
import functools

import cutlass
import cutlass.cute as cute
import torch
from cutlass._mlir import ir
from cutlass._mlir.dialects import cuda as cuda_dialect
from cutlass._mlir.dialects import llvm
from cutlass.cutlass_dsl import T, dsl_user_op
from cutlass.utils import SmemAllocator

from ..utils import (
    SM107_DECODE_SMEM_CARVEOUT,
    TRTLLM_ENABLE_PDL,
    griddepcontrol_launch_dependents,
    griddepcontrol_wait,
)

Int32, Int64, Uint32, Float32 = cutlass.Int32, cutlass.Int64, cutlass.Uint32, cutlass.Float32

MULT = 4
MIXES = 24  # pre (4) + post (4) + comb (16)
PART = MIXES + 1  # floats per token and CTA partial: the mixes, then the sum of squares
COLUMNS = 256  # residual columns per FMA CTA
TF32_COLUMNS = 640  # 32 CTAs at 4 x 5120, each warp consumes 80 columns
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
            "=f,l",
            has_side_effects=False,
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
def _weight4(addr, *, loc=None, ip=None):
    result = llvm.inline_asm(
        ir.Type.parse("!llvm.struct<(f32, f32, f32, f32)>"),
        [addr.ir_value(loc=loc, ip=ip)],
        "ld.global.nc.L1::no_allocate.v4.f32 {$0,$1,$2,$3}, [$4];",
        "=f,=f,=f,=f,l",
        has_side_effects=False,
        is_align_stack=False,
        asm_dialect=_ATT,
        loc=loc,
        ip=ip,
    )
    return tuple(Float32(llvm.extractvalue(T.f32(), result, [i], loc=loc, ip=ip)) for i in range(4))


@dsl_user_op
def _residual4(addr, *, loc=None, ip=None):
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
    parts = [v for word in words for v in (word << 16, word & Uint32(0xFFFF0000))]
    return tuple(
        Float32(llvm.bitcast(T.f32(), v.ir_value(loc=loc, ip=ip), loc=loc, ip=ip)) for v in parts
    )


@dsl_user_op
def _mma8(a0, a1, a2, a3, b0, b1, c0, c1, c2, c3, *, loc=None, ip=None):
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
    """``(pre, post, comb)`` of ``rows`` tokens from the residual ``[rows, 4 * hidden]``: the last CTA
    sums the partials in CTA order and computes the coefficients.
    With ``release`` set, dependents may launch once every CTA has passed the dependency wait."""

    def __init__(
        self,
        rows: int,
        hidden: int,
        sinkhorn_iters: int,
        use_pdl: bool,
        columns: int = COLUMNS,
    ):
        assert 1 <= rows <= MAX_ROWS and self.supports(hidden) and sinkhorn_iters >= 1
        self.rows = rows
        self.k = MULT * hidden
        assert columns == COLUMNS or (columns == TF32_COLUMNS and rows == 6 and hidden == 5120)
        self.columns = columns
        self.ctas = self.k // columns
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
            preferred_smem_carveout=SM107_DECODE_SMEM_CARVEOUT,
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
    ):
        NS = self.sums
        tid = cute.arch.thread_idx()[0]
        cta = cute.arch.block_idx()[0]
        warp = tid // 32
        lane = tid % 32
        res_addr = residual.iterator.toint()
        part_addr = partials.iterator.toint()
        counter_addr = counter.iterator.toint()

        smem = SmemAllocator()
        s_hc = smem.allocate_tensor(Float32, cute.make_layout(MIXES + 3), 16)
        s_sum = smem.allocate_tensor(Float32, cute.make_layout(MAX_ROWS * PART), 16)
        s_ticket = smem.allocate_tensor(Int32, cute.make_layout(1), 16)

        v = cute.make_rmem_tensor(cute.make_layout(self.ctas), Float32)
        if tid < MIXES:
            s_hc[tid] = _ld_weight(base.iterator.toint() + Int64(4) * Int64(tid))
        if (tid >= MIXES) & (tid < MIXES + 3):
            s_hc[tid] = _ld_weight(scale.iterator.toint() + Int64(4) * Int64(tid - MIXES))

        if cutlass.const_expr(self.columns == TF32_COLUMNS):
            s_mix = smem.allocate_tensor(Float32, cute.make_layout(WARPS * NS), 16)
            self.tf32_partials(
                cta, tid, warp, lane, weight.iterator.toint(), res_addr, part_addr, release, s_mix
            )
        else:
            self.fma_partials(cta, warp, lane, weight, res_addr, part_addr, release)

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
    def fma_partials(self, cta, warp, lane, weight, res_addr, part_addr, release):
        M = self.rows
        K = self.k
        k0 = cta * COLUMNS + lane
        w = cute.make_rmem_tensor(cute.make_layout((3, 8), stride=(8, 1)), Float32)
        x = cute.make_rmem_tensor(cute.make_layout((M, 8), stride=(8, 1)), Float32)
        # Weights are read after the wait: read before it, they slow the producer they overlap.
        if cutlass.const_expr(self.use_pdl):
            griddepcontrol_wait()
            if release != Int32(0):
                # The dependents' griddepcontrol.wait covers every prerequisite grid, this one too.
                griddepcontrol_launch_dependents()
        w_addr = weight.iterator.toint()
        for j in cutlass.range_constexpr(3):
            for i in cutlass.range_constexpr(8):
                w[j, i] = _ld_weight(w_addr + Int64(4) * (Int64(3 * warp + j) * K + k0 + 32 * i))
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
    def tf32_partials(self, cta, tid, warp, lane, weight_addr, res_addr, part_addr, release, s_mix):
        """Two 16x8x8 TF32 MMAs per K step. Only constant weights can load before the PDL wait."""
        M = self.rows
        K = self.k
        NS = self.sums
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
            if cutlass.const_expr(j == 0 and self.use_pdl):
                griddepcontrol_wait()
                if release != Int32(0):
                    griddepcontrol_launch_dependents()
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
        # diagonal of the Gram matrix for the six sums of squares.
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
            _st_f32(pre_out.iterator.toint() + out, pre)
            _st_f32(post_out.iterator.toint() + out, post)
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
            comb = comb_out.iterator.toint() + Int64(4) * ((tc * MULT + r) * MULT)
            for k in cutlass.range_constexpr(MULT):
                _st_f32(comb + Int64(4 * k), c[k])

    @cute.jit
    def normalize_columns(self, c, sinkhorn_eps: Float32):
        for k in cutlass.range_constexpr(MULT):
            t1 = _add(c[k], _shfl_xor(c[k], 1))
            t2 = _add(t1, _shfl_xor(t1, 2))
            c[k] = _mul(_rcp(_add(sinkhorn_eps, t2)), c[k])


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

_COMPILED = set()


def _mat(dtype, *shape):
    return cute.runtime.make_fake_compact_tensor(
        dtype, shape, stride_order=tuple(reversed(range(len(shape)))), assumed_align=16
    )


@contextlib.contextmanager
def _carveout_at_load():
    """Scoped: a launch's ``preferred_smem_carveout`` goes into the kernel's load-time attributes,
    which the CUDA-dialect executors of CuTe DSL 4.8 apply (they never read ``kernel_info``)."""
    import cutlass.cutlass_dsl.cutlass as dsl

    base = dsl.CutlassBaseDSL
    generate = base._generate_kernel_attrs

    def with_carveout(self, config):
        attrs = generate(self, config)
        if config.preferred_smem_carveout is not None:
            i32 = ir.IntegerType.get_signless(32)
            names = cuda_dialect.CUFunctionAttribute
            # Replaces the kernel op's own entries, so it repeats them.
            attrs["cu_attrs"] = ir.DictAttr.get(
                {
                    str(names.non_portable_cluster_size_allowed): ir.IntegerAttr.get(i32, 1),
                    str(
                        names.max_dynamic_shared_size_bytes
                    ): cuda_dialect.DevMaxSharedMemoryOptinAttr.get(),
                    str(names.preferred_shared_memory_carveout): ir.IntegerAttr.get(
                        i32, config.preferred_smem_carveout
                    ),
                }
            )
        return attrs

    base._generate_kernel_attrs = with_carveout
    try:
        yield
    finally:
        base._generate_kernel_attrs = generate


@functools.cache
def _compile(rows: int, hidden: int, sinkhorn_iters: int, use_pdl: bool, columns: int):
    kernel = MhcCoefficientFmaKernel(rows, hidden, sinkhorn_iters, use_pdl, columns)
    with _carveout_at_load():
        fn = cute.compile(
            kernel,
            _mat(cutlass.BFloat16, rows, MULT * hidden),
            _mat(Float32, MIXES, MULT * hidden),
            _mat(Float32, 3),
            _mat(Float32, MIXES),
            _mat(Float32, kernel.ctas, rows, PART),
            _mat(Int32, 1),
            _mat(Float32, rows, MULT),
            _mat(Float32, rows, MULT),
            _mat(Float32, rows, MULT * MULT),
            Float32(0.0),
            Float32(0.0),
            Float32(0.0),
            Float32(0.0),
            Int32(0),
            cute.runtime.make_fake_stream(use_tvm_ffi_env_stream=True),
            options="--opt-level 2 --enable-tvm-ffi",
        )
    _COMPILED.add((rows, hidden, sinkhorn_iters, use_pdl, columns))
    return fn


def _columns(rows: int, hidden: int, sinkhorn_iters: int, tf32_device: torch.device | None) -> int:
    if (
        tf32_device is not None
        and rows == 6
        and hidden == 5120
        and sinkhorn_iters == 20
        and torch.cuda.get_device_capability(tf32_device) == (10, 3)
    ):
        return TF32_COLUMNS
    return COLUMNS


def compile_all(
    hidden: int, sinkhorn_iters: int, *, tf32_device: torch.device | None = None
) -> None:
    """Pass the weight device only when the caller prepares TF32 weights."""
    for rows in range(1, MAX_ROWS + 1):
        columns = _columns(rows, hidden, sinkhorn_iters, tf32_device)
        _compile(rows, hidden, sinkhorn_iters, TRTLLM_ENABLE_PDL, columns)


def compiled(
    rows: int, hidden: int, sinkhorn_iters: int, *, tf32_device: torch.device | None = None
) -> bool:
    """Both release points use the same compiled kernel."""
    columns = _columns(rows, hidden, sinkhorn_iters, tf32_device)
    return (rows, hidden, sinkhorn_iters, TRTLLM_ENABLE_PDL, columns) in _COMPILED


def mhc_coefficients_fma(
    residual,
    weight,
    scale,
    base,
    rms_eps,
    hc_eps,
    sinkhorn_eps,
    post_mult,
    sinkhorn_iters,
    counter,
    release_after_wait: bool = False,
    *,
    tf32_weight: bool = False,
):
    """``(pre, post, comb)`` of a boundary from its BF16 residual ``[M, 4 * hidden]`` (``M <= 8``);
    ``weight`` is FP32 with the reference mixer's precision (``prepare_fma_weight`` for TF32),
    and ``counter`` is ``fma_counter``'s. ``release_after_wait``
    lets dependents launch from the dependency wait on, for consumers that read the coefficients
    after their own wait. Set tf32_weight only for weights from prepare_fma_weight."""
    rows, k = residual.shape
    dev = residual.device
    hidden = k // MULT
    columns = _columns(rows, hidden, sinkhorn_iters, dev if tf32_weight else None)
    kernel = _compile(rows, hidden, sinkhorn_iters, TRTLLM_ENABLE_PDL, columns)
    pre, post = torch.empty(2, rows, MULT, dtype=torch.float32, device=dev)
    comb = torch.empty(rows, MULT * MULT, dtype=torch.float32, device=dev)
    partials = torch.empty(k // columns, rows, PART, dtype=torch.float32, device=dev)
    kernel(
        residual,
        weight,
        scale,
        base,
        partials,
        counter,
        pre,
        post,
        comb,
        rms_eps,
        hc_eps,
        sinkhorn_eps,
        post_mult,
        int(release_after_wait),
    )
    return pre, post, comb
