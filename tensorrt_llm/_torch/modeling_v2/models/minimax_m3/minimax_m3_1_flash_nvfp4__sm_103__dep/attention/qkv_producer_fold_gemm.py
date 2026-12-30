# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause
"""The QKV GEMM of a decode step with the sparse layers' producer in its epilogue (MiniMax-M3.1-Flash, sm_103 DEP).

A decode step otherwise runs the QKV projection on the pinned weight-first MXFP8 GEMM
(`layers/kernels/dense_blockscaled_gemm_weight_first.py`), which writes the packed BF16 QKV rows, and then the decode
producer (`csrc/attnDecodeProducer.cu`), which reads them back and writes q and index-q (FP8) and the step's K, V and
index-K cache bytes (NVFP4 + E4M3 SF16 scales) in a separate programmatic-dependent launch. Here the GEMM's epilogue
warps do the producer's work on the accumulator, and the packed BF16 rows are never written.

Scope: a (128, 128) MMA tile, a (1, N) cluster and no operand swap. There a CTA tile is every token row of one 128-wide
head slot (64 q + 4 k + 4 v + 4 index-q + 1 index-k = 77 slots), and the 32x32b TMEM load gives each epilogue thread
one token row: thread t holds row t's 128 accumulator columns, i.e. one (token, head slot) of the producer.

Bitwise to the decode producer: each thread
* rounds the accumulators to BF16 exactly as the stock epilogue does (cvt.rn per value; alpha is 1, as every pinned
  MXFP8 GEMM launches it), which is the packed row the producer would read,
* rebuilds the producer's sum of squares: per producer lane l (elements 4l..4l+3) 0 + (x0*x0 + x1*x1) + (x2*x2 + x3*x3)
  in the producer's mul.rn / fma.rn / add.rn order, then the 32-lane butterfly as a tree (level m adds lane l and l ^ m;
  every lane ends with the same sum, and fp32 addition is commutative), then rsqrt.approx(fma.rn(v, 1/128, eps)),
* scales by rms * (1 + w) and applies RoPE (rotate-half over the first 64 dims) with the producer's rounding steps,
* quantizes: FP8 E4M3 for q and index-q; NVFP4 with E4M3 SF16 scales for K (the K/V quant scale), V (its scale, the
  4x4 token-quad scale swizzle) and index-K (scale 1), the producer's quantFp4x4 step for step,
* writes the same bytes to the same places (slots < 0 or past the pool skipped).
Every floating-point step is one PTX instruction with an explicit rounding mode (inline asm, as FlashInfer's
cute_dsl/fp4_common.py spells its helpers, or cute.arch's .rn.f32x2 packed ops, which round each of two neighbouring
values as the scalar instruction does), so no contraction or reassociation can change a bit.

The mainloop (TMA, MMA, the weight-first L2 prefetch before the grid-dependency wait) is the weight-first kernel's; only
the epilogue warps' branch differs. The kernel releases its dependent launch at its end.
"""

from typing import Optional, Tuple, Union

import cuda.bindings.driver as cuda
import cutlass
import cutlass.cute as cute
import cutlass.pipeline as pipeline
import cutlass.utils as utils
import cutlass.utils.blockscaled_layout as blockscaled_utils
from cutlass import Float32, Int32, Int64, Uint32
from cutlass._mlir.dialects import llvm
from cutlass.cute.arch import griddepcontrol_launch_dependents, griddepcontrol_wait
from cutlass.cute.nvgpu import cpasync, tcgen05
from cutlass.cutlass_dsl import T, dsl_user_op
from cutlass.pipeline import PipelineTmaUmma, PipelineUmmaAsync

from ..layers.kernels.dense_blockscaled_gemm_weight_first import (
    Sm100BlockScaledPersistentDenseGemmWeightFirstKernel,
)

# The decode head geometry (the producer's plan checks the same).
HEAD_DIM = 128
ROT_DIM = 64
PAGE = 128


# ---------------------------------------------------------------------------------------------------------------------
# PTX helpers: one instruction per floating-point step, explicit rounding (no contraction).
# ---------------------------------------------------------------------------------------------------------------------
def _asm_f32(asm: str, args, constraints: str, loc=None, ip=None) -> Float32:
    return Float32(
        llvm.inline_asm(
            T.f32(),
            [Float32(a).ir_value(loc=loc, ip=ip) for a in args],
            asm,
            constraints,
            has_side_effects=False,
            is_align_stack=False,
            asm_dialect=llvm.AsmDialect.AD_ATT,
            loc=loc,
            ip=ip,
        )
    )


@dsl_user_op
def fmul_rn(a, b, *, loc=None, ip=None) -> Float32:
    return _asm_f32("mul.rn.f32 $0, $1, $2;", (a, b), "=f,f,f", loc, ip)


@dsl_user_op
def fadd_rn(a, b, *, loc=None, ip=None) -> Float32:
    return _asm_f32("add.rn.f32 $0, $1, $2;", (a, b), "=f,f,f", loc, ip)


@dsl_user_op
def ffma_rn(a, b, c, *, loc=None, ip=None) -> Float32:
    return _asm_f32("fma.rn.f32 $0, $1, $2, $3;", (a, b, c), "=f,f,f,f", loc, ip)


@dsl_user_op
def fneg_ffma_rn(a, b, c, *, loc=None, ip=None) -> Float32:
    """fma.rn(-a, b, c) with the negation its own exact step (the producer's paired = -paired)."""
    return _asm_f32(
        "{\n.reg .f32 t;\nneg.f32 t, $1;\nfma.rn.f32 $0, t, $2, $3;\n}",
        (a, b, c),
        "=f,f,f,f",
        loc,
        ip,
    )


@dsl_user_op
def rms_reciprocal(v, eps, *, loc=None, ip=None) -> Float32:
    """rsqrtf(v / 128 + eps) as nvcc emits it in the producer: fma.rn(v, 2^-7, eps), rsqrt.approx (no ftz)."""
    return _asm_f32(
        "{\n.reg .f32 t;\nfma.rn.f32 t, $1, 0f3C000000, $2;\nrsqrt.approx.f32 $0, t;\n}",
        (v, eps),
        "=f,f,f",
        loc,
        ip,
    )


@dsl_user_op
def rcp_approx_ftz(a, *, loc=None, ip=None) -> Float32:
    return _asm_f32("rcp.approx.ftz.f32 $0, $1;", (a,), "=f,f", loc, ip)


@dsl_user_op
def abs_max(m, a, *, loc=None, ip=None) -> Float32:
    """fmaxf(m, fabsf(a))."""
    return _asm_f32(
        "{\n.reg .f32 t;\nabs.f32 t, $2;\nmax.f32 $0, t, $1;\n}", (m, a), "=f,f,f", loc, ip
    )


@dsl_user_op
def nvfp4_output_scale(narrowed, rcp_sls, local_max, *, loc=None, ip=None) -> Float32:
    """localMax != 0 ? rcpFtz(narrowedScale * rcpFtz(secondLevelScale)) : 0 (quantizeMinimaxM3Fp4x4)."""
    return _asm_f32(
        "{\n.reg .f32 t;\n.reg .pred p;\nmul.rn.f32 t, $1, $2;\nrcp.approx.ftz.f32 t, t;\n"
        "setp.eq.f32 p, $3, 0f00000000;\nselp.f32 $0, 0f00000000, t, p;\n}",
        (narrowed, rcp_sls, local_max),
        "=f,f,f,f",
        loc,
        ip,
    )


@dsl_user_op
def e4m3_scale(value, *, loc=None, ip=None) -> Tuple[Uint32, Float32]:
    """(the E4M3 byte of value, that byte back in fp32): __nv_fp8_e4m3(value) and static_cast<float> of it."""
    res = llvm.inline_asm(
        llvm.StructType.get_literal([T.i32(), T.f32()]),
        [Float32(value).ir_value(loc=loc, ip=ip)],
        "{\n.reg .b16 e, h;\n.reg .b32 z, h2;\nmov.b32 z, 0;\ncvt.rn.satfinite.e4m3x2.f32 e, z, $2;\n"
        "and.b16 e, e, 255;\ncvt.rn.f16x2.e4m3x2 h2, e;\ncvt.u16.u32 h, h2;\ncvt.f32.f16 $1, h;\n"
        "cvt.u32.u16 $0, e;\n}",
        "=r,=f,f",
        has_side_effects=False,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )
    return (
        Uint32(llvm.extractvalue(T.i32(), res, [0], loc=loc, ip=ip)),
        Float32(llvm.extractvalue(T.f32(), res, [1], loc=loc, ip=ip)),
    )


def _asm_u32(asm: str, args, constraints: str, loc=None, ip=None) -> Uint32:
    return Uint32(
        llvm.inline_asm(
            T.i32(),
            [Float32(a).ir_value(loc=loc, ip=ip) for a in args],
            asm,
            constraints,
            has_side_effects=False,
            is_align_stack=False,
            asm_dialect=llvm.AsmDialect.AD_ATT,
            loc=loc,
            ip=ip,
        )
    )


@dsl_user_op
def e4m3x4(e0, e1, e2, e3, *, loc=None, ip=None) -> Uint32:
    """storeFp8HeadElements64<4>'s word: bytes e0, e1, e2, e3 (cvt.rn.satfinite.e4m3x2.f32 hi, lo)."""
    return _asm_u32(
        "{\n.reg .b16 lo, hi;\ncvt.rn.satfinite.e4m3x2.f32 lo, $2, $1;\ncvt.rn.satfinite.e4m3x2.f32 hi, $4, $3;\n"
        "mov.b32 $0, {lo, hi};\n}",
        (e0, e1, e2, e3),
        "=r,f,f,f,f",
        loc,
        ip,
    )


@dsl_user_op
def e2m1x8(q0, q1, q2, q3, q4, q5, q6, q7, *, loc=None, ip=None) -> Uint32:
    """Four E2M1x2 bytes: byte k = cvt.rn.satfinite.e2m1x2.f32(q[2k + 1], q[2k]) (the producer's toE2m1)."""
    return _asm_u32(
        "{\n.reg .b8 b0, b1, b2, b3;\n"
        "cvt.rn.satfinite.e2m1x2.f32 b0, $2, $1;\ncvt.rn.satfinite.e2m1x2.f32 b1, $4, $3;\n"
        "cvt.rn.satfinite.e2m1x2.f32 b2, $6, $5;\ncvt.rn.satfinite.e2m1x2.f32 b3, $8, $7;\n"
        "mov.b32 $0, {b0, b1, b2, b3};\n}",
        (q0, q1, q2, q3, q4, q5, q6, q7),
        "=r,f,f,f,f,f,f,f,f",
        loc,
        ip,
    )


@dsl_user_op
def ld_global_s32(addr, *, loc=None, ip=None) -> Int32:
    return Int32(
        llvm.inline_asm(
            T.i32(),
            [Int64(addr).ir_value(loc=loc, ip=ip)],
            "ld.global.b32 $0, [$1];",
            "=r,l",
            has_side_effects=True,
            is_align_stack=False,
            asm_dialect=llvm.AsmDialect.AD_ATT,
            loc=loc,
            ip=ip,
        )
    )


@dsl_user_op
def ld_global_f32(addr, *, loc=None, ip=None) -> Float32:
    return Float32(
        llvm.inline_asm(
            T.f32(),
            [Int64(addr).ir_value(loc=loc, ip=ip)],
            "ld.global.f32 $0, [$1];",
            "=f,l",
            has_side_effects=True,
            is_align_stack=False,
            asm_dialect=llvm.AsmDialect.AD_ATT,
            loc=loc,
            ip=ip,
        )
    )


@dsl_user_op
def ld_global_nc_bf16_as_f32(addr, *, loc=None, ip=None) -> Float32:
    """One BF16 (a model parameter: read-only) widened to fp32 (exact)."""
    return Float32(
        llvm.inline_asm(
            T.f32(),
            [Int64(addr).ir_value(loc=loc, ip=ip)],
            "{\n.reg .b16 h;\nld.global.nc.b16 h, [$1];\ncvt.f32.bf16 $0, h;\n}",
            "=f,l",
            has_side_effects=True,
            is_align_stack=False,
            asm_dialect=llvm.AsmDialect.AD_ATT,
            loc=loc,
            ip=ip,
        )
    )


@dsl_user_op
def ld_global_nc_v4_f32(addr, *, loc=None, ip=None) -> Tuple[Float32, Float32, Float32, Float32]:
    res = llvm.inline_asm(
        llvm.StructType.get_literal([T.f32(), T.f32(), T.f32(), T.f32()]),
        [Int64(addr).ir_value(loc=loc, ip=ip)],
        "ld.global.nc.v4.f32 {$0, $1, $2, $3}, [$4];",
        "=f,=f,=f,=f,l",
        has_side_effects=True,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )
    return tuple(Float32(llvm.extractvalue(T.f32(), res, [i], loc=loc, ip=ip)) for i in range(4))


@dsl_user_op
def st_shared_f32(addr, value, *, loc=None, ip=None) -> None:
    llvm.inline_asm(
        None,
        [Int32(addr).ir_value(loc=loc, ip=ip), Float32(value).ir_value(loc=loc, ip=ip)],
        "st.shared.f32 [$0], $1;",
        "r,f",
        has_side_effects=True,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )


@dsl_user_op
def ld_shared_v4_f32(addr, *, loc=None, ip=None) -> Tuple[Float32, Float32, Float32, Float32]:
    res = llvm.inline_asm(
        llvm.StructType.get_literal([T.f32(), T.f32(), T.f32(), T.f32()]),
        [Int32(addr).ir_value(loc=loc, ip=ip)],
        "ld.shared.v4.f32 {$0, $1, $2, $3}, [$4];",
        "=f,=f,=f,=f,r",
        has_side_effects=True,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )
    return tuple(Float32(llvm.extractvalue(T.f32(), res, [i], loc=loc, ip=ip)) for i in range(4))


@dsl_user_op
def st_global_v4_b32(addr, w0, w1, w2, w3, *, loc=None, ip=None) -> None:
    llvm.inline_asm(
        None,
        [Int64(addr).ir_value(loc=loc, ip=ip)]
        + [Uint32(w).ir_value(loc=loc, ip=ip) for w in (w0, w1, w2, w3)],
        "st.global.v4.b32 [$0], {$1, $2, $3, $4};",
        "l,r,r,r,r",
        has_side_effects=True,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )


@dsl_user_op
def st_global_v2_b32(addr, w0, w1, *, loc=None, ip=None) -> None:
    llvm.inline_asm(
        None,
        [
            Int64(addr).ir_value(loc=loc, ip=ip),
            Uint32(w0).ir_value(loc=loc, ip=ip),
            Uint32(w1).ir_value(loc=loc, ip=ip),
        ],
        "st.global.v2.b32 [$0], {$1, $2};",
        "l,r,r",
        has_side_effects=True,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )


@dsl_user_op
def st_global_b8(addr, value, *, loc=None, ip=None) -> None:
    llvm.inline_asm(
        None,
        [Int64(addr).ir_value(loc=loc, ip=ip), Uint32(value).ir_value(loc=loc, ip=ip)],
        "{\n.reg .b16 t;\ncvt.u16.u32 t, $1;\nst.global.b8 [$0], t;\n}",
        "l,r",
        has_side_effects=True,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )


# ---------------------------------------------------------------------------------------------------------------------
# The producer's per-row math (trace-time Python over a row's 128 fp32 values; straight-line code)
# ---------------------------------------------------------------------------------------------------------------------
def _rms(vals, eps):
    """The producer's rmsReciprocal for one (token, head slot)."""
    part = []
    for lane in range(HEAD_DIM // 4):
        x = vals[4 * lane : 4 * lane + 4]
        s = fadd_rn(Float32(0.0), ffma_rn(x[0], x[0], fmul_rn(x[1], x[1])))
        s = fadd_rn(s, ffma_rn(x[2], x[2], fmul_rn(x[3], x[3])))
        part.append(s)
    m = 16
    while m >= 1:
        part = [fadd_rn(part[i], part[i + m]) for i in range(m)]
        m //= 2
    return rms_reciprocal(part[0], eps)


def _store_fp8_row(base, out):
    words = [
        e4m3x4(out[4 * k], out[4 * k + 1], out[4 * k + 2], out[4 * k + 3])
        for k in range(HEAD_DIM // 4)
    ]
    for c in range(HEAD_DIM // 16):
        st_global_v4_b32(base + 16 * c, *words[4 * c : 4 * c + 4])


def _store_nvfp4_data(base, data):
    for c in range(HEAD_DIM // 32):
        st_global_v4_b32(base + 16 * c, *data[4 * c : 4 * c + 4])


# ---------------------------------------------------------------------------------------------------------------------
# Two lanes per instruction where the lanes are neighbouring values (register pairs): mul / fma .rn.f32x2 round each
# lane exactly as the scalar instruction does (cute.arch's packed ops, as FlashInfer's fmha helpers use them). The sum
# of squares stays scalar: its operands (x0 of lanes l and l + 1) are not neighbours, and pairing them costs a move per
# value.
# ---------------------------------------------------------------------------------------------------------------------
def _mul2(a, b):
    return cute.arch.mul_packed_f32x2(a, b, rnd="rn")


def _fma2(a, b, c):
    return cute.arch.fma_packed_f32x2(a, b, c, rnd="rn")


@dsl_user_op
def bf16x2_round(lo, hi, *, loc=None, ip=None) -> Tuple[Uint32, Float32, Float32]:
    """(the BF16x2 word, lo and hi rounded to BF16 and back): cvt.rn.bf16x2.f32 as the C store converts a pair, the
    halves widened exactly (bf16 -> fp32 is a 16-bit shift)."""
    res = llvm.inline_asm(
        llvm.StructType.get_literal([T.i32(), T.f32(), T.f32()]),
        [Float32(lo).ir_value(loc=loc, ip=ip), Float32(hi).ir_value(loc=loc, ip=ip)],
        "{\n.reg .b32 w, l, h;\ncvt.rn.bf16x2.f32 w, $4, $3;\nshl.b32 l, w, 16;\nand.b32 h, w, -65536;\n"
        "mov.b32 $0, w;\nmov.b32 $1, l;\nmov.b32 $2, h;\n}",
        "=r,=f,=f,f,f",
        has_side_effects=False,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )
    return (
        Uint32(llvm.extractvalue(T.i32(), res, [0], loc=loc, ip=ip)),
        Float32(llvm.extractvalue(T.f32(), res, [1], loc=loc, ip=ip)),
        Float32(llvm.extractvalue(T.f32(), res, [2], loc=loc, ip=ip)),
    )


def _norm_rope(vals, rms, w_smem, cs, sn):
    """e * (rms * (1 + w)), then RoPE on dims < 64: out[d] = fma(-n[d + 32], sin[d], n[d] * cos[d]) and
    out[d + 32] = fma(n[d], sin[d], n[d + 32] * cos[d]) for d < 32 (the producer's lanes j < 8 and 8 <= j < 16).
    Two lanes per instruction, except out[d] for d < 32 (the scalar fma of the negated partner)."""
    wp = []
    for c in range(HEAD_DIM // 4):
        wp += list(ld_shared_v4_f32(w_smem + 16 * c))
    nrm = [None] * HEAD_DIM
    for d in range(0, HEAD_DIM, 2):
        nrm[d], nrm[d + 1] = _mul2((vals[d], vals[d + 1]), _mul2((rms, rms), (wp[d], wp[d + 1])))
    out = list(nrm)
    half = ROT_DIM // 2
    for d in range(0, half, 2):
        c0, c1 = _mul2((nrm[d], nrm[d + 1]), (cs[d], cs[d + 1]))
        out[d] = fneg_ffma_rn(nrm[d + half], sn[d], c0)
        out[d + 1] = fneg_ffma_rn(nrm[d + half + 1], sn[d + 1], c1)
        out[d + half], out[d + half + 1] = _fma2(
            (nrm[d], nrm[d + 1]),
            (sn[d], sn[d + 1]),
            _mul2((nrm[d + half], nrm[d + half + 1]), (cs[d], cs[d + 1])),
        )
    return out


def _quant_nvfp4_row(out, sls, bf16_exact):
    """quantizeMinimaxM3Fp4x4 over the row's eight SF16 groups: (16 data words, 8 scale bytes). The values are rounded
    to BF16 first (cvt.rn.bf16x2.f32, widened back) unless bf16_exact: they are BF16 already (V: the packed row
    itself), and the rounding is the identity."""
    rcp6 = rcp_approx_ftz(Float32(6.0))
    rcp_sls = rcp_approx_ftz(sls)
    data, scales = [], []
    for g in range(HEAD_DIM // 16):
        if bf16_exact:
            r = list(out[16 * g : 16 * g + 16])
        else:
            r = []
            for i in range(0, 16, 2):
                _w, r0, r1 = bf16x2_round(out[16 * g + i], out[16 * g + i + 1])
                r += [r0, r1]
        m = Float32(0.0)
        for i in range(16):
            m = abs_max(m, r[i])
        enc, narrowed = e4m3_scale(fmul_rn(sls, fmul_rn(rcp6, m)))
        osc = nvfp4_output_scale(narrowed, rcp_sls, m)
        q = []
        for i in range(0, 16, 2):
            q += list(_mul2((osc, osc), (r[i], r[i + 1])))
        data += [e2m1x8(*q[0:8]), e2m1x8(*q[8:16])]
        scales.append(enc)
    return data, scales


def _row_values(tiles, per_subtile):
    """The row's 128 values rounded to BF16 (as fp32) from the fp32 accumulator subtiles: cvt.rn.bf16x2.f32 per
    pair, as the stock epilogue's C conversion rounds them, the halves widened."""
    vals = []
    for d in range(0, HEAD_DIM, 2):
        _, lo, hi = bf16x2_round(
            tiles[d // per_subtile][d % per_subtile],
            tiles[(d + 1) // per_subtile][(d + 1) % per_subtile],
        )
        vals += [lo, hi]
    return vals


def _check_row_split(subtile_cnt, per_subtile):
    if subtile_cnt * per_subtile != HEAD_DIM:
        raise ValueError(
            f"expected one {HEAD_DIM}-column row per thread, got {subtile_cnt} x {per_subtile}"
        )


def _pack_bytes(b0, b1, b2, b3):
    return b0 | (b1 << 8) | (b2 << 16) | (b3 << 24)


class Sm100QkvProducerFoldGemmKernel(Sm100BlockScaledPersistentDenseGemmWeightFirstKernel):
    """The weight-first kernel at the (128, 128) no-swap tactic with the decode producer as its epilogue."""

    def __init__(
        self,
        sf_vec_size: int,
        mma_tiler_mn: Tuple[int, int],
        cluster_shape_mn: Tuple[int, int],
        use_prefetch: bool = False,
        enable_pdl: bool = True,
        weight_prefetch_k_blocks: int = -1,
        num_heads_q: int = 64,
        num_heads_kv: int = 4,
        num_heads_index: int = 4,
    ):
        if tuple(mma_tiler_mn) != (HEAD_DIM, HEAD_DIM) or cluster_shape_mn[0] != 1:
            raise ValueError(
                f"the producer fold needs a ({HEAD_DIM}, {HEAD_DIM}) tile and cluster M 1, got "
                f"{mma_tiler_mn} {cluster_shape_mn}"
            )
        super().__init__(
            sf_vec_size,
            mma_tiler_mn,
            cluster_shape_mn,
            use_prefetch,
            enable_pdl,
            weight_operand="b",
            weight_prefetch_k_blocks=weight_prefetch_k_blocks,
            max_ctas=0,
        )
        self.num_heads_q = num_heads_q
        self.num_heads_kv = num_heads_kv
        self.num_heads_index = num_heads_index
        self.total_heads = num_heads_q + 2 * num_heads_kv + num_heads_index + 1

    # Fully dynamic shape: the parent wrapper's tensors plus the producer's inputs (addresses as Int64).
    @cute.jit
    def wrapper_fold(
        self,
        mA: cute.Tensor,
        mB: cute.Tensor,
        mC: cute.Tensor,
        sf_m: cutlass.Int64,
        sf_n: cutlass.Int64,
        sf_k: cutlass.Int64,
        lv: cutlass.Constexpr,
        a_sf_ptr: cute.Pointer,
        b_sf_ptr: cute.Pointer,
        alpha_tensor: cute.Tensor,
        max_active_clusters: cutlass.Constexpr,
        current_stream,
        q_addr: cutlass.Int64,
        iq_addr: cutlass.Int64,
        kv_addr: cutlass.Int64,
        kvs_addr: cutlass.Int64,
        idx_addr: cutlass.Int64,
        loc_addr: cutlass.Int64,
        pos_addr: cutlass.Int64,
        rope_addr: cutlass.Int64,
        qw_addr: cutlass.Int64,
        kw_addr: cutlass.Int64,
        iqw_addr: cutlass.Int64,
        ikw_addr: cutlass.Int64,
        kvq_addr: cutlass.Int64,
        eps: cutlass.Float32,
        num_pages: cutlass.Int64,
        d_page: cutlass.Int64,
        d_plane: cutlass.Int64,
        d_head: cutlass.Int64,
        s_page: cutlass.Int64,
        s_plane: cutlass.Int64,
        s_head: cutlass.Int64,
        i_page: cutlass.Int64,
    ):
        """FlashInfer's _Sm100BlockScaledGemmCommon.wrapper (MXFP8, no swap) with the producer's inputs."""
        m = cute.size(mA, mode=[0])
        k = cute.size(mA, mode=[1])
        n = cute.size(mB, mode=[0])
        a_tensor = cute.make_tensor(
            mA.iterator,
            layout=cute.make_ordered_layout((m, k, lv), order=(1, 0, 2)),
        )
        b_tensor = cute.make_tensor(
            mB.iterator,
            layout=cute.make_ordered_layout((n, k, lv), order=(1, 0, 2)),
        )
        c_tensor = cute.make_tensor(
            mC.iterator,
            layout=cute.make_ordered_layout((m, n, lv), order=(1, 0, 2)),
        )
        sfa_tensor = cute.make_tensor(
            a_sf_ptr,
            layout=cute.make_ordered_layout(
                (32, 4, sf_m, 4, sf_k, lv),
                order=(2, 1, 4, 0, 3, 5),
            ),
        )
        sfb_tensor = cute.make_tensor(
            b_sf_ptr,
            layout=cute.make_ordered_layout(
                (32, 4, sf_n, 4, sf_k, lv),
                order=(2, 1, 4, 0, 3, 5),
            ),
        )
        fold_args = (
            q_addr,
            iq_addr,
            kv_addr,
            kvs_addr,
            idx_addr,
            loc_addr,
            pos_addr,
            rope_addr,
            qw_addr,
            kw_addr,
            iqw_addr,
            ikw_addr,
            kvq_addr,
            eps,
            num_pages,
            d_page,
            d_plane,
            d_head,
            s_page,
            s_plane,
            s_head,
            i_page,
        )
        self.fold_call(
            a_tensor,
            b_tensor,
            sfa_tensor,
            sfb_tensor,
            c_tensor,
            alpha_tensor,
            max_active_clusters,
            current_stream,
            fold_args,
        )

    @cute.jit
    def fold_call(
        self,
        a_tensor: cute.Tensor,
        b_tensor: cute.Tensor,
        sfa_tensor: cute.Tensor,
        sfb_tensor: cute.Tensor,
        c_tensor: cute.Tensor,
        alpha: cute.Tensor,  # Single-element tensor containing alpha value
        max_active_clusters: cutlass.Constexpr,
        stream: cuda.CUstream,
        fold_args: tuple,
    ):
        """The parent's __call__, launching fold_kernel with the producer's inputs (fold_args)."""
        (
            tiled_mma,
            tiled_mma_sfb,
            tma_atom_a,
            tma_tensor_a,
            tma_atom_b,
            tma_tensor_b,
            tma_atom_sfa,
            tma_tensor_sfa,
            tma_atom_sfb,
            tma_tensor_sfb,
            tma_atom_c,
            tma_tensor_c,
        ) = self._prepare_tma(
            a_tensor,
            b_tensor,
            sfa_tensor,
            sfb_tensor,
            c_tensor,
        )

        # Compute grid size
        self.tile_sched_params, grid = self._compute_grid(
            c_tensor,
            self.cta_tile_shape_mnk,
            self.cluster_shape_mn,
            self.grid_clusters(max_active_clusters),
        )

        self.buffer_align_bytes = 1024

        # Define shared storage for kernel
        @cute.struct
        class SharedStorage:
            ab_full_mbar_ptr: cute.struct.MemRange[cutlass.Int64, self.num_ab_stage]
            ab_empty_mbar_ptr: cute.struct.MemRange[cutlass.Int64, self.num_ab_stage]
            acc_full_mbar_ptr: cute.struct.MemRange[cutlass.Int64, self.num_acc_stage]
            acc_empty_mbar_ptr: cute.struct.MemRange[cutlass.Int64, self.num_acc_stage]
            tmem_dealloc_mbar_ptr: cutlass.Int64
            tmem_holding_buf: cutlass.Int32
            # (EPI_TILE_M, EPI_TILE_N, STAGE)
            sC: cute.struct.Align[
                cute.struct.MemRange[
                    self.c_dtype,
                    cute.cosize(self.c_smem_layout_staged.outer),
                ],
                self.buffer_align_bytes,
            ]
            # (MMA, MMA_M, MMA_K, STAGE)
            sA: cute.struct.Align[
                cute.struct.MemRange[self.a_dtype, cute.cosize(self.a_smem_layout_staged.outer)],
                self.buffer_align_bytes,
            ]
            # (MMA, MMA_N, MMA_K, STAGE)
            sB: cute.struct.Align[
                cute.struct.MemRange[self.b_dtype, cute.cosize(self.b_smem_layout_staged.outer)],
                self.buffer_align_bytes,
            ]
            # (MMA, MMA_M, MMA_K, STAGE)
            sSFA: cute.struct.Align[
                cute.struct.MemRange[self.sf_dtype, cute.cosize(self.sfa_smem_layout_staged)],
                self.buffer_align_bytes,
            ]
            # (MMA, MMA_N, MMA_K, STAGE)
            sSFB: cute.struct.Align[
                cute.struct.MemRange[self.sf_dtype, cute.cosize(self.sfb_smem_layout_staged)],
                self.buffer_align_bytes,
            ]

        self.shared_storage = SharedStorage

        # Launch the kernel synchronously
        self.fold_kernel(
            tiled_mma,
            tiled_mma_sfb,
            tma_atom_a,
            tma_tensor_a,
            tma_atom_b,
            tma_tensor_b,
            tma_atom_sfa,
            tma_tensor_sfa,
            tma_atom_sfb,
            tma_tensor_sfb,
            tma_atom_c,
            tma_tensor_c,
            self.cluster_layout_vmnk,
            self.cluster_layout_sfb_vmnk,
            self.a_smem_layout_staged,
            self.b_smem_layout_staged,
            self.sfa_smem_layout_staged,
            self.sfb_smem_layout_staged,
            self.c_smem_layout_staged,
            self.epi_tile,
            self.tile_sched_params,
            alpha,
            c_tensor,
            *fold_args,
        ).launch(
            grid=grid,
            block=[self.threads_per_cta, 1, 1],
            cluster=(*self.cluster_shape_mn, 1),
            smem=self.shared_storage.size_in_bytes(),  # type: ignore[attr-defined]
            min_blocks_per_mp=1,
            stream=stream,
            use_pdl=self.enable_pdl,
        )
        return

    @cute.kernel
    def fold_kernel(
        self,
        tiled_mma: cute.TiledMma,
        tiled_mma_sfb: cute.TiledMma,
        tma_atom_a: cute.CopyAtom,
        mA_mkl: cute.Tensor,
        tma_atom_b: cute.CopyAtom,
        mB_nkl: cute.Tensor,
        tma_atom_sfa: cute.CopyAtom,
        mSFA_mkl: cute.Tensor,
        tma_atom_sfb: cute.CopyAtom,
        mSFB_nkl: cute.Tensor,
        tma_atom_c: Optional[cute.CopyAtom],
        mC_mnl: cute.Tensor,
        cluster_layout_vmnk: cute.Layout,
        cluster_layout_sfb_vmnk: cute.Layout,
        a_smem_layout_staged: cute.ComposedLayout,
        b_smem_layout_staged: cute.ComposedLayout,
        sfa_smem_layout_staged: cute.Layout,
        sfb_smem_layout_staged: cute.Layout,
        c_smem_layout_staged: Union[cute.Layout, cute.ComposedLayout, None],
        epi_tile: cute.Tile,
        tile_sched_params: utils.PersistentTileSchedulerParams,
        alpha: cute.Tensor,
        mC_gmem: cute.Tensor,
        q_addr: Int64,
        iq_addr: Int64,
        kv_addr: Int64,
        kvs_addr: Int64,
        idx_addr: Int64,
        loc_addr: Int64,
        pos_addr: Int64,
        rope_addr: Int64,
        qw_addr: Int64,
        kw_addr: Int64,
        iqw_addr: Int64,
        ikw_addr: Int64,
        kvq_addr: Int64,
        eps: Float32,
        num_pages: Int64,
        d_page: Int64,
        d_plane: Int64,
        d_head: Int64,
        s_page: Int64,
        s_plane: Int64,
        s_head: Int64,
        i_page: Int64,
    ):
        """
        The parent's kernel with the decode producer as the epilogue warps' branch (see the module docstring).
        """
        # Keep alpha in FP32 for precision: the accumulator is in FP32 and alpha
        # may be a very small scaling factor. Converting to c_dtype (e.g., FP16)
        # before multiplication could cause overflow when acc values are large.
        alpha[0].to(cutlass.Float32)

        warp_idx = cute.arch.warp_idx()
        warp_idx = cute.arch.make_warp_uniform(warp_idx)

        #
        # Prefetch tma desc
        #
        if warp_idx == self.tma_warp_id:
            cpasync.prefetch_descriptor(tma_atom_a)
            cpasync.prefetch_descriptor(tma_atom_b)
            cpasync.prefetch_descriptor(tma_atom_sfa)
            cpasync.prefetch_descriptor(tma_atom_sfb)
            cpasync.prefetch_descriptor(tma_atom_c)

        use_2cta_instrs = cute.size(tiled_mma.thr_id.shape) == 2

        #
        # Setup cta/thread coordinates
        #
        # Coords inside cluster
        bidx, bidy, bidz = cute.arch.block_idx()
        mma_tile_coord_v = bidx % cute.size(tiled_mma.thr_id.shape)
        is_leader_cta = mma_tile_coord_v == 0
        cta_rank_in_cluster = cute.arch.make_warp_uniform(cute.arch.block_idx_in_cluster())
        block_in_cluster_coord_vmnk = cluster_layout_vmnk.get_flat_coord(cta_rank_in_cluster)
        block_in_cluster_coord_sfb_vmnk = cluster_layout_sfb_vmnk.get_flat_coord(
            cta_rank_in_cluster
        )
        # Coord inside cta
        tidx, _, _ = cute.arch.thread_idx()

        #
        # Alloc and init: a+b full/empty, accumulator full/empty, tensor memory dealloc barrier
        #
        smem = utils.SmemAllocator()
        storage = smem.allocate(self.shared_storage)

        tmem_dealloc_mbar_ptr = storage.tmem_dealloc_mbar_ptr.ptr
        tmem_holding_buf = storage.tmem_holding_buf.ptr

        # Initialize mainloop ab_pipeline (barrier) and states
        ab_pipeline_producer_group = pipeline.CooperativeGroup(pipeline.Agent.Thread)
        num_tma_producer = self.num_mcast_ctas_a + self.num_mcast_ctas_b - 1
        ab_pipeline_consumer_group = pipeline.CooperativeGroup(
            pipeline.Agent.Thread, num_tma_producer
        )
        ab_pipeline = PipelineTmaUmma.create(
            barrier_storage=storage.ab_full_mbar_ptr.data_ptr(),
            num_stages=self.num_ab_stage,
            producer_group=ab_pipeline_producer_group,
            consumer_group=ab_pipeline_consumer_group,
            tx_count=self.num_tma_load_bytes,
            cta_layout_vmnk=cluster_layout_vmnk,
        )

        # Initialize acc_pipeline (barrier) and states
        acc_pipeline_producer_group = pipeline.CooperativeGroup(pipeline.Agent.Thread)
        num_acc_consumer_threads = len(self.epilog_warp_id) * (2 if use_2cta_instrs else 1)
        acc_pipeline_consumer_group = pipeline.CooperativeGroup(
            pipeline.Agent.Thread, num_acc_consumer_threads
        )
        acc_pipeline = PipelineUmmaAsync.create(
            barrier_storage=storage.acc_full_mbar_ptr.data_ptr(),
            num_stages=self.num_acc_stage,
            producer_group=acc_pipeline_producer_group,
            consumer_group=acc_pipeline_consumer_group,
            cta_layout_vmnk=cluster_layout_vmnk,
        )

        # Tensor memory dealloc barrier init
        if use_2cta_instrs:
            if warp_idx == self.tma_warp_id:
                num_tmem_dealloc_threads = 32
                with cute.arch.elect_one():
                    cute.arch.mbarrier_init(tmem_dealloc_mbar_ptr, num_tmem_dealloc_threads)
        cute.arch.mbarrier_init_fence()

        # Cluster arrive after barrier init
        if cute.size(self.cluster_shape_mn) > 1:
            cute.arch.cluster_arrive_relaxed(aligned=True)

        #
        # Setup smem tensor A/B/SFA/SFB/C
        #
        # (EPI_TILE_M, EPI_TILE_N, STAGE)
        storage.sC.get_tensor(c_smem_layout_staged.outer, swizzle=c_smem_layout_staged.inner)
        # (MMA, MMA_M, MMA_K, STAGE)
        sA = storage.sA.get_tensor(a_smem_layout_staged.outer, swizzle=a_smem_layout_staged.inner)
        # (MMA, MMA_N, MMA_K, STAGE)
        sB = storage.sB.get_tensor(b_smem_layout_staged.outer, swizzle=b_smem_layout_staged.inner)
        # (MMA, MMA_M, MMA_K, STAGE)
        sSFA = storage.sSFA.get_tensor(sfa_smem_layout_staged)
        # (MMA, MMA_N, MMA_K, STAGE)
        sSFB = storage.sSFB.get_tensor(sfb_smem_layout_staged)

        #
        # Compute multicast mask for A/B/SFA/SFB buffer full
        #
        a_full_mcast_mask = None
        b_full_mcast_mask = None
        sfa_full_mcast_mask = None
        sfb_full_mcast_mask = None
        if cutlass.const_expr(self.is_a_mcast or self.is_b_mcast or use_2cta_instrs):
            a_full_mcast_mask = cpasync.create_tma_multicast_mask(
                cluster_layout_vmnk, block_in_cluster_coord_vmnk, mcast_mode=2
            )
            b_full_mcast_mask = cpasync.create_tma_multicast_mask(
                cluster_layout_vmnk, block_in_cluster_coord_vmnk, mcast_mode=1
            )
            sfa_full_mcast_mask = cpasync.create_tma_multicast_mask(
                cluster_layout_vmnk, block_in_cluster_coord_vmnk, mcast_mode=2
            )
            sfb_full_mcast_mask = cpasync.create_tma_multicast_mask(
                cluster_layout_sfb_vmnk, block_in_cluster_coord_sfb_vmnk, mcast_mode=1
            )

        #
        # Local_tile partition global tensors
        #
        # (bM, bK, RestM, RestK, RestL)
        gA_mkl = cute.local_tile(
            mA_mkl, cute.slice_(self.mma_tiler, (None, 0, None)), (None, None, None)
        )
        # (bN, bK, RestN, RestK, RestL)
        gB_nkl = cute.local_tile(
            mB_nkl, cute.slice_(self.mma_tiler, (0, None, None)), (None, None, None)
        )
        # (bM, bK, RestM, RestK, RestL)
        gSFA_mkl = cute.local_tile(
            mSFA_mkl, cute.slice_(self.mma_tiler, (None, 0, None)), (None, None, None)
        )
        # (bN, bK, RestN, RestK, RestL)
        gSFB_nkl = cute.local_tile(
            mSFB_nkl,
            cute.slice_(self.mma_tiler_sfb, (0, None, None)),
            (None, None, None),
        )
        # (bM, bN, RestM, RestN, RestL)
        gC_mnl = cute.local_tile(
            mC_mnl, cute.slice_(self.mma_tiler, (None, None, 0)), (None, None, None)
        )
        k_block_cnt = cutlass.Int32(cute.size(gA_mkl, mode=[3]))

        #
        # Partition global tensor for TiledMMA_A/B/C
        #
        thr_mma = tiled_mma.get_slice(mma_tile_coord_v)
        thr_mma_sfb = tiled_mma_sfb.get_slice(mma_tile_coord_v)
        # (MMA, MMA_M, MMA_K, RestM, RestK, RestL)
        tCgA = thr_mma.partition_A(gA_mkl)
        # (MMA, MMA_N, MMA_K, RestN, RestK, RestL)
        tCgB = thr_mma.partition_B(gB_nkl)
        # (MMA, MMA_M, MMA_K, RestM, RestK, RestL)
        tCgSFA = thr_mma.partition_A(gSFA_mkl)
        # (MMA, MMA_N, MMA_K, RestN, RestK, RestL)
        tCgSFB = thr_mma_sfb.partition_B(gSFB_nkl)
        # (MMA, MMA_M, MMA_N, RestM, RestN, RestL)
        tCgC = thr_mma.partition_C(gC_mnl)

        #
        # Partition global/shared tensor for TMA load A/B
        #
        # TMA load A partition_S/D
        a_cta_layout = cute.make_layout(cute.slice_(cluster_layout_vmnk, (0, 0, None, 0)).shape)
        # ((atom_v, rest_v), STAGE)
        # ((atom_v, rest_v), RestM, RestK, RestL)
        tAsA, tAgA = cpasync.tma_partition(
            tma_atom_a,
            block_in_cluster_coord_vmnk[2],
            a_cta_layout,
            cute.group_modes(sA, 0, 3),
            cute.group_modes(tCgA, 0, 3),
        )
        # TMA load B partition_S/D
        b_cta_layout = cute.make_layout(cute.slice_(cluster_layout_vmnk, (0, None, 0, 0)).shape)
        # ((atom_v, rest_v), STAGE)
        # ((atom_v, rest_v), RestN, RestK, RestL)
        tBsB, tBgB = cpasync.tma_partition(
            tma_atom_b,
            block_in_cluster_coord_vmnk[1],
            b_cta_layout,
            cute.group_modes(sB, 0, 3),
            cute.group_modes(tCgB, 0, 3),
        )

        #  TMA load SFA partition_S/D
        sfa_cta_layout = a_cta_layout
        # ((atom_v, rest_v), STAGE)
        # ((atom_v, rest_v), RestM, RestK, RestL)
        tAsSFA, tAgSFA = cute.nvgpu.cpasync.tma_partition(
            tma_atom_sfa,
            block_in_cluster_coord_vmnk[2],
            sfa_cta_layout,
            cute.group_modes(sSFA, 0, 3),
            cute.group_modes(tCgSFA, 0, 3),
        )
        tAsSFA = cute.filter_zeros(tAsSFA)
        tAgSFA = cute.filter_zeros(tAgSFA)

        # TMA load SFB partition_S/D
        sfb_cta_layout = cute.make_layout(
            cute.slice_(cluster_layout_sfb_vmnk, (0, None, 0, 0)).shape
        )
        # ((atom_v, rest_v), STAGE)
        # ((atom_v, rest_v), RestN, RestK, RestL)
        tBsSFB, tBgSFB = cute.nvgpu.cpasync.tma_partition(
            tma_atom_sfb,
            block_in_cluster_coord_sfb_vmnk[1],
            sfb_cta_layout,
            cute.group_modes(sSFB, 0, 3),
            cute.group_modes(tCgSFB, 0, 3),
        )
        tBsSFB = cute.filter_zeros(tBsSFB)
        tBgSFB = cute.filter_zeros(tBgSFB)

        #
        # Partition shared/tensor memory tensor for TiledMMA_A/B/C
        #
        # (MMA, MMA_M, MMA_K, STAGE)
        tCrA = tiled_mma.make_fragment_A(sA)
        # (MMA, MMA_N, MMA_K, STAGE)
        tCrB = tiled_mma.make_fragment_B(sB)
        # (MMA, MMA_M, MMA_N)
        acc_shape = tiled_mma.partition_shape_C(self.mma_tiler[:2])
        # (MMA, MMA_M, MMA_N, STAGE)
        if cutlass.const_expr(self.overlapping_accum):
            num_acc_stage_overlapped = 2
            tCtAcc_fake = tiled_mma.make_fragment_C(
                cute.append(acc_shape, num_acc_stage_overlapped)
            )
            # (MMA, MMA_M, MMA_N, STAGE)
            tCtAcc_fake = cute.make_tensor(
                tCtAcc_fake.iterator,
                cute.make_layout(
                    tCtAcc_fake.shape,
                    stride=(
                        tCtAcc_fake.stride[0],
                        tCtAcc_fake.stride[1],
                        tCtAcc_fake.stride[2],
                        (256 - self.num_sf_tmem_cols) * tCtAcc_fake.stride[0][1],
                    ),
                ),
            )
        else:
            # (MMA, MMA_M, MMA_N, STAGE)
            tCtAcc_fake = tiled_mma.make_fragment_C(cute.append(acc_shape, self.num_acc_stage))

        #
        # Weight first: L2-prefetch this CTA's first-tile weight (and its scale factors) before the grid-dependency
        # wait. Same slices as the TMA load loop below; nothing is written and nothing that a predecessor produces
        # (activation, its scale factors, C) is touched before the wait.
        #
        if cutlass.const_expr(self.weight_prefetch_k_blocks != 0):
            if warp_idx == self.tma_warp_id:
                wf_sched = utils.StaticPersistentTileScheduler.create(
                    tile_sched_params, cute.arch.block_idx(), cute.arch.grid_dim()
                )
                wf_tile = wf_sched.initial_work_tile_info()
                if wf_tile.is_valid_tile:
                    wf_tile_coord = wf_tile.tile_idx
                    wf_mma_tile_coord_mnl = (
                        wf_tile_coord[0] // cute.size(tiled_mma.thr_id.shape),
                        wf_tile_coord[1],
                        wf_tile_coord[2],
                    )
                    wf_k_block_cnt = k_block_cnt
                    if cutlass.const_expr(self.weight_prefetch_k_blocks > 0):
                        wf_k_block_cnt = min(self.weight_prefetch_k_blocks, k_block_cnt)
                    if cutlass.const_expr(self.weight_operand == "a"):
                        tWgW_slice = tAgA[
                            (None, wf_mma_tile_coord_mnl[0], None, wf_mma_tile_coord_mnl[2])
                        ]
                        tWgSFW_slice = tAgSFA[
                            (None, wf_mma_tile_coord_mnl[0], None, wf_mma_tile_coord_mnl[2])
                        ]
                        for wf_k_block in cutlass.range(0, wf_k_block_cnt, unroll=1):
                            cute.prefetch(tma_atom_a, tWgW_slice[(None, wf_k_block)])
                            cute.prefetch(tma_atom_sfa, tWgSFW_slice[(None, wf_k_block)])
                    else:
                        tWgW_slice = tBgB[
                            (None, wf_mma_tile_coord_mnl[1], None, wf_mma_tile_coord_mnl[2])
                        ]
                        wf_slice_n = wf_mma_tile_coord_mnl[1]
                        if cutlass.const_expr(self.cta_tile_shape_mnk[1] == 64):
                            wf_slice_n = wf_mma_tile_coord_mnl[1] // 2
                        tWgSFW_slice = tBgSFB[(None, wf_slice_n, None, wf_mma_tile_coord_mnl[2])]
                        for wf_k_block in cutlass.range(0, wf_k_block_cnt, unroll=1):
                            cute.prefetch(tma_atom_b, tWgW_slice[(None, wf_k_block)])
                            cute.prefetch(tma_atom_sfb, tWgSFW_slice[(None, wf_k_block)])

        #
        # Cluster wait before tensor memory alloc
        #
        if cute.size(self.cluster_shape_mn) > 1:
            cute.arch.cluster_wait()
        else:
            cute.arch.barrier(
                barrier_id=self.cta_sync_bar_id, number_of_threads=self.threads_per_cta
            )

        # PDL bookend: griddepcontrol_wait is always emitted; the actual PDL
        # behavior is controlled by use_pdl= in .launch(). The griddepcontrol
        # instructions are effectively no-ops when PDL is not enabled at
        # the driver level.
        griddepcontrol_wait()

        #
        # Specialized TMA load warp
        #
        if warp_idx == self.tma_warp_id:
            #
            # Persistent tile scheduling loop
            #
            tile_sched = utils.StaticPersistentTileScheduler.create(
                tile_sched_params, cute.arch.block_idx(), cute.arch.grid_dim()
            )
            work_tile = tile_sched.initial_work_tile_info()

            ab_producer_state = pipeline.make_pipeline_state(
                pipeline.PipelineUserType.Producer, self.num_ab_stage
            )

            while work_tile.is_valid_tile:
                # Get tile coord from tile scheduler
                cur_tile_coord = work_tile.tile_idx
                mma_tile_coord_mnl = (
                    cur_tile_coord[0] // cute.size(tiled_mma.thr_id.shape),
                    cur_tile_coord[1],
                    cur_tile_coord[2],
                )

                #
                # Slice to per mma tile index
                #
                # ((atom_v, rest_v), RestK)
                tAgA_slice = tAgA[(None, mma_tile_coord_mnl[0], None, mma_tile_coord_mnl[2])]
                # ((atom_v, rest_v), RestK)
                tBgB_slice = tBgB[(None, mma_tile_coord_mnl[1], None, mma_tile_coord_mnl[2])]

                # ((atom_v, rest_v), RestK)
                tAgSFA_slice = tAgSFA[(None, mma_tile_coord_mnl[0], None, mma_tile_coord_mnl[2])]
                slice_n = mma_tile_coord_mnl[1]
                if cutlass.const_expr(self.cta_tile_shape_mnk[1] == 64):
                    slice_n = mma_tile_coord_mnl[1] // 2
                # ((atom_v, rest_v), RestK)
                tBgSFB_slice = tBgSFB[(None, slice_n, None, mma_tile_coord_mnl[2])]

                if cutlass.const_expr(self.use_prefetch):
                    # Prefetch both A and B (default behavior)
                    for pf_k_block in cutlass.range(
                        0, min(self.prefetch_dist, k_block_cnt), unroll=1
                    ):
                        cute.prefetch(
                            tma_atom_a,
                            tAgA_slice[(None, pf_k_block)],
                        )
                        cute.prefetch(
                            tma_atom_b,
                            tBgB_slice[(None, pf_k_block)],
                        )
                        cute.prefetch(
                            tma_atom_sfa,
                            tAgSFA_slice[(None, pf_k_block)],
                        )
                        cute.prefetch(
                            tma_atom_sfb,
                            tBgSFB_slice[(None, pf_k_block)],
                        )

                # Peek (try_wait) AB buffer empty for k_block = prefetch_k_block_cnt
                ab_producer_state.reset_count()
                peek_ab_empty_status = cutlass.Boolean(1)
                if ab_producer_state.count < k_block_cnt:
                    peek_ab_empty_status = ab_pipeline.producer_try_acquire(ab_producer_state)
                #
                # Tma load loop
                #
                for k_block in cutlass.range(0, k_block_cnt, 1, unroll=1):
                    # Conditionally wait for AB buffer empty
                    ab_pipeline.producer_acquire(ab_producer_state, peek_ab_empty_status)

                    # TMA load A/B/SFA/SFB
                    cute.copy(
                        tma_atom_a,
                        tAgA_slice[(None, ab_producer_state.count)],
                        tAsA[(None, ab_producer_state.index)],
                        tma_bar_ptr=ab_pipeline.producer_get_barrier(ab_producer_state),
                        mcast_mask=a_full_mcast_mask,
                    )
                    cute.copy(
                        tma_atom_b,
                        tBgB_slice[(None, ab_producer_state.count)],
                        tBsB[(None, ab_producer_state.index)],
                        tma_bar_ptr=ab_pipeline.producer_get_barrier(ab_producer_state),
                        mcast_mask=b_full_mcast_mask,
                    )
                    cute.copy(
                        tma_atom_sfa,
                        tAgSFA_slice[(None, ab_producer_state.count)],
                        tAsSFA[(None, ab_producer_state.index)],
                        tma_bar_ptr=ab_pipeline.producer_get_barrier(ab_producer_state),
                        mcast_mask=sfa_full_mcast_mask,
                    )
                    cute.copy(
                        tma_atom_sfb,
                        tBgSFB_slice[(None, ab_producer_state.count)],
                        tBsSFB[(None, ab_producer_state.index)],
                        tma_bar_ptr=ab_pipeline.producer_get_barrier(ab_producer_state),
                        mcast_mask=sfb_full_mcast_mask,
                    )

                    # Prefetch: Rolling prefetch for next tiles
                    if cutlass.const_expr(self.use_prefetch):
                        if k_block < k_block_cnt - self.prefetch_dist:
                            future_k_block = ab_producer_state.count + self.prefetch_dist
                            # Prefetch both A and B (default behavior)
                            cute.prefetch(
                                tma_atom_a,
                                tAgA_slice[(None, future_k_block)],
                            )
                            cute.prefetch(
                                tma_atom_b,
                                tBgB_slice[(None, future_k_block)],
                            )
                            cute.prefetch(
                                tma_atom_sfa,
                                tAgSFA_slice[(None, future_k_block)],
                            )
                            cute.prefetch(
                                tma_atom_sfb,
                                tBgSFB_slice[(None, future_k_block)],
                            )

                    # Peek (try_wait) AB buffer empty for k_block = prefetch_k_block_cnt + k_block + 1
                    ab_producer_state.advance()
                    peek_ab_empty_status = cutlass.Boolean(1)
                    if ab_producer_state.count < k_block_cnt:
                        peek_ab_empty_status = ab_pipeline.producer_try_acquire(ab_producer_state)

                #
                # Advance to next tile
                #
                tile_sched.advance_to_next_work()
                work_tile = tile_sched.get_current_work()

            #
            # Wait A/B buffer empty
            #
            ab_pipeline.producer_tail(ab_producer_state)

        #
        # Specialized MMA warp
        #
        if warp_idx == self.mma_warp_id:
            #
            # Bar sync for retrieve tensor memory ptr from shared mem
            #
            tmem_ptr_read_threads = 32 * len((self.mma_warp_id, *self.epilog_warp_id))
            cute.arch.barrier(
                barrier_id=self.tmem_ptr_sync_bar_id,
                number_of_threads=tmem_ptr_read_threads,
            )

            #
            # Retrieving tensor memory ptr and make accumulator/SFA/SFB tensor
            #
            # Make accumulator tmem tensor
            acc_tmem_ptr = cute.arch.retrieve_tmem_ptr(
                self.acc_dtype,
                alignment=16,
                ptr_to_buffer_holding_addr=tmem_holding_buf,
            )
            # (MMA, MMA_M, MMA_N, STAGE)
            tCtAcc_base = cute.make_tensor(acc_tmem_ptr, tCtAcc_fake.layout)

            # Make SFA tmem tensor
            sfa_tmem_ptr = cute.recast_ptr(
                acc_tmem_ptr + self.num_accumulator_tmem_cols,
                dtype=self.sf_dtype,
            )
            # (MMA, MMA_M, MMA_K)
            tCtSFA_layout = blockscaled_utils.make_tmem_layout_sfa(
                tiled_mma,
                self.mma_tiler,
                self.sf_vec_size,
                cute.slice_(sfa_smem_layout_staged, (None, None, None, 0)),
            )
            tCtSFA = cute.make_tensor(sfa_tmem_ptr, tCtSFA_layout)

            # Make SFB tmem tensor
            sfb_tmem_ptr = cute.recast_ptr(
                acc_tmem_ptr + self.num_accumulator_tmem_cols + self.num_sfa_tmem_cols,
                dtype=self.sf_dtype,
            )
            # (MMA, MMA_N, MMA_K)
            tCtSFB_layout = blockscaled_utils.make_tmem_layout_sfb(
                tiled_mma,
                self.mma_tiler,
                self.sf_vec_size,
                cute.slice_(sfb_smem_layout_staged, (None, None, None, 0)),
            )
            tCtSFB = cute.make_tensor(sfb_tmem_ptr, tCtSFB_layout)
            #
            # Partition for S2T copy of SFA/SFB
            #
            tiled_copy_s2t_sfa, tCsSFA_compact_s2t, tCtSFA_compact_s2t = (
                self.mainloop_s2t_copy_and_partition(sSFA, tCtSFA)
            )
            tiled_copy_s2t_sfb, tCsSFB_compact_s2t, tCtSFB_compact_s2t = (
                self.mainloop_s2t_copy_and_partition(sSFB, tCtSFB)
            )

            #
            # Persistent tile scheduling loop
            #
            tile_sched = utils.StaticPersistentTileScheduler.create(
                tile_sched_params, cute.arch.block_idx(), cute.arch.grid_dim()
            )
            work_tile = tile_sched.initial_work_tile_info()

            ab_consumer_state = pipeline.make_pipeline_state(
                pipeline.PipelineUserType.Consumer, self.num_ab_stage
            )
            acc_producer_state = pipeline.make_pipeline_state(
                pipeline.PipelineUserType.Producer, self.num_acc_stage
            )

            while work_tile.is_valid_tile:
                # Get tile coord from tile scheduler
                cur_tile_coord = work_tile.tile_idx
                mma_tile_coord_mnl = (
                    cur_tile_coord[0] // cute.size(tiled_mma.thr_id.shape),
                    cur_tile_coord[1],
                    cur_tile_coord[2],
                )

                if cutlass.const_expr(self.overlapping_accum):
                    acc_stage_index = acc_producer_state.phase ^ 1
                else:
                    acc_stage_index = acc_producer_state.index

                # Set tensor memory buffer for current tile
                # (MMA, MMA_M, MMA_N)
                tCtAcc = tCtAcc_base[(None, None, None, acc_stage_index)]

                # Peek (try_wait) AB buffer full for k_block = 0
                ab_consumer_state.reset_count()
                peek_ab_full_status = cutlass.Boolean(1)
                if ab_consumer_state.count < k_block_cnt and is_leader_cta:
                    peek_ab_full_status = ab_pipeline.consumer_try_wait(ab_consumer_state)

                #
                # Wait for accumulator buffer empty
                #
                if is_leader_cta:
                    acc_pipeline.producer_acquire(acc_producer_state)

                tCtSFB_mma = tCtSFB
                if cutlass.const_expr(self.cta_tile_shape_mnk[1] == 192):
                    # If this is an ODD tile, shift the TMEM start address for cta_tile_shape_n=192 case by two words
                    # (ignores first 64 columns of SFB)
                    offset = (
                        cutlass.Int32(2) if mma_tile_coord_mnl[1] % 2 == 1 else cutlass.Int32(0)
                    )
                    shifted_ptr = cute.recast_ptr(
                        acc_tmem_ptr
                        + self.num_accumulator_tmem_cols
                        + self.num_sfa_tmem_cols
                        + offset,
                        dtype=self.sf_dtype,
                    )
                    tCtSFB_mma = cute.make_tensor(shifted_ptr, tCtSFB_layout)
                elif cutlass.const_expr(self.cta_tile_shape_mnk[1] == 64):
                    # Move in increments of 64 columns of SFB
                    offset = cutlass.Int32((mma_tile_coord_mnl[1] % 2) * 2)
                    shifted_ptr = cute.recast_ptr(
                        acc_tmem_ptr
                        + self.num_accumulator_tmem_cols
                        + self.num_sfa_tmem_cols
                        + offset,
                        dtype=self.sf_dtype,
                    )
                    tCtSFB_mma = cute.make_tensor(shifted_ptr, tCtSFB_layout)

                #
                # Reset the ACCUMULATE field for each tile
                #
                tiled_mma.set(tcgen05.Field.ACCUMULATE, False)

                #
                # Mma mainloop
                #
                for _k_block in range(k_block_cnt):
                    if is_leader_cta:
                        # Conditionally wait for AB buffer full
                        ab_pipeline.consumer_wait(ab_consumer_state, peek_ab_full_status)

                        #  Copy SFA/SFB from smem to tmem
                        s2t_stage_coord = (
                            None,
                            None,
                            None,
                            None,
                            ab_consumer_state.index,
                        )
                        tCsSFA_compact_s2t_staged = tCsSFA_compact_s2t[s2t_stage_coord]
                        tCsSFB_compact_s2t_staged = tCsSFB_compact_s2t[s2t_stage_coord]
                        cute.copy(
                            tiled_copy_s2t_sfa,
                            tCsSFA_compact_s2t_staged,
                            tCtSFA_compact_s2t,
                        )
                        cute.copy(
                            tiled_copy_s2t_sfb,
                            tCsSFB_compact_s2t_staged,
                            tCtSFB_compact_s2t,
                        )

                        # tCtAcc += tCrA * tCrSFA * tCrB * tCrSFB
                        num_kphases = cute.size(tCrA, mode=[2])
                        for kphase_idx in cutlass.range(num_kphases, unroll_full=True):
                            kphase_coord = (
                                None,
                                None,
                                kphase_idx,
                                ab_consumer_state.index,
                            )

                            # Set SFA/SFB tensor to tiled_mma
                            sf_kphase_coord = (None, None, kphase_idx)
                            tiled_mma.set(
                                tcgen05.Field.SFA,
                                tCtSFA[sf_kphase_coord].iterator,
                            )
                            tiled_mma.set(
                                tcgen05.Field.SFB,
                                tCtSFB_mma[sf_kphase_coord].iterator,
                            )

                            cute.gemm(
                                tiled_mma,
                                tCtAcc,
                                tCrA[kphase_coord],
                                tCrB[kphase_coord],
                                tCtAcc,
                            )

                            # Enable accumulate on tCtAcc after first kphase
                            tiled_mma.set(tcgen05.Field.ACCUMULATE, True)

                        # Async arrive AB buffer empty
                        ab_pipeline.consumer_release(ab_consumer_state)

                    # Peek (try_wait) AB buffer full for k_block = k_block + 1
                    ab_consumer_state.advance()
                    peek_ab_full_status = cutlass.Boolean(1)
                    if ab_consumer_state.count < k_block_cnt:
                        if is_leader_cta:
                            peek_ab_full_status = ab_pipeline.consumer_try_wait(ab_consumer_state)

                #
                # Async arrive accumulator buffer full
                #
                if is_leader_cta:
                    acc_pipeline.producer_commit(acc_producer_state)
                acc_producer_state.advance()

                #
                # Advance to next tile
                #
                tile_sched.advance_to_next_work()
                work_tile = tile_sched.get_current_work()

            #
            # Wait for accumulator buffer empty
            #
            acc_pipeline.producer_tail(acc_producer_state)
        #
        # Specialized epilogue warps: the decode producer on the accumulator, one (token, head slot) per thread
        #
        if warp_idx < self.mma_warp_id:
            #
            # Alloc tensor memory buffer
            #
            if warp_idx == self.epilog_warp_id[0]:
                cute.arch.alloc_tmem(
                    self.num_tmem_alloc_cols,
                    tmem_holding_buf,
                    is_two_cta=use_2cta_instrs,
                )

            #
            # Bar sync for retrieve tensor memory ptr from shared memory
            #
            tmem_ptr_read_threads = 32 * len((self.mma_warp_id, *self.epilog_warp_id))
            cute.arch.barrier(
                barrier_id=self.tmem_ptr_sync_bar_id,
                number_of_threads=tmem_ptr_read_threads,
            )

            #
            # Retrieving tensor memory ptr and make accumulator tensor
            #
            acc_tmem_ptr = cute.arch.retrieve_tmem_ptr(
                self.acc_dtype,
                alignment=16,
                ptr_to_buffer_holding_addr=tmem_holding_buf,
            )
            # (MMA, MMA_M, MMA_N, STAGE)
            tCtAcc_base = cute.make_tensor(acc_tmem_ptr, tCtAcc_fake.layout)

            #
            # Partition for epilogue (the stock TMEM load: 32x32b, thread t <-> accumulator row t)
            #
            epi_tidx = tidx
            tiled_copy_t2r, tTR_tAcc_base, tTR_rAcc = self.epilog_tmem_copy_and_partition(
                epi_tidx, tCtAcc_base, tCgC, epi_tile, use_2cta_instrs
            )
            epilog_threads = 32 * len(self.epilog_warp_id)
            # The C staging buffer holds no C here (nothing is TMA-stored): its first 512 bytes take the head slot's
            # 1 + norm weight, which every thread reads.
            w_smem = storage.sC.data_ptr().toint()
            num_rows = cute.size(mC_gmem, mode=[0])
            k_begin = self.num_heads_q
            v_begin = k_begin + self.num_heads_kv
            iq_begin = v_begin + self.num_heads_kv
            ik_head = iq_begin + self.num_heads_index
            kvq1 = ld_global_f32(kvq_addr + 4)
            kvq2 = ld_global_f32(kvq_addr + 8)
            one_f32 = fadd_rn(
                Float32(0.5), Float32(0.5)
            )  # 1.0 as a value (index-K's second-level scale)

            #
            # Persistent tile scheduling loop
            #
            tile_sched = utils.StaticPersistentTileScheduler.create(
                tile_sched_params, cute.arch.block_idx(), cute.arch.grid_dim()
            )
            work_tile = tile_sched.initial_work_tile_info()

            acc_consumer_state = pipeline.make_pipeline_state(
                pipeline.PipelineUserType.Consumer, self.num_acc_stage
            )

            while work_tile.is_valid_tile:
                # Get tile coord from tile scheduler
                cur_tile_coord = work_tile.tile_idx
                mma_tile_coord_mnl = (
                    cur_tile_coord[0] // cute.size(tiled_mma.thr_id.shape),
                    cur_tile_coord[1],
                    cur_tile_coord[2],
                )
                acc_stage_index = acc_consumer_state.index

                # Set tensor memory buffer for current tile
                # (T2R, T2R_M, T2R_N, EPI_M, EPI_M)
                tTR_tAcc = tTR_tAcc_base[(None, None, None, None, None, acc_stage_index)]
                tTR_tAcc = cute.group_modes(tTR_tAcc, 3, cute.rank(tTR_tAcc))

                #
                # While the MMA runs: this row's position, cache slot and RoPE row, the slot's norm weight
                #
                head = mma_tile_coord_mnl[1]
                token = mma_tile_coord_mnl[0] * self.cta_tile_shape_mnk[0] + epi_tidx
                tok = cutlass.min(token, num_rows - 1)
                pos = ld_global_s32(pos_addr + Int64(tok) * 4)
                slot = ld_global_s32(loc_addr + Int64(tok) * 4)
                rope_row = rope_addr + Int64(pos) * (4 * ROT_DIM)
                cs = []
                sn = []
                for c in cutlass.range_constexpr(ROT_DIM // 8):
                    cs += list(ld_global_nc_v4_f32(rope_row + 16 * c))
                for c in cutlass.range_constexpr(ROT_DIM // 8):
                    sn += list(ld_global_nc_v4_f32(rope_row + 2 * ROT_DIM + 16 * c))
                is_q = head < k_begin
                is_k = cutlass.and_(head >= k_begin, head < v_begin)
                is_v = cutlass.and_(head >= v_begin, head < iq_begin)
                is_iq = cutlass.and_(head >= iq_begin, head < ik_head)
                w_addr = Int64(cutlass.select_(is_iq, iqw_addr, ikw_addr))
                w_addr = Int64(cutlass.select_(is_k, kw_addr, w_addr))
                w_addr = Int64(cutlass.select_(is_q, qw_addr, w_addr))
                w_plus = fadd_rn(
                    Float32(1.0), ld_global_nc_bf16_as_f32(w_addr + Int64(epi_tidx) * 2)
                )
                # Every thread is done with the previous tile's weight.
                cute.arch.barrier(
                    barrier_id=self.epilog_sync_bar_id, number_of_threads=epilog_threads
                )
                st_shared_f32(w_smem + epi_tidx * 4, w_plus)
                cute.arch.barrier(
                    barrier_id=self.epilog_sync_bar_id, number_of_threads=epilog_threads
                )

                #
                # Wait for accumulator buffer full, then the row's fp32 accumulators (rounded to BF16 below as the
                # stock epilogue rounds them; alpha is 1: the pinned GEMMs pass none)
                #
                acc_pipeline.consumer_wait(acc_consumer_state)
                subtile_cnt = cute.size(tTR_tAcc.shape, mode=[3])
                per_subtile = cute.size(tTR_rAcc)
                _check_row_split(subtile_cnt, per_subtile)
                row_tiles = []
                for subtile_idx in cutlass.range_constexpr(subtile_cnt):
                    tTR_rA = cute.make_rmem_tensor(tTR_rAcc.shape, self.acc_dtype)
                    cute.copy(tiled_copy_t2r, tTR_tAcc[(None, None, None, subtile_idx)], tTR_rA)
                    row_tiles.append(tTR_rA)
                # Async arrive accumulator buffer empty (the row is in registers)
                cute.arch.fence_view_async_tmem_load()
                with cute.arch.elect_one():
                    acc_pipeline.consumer_release(acc_consumer_state)
                acc_consumer_state.advance()

                row_ok = cutlass.and_(token < num_rows, head < self.total_heads)
                if row_ok:
                    vals = _row_values(row_tiles, per_subtile)
                    page = slot >> 7
                    within = slot & (PAGE - 1)
                    slot_ok = cutlass.and_(slot >= 0, Int64(page) < num_pages)
                    if cutlass.or_(is_q, is_iq):
                        out = _norm_rope(vals, _rms(vals, eps), w_smem, cs, sn)
                        q_base = q_addr + (Int64(token) * self.num_heads_q + Int64(head)) * HEAD_DIM
                        iq_base = (
                            iq_addr
                            + (Int64(token) * self.num_heads_index + Int64(head - iq_begin))
                            * HEAD_DIM
                        )
                        _store_fp8_row(Int64(cutlass.select_(is_q, q_base, iq_base)), out)
                    elif is_v:
                        if slot_ok:
                            data, scales = _quant_nvfp4_row(vals, kvq2, True)
                            hk = Int64(head - v_begin)
                            _store_nvfp4_data(
                                kv_addr
                                + Int64(page) * d_page
                                + d_plane
                                + hk * d_head
                                + Int64(within) * (HEAD_DIM // 2),
                                data,
                            )
                            # The 4x4 token-quad scale swizzle: (within / 4) * 32 + column * 4 + within % 4.
                            s_base = (
                                kvs_addr
                                + Int64(page) * s_page
                                + s_plane
                                + hk * s_head
                                + Int64(within >> 2) * 32
                                + Int64(within & 3)
                            )
                            for g in cutlass.range_constexpr(HEAD_DIM // 16):
                                st_global_b8(s_base + 4 * g, scales[g])
                    else:
                        if slot_ok:
                            out = _norm_rope(vals, _rms(vals, eps), w_smem, cs, sn)
                            data, scales = _quant_nvfp4_row(
                                out, Float32(cutlass.select_(is_k, kvq1, one_f32)), False
                            )
                            hk = Int64(head - k_begin)
                            k_data = (
                                kv_addr
                                + Int64(page) * d_page
                                + hk * d_head
                                + Int64(within) * (HEAD_DIM // 2)
                            )
                            k_scale = (
                                kvs_addr
                                + Int64(page) * s_page
                                + hk * s_head
                                + Int64(within) * (HEAD_DIM // 16)
                            )
                            i_data = (
                                idx_addr + Int64(page) * i_page + Int64(within) * (HEAD_DIM // 2)
                            )
                            i_scale = (
                                idx_addr
                                + Int64(page) * i_page
                                + PAGE * (HEAD_DIM // 2)
                                + Int64(within) * (HEAD_DIM // 16)
                            )
                            _store_nvfp4_data(Int64(cutlass.select_(is_k, k_data, i_data)), data)
                            st_global_v2_b32(
                                Int64(cutlass.select_(is_k, k_scale, i_scale)),
                                _pack_bytes(*scales[0:4]),
                                _pack_bytes(*scales[4:8]),
                            )

                #
                # Advance to next tile
                #
                tile_sched.advance_to_next_work()
                work_tile = tile_sched.get_current_work()

            #
            # Dealloc the tensor memory buffer
            #
            if warp_idx == self.epilog_warp_id[0]:
                cute.arch.relinquish_tmem_alloc_permit(is_two_cta=use_2cta_instrs)
            cute.arch.barrier(barrier_id=self.epilog_sync_bar_id, number_of_threads=epilog_threads)
            if warp_idx == self.epilog_warp_id[0]:
                if use_2cta_instrs:
                    cute.arch.mbarrier_arrive(tmem_dealloc_mbar_ptr, cta_rank_in_cluster ^ 1)
                    cute.arch.mbarrier_wait(tmem_dealloc_mbar_ptr, 0)
                cute.arch.dealloc_tmem(
                    acc_tmem_ptr, self.num_tmem_alloc_cols, is_two_cta=use_2cta_instrs
                )
        griddepcontrol_launch_dependents()


Sm100QkvProducerFoldGemmKernel.fold_kernel.set_name_prefix(
    Sm100QkvProducerFoldGemmKernel.__name__,
    remove_cutlass_symbol=True,
    keep_mangled_name=False,
)


def fake_fold_args():
    """Placeholders for wrapper_fold's producer arguments at cute.compile time (their types only)."""
    return tuple([Int64(0)] * 13 + [Float32(1e-6)] + [Int64(0)] * 8)
