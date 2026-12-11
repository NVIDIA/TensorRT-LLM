# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The decode producer as a phase of the TP4 QKV GEMV producer fold (d16p_qkvfold_kernel), at 16 query heads per rank
(packed heads: 16 q, k, v, index_q, index_k): q / k / index-q / index-k RMSNorm + NeoX partial RoPE, NVFP4 K / V and FP8
or NVFP4 index-K cache insert, FP8 q / index-q out. The TP4 producer it replaces (ops/attention/m3_producer_nvfp4_idxk,
producerPw.cu's kernel with the NVFP4 index-K branch) runs the same per-(token, head) warp layout and arithmetic, so the
outputs match it byte for byte: 1 KV head, 1 index head, head_dim 128, rotary_dim 64, page 128. One work item = one
decode token; the CTA's warp w (< 12) owns packed head w of it, lane l holds elements [4l, 4l + 4) exactly as the C++
kernel, so every reduction (the RMS sum of squares, the RoPE pair exchange, the NVFP4 block max) runs the same shuffle
tree in the same order. Every floating-point operation is written as its PTX instruction (mul.rn / add.rn / fma.rn /
rsqrt.approx / rcp.approx.ftz / cvt) so the DSL compiler cannot contract or reassociate differently from the library
build (--use_fast_math). The places where that build contracted are marked CONTRACT and follow the shipped SASS.

Packed row layout per token: [8 q | k | v | index_q | index_k] x 128 BF16 (the QKV GEMV output rounded to BF16).
"""

from __future__ import annotations

import cutlass
import cutlass.cute as cute
from cutlass._mlir.dialects import llvm as _llvm
from cutlass._mlir.extras import types as _T
from cutlass.cutlass_dsl import dsl_user_op

HEADS_Q = 16  # capacity: fixed: the tp4 query heads per rank
PACKED_HEADS = HEADS_Q + 4  # q x HEADS_Q, k, v, index_q, index_k
HEAD_DIM = 128
ROTARY_DIM = 64  # capacity: fixed: the checkpoint's rotary dim
PAGE = 128
ELEMS = HEAD_DIM // 32  # capacity: fixed: elements per lane (per lane)
K_HEAD, V_HEAD, IQ_HEAD, IK_HEAD = HEADS_Q, HEADS_Q + 1, HEADS_Q + 2, HEADS_Q + 3


def _asm(ret, args, ptx, cons, side=False, loc=None, ip=None):
    return _llvm.inline_asm(
        ret,
        [a.ir_value(loc=loc, ip=ip) for a in args],
        ptx,
        cons,
        has_side_effects=side,
        is_align_stack=False,
        asm_dialect=_llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )


# ---- exact float arithmetic (no contraction) ---------------------------------------------------------------------
@dsl_user_op
def f_mul(a, b, *, loc=None, ip=None):
    return cutlass.Float32(
        _asm(
            _T.f32(),
            [cutlass.Float32(a), cutlass.Float32(b)],
            "mul.rn.f32 $0, $1, $2;",
            "=f,f,f",
            loc=loc,
            ip=ip,
        )
    )


@dsl_user_op
def f_add(a, b, *, loc=None, ip=None):
    return cutlass.Float32(
        _asm(
            _T.f32(),
            [cutlass.Float32(a), cutlass.Float32(b)],
            "add.rn.f32 $0, $1, $2;",
            "=f,f,f",
            loc=loc,
            ip=ip,
        )
    )


@dsl_user_op
def f_fma(a, b, c, *, loc=None, ip=None):
    return cutlass.Float32(
        _asm(
            _T.f32(),
            [cutlass.Float32(a), cutlass.Float32(b), cutlass.Float32(c)],
            "fma.rn.f32 $0, $1, $2, $3;",
            "=f,f,f,f",
            loc=loc,
            ip=ip,
        )
    )


@dsl_user_op
def f_max(a, b, *, loc=None, ip=None):
    return cutlass.Float32(
        _asm(
            _T.f32(),
            [cutlass.Float32(a), cutlass.Float32(b)],
            "max.f32 $0, $1, $2;",
            "=f,f,f",
            loc=loc,
            ip=ip,
        )
    )


@dsl_user_op
def f_abs(a, *, loc=None, ip=None):
    return cutlass.Float32(
        _asm(_T.f32(), [cutlass.Float32(a)], "abs.f32 $0, $1;", "=f,f", loc=loc, ip=ip)
    )


@dsl_user_op
def f_neg(a, *, loc=None, ip=None):
    return cutlass.Float32(
        _asm(_T.f32(), [cutlass.Float32(a)], "neg.f32 $0, $1;", "=f,f", loc=loc, ip=ip)
    )


@dsl_user_op
def f_rsqrt(a, *, loc=None, ip=None):
    # NOT ftz on this target: the sm_103 library build of producerPw.cu runs rsqrt.approx.f32 with denormal scaling
    # (MSA's SASS read; edge row denormal_rms with eps 0, differs under .ftz). The sm_107 copy keeps .ftz.
    return cutlass.Float32(
        _asm(_T.f32(), [cutlass.Float32(a)], "rsqrt.approx.f32 $0, $1;", "=f,f", loc=loc, ip=ip)
    )


@dsl_user_op
def f_rcp(a, *, loc=None, ip=None):
    return cutlass.Float32(
        _asm(_T.f32(), [cutlass.Float32(a)], "rcp.approx.ftz.f32 $0, $1;", "=f,f", loc=loc, ip=ip)
    )


@dsl_user_op
def bf16_bits_to_f32(bits16, *, loc=None, ip=None):
    """The float value of a BF16 given in the low 16 bits of an Int32."""
    return cutlass.Float32(
        _asm(
            _T.f32(),
            [cutlass.Int32(bits16)],
            "{\n\t.reg .b32 t;\n\tshl.b32 t, $1, 16;\n\tmov.b32 $0, t;\n\t}",
            "=f,r",
            loc=loc,
            ip=ip,
        )
    )


@dsl_user_op
def round_bf16(a, *, loc=None, ip=None):
    """__bfloat162float(__float2bfloat16_rn(a))."""
    return cutlass.Float32(
        _asm(
            _T.f32(),
            [cutlass.Float32(a)],
            "{\n\t.reg .b16 h;\n\t.reg .b32 t;\n\tcvt.rn.bf16.f32 h, $1;\n\tmov.b32 t, {0, h};\n\tmov.b32 $0, t;\n\t}",
            "=f,f",
            loc=loc,
            ip=ip,
        )
    )


@dsl_user_op
def e4m3x4_word(e0, e1, e2, e3, *, loc=None, ip=None):
    """store_fp8x4: bytes [e0, e1, e2, e3] (cvt.rn.satfinite.e4m3x2.f32 puts its first source in the high byte)."""
    return cutlass.Int32(
        _asm(
            _T.i32(),
            [cutlass.Float32(e0), cutlass.Float32(e1), cutlass.Float32(e2), cutlass.Float32(e3)],
            "{\n\t.reg .b16 lo, hi;\n\tcvt.rn.satfinite.e4m3x2.f32 lo, $2, $1;\n\t"
            "cvt.rn.satfinite.e4m3x2.f32 hi, $4, $3;\n\tmov.b32 $0, {lo, hi};\n\t}",
            "=r,f,f,f,f",
            loc=loc,
            ip=ip,
        )
    )


@dsl_user_op
def e4m3_byte_and_value(x, *, loc=None, ip=None):
    """(byte, float value) of __nv_fp8_e4m3(x): the encoded scale and static_cast<float> of it."""
    byte = cutlass.Int32(
        _asm(
            _T.i32(),
            [cutlass.Float32(x)],
            "{\n\t.reg .b16 p;\n\t.reg .b32 w;\n\tcvt.rn.satfinite.e4m3x2.f32 p, 0f00000000, $1;\n\t"
            "cvt.u32.u16 w, p;\n\tand.b32 $0, w, 0xFF;\n\t}",
            "=r,f",
            loc=loc,
            ip=ip,
        )
    )
    value = cutlass.Float32(
        _asm(
            _T.f32(),
            [byte],
            "{\n\t.reg .b16 p;\n\t.reg .b32 h2;\n\t.reg .b16 h;\n\tcvt.u16.u32 p, $1;\n\t"
            "cvt.rn.f16x2.e4m3x2 h2, p;\n\tmov.b32 {h, _}, h2;\n\tcvt.f32.f16 $0, h;\n\t}",
            "=f,r",
            loc=loc,
            ip=ip,
        )
    )
    return byte, value


@dsl_user_op
def e2m1x4_halfword(q0, q1, q2, q3, *, loc=None, ip=None):
    """The low 16 bits of fp32x8_to_e2m1 for q[0..3] (q[4..7] = 0): byte0 = (q1, q0), byte1 = (q3, q2)."""
    return cutlass.Int32(
        _asm(
            _T.i32(),
            [cutlass.Float32(q0), cutlass.Float32(q1), cutlass.Float32(q2), cutlass.Float32(q3)],
            "{\n\t.reg .b8 b0, b1;\n\t.reg .b32 w;\n\tcvt.rn.satfinite.e2m1x2.f32 b0, $2, $1;\n\t"
            "cvt.rn.satfinite.e2m1x2.f32 b1, $4, $3;\n\tmov.b32 w, {b0, b1, 0, 0};\n\tmov.b32 $0, w;\n\t}",
            "=r,f,f,f,f",
            loc=loc,
            ip=ip,
        )
    )


# ---- global memory -----------------------------------------------------------------------------------------------
@dsl_user_op
def ld_u64(addr, *, loc=None, ip=None):
    return cutlass.Int64(
        _asm(_T.i64(), [cutlass.Int64(addr)], "ld.global.u64 $0, [$1];", "=l,l", True, loc, ip)
    )


@dsl_user_op
def ld_s32(addr, *, loc=None, ip=None):
    return cutlass.Int32(
        _asm(_T.i32(), [cutlass.Int64(addr)], "ld.global.s32 $0, [$1];", "=r,l", True, loc, ip)
    )


@dsl_user_op
def ld_f32(addr, *, loc=None, ip=None):
    return cutlass.Float32(
        _asm(_T.f32(), [cutlass.Int64(addr)], "ld.global.f32 $0, [$1];", "=f,l", True, loc, ip)
    )


@dsl_user_op
def st_u32(addr, v, *, loc=None, ip=None):
    _asm(
        None,
        [cutlass.Int64(addr), cutlass.Int32(v)],
        "st.global.u32 [$0], $1;",
        "l,r",
        True,
        loc,
        ip,
    )


@dsl_user_op
def st_u16(addr, v, *, loc=None, ip=None):
    _asm(
        None,
        [cutlass.Int64(addr), cutlass.Int32(v)],
        "{\n\t.reg .b16 h;\n\tcvt.u16.u32 h, $1;\n\tst.global.u16 [$0], h;\n\t}",
        "l,r",
        True,
        loc,
        ip,
    )


@dsl_user_op
def st_u8(addr, v, *, loc=None, ip=None):
    _asm(
        None,
        [cutlass.Int64(addr), cutlass.Int32(v)],
        "{\n\t.reg .b16 h;\n\tcvt.u16.u32 h, $1;\n\tst.global.u8 [$0], h;\n\t}",
        "l,r",
        True,
        loc,
        ip,
    )


# ---- CONTRACT points (follow the shipped SASS; see the module docstring) -------------------------------------------
def sumsq_pair(acc, x, y):
    """sumSquares += x * x + y * y  (C++: one pair of the packed row). CONTRACT: fma(y, y, x * x) then add."""
    return f_add(acc, f_fma(y, y, f_mul(x, x)))


def rms_reciprocal(sum_squares, eps):
    """rsqrtf(sumSquares / 128 + eps). CONTRACT: the / 128 is an exact * 2^-7; fused with + eps into one fma."""
    return f_rsqrt(f_fma(sum_squares, cutlass.Float32(1.0 / HEAD_DIM), eps))


class ProducerArgs:
    """Raw device addresses (int64) + strides, as the C++ Params (producerPw.h) carries them."""

    def __init__(
        self,
        packed,
        q_out,
        index_q_out,
        index_k,
        kv_data,
        kv_scale,
        out_cache_loc,
        kv_quant_scale,
        position_ids,
        rotary_cos_sin,
        q_weight,
        k_weight,
        index_q_weight,
        index_k_weight,
        eps,
        num_pages,
        index_page_stride,
        index_token_stride,
        data_page_stride,
        data_plane_stride,
        data_token_stride,
        scale_page_stride,
        scale_plane_stride,
        index_nvfp4=False,
    ):
        # index_nvfp4 (a Python bool, compile time): index-K is the NVFP4 page [128 tokens x 64 B E2M1 | 128 x 8 E4M3
        # scales] (index_token_stride 64), quantized as the NVFP4 K / V with a unit global scale; False: FP8 E4M3 rows.
        self.__dict__.update(locals())
        del self.__dict__["self"]


@cute.jit
def phase_producer(tok, a: ProducerArgs):
    """Producer work item ``tok``: warp w (< 12) of the calling CTA does packed head w of decode token tok.
    The caller guarantees tok < rows and that warps >= 12 skip. Stores only (no CTA barrier inside)."""
    tid = cute.arch.thread_idx()[0]
    lane = tid % 32
    head = tid // 32
    in_off = (cutlass.Int64(tok) * PACKED_HEADS + cutlass.Int64(head)) * HEAD_DIM + cutlass.Int64(
        lane * ELEMS
    )
    pk = ld_u64(a.packed + in_off * 2)
    x0 = bf16_bits_to_f32(cutlass.Int32(pk & cutlass.Int64(0xFFFF)))
    x1 = bf16_bits_to_f32(cutlass.Int32((pk >> cutlass.Int64(16)) & cutlass.Int64(0xFFFF)))
    x2 = bf16_bits_to_f32(cutlass.Int32((pk >> cutlass.Int64(32)) & cutlass.Int64(0xFFFF)))
    x3 = bf16_bits_to_f32(cutlass.Int32((pk >> cutlass.Int64(48)) & cutlass.Int64(0xFFFF)))
    producer_head(tok, head, lane, x0, x1, x2, x3, a)


def producer_head_loads(tok, head, lane, a: ProducerArgs):
    """The global loads of producer_head for packed head ``head`` of decode token ``tok`` on the calling warp, as a
    tuple (norm-weight word, KV quant scale, cos x 4, sin x 4, cache slot): the addresses producer_head reads, so a
    caller can issue them ahead of the packed row (straight-line code; ``tok`` must be a valid row). The slot is read
    for every head (producer_head reads it for K / V / index-K only)."""
    l4 = cutlass.Int64(lane * ELEMS)
    is_v = head == V_HEAD
    w_base = cutlass.select_(
        head == K_HEAD,
        a.k_weight,
        cutlass.select_(
            head == IQ_HEAD,
            a.index_q_weight,
            cutlass.select_(head == IK_HEAD, a.index_k_weight, a.q_weight),
        ),
    )
    ww = ld_u64(w_base + l4 * 2)
    quant = ld_f32(a.kv_quant_scale + cutlass.select_(is_v, cutlass.Int64(8), cutlass.Int64(4)))
    pos = ld_s32(a.position_ids + cutlass.Int64(tok) * 4)
    row = cutlass.Int64(pos) * ROTARY_DIM
    coef = cutlass.Int64((lane * ELEMS) % (ROTARY_DIM // 2))
    c0 = ld_f32(a.rotary_cos_sin + (row + coef) * 4)
    c1 = ld_f32(a.rotary_cos_sin + (row + coef + 1) * 4)
    c2 = ld_f32(a.rotary_cos_sin + (row + coef + 2) * 4)
    c3 = ld_f32(a.rotary_cos_sin + (row + coef + 3) * 4)
    s0 = ld_f32(a.rotary_cos_sin + (row + ROTARY_DIM // 2 + coef) * 4)
    s1 = ld_f32(a.rotary_cos_sin + (row + ROTARY_DIM // 2 + coef + 1) * 4)
    s2 = ld_f32(a.rotary_cos_sin + (row + ROTARY_DIM // 2 + coef + 2) * 4)
    s3 = ld_f32(a.rotary_cos_sin + (row + ROTARY_DIM // 2 + coef + 3) * 4)
    slot = ld_s32(a.out_cache_loc + cutlass.Int64(tok) * 4)
    return ww, quant, c0, c1, c2, c3, s0, s1, s2, s3, slot


class ProducerLoads:
    """The values of producer_head_loads (DSL scalars), handed to producer_head as ``pre``."""

    def __init__(self, ww, quant, c0, c1, c2, c3, s0, s1, s2, s3, slot):
        self.ww, self.quant, self.slot = ww, quant, slot
        self.c = (c0, c1, c2, c3)
        self.s = (s0, s1, s2, s3)


@cute.jit
def producer_head(tok, head, lane, x0, x1, x2, x3, a: ProducerArgs, pre=None):
    """Everything after the packed-row load for packed head ``head`` (warp-uniform; dynamic Int32 or Constexpr) of
    decode token ``tok``, on the calling warp: lane ``lane`` holds the head's elements [4 lane, 4 lane + 4) as the
    float values x0..x3 of the BF16 packed row (the QKV GEMV output rounded to BF16). Norm weights, KV quant scale,
    position and RoPE loads, the RMS tree, RoPE, and the q / index-q / index-K / K-V NVFP4 stores. Shared by
    phase_producer and the QKV GEMV owner epilogue (MK-A), so the producer math has one implementation.

    Data flow is branch-free (every load is in bounds for every head: V reads the q norm weight, a non-rotating lane
    reads its token's RoPE row, and the results are then discarded with select); only the stores branch, on
    warp-uniform conditions, so every shuffle runs on the full warp as in the C++ kernel.

    ``pre``: the ProducerLoads of producer_head_loads(tok, head, lane, a), issued earlier by the caller; its values
    stand in for the loads below (same addresses, so same values and results). None: the loads issue here."""
    l4 = cutlass.Int64(lane * ELEMS)
    is_v = head == V_HEAD
    zero = cutlass.Float32(0.0)

    if cutlass.const_expr(pre is None):
        # Norm weights (BF16): q / k / index-q / index-k weight by head (V: q's, unused).
        w_base = cutlass.select_(
            head == K_HEAD,
            a.k_weight,
            cutlass.select_(
                head == IQ_HEAD,
                a.index_q_weight,
                cutlass.select_(head == IK_HEAD, a.index_k_weight, a.q_weight),
            ),
        )
        ww = ld_u64(w_base + l4 * 2)
    else:
        ww = pre.ww
    w0 = bf16_bits_to_f32(cutlass.Int32(ww & cutlass.Int64(0xFFFF)))
    w1 = bf16_bits_to_f32(cutlass.Int32((ww >> cutlass.Int64(16)) & cutlass.Int64(0xFFFF)))
    w2 = bf16_bits_to_f32(cutlass.Int32((ww >> cutlass.Int64(32)) & cutlass.Int64(0xFFFF)))
    w3 = bf16_bits_to_f32(cutlass.Int32((ww >> cutlass.Int64(48)) & cutlass.Int64(0xFFFF)))
    if cutlass.const_expr(pre is None):
        quant = ld_f32(a.kv_quant_scale + cutlass.select_(is_v, cutlass.Int64(8), cutlass.Int64(4)))

        # Position id, RoPE row.
        pos = ld_s32(a.position_ids + cutlass.Int64(tok) * 4)
        row = cutlass.Int64(pos) * ROTARY_DIM
        coef = cutlass.Int64((lane * ELEMS) % (ROTARY_DIM // 2))
        c0 = ld_f32(a.rotary_cos_sin + (row + coef) * 4)
        c1 = ld_f32(a.rotary_cos_sin + (row + coef + 1) * 4)
        c2 = ld_f32(a.rotary_cos_sin + (row + coef + 2) * 4)
        c3 = ld_f32(a.rotary_cos_sin + (row + coef + 3) * 4)
        s0 = ld_f32(a.rotary_cos_sin + (row + ROTARY_DIM // 2 + coef) * 4)
        s1 = ld_f32(a.rotary_cos_sin + (row + ROTARY_DIM // 2 + coef + 1) * 4)
        s2 = ld_f32(a.rotary_cos_sin + (row + ROTARY_DIM // 2 + coef + 2) * 4)
        s3 = ld_f32(a.rotary_cos_sin + (row + ROTARY_DIM // 2 + coef + 3) * 4)
    else:
        quant = pre.quant
        c0, c1, c2, c3 = pre.c
        s0, s1, s2, s3 = pre.s

    # RMSNorm (all heads compute it; V keeps x).
    ss = sumsq_pair(zero, x0, x1)
    ss = sumsq_pair(ss, x2, x3)
    ss = f_add(ss, cute.arch.shuffle_sync_bfly(ss, offset=16))
    ss = f_add(ss, cute.arch.shuffle_sync_bfly(ss, offset=8))
    ss = f_add(ss, cute.arch.shuffle_sync_bfly(ss, offset=4))
    ss = f_add(ss, cute.arch.shuffle_sync_bfly(ss, offset=2))
    ss = f_add(ss, cute.arch.shuffle_sync_bfly(ss, offset=1))
    r = rms_reciprocal(ss, a.eps)
    one = cutlass.Float32(1.0)
    n0 = f_mul(x0, f_mul(r, f_add(one, w0)))
    n1 = f_mul(x1, f_mul(r, f_add(one, w1)))
    n2 = f_mul(x2, f_mul(r, f_add(one, w2)))
    n3 = f_mul(x3, f_mul(r, f_add(one, w3)))
    # NeoX partial RoPE: lane l's dim 4l + i pairs with lane l ^ 8 (dim +-32) within the first 64 dims.
    pair_off = (ROTARY_DIM // 2) // ELEMS
    p0 = cute.arch.shuffle_sync_bfly(n0, offset=pair_off)
    p1 = cute.arch.shuffle_sync_bfly(n1, offset=pair_off)
    p2 = cute.arch.shuffle_sync_bfly(n2, offset=pair_off)
    p3 = cute.arch.shuffle_sync_bfly(n3, offset=pair_off)
    rot = lane * ELEMS < ROTARY_DIM
    low = lane * ELEMS < ROTARY_DIM // 2
    p0 = cutlass.select_(low, f_neg(p0), p0)
    p1 = cutlass.select_(low, f_neg(p1), p1)
    p2 = cutlass.select_(low, f_neg(p2), p2)
    p3 = cutlass.select_(low, f_neg(p3), p3)
    r0 = cutlass.select_(rot, f_fma(p0, s0, f_mul(n0, c0)), n0)
    r1 = cutlass.select_(rot, f_fma(p1, s1, f_mul(n1, c1)), n1)
    r2 = cutlass.select_(rot, f_fma(p2, s2, f_mul(n2, c2)), n2)
    r3 = cutlass.select_(rot, f_fma(p3, s3, f_mul(n3, c3)), n3)
    e0 = cutlass.select_(is_v, x0, r0)
    e1 = cutlass.select_(is_v, x1, r1)
    e2 = cutlass.select_(is_v, x2, r2)
    e3 = cutlass.select_(is_v, x3, r3)

    if head < HEADS_Q:
        st_u32(
            a.q_out + (cutlass.Int64(tok) * HEADS_Q + cutlass.Int64(head)) * HEAD_DIM + l4,
            e4m3x4_word(e0, e1, e2, e3),
        )
    if head == IQ_HEAD:
        st_u32(a.index_q_out + cutlass.Int64(tok) * HEAD_DIM + l4, e4m3x4_word(e0, e1, e2, e3))
    if head >= K_HEAD:
        if head != IQ_HEAD:
            if cutlass.const_expr(pre is None):
                slot = ld_s32(a.out_cache_loc + cutlass.Int64(tok) * 4)
            else:
                slot = pre.slot
            page = slot // PAGE
            if slot >= 0:
                if page < a.num_pages:
                    within = slot & (PAGE - 1)
                    if head == IK_HEAD:
                        if cutlass.const_expr(a.index_nvfp4):
                            store_index_k_nvfp4(lane, page, within, e0, e1, e2, e3, a)
                        else:
                            st_u32(
                                a.index_k
                                + cutlass.Int64(page) * a.index_page_stride
                                + cutlass.Int64(within) * a.index_token_stride
                                + l4,
                                e4m3x4_word(e0, e1, e2, e3),
                            )
                    else:
                        plane = cutlass.select_(is_v, cutlass.Int64(1), cutlass.Int64(0))
                        col = lane // 4
                        sw = cutlass.select_(
                            is_v,
                            cutlass.Int64((within // 4) * 32 + col * 4 + within % 4),
                            cutlass.Int64(within * 8 + col),
                        )
                        s_off = (
                            cutlass.Int64(page) * a.scale_page_stride
                            + plane * a.scale_plane_stride
                            + sw
                        )
                        # quantize_fp4x4: BF16-rounded values, 16-element block max over the 4-lane group.
                        q0 = round_bf16(e0)
                        q1 = round_bf16(e1)
                        q2 = round_bf16(e2)
                        q3 = round_bf16(e3)
                        lmax = f_max(
                            f_max(f_max(f_max(zero, f_abs(q0)), f_abs(q1)), f_abs(q2)), f_abs(q3)
                        )
                        lmax = f_max(lmax, cute.arch.shuffle_sync_bfly(lmax, offset=1))
                        lmax = f_max(lmax, cute.arch.shuffle_sync_bfly(lmax, offset=2))
                        sbyte, sval = e4m3_byte_and_value(
                            f_mul(quant, f_mul(lmax, f_rcp(cutlass.Float32(6.0))))
                        )
                        if lane % 4 == 0:
                            st_u8(a.kv_scale + s_off, sbyte)
                        outs = cutlass.select_(lmax != zero, f_rcp(f_mul(sval, f_rcp(quant))), zero)
                        hw = e2m1x4_halfword(
                            f_mul(q0, outs), f_mul(q1, outs), f_mul(q2, outs), f_mul(q3, outs)
                        )
                        d_off = (
                            cutlass.Int64(page) * a.data_page_stride
                            + plane * a.data_plane_stride
                            + cutlass.Int64(within) * a.data_token_stride
                            + cutlass.Int64(lane * 2)
                        )
                        st_u16(a.kv_data + d_off, hw)


# NVFP4 index-K page: packed E2M1 rows [128 tokens, 64 B] from byte 0, their E4M3 SF16 scales [128 tokens, 8] from here.
INDEX_NVFP4_SCALE_OFFSET = PAGE * HEAD_DIM // 2


@cute.jit
def store_index_k_nvfp4(lane, page, within, e0, e1, e2, e3, a: ProducerArgs):
    """The NVFP4 index-K row of one token (the calling warp; lane ``lane`` holds elements [4 lane, 4 lane + 4)):
    minimax_m3_nvfp4_qkv_indexer_norm_rope_kv_insert's index-K store (quantizeMinimaxM3Fp4x4 with secondLevelScale
    1.0, cpp/tensorrt_llm/kernels/fusedQKNormRopeKernel.cu), the K / V recipe of producer_head with a unit global
    scale: BF16-rounded values, 16-element block max over the 4-lane group, E4M3 scale of max / 6, E2M1 of value /
    scale. Data at page * index_page_stride + within * index_token_stride + 2 lane, scale byte lane / 4 of the token's
    8 at INDEX_NVFP4_SCALE_OFFSET + 8 within. The multiplies by the unit scale are exact, so they are left out."""
    zero = cutlass.Float32(0.0)
    q0 = round_bf16(e0)
    q1 = round_bf16(e1)
    q2 = round_bf16(e2)
    q3 = round_bf16(e3)
    lmax = f_max(f_max(f_max(f_max(zero, f_abs(q0)), f_abs(q1)), f_abs(q2)), f_abs(q3))
    lmax = f_max(lmax, cute.arch.shuffle_sync_bfly(lmax, offset=1))
    lmax = f_max(lmax, cute.arch.shuffle_sync_bfly(lmax, offset=2))
    sbyte, sval = e4m3_byte_and_value(f_mul(lmax, f_rcp(cutlass.Float32(6.0))))
    base = a.index_k + cutlass.Int64(page) * a.index_page_stride
    if lane % 4 == 0:
        st_u8(
            base + cutlass.Int64(INDEX_NVFP4_SCALE_OFFSET) + cutlass.Int64(within * 8 + lane // 4),
            sbyte,
        )
    outs = cutlass.select_(lmax != zero, f_rcp(sval), zero)
    hw = e2m1x4_halfword(f_mul(q0, outs), f_mul(q1, outs), f_mul(q2, outs), f_mul(q3, outs))
    st_u16(base + cutlass.Int64(within) * a.index_token_stride + cutlass.Int64(lane * 2), hw)
