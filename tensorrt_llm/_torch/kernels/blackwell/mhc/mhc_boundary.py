# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""DeepSeek-V4.1 mHC boundary (lagged mode) for decode-size batches.

The hidden dimension is split into 16 slices. For every token, a slice's CTA updates its part of the
residual stream, collapses it with the lagged pre-mix, and multiplies the updated residual with its
slice of the mixer weight on BF16 tensor cores. The weight is rounded to TF32 and split into BF16
high and low parts that sum to it exactly (``prepare_boundary_weight``), so every product equals the
TF32 product of ``mhc_fused_hc``; given the stored FP32 weight in the same fragment order
(``prepare_boundary_weight(fn, fp32=True)``), the kernels round and split it themselves, with the same
bits. Up to one wave of tokens, a 16-CTA cluster owns a tile of tokens and
its CTAs push their partial mixes and sums of squares to the CTA that owns the token through
distributed shared memory (``MhcBoundaryKernel``). Larger batches stream token groups through
persistent CTAs that keep their weight slice in shared memory and write the partials to global
memory for a second kernel (``MhcStreamKernel``, ``MhcFinalizeKernel``). A split boundary computes its
coefficients alone from the updated residual (``MhcCoefficientKernel``; on SM107
``MhcCoefficientMixKernel`` + ``MhcCoefficientFinalizeKernel``, the same values), off the critical
path. Every reduction runs in a fixed order, so results are deterministic.
"""

import functools
from typing import Optional

import cutlass
import cutlass.cute as cute
import torch
from cutlass._mlir.dialects import llvm
from cutlass.cutlass_dsl import T, dsl_user_op
from cutlass.utils import SmemAllocator

from tensorrt_llm._utils import get_sm_version
from tensorrt_llm.math_utils import ceil_div, pad_up

from ..utils import TRTLLM_ENABLE_PDL

Int32, Int64, Uint32, Float32 = cutlass.Int32, cutlass.Int64, cutlass.Uint32, cutlass.Float32

CLUSTER = 16
THREADS = 640
MMA_WARPS = 10
MULT = 4
MIXES = 24
RECV = 28  # floats per pushed token partial: 24 mixes, sum of squares of residual_cur, padding
TILE = 28
# Seven 16-CTA clusters with this kernel's shared memory are co-resident on GB300: one wave of tiles.
CLUSTERS = 7
MAX_TOKENS = CLUSTERS * TILE
# Largest lagged boundaries the CuTe DSL kernels take: with a post update, and a collapse alone.
POST_UPDATE_MAX_TOKENS, COLLAPSE_MAX_TOKENS = 1023, 4096
# Tile sizes the single-pass kernel is compiled for; a batch takes the smallest that fills one wave.
TILES = (14, 18, 21, 24, TILE)
STREAM_WARPS = 12
PART = 32  # floats per token and slice partial: 24 mixes, sums of squares of residual_cur and li
FINAL_TOKENS = 8

_ATT = llvm.AsmDialect.AD_ATT


def _asm(result, args, body, constraints, side_effects=True, loc=None, ip=None):
    return llvm.inline_asm(
        result,
        [a.ir_value(loc=loc, ip=ip) for a in args],
        body,
        constraints,
        has_side_effects=side_effects,
        is_align_stack=False,
        asm_dialect=_ATT,
        loc=loc,
        ip=ip,
    )


def _fields(out, n, ty, wrap, loc, ip):
    return tuple(wrap(llvm.extractvalue(ty, out, [i], loc=loc, ip=ip)) for i in range(n))


@dsl_user_op
def lds_v4_u32(addr, *, loc=None, ip=None):
    out = _asm(
        llvm.StructType.get_literal([T.i32()] * 4),
        [Int32(addr)],
        "ld.shared.v4.u32 {$0, $1, $2, $3}, [$4];",
        "=r,=r,=r,=r,r",
        loc=loc,
        ip=ip,
    )
    return _fields(out, 4, T.i32(), Uint32, loc, ip)


@dsl_user_op
def lds_f32(addr, *, loc=None, ip=None):
    return Float32(_asm(T.f32(), [Int32(addr)], "ld.shared.f32 $0, [$1];", "=f,r", loc=loc, ip=ip))


@dsl_user_op
def ldsm_x4(addr, *, loc=None, ip=None):
    out = _asm(
        llvm.StructType.get_literal([T.i32()] * 4),
        [Int32(addr)],
        "ldmatrix.sync.aligned.m8n8.x4.shared.b16 {$0, $1, $2, $3}, [$4];",
        "=r,=r,=r,=r,r",
        loc=loc,
        ip=ip,
    )
    return _fields(out, 4, T.i32(), Uint32, loc, ip)


@dsl_user_op
def sts_f32(addr, value, *, loc=None, ip=None):
    _asm(None, [Int32(addr), Float32(value)], "st.shared.f32 [$0], $1;", "r,f", loc=loc, ip=ip)


@dsl_user_op
def sts_v2_f32(addr, a, b, *, loc=None, ip=None):
    _asm(
        None,
        [Int32(addr), Float32(a), Float32(b)],
        "st.shared.v2.f32 [$0], {$1, $2};",
        "r,f,f",
        loc=loc,
        ip=ip,
    )


@dsl_user_op
def sts_v4_u32(addr, w, *, loc=None, ip=None):
    _asm(
        None,
        [Int32(addr)] + [Uint32(v) for v in w],
        "st.shared.v4.u32 [$0], {$1, $2, $3, $4};",
        "r,r,r,r,r",
        loc=loc,
        ip=ip,
    )


@dsl_user_op
def sts_u32(addr, w, *, loc=None, ip=None):
    _asm(None, [Int32(addr), Uint32(w)], "st.shared.u32 [$0], $1;", "r,r", loc=loc, ip=ip)


@dsl_user_op
def ldg_v4_u32(addr, *, loc=None, ip=None):
    out = _asm(
        llvm.StructType.get_literal([T.i32()] * 4),
        [Int64(addr)],
        "ld.global.nc.v4.u32 {$0, $1, $2, $3}, [$4];",
        "=r,=r,=r,=r,l",
        side_effects=False,
        loc=loc,
        ip=ip,
    )
    return _fields(out, 4, T.i32(), Uint32, loc, ip)


@dsl_user_op
def ldg_v4_u32_ordered(addr, *, loc=None, ip=None):
    """``ldg_v4_u32`` kept in program order, so a load issued ahead stays ahead."""
    out = _asm(
        llvm.StructType.get_literal([T.i32()] * 4),
        [Int64(addr)],
        "ld.global.nc.v4.u32 {$0, $1, $2, $3}, [$4];",
        "=r,=r,=r,=r,l",
        loc=loc,
        ip=ip,
    )
    return _fields(out, 4, T.i32(), Uint32, loc, ip)


@dsl_user_op
def l2_policy(priority, *, loc=None, ip=None):
    """An L2 cache policy (``createpolicy``) of eviction ``priority`` for the accesses it tags."""
    return Int64(
        _asm(
            T.i64(),
            [],
            f"createpolicy.fractional.L2::{priority}.b64 $0, 1.0;",
            "=l",
            side_effects=False,
            loc=loc,
            ip=ip,
        )
    )


@dsl_user_op
def ldg_v4_u32_l2(addr, policy, *, loc=None, ip=None):
    """``ldg_v4_u32_ordered`` tagged with an ``l2_policy``."""
    out = _asm(
        llvm.StructType.get_literal([T.i32()] * 4),
        [Int64(addr), Int64(policy)],
        "ld.global.nc.L2::cache_hint.v4.u32 {$0, $1, $2, $3}, [$4], $5;",
        "=r,=r,=r,=r,l,l",
        loc=loc,
        ip=ip,
    )
    return _fields(out, 4, T.i32(), Uint32, loc, ip)


@dsl_user_op
def stg_v4_u32_l2(addr, w, policy, *, loc=None, ip=None):
    _asm(
        None,
        [Int64(addr)] + [Uint32(v) for v in w] + [Int64(policy)],
        "st.global.L2::cache_hint.v4.u32 [$0], {$1, $2, $3, $4}, $5;",
        "l,r,r,r,r,l",
        loc=loc,
        ip=ip,
    )


@dsl_user_op
def ldg_v4_f32(addr, *, loc=None, ip=None):
    out = _asm(
        llvm.StructType.get_literal([T.f32()] * 4),
        [Int64(addr)],
        "ld.global.nc.v4.f32 {$0, $1, $2, $3}, [$4];",
        "=f,=f,=f,=f,l",
        side_effects=False,
        loc=loc,
        ip=ip,
    )
    return _fields(out, 4, T.f32(), Float32, loc, ip)


@dsl_user_op
def ldg_f32(addr, *, loc=None, ip=None):
    return Float32(
        _asm(T.f32(), [Int64(addr)], "ld.global.nc.f32 $0, [$1];", "=f,l", loc=loc, ip=ip)
    )


@dsl_user_op
def stg_v4_u32(addr, w, *, loc=None, ip=None):
    _asm(
        None,
        [Int64(addr)] + [Uint32(v) for v in w],
        "st.global.v4.u32 [$0], {$1, $2, $3, $4};",
        "l,r,r,r,r",
        loc=loc,
        ip=ip,
    )


@dsl_user_op
def stg_f32(addr, value, *, loc=None, ip=None):
    _asm(None, [Int64(addr), Float32(value)], "st.global.f32 [$0], $1;", "l,f", loc=loc, ip=ip)


@dsl_user_op
def stg_v2_u32(addr, a, b, *, loc=None, ip=None):
    _asm(
        None,
        [Int64(addr), Uint32(a), Uint32(b)],
        "st.global.v2.u32 [$0], {$1, $2};",
        "l,r,r",
        loc=loc,
        ip=ip,
    )


@dsl_user_op
def stg_u8(addr, value, *, loc=None, ip=None):
    _asm(None, [Int64(addr), Uint32(value)], "st.global.u8 [$0], $1;", "l,r", loc=loc, ip=ip)


@dsl_user_op
def mxfp8_block(amax, vals, *, loc=None, ip=None):
    """E4M3 bytes and UE8M0 scale of 8 values of a 32-element MXFP8 block with absolute maximum
    ``amax``, as ``cvt_warp_fp16_to_mxfp8`` computes them (``exp2f_rcp`` scale, IEEE products
    that keep denormals): two words of E4M3 bytes and the scale in the low byte of a third."""
    out = _asm(
        llvm.StructType.get_literal([T.i32()] * 3),
        [Float32(amax)] + [Float32(v) for v in vals],
        "{\n.reg .f32 r, sf, os, f<8>;\n.reg .b16 e, h<4>;\n.reg .b32 sb;\n.reg .pred z, p;\n"
        "rcp.approx.ftz.f32 r, 0f43E00000;\nmul.rn.f32 sf, $3, r;\n"
        "cvt.rp.satfinite.ue8m0x2.f32 e, 0f00000000, sf;\n"
        # exp2f_rcp: 2^(127 - e), but 1 for e == 0.
        "cvt.u32.u16 sb, e;\nand.b32 sb, sb, 255;\ncvt.rn.f32.u32 os, sb;\n"
        "sub.f32 os, 0f42FE0000, os;\nex2.approx.f32 os, os;\n"
        "setp.eq.u32 p, sb, 0;\nselp.f32 os, 0f3F800000, os, p;\n"
        "setp.neu.f32 z, $3, 0f00000000;\nselp.f32 os, os, 0f00000000, z;\n"
        "mul.rn.f32 f0, $4, os;\nmul.rn.f32 f1, $5, os;\nmul.rn.f32 f2, $6, os;\n"
        "mul.rn.f32 f3, $7, os;\nmul.rn.f32 f4, $8, os;\nmul.rn.f32 f5, $9, os;\n"
        "mul.rn.f32 f6, $10, os;\nmul.rn.f32 f7, $11, os;\n"
        "cvt.rn.satfinite.e4m3x2.f32 h0, f1, f0;\ncvt.rn.satfinite.e4m3x2.f32 h1, f3, f2;\n"
        "cvt.rn.satfinite.e4m3x2.f32 h2, f5, f4;\ncvt.rn.satfinite.e4m3x2.f32 h3, f7, f6;\n"
        "mov.b32 $0, {h0, h1};\nmov.b32 $1, {h2, h3};\ncvt.u32.u16 $2, e;\n}",
        "=r,=r,=r,f,f,f,f,f,f,f,f,f",
        side_effects=False,
        loc=loc,
        ip=ip,
    )
    return _fields(out, 3, T.i32(), Uint32, loc, ip)


@dsl_user_op
def bulk_g2s(dst, src, size, bar, *, loc=None, ip=None):
    _asm(
        None,
        [Int32(dst), Int64(src), Int32(size), Int32(bar)],
        "cp.async.bulk.shared::cta.global.mbarrier::complete_tx::bytes [$0], [$1], $2, [$3];",
        "r,l,r,r",
        loc=loc,
        ip=ip,
    )


@dsl_user_op
def st_async_v4(addr, w, bar, rank, *, loc=None, ip=None):
    """Store four words at the same shared-memory offset of CTA ``rank``, completing on its ``bar``."""
    _asm(
        None,
        [Int32(addr)] + [Uint32(v) for v in w] + [Int32(bar), Int32(rank)],
        "{\n.reg .b32 ra, rb;\nmapa.shared::cluster.u32 ra, $0, $6;\nmapa.shared::cluster.u32 rb, $5, $6;\n"
        "st.async.shared::cluster.mbarrier::complete_tx::bytes.v4.b32 [ra], {$1, $2, $3, $4}, [rb];\n}",
        "r,r,r,r,r,r,r",
        loc=loc,
        ip=ip,
    )


@dsl_user_op
def mbar_init(bar, count, *, loc=None, ip=None):
    _asm(
        None,
        [Int32(bar), Int32(count)],
        "mbarrier.init.shared::cta.b64 [$0], $1;",
        "r,r",
        loc=loc,
        ip=ip,
    )


@dsl_user_op
def mbar_fence_init(*, loc=None, ip=None):
    _asm(None, [], "fence.mbarrier_init.release.cluster;", "", loc=loc, ip=ip)


@dsl_user_op
def mbar_expect_tx(bar, size, *, loc=None, ip=None):
    _asm(
        None,
        [Int32(bar), Int32(size)],
        "mbarrier.arrive.expect_tx.shared::cta.b64 _, [$0], $1;",
        "r,r",
        loc=loc,
        ip=ip,
    )


@dsl_user_op
def mbar_wait(bar, phase, *, scope="cta", loc=None, ip=None):
    """Wait for ``phase``; ``scope="cluster"`` acquires data that peers delivered with st.async."""
    sem = ".acquire.cluster" if scope == "cluster" else ""
    _asm(
        None,
        [Int32(bar), Int32(phase)],
        "{\n.reg .pred p;\nWAIT:\n"
        f"mbarrier.try_wait.parity{sem}.shared::cta.b64 p, [$0], $1;\n"
        "@!p bra WAIT;\n}",
        "r,r",
        loc=loc,
        ip=ip,
    )


@dsl_user_op
def mbar_arrive(bar, *, loc=None, ip=None):
    _asm(None, [Int32(bar)], "mbarrier.arrive.shared::cta.b64 _, [$0];", "r", loc=loc, ip=ip)


@dsl_user_op
def mma_bf16(a, b, c, *, loc=None, ip=None):
    """mma.sync m16n8k16 BF16 with FP32 accumulation."""
    out = _asm(
        llvm.StructType.get_literal([T.f32()] * 4),
        [Uint32(v) for v in a] + [Uint32(v) for v in b] + [Float32(v) for v in c],
        "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {$0, $1, $2, $3}, {$4, $5, $6, $7}, "
        "{$8, $9}, {$10, $11, $12, $13};",
        "=f,=f,=f,=f,r,r,r,r,r,r,f,f,f,f",
        side_effects=False,
        loc=loc,
        ip=ip,
    )
    return _fields(out, 4, T.f32(), Float32, loc, ip)


@dsl_user_op
def shfl_xor_f32(value, mask, *, loc=None, ip=None):
    return Float32(
        _asm(
            T.f32(),
            [Float32(value), Int32(mask)],
            "shfl.sync.bfly.b32 $0, $1, $2, 0x1f, 0xffffffff;",
            "=f,f,r",
            loc=loc,
            ip=ip,
        )
    )


@dsl_user_op
def rcp(x, *, loc=None, ip=None):
    """IEEE reciprocal of a normal input: the fast path of rcp.rn.f32 without its out-of-range branch."""
    return Float32(
        _asm(
            T.f32(),
            [Float32(x)],
            "{\n.reg .f32 r, e;\nrcp.approx.ftz.f32 r, $1;\nfma.rn.f32 e, $1, r, 0fBF800000;\n"
            "neg.f32 e, e;\nfma.rn.f32 $0, r, e, r;\n}",
            "=f,f",
            side_effects=False,
            loc=loc,
            ip=ip,
        )
    )


@dsl_user_op
def bf16x2_lo(word, *, loc=None, ip=None):
    return Float32(
        llvm.bitcast(T.f32(), (Uint32(word) << 16).ir_value(loc=loc, ip=ip), loc=loc, ip=ip)
    )


@dsl_user_op
def bf16x2_hi(word, *, loc=None, ip=None):
    high = Uint32(word) & Uint32(0xFFFF0000)
    return Float32(llvm.bitcast(T.f32(), high.ir_value(loc=loc, ip=ip), loc=loc, ip=ip))


@dsl_user_op
def f32_bits(value, *, loc=None, ip=None):
    return Uint32(llvm.bitcast(T.i32(), Float32(value).ir_value(loc=loc, ip=ip), loc=loc, ip=ip))


@dsl_user_op
def pack_bf16x2(lo, hi, *, loc=None, ip=None):
    """Round two floats to BF16 (nearest even); ``lo`` goes to the low half."""
    return Uint32(
        _asm(
            T.i32(),
            [Float32(hi), Float32(lo)],
            "cvt.rn.bf16x2.f32 $0, $1, $2;",
            "=r,f,f",
            side_effects=False,
            loc=loc,
            ip=ip,
        )
    )


@dsl_user_op
def f32_from_bits(bits, *, loc=None, ip=None):
    return Float32(llvm.bitcast(T.f32(), Uint32(bits).ir_value(loc=loc, ip=ip), loc=loc, ip=ip))


def tf32_word_pair(v0, v1):
    """High and low BF16x2 words of two FP32 weights (bits) rounded to TF32 (nearest, ties away), as
    ``prepare_coefficient_weight`` makes them: high + low is the rounded weight exactly."""
    r0 = f32_from_bits((Uint32(v0) + Uint32(0x1000)) & Uint32(0xFFFFE000))
    r1 = f32_from_bits((Uint32(v1) + Uint32(0x1000)) & Uint32(0xFFFFE000))
    hi = pack_bf16x2(r0, r1)
    return hi, pack_bf16x2(r0 - bf16x2_lo(hi), r1 - bf16x2_hi(hi))


def tf32_fragments(w0, w1, w2):
    """The three m16 A fragments of a lane's 12 FP32 mixer words (mixes g, g + 8, g + 16 x 4 columns): the high and
    low BF16 parts of their TF32 rounding, as ``prepare_boundary_weight(fn)`` lays them out."""
    h00, l00 = tf32_word_pair(w0[0], w0[1])
    h01, l01 = tf32_word_pair(w0[2], w0[3])
    h10, l10 = tf32_word_pair(w1[0], w1[1])
    h11, l11 = tf32_word_pair(w1[2], w1[3])
    h20, l20 = tf32_word_pair(w2[0], w2[1])
    h21, l21 = tf32_word_pair(w2[2], w2[3])
    # Rows g / g + 8 of the three m16 tiles: high g, high g + 8 | high g + 16, low g | low g + 8, low g + 16.
    return [[h00, h10, h01, h11], [h20, l00, h21, l01], [l10, l20, l11, l21]]


def mixer_fragments(frag, fp32_weight: bool):
    """A lane's three m16 A fragments of the mixer from its 48 bytes at shared address ``frag``: as stored, or,
    with ``fp32_weight``, rounded and split from its FP32 values (``tf32_fragments``)."""
    words = [lds_v4_u32(frag + 16 * r) for r in range(3)]
    return tf32_fragments(*words) if fp32_weight else words


def split_fp32_fragment(frag):
    """Rewrite a lane's 48 bytes of FP32 mixer at shared address ``frag`` in place as its ``tf32_fragments``."""
    words = tf32_fragments(*[lds_v4_u32(frag + 16 * r) for r in range(3)])
    for r in range(3):
        sts_v4_u32(frag + 16 * r, words[r])


@dsl_user_op
def bf16x2_absmax4(w, *, loc=None, ip=None):
    """``max(|w0|, |w1|, |w2|, |w3|)`` per BF16 half, as ``__hmax2(__habs2(...))`` folds them."""
    return Uint32(
        _asm(
            T.i32(),
            [Uint32(v) for v in w],
            "{\n.reg .b32 a, t;\nabs.bf16x2 a, $1;\nabs.bf16x2 t, $2;\nmax.bf16x2 a, a, t;\n"
            "abs.bf16x2 t, $3;\nmax.bf16x2 a, a, t;\nabs.bf16x2 t, $4;\nmax.bf16x2 $0, a, t;\n}",
            "=r,r,r,r,r",
            side_effects=False,
            loc=loc,
            ip=ip,
        )
    )


@dsl_user_op
def shfl_xor_u32(value, mask, *, loc=None, ip=None):
    return Uint32(
        _asm(
            T.i32(),
            [Uint32(value), Int32(mask)],
            "shfl.sync.bfly.b32 $0, $1, $2, 0x1f, 0xffffffff;",
            "=r,r,r",
            loc=loc,
            ip=ip,
        )
    )


@dsl_user_op
def nvfp4_block(absmax_pair, other_pair, global_scale, values, *, loc=None, ip=None):
    """NVFP4 E2M1 word of 8 floats and the E4M3 scale byte of their 16-element block, with the
    arithmetic of ``fp4_quantize`` (``cvt_warp_fp16_to_fp4``: approximate reciprocals, products and
    the zero test that keep denormals): ``absmax_pair``/``other_pair`` are the BF16x2 absolute maxima
    of this lane's and the paired lane's 8 values."""
    out = _asm(
        llvm.StructType.get_literal([T.i32()] * 2),
        [Uint32(absmax_pair), Uint32(other_pair), Float32(global_scale)]
        + [Float32(v) for v in values],
        "{\n.reg .b32 a, m;\n.reg .b16 lo, hi, mh, e, sfh;\n"
        ".reg .f32 r6, vmax, sf, rg, os, zero, f0, f1, f2, f3, f4, f5, f6, f7;\n"
        ".reg .pred z;\n.reg .b8 b0, b1, b2, b3;\n"
        "max.bf16x2 a, $3, $2;\nmov.b32 {lo, hi}, a;\nmax.bf16 mh, lo, hi;\n"
        "cvt.u32.u16 m, mh;\nshl.b32 m, m, 16;\nmov.b32 vmax, m;\n"
        "rcp.approx.ftz.f32 r6, 0f40C00000;\nmul.rn.f32 sf, vmax, r6;\nmul.rn.f32 sf, $4, sf;\n"
        "mov.f32 zero, 0f00000000;\ncvt.rn.satfinite.e4m3x2.f32 e, zero, sf;\n"
        "cvt.u32.u16 $1, e;\nand.b32 $1, $1, 255;\n"
        "cvt.rn.f16x2.e4m3x2 a, e;\nmov.b32 {sfh, lo}, a;\ncvt.f32.f16 sf, sfh;\n"
        "rcp.approx.ftz.f32 rg, $4;\nmul.rn.f32 os, sf, rg;\nrcp.approx.ftz.f32 os, os;\n"
        "setp.eq.f32 z, vmax, zero;\nselp.f32 os, zero, os, z;\n"
        "mul.rn.f32 f0, $5, os;\nmul.rn.f32 f1, $6, os;\nmul.rn.f32 f2, $7, os;\n"
        "mul.rn.f32 f3, $8, os;\nmul.rn.f32 f4, $9, os;\nmul.rn.f32 f5, $10, os;\n"
        "mul.rn.f32 f6, $11, os;\nmul.rn.f32 f7, $12, os;\n"
        "cvt.rn.satfinite.e2m1x2.f32 b0, f1, f0;\ncvt.rn.satfinite.e2m1x2.f32 b1, f3, f2;\n"
        "cvt.rn.satfinite.e2m1x2.f32 b2, f5, f4;\ncvt.rn.satfinite.e2m1x2.f32 b3, f7, f6;\n"
        "mov.b32 $0, {b0, b1, b2, b3};\n}",
        "=r,=r,r,r,f,f,f,f,f,f,f,f,f",
        side_effects=False,
        loc=loc,
        ip=ip,
    )
    return _fields(out, 2, T.i32(), Uint32, loc, ip)


@dsl_user_op
def fp8_1x128_block(amax, vals, *, loc=None, ip=None):
    """E4M3 bytes of 8 values of a 128-element block with absolute maximum ``amax`` and its UE8M0
    scale, with the arithmetic of ``fp8_quantize_1x128_packed_ue8m0`` (fast-math products, the
    scale's inverse from ex2): two words of E4M3 bytes and the scale in the low byte of a third."""
    out = _asm(
        llvm.StructType.get_literal([T.i32()] * 3),
        [Float32(amax)] + [Float32(v) for v in vals],
        "{\n.reg .f32 a, r, sf, q, f<8>;\n.reg .b16 e, h<4>;\n.reg .b32 eu;\n.reg .pred z;\n"
        "max.f32 a, $3, 0f2EDBE6FF;\nrcp.approx.ftz.f32 r, 0f43E00000;\nmul.ftz.f32 sf, a, r;\n"
        "cvt.rp.satfinite.ue8m0x2.f32 e, 0f00000000, sf;\ncvt.u32.u16 eu, e;\nand.b32 eu, eu, 255;\n"
        "setp.eq.u32 z, eu, 0;\ncvt.rn.f32.u32 q, eu;\nsub.ftz.f32 q, 0f42FE0000, q;\n"
        "ex2.approx.ftz.f32 q, q;\nselp.f32 q, 0f3F800000, q, z;\n"
        "mul.ftz.f32 f0, $4, q;\nmul.ftz.f32 f1, $5, q;\nmul.ftz.f32 f2, $6, q;\n"
        "mul.ftz.f32 f3, $7, q;\nmul.ftz.f32 f4, $8, q;\nmul.ftz.f32 f5, $9, q;\n"
        "mul.ftz.f32 f6, $10, q;\nmul.ftz.f32 f7, $11, q;\n"
        "cvt.rn.satfinite.e4m3x2.f32 h0, f1, f0;\ncvt.rn.satfinite.e4m3x2.f32 h1, f3, f2;\n"
        "cvt.rn.satfinite.e4m3x2.f32 h2, f5, f4;\ncvt.rn.satfinite.e4m3x2.f32 h3, f7, f6;\n"
        "mov.b32 $0, {h0, h1};\nmov.b32 $1, {h2, h3};\nmov.b32 $2, eu;\n}",
        "=r,=r,=r,f,f,f,f,f,f,f,f,f",
        side_effects=False,
        loc=loc,
        ip=ip,
    )
    return _fields(out, 3, T.i32(), Uint32, loc, ip)


@dsl_user_op
def stg_u32(addr, w, *, loc=None, ip=None):
    _asm(None, [Int64(addr), Uint32(w)], "st.global.u32 [$0], $1;", "l,r", loc=loc, ip=ip)


@dsl_user_op
def ldg_cg_v4_f32(addr, *, loc=None, ip=None):
    """Four floats from L2, not from this SM's L1: data other CTAs of the running kernel wrote."""
    out = _asm(
        llvm.StructType.get_literal([T.f32()] * 4),
        [Int64(addr)],
        "ld.global.cg.v4.f32 {$0, $1, $2, $3}, [$4];",
        "=f,=f,=f,=f,l",
        loc=loc,
        ip=ip,
    )
    return _fields(out, 4, T.f32(), Float32, loc, ip)


@dsl_user_op
def fence_gpu(*, loc=None, ip=None):
    _asm(None, [], "fence.acq_rel.gpu;", "", loc=loc, ip=ip)


@dsl_user_op
def atom_add_acq_rel(addr, value, *, loc=None, ip=None):
    """``atomicAdd`` with acquire-release semantics at GPU scope; returns the old value."""
    return Int32(
        _asm(
            T.i32(),
            [Int64(addr), Int32(value)],
            "atom.add.acq_rel.gpu.global.s32 $0, [$1], $2;",
            "=r,l,r",
            loc=loc,
            ip=ip,
        )
    )


@dsl_user_op
def shfl_idx_i32(value, src, *, loc=None, ip=None):
    return Int32(
        _asm(
            T.i32(),
            [Int32(value), Int32(src)],
            "shfl.sync.idx.b32 $0, $1, $2, 0x1f, 0xffffffff;",
            "=r,r,r",
            loc=loc,
            ip=ip,
        )
    )


def sigmoid(v):
    """``1 / (1 + exp(-v))``; the denominator is clamped below 2^126 so the reciprocal is exact."""
    return rcp(cute.arch.fmin(Float32(1.0) + cute.math.exp(-v), Float32(2.0**126)))


def residual_update(pw, cm, xw, rw):
    """BF16 pairs of ``bf16(post[s] * x + sum_j comb[j][s] * residual[j])`` for 8 hidden elements per
    stream ``s``, ``mhc_fused_hc``'s flush-to-zero FMA chain."""
    xf = [(bf16x2_lo(xw[p]), bf16x2_hi(xw[p])) for p in range(4)]
    rf = [[(bf16x2_lo(rw[j][p]), bf16x2_hi(rw[j][p])) for p in range(4)] for j in range(MULT)]
    cur = []
    for s in range(MULT):
        words = []
        for p in range(4):
            nu = cute.arch.mul_packed_f32x2((pw[s], pw[s]), xf[p], ftz=True)
            for j in range(MULT):
                nu = cute.arch.fma_packed_f32x2((cm[j][s], cm[j][s]), rf[j][p], nu, ftz=True)
            words.append(pack_bf16x2(nu[0], nu[1]))
        cur.append(words)
    return cur


def lagged_collapse(cur, pre, ssq_rc, ssq_li):
    """BF16 pairs of ``li = bf16(sum_j pre[j] * residual_cur[j])`` for 8 hidden elements, with the running
    sums of squares of residual_cur and li."""
    li = []
    for p in range(4):
        acc = (Float32(0.0), Float32(0.0))
        for j in range(MULT):
            v = (bf16x2_lo(cur[j][p]), bf16x2_hi(cur[j][p]))
            ssq_rc = cute.arch.fma_packed_f32x2(v, v, ssq_rc)
            acc = cute.arch.fma_packed_f32x2((pre[j], pre[j]), v, acc)
        word = pack_bf16x2(acc[0], acc[1])
        li.append(word)
        v = (bf16x2_lo(word), bf16x2_hi(word))
        ssq_li = cute.arch.fma_packed_f32x2(v, v, ssq_li)
    return li, ssq_rc, ssq_li


class MhcBoundaryKernel:
    """``tile`` (at most ``TILE``) tokens per 16-CTA cluster; CTA ``r`` owns hidden ``[r * slice, (r + 1) *
    slice)``. Each token's arithmetic is the same at every tile size.

    Mixer GEMM per CTA: ``[48, K slice] x [K slice, tokens]`` with rows 0-23 the high and rows 24-47
    the low BF16 part of the weight. Warp ``w < MMA_WARPS`` takes the k16 steps
    ``[w * steps_per_warp, (w + 1) * steps_per_warp)``. With ``fp32_weight`` the weight is the stored
    FP32 mixer in fragment order, split into those parts as each warp loads it (``mixer_fragments``).
    """

    def __init__(
        self,
        hidden: int,
        with_post: bool,
        sinkhorn_iters: int,
        mxfp8: bool = False,
        tile: int = TILE,
        fp32_weight: bool = False,
    ):
        self.fp32_weight = fp32_weight
        self.tile = tile
        self.hidden = hidden
        self.with_post = with_post
        self.sinkhorn_iters = sinkhorn_iters
        # Also write layer_input as torch.ops.trtllm.mxfp8_quantize(layer_input, True) does: E4M3
        # [B, hidden] and UE8M0 scales in the 128x4 swizzled layout (padding rows' not written).
        self.mxfp8 = mxfp8
        self.slice = hidden // CLUSTER
        self.chunks = self.slice // 8
        self.parts = self.chunks // 2  # elementwise threads per token, two 8-wide chunks each
        self.k_steps = MULT * self.slice // 16
        self.steps_per_warp = self.k_steps // MMA_WARPS
        self.n_tiles = (self.tile + 7) // 8
        self.cols = 40  # padded token columns of the per-warp partials
        self.owned = (
            self.tile + CLUSTER - 1
        ) // CLUSTER  # at most 2: warp 0 runs 16 lanes per owned token
        self.li_words = (self.tile + 3) // 4 * 4
        self.w_bytes = self.k_steps * 32 * 48
        # residual_cur rows in k16 block order; 16 bytes of padding per 32-wide chunk and per row keep
        # the elementwise stores and the ldmatrix rows on distinct banks.
        self.r_chunk = 8 * 32 + 16
        self.r_row = self.slice // 32 * self.r_chunk + 16
        self.x_row = self.slice * 2
        off = 0

        def take(size, align=16):
            nonlocal off
            off = (off + align - 1) // align * align
            start = off
            off += size
            return start

        # The weight fragments are dead after the mixer GEMM; its per-warp partials reuse the space.
        self.o_w = take(max(self.w_bytes, MMA_WARPS * MIXES * self.cols * 4), 128)
        self.o_r = take(self.tile * self.r_row)
        self.o_x = take(self.tile * self.x_row)
        self.o_prc = take(self.tile * self.parts * 4)
        self.o_pli = take(self.tile * self.parts * 4)
        self.o_cta = take(self.tile * RECV * 4)
        self.o_cli = take(self.li_words * 4)
        self.o_rmix = take(self.owned * CLUSTER * RECV * 4)
        self.o_rli = take(CLUSTER * self.li_words * 4)
        self.o_tot = take(2 * RECV * 4)
        self.o_rows = take(2 * MULT * MULT * 4)
        self.o_rstd = take(self.li_words * 4)
        self.o_hcw = take(32 * 4)
        self.o_bar = take(16, 8)
        self.smem_bytes = off

    @staticmethod
    def supports(hidden: int) -> bool:
        slice_ = hidden // CLUSTER
        return (
            hidden % 512 == 0
            and slice_ % 32 == 0
            and (MULT * slice_ // 16) % MMA_WARPS == 0
            and TILE * (slice_ // 16) <= THREADS
        )

    @cute.jit
    def __call__(
        self,
        x,
        residual,
        post,
        comb,
        pre_lag,
        weight,
        scale,
        base,
        norm_w,
        residual_out,
        layer_input,
        pre_out,
        post_out,
        comb_out,
        mxfp8_out: Int64,
        mxfp8_scale: Int64,
        rms_eps: Float32,
        hc_eps: Float32,
        sinkhorn_eps: Float32,
        post_mult: Float32,
        norm_eps: Float32,
        stream,
    ):
        tiles = (residual.shape[0] + self.tile - 1) // self.tile
        self.kernel(
            x,
            residual,
            post,
            comb,
            pre_lag,
            weight,
            scale,
            base,
            norm_w,
            residual_out,
            layer_input,
            pre_out,
            post_out,
            comb_out,
            mxfp8_out,
            mxfp8_scale,
            rms_eps,
            hc_eps,
            sinkhorn_eps,
            post_mult,
            norm_eps,
        ).launch(
            grid=[tiles * CLUSTER, 1, 1],
            block=[THREADS, 1, 1],
            cluster=[CLUSTER, 1, 1],
            stream=stream,
            use_pdl=TRTLLM_ENABLE_PDL,
        )

    @cute.kernel
    def kernel(
        self,
        x,
        residual,
        post,
        comb,
        pre_lag,
        weight,
        scale,
        base,
        norm_w,
        residual_out,
        layer_input,
        pre_out,
        post_out,
        comb_out,
        mxfp8_out: Int64,
        mxfp8_scale: Int64,
        rms_eps: Float32,
        hc_eps: Float32,
        sinkhorn_eps: Float32,
        post_mult: Float32,
        norm_eps: Float32,
    ):
        H = self.hidden
        S = self.slice
        PARTS = self.parts
        tid = cute.arch.thread_idx()[0]
        bid = cute.arch.block_idx()[0]
        rank = bid % CLUSTER
        t0 = (bid // CLUSTER) * self.tile
        valid = cutlass.min(self.tile, residual.shape[0] - t0)

        smem = SmemAllocator()
        sbase = smem.allocate(self.smem_bytes, 128).toint()
        s_w = sbase + self.o_w
        s_r = sbase + self.o_r
        s_x = sbase + self.o_x
        s_hcw = sbase + self.o_hcw
        bar_w = sbase + self.o_bar
        bar_x = bar_w + 8
        hslice = Int64(rank * S)
        owned_here = (self.tile - rank + CLUSTER - 1) // CLUSTER

        w_chunks = 10
        if tid == 0:
            mbar_init(bar_w, 1)
            mbar_init(bar_x, 1)
            mbar_fence_init()
            mbar_expect_tx(bar_w, self.w_bytes)
            mbar_expect_tx(bar_x, owned_here * CLUSTER * RECV * 4 + CLUSTER * self.li_words * 4)
        cute.arch.sync_threads()
        # Peers push into bar_x: every CTA's barriers must be initialized before the first push.
        cute.arch.cluster_arrive_relaxed()

        # ---- the weight slice in a few bulk copies; hc scale and base to shared memory
        jw = tid - (THREADS - w_chunks)
        if jw >= 0:
            size = self.w_bytes // w_chunks
            bulk_g2s(
                s_w + jw * size,
                weight.iterator.toint() + Int64(rank) * self.w_bytes + jw * size,
                size,
                bar_w,
            )
        elif (tid >= 256) & (tid < 256 + 3 + MIXES):
            i = tid - 256
            if i < 3:
                sts_f32(s_hcw + i * 4, ldg_f32(scale.iterator.toint() + i * 4))
            else:
                sts_f32(s_hcw + i * 4, ldg_f32(base.iterator.toint() + (i - 3) * 4))

        # Everything above reads only weights; the activations come from the previous kernel.
        cute.arch.griddepcontrol_wait()

        # ---- elementwise pass: residual update, lagged collapse li, sums of squares. Thread (t, part)
        # handles the 8-wide chunks part and part + PARTS of token t, loaded straight to registers.
        t = tid // PARTS
        part = tid % PARTS
        if t < valid:
            gt = Int64(t0 + t)
            pre = ldg_v4_f32(pre_lag.iterator.toint() + gt * 16)
            pw = pre
            cm = [pre] * MULT
            if cutlass.const_expr(self.with_post):
                pw = ldg_v4_f32(post.iterator.toint() + gt * 16)
                cm = [ldg_v4_f32(comb.iterator.toint() + gt * 64 + j * 16) for j in range(MULT)]
            g_row = residual.iterator.toint() + (gt * MULT * H + hslice) * 2
            g_xrow = x.iterator.toint() + (gt * H + hslice) * 2
            rws = []
            xws = []
            for half in cutlass.range_constexpr(2):
                c = part + half * PARTS
                rws.append([ldg_v4_u32(g_row + j * H * 2 + c * 16) for j in range(MULT)])
                if cutlass.const_expr(self.with_post):
                    xws.append(ldg_v4_u32(g_xrow + c * 16))
            ssq_rc = (Float32(0.0), Float32(0.0))
            ssq_li = (Float32(0.0), Float32(0.0))
            for half in cutlass.range_constexpr(2):
                c = part + half * PARTS
                r_addr = s_r + t * self.r_row + (c // 4) * self.r_chunk + (c % 4) * 4
                cur = rws[half]
                if cutlass.const_expr(self.with_post):
                    cur = residual_update(pw, cm, xws[half], rws[half])
                    for s in cutlass.range_constexpr(MULT):
                        stg_v4_u32(
                            residual_out.iterator.toint()
                            + ((gt * MULT + s) * H + hslice + c * 8) * 2,
                            cur[s],
                        )
                # Word w of stream s lands in k16 block 2 * s + w // 2, fragment column half w % 2.
                for s in cutlass.range_constexpr(MULT):
                    for w in cutlass.range_constexpr(4):
                        sts_u32(r_addr + (2 * s + w // 2) * 32 + (w % 2) * 16, cur[s][w])
                li, ssq_rc, ssq_li = lagged_collapse(cur, pre, ssq_rc, ssq_li)
                sts_v4_u32(s_x + t * self.x_row + c * 16, li)
            sts_f32(sbase + self.o_prc + (part * self.tile + t) * 4, ssq_rc[0] + ssq_rc[1])
            sts_f32(sbase + self.o_pli + (part * self.tile + t) * 4, ssq_li[0] + ssq_li[1])
        cute.arch.sync_threads()

        # ---- mixer GEMM on m16n8k16 BF16: A = weight fragments, B = residual_cur tokens
        mbar_wait(bar_w, 0)
        warp = tid // 32
        lane = tid % 32
        g = lane // 4
        q = lane % 4
        # ldmatrix rows: lanes 0-7 / 8-15 / 16-23 / 24-31 = tokens 0-7 at k, 0-7 at k + 8,
        # 8-15 at k, 8-15 at k + 8
        mrow = (lane % 8) + (lane // 16) * 8
        mk = ((lane // 8) % 2) * 8
        if warp < MMA_WARPS:
            acc = [[[Float32(0.0)] * 4 for _ in range(self.n_tiles)] for _ in range(3)]
            for step in cutlass.range_constexpr(self.steps_per_warp):
                kk = warp * self.steps_per_warp + step
                a = mixer_fragments(s_w + (kk * 32 + lane) * 48, self.fp32_weight)
                b = []
                for pair in cutlass.range_constexpr((self.n_tiles + 1) // 2):
                    tok = cutlass.min(pair * 16 + mrow, self.tile - 1)
                    m4 = ldsm_x4(
                        s_r + tok * self.r_row + kk // 8 * self.r_chunk + (kk % 8) * 32 + mk * 2
                    )
                    b.append((m4[0], m4[1]))
                    b.append((m4[2], m4[3]))
                for nt in cutlass.range_constexpr(self.n_tiles):
                    for mt in cutlass.range_constexpr(3):
                        acc[mt][nt] = list(mma_bf16(a[mt], b[nt], acc[mt][nt]))
            # Rows g / g + 8 of the three m tiles are high g, high g + 8 | high g + 16, low g |
            # low g + 8, low g + 16, so each thread holds both parts of mixes g, g + 8 and g + 16.
            cute.arch.barrier(barrier_id=1, number_of_threads=MMA_WARPS * 32)
            for nt in cutlass.range_constexpr(self.n_tiles):
                col = nt * 8 + 2 * q
                for mi in cutlass.range_constexpr(3):
                    hi_t, hi_r = ((0, 0), (0, 2), (1, 0))[mi]
                    lo_t, lo_r = ((1, 2), (2, 0), (2, 2))[mi]
                    sts_v2_f32(
                        s_w + ((warp * MIXES + mi * 8 + g) * self.cols + col) * 4,
                        acc[hi_t][nt][hi_r] + acc[lo_t][nt][lo_r],
                        acc[hi_t][nt][hi_r + 1] + acc[lo_t][nt][lo_r + 1],
                    )
        cute.arch.sync_threads()

        # ---- CTA partial per token: 24 mixes (warps in order), sums of squares of residual_cur and li
        s_cta = sbase + self.o_cta
        s_cli = sbase + self.o_cli
        for k in cutlass.range_constexpr((self.tile * 26 + THREADS - 1) // THREADS):
            i = tid + k * THREADS
            if i < self.tile * MIXES:
                n = i // self.tile
                tt = i % self.tile
                parts = [
                    lds_f32(s_w + ((w * MIXES + n) * self.cols + tt) * 4) for w in range(MMA_WARPS)
                ]
                v = Float32(0.0)
                for w in cutlass.range_constexpr(MMA_WARPS):
                    v = v + parts[w]
                sts_f32(s_cta + (tt * RECV + n) * 4, v)
            elif i < self.tile * 26:
                ii = i - self.tile * MIXES
                kind = ii // self.tile
                tt = ii % self.tile
                src = sbase + self.o_prc + kind * (self.o_pli - self.o_prc) + tt * 4
                parts = [lds_f32(src + j * self.tile * 4) for j in range(PARTS)]
                v = Float32(0.0)
                for j in cutlass.range_constexpr(PARTS):
                    v = v + parts[j]
                if kind == 0:
                    sts_f32(s_cta + (tt * RECV + MIXES) * 4, v)
                else:
                    sts_f32(s_cli + tt * 4, v)
        cute.arch.sync_threads()

        # ---- push token t's partial to its owner (rank t % 16, slot t // 16) and the li sums to all
        cute.arch.cluster_wait()
        quads = RECV // 4
        li_quads = self.li_words // 4
        if tid < self.tile * quads:
            tt = tid // quads
            j = tid % quads
            dst = sbase + self.o_rmix + (((tt // CLUSTER) * CLUSTER + rank) * RECV + j * 4) * 4
            st_async_v4(dst, lds_v4_u32(s_cta + (tt * RECV + j * 4) * 4), bar_x, tt % CLUSTER)
        elif tid < self.tile * quads + CLUSTER * li_quads:
            i = tid - self.tile * quads
            j = i % li_quads
            dst = sbase + self.o_rli + (rank * self.li_words + j * 4) * 4
            st_async_v4(dst, lds_v4_u32(s_cli + j * 16), bar_x, i // li_quads)
        mbar_wait(bar_x, 0, scope="cluster")
        cute.arch.cluster_arrive_relaxed()
        cute.arch.griddepcontrol_launch_dependents()

        # ---- totals in rank order: li rstd of every token, the 24 mixes and sum of squares of owned ones
        s_tot = sbase + self.o_tot
        s_rstd = sbase + self.o_rstd
        if tid < self.tile:
            parts = [
                lds_f32(sbase + self.o_rli + (p * self.li_words + tid) * 4) for p in range(CLUSTER)
            ]
            v = Float32(0.0)
            for p in cutlass.range_constexpr(CLUSTER):
                v = v + parts[p]
            sts_f32(s_rstd + tid * 4, cute.math.rsqrt(v / Float32(H) + norm_eps))
        item = tid - 32
        if (item >= 0) & (item < self.owned * 25):
            o = item // 25
            vi = item % 25
            parts = [
                lds_f32(sbase + self.o_rmix + ((o * CLUSTER + p) * RECV + vi) * 4)
                for p in range(CLUSTER)
            ]
            v = Float32(0.0)
            for p in cutlass.range_constexpr(CLUSTER):
                v = v + parts[p]
            sts_f32(s_tot + (o * RECV + vi) * 4, v)
        cute.arch.sync_threads()

        if tid < 32:
            # 16 lanes per owned token
            self.coefficients(
                s_tot + (lane // 16) * RECV * 4,
                s_hcw,
                sbase + self.o_rows + (lane // 16) * 64,
                rank + (lane // 16) * CLUSTER,
                lane % 16,
                t0,
                valid,
                pre_out,
                post_out,
                comb_out,
                rms_eps,
                hc_eps,
                sinkhorn_eps,
                post_mult,
            )
        else:
            # layer_input = bf16(li * rstd * norm_w) for this CTA's hidden slice
            for k in cutlass.range_constexpr(
                (self.tile * self.chunks + THREADS - 33) // (THREADS - 32)
            ):
                u = tid - 32 + k * (THREADS - 32)
                tt = u // self.chunks
                c = u % self.chunks
                if cutlass.const_expr(self.mxfp8):
                    # The 4 lanes of a 32-wide MXFP8 block share its maximum by shuffles, so every
                    # lane computes (past the last token on the tile's last row) and valid ones store.
                    ts = cutlass.min(tt, self.tile - 1)
                    out = self.layer_input_words(s_x, s_rstd, norm_w, hslice, ts, c)
                    vals = []
                    for p in cutlass.range_constexpr(4):
                        vals.append(bf16x2_lo(out[p]))
                        vals.append(bf16x2_hi(out[p]))
                    amax = Float32(0.0)
                    for v in vals:
                        amax = cute.arch.fmax(amax, cute.arch.fmax(v, -v))
                    amax = cute.arch.fmax(amax, shfl_xor_f32(amax, 1))
                    amax = cute.arch.fmax(amax, shfl_xor_f32(amax, 2))
                    if tt < valid:
                        row = Int64(t0 + tt)
                        stg_v4_u32(
                            layer_input.iterator.toint() + (row * H + hslice + c * 8) * 2, out
                        )
                        w0, w1, sf = mxfp8_block(amax, vals)
                        stg_v2_u32(mxfp8_out + row * H + hslice + c * 8, w0, w1)
                        if c % 4 == 0:
                            kb = (hslice + c * 8) // 32
                            stg_u8(
                                mxfp8_scale
                                + (row // 128) * (H // 128 * 512)
                                + (kb // 4) * 512
                                + (row % 32) * 16
                                + (row % 128) // 32 * 4
                                + kb % 4,
                                sf,
                            )
                elif tt < valid:
                    out = self.layer_input_words(s_x, s_rstd, norm_w, hslice, tt, c)
                    stg_v4_u32(
                        layer_input.iterator.toint() + (Int64(t0 + tt) * H + hslice + c * 8) * 2,
                        out,
                    )
        # No CTA leaves while its peers may still read its barriers.
        cute.arch.cluster_wait()

    @cute.jit
    def layer_input_words(self, s_x, s_rstd, norm_w, hslice, tt, c):
        """BF16 pairs of ``li * rstd * norm_w`` for 8-wide chunk ``c`` of tile token ``tt``."""
        li = lds_v4_u32(s_x + tt * self.x_row + c * 16)
        nw = ldg_v4_u32(norm_w.iterator.toint() + hslice * 2 + c * 16)
        rstd = lds_f32(s_rstd + tt * 4)
        out = []
        for p in cutlass.range_constexpr(4):
            lo = (bf16x2_lo(li[p]) * rstd) * bf16x2_lo(nw[p])
            hi = (bf16x2_hi(li[p]) * rstd) * bf16x2_hi(nw[p])
            out.append(pack_bf16x2(lo, hi))
        return out

    @cute.jit
    def coefficients(
        self,
        tot,
        s_hcw,
        s_rows,
        tt,
        r,
        t0,
        valid,
        pre_out,
        post_out,
        comb_out,
        rms_eps: Float32,
        hc_eps: Float32,
        eps: Float32,
        post_mult: Float32,
    ):
        """pre / post / Sinkhorn comb of token ``tt`` from its mixes, in ``mhc_fused_hc``'s order.

        Lane ``r`` of the token's 16: 0-3 pre, 4-7 post, 8-11 the softmax of comb row ``r - 8``;
        lane 12 then runs the Sinkhorn iterations on the four rows. With ``sinkhorn_iters == 0``
        lanes 8-11 store the softmax rows to ``comb_out`` for ``MhcSinkhornKernel``.
        """
        rstd = cute.math.rsqrt(lds_f32(tot + MIXES * 4) / Float32(MULT * self.hidden) + rms_eps)
        gt = Int64(t0 + tt)
        if r < 2 * MULT:
            v = cute.math.fma(
                lds_f32(tot + r * 4) * rstd,
                lds_f32(s_hcw + (r // MULT) * 4),
                lds_f32(s_hcw + (3 + r) * 4),
            )
            if r < MULT:
                if tt < valid:
                    stg_f32(pre_out.iterator.toint() + (gt * MULT + r) * 4, sigmoid(v) + hc_eps)
            elif tt < valid:
                stg_f32(
                    post_out.iterator.toint() + (gt * MULT + r - MULT) * 4, sigmoid(v) * post_mult
                )
        elif r < 3 * MULT:
            i = r - 2 * MULT
            s2 = lds_f32(s_hcw + 2 * 4)
            row = [
                cute.math.fma(
                    lds_f32(tot + (8 + 4 * i + k) * 4) * rstd,
                    s2,
                    lds_f32(s_hcw + (11 + 4 * i + k) * 4),
                )
                for k in range(MULT)
            ]
            row_max = cute.arch.fmax(cute.arch.fmax(row[0], row[1]), cute.arch.fmax(row[2], row[3]))
            row = [cute.math.exp(v - row_max) for v in row]
            inv = rcp(row[0] + row[1] + row[2] + row[3])
            row = [cute.math.fma(v, inv, eps) for v in row]
            if cutlass.const_expr(self.sinkhorn_iters == 0):
                if tt < valid:
                    stg_v4_u32(
                        comb_out.iterator.toint() + (gt * 16 + i * 4) * 4,
                        [f32_bits(v) for v in row],
                    )
            else:
                for k in cutlass.range_constexpr(MULT):
                    sts_f32(s_rows + (4 * i + k) * 4, row[k])
        if cutlass.const_expr(self.sinkhorn_iters > 0):
            cute.arch.sync_warp()
            if r == 3 * MULT:
                out = self.sinkhorn([lds_f32(s_rows + k * 4) for k in range(MULT * MULT)], eps)
                if tt < valid:
                    for i in cutlass.range_constexpr(MULT):
                        stg_v4_u32(
                            comb_out.iterator.toint() + (gt * 16 + i * 4) * 4,
                            [f32_bits(v) for v in out[4 * i : 4 * i + 4]],
                        )

    @cute.jit
    def sinkhorn(self, c, eps: Float32):
        """A column normalization, then ``sinkhorn_iters - 1`` row and column normalizations."""
        c0, c1, c2, c3, c4, c5, c6, c7, c8, c9, c10, c11, c12, c13, c14, c15 = self.col_normalize(
            c, eps
        )
        for _ in cutlass.range(self.sinkhorn_iters - 1, unroll=1):
            cc = [c0, c1, c2, c3, c4, c5, c6, c7, c8, c9, c10, c11, c12, c13, c14, c15]
            rr = []
            for i in cutlass.range_constexpr(MULT):
                rinv = rcp(cc[4 * i] + cc[4 * i + 1] + cc[4 * i + 2] + cc[4 * i + 3] + eps)
                rr.extend([cc[4 * i + k] * rinv for k in range(MULT)])
            c0, c1, c2, c3, c4, c5, c6, c7, c8, c9, c10, c11, c12, c13, c14, c15 = (
                self.col_normalize(rr, eps)
            )
        return [c0, c1, c2, c3, c4, c5, c6, c7, c8, c9, c10, c11, c12, c13, c14, c15]

    @staticmethod
    def col_normalize(c, eps):
        """Column sums (r0 + r1) + (r2 + r3), ``mhc_fused_hc``'s shuffle order."""
        out = list(c)
        for k in range(MULT):
            inv = rcp((c[k] + c[4 + k]) + (c[8 + k] + c[12 + k]) + eps)
            for i in range(MULT):
                out[4 * i + k] = c[4 * i + k] * inv
        return out


MhcBoundaryKernel.kernel.set_name_prefix(
    MhcBoundaryKernel.__name__, remove_cutlass_symbol=True, keep_mangled_name=False
)


class MhcStreamKernel:
    """Batches above one wave: persistent CTAs per hidden slice stream groups of 8 tokens.

    CTA ``(r, p)`` keeps slice ``r`` of the prepared weight in shared memory and takes token groups
    ``p, p + ctas, ...``. A warp runs a whole group over the slice's 32-wide chunks: lane ``(n, q)``
    owns hidden ``[32 c + 8 q, 32 c + 8 q + 8)`` of token ``n`` in chunk ``c``, which is its B fragment
    of the chunk's eight k16 blocks, while the next chunk's activations are in flight. It writes li
    unnormalized to ``layer_input`` and one partial per token and slice (24 mixes, sums of squares of
    residual_cur and li) that ``MhcFinalizeKernel`` reduces in slice order.
    """

    def __init__(self, hidden: int, with_post: bool, ctas: int, fp32_weight: bool = False):
        self.hidden = hidden
        self.with_post = with_post
        self.ctas = ctas
        self.fp32_weight = fp32_weight  # the stored FP32 mixer, split in place once it lands
        self.slice = hidden // CLUSTER
        self.chunks = self.slice // 32
        self.w_bytes = MULT * self.slice // 16 * 32 * 48

    @cute.jit
    def __call__(
        self, x, residual, post, comb, pre_lag, weight, residual_out, layer_input, partials, stream
    ):
        self.kernel(
            x, residual, post, comb, pre_lag, weight, residual_out, layer_input, partials
        ).launch(
            grid=[CLUSTER * self.ctas, 1, 1],
            block=[STREAM_WARPS * 32, 1, 1],
            stream=stream,
            use_pdl=TRTLLM_ENABLE_PDL,
        )

    @cute.kernel
    def kernel(self, x, residual, post, comb, pre_lag, weight, residual_out, layer_input, partials):
        H = self.hidden
        tid = cute.arch.thread_idx()[0]
        bid = cute.arch.block_idx()[0]
        r = bid % CLUSTER
        p = bid // CLUSTER
        M = residual.shape[0]
        groups = ((M + 7) // 8 - p + self.ctas - 1) // self.ctas

        smem = SmemAllocator()
        s_w = smem.allocate(self.w_bytes + 8, 128).toint()
        bar_w = s_w + self.w_bytes
        if tid == 0:
            mbar_init(bar_w, 1)
            mbar_fence_init()
            mbar_expect_tx(bar_w, self.w_bytes)
        cute.arch.sync_threads()
        copies = 10
        jw = tid - (STREAM_WARPS * 32 - copies)
        if jw >= 0:
            size = self.w_bytes // copies
            bulk_g2s(
                s_w + jw * size,
                weight.iterator.toint() + Int64(r) * self.w_bytes + jw * size,
                size,
                bar_w,
            )
        # The weight is prepared at load time; the activations come from the previous kernel.
        cute.arch.griddepcontrol_wait()

        warp = tid // 32
        lane = tid % 32
        n = lane // 4
        q = lane % 4
        waited = Int32(0)
        act = self.load_chunk(
            x, residual, p + cutlass.min(warp, groups - 1) * self.ctas, 0, r, n, q, M
        )
        if cutlass.const_expr(self.fp32_weight):
            # The stored FP32 mixer, split once for every group of the CTA.
            mbar_wait(bar_w, 0)
            for e in cutlass.range(tid, self.w_bytes // 48, STREAM_WARPS * 32, unroll=1):
                split_fp32_fragment(s_w + e * 48)
            cute.arch.sync_threads()
        for u in cutlass.range(warp, groups, STREAM_WARPS, unroll=1):
            grp = p + u * self.ctas
            t = grp * 8 + n
            tc = Int64(cutlass.min(t, M - 1))
            pre = ldg_v4_f32(pre_lag.iterator.toint() + tc * 16)
            pw = pre
            cm = [pre] * MULT
            if cutlass.const_expr(self.with_post):
                pw = ldg_v4_f32(post.iterator.toint() + tc * 16)
                cm = [ldg_v4_f32(comb.iterator.toint() + tc * 64 + j * 16) for j in range(MULT)]
            acc = [[Float32(0.0)] * 4 for _ in range(3)]
            ssq_rc = (Float32(0.0), Float32(0.0))
            ssq_li = (Float32(0.0), Float32(0.0))
            for c in cutlass.range_constexpr(self.chunks):
                h0 = Int64(r * self.slice + c * 32 + q * 8)
                if cutlass.const_expr(c + 1 < self.chunks):
                    nxt = self.load_chunk(x, residual, grp, c + 1, r, n, q, M)
                else:
                    nxt_u = cutlass.min(u + STREAM_WARPS, groups - 1)
                    nxt = self.load_chunk(x, residual, p + nxt_u * self.ctas, 0, r, n, q, M)
                cur = act[:MULT]
                if cutlass.const_expr(self.with_post):
                    cur = residual_update(pw, cm, act[MULT], act[:MULT])
                    if t < M:
                        for s in cutlass.range_constexpr(MULT):
                            stg_v4_u32(
                                residual_out.iterator.toint()
                                + ((Int64(t) * MULT + s) * H + h0) * 2,
                                cur[s],
                            )
                li, ssq_rc, ssq_li = lagged_collapse(cur, pre, ssq_rc, ssq_li)
                if t < M:
                    stg_v4_u32(layer_input.iterator.toint() + (Int64(t) * H + h0) * 2, li)
                if cutlass.const_expr(c == 0):
                    if waited == 0:
                        mbar_wait(bar_w, 0)
                        waited = Int32(1)
                # k16 block kb of the chunk: stream kb // 2, hidden half kb % 2 of every lane's 8.
                frag = s_w + (c * 8 * 32 + lane) * 48
                for kb in cutlass.range_constexpr(8):
                    a = [lds_v4_u32(frag + kb * 32 * 48 + 16 * mt) for mt in range(3)]
                    b = (cur[kb // 2][2 * (kb % 2)], cur[kb // 2][2 * (kb % 2) + 1])
                    for mt in cutlass.range_constexpr(3):
                        acc[mt] = list(mma_bf16(a[mt], b, acc[mt]))
                act = nxt
            src = ssq_rc[0] + ssq_rc[1]
            sli = ssq_li[0] + ssq_li[1]
            for m in cutlass.range_constexpr(2):
                src = src + shfl_xor_f32(src, 1 << m)
                sli = sli + shfl_xor_f32(sli, 1 << m)
            # The accumulator columns are tokens 2q and 2q + 1 of the group (see MhcBoundaryKernel).
            g = lane // 4
            for e in cutlass.range_constexpr(2):
                tok = grp * 8 + 2 * q + e
                if tok < M:
                    dst = partials.iterator.toint() + (Int64(tok) * CLUSTER + r) * PART * 4
                    for mi in cutlass.range_constexpr(3):
                        hi_t, hi_r = ((0, 0), (0, 2), (1, 0))[mi]
                        lo_t, lo_r = ((1, 2), (2, 0), (2, 2))[mi]
                        stg_f32(dst + (mi * 8 + g) * 4, acc[hi_t][hi_r + e] + acc[lo_t][lo_r + e])
            if (q == 0) & (t < M):
                dst = partials.iterator.toint() + (Int64(t) * CLUSTER + r) * PART * 4
                stg_f32(dst + MIXES * 4, src)
                stg_f32(dst + (MIXES + 1) * 4, sli)
        # Triggered last: dependents launched earlier would hold SMs while they wait.
        cute.arch.griddepcontrol_launch_dependents()

    @cute.jit
    def load_chunk(self, x, residual, grp, c, r, n, q, M):
        """This lane's residual (and x) words of chunk ``c`` of token group ``grp``."""
        H = self.hidden
        tc = Int64(cutlass.min(grp * 8 + n, M - 1))
        h0 = Int64(r * self.slice + c * 32 + q * 8)
        row = residual.iterator.toint() + (tc * MULT * H + h0) * 2
        out = [ldg_v4_u32_ordered(row + j * H * 2) for j in range(MULT)]
        if cutlass.const_expr(self.with_post):
            out.append(ldg_v4_u32_ordered(x.iterator.toint() + (tc * H + h0) * 2))
        return out


MhcStreamKernel.kernel.set_name_prefix(
    MhcStreamKernel.__name__, remove_cutlass_symbol=True, keep_mangled_name=False
)


class MhcFinalizeKernel(MhcBoundaryKernel):
    """``MhcStreamKernel``'s second launch, ``FINAL_TOKENS`` tokens per CTA.

    Warps ``2j`` and ``2j + 1`` normalize token ``j``'s li in place with all their loads in flight; the
    last four warps sum the slice partials in slice order and run the coefficients, 16 lanes a token.
    """

    @cute.jit
    def __call__(
        self,
        partials,
        scale,
        base,
        norm_w,
        layer_input,
        pre_out,
        post_out,
        comb_out,
        rms_eps: Float32,
        hc_eps: Float32,
        sinkhorn_eps: Float32,
        post_mult: Float32,
        norm_eps: Float32,
        stream,
    ):
        self.kernel(
            partials,
            scale,
            base,
            norm_w,
            layer_input,
            pre_out,
            post_out,
            comb_out,
            rms_eps,
            hc_eps,
            sinkhorn_eps,
            post_mult,
            norm_eps,
        ).launch(
            grid=[(partials.shape[0] + FINAL_TOKENS - 1) // FINAL_TOKENS, 1, 1],
            block=[(2 * FINAL_TOKENS + 4) * 32, 1, 1],
            stream=stream,
            use_pdl=TRTLLM_ENABLE_PDL,
        )

    @cute.kernel
    def kernel(
        self,
        partials,
        scale,
        base,
        norm_w,
        layer_input,
        pre_out,
        post_out,
        comb_out,
        rms_eps: Float32,
        hc_eps: Float32,
        sinkhorn_eps: Float32,
        post_mult: Float32,
        norm_eps: Float32,
    ):
        H = self.hidden
        threads = (2 * FINAL_TOKENS + 4) * 32
        tid = cute.arch.thread_idx()[0]
        t0 = cute.arch.block_idx()[0] * FINAL_TOKENS
        valid = cutlass.min(FINAL_TOKENS, partials.shape[0] - t0)
        warp = tid // 32
        lane = tid % 32

        smem = SmemAllocator()
        s_tot = smem.allocate(FINAL_TOKENS * (PART + 16) * 4 + 32 * 4 + H * 2, 128).toint()
        s_rows = s_tot + FINAL_TOKENS * PART * 4
        s_hcw = s_rows + FINAL_TOKENS * 64
        s_nw = s_hcw + 32 * 4
        if tid < 3 + MIXES:
            if tid < 3:
                sts_f32(s_hcw + tid * 4, ldg_f32(scale.iterator.toint() + tid * 4))
            else:
                sts_f32(s_hcw + tid * 4, ldg_f32(base.iterator.toint() + (tid - 3) * 4))
        for k in cutlass.range_constexpr((H // 8 + threads - 1) // threads):
            c = tid + k * threads
            if c < H // 8:
                sts_v4_u32(s_nw + c * 16, ldg_v4_u32(norm_w.iterator.toint() + c * 16))
        cute.arch.griddepcontrol_wait()

        if warp < 2 * FINAL_TOKENS:
            j = warp // 2
            row = layer_input.iterator.toint() + Int64(t0 + cutlass.min(j, valid - 1)) * H * 2
            cs = [lane + (warp % 2 + 2 * i) * 32 for i in range(H // 8 // 64)]
            lis = [ldg_v4_u32_ordered(row + c * 16) for c in cs]
            cute.arch.sync_threads()
            if j < valid:
                rstd = cute.math.rsqrt(
                    lds_f32(s_tot + (j * PART + MIXES + 1) * 4) / Float32(H) + norm_eps
                )
                for i in cutlass.range_constexpr(len(cs)):
                    nw = lds_v4_u32(s_nw + cs[i] * 16)
                    out = []
                    for p in cutlass.range_constexpr(4):
                        lo = (bf16x2_lo(lis[i][p]) * rstd) * bf16x2_lo(nw[p])
                        hi = (bf16x2_hi(lis[i][p]) * rstd) * bf16x2_hi(nw[p])
                        out.append(pack_bf16x2(lo, hi))
                    stg_v4_u32(row + cs[i] * 16, out)
        else:
            i = tid - 2 * FINAL_TOKENS * 32
            if i < FINAL_TOKENS * PART // 4:
                tt = i // (PART // 4)
                src = (
                    partials.iterator.toint()
                    + (
                        (Int64(t0 + cutlass.min(tt, valid - 1)) * CLUSTER) * PART
                        + i % (PART // 4) * 4
                    )
                    * 4
                )
                parts = [ldg_v4_f32(src + r * PART * 4) for r in range(CLUSTER)]
                tot = [Float32(0.0)] * 4
                for r in cutlass.range_constexpr(CLUSTER):
                    tot = [tot[k] + parts[r][k] for k in range(4)]
                for k in cutlass.range_constexpr(4):
                    sts_f32(s_tot + (tt * PART + i % (PART // 4) * 4 + k) * 4, tot[k])
            cute.arch.sync_threads()
            self.coefficients(
                s_tot + (i // 16) * PART * 4,
                s_hcw,
                s_rows + (i // 16) * 64,
                i // 16,
                i % 16,
                t0,
                valid,
                pre_out,
                post_out,
                comb_out,
                rms_eps,
                hc_eps,
                sinkhorn_eps,
                post_mult,
            )


class MhcSinkhornKernel(MhcBoundaryKernel):
    """The Sinkhorn iterations of the comb rows that a boundary run with ``sinkhorn_iters = 0`` wrote,
    in place, one token per thread."""

    def __init__(self, sinkhorn_iters: int):
        self.sinkhorn_iters = sinkhorn_iters

    @cute.jit
    def __call__(self, comb, sinkhorn_eps: Float32, stream):
        self.kernel(comb, sinkhorn_eps).launch(
            grid=[(comb.shape[0] + 127) // 128, 1, 1], block=[128, 1, 1], stream=stream
        )

    @cute.kernel
    def kernel(self, comb, sinkhorn_eps: Float32):
        t = cute.arch.block_idx()[0] * 128 + cute.arch.thread_idx()[0]
        if t < comb.shape[0]:
            row = comb.iterator.toint() + Int64(t) * 64
            c = [v for i in range(MULT) for v in ldg_v4_f32(row + i * 16)]
            out = self.sinkhorn(c, sinkhorn_eps)
            for i in cutlass.range_constexpr(MULT):
                stg_v4_u32(row + i * 16, [f32_bits(v) for v in out[4 * i : 4 * i + 4]])


# Residual chunks each ``MhcCoefficientKernel`` warp keeps in flight; it divides a slice's chunks.
COEFFICIENT_LOAD_DEPTH = 5


class MhcCoefficientKernel(MhcBoundaryKernel):
    """A boundary's ``pre`` / ``post`` / ``comb`` from its residual in one launch, off the critical path.

    ``ctas`` persistent CTAs per hidden slice compute the mixes and the sum of squares of each token
    group (8 tokens) and slice as ``MhcStreamKernel`` does without a post update, bit for bit, and
    store them to ``partials``; each warp keeps ``COEFFICIENT_LOAD_DEPTH`` chunks of loads in
    flight. The warp that stores the last of a group's 16 slice partials (a per-group arrival
    counter, reset by that warp) sums them in slice order and runs the coefficients of the group's 8
    tokens with the Sinkhorn iterations, value for value as ``MhcFinalizeKernel`` does. Few CTAs per
    slice leave the other SMs to the sublayer this kernel overlaps.
    """

    def __init__(self, hidden: int, sinkhorn_iters: int, fp32_weight: bool = False):
        super().__init__(hidden, False, sinkhorn_iters, fp32_weight=fp32_weight)
        self.stream = MhcStreamKernel(hidden, False, 1)
        self.w_bytes = self.stream.w_bytes
        assert self.stream.chunks % COEFFICIENT_LOAD_DEPTH == 0

    @cute.jit
    def __call__(
        self,
        residual,
        weight,
        scale,
        base,
        partials,
        counters,
        pre_out,
        post_out,
        comb_out,
        rms_eps: Float32,
        hc_eps: Float32,
        sinkhorn_eps: Float32,
        post_mult: Float32,
        ctas: Int32,
        stream,
    ):
        self.kernel(
            residual,
            weight,
            scale,
            base,
            partials,
            counters,
            pre_out,
            post_out,
            comb_out,
            rms_eps,
            hc_eps,
            sinkhorn_eps,
            post_mult,
            ctas,
        ).launch(
            grid=[CLUSTER * ctas, 1, 1],
            block=[STREAM_WARPS * 32, 1, 1],
            stream=stream,
        )

    @cute.kernel
    def kernel(
        self,
        residual,
        weight,
        scale,
        base,
        partials,
        counters,
        pre_out,
        post_out,
        comb_out,
        rms_eps: Float32,
        hc_eps: Float32,
        sinkhorn_eps: Float32,
        post_mult: Float32,
        ctas: Int32,
    ):
        tid = cute.arch.thread_idx()[0]
        bid = cute.arch.block_idx()[0]
        r = bid % CLUSTER
        p = bid // CLUSTER
        M = residual.shape[0]
        groups = ((M + 7) // 8 - p + ctas - 1) // ctas

        smem = SmemAllocator()
        s_w = smem.allocate(self.w_bytes + 8 + 32 * 4 + STREAM_WARPS * 8 * (PART + 16) * 4, 128)
        s_w = s_w.toint()
        bar_w = s_w + self.w_bytes
        s_hcw = bar_w + 8
        s_scratch = s_hcw + 32 * 4
        if tid == 0:
            mbar_init(bar_w, 1)
            mbar_fence_init()
            mbar_expect_tx(bar_w, self.w_bytes)
        elif (tid >= 32) & (tid < 32 + 3 + MIXES):
            i = tid - 32
            if i < 3:
                sts_f32(s_hcw + i * 4, ldg_f32(scale.iterator.toint() + i * 4))
            else:
                sts_f32(s_hcw + i * 4, ldg_f32(base.iterator.toint() + (i - 3) * 4))
        cute.arch.sync_threads()
        copies = 10
        jw = tid - (STREAM_WARPS * 32 - copies)
        if jw >= 0:
            size = self.w_bytes // copies
            bulk_g2s(
                s_w + jw * size,
                weight.iterator.toint() + Int64(r) * self.w_bytes + jw * size,
                size,
                bar_w,
            )

        warp = tid // 32
        lane = tid % 32
        n = lane // 4
        q = lane % 4
        CH = self.stream.chunks
        D = COEFFICIENT_LOAD_DEPTH
        s_tot = s_scratch + warp * 8 * (PART + 16) * 4
        s_rows = s_tot + 8 * PART * 4
        waited = Int32(0)
        # The residual keeps the L2 priority its writer (the critical half) gave it.
        keep = l2_policy("evict_unchanged")
        # Chunk c of a group sits in ring slot c % D; the loads run D chunks ahead, into the next
        # group across the end of one (CH % D == 0 keeps the slots aligned from group to group).
        first = p + cutlass.max(cutlass.min(warp, groups - 1), Int32(0)) * ctas
        ring = [self.load_chunk(residual, first, c, r, n, q, M, keep) for c in range(D)]
        if cutlass.const_expr(self.fp32_weight):
            # The stored FP32 mixer, split once for every group of the CTA.
            mbar_wait(bar_w, 0)
            for e in cutlass.range(tid, self.w_bytes // 48, STREAM_WARPS * 32, unroll=1):
                split_fp32_fragment(s_w + e * 48)
            cute.arch.sync_threads()
        for u in cutlass.range(warp, groups, STREAM_WARPS, unroll=1):
            grp = p + u * ctas
            nxt_grp = p + cutlass.min(u + STREAM_WARPS, groups - 1) * ctas
            t = grp * 8 + n
            acc = [[Float32(0.0)] * 4 for _ in range(3)]
            ssq_rc = (Float32(0.0), Float32(0.0))
            for c in cutlass.range_constexpr(CH):
                cur = ring[c % D]
                if cutlass.const_expr(c + D < CH):
                    ring[c % D] = self.load_chunk(residual, grp, c + D, r, n, q, M, keep)
                else:
                    ring[c % D] = self.load_chunk(residual, nxt_grp, c + D - CH, r, n, q, M, keep)
                # lagged_collapse's order of the sum of squares
                for w in cutlass.range_constexpr(4):
                    for j in cutlass.range_constexpr(MULT):
                        v = (bf16x2_lo(cur[j][w]), bf16x2_hi(cur[j][w]))
                        ssq_rc = cute.arch.fma_packed_f32x2(v, v, ssq_rc)
                if cutlass.const_expr(c == 0):
                    if waited == 0:
                        mbar_wait(bar_w, 0)
                        waited = Int32(1)
                frag = s_w + (c * 8 * 32 + lane) * 48
                for kb in cutlass.range_constexpr(8):
                    a = [lds_v4_u32(frag + kb * 32 * 48 + 16 * mt) for mt in range(3)]
                    b = (cur[kb // 2][2 * (kb % 2)], cur[kb // 2][2 * (kb % 2) + 1])
                    for mt in cutlass.range_constexpr(3):
                        acc[mt] = list(mma_bf16(a[mt], b, acc[mt]))
            src = ssq_rc[0] + ssq_rc[1]
            for m in cutlass.range_constexpr(2):
                src = src + shfl_xor_f32(src, 1 << m)
            g = lane // 4
            for e in cutlass.range_constexpr(2):
                tok = grp * 8 + 2 * q + e
                if tok < M:
                    dst = partials.iterator.toint() + (Int64(tok) * CLUSTER + r) * PART * 4
                    for mi in cutlass.range_constexpr(3):
                        hi_t, hi_r = ((0, 0), (0, 2), (1, 0))[mi]
                        lo_t, lo_r = ((1, 2), (2, 0), (2, 2))[mi]
                        stg_f32(dst + (mi * 8 + g) * 4, acc[hi_t][hi_r + e] + acc[lo_t][lo_r + e])
            if (q == 0) & (t < M):
                dst = partials.iterator.toint() + (Int64(t) * CLUSTER + r) * PART * 4
                stg_f32(dst + MIXES * 4, src)
            # ---- the group's last slice partial finalizes its coefficients
            fence_gpu()
            cute.arch.sync_warp()
            old = Int32(0)
            counter = counters.iterator.toint() + Int64(grp) * 4
            if lane == 0:
                old = atom_add_acq_rel(counter, 1)
            old = shfl_idx_i32(old, 0)
            if old == CLUSTER - 1:
                fence_gpu()
                if lane == 0:
                    stg_u32(counter, Uint32(0))
                t0 = grp * 8
                valid = cutlass.min(8, M - t0)
                # Slice sums in slice order: 7 float4 of each of the 8 tokens, 32 lanes a pass.
                quads = (MIXES + 1 + 3) // 4
                for k in cutlass.range_constexpr((8 * quads + 31) // 32):
                    item = lane + 32 * k
                    if item < 8 * quads:
                        tt = item // quads
                        k4 = item % quads
                        src_p = (
                            partials.iterator.toint()
                            + ((Int64(t0 + cutlass.min(tt, valid - 1)) * CLUSTER) * PART + k4 * 4)
                            * 4
                        )
                        parts = [ldg_cg_v4_f32(src_p + rr * PART * 4) for rr in range(CLUSTER)]
                        tot = [Float32(0.0)] * 4
                        for rr in cutlass.range_constexpr(CLUSTER):
                            tot = [tot[x] + parts[rr][x] for x in range(4)]
                        for x in cutlass.range_constexpr(4):
                            sts_f32(s_tot + (tt * PART + k4 * 4 + x) * 4, tot[x])
                cute.arch.sync_warp()
                self.coefficients8(
                    s_tot,
                    s_rows,
                    s_hcw,
                    lane,
                    t0,
                    valid,
                    pre_out,
                    post_out,
                    comb_out,
                    rms_eps,
                    hc_eps,
                    sinkhorn_eps,
                    post_mult,
                )
                cute.arch.sync_warp()

    @cute.jit
    def load_chunk(self, residual, grp, c, r, n, q, M, policy):
        """This lane's residual words of chunk ``c`` of token group ``grp`` (``MhcStreamKernel``'s
        without ``x``), tagged with an L2 policy."""
        H = self.hidden
        tc = Int64(cutlass.min(grp * 8 + n, M - 1))
        h0 = Int64(r * self.slice + c * 32 + q * 8)
        row = residual.iterator.toint() + (tc * MULT * H + h0) * 2
        return [ldg_v4_u32_l2(row + j * H * 2, policy) for j in range(MULT)]

    @cute.jit
    def coefficients8(
        self,
        s_tot,
        s_rows,
        s_hcw,
        lane,
        t0,
        valid,
        pre_out,
        post_out,
        comb_out,
        rms_eps: Float32,
        hc_eps: Float32,
        eps: Float32,
        post_mult: Float32,
    ):
        """``coefficients`` of 8 tokens in one warp pass, value for value: lane ``(j, i)`` computes
        pre ``i``, post ``i`` and the softmax of comb row ``i`` of token ``j``, then lanes 0-7 run
        the Sinkhorn iterations of their token."""
        j = lane // 4
        i = lane % 4
        tot = s_tot + j * PART * 4
        rstd = cute.math.rsqrt(lds_f32(tot + MIXES * 4) / Float32(MULT * self.hidden) + rms_eps)
        gt = Int64(t0 + j)
        v_pre = cute.math.fma(
            lds_f32(tot + i * 4) * rstd, lds_f32(s_hcw), lds_f32(s_hcw + (3 + i) * 4)
        )
        v_post = cute.math.fma(
            lds_f32(tot + (MULT + i) * 4) * rstd,
            lds_f32(s_hcw + 4),
            lds_f32(s_hcw + (3 + MULT + i) * 4),
        )
        if j < valid:
            stg_f32(pre_out.iterator.toint() + (gt * MULT + i) * 4, sigmoid(v_pre) + hc_eps)
            stg_f32(post_out.iterator.toint() + (gt * MULT + i) * 4, sigmoid(v_post) * post_mult)
        s2 = lds_f32(s_hcw + 2 * 4)
        row = [
            cute.math.fma(
                lds_f32(tot + (8 + 4 * i + k) * 4) * rstd,
                s2,
                lds_f32(s_hcw + (11 + 4 * i + k) * 4),
            )
            for k in range(MULT)
        ]
        row_max = cute.arch.fmax(cute.arch.fmax(row[0], row[1]), cute.arch.fmax(row[2], row[3]))
        row = [cute.math.exp(v - row_max) for v in row]
        inv = rcp(row[0] + row[1] + row[2] + row[3])
        row = [cute.math.fma(v, inv, eps) for v in row]
        for k in cutlass.range_constexpr(MULT):
            sts_f32(s_rows + (j * 16 + 4 * i + k) * 4, row[k])
        cute.arch.sync_warp()
        if lane < valid:
            rows = s_rows + lane * 64
            out = self.sinkhorn([lds_f32(rows + k * 4) for k in range(MULT * MULT)], eps)
            for x in cutlass.range_constexpr(MULT):
                stg_v4_u32(
                    comb_out.iterator.toint() + (Int64(t0 + lane) * 16 + x * 4) * 4,
                    [f32_bits(v) for v in out[4 * x : 4 * x + 4]],
                )


MhcCoefficientKernel.kernel.set_name_prefix(
    MhcCoefficientKernel.__name__, remove_cutlass_symbol=True, keep_mangled_name=False
)


# ``MhcCoefficientMixKernel``: warps per CTA, token groups per warp, weight chunks per CTA, residual chunks per group.
MIX_WARPS, MIX_GROUPS, MIX_SLOTS, MIX_LOAD_DEPTH = 4, 2, 4, 4
# ``(depth, slots, min_blocks)``: residual chunks per group, weight chunk slots (12 KB each), no register bound.
_MIX_CFG = (MIX_LOAD_DEPTH, MIX_SLOTS, 0)
# ``MhcCoefficientFinalizeKernel``: warps (one token group each) per CTA.
FIN_WARPS = 2


class MhcCoefficientMixKernel(MhcCoefficientKernel):
    """``MhcCoefficientKernel``'s slice partials alone, two token groups per A-fragment load, bit for bit its own; the
    slice's weight streams through ``MIX_SLOTS`` chunk slots so a CTA fits beside the GEMMs it overlaps."""

    def __init__(
        self,
        hidden: int,
        sinkhorn_iters: int,
        depth: int = MIX_LOAD_DEPTH,
        slots: int = MIX_SLOTS,
        min_blocks: int = 0,
        fp32_weight: bool = False,
    ):
        super().__init__(hidden, sinkhorn_iters, fp32_weight)
        # The kernel body runs two groups per warp and fills every ring slot from the slice's chunks.
        assert MIX_GROUPS == 2
        assert self.stream.chunks >= max(slots, depth)
        self.depth, self.slots, self.min_blocks = depth, slots, min_blocks

    @cute.jit
    def __call__(self, residual, weight, partials, ctas: Int32, stream):
        bounds = {}
        if cutlass.const_expr(self.min_blocks > 0):
            bounds = {
                "max_number_threads": [MIX_WARPS * 32, 1, 1],
                "min_blocks_per_mp": self.min_blocks,
            }
        self.kernel(residual, weight, partials, ctas).launch(
            grid=[CLUSTER * ctas, 1, 1],
            block=[MIX_WARPS * 32, 1, 1],
            stream=stream,
            **bounds,
        )

    @cute.kernel
    def kernel(self, residual, weight, partials, ctas: Int32):
        tid = cute.arch.thread_idx()[0]
        bid = cute.arch.block_idx()[0]
        r = bid % CLUSTER
        p = bid // CLUSTER
        M = residual.shape[0]
        n_groups = (M + 7) // 8
        CH = self.stream.chunks
        CB = self.w_bytes // CH
        S = self.slots
        D = self.depth
        # Warps with a group (warp w's first is p + 2 w ctas); every lane of those releases the slots.
        active = cutlass.min((n_groups - p + 2 * ctas - 1) // (2 * ctas), MIX_WARPS)

        smem = SmemAllocator()
        s_w = smem.allocate(S * CB + 2 * S * 8, 128)
        s_w = s_w.toint()
        full = s_w + S * CB
        empty = full + S * 8
        w_src = weight.iterator.toint() + Int64(r) * self.w_bytes
        if tid == 0:
            for s in cutlass.range_constexpr(S):
                mbar_init(full + s * 8, 1)
                mbar_init(empty + s * 8, active * 32)
            mbar_fence_init()
            for s in cutlass.range_constexpr(S):
                mbar_expect_tx(full + s * 8, CB)
                bulk_g2s(s_w + s * CB, w_src + s * CB, CB, full + s * 8)
        cute.arch.sync_threads()

        warp = tid // 32
        lane = tid % 32
        n = lane // 4
        q = lane % 4
        if warp < active:
            g0 = p + 2 * warp * ctas
            g1 = g0 + ctas
            g1_load = cutlass.min(g1, n_groups - 1)
            # The residual keeps the L2 priority its writer (the critical half) gave it.
            keep = l2_policy("evict_unchanged")
            ring0 = [self.load_chunk(residual, g0, c, r, n, q, M, keep) for c in range(D)]
            ring1 = [self.load_chunk(residual, g1_load, c, r, n, q, M, keep) for c in range(D)]
            acc0 = [[Float32(0.0)] * 4 for _ in range(3)]
            acc1 = [[Float32(0.0)] * 4 for _ in range(3)]
            ssq0 = (Float32(0.0), Float32(0.0))
            ssq1 = (Float32(0.0), Float32(0.0))
            for c in cutlass.range_constexpr(CH):
                cur0 = ring0[c % D]
                cur1 = ring1[c % D]
                if cutlass.const_expr(c + D < CH):
                    ring0[c % D] = self.load_chunk(residual, g0, c + D, r, n, q, M, keep)
                    ring1[c % D] = self.load_chunk(residual, g1_load, c + D, r, n, q, M, keep)
                # lagged_collapse's order of the sum of squares, per group
                for w in cutlass.range_constexpr(4):
                    for j in cutlass.range_constexpr(MULT):
                        v0 = (bf16x2_lo(cur0[j][w]), bf16x2_hi(cur0[j][w]))
                        ssq0 = cute.arch.fma_packed_f32x2(v0, v0, ssq0)
                        v1 = (bf16x2_lo(cur1[j][w]), bf16x2_hi(cur1[j][w]))
                        ssq1 = cute.arch.fma_packed_f32x2(v1, v1, ssq1)
                slot = c % S
                mbar_wait(full + slot * 8, (c // S) % 2)
                if cutlass.const_expr(self.fp32_weight):
                    # The slot's stored FP32 mixer, split once for every active warp.
                    for e in cutlass.range(tid, CB // 48, active * 32, unroll=1):
                        split_fp32_fragment(s_w + slot * CB + e * 48)
                    cute.arch.barrier(barrier_id=1, number_of_threads=active * 32)
                frag = s_w + slot * CB + lane * 48
                for kb in cutlass.range_constexpr(8):
                    a = [lds_v4_u32(frag + kb * 32 * 48 + 16 * mt) for mt in range(3)]
                    b0 = (cur0[kb // 2][2 * (kb % 2)], cur0[kb // 2][2 * (kb % 2) + 1])
                    b1 = (cur1[kb // 2][2 * (kb % 2)], cur1[kb // 2][2 * (kb % 2) + 1])
                    for mt in cutlass.range_constexpr(3):
                        acc0[mt] = list(mma_bf16(a[mt], b0, acc0[mt]))
                    for mt in cutlass.range_constexpr(3):
                        acc1[mt] = list(mma_bf16(a[mt], b1, acc1[mt]))
                # Each lane releases the slot after its own reads of it.
                mbar_arrive(empty + slot * 8)
                if cutlass.const_expr(c + S < CH):
                    if tid == 0:
                        mbar_wait(empty + slot * 8, (c // S) % 2)
                        mbar_expect_tx(full + slot * 8, CB)
                        # Proxy fence: all lanes' generic reads of the slot precede the async copy that overwrites it.
                        cute.arch.fence_proxy("async.shared", space="cta")
                        bulk_g2s(s_w + slot * CB, w_src + (c + S) * CB, CB, full + slot * 8)
            self.store_partials(partials, acc0, ssq0, g0, r, lane, q, M)
            if g1 < n_groups:
                self.store_partials(partials, acc1, ssq1, g1, r, lane, q, M)

    @cute.jit
    def store_partials(self, partials, acc, ssq_rc, grp, r, lane, q, M):
        """One group's partial stores, as ``MhcCoefficientKernel`` writes them."""
        src = ssq_rc[0] + ssq_rc[1]
        for m in cutlass.range_constexpr(2):
            src = src + shfl_xor_f32(src, 1 << m)
        g = lane // 4
        t = grp * 8 + g
        for e in cutlass.range_constexpr(2):
            tok = grp * 8 + 2 * q + e
            if tok < M:
                dst = partials.iterator.toint() + (Int64(tok) * CLUSTER + r) * PART * 4
                for mi in cutlass.range_constexpr(3):
                    hi_t, hi_r = ((0, 0), (0, 2), (1, 0))[mi]
                    lo_t, lo_r = ((1, 2), (2, 0), (2, 2))[mi]
                    stg_f32(dst + (mi * 8 + g) * 4, acc[hi_t][hi_r + e] + acc[lo_t][lo_r + e])
        if (q == 0) & (t < M):
            dst = partials.iterator.toint() + (Int64(t) * CLUSTER + r) * PART * 4
            stg_f32(dst + MIXES * 4, src)


MhcCoefficientMixKernel.kernel.set_name_prefix(
    MhcCoefficientMixKernel.__name__, remove_cutlass_symbol=True, keep_mangled_name=False
)


class MhcCoefficientFinalizeKernel(MhcCoefficientKernel):
    """``MhcCoefficientKernel``'s finalize as its own launch after ``MhcCoefficientMixKernel``: a warp per token group
    sums its 16 slice partials in slice order and runs ``coefficients8``, value for value."""

    @cute.jit
    def __call__(
        self,
        partials,
        scale,
        base,
        pre_out,
        post_out,
        comb_out,
        rms_eps: Float32,
        hc_eps: Float32,
        sinkhorn_eps: Float32,
        post_mult: Float32,
        ctas: Int32,
        stream,
    ):
        self.kernel(
            partials,
            scale,
            base,
            pre_out,
            post_out,
            comb_out,
            rms_eps,
            hc_eps,
            sinkhorn_eps,
            post_mult,
        ).launch(grid=[ctas, 1, 1], block=[FIN_WARPS * 32, 1, 1], stream=stream)

    @cute.kernel
    def kernel(
        self,
        partials,
        scale,
        base,
        pre_out,
        post_out,
        comb_out,
        rms_eps: Float32,
        hc_eps: Float32,
        sinkhorn_eps: Float32,
        post_mult: Float32,
    ):
        tid = cute.arch.thread_idx()[0]
        bid = cute.arch.block_idx()[0]
        smem = SmemAllocator()
        s_hcw = smem.allocate(32 * 4 + FIN_WARPS * 8 * (PART + 16) * 4, 128)
        s_hcw = s_hcw.toint()
        if tid < 3:
            sts_f32(s_hcw + tid * 4, ldg_f32(scale.iterator.toint() + tid * 4))
        elif tid < 3 + MIXES:
            sts_f32(s_hcw + tid * 4, ldg_f32(base.iterator.toint() + (tid - 3) * 4))
        cute.arch.sync_threads()
        warp = tid // 32
        lane = tid % 32
        M = partials.shape[0]
        t0 = (bid * FIN_WARPS + warp) * 8
        if t0 < M:
            s_tot = s_hcw + 32 * 4 + warp * 8 * (PART + 16) * 4
            s_rows = s_tot + 8 * PART * 4
            valid = cutlass.min(8, M - t0)
            quads = (MIXES + 1 + 3) // 4
            items = 8 * quads
            passes = (items + 31) // 32
            # Both passes' loads in flight at once; the sums are MhcCoefficientKernel's, in slice order.
            parts = []
            for k in cutlass.range_constexpr(passes):
                item = cutlass.min(lane + 32 * k, items - 1)
                tt = item // quads
                k4 = item % quads
                src_p = (
                    partials.iterator.toint()
                    + ((Int64(t0 + cutlass.min(tt, valid - 1)) * CLUSTER) * PART + k4 * 4) * 4
                )
                parts.append([ldg_cg_v4_f32(src_p + rr * PART * 4) for rr in range(CLUSTER)])
            for k in cutlass.range_constexpr(passes):
                item = lane + 32 * k
                if item < items:
                    tt = item // quads
                    k4 = item % quads
                    tot = [Float32(0.0)] * 4
                    for rr in cutlass.range_constexpr(CLUSTER):
                        tot = [tot[x] + parts[k][rr][x] for x in range(4)]
                    for x in cutlass.range_constexpr(4):
                        sts_f32(s_tot + (tt * PART + k4 * 4 + x) * 4, tot[x])
            cute.arch.sync_warp()
            self.coefficients8(
                s_tot,
                s_rows,
                s_hcw,
                lane,
                t0,
                valid,
                pre_out,
                post_out,
                comb_out,
                rms_eps,
                hc_eps,
                sinkhorn_eps,
                post_mult,
            )


MhcCoefficientFinalizeKernel.kernel.set_name_prefix(
    MhcCoefficientFinalizeKernel.__name__, remove_cutlass_symbol=True, keep_mangled_name=False
)


# ``MhcSmallCoefficientKernel``'s K slices, BF16 weight parts (3 sum exactly) and warps per CTA.
SMALL_SLICES, SMALL_PARTS, SMALL_WARPS = 32, 3, 8


def weight_parts(v):
    """BF16 parts of 4 FP32 weights that sum to them exactly, as word pairs ``(w01, w23)``."""
    out = []
    for p in range(SMALL_PARTS):
        w01 = pack_bf16x2(v[0], v[1])
        w23 = pack_bf16x2(v[2], v[3])
        out.append((w01, w23))
        if p + 1 < SMALL_PARTS:
            v = [
                v[0] - bf16x2_lo(w01),
                v[1] - bf16x2_hi(w01),
                v[2] - bf16x2_lo(w23),
                v[3] - bf16x2_hi(w23),
            ]
    return out


class MhcSmallCoefficientKernel(MhcCoefficientKernel):
    """``pre`` / ``post`` / ``comb`` from the residual and FP32 ``fn``: K slices x ``ctas`` CTAs, a
    warp per 8-token group; a group's last slice sums the partials in slice order. Deterministic."""

    def __init__(self, hidden: int, sinkhorn_iters: int):
        super().__init__(hidden, sinkhorn_iters)
        assert self.supports(hidden)
        self.slices = SMALL_SLICES
        self.tiles = (MIXES * SMALL_PARTS + 15) // 16
        self.cslice = hidden // SMALL_SLICES
        self.ch = self.cslice // 32
        self.ring = 5 if self.ch % 5 == 0 else self.ch
        self.warps = SMALL_WARPS
        self.w_bytes = self.ch * 8 * 32 * 16 * self.tiles
        assert self.ch * 8 * 32 % (SMALL_WARPS * 32) == 0
        # Weight slots a thread loads before splitting them (3 float4 loads each).
        self.stage_batch = 5

    @staticmethod
    def supports(hidden: int) -> bool:
        return (
            hidden % (SMALL_SLICES * 32) == 0
            and hidden // CLUSTER // 32 % COEFFICIENT_LOAD_DEPTH == 0
        )

    @cute.jit
    def __call__(
        self,
        residual,
        fn,
        scale,
        base,
        partials,
        counters,
        pre_out,
        post_out,
        comb_out,
        rms_eps: Float32,
        hc_eps: Float32,
        sinkhorn_eps: Float32,
        post_mult: Float32,
        ctas: Int32,
        stream,
    ):
        self.kernel(
            residual,
            fn,
            scale,
            base,
            partials,
            counters,
            pre_out,
            post_out,
            comb_out,
            rms_eps,
            hc_eps,
            sinkhorn_eps,
            post_mult,
            ctas,
        ).launch(
            grid=[self.slices * ctas, 1, 1],
            block=[self.warps * 32, 1, 1],
            stream=stream,
        )

    @cute.kernel
    def kernel(
        self,
        residual,
        fn,
        scale,
        base,
        partials,
        counters,
        pre_out,
        post_out,
        comb_out,
        rms_eps: Float32,
        hc_eps: Float32,
        sinkhorn_eps: Float32,
        post_mult: Float32,
        ctas: Int32,
    ):
        H = self.hidden
        S = self.slices
        TL = self.tiles
        CH = self.ch
        D = self.ring
        tid = cute.arch.thread_idx()[0]
        bid = cute.arch.block_idx()[0]
        r = bid % S
        p = bid // S
        M = residual.shape[0]
        groups = ((M + 7) // 8 - p + ctas - 1) // ctas

        smem = SmemAllocator()
        s_w = smem.allocate(self.w_bytes + 32 * 4 + self.warps * 8 * (PART + 16) * 4, 128)
        s_w = s_w.toint()
        s_hcw = s_w + self.w_bytes
        s_scratch = s_hcw + 32 * 4

        warp = tid // 32
        lane = tid % 32
        n = lane // 4
        q = lane % 4
        # Keeps the critical half's L2 priority; the first chunks load while the weight stages.
        keep = l2_policy("evict_unchanged")
        first = p + cutlass.max(cutlass.min(warp, groups - 1), Int32(0)) * ctas
        ring = [self.load_chunk(residual, first, c, r, n, q, M, keep) for c in range(D)]

        if tid < 3 + MIXES:
            if tid < 3:
                sts_f32(s_hcw + tid * 4, ldg_f32(scale.iterator.toint() + tid * 4))
            else:
                sts_f32(s_hcw + tid * 4, ldg_f32(base.iterator.toint() + (tid - 3) * 4))
        # A fragments of the slice: slot (8 c + kb) * 32 + lane holds the lane's words of every
        # tile; the stacked rows are part-major (row 24 part + mix), zero past the last part.
        K = MULT * H
        T = self.warps * 32
        per = CH * 8 * 32 // T
        for b in cutlass.range_constexpr(0, per, self.stage_batch):
            loads = []
            for it in cutlass.range_constexpr(b, min(per, b + self.stage_batch)):
                slot = tid + it * T
                s_lane = slot % 32
                s_kb = (slot // 32) % 8
                s_h = r * self.cslice + (slot // 256) * 32 + (s_lane % 4) * 8 + (s_kb % 2) * 4
                s_k = Int64((s_kb // 2) * H + s_h)
                row = fn.iterator.toint() + (Int64(s_lane // 4) * K + s_k) * 4
                loads.append([ldg_v4_f32(row + Int64(jb * 8) * K * 4) for jb in range(3)])
            for it in cutlass.range_constexpr(b, min(per, b + self.stage_batch)):
                slot = tid + it * T
                words = [Uint32(0)] * (4 * TL)
                for jb in cutlass.range_constexpr(3):
                    wsplit = weight_parts(list(loads[it - b][jb]))
                    for wp in cutlass.range_constexpr(SMALL_PARTS):
                        widx = 3 * wp + jb
                        words[4 * (widx // 2) + widx % 2] = wsplit[wp][0]
                        words[4 * (widx // 2) + widx % 2 + 2] = wsplit[wp][1]
                for wt in cutlass.range_constexpr(TL):
                    sts_v4_u32(s_w + slot * 16 * TL + 16 * wt, words[4 * wt : 4 * wt + 4])
        cute.arch.sync_threads()

        s_tot = s_scratch + warp * 8 * (PART + 16) * 4
        s_rows = s_tot + 8 * PART * 4
        for u in cutlass.range(warp, groups, self.warps, unroll=1):
            grp = p + u * ctas
            nxt_grp = p + cutlass.min(u + self.warps, groups - 1) * ctas
            acc = [[Float32(0.0)] * 4 for _ in range(TL)]
            ssq_rc = (Float32(0.0), Float32(0.0))
            for c in cutlass.range_constexpr(CH):
                cur = ring[c % D]
                if cutlass.const_expr(c + D < CH):
                    ring[c % D] = self.load_chunk(residual, grp, c + D, r, n, q, M, keep)
                else:
                    ring[c % D] = self.load_chunk(residual, nxt_grp, c + D - CH, r, n, q, M, keep)
                # lagged_collapse's order of the sum of squares
                for w in cutlass.range_constexpr(4):
                    for j in cutlass.range_constexpr(MULT):
                        v = (bf16x2_lo(cur[j][w]), bf16x2_hi(cur[j][w]))
                        ssq_rc = cute.arch.fma_packed_f32x2(v, v, ssq_rc)
                frag = s_w + (c * 8 * 32 + lane) * 16 * TL
                for kb in cutlass.range_constexpr(8):
                    a = [lds_v4_u32(frag + kb * 32 * 16 * TL + 16 * mt) for mt in range(TL)]
                    b = (cur[kb // 2][2 * (kb % 2)], cur[kb // 2][2 * (kb % 2) + 1])
                    for mt in cutlass.range_constexpr(TL):
                        acc[mt] = list(mma_bf16(a[mt], b, acc[mt]))
            self.finish_group(
                acc,
                ssq_rc,
                grp,
                r,
                lane,
                M,
                partials,
                counters,
                s_tot,
                s_rows,
                s_hcw,
                pre_out,
                post_out,
                comb_out,
                rms_eps,
                hc_eps,
                sinkhorn_eps,
                post_mult,
            )

    @cute.jit
    def finish_group(
        self,
        acc,
        ssq_rc,
        grp,
        r,
        lane,
        M,
        partials,
        counters,
        s_tot,
        s_rows,
        s_hcw,
        pre_out,
        post_out,
        comb_out,
        rms_eps: Float32,
        hc_eps: Float32,
        sinkhorn_eps: Float32,
        post_mult: Float32,
    ):
        """Store this slice's partials of the group (mixes, sum of squares); the last of the group's
        slices sums them in slice order and runs the coefficients."""
        S = self.slices
        q = lane % 4
        t = grp * 8 + lane // 4
        src = ssq_rc[0] + ssq_rc[1]
        for m in cutlass.range_constexpr(2):
            src = src + shfl_xor_f32(src, 1 << m)
        # Accumulator columns 2q, 2q + 1 are tokens 2q, 2q + 1 of the group; the parts of mix
        # 8 mi + g sum as high + (middle + low).
        g = lane // 4
        for e in cutlass.range_constexpr(2):
            tok = grp * 8 + 2 * q + e
            if tok < M:
                dst = partials.iterator.toint() + (Int64(tok) * S + r) * PART * 4
                for mi in cutlass.range_constexpr(3):
                    vals = [
                        acc[(3 * pp + mi) // 2][2 * ((3 * pp + mi) % 2) + e]
                        for pp in range(SMALL_PARTS)
                    ]
                    total = vals[SMALL_PARTS - 1]
                    for pp in cutlass.range_constexpr(SMALL_PARTS - 1):
                        total = vals[SMALL_PARTS - 2 - pp] + total
                    stg_f32(dst + (mi * 8 + g) * 4, total)
        if (q == 0) & (t < M):
            dst = partials.iterator.toint() + (Int64(t) * S + r) * PART * 4
            stg_f32(dst + MIXES * 4, src)
        # ---- the group's last slice partial finalizes its coefficients
        fence_gpu()
        cute.arch.sync_warp()
        old = Int32(0)
        counter = counters.iterator.toint() + Int64(grp) * 4
        if lane == 0:
            old = atom_add_acq_rel(counter, 1)
        old = shfl_idx_i32(old, 0)
        if old == S - 1:
            fence_gpu()
            if lane == 0:
                stg_u32(counter, Uint32(0))
            t0 = grp * 8
            valid = cutlass.min(8, M - t0)
            # Slice sums in slice order: 7 float4 of each of the 8 tokens, 32 lanes a pass.
            quads = (MIXES + 1 + 3) // 4
            for k8 in cutlass.range_constexpr((8 * quads + 31) // 32):
                item = lane + 32 * k8
                if item < 8 * quads:
                    tt = item // quads
                    k4 = item % quads
                    src_p = (
                        partials.iterator.toint()
                        + ((Int64(t0 + cutlass.min(tt, valid - 1)) * S) * PART + k4 * 4) * 4
                    )
                    tot = [Float32(0.0)] * 4
                    batch = [ldg_cg_v4_f32(src_p + rr * PART * 4) for rr in range(S)]
                    for rr in cutlass.range_constexpr(S):
                        tot = [tot[x] + batch[rr][x] for x in range(4)]
                    for x in cutlass.range_constexpr(4):
                        sts_f32(s_tot + (tt * PART + k4 * 4 + x) * 4, tot[x])
            cute.arch.sync_warp()
            self.coefficients8(
                s_tot,
                s_rows,
                s_hcw,
                lane,
                t0,
                valid,
                pre_out,
                post_out,
                comb_out,
                rms_eps,
                hc_eps,
                sinkhorn_eps,
                post_mult,
            )
            cute.arch.sync_warp()

    @cute.jit
    def load_chunk(self, residual, grp, c, r, n, q, M, policy):
        """This lane's residual words of chunk ``c`` of token group ``grp`` in this slice."""
        H = self.hidden
        tc = Int64(cutlass.min(grp * 8 + n, M - 1))
        h0 = Int64(r * self.cslice + c * 32 + q * 8)
        row = residual.iterator.toint() + (tc * MULT * H + h0) * 2
        return [ldg_v4_u32_l2(row + j * H * 2, policy) for j in range(MULT)]


class Nvfp4QuantizeKernel:
    """``fp4_quantize(x, global_scale, 16, False, False)`` of contiguous BF16 rows: E2M1 bytes
    ``[rows, hidden / 2]`` and one E4M3 scale per 16 elements ``[rows, hidden / 16]`` (row-major).

    A thread converts ``CHUNKS`` chunks of 8 elements, ``THREADS`` chunks apart, and issues all their
    loads first; lanes ``2m`` and ``2m + 1`` hold the two halves of a 16-element block.
    """

    THREADS = 256
    CHUNKS = 4

    @cute.jit
    def __call__(self, x, fp4_out, sf_out, global_scale, stream):
        chunks = x.shape[0] * (x.shape[1] // 8)
        per_cta = self.THREADS * self.CHUNKS
        self.kernel(x, fp4_out, sf_out, global_scale, chunks).launch(
            grid=[ceil_div(chunks, per_cta), 1, 1],
            block=[self.THREADS, 1, 1],
            stream=stream,
        )

    @cute.kernel
    def kernel(self, x, fp4_out, sf_out, global_scale, chunks: Int32):
        tid = cute.arch.thread_idx()[0]
        first = cute.arch.block_idx()[0] * (self.THREADS * self.CHUNKS) + tid
        g = ldg_f32(global_scale.iterator.toint())
        words = []
        for i in cutlass.range_constexpr(self.CHUNKS):
            # Chunks past the end load the last one; their lane pairs are past the end too.
            c = cutlass.min(first + i * self.THREADS, chunks - 1)
            words.append(ldg_v4_u32_ordered(x.iterator.toint() + Int64(c) * 16))
        for i in cutlass.range_constexpr(self.CHUNKS):
            c = first + i * self.THREADS
            amax = bf16x2_absmax4(words[i])
            values = []
            for p in cutlass.range_constexpr(4):
                values += [bf16x2_lo(words[i][p]), bf16x2_hi(words[i][p])]
            word, sf = nvfp4_block(amax, shfl_xor_u32(amax, 1), g, values)
            if c < chunks:
                stg_u32(fp4_out.iterator.toint() + Int64(c) * 4, word)
                if tid % 2 == 0:
                    stg_u8(sf_out.iterator.toint() + Int64(c // 2), sf)


class Nvfp4Fp8QuantizeKernel(Nvfp4QuantizeKernel):
    """``Nvfp4QuantizeKernel`` that also writes ``fp8_quantize_1x128_packed_ue8m0(x, False)`` of the same
    rows: E4M3 ``[rows, hidden]`` and one UE8M0 scale per 128 elements, block ``b`` of a row at byte
    ``4 * (b // 4 * sld + row) + b % 4`` of the packed scales. The 16 lanes holding a block reduce its
    absolute maximum with shuffles."""

    @cute.jit
    def __call__(self, x, fp4_out, sf_out, global_scale, fp8_out, fp8_sf, sld: Int32, stream):
        chunks = x.shape[0] * (x.shape[1] // 8)
        per_cta = self.THREADS * self.CHUNKS
        self.kernel(
            x, fp4_out, sf_out, global_scale, fp8_out, fp8_sf, chunks, x.shape[1] // 8, sld
        ).launch(
            grid=[ceil_div(chunks, per_cta), 1, 1],
            block=[self.THREADS, 1, 1],
            stream=stream,
        )

    @cute.kernel
    def kernel(
        self,
        x,
        fp4_out,
        sf_out,
        global_scale,
        fp8_out,
        fp8_sf,
        chunks: Int32,
        row_chunks: Int32,
        sld: Int32,
    ):
        tid = cute.arch.thread_idx()[0]
        first = cute.arch.block_idx()[0] * (self.THREADS * self.CHUNKS) + tid
        g = ldg_f32(global_scale.iterator.toint())
        words = []
        for i in cutlass.range_constexpr(self.CHUNKS):
            # Chunks past the end load the last one; their 16-lane groups are past the end too.
            c = cutlass.min(first + i * self.THREADS, chunks - 1)
            words.append(ldg_v4_u32_ordered(x.iterator.toint() + Int64(c) * 16))
        for i in cutlass.range_constexpr(self.CHUNKS):
            c = first + i * self.THREADS
            amax = bf16x2_absmax4(words[i])
            values = []
            for p in cutlass.range_constexpr(4):
                values += [bf16x2_lo(words[i][p]), bf16x2_hi(words[i][p])]
            word, sf = nvfp4_block(amax, shfl_xor_u32(amax, 1), g, values)
            block_max = cute.arch.fmax(bf16x2_lo(amax), bf16x2_hi(amax))
            for mask in (8, 4, 2, 1):
                block_max = cute.arch.fmax(block_max, shfl_xor_f32(block_max, mask))
            lo, hi, scale = fp8_1x128_block(block_max, values)
            if c < chunks:
                stg_u32(fp4_out.iterator.toint() + Int64(c) * 4, word)
                if tid % 2 == 0:
                    stg_u8(sf_out.iterator.toint() + Int64(c // 2), sf)
                stg_v2_u32(fp8_out.iterator.toint() + Int64(c) * 8, lo, hi)
                if tid % 16 == 0:
                    row = c // row_chunks
                    block = (c - row * row_chunks) // 16
                    offset = (Int64(block // 4) * sld + row) * 4 + block % 4
                    stg_u8(fp8_sf.iterator.toint() + offset, scale)


def prepare_coefficient_weight(fn: torch.Tensor) -> torch.Tensor:
    """``fn [24, 4 * hidden]`` -> BF16 ``[high; low]`` rows ``[48, 4 * hidden]``: rounded to TF32
    (nearest, ties away, as the TF32 tensor-core path) and split into parts whose sum is exact."""
    bits = fn.contiguous().view(torch.int32)
    rounded = ((bits + 0x1000) & -0x2000).view(torch.float32)
    hi = rounded.to(torch.bfloat16)
    lo = (rounded - hi.float()).to(torch.bfloat16)
    return torch.cat([hi, lo]).contiguous()


def prepare_coefficient_weight_exact(fn: torch.Tensor) -> torch.Tensor:
    """``fn [24, 4 * hidden]`` -> BF16 ``[high; middle; low; 8 zero rows]`` ``[80, 4 * hidden]``
    whose sum is ``fn`` exactly (three BF16 parts hold FP32's 24-bit significand)."""
    w = fn.detach().float()
    hi = w.to(torch.bfloat16)
    rest = w - hi.float()
    mid = rest.to(torch.bfloat16)
    lo = (rest - mid.float()).to(torch.bfloat16)
    pad = torch.zeros(8, w.shape[1], dtype=torch.bfloat16, device=w.device)
    return torch.cat([hi, mid, lo, pad]).contiguous()


def prepare_boundary_weight(fn: torch.Tensor, fp32: bool = False) -> torch.Tensor:
    """``fn [24, 4 * hidden]`` -> int32 mma A fragments ``[16 slices, k16 steps, 32 lanes, 12]``.

    The 12 words of a lane are its A fragments of the three m16 tiles of the
    ``prepare_coefficient_weight`` rows. k16 step ``8 c + kb`` of a slice is chunk ``c`` (hidden
    ``[32 c, 32 c + 32)``), stream ``kb // 2``; fragment columns ``2q, 2q + 1`` and
    ``2q + 8, 2q + 9`` hold hidden ``8 q + 4 (kb % 2) + {0, 1}`` and ``+ {2, 3}`` of the chunk.
    With ``fp32`` the 12 words are ``fn``'s own FP32 values there instead (mixes g, g + 8, g + 16 x
    those 4 columns), a reordering only, which the kernels round and split as they load them.
    """
    hidden = fn.shape[1] // MULT
    S = hidden // CLUSTER
    dev = fn.device
    rank = torch.arange(CLUSTER, device=dev).view(-1, 1, 1, 1)
    kk = torch.arange(MULT * S // 16, device=dev).view(1, -1, 1, 1)
    lane = torch.arange(32, device=dev).view(1, 1, -1, 1)
    g, q = lane // 4, lane % 4
    c, kb = kk // 8, kk % 8
    base = (kb // 2) * hidden + rank * S + c * 32 + q * 8 + (kb % 2) * 4
    if fp32:
        assert fn.dtype == torch.float32, "the stored mixer is FP32"
        mixes = torch.tensor([0, 0, 0, 0, 8, 8, 8, 8, 16, 16, 16, 16], device=dev).view(1, 1, 1, -1)
        cols = torch.tensor([0, 1, 2, 3] * 3, device=dev).view(1, 1, 1, -1)
        return fn.detach()[mixes + g, base + cols].contiguous()
    pairs = prepare_coefficient_weight(fn).view(torch.int32)
    rows = torch.tensor([0, 8, 0, 8, 16, 24, 16, 24, 32, 40, 32, 40], device=dev).view(1, 1, 1, -1)
    upper = torch.tensor([0, 0, 2, 2, 0, 0, 2, 2, 0, 0, 2, 2], device=dev).view(1, 1, 1, -1)
    return pairs[rows + g, (base + upper) // 2].contiguous()


_COMPILED = set()


def compiled(
    hidden: int,
    with_post: bool,
    sinkhorn_iters: int,
    tokens: int,
    deferred: bool = False,
    mxfp8: bool = False,
    fp32: bool = False,
) -> bool:
    """Whether the kernels for this variant and batch are compiled (not allowed inside graph capture);
    ``deferred`` asks for the boundary without Sinkhorn iterations and ``mhc_sinkhorn``, ``mxfp8``
    for the single-pass kernel's MXFP8 ``layer_input``, ``fp32`` for the stored FP32 weight
    (``prepare_boundary_weight(fn, fp32=True)``)."""
    if deferred:
        return ("sinkhorn", sinkhorn_iters) in _COMPILED and compiled(
            hidden, with_post, 0, tokens, mxfp8=mxfp8, fp32=fp32
        )
    if tokens <= MAX_TOKENS:
        return (hidden, with_post, sinkhorn_iters, mxfp8, boundary_tile(tokens), fp32) in _COMPILED
    stream = ("stream", hidden, with_post, _stream_ctas(torch.cuda.current_device()), fp32)
    return stream in _COMPILED and ("finalize", hidden, sinkhorn_iters) in _COMPILED


def _mat(dtype, *shape):
    return cute.runtime.make_fake_compact_tensor(
        dtype, shape, stride_order=tuple(reversed(range(len(shape)))), assumed_align=16
    )


def boundary_tile(tokens: int) -> int:
    """Tokens per cluster of the single-pass kernel: the smallest of ``TILES`` that runs ``tokens`` in one
    wave, so small batches spread over every co-resident cluster."""
    return next(tile for tile in TILES if tile * CLUSTERS >= tokens)


@functools.cache
def _compile_tile(
    hidden: int, with_post: bool, sinkhorn_iters: int, mxfp8: bool, tile: int, fp32: bool = False
):
    tokens = cute.sym_int()
    bf16 = cutlass.BFloat16
    vec = (tokens, MULT)
    fn = cute.compile(
        MhcBoundaryKernel(hidden, with_post, sinkhorn_iters, mxfp8, tile, fp32),
        _mat(bf16, tokens, hidden),
        _mat(bf16, tokens, MULT, hidden),
        _mat(Float32, *vec),
        _mat(Float32, tokens, MULT * MULT),
        _mat(Float32, *vec),
        _mat(Int32, CLUSTER, MULT * (hidden // CLUSTER) // 16, 32, 12),
        _mat(Float32, 3),
        _mat(Float32, MIXES),
        _mat(bf16, hidden),
        _mat(bf16, tokens, MULT, hidden),
        _mat(bf16, tokens, hidden),
        _mat(Float32, *vec),
        _mat(Float32, *vec),
        _mat(Float32, tokens, MULT * MULT),
        Int64(0),
        Int64(0),
        Float32(0.0),
        Float32(0.0),
        Float32(0.0),
        Float32(0.0),
        Float32(0.0),
        cute.runtime.make_fake_stream(use_tvm_ffi_env_stream=True),
        options="--opt-level 2 --enable-tvm-ffi",
    )
    _COMPILED.add((hidden, with_post, sinkhorn_iters, mxfp8, tile, fp32))
    return fn


@functools.cache
def _stream_ctas(device_index: int) -> int:
    """Persistent CTAs per hidden slice of ``MhcStreamKernel``: one wave on the device."""
    return torch.cuda.get_device_properties(device_index).multi_processor_count // CLUSTER


@functools.cache
def _compile_stream(hidden: int, with_post: bool, ctas: int, fp32: bool = False):
    tokens = cute.sym_int()
    bf16 = cutlass.BFloat16
    fn = cute.compile(
        MhcStreamKernel(hidden, with_post, ctas, fp32),
        _mat(bf16, tokens, hidden),
        _mat(bf16, tokens, MULT, hidden),
        _mat(Float32, tokens, MULT),
        _mat(Float32, tokens, MULT * MULT),
        _mat(Float32, tokens, MULT),
        _mat(Int32, CLUSTER, MULT * (hidden // CLUSTER) // 16, 32, 12),
        _mat(bf16, tokens, MULT, hidden),
        _mat(bf16, tokens, hidden),
        _mat(Float32, tokens, CLUSTER, PART),
        cute.runtime.make_fake_stream(use_tvm_ffi_env_stream=True),
        options="--opt-level 2 --enable-tvm-ffi",
    )
    _COMPILED.add(("stream", hidden, with_post, ctas, fp32))
    return fn


@functools.cache
def _compile_finalize(hidden: int, sinkhorn_iters: int):
    tokens = cute.sym_int()
    vec = (tokens, MULT)
    fn = cute.compile(
        MhcFinalizeKernel(hidden, True, sinkhorn_iters),
        _mat(Float32, tokens, CLUSTER, PART),
        _mat(Float32, 3),
        _mat(Float32, MIXES),
        _mat(cutlass.BFloat16, hidden),
        _mat(cutlass.BFloat16, tokens, hidden),
        _mat(Float32, *vec),
        _mat(Float32, *vec),
        _mat(Float32, tokens, MULT * MULT),
        Float32(0.0),
        Float32(0.0),
        Float32(0.0),
        Float32(0.0),
        Float32(0.0),
        cute.runtime.make_fake_stream(use_tvm_ffi_env_stream=True),
        options="--opt-level 2 --enable-tvm-ffi",
    )
    _COMPILED.add(("finalize", hidden, sinkhorn_iters))
    return fn


@functools.cache
def _compile_sinkhorn(sinkhorn_iters: int):
    fn = cute.compile(
        MhcSinkhornKernel(sinkhorn_iters),
        _mat(Float32, cute.sym_int(), MULT * MULT),
        Float32(0.0),
        cute.runtime.make_fake_stream(use_tvm_ffi_env_stream=True),
        options="--opt-level 2 --enable-tvm-ffi",
    )
    _COMPILED.add(("sinkhorn", sinkhorn_iters))
    return fn


@functools.cache
def _compile_nvfp4_quantize(hidden: int):
    rows = cute.sym_int()
    fn = cute.compile(
        Nvfp4QuantizeKernel(),
        _mat(cutlass.BFloat16, rows, hidden),
        _mat(cutlass.Uint8, rows, hidden // 2),
        _mat(cutlass.Uint8, rows, hidden // 16),
        _mat(Float32, 1),
        cute.runtime.make_fake_stream(use_tvm_ffi_env_stream=True),
        options="--opt-level 2 --enable-tvm-ffi",
    )
    _COMPILED.add(("nvfp4_quantize", hidden))
    return fn


@functools.cache
def _compile_nvfp4_fp8_quantize(hidden: int):
    rows = cute.sym_int()
    fn = cute.compile(
        Nvfp4Fp8QuantizeKernel(),
        _mat(cutlass.BFloat16, rows, hidden),
        _mat(cutlass.Uint8, rows, hidden // 2),
        _mat(cutlass.Uint8, rows, hidden // 16),
        _mat(Float32, 1),
        _mat(cutlass.Uint8, rows, hidden),
        _mat(cutlass.Uint8, cute.sym_int()),
        Int32(0),
        cute.runtime.make_fake_stream(use_tvm_ffi_env_stream=True),
        options="--opt-level 2 --enable-tvm-ffi",
    )
    _COMPILED.add(("nvfp4_fp8_quantize", hidden))
    return fn


def _boundary_kernels(
    hidden: int,
    with_post: bool,
    sinkhorn_iters: int,
    mxfp8: bool,
    tokens: int,
    device_index: int,
    fp32: bool = False,
) -> tuple:
    """The compiled kernels :func:`mhc_boundary` runs for ``tokens``: the single-pass kernel up to
    ``MAX_TOKENS``, the stream and finalize kernels above."""
    if tokens <= MAX_TOKENS:
        return (
            _compile_tile(hidden, with_post, sinkhorn_iters, mxfp8, boundary_tile(tokens), fp32),
        )
    return (
        _compile_stream(hidden, with_post, _stream_ctas(device_index), fp32),
        _compile_finalize(hidden, sinkhorn_iters),
    )


def prewarm(hidden: int, sinkhorn_iters: int, max_tokens: int, fp32: bool = False) -> int:
    """Compile the kernels :func:`mhc_boundary` runs for an eager boundary (BF16 ``layer_input``) of
    up to ``max_tokens`` tokens, with and without a post update; returns how many were not compiled
    yet."""
    before = len(_COMPILED)
    device_index = torch.cuda.current_device()
    for with_post in (False, True):
        limit = min(max_tokens, POST_UPDATE_MAX_TOKENS if with_post else COLLAPSE_MAX_TOKENS)
        # Every size past MAX_TOKENS runs the same kernels.
        for tokens in range(1, min(limit, MAX_TOKENS + 1) + 1):
            _boundary_kernels(hidden, with_post, sinkhorn_iters, False, tokens, device_index, fp32)
    return len(_COMPILED) - before


def mhc_boundary(
    x_prev,
    residual_prev,
    post_prev,
    comb_prev,
    pre_lag,
    weight,
    scale,
    base,
    norm_weight,
    rms_eps,
    hc_eps,
    sinkhorn_eps,
    post_mult,
    norm_eps,
    sinkhorn_iters,
    mxfp8=False,
):
    """One lagged boundary; ``x_prev is None`` collapses ``residual_prev`` without a post update.

    Takes contiguous ``x_prev [B, hidden]``, ``residual_prev [B, 4, hidden]`` (BF16), ``post_prev
    [B, 4]``, ``comb_prev [B, 16]``, ``pre_lag [B, 4]`` (FP32), ``weight =
    prepare_boundary_weight(fn)`` (or its FP32 form, ``fp32=True``) and the BF16 ``norm_weight``
    folded into ``layer_input``.
    Up to ``MAX_TOKENS`` tokens run the single-pass kernel, more the stream and finalize kernels.
    With ``sinkhorn_iters = 0``, ``comb_cur`` holds the row softmax for ``mhc_sinkhorn``; a model
    with zero iterations passes 1, which gives its comb (the column normalization always runs).
    Returns ``(residual_cur, pre_cur, post_cur, comb_cur, layer_input, layer_input_mxfp8)``; with
    ``mxfp8`` the single-pass kernel also returns ``torch.ops.trtllm.mxfp8_quantize(layer_input,
    True)`` as ``layer_input_mxfp8`` (E4M3 values, swizzled UE8M0 scales), which is None otherwise.
    """
    tokens, mult, hidden = residual_prev.shape
    with_post = x_prev is not None
    dev = residual_prev.device
    layer_input = torch.empty(tokens, hidden, dtype=torch.bfloat16, device=dev)
    pre_cur, post_cur = torch.empty(2, tokens, mult, dtype=torch.float32, device=dev)
    comb_cur = torch.empty(tokens, mult * mult, dtype=torch.float32, device=dev)
    residual_cur = torch.empty_like(residual_prev) if with_post else residual_prev
    fp32 = weight.dtype == torch.float32
    activations = (
        x_prev if with_post else layer_input,
        residual_prev,
        post_prev if with_post else pre_cur,
        comb_prev if with_post else comb_cur,
        pre_lag,
        weight.view(torch.int32) if fp32 else weight,
    )
    layer_input_mxfp8 = None
    kernels = _boundary_kernels(hidden, with_post, sinkhorn_iters, mxfp8, tokens, dev.index, fp32)
    if tokens <= MAX_TOKENS:
        if mxfp8:
            layer_input_mxfp8 = (
                torch.empty(tokens, hidden, dtype=torch.float8_e4m3fn, device=dev),
                torch.empty(pad_up(tokens, 128) * hidden // 32, dtype=torch.uint8, device=dev),
            )
        (single_pass,) = kernels
        single_pass(
            *activations,
            scale,
            base,
            norm_weight,
            residual_cur,
            layer_input,
            pre_cur,
            post_cur,
            comb_cur,
            layer_input_mxfp8[0].data_ptr() if mxfp8 else 0,
            layer_input_mxfp8[1].data_ptr() if mxfp8 else 0,
            rms_eps,
            hc_eps,
            sinkhorn_eps,
            post_mult,
            norm_eps,
        )
    else:
        stream, finalize = kernels
        partials = torch.empty(tokens, CLUSTER, PART, dtype=torch.float32, device=dev)
        stream(*activations, residual_cur, layer_input, partials)
        finalize(
            partials,
            scale,
            base,
            norm_weight,
            layer_input,
            pre_cur,
            post_cur,
            comb_cur,
            rms_eps,
            hc_eps,
            sinkhorn_eps,
            post_mult,
            norm_eps,
        )
    return residual_cur, pre_cur, post_cur, comb_cur, layer_input, layer_input_mxfp8


def nvfp4_quantize_compiled(hidden: int) -> bool:
    """Whether ``nvfp4_quantize`` is compiled for ``hidden`` (not allowed inside graph capture)."""
    return ("nvfp4_quantize", hidden) in _COMPILED


def nvfp4_quantize(
    x: torch.Tensor, global_scale: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor]:
    """``fp4_quantize(x, global_scale, 16, False, False)`` of contiguous BF16 ``x [rows, hidden]`` with
    an FP32 ``global_scale [1]``: E2M1 ``[rows, hidden / 2]`` and E4M3 scales ``[rows, hidden / 16]``
    (uint8)."""
    rows, hidden = x.shape
    fp4 = torch.empty(rows, hidden // 2, dtype=torch.uint8, device=x.device)
    sf = torch.empty(rows, hidden // 16, dtype=torch.uint8, device=x.device)
    if rows:
        _compile_nvfp4_quantize(hidden)(x, fp4, sf, global_scale)
    return fp4, sf


def nvfp4_fp8_quantize_compiled(hidden: int) -> bool:
    """Whether ``nvfp4_fp8_quantize`` is compiled for ``hidden`` (not allowed inside graph capture)."""
    return ("nvfp4_fp8_quantize", hidden) in _COMPILED


def nvfp4_fp8_quantize(
    x: torch.Tensor, global_scale: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """``nvfp4_quantize(x, global_scale)`` and ``fp8_quantize_1x128_packed_ue8m0(x, False)`` in one
    pass over contiguous BF16 ``x [rows, hidden]``, ``hidden`` a multiple of 512: E2M1, E4M3 scales,
    E4M3 ``[rows, hidden]`` and the int32 packed UE8M0 scales ``[rows, hidden / 512]`` (MN-major,
    leading dimension rows padded to 4)."""
    rows, hidden = x.shape
    if hidden % 512:
        raise ValueError("nvfp4_fp8_quantize needs a hidden size that is a multiple of 512")
    sld = (rows + 3) // 4 * 4
    fp4 = torch.empty(rows, hidden // 2, dtype=torch.uint8, device=x.device)
    sf = torch.empty(rows, hidden // 16, dtype=torch.uint8, device=x.device)
    fp8 = torch.empty(rows, hidden, dtype=torch.float8_e4m3fn, device=x.device)
    packed = torch.empty(hidden // 512, sld, dtype=torch.int32, device=x.device)
    if sld > rows:
        packed[:, rows:].zero_()
    if rows:
        _compile_nvfp4_fp8_quantize(hidden)(
            x, fp4, sf, global_scale, fp8.view(torch.uint8), packed.view(torch.uint8).view(-1), sld
        )
    return fp4, sf, fp8, packed.t()[:rows]


def mhc_sinkhorn(comb, sinkhorn_eps, sinkhorn_iters):
    """Runs the Sinkhorn iterations of ``comb [B, 16]`` from ``mhc_boundary(..., sinkhorn_iters=0)`` in
    place."""
    _compile_sinkhorn(sinkhorn_iters)(comb, sinkhorn_eps)


# CTAs per hidden slice of ``mhc_coefficients``: enough for one token group (8 tokens) per warp,
# within these bounds; few CTAs leave the SMs to the sublayer it overlaps.
COEFFICIENT_MIN_CTAS_PER_SLICE = 2
COEFFICIENT_MAX_CTAS_PER_SLICE = 8
# Tokens one ``coefficient_counters`` buffer serves (one counter per group of 8).
COEFFICIENT_MAX_TOKENS = 4096


def coefficient_ctas_per_slice(tokens: int) -> int:
    """CTAs per hidden slice of ``mhc_coefficients`` for ``tokens`` rows."""
    ctas = ceil_div(ceil_div(tokens, 8), STREAM_WARPS)
    return min(max(ctas, COEFFICIENT_MIN_CTAS_PER_SLICE), COEFFICIENT_MAX_CTAS_PER_SLICE)


@functools.cache
def _compile_coefficients(hidden: int, sinkhorn_iters: int, fp32: bool = False):
    tokens = cute.sym_int()
    fn = cute.compile(
        MhcCoefficientKernel(hidden, sinkhorn_iters, fp32),
        _mat(cutlass.BFloat16, tokens, MULT, hidden),
        _mat(Int32, CLUSTER, MULT * (hidden // CLUSTER) // 16, 32, 12),
        _mat(Float32, 3),
        _mat(Float32, MIXES),
        _mat(Float32, tokens, CLUSTER, PART),
        _mat(Int32, cute.sym_int()),
        _mat(Float32, tokens, MULT),
        _mat(Float32, tokens, MULT),
        _mat(Float32, tokens, MULT * MULT),
        Float32(0.0),
        Float32(0.0),
        Float32(0.0),
        Float32(0.0),
        Int32(0),
        cute.runtime.make_fake_stream(use_tvm_ffi_env_stream=True),
        options="--opt-level 2 --enable-tvm-ffi",
    )
    _COMPILED.add(("coefficients", hidden, sinkhorn_iters, fp32))
    return fn


@functools.cache
def _compile_coefficient_mix(
    hidden: int, cfg: tuple = (MIX_LOAD_DEPTH, MIX_SLOTS, 0), fp32: bool = False
):
    tokens = cute.sym_int()
    fn = cute.compile(
        MhcCoefficientMixKernel(hidden, 1, *cfg, fp32_weight=fp32),
        _mat(cutlass.BFloat16, tokens, MULT, hidden),
        _mat(Int32, CLUSTER, MULT * (hidden // CLUSTER) // 16, 32, 12),
        _mat(Float32, tokens, CLUSTER, PART),
        Int32(0),
        cute.runtime.make_fake_stream(use_tvm_ffi_env_stream=True),
        options="--opt-level 2 --enable-tvm-ffi",
    )
    _COMPILED.add(("coefficient_mix", hidden, cfg, fp32))
    return fn


@functools.cache
def _compile_coefficient_finalize(hidden: int, sinkhorn_iters: int):
    tokens = cute.sym_int()
    fn = cute.compile(
        MhcCoefficientFinalizeKernel(hidden, sinkhorn_iters),
        _mat(Float32, tokens, CLUSTER, PART),
        _mat(Float32, 3),
        _mat(Float32, MIXES),
        _mat(Float32, tokens, MULT),
        _mat(Float32, tokens, MULT),
        _mat(Float32, tokens, MULT * MULT),
        Float32(0.0),
        Float32(0.0),
        Float32(0.0),
        Float32(0.0),
        Int32(0),
        cute.runtime.make_fake_stream(use_tvm_ffi_env_stream=True),
        options="--opt-level 2 --enable-tvm-ffi",
    )
    _COMPILED.add(("coefficient_finalize", hidden, sinkhorn_iters))
    return fn


def _wide_coefficients(wide: Optional[bool]) -> bool:
    # The mixer + finalizer pair holds fewer SMs for less time than the one-launch kernel on SM107.
    return get_sm_version() == 107 if wide is None else wide


def coefficients_compiled(
    hidden: int, sinkhorn_iters: int, wide: Optional[bool] = None, fp32: bool = False
) -> bool:
    """Whether ``mhc_coefficients`` is compiled for this variant (not allowed inside graph capture);
    ``fp32`` for the stored FP32 weight (``prepare_boundary_weight(fn, fp32=True)``)."""
    if _wide_coefficients(wide):
        return ("coefficient_mix", hidden, _MIX_CFG, fp32) in _COMPILED and (
            "coefficient_finalize",
            hidden,
            sinkhorn_iters,
        ) in _COMPILED
    return ("coefficients", hidden, sinkhorn_iters, fp32) in _COMPILED


def coefficient_counters(device) -> torch.Tensor:
    """Zeroed per-token-group arrival counters for ``mhc_coefficients``; the kernel leaves them
    zeroed. One buffer per boundary: launches sharing it must not overlap."""
    return torch.zeros(COEFFICIENT_MAX_TOKENS // 8, dtype=torch.int32, device=device)


def mhc_coefficients(
    residual,
    weight,
    scale,
    base,
    rms_eps,
    hc_eps,
    sinkhorn_eps,
    post_mult,
    sinkhorn_iters,
    counters,
    wide: Optional[bool] = None,
):
    """``(pre, post, comb)`` of a boundary from its BF16 residual ``[B, 4, hidden]`` alone.

    One launch of ``MhcCoefficientKernel``, bit for bit the coefficients of the stream boundary
    (``MhcStreamKernel`` + ``MhcFinalizeKernel``) of the same residual. ``counters`` is
    ``coefficient_counters``'s. ``wide`` (default: on SM107) launches ``MhcCoefficientMixKernel``
    and ``MhcCoefficientFinalizeKernel`` instead, for the same values; they leave ``counters`` alone.
    ``weight`` is ``prepare_boundary_weight(fn)`` or its FP32 form (``fp32=True``), with the same bits.
    """
    tokens, mult, hidden = residual.shape
    assert 0 < tokens <= 8 * counters.numel()
    dev = residual.device
    pre, post = torch.empty(2, tokens, mult, dtype=torch.float32, device=dev)
    comb = torch.empty(tokens, mult * mult, dtype=torch.float32, device=dev)
    partials = torch.empty(tokens, CLUSTER, PART, dtype=torch.float32, device=dev)
    fp32 = weight.dtype == torch.float32
    if fp32:
        weight = weight.view(torch.int32)
    if _wide_coefficients(wide):
        groups = ceil_div(tokens, 8)
        _compile_coefficient_mix(hidden, _MIX_CFG, fp32)(
            residual, weight, partials, ceil_div(groups, MIX_WARPS * MIX_GROUPS)
        )
        _compile_coefficient_finalize(hidden, sinkhorn_iters)(
            partials,
            scale,
            base,
            pre,
            post,
            comb,
            rms_eps,
            hc_eps,
            sinkhorn_eps,
            post_mult,
            ceil_div(groups, FIN_WARPS),
        )
        return pre, post, comb
    _compile_coefficients(hidden, sinkhorn_iters, fp32)(
        residual,
        weight,
        scale,
        base,
        partials,
        counters,
        pre,
        post,
        comb,
        rms_eps,
        hc_eps,
        sinkhorn_eps,
        post_mult,
        coefficient_ctas_per_slice(tokens),
    )
    return pre, post, comb


@functools.cache
def _compile_small_coefficients(hidden: int, sinkhorn_iters: int):
    tokens = cute.sym_int()
    fn = cute.compile(
        MhcSmallCoefficientKernel(hidden, sinkhorn_iters),
        _mat(cutlass.BFloat16, tokens, MULT, hidden),
        _mat(Float32, MIXES, MULT * hidden),
        _mat(Float32, 3),
        _mat(Float32, MIXES),
        _mat(Float32, tokens, SMALL_SLICES, PART),
        _mat(Int32, cute.sym_int()),
        _mat(Float32, tokens, MULT),
        _mat(Float32, tokens, MULT),
        _mat(Float32, tokens, MULT * MULT),
        Float32(0.0),
        Float32(0.0),
        Float32(0.0),
        Float32(0.0),
        Int32(0),
        cute.runtime.make_fake_stream(use_tvm_ffi_env_stream=True),
        options="--opt-level 2 --enable-tvm-ffi",
    )
    _COMPILED.add(("small_coefficients", hidden, sinkhorn_iters))
    return fn


def small_coefficients_compiled(hidden: int, sinkhorn_iters: int) -> bool:
    """Whether ``mhc_small_coefficients`` is compiled for this variant (not allowed in capture)."""
    return ("small_coefficients", hidden, sinkhorn_iters) in _COMPILED


def mhc_small_coefficients(
    residual, fn, scale, base, rms_eps, hc_eps, sinkhorn_eps, post_mult, sinkhorn_iters, counters
):
    """``(pre, post, comb)`` from the BF16 residual ``[B, 4, hidden]`` and the FP32 mixer weight
    ``fn [24, 4 * hidden]`` in one launch; ``counters`` is ``coefficient_counters``'s."""
    tokens, mult, hidden = residual.shape
    assert 0 < tokens <= 8 * counters.numel()
    ctas = ceil_div(ceil_div(tokens, 8), SMALL_WARPS)
    dev = residual.device
    pre, post = torch.empty(2, tokens, mult, dtype=torch.float32, device=dev)
    comb = torch.empty(tokens, mult * mult, dtype=torch.float32, device=dev)
    partials = torch.empty(tokens, SMALL_SLICES, PART, dtype=torch.float32, device=dev)
    _compile_small_coefficients(hidden, sinkhorn_iters)(
        residual,
        fn,
        scale,
        base,
        partials,
        counters,
        pre,
        post,
        comb,
        rms_eps,
        hc_eps,
        sinkhorn_eps,
        post_mult,
        ctas,
    )
    return pre, post, comb
