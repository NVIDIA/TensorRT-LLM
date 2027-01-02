# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
# http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
"""Self-contained inline PTX helpers for SM103 CuTe-DSL W4A8 clamped-ReLU2 MoE kernels.

Zero imports from sibling model families; all helpers target SM100/SM103 Blackwell
PTX ISA (``tcgen05``, ``cp.async``, ``mbarrier``, ``cvt.rp.satfinite.ue8m0x2``,
``cvt.rn.satfinite.e4m3x2``, ``tanh.approx.f32``, ``cvt.rn.bf16``, PDL).
"""

from __future__ import annotations

try:
    import cutlass
    import cutlass.cute as cute
    from cutlass import Float32, Int32, Int64
    from cutlass._mlir.dialects import llvm
    from cutlass.cutlass_dsl import T, dsl_user_op

    _HAS_CUTEDSL = True
except ImportError:
    cutlass = None
    cute = None
    Float32 = None
    Int32 = None
    Int64 = None
    llvm = None
    T = None

    def dsl_user_op(fn):  # type: ignore[misc]
        return fn

    _HAS_CUTEDSL = False

# Counter for unique PTX loop labels inside inline asm mbarrier / flag spin loops.
_LABEL_COUNTER = [0]

# L2 cache eviction policy hints (SM90+ / SM100+ / SM103).
EVICT_FIRST = 0x12F0000000000000
EVICT_NORMAL = 0x1000000000000000


def next_label(prefix: str) -> str:
    """Return a globally unique PTX local label with ``prefix``."""
    _LABEL_COUNTER[0] += 1
    return f"{prefix}_{_LABEL_COUNTER[0]}"


def _asm(res, operands, text, constraints, *, loc=None, ip=None):
    return llvm.inline_asm(
        res,
        operands,
        text,
        constraints,
        has_side_effects=True,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )


def _i32(v, loc, ip):
    return Int32(v).ir_value(loc=loc, ip=ip)


def _i64(v, loc, ip):
    return Int64(v).ir_value(loc=loc, ip=ip)


def _f32(v, loc, ip):
    return Float32(v).ir_value(loc=loc, ip=ip)


def _unpack(res, ty, cls, n, *, loc=None, ip=None):
    return tuple(cls(llvm.extractvalue(ty, res, [i], loc=loc, ip=ip)) for i in range(n))


# ---------------------------------------------------------------------------
# Async global -> shared copies (cp.async)
# ---------------------------------------------------------------------------


@dsl_user_op
def cp_async_16(dst, src, *, loc=None, ip=None):
    """``cp.async.cg.shared.global [dst], [src], 16``."""
    _asm(
        None,
        [_i32(dst, loc, ip), _i64(src, loc, ip)],
        "cp.async.cg.shared.global [$0], [$1], 16;",
        "r,l",
        loc=loc,
        ip=ip,
    )


@dsl_user_op
def cp_async_4(dst, src, *, loc=None, ip=None):
    """``cp.async.ca.shared.global [dst], [src], 4``."""
    _asm(
        None,
        [_i32(dst, loc, ip), _i64(src, loc, ip)],
        "cp.async.ca.shared.global [$0], [$1], 4;",
        "r,l",
        loc=loc,
        ip=ip,
    )


@dsl_user_op
def cp_async_16_ca_l2(dst, src, *, loc=None, ip=None):
    """``cp.async.ca.shared.global.L2::128B [dst], [src], 16``."""
    _asm(
        None,
        [_i32(dst, loc, ip), _i64(src, loc, ip)],
        "cp.async.ca.shared.global.L2::128B [$0], [$1], 16;",
        "r,l",
        loc=loc,
        ip=ip,
    )


@dsl_user_op
def cp_async_4_ca_l2(dst, src, *, loc=None, ip=None):
    """``cp.async.ca.shared.global.L2::128B [dst], [src], 4``."""
    _asm(
        None,
        [_i32(dst, loc, ip), _i64(src, loc, ip)],
        "cp.async.ca.shared.global.L2::128B [$0], [$1], 4;",
        "r,l",
        loc=loc,
        ip=ip,
    )


# ---------------------------------------------------------------------------
# Warp shuffles, reductions & bit manipulation
# ---------------------------------------------------------------------------


@dsl_user_op
def shfl_xor_f32(v, mask, *, loc=None, ip=None):
    """Butterfly shuffle of FP32 across all 32 lanes."""
    return Float32(
        _asm(
            T.f32(),
            [_f32(v, loc, ip), _i32(mask, loc, ip)],
            "shfl.sync.bfly.b32 $0, $1, $2, 0x1f, 0xffffffff;",
            "=f,f,r",
            loc=loc,
            ip=ip,
        )
    )


@dsl_user_op
def shfl_xor_i32(v, mask, *, loc=None, ip=None):
    """Butterfly shuffle of Int32 across all 32 lanes."""
    return Int32(
        _asm(
            T.i32(),
            [_i32(v, loc, ip), _i32(mask, loc, ip)],
            "shfl.sync.bfly.b32 $0, $1, $2, 0x1f, 0xffffffff;",
            "=r,r,r",
            loc=loc,
            ip=ip,
        )
    )


@dsl_user_op
def shfl_idx_i32(v, src_lane, *, loc=None, ip=None):
    """Indexed shuffle of Int32 across all 32 lanes."""
    return Int32(
        _asm(
            T.i32(),
            [_i32(v, loc, ip), _i32(src_lane, loc, ip)],
            "shfl.sync.idx.b32 $0, $1, $2, 0x1f, 0xffffffff;",
            "=r,r,r",
            loc=loc,
            ip=ip,
        )
    )


@dsl_user_op
def popc_i32(value, *, loc=None, ip=None):
    """32-bit population count."""
    return Int32(_asm(T.i32(), [_i32(value, loc, ip)], "popc.b32 $0, $1;", "=r,r", loc=loc, ip=ip))


@dsl_user_op
def warp_inclusive_sum(value, *, loc=None, ip=None):
    """Inclusive prefix sum of Int32 across all 32 lanes of a warp."""
    body = "".join(
        f"shfl.sync.up.b32 t|p, x, {off}, 0, 0xffffffff;\n@p add.s32 x, x, t;\n"
        for off in (1, 2, 4, 8, 16)
    )
    return Int32(
        _asm(
            T.i32(),
            [_i32(value, loc, ip)],
            "{\n.reg .b32 x, t;\n.reg .pred p;\nmov.b32 x, $1;\n" + body + "mov.b32 $0, x;\n}",
            "=r,r",
            loc=loc,
            ip=ip,
        )
    )


@dsl_user_op
def warp_scan_ballot(value, bits: int, *, loc=None, ip=None):
    """Return ``(exclusive_prefix, warp_total)`` of ``value`` in ``[0, 2^bits)`` using ballots."""
    body = "".join(
        f"and.b32 t, x, {1 << b};\nsetp.ne.u32 p, t, 0;\nvote.sync.ballot.b32 m, p, 0xffffffff;\n"
        f"and.b32 t, m, lt;\npopc.b32 t, t;\nshl.b32 t, t, {b};\nadd.u32 ex, ex, t;\n"
        f"popc.b32 t, m;\nshl.b32 t, t, {b};\nadd.u32 tot, tot, t;\n"
        for b in range(bits)
    )
    res = _asm(
        llvm.StructType.get_literal([T.i32()] * 2),
        [_i32(value, loc, ip)],
        "{\n.reg .b32 x, t, m, lt, ex, tot;\n.reg .pred p;\nmov.b32 x, $2;\nmov.u32 lt, %lanemask_lt;\n"
        "mov.b32 ex, 0;\nmov.b32 tot, 0;\n" + body + "mov.b32 $0, ex;\nmov.b32 $1, tot;\n}",
        "=r,=r,r",
        loc=loc,
        ip=ip,
    )
    return _unpack(res, T.i32(), Int32, 2, loc=loc, ip=ip)


# ---------------------------------------------------------------------------
# Activation, MXFP8 requantization & BF16 conversions
# ---------------------------------------------------------------------------


@dsl_user_op
def rcp_approx(x, *, loc=None, ip=None):
    """``rcp.approx.ftz.f32``."""
    return Float32(
        _asm(T.f32(), [_f32(x, loc, ip)], "rcp.approx.ftz.f32 $0, $1;", "=f,f", loc=loc, ip=ip)
    )


@dsl_user_op
def tanh_approx(x, *, loc=None, ip=None):
    """``tanh.approx.f32``."""
    return Float32(
        _asm(T.f32(), [_f32(x, loc, ip)], "tanh.approx.f32 $0, $1;", "=f,f", loc=loc, ip=ip)
    )


@dsl_user_op
def clamped_relu2_bf16_f32(x, inv_clamp, clamp, *, loc=None, ip=None):
    """Compute ML5 ungated ``clamped_relu2`` matching ``mxfp4_clamped_relu2.clamped_relu2``:

    ``clamped = bf16(clamp * tanh(relu(x) / clamp))``
    ``out = f32(bf16(f32(clamped) * f32(clamped)))``

    For ``x <= 0.0``, since ``clamp > 0`` and ``tanh(z) <= 0`` for ``z <= 0``,
    ``relu(clamp * tanh(x / clamp)) == 0.0``. Using ``max.f32 pos, x, 0.0``
    evaluates ``tanh.approx.f32(0) = 0`` with zero branch divergence, and rounds
    through BF16 at both the clamped value and the squared activation to match
    ``_run_flashinfer_group_gemm`` (BF16 ``clamped_relu2`` fed into ``mxfp8_quantize``)
    to 0 ULP BF16.
    """
    return Float32(
        _asm(
            T.f32(),
            [_f32(x, loc, ip), _f32(inv_clamp, loc, ip), _f32(clamp, loc, ip)],
            "{\n"
            ".reg .f32 pos, arg, th, y, yb_f32, sq;\n"
            ".reg .b16 b1, b2;\n"
            "max.f32 pos, $1, 0f00000000;\n"
            "mul.rn.f32 arg, pos, $2;\n"
            "tanh.approx.f32 th, arg;\n"
            "mul.rn.f32 y, th, $3;\n"
            "cvt.rn.bf16.f32 b1, y;\n"
            "cvt.f32.bf16 yb_f32, b1;\n"
            "mul.rn.f32 sq, yb_f32, yb_f32;\n"
            "cvt.rn.bf16.f32 b2, sq;\n"
            "cvt.f32.bf16 $0, b2;\n"
            "}",
            "=f,f,f,f",
            loc=loc,
            ip=ip,
        )
    )


@dsl_user_op
def mxfp8_scale(amax, rcp448, *, loc=None, ip=None):
    """Return ``(ue8m0_byte, inv_scale_f32)`` matching FlashInfer ``mxfp8_quantize``.

    Scale = ``amax * rcp.approx.ftz(448)`` rounded upward to power of two (UE8M0).
    For all-zero blocks (``amax == 0``), returns ``(eb=0, inv_scale=0.0)`` so the
    quantized bytes are zero and the block product is exact zero.
    """
    res = _asm(
        llvm.StructType.get_literal([T.i32(), T.f32()]),
        [_f32(amax, loc, ip), _f32(rcp448, loc, ip)],
        "{\n"
        ".reg .f32 sf;\n.reg .b16 e;\n.reg .b32 eb, sb;\n.reg .pred pz, pe0, pe254;\n"
        "mul.rn.f32 sf, $2, $3;\n"
        "cvt.rp.satfinite.ue8m0x2.f32 e, sf, sf;\n"
        "cvt.u32.u16 eb, e;\n"
        "and.b32 eb, eb, 255;\n"
        "setp.eq.f32 pz, $2, 0f00000000;\n"
        "setp.eq.u32 pe0, eb, 0;\n"
        "setp.eq.u32 pe254, eb, 254;\n"
        "sub.u32 sb, 254, eb;\n"
        "shl.b32 sb, sb, 23;\n"
        "selp.b32 sb, 0x00400000, sb, pe254;\n"
        "selp.b32 sb, 0x3F800000, sb, pe0;\n"
        "selp.b32 sb, 0, sb, pz;\n"
        "mov.b32 $0, eb;\n"
        "mov.b32 $1, sb;\n"
        "}",
        "=r,=f,f,f",
        loc=loc,
        ip=ip,
    )
    return (
        Int32(llvm.extractvalue(T.i32(), res, [0], loc=loc, ip=ip)),
        Float32(llvm.extractvalue(T.f32(), res, [1], loc=loc, ip=ip)),
    )


@dsl_user_op
def e4m3x4(a, b, c, d, *, loc=None, ip=None):
    """Pack four FP32 values into four saturating E4M3FN bytes (``a`` in byte 0)."""
    return Int32(
        _asm(
            T.i32(),
            [_f32(a, loc, ip), _f32(b, loc, ip), _f32(c, loc, ip), _f32(d, loc, ip)],
            "{\n.reg .b16 lo, hi;\n"
            "cvt.rn.satfinite.e4m3x2.f32 lo, $2, $1;\n"
            "cvt.rn.satfinite.e4m3x2.f32 hi, $4, $3;\n"
            "mov.b32 $0, {lo, hi};\n}",
            "=r,f,f,f,f",
            loc=loc,
            ip=ip,
        )
    )


@dsl_user_op
def bf16x2(a, b, *, loc=None, ip=None):
    """Pack two FP32 values into BF16x2 (round to nearest even, ``a`` in low half)."""
    return Int32(
        _asm(
            T.i32(),
            [_f32(a, loc, ip), _f32(b, loc, ip)],
            "cvt.rn.bf16x2.f32 $0, $2, $1;",
            "=r,f,f",
            loc=loc,
            ip=ip,
        )
    )


@dsl_user_op
def lo_bf16_to_f32(v, *, loc=None, ip=None):
    """Unpack the low BF16 of a packed 32-bit word into FP32."""
    return Float32(_asm(T.f32(), [_i32(v, loc, ip)], "shl.b32 $0, $1, 16;", "=f,r", loc=loc, ip=ip))


@dsl_user_op
def hi_bf16_to_f32(v, *, loc=None, ip=None):
    """Unpack the high BF16 of a packed 32-bit word into FP32."""
    return Float32(
        _asm(T.f32(), [_i32(v, loc, ip)], "and.b32 $0, $1, 0xFFFF0000;", "=f,r", loc=loc, ip=ip)
    )


@dsl_user_op
def bits_to_f32(v, *, loc=None, ip=None):
    """Reinterpret 32-bit integer register as Float32."""
    return Float32(_asm(T.f32(), [_i32(v, loc, ip)], "mov.b32 $0, $1;", "=f,r", loc=loc, ip=ip))


# ---------------------------------------------------------------------------
# Global & shared memory loads, stores and reductions
# ---------------------------------------------------------------------------


@dsl_user_op
def ldg_v4_nc(addr, *, loc=None, ip=None):
    """``ld.global.nc.v4.b32``."""
    res = _asm(
        llvm.StructType.get_literal([T.i32()] * 4),
        [_i64(addr, loc, ip)],
        "ld.global.nc.v4.b32 {$0, $1, $2, $3}, [$4];",
        "=r,=r,=r,=r,l",
        loc=loc,
        ip=ip,
    )
    return _unpack(res, T.i32(), Int32, 4, loc=loc, ip=ip)


@dsl_user_op
def ldg_v4_nc_if(addr, pred, *, loc=None, ip=None):
    """``ld.global.nc.v4.b32`` if ``pred != 0`` else four zeros."""
    res = _asm(
        llvm.StructType.get_literal([T.i32()] * 4),
        [_i64(addr, loc, ip), _i32(pred, loc, ip)],
        "{\n.reg .pred q;\nsetp.ne.s32 q, $5, 0;\nmov.b32 $0, 0;\nmov.b32 $1, 0;\nmov.b32 $2, 0;\n"
        "mov.b32 $3, 0;\n@q ld.global.nc.v4.b32 {$0, $1, $2, $3}, [$4];\n}",
        "=&r,=&r,=&r,=&r,l,r",
        loc=loc,
        ip=ip,
    )
    return _unpack(res, T.i32(), Int32, 4, loc=loc, ip=ip)


@dsl_user_op
def ldg_v4_or_neg(n_left, addr, *, loc=None, ip=None):
    """``ld.global.v4.b32 [addr]`` if ``n_left > 0`` else four -1."""
    res = _asm(
        llvm.StructType.get_literal([T.i32()] * 4),
        [_i32(n_left, loc, ip), _i64(addr, loc, ip)],
        "{\n.reg .pred p;\nsetp.gt.s32 p, $4, 0;\n"
        "mov.b32 $0, -1;\nmov.b32 $1, -1;\nmov.b32 $2, -1;\nmov.b32 $3, -1;\n"
        "@p ld.global.v4.b32 {$0, $1, $2, $3}, [$5];\n}",
        "=&r,=&r,=&r,=&r,r,l",
        loc=loc,
        ip=ip,
    )
    return _unpack(res, T.i32(), Int32, 4, loc=loc, ip=ip)


@dsl_user_op
def stg_u8(addr, v, *, loc=None, ip=None):
    _asm(
        None,
        [_i64(addr, loc, ip), _i32(v, loc, ip)],
        "st.global.u8 [$0], $1;",
        "l,r",
        loc=loc,
        ip=ip,
    )


@dsl_user_op
def stg_b32(addr, v, *, loc=None, ip=None):
    _asm(
        None,
        [_i64(addr, loc, ip), _i32(v, loc, ip)],
        "st.global.b32 [$0], $1;",
        "l,r",
        loc=loc,
        ip=ip,
    )


@dsl_user_op
def stg_b32_if(valid, addr, value, *, loc=None, ip=None):
    _asm(
        None,
        [_i32(valid, loc, ip), _i64(addr, loc, ip), _i32(value, loc, ip)],
        "{\n.reg .pred p;\nsetp.ne.u32 p, $0, 0;\n@p st.global.b32 [$1], $2;\n}",
        "r,l,r",
        loc=loc,
        ip=ip,
    )


@dsl_user_op
def stg_v4(addr, a, b, c, d, *, loc=None, ip=None):
    _asm(
        None,
        [
            _i64(addr, loc, ip),
            _i32(a, loc, ip),
            _i32(b, loc, ip),
            _i32(c, loc, ip),
            _i32(d, loc, ip),
        ],
        "st.global.v4.b32 [$0], {$1, $2, $3, $4};",
        "l,r,r,r,r",
        loc=loc,
        ip=ip,
    )


@dsl_user_op
def stg_v4_if(valid, addr, v0, v1, v2, v3, *, loc=None, ip=None):
    _asm(
        None,
        [_i32(valid, loc, ip), _i64(addr, loc, ip)] + [_i32(v, loc, ip) for v in (v0, v1, v2, v3)],
        "{\n.reg .pred p;\nsetp.ne.u32 p, $0, 0;\n@p st.global.v4.b32 [$1], {$2, $3, $4, $5};\n}",
        "r,l,r,r,r,r",
        loc=loc,
        ip=ip,
    )


@dsl_user_op
def stg_relaxed_f32(addr, v, *, loc=None, ip=None):
    _asm(
        None,
        [_i64(addr, loc, ip), _f32(v, loc, ip)],
        "st.relaxed.gpu.global.f32 [$0], $1;",
        "l,f",
        loc=loc,
        ip=ip,
    )


@dsl_user_op
def ldg_relaxed_f32(addr, *, loc=None, ip=None):
    return Float32(
        _asm(
            T.f32(),
            [_i64(addr, loc, ip)],
            "ld.relaxed.gpu.global.f32 $0, [$1];",
            "=f,l",
            loc=loc,
            ip=ip,
        )
    )


@dsl_user_op
def st_release_gpu_u32(addr, val, *, loc=None, ip=None):
    _asm(
        None,
        [_i64(addr, loc, ip), _i32(val, loc, ip)],
        "st.release.gpu.global.u32 [$0], $1;",
        "l,r",
        loc=loc,
        ip=ip,
    )


@dsl_user_op
def wait_flag_eq_and_zero_u32(addr, expected, *, loc=None, ip=None):
    """Spin on ``ld.acquire.gpu.global.u32`` until ``*addr == expected``, then reset ``*addr = 0``."""
    label = next_label("ML5_W4A8_SK_WAIT")
    _asm(
        None,
        [_i64(addr, loc, ip), _i32(expected, loc, ip)],
        "{\n\t.reg .u32 v;\n\t.reg .pred p;\n\t"
        f"{label}:\n\t"
        "ld.acquire.gpu.global.u32 v, [$0];\n\t"
        "setp.ne.u32 p, v, $1;\n\t"
        f"@p bra {label};\n\t"
        "mov.u32 v, 0;\n\t"
        "st.relaxed.gpu.global.u32 [$0], v;\n\t}",
        "l,r",
        loc=loc,
        ip=ip,
    )


@dsl_user_op
def lds_b32(addr, *, loc=None, ip=None):
    return Int32(
        _asm(T.i32(), [_i32(addr, loc, ip)], "ld.shared.b32 $0, [$1];", "=r,r", loc=loc, ip=ip)
    )


@dsl_user_op
def lds_b32_or_zero(valid, addr, *, loc=None, ip=None):
    return Int32(
        _asm(
            T.i32(),
            [_i32(valid, loc, ip), _i32(addr, loc, ip)],
            "{\n.reg .pred p;\nsetp.ne.u32 p, $1, 0;\nmov.b32 $0, 0;\n@p ld.shared.b32 $0, [$2];\n}",
            "=&r,r,r",
            loc=loc,
            ip=ip,
        )
    )


@dsl_user_op
def lds_v2_b32_if(valid, addr, *, loc=None, ip=None):
    res = _asm(
        llvm.StructType.get_literal([T.i32()] * 2),
        [_i32(valid, loc, ip), _i32(addr, loc, ip)],
        "{\n.reg .pred p;\nsetp.ne.u32 p, $2, 0;\nmov.b32 $0, 0;\nmov.b32 $1, 0;\n"
        "@p ld.shared.v2.b32 {$0, $1}, [$3];\n}",
        "=&r,=&r,r,r",
        loc=loc,
        ip=ip,
    )
    return _unpack(res, T.i32(), Int32, 2, loc=loc, ip=ip)


@dsl_user_op
def lds_v4_b32(addr, *, loc=None, ip=None):
    res = _asm(
        llvm.StructType.get_literal([T.i32()] * 4),
        [_i32(addr, loc, ip)],
        "ld.shared.v4.b32 {$0, $1, $2, $3}, [$4];",
        "=r,=r,=r,=r,r",
        loc=loc,
        ip=ip,
    )
    return _unpack(res, T.i32(), Int32, 4, loc=loc, ip=ip)


@dsl_user_op
def lds_v4_b32_if(valid, addr, *, loc=None, ip=None):
    res = _asm(
        llvm.StructType.get_literal([T.i32()] * 4),
        [_i32(valid, loc, ip), _i32(addr, loc, ip)],
        "{\n.reg .pred p;\nsetp.ne.u32 p, $4, 0;\n"
        "mov.b32 $0, 0;\nmov.b32 $1, 0;\nmov.b32 $2, 0;\nmov.b32 $3, 0;\n"
        "@p ld.shared.v4.b32 {$0, $1, $2, $3}, [$5];\n}",
        "=&r,=&r,=&r,=&r,r,r",
        loc=loc,
        ip=ip,
    )
    return _unpack(res, T.i32(), Int32, 4, loc=loc, ip=ip)


@dsl_user_op
def sts_b32(addr, value, *, loc=None, ip=None):
    _asm(
        None,
        [_i32(addr, loc, ip), _i32(value, loc, ip)],
        "st.shared.b32 [$0], $1;",
        "r,r",
        loc=loc,
        ip=ip,
    )


@dsl_user_op
def sts_b32_if(valid, addr, value, *, loc=None, ip=None):
    _asm(
        None,
        [_i32(valid, loc, ip), _i32(addr, loc, ip), _i32(value, loc, ip)],
        "{\n.reg .pred p;\nsetp.ne.u32 p, $0, 0;\n@p st.shared.b32 [$1], $2;\n}",
        "r,r,r",
        loc=loc,
        ip=ip,
    )


@dsl_user_op
def sts_v2_b32_if(valid, addr, v0, v1, *, loc=None, ip=None):
    _asm(
        None,
        [_i32(valid, loc, ip), _i32(addr, loc, ip), _i32(v0, loc, ip), _i32(v1, loc, ip)],
        "{\n.reg .pred p;\nsetp.ne.u32 p, $0, 0;\n@p st.shared.v2.b32 [$1], {$2, $3};\n}",
        "r,r,r,r",
        loc=loc,
        ip=ip,
    )


@dsl_user_op
def sts_v4_b32_if(valid, addr, v0, v1, v2, v3, *, loc=None, ip=None):
    _asm(
        None,
        [_i32(valid, loc, ip), _i32(addr, loc, ip)] + [_i32(v, loc, ip) for v in (v0, v1, v2, v3)],
        "{\n.reg .pred p;\nsetp.ne.u32 p, $0, 0;\n@p st.shared.v4.b32 [$1], {$2, $3, $4, $5};\n}",
        "r,r,r,r,r,r",
        loc=loc,
        ip=ip,
    )


@dsl_user_op
def sts_zero16(addr, *, loc=None, ip=None):
    _asm(
        None,
        [_i32(addr, loc, ip)],
        "{\n.reg .b32 z;\nmov.b32 z, 0;\nst.shared.v4.b32 [$0], {z, z, z, z};\n}",
        "r",
        loc=loc,
        ip=ip,
    )


@dsl_user_op
def sts_neg16(addr, *, loc=None, ip=None):
    _asm(
        None,
        [_i32(addr, loc, ip)],
        "{\n.reg .b32 z;\nmov.b32 z, -1;\nst.shared.v4.b32 [$0], {z, z, z, z};\n}",
        "r",
        loc=loc,
        ip=ip,
    )


@dsl_user_op
def red_shared_or(addr, value, *, loc=None, ip=None):
    _asm(
        None,
        [_i32(addr, loc, ip), _i32(value, loc, ip)],
        "red.shared.or.b32 [$0], $1;",
        "r,r",
        loc=loc,
        ip=ip,
    )


# ---------------------------------------------------------------------------
# Barriers, cluster DSMEM, mbarrier & Programmatic Dependent Launch (PDL)
# ---------------------------------------------------------------------------


@dsl_user_op
def bar_sync(bar_id, nthreads, *, loc=None, ip=None):
    _asm(
        None,
        [_i32(bar_id, loc, ip), _i32(nthreads, loc, ip)],
        "bar.sync $0, $1;",
        "r,r",
        loc=loc,
        ip=ip,
    )


@dsl_user_op
def bar_sync_named(barrier_id, num_threads: int, *, loc=None, ip=None):
    _asm(
        None,
        [_i32(barrier_id, loc, ip)],
        f"bar.sync $0, {num_threads};",
        "r",
        loc=loc,
        ip=ip,
    )


@dsl_user_op
def cluster_arrive_relaxed(*, loc=None, ip=None):
    _asm(None, [], "barrier.cluster.arrive.relaxed.aligned;", "", loc=loc, ip=ip)


@dsl_user_op
def cluster_wait_acquire(*, loc=None, ip=None):
    _asm(None, [], "barrier.cluster.wait.acquire.aligned;", "", loc=loc, ip=ip)


@dsl_user_op
def mbar_init_expect(mbar, count, tx_bytes, *, loc=None, ip=None):
    """Init a CTA mbarrier, publish to cluster, and arrive expecting ``tx_bytes``."""
    _asm(
        None,
        [_i32(mbar, loc, ip), _i32(count, loc, ip), _i32(tx_bytes, loc, ip)],
        "mbarrier.init.shared::cta.b64 [$0], $1;\n"
        "fence.mbarrier_init.release.cluster;\n"
        "mbarrier.arrive.expect_tx.release.cta.shared::cta.b64 _, [$0], $2;",
        "r,r,r",
        loc=loc,
        ip=ip,
    )


@dsl_user_op
def mbarrier_test_wait_acquire_cluster(mbar, parity, *, loc=None, ip=None):
    return Int32(
        _asm(
            T.i32(),
            [_i32(mbar, loc, ip), _i32(parity, loc, ip)],
            "{\n.reg .pred p;\nmbarrier.test_wait.parity.acquire.cluster.shared::cta.b64 p, [$1], $2;\n"
            "selp.u32 $0, 1, 0, p;\n}",
            "=r,r,r",
            loc=loc,
            ip=ip,
        )
    )


@dsl_user_op
def st_async_b32(addr, rank, value, mbar, *, loc=None, ip=None):
    """``st.async`` of 4 bytes into cluster CTA ``rank``'s shared ``addr``, completing on ``mbar``."""
    _asm(
        None,
        [
            _i32(addr, loc, ip),
            _i32(rank, loc, ip),
            _i32(value, loc, ip),
            _i32(mbar, loc, ip),
        ],
        "{\n.reg .b32 ra, rb;\nmapa.shared::cluster.u32 ra, $0, $1;\nmapa.shared::cluster.u32 rb, $3, $1;\n"
        "st.async.shared::cluster.mbarrier::complete_tx::bytes.b32 [ra], $2, [rb];\n}",
        "r,r,r,r",
        loc=loc,
        ip=ip,
    )


@dsl_user_op
def mbarrier_test_wait_cta(mbar_ptr, phase, *, loc=None, ip=None):
    """Spin on ``mbarrier.test_wait`` (CTA acquire) until ``mbar_ptr`` completes ``phase``."""
    label = next_label("ML5_W4A8_CTA_WAIT")
    _asm(
        None,
        [_i32(mbar_ptr.toint(loc=loc, ip=ip), loc, ip), _i32(phase, loc, ip)],
        "{\n\t.reg .pred p;\n\t"
        f"{label}:\n\t"
        "mbarrier.test_wait.parity.acquire.cta.shared::cta.b64 p, [$0], $1;\n\t"
        f"@!p bra {label};\n\t}}",
        "r,r",
        loc=loc,
        ip=ip,
    )


@dsl_user_op
def griddepcontrol_wait(*, loc=None, ip=None):
    _asm(None, [], "griddepcontrol.wait;", "", loc=loc, ip=ip)


@dsl_user_op
def griddepcontrol_launch_dependents(*, loc=None, ip=None):
    _asm(None, [], "griddepcontrol.launch_dependents;", "", loc=loc, ip=ip)


def lds_words_if(valid, addr, n: int) -> list:
    """Load ``n`` (1, 2 or multiple of 4) consecutive shared words at ``addr`` if ``valid != 0``."""
    if n == 1:
        return [lds_b32_or_zero(valid, addr)]
    if n == 2:
        return list(lds_v2_b32_if(valid, addr))
    out = []
    for q in range(n // 4):
        out += list(lds_v4_b32_if(valid, addr + q * 16))
    return out


def sts_words_if(valid, addr, values: list) -> None:
    """Store ``values`` (1, 2 or multiple of 4 words) at ``addr`` if ``valid != 0``."""
    n = len(values)
    if n == 1:
        sts_b32_if(valid, addr, values[0])
    elif n == 2:
        sts_v2_b32_if(valid, addr, values[0], values[1])
    else:
        for q in range(n // 4):
            sts_v4_b32_if(valid, addr + q * 16, *values[4 * q : 4 * q + 4])


def select_min(a, b):
    """Predicated min for CuTe DSL ``Int32`` values."""
    return cutlass.select_(a < b, a, b)


__all__ = [
    "EVICT_FIRST",
    "EVICT_NORMAL",
    "bar_sync",
    "bar_sync_named",
    "bf16x2",
    "bits_to_f32",
    "clamped_relu2_bf16_f32",
    "cluster_arrive_relaxed",
    "cluster_wait_acquire",
    "cp_async_4",
    "cp_async_4_ca_l2",
    "cp_async_16",
    "cp_async_16_ca_l2",
    "e4m3x4",
    "griddepcontrol_launch_dependents",
    "griddepcontrol_wait",
    "hi_bf16_to_f32",
    "ldg_relaxed_f32",
    "ldg_v4_nc",
    "ldg_v4_nc_if",
    "ldg_v4_or_neg",
    "lds_b32",
    "lds_b32_or_zero",
    "lds_v2_b32_if",
    "lds_v4_b32",
    "lds_v4_b32_if",
    "lds_words_if",
    "lo_bf16_to_f32",
    "mbar_init_expect",
    "mbarrier_test_wait_acquire_cluster",
    "mbarrier_test_wait_cta",
    "mxfp8_scale",
    "popc_i32",
    "rcp_approx",
    "red_shared_or",
    "select_min",
    "shfl_idx_i32",
    "shfl_xor_f32",
    "shfl_xor_i32",
    "st_async_b32",
    "st_release_gpu_u32",
    "stg_b32",
    "stg_b32_if",
    "stg_relaxed_f32",
    "stg_u8",
    "stg_v4",
    "stg_v4_if",
    "sts_b32",
    "sts_b32_if",
    "sts_neg16",
    "sts_v2_b32_if",
    "sts_v4_b32_if",
    "sts_words_if",
    "sts_zero16",
    "tanh_approx",
    "wait_flag_eq_and_zero_u32",
    "warp_inclusive_sum",
    "warp_scan_ballot",
]
