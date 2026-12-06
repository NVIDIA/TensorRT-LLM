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
"""Inline-PTX pieces of the decode query RoPE (the MLA generation preprocessing's Q half, bit for bit)."""

from cutlass._mlir.dialects import llvm
from cutlass.cutlass_dsl import Float32, Int32, Int64, T, Uint32, dsl_user_op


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


@dsl_user_op
def ld_global_v4_u32(addr: Int64, *, loc=None, ip=None):
    res = _asm(
        llvm.StructType.get_literal([T.i32()] * 4),
        [Int64(addr).ir_value(loc=loc, ip=ip)],
        "ld.global.v4.b32 {$0, $1, $2, $3}, [$4];",
        "=r,=r,=r,=r,l",
        loc=loc,
        ip=ip,
    )
    return [Uint32(llvm.extractvalue(T.i32(), res, [i], loc=loc, ip=ip)) for i in range(4)]


@dsl_user_op
def ld_global_v4_f32(addr: Int64, *, loc=None, ip=None):
    res = _asm(
        llvm.StructType.get_literal([T.f32()] * 4),
        [Int64(addr).ir_value(loc=loc, ip=ip)],
        "ld.global.v4.f32 {$0, $1, $2, $3}, [$4];",
        "=f,=f,=f,=f,l",
        loc=loc,
        ip=ip,
    )
    return [Float32(llvm.extractvalue(T.f32(), res, [i], loc=loc, ip=ip)) for i in range(4)]


@dsl_user_op
def rope_fp8x8(w0: Uint32, w1: Uint32, w2: Uint32, w3: Uint32, cs, *, loc=None, ip=None):
    """Four interleaved RoPE pairs of one 16-byte q_pe vector (``w*``: 2 BF16 each, the pair's x in the low half) with
    their (cos, sin) (``cs``: 8 floats, c0 s0 c1 s1 ..) into 8 e4m3 bytes (2 words, pair 0 in the low bytes).

    The arithmetic of ``applyMLARopeAndAssignQKVKernelGeneration`` as built (its sm_100 SASS): x' = fma(c, x, -rn(s y)),
    y' = fma(s, x, rn(c y)), both rounded to BF16 (RN), then ``quantCopy`` at unit scale: ``cvt.rn.satfinite.e4m3x2``
    of the BF16 values (x' in the low byte). One asm block, so nothing is contracted or reordered."""
    lines = ["{", ".reg .f32 x, y, t, rx, ry;", ".reg .b32 b, u;", ".reg .b16 h0, h1, h2, h3;"]
    for e in range(4):
        c, s = f"${6 + 2 * e}", f"${7 + 2 * e}"
        lines += [
            f"shl.b32 u, ${2 + e}, 16;",
            "mov.b32 x, u;",
            f"and.b32 u, ${2 + e}, 0xffff0000;",
            "mov.b32 y, u;",
            f"mul.rn.f32 t, {s}, y;",
            "neg.f32 t, t;",
            f"fma.rn.f32 rx, {c}, x, t;",
            f"mul.rn.f32 t, {c}, y;",
            f"fma.rn.f32 ry, {s}, x, t;",
            "cvt.rn.bf16x2.f32 b, ry, rx;",
            "shl.b32 u, b, 16;",
            "mov.b32 rx, u;",
            "and.b32 u, b, 0xffff0000;",
            "mov.b32 ry, u;",
            f"cvt.rn.satfinite.e4m3x2.f32 h{e}, ry, rx;",
        ]
    lines += ["mov.b32 $0, {h0, h1};", "mov.b32 $1, {h2, h3};", "}"]
    res = _asm(
        llvm.StructType.get_literal([T.i32()] * 2),
        [Uint32(v).ir_value(loc=loc, ip=ip) for v in (w0, w1, w2, w3)]
        + [Float32(v).ir_value(loc=loc, ip=ip) for v in cs],
        "\n".join(lines),
        ",".join(["=r", "=r"] + ["r"] * 4 + ["f"] * 8),
        loc=loc,
        ip=ip,
    )
    return [Uint32(llvm.extractvalue(T.i32(), res, [i], loc=loc, ip=ip)) for i in range(2)]


@dsl_user_op
def sts_v2_u32(smem_addr: Int32, a: Uint32, b: Uint32, *, loc=None, ip=None):
    _asm(
        None,
        [
            Int32(smem_addr).ir_value(loc=loc, ip=ip),
            Uint32(a).ir_value(loc=loc, ip=ip),
            Uint32(b).ir_value(loc=loc, ip=ip),
        ],
        "st.shared.v2.b32 [$0], {$1, $2};",
        "r,r,r",
        loc=loc,
        ip=ip,
    )


@dsl_user_op
def st_global_v2_u32(addr: Int64, a: Uint32, b: Uint32, *, loc=None, ip=None):
    _asm(
        None,
        [
            Int64(addr).ir_value(loc=loc, ip=ip),
            Uint32(a).ir_value(loc=loc, ip=ip),
            Uint32(b).ir_value(loc=loc, ip=ip),
        ],
        "st.global.v2.b32 [$0], {$1, $2};",
        "l,r,r",
        loc=loc,
        ip=ip,
    )


@dsl_user_op
def fence_proxy_async_shared(*, loc=None, ip=None):
    _asm(None, [], "fence.proxy.async.shared::cta;", "", loc=loc, ip=ip)


@dsl_user_op
def lds_v4_u32(smem_addr: Int32, *, loc=None, ip=None):
    res = _asm(
        llvm.StructType.get_literal([T.i32()] * 4),
        [Int32(smem_addr).ir_value(loc=loc, ip=ip)],
        "ld.shared.v4.b32 {$0, $1, $2, $3}, [$4];",
        "=r,=r,=r,=r,r",
        loc=loc,
        ip=ip,
    )
    return [Uint32(llvm.extractvalue(T.i32(), res, [i], loc=loc, ip=ip)) for i in range(4)]


@dsl_user_op
def st_global_v4_u32(addr: Int64, a: Uint32, b: Uint32, c: Uint32, d: Uint32, *, loc=None, ip=None):
    _asm(
        None,
        [Int64(addr).ir_value(loc=loc, ip=ip)]
        + [Uint32(v).ir_value(loc=loc, ip=ip) for v in (a, b, c, d)],
        "st.global.v4.b32 [$0], {$1, $2, $3, $4};",
        "l,r,r,r,r",
        loc=loc,
        ip=ip,
    )


@dsl_user_op
def bf16x8_to_e4m3x8(w0: Uint32, w1: Uint32, w2: Uint32, w3: Uint32, *, loc=None, ip=None):
    """8 BF16 (4 words, element 2i in the low half of word i) into 8 e4m3 bytes (2 words, element 0 in the low byte):
    ``quantCopy`` at unit scale (exact widening, then ``cvt.rn.satfinite.e4m3x2.f32``)."""
    lines = ["{", ".reg .f32 x, y;", ".reg .b32 u;", ".reg .b16 h0, h1, h2, h3;"]
    for e in range(4):
        lines += [
            f"shl.b32 u, ${2 + e}, 16;",
            "mov.b32 x, u;",
            f"and.b32 u, ${2 + e}, 0xffff0000;",
            "mov.b32 y, u;",
            f"cvt.rn.satfinite.e4m3x2.f32 h{e}, y, x;",
        ]
    lines += ["mov.b32 $0, {h0, h1};", "mov.b32 $1, {h2, h3};", "}"]
    res = _asm(
        llvm.StructType.get_literal([T.i32()] * 2),
        [Uint32(v).ir_value(loc=loc, ip=ip) for v in (w0, w1, w2, w3)],
        "\n".join(lines),
        ",".join(["=r", "=r"] + ["r"] * 4),
        loc=loc,
        ip=ip,
    )
    return [Uint32(llvm.extractvalue(T.i32(), res, [i], loc=loc, ip=ip)) for i in range(2)]
