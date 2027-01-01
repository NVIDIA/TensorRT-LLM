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
"""Inline-PTX helpers of the GLM-5.2 three-kernel MoE tail."""

from cutlass._mlir.dialects import llvm
from cutlass.cutlass_dsl import Float32, Int32, Int64, T, dsl_user_op


def _asm(res, ops, s, c, loc, ip):
    return llvm.inline_asm(res, ops, s, c, has_side_effects=True, asm_dialect=0, loc=loc, ip=ip)


def _i64(v, loc, ip):
    return Int64(v).ir_value(loc=loc, ip=ip)


def _i32(v, loc, ip):
    return Int32(v).ir_value(loc=loc, ip=ip)


def _f32(v, loc, ip):
    return Float32(v).ir_value(loc=loc, ip=ip)


def _multi(n, ty, ops, body, constraints, loc, ip):
    """Inline PTX with ``n`` results of MLIR type ``ty``; returns the raw result values."""
    res = llvm.inline_asm(
        llvm.StructType.get_literal([ty] * n),
        ops,
        body,
        constraints,
        has_side_effects=True,
        asm_dialect=0,
        loc=loc,
        ip=ip,
    )
    return [llvm.extractvalue(ty, res, [i], loc=loc, ip=ip) for i in range(n)]


# ------------------------------------------------------------------------------------------- global memory
@dsl_user_op
def ld_u32(addr: Int64, *, loc=None, ip=None) -> Int32:
    """A load that an SM's L1 may serve: only for data no kernel writes while this one runs."""
    return Int32(_asm(T.i32(), [_i64(addr, loc, ip)], "ld.global.b32 $0, [$1];", "=r,l", loc, ip))


@dsl_user_op
def ld_sys_u32(addr: Int64, *, loc=None, ip=None) -> Int32:
    """A load served by L2, which sees the stores of other CTAs, kernels and ranks."""
    return Int32(
        _asm(T.i32(), [_i64(addr, loc, ip)], "ld.relaxed.sys.global.b32 $0, [$1];", "=r,l", loc, ip)
    )


@dsl_user_op
def ld_sys_u64(addr: Int64, *, loc=None, ip=None) -> Int64:
    return Int64(
        _asm(T.i64(), [_i64(addr, loc, ip)], "ld.relaxed.sys.global.b64 $0, [$1];", "=l,l", loc, ip)
    )


@dsl_user_op
def ld_gpu_u64(addr: Int64, *, loc=None, ip=None) -> Int64:
    """A load served by L2, for a word that other CTAs of this GPU store while this kernel runs."""
    return Int64(
        _asm(T.i64(), [_i64(addr, loc, ip)], "ld.relaxed.gpu.global.b64 $0, [$1];", "=l,l", loc, ip)
    )


@dsl_user_op
def ld_acquire_u32(addr: Int64, *, loc=None, ip=None) -> Int32:
    """A word another CTA or kernel of this GPU stores behind its data: what this thread loads after it sees the
    word's new value includes that data."""
    return Int32(
        _asm(T.i32(), [_i64(addr, loc, ip)], "ld.acquire.gpu.global.b32 $0, [$1];", "=r,l", loc, ip)
    )


@dsl_user_op
def ld_sys_v4u64(addr: Int64, *, loc=None, ip=None):
    """32 bytes (aligned) as four 64-bit words, by one load served by L2."""
    vals = _multi(
        4,
        T.i64(),
        [_i64(addr, loc, ip)],
        "ld.relaxed.sys.global.v4.b64 {$0, $1, $2, $3}, [$4];",
        "=l,=l,=l,=l,l",
        loc,
        ip,
    )
    return [Int64(v) for v in vals]


@dsl_user_op
def st_u32(addr: Int64, v: Int32, *, loc=None, ip=None) -> None:
    _asm(None, [_i64(addr, loc, ip), _i32(v, loc, ip)], "st.global.b32 [$0], $1;", "l,r", loc, ip)


@dsl_user_op
def st_u64(addr: Int64, v: Int64, *, loc=None, ip=None) -> None:
    _asm(None, [_i64(addr, loc, ip), _i64(v, loc, ip)], "st.global.b64 [$0], $1;", "l,l", loc, ip)


@dsl_user_op
def st_v2u64(addr: Int64, a: Int64, b: Int64, *, loc=None, ip=None) -> None:
    """16 aligned bytes of global memory in one store."""
    _asm(
        None,
        [_i64(addr, loc, ip), _i64(a, loc, ip), _i64(b, loc, ip)],
        "st.global.v2.b64 [$0], {$1, $2};",
        "l,l,l",
        loc,
        ip,
    )


@dsl_user_op
def multimem_st_v2u64(addr: Int64, a: Int64, b: Int64, *, loc=None, ip=None) -> None:
    """16 aligned bytes to a multicast mapping in one system-scope store."""
    _asm(
        None,
        [_i64(addr, loc, ip), _i64(a, loc, ip), _i64(b, loc, ip)],
        "{\n"
        " .reg .b32 w0, w1, w2, w3;\n"
        " mov.b64 {w0, w1}, $1;\n"
        " mov.b64 {w2, w3}, $2;\n"
        " multimem.st.relaxed.sys.global.v4.f32 [$0], {w0, w1, w2, w3};\n"
        "}",
        "l,l,l",
        loc,
        ip,
    )


@dsl_user_op
def st_v4u64(addr: Int64, v: Int64, *, loc=None, ip=None) -> None:
    """The same 64-bit word four times: 32 aligned bytes of global memory in one store."""
    _asm(
        None,
        [_i64(addr, loc, ip), _i64(v, loc, ip)],
        "st.global.v4.b64 [$0], {$1, $1, $1, $1};",
        "l,l",
        loc,
        ip,
    )


# ------------------------------------------------------------------------------------------- shared memory
@dsl_user_op
def st_shared_u32(addr: Int32, v: Int32, *, loc=None, ip=None) -> None:
    _asm(None, [_i32(addr, loc, ip), _i32(v, loc, ip)], "st.shared.b32 [$0], $1;", "r,r", loc, ip)


@dsl_user_op
def st_shared_u64(addr: Int32, v: Int64, *, loc=None, ip=None) -> None:
    _asm(None, [_i32(addr, loc, ip), _i64(v, loc, ip)], "st.shared.b64 [$0], $1;", "r,l", loc, ip)


@dsl_user_op
def st_shared_v2u64(addr: Int32, a: Int64, b: Int64, *, loc=None, ip=None) -> None:
    """16 bytes to this CTA's shared memory at a raw shared address."""
    _asm(
        None,
        [_i32(addr, loc, ip), _i64(a, loc, ip), _i64(b, loc, ip)],
        "st.shared.v2.b64 [$0], {$1, $2};",
        "r,l,l",
        loc,
        ip,
    )


@dsl_user_op
def ld_shared_volatile_u32(addr: Int32, *, loc=None, ip=None) -> Int32:
    """A word of this CTA's shared memory that other warps stored: loaded each time it is asked for."""
    return Int32(
        _asm(T.i32(), [_i32(addr, loc, ip)], "ld.volatile.shared.b32 $0, [$1];", "=r,r", loc, ip)
    )


@dsl_user_op
def ld_shared_volatile_v2u64(addr: Int32, *, loc=None, ip=None):
    """16 aligned bytes of this CTA's shared memory that other warps stored, as two 64-bit words."""
    vals = _multi(
        2,
        T.i64(),
        [_i32(addr, loc, ip)],
        "ld.volatile.shared.v2.b64 {$0, $1}, [$2];",
        "=l,=l,r",
        loc,
        ip,
    )
    return [Int64(v) for v in vals]


# ------------------------------------------------------------------------------------------- values
@dsl_user_op
def bf16_bits(v: Float32, *, loc=None, ip=None) -> Int32:
    """``v`` rounded to nearest even BF16, as its 16 bits."""
    return Int32(
        _asm(
            T.i32(),
            [_f32(v, loc, ip)],
            "{\n .reg .b16 h;\n cvt.rn.bf16.f32 h, $1;\n cvt.u32.u16 $0, h;\n}",
            "=r,f",
            loc,
            ip,
        )
    )


@dsl_user_op
def bf16x2_bits(lo: Float32, hi: Float32, *, loc=None, ip=None) -> Int32:
    """``lo`` and ``hi`` rounded to nearest even BF16, packed as (hi << 16) | lo."""
    return Int32(
        _asm(
            T.i32(),
            [_f32(lo, loc, ip), _f32(hi, loc, ip)],
            "cvt.rn.bf16x2.f32 $0, $2, $1;",
            "=r,f,f",
            loc,
            ip,
        )
    )


@dsl_user_op
def f32_bits(x: Float32, *, loc=None, ip=None) -> Int32:
    return Int32(_asm(T.i32(), [_f32(x, loc, ip)], "mov.b32 $0, $1;", "=r,f", loc, ip))


@dsl_user_op
def bits_f32(x: Int32, *, loc=None, ip=None) -> Float32:
    return Float32(_asm(T.f32(), [_i32(x, loc, ip)], "mov.b32 $0, $1;", "=f,r", loc, ip))


@dsl_user_op
def add_rn(a: Float32, b: Float32, *, loc=None, ip=None) -> Float32:
    """a + b rounded once, never contracted with a product into an FMA."""
    return Float32(
        _asm(
            T.f32(),
            [_f32(a, loc, ip), _f32(b, loc, ip)],
            "add.rn.f32 $0, $1, $2;",
            "=f,f,f",
            loc,
            ip,
        )
    )


@dsl_user_op
def mul_rn(a: Float32, b: Float32, *, loc=None, ip=None) -> Float32:
    """a * b rounded once, never contracted with an addition into an FMA."""
    return Float32(
        _asm(
            T.f32(),
            [_f32(a, loc, ip), _f32(b, loc, ip)],
            "mul.rn.f32 $0, $1, $2;",
            "=f,f,f",
            loc,
            ip,
        )
    )


@dsl_user_op
def rsqrt(x: Float32, *, loc=None, ip=None) -> Float32:
    """1 / sqrt(x) in one instruction (as rsqrtf: within two FP32 steps)."""
    return Float32(_asm(T.f32(), [_f32(x, loc, ip)], "rsqrt.approx.f32 $0, $1;", "=f,f", loc, ip))


@dsl_user_op
def shfl_xor1(v: Int32, *, loc=None, ip=None) -> Int32:
    """The value of the lane whose index differs in bit 0."""
    return Int32(
        _asm(
            T.i32(),
            [_i32(v, loc, ip)],
            "shfl.sync.bfly.b32 $0, $1, 1, 31, 0xffffffff;",
            "=r,r",
            loc,
            ip,
        )
    )


@dsl_user_op
def globaltimer(*, loc=None, ip=None) -> Int64:
    return Int64(_asm(T.i64(), [], "mov.u64 $0, %globaltimer;", "=l", loc, ip))


# ------------------------------------------------------------------------------------------- tensor cores
@dsl_user_op
def tmem_ld_16x32bx2(taddr: Int32, n: int, second: int, *, loc=None, ip=None):
    """``n`` columns of 16 TMEM lanes as FP32: lanes 0-15 of the warp read their lane from column ``taddr`` on,
    lanes 16-31 the same 16 TMEM lanes from ``second`` columns further."""
    regs = ", ".join(f"${i}" for i in range(n))
    vals = _multi(
        n,
        T.f32(),
        [_i32(taddr, loc, ip)],
        f"tcgen05.ld.sync.aligned.16x32bx2.x{n}.b32 {{{regs}}}, [${n}], {second};",
        ",".join(["=f"] * n + ["r"]),
        loc,
        ip,
    )
    return [Float32(v) for v in vals]


@dsl_user_op
def mma_bf16(
    d_taddr: Int32,
    a_desc: Int64,
    b_desc: Int64,
    idesc: Int32,
    accumulate: Int32,
    *,
    loc=None,
    ip=None,
) -> None:
    """One tcgen05 BF16 MMA (one CTA) with both operands in shared memory, given by their descriptors:
    D = (D if accumulate) + A @ B.T. Issued by the executing thread: one thread of the warp must call it."""
    _asm(
        None,
        [
            _i32(d_taddr, loc, ip),
            _i64(a_desc, loc, ip),
            _i64(b_desc, loc, ip),
            _i32(idesc, loc, ip),
            _i32(accumulate, loc, ip),
        ],
        "{\n .reg .pred p;\n .reg .b32 z;\n mov.b32 z, 0;\n setp.ne.b32 p, $4, 0;\n"
        " tcgen05.mma.cta_group::1.kind::f16.collector::a::discard [$0], $1, $2, $3, {z, z, z, z}, p;\n}",
        "r,l,l,r,r",
        loc,
        ip,
    )


@dsl_user_op
def prefetch_l2(addr: Int64, *, loc=None, ip=None) -> None:
    """The line of ``addr`` starts its way from memory into the L2."""
    _asm(None, [_i64(addr, loc, ip)], "prefetch.global.L2 [$0];", "l", loc, ip)


@dsl_user_op
def ld_gpu_u32(addr: Int64, *, loc=None, ip=None) -> Int32:
    """GPU-scope relaxed load of a 32-bit word (data another kernel of this GPU stored)."""
    return Int32(
        _asm(T.i32(), [_i64(addr, loc, ip)], "ld.relaxed.gpu.global.b32 $0, [$1];", "=r,l", loc, ip)
    )
