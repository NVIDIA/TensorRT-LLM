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
"""SM103 CuTe DSL kernels for Step-5 3-layer stateless MTP draft heads (L92..L94).

All kernels are CUDA-graph safe, operate on ``HIDDEN = 4096``, and register their
class names as profiler prefixes via ``set_name_prefix``:

1. ``Step5MtpEmbedDualNormConcatCute``:
   Single-launch ``concat([zc_rmsnorm(embed[ids], enorm), zc_rmsnorm(h, hnorm)]) -> [M, 8192] bf16``.
2. ``Step5MtpInitResNormCute``:
   Single-launch optional ``res_fp32 = float(h_bf16)`` + zero-centred RMSNorm -> BF16 and/or
   dynamic rowwise FP8 E4M3 ``(out_fp8, out_scale)``.
3. ``Step5MtpAddResNormFp8Cute``:
   Single-launch ``res_fp32 += float(delta_bf16)`` + optional zero-centred RMSNorm / FP8 quant.
4. ``Step5MtpBf16GemvCute``:
   32-lane K-cooperative 512B-coalesced BF16 GEMV for ``M in {1, 2}``.
5. ``Step5MtpRowwiseFp8W8A16GemvCute``:
   32-lane K-cooperative 512B-coalesced W8A16 rowwise-FP8 GEMV for ``M in {1, 2}``
   with zero activation quantization.
"""

from __future__ import annotations

from typing import Optional

import cuda.bindings.driver as cuda_drv
import cutlass
import cutlass.cute as cute
import torch
from cutlass import Float32, Int32, Int64, const_expr
from cutlass._mlir.dialects import llvm
from cutlass.cutlass_dsl import T, dsl_user_op

try:
    from cutlass.memory import SmemAllocator
except ImportError:
    from cutlass.utils import SmemAllocator

HIDDEN = 4096
DEFAULT_EPS = 1e-5

_MTP_KERN_CACHE: dict[tuple, object] = {}


def _asm(res, operands, text, constraints, loc, ip, side: bool = False):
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


def _v(x, loc, ip):
    return x.ir_value(loc=loc, ip=ip)


def _struct(n: int, ty):
    return llvm.StructType.get_literal([ty] * n)


def _unpack(res, n: int, cls, ty, loc, ip):
    return tuple(cls(llvm.extractvalue(ty, res, [i], loc=loc, ip=ip)) for i in range(n))


@dsl_user_op
def _ldg_u32(addr: Int64, *, loc=None, ip=None) -> Int32:
    return Int32(
        _asm(T.i32(), [_v(addr, loc, ip)], "ld.global.u32 $0, [$1];", "=r,l", loc, ip, side=True)
    )


@dsl_user_op
def _ldg_nc_f32(addr: Int64, *, loc=None, ip=None) -> Float32:
    return Float32(
        _asm(T.f32(), [_v(addr, loc, ip)], "ld.global.nc.f32 $0, [$1];", "=f,l", loc, ip, side=True)
    )


@dsl_user_op
def _ldg_v4_u32(addr: Int64, *, loc=None, ip=None):
    res = _asm(
        _struct(4, T.i32()),
        [_v(addr, loc, ip)],
        "ld.global.v4.b32 {$0, $1, $2, $3}, [$4];",
        "=r,=r,=r,=r,l",
        loc,
        ip,
        side=True,
    )
    return _unpack(res, 4, Int32, T.i32(), loc, ip)


@dsl_user_op
def _ldg_cs_v4_u32(addr: Int64, *, loc=None, ip=None):
    res = _asm(
        _struct(4, T.i32()),
        [_v(addr, loc, ip)],
        "ld.global.cs.v4.b32 {$0, $1, $2, $3}, [$4];",
        "=r,=r,=r,=r,l",
        loc,
        ip,
        side=True,
    )
    return _unpack(res, 4, Int32, T.i32(), loc, ip)


@dsl_user_op
def _ldg_nc_v4_u32(addr: Int64, *, loc=None, ip=None):
    res = _asm(
        _struct(4, T.i32()),
        [_v(addr, loc, ip)],
        "ld.global.nc.v4.b32 {$0, $1, $2, $3}, [$4];",
        "=r,=r,=r,=r,l",
        loc,
        ip,
        side=True,
    )
    return _unpack(res, 4, Int32, T.i32(), loc, ip)


@dsl_user_op
def _ldg_v4_f32(addr: Int64, *, loc=None, ip=None):
    res = _asm(
        _struct(4, T.f32()),
        [_v(addr, loc, ip)],
        "ld.global.v4.f32 {$0, $1, $2, $3}, [$4];",
        "=f,=f,=f,=f,l",
        loc,
        ip,
        side=True,
    )
    return _unpack(res, 4, Float32, T.f32(), loc, ip)


@dsl_user_op
def _stg_u16(addr: Int64, val: Int32, *, loc=None, ip=None) -> None:
    _asm(
        None,
        [_v(addr, loc, ip), _v(val, loc, ip)],
        "{ .reg .b16 h; cvt.u16.u32 h, $1; st.global.b16 [$0], h; }",
        "l,r",
        loc,
        ip,
        side=True,
    )


@dsl_user_op
def _stg_f32(addr: Int64, val: Float32, *, loc=None, ip=None) -> None:
    _asm(
        None,
        [_v(addr, loc, ip), _v(val, loc, ip)],
        "st.global.f32 [$0], $1;",
        "l,f",
        loc,
        ip,
        side=True,
    )


@dsl_user_op
def _stg_v2_u32(addr: Int64, v0: Int32, v1: Int32, *, loc=None, ip=None) -> None:
    _asm(
        None,
        [_v(addr, loc, ip), _v(v0, loc, ip), _v(v1, loc, ip)],
        "st.global.v2.b32 [$0], {$1, $2};",
        "l,r,r",
        loc,
        ip,
        side=True,
    )


@dsl_user_op
def _stg_v4_u32(
    addr: Int64, v0: Int32, v1: Int32, v2: Int32, v3: Int32, *, loc=None, ip=None
) -> None:
    _asm(
        None,
        [_v(addr, loc, ip), _v(v0, loc, ip), _v(v1, loc, ip), _v(v2, loc, ip), _v(v3, loc, ip)],
        "st.global.v4.b32 [$0], {$1, $2, $3, $4};",
        "l,r,r,r,r",
        loc,
        ip,
        side=True,
    )


@dsl_user_op
def _stg_v4_f32(
    addr: Int64, v0: Float32, v1: Float32, v2: Float32, v3: Float32, *, loc=None, ip=None
) -> None:
    _asm(
        None,
        [_v(addr, loc, ip), _v(v0, loc, ip), _v(v1, loc, ip), _v(v2, loc, ip), _v(v3, loc, ip)],
        "st.global.v4.f32 [$0], {$1, $2, $3, $4};",
        "l,f,f,f,f",
        loc,
        ip,
        side=True,
    )


@dsl_user_op
def _bf16x2_to_f32x2(w: Int32, *, loc=None, ip=None):
    res = _asm(
        _struct(2, T.f32()),
        [_v(w, loc, ip)],
        "{ .reg .b32 lo, hi; shl.b32 lo, $2, 16; and.b32 hi, $2, 0xffff0000; mov.b32 $0, lo; mov.b32 $1, hi; }",
        "=f,=f,r",
        loc,
        ip,
    )
    return _unpack(res, 2, Float32, T.f32(), loc, ip)


@dsl_user_op
def _f32x2_to_bf16x2(lo: Float32, hi: Float32, *, loc=None, ip=None) -> Int32:
    return Int32(
        _asm(
            T.i32(),
            [_v(lo, loc, ip), _v(hi, loc, ip)],
            "cvt.rn.bf16x2.f32 $0, $2, $1;",
            "=r,f,f",
            loc,
            ip,
        )
    )


@dsl_user_op
def _f32_to_bf16_u32(val: Float32, *, loc=None, ip=None) -> Int32:
    return Int32(
        _asm(
            T.i32(),
            [_v(val, loc, ip)],
            "{ .reg .b16 h; cvt.rn.bf16.f32 h, $1; cvt.u32.u16 $0, h; }",
            "=r,f",
            loc,
            ip,
        )
    )


@dsl_user_op
def _f32x4_to_e4m3x4_u32(
    q0: Float32, q1: Float32, q2: Float32, q3: Float32, *, loc=None, ip=None
) -> Int32:
    return Int32(
        _asm(
            T.i32(),
            [_v(q0, loc, ip), _v(q1, loc, ip), _v(q2, loc, ip), _v(q3, loc, ip)],
            "{ .reg .b16 p0, p1; "
            "cvt.rn.satfinite.e4m3x2.f32 p0, $2, $1; "
            "cvt.rn.satfinite.e4m3x2.f32 p1, $4, $3; "
            "mov.b32 $0, {p0, p1}; }",
            "=r,f,f,f,f",
            loc,
            ip,
        )
    )


@dsl_user_op
def _rsqrt_exact_f32(x: Float32, *, loc=None, ip=None) -> Float32:
    return Float32(
        _asm(
            T.f32(),
            [_v(x, loc, ip)],
            "{ .reg .f32 s; sqrt.rn.f32 s, $1; div.rn.f32 $0, 0f3f800000, s; }",
            "=f,f",
            loc,
            ip,
        )
    )


@dsl_user_op
def _abs_f32(x: Float32, *, loc=None, ip=None) -> Float32:
    return Float32(_asm(T.f32(), [_v(x, loc, ip)], "abs.f32 $0, $1;", "=f,f", loc, ip))


@dsl_user_op
def _max_f32(a: Float32, b: Float32, *, loc=None, ip=None) -> Float32:
    return Float32(
        _asm(T.f32(), [_v(a, loc, ip), _v(b, loc, ip)], "max.f32 $0, $1, $2;", "=f,f,f", loc, ip)
    )


@dsl_user_op
def _dot8_bf16_u32x4(
    x0: Int32,
    x1: Int32,
    x2: Int32,
    x3: Int32,
    w0: Int32,
    w1: Int32,
    w2: Int32,
    w3: Int32,
    acc: Float32,
    *,
    loc=None,
    ip=None,
) -> Float32:
    return Float32(
        _asm(
            T.f32(),
            [
                _v(x0, loc, ip),
                _v(x1, loc, ip),
                _v(x2, loc, ip),
                _v(x3, loc, ip),
                _v(w0, loc, ip),
                _v(w1, loc, ip),
                _v(w2, loc, ip),
                _v(w3, loc, ip),
                _v(acc, loc, ip),
            ],
            "{\n"
            "  .reg .b32 t0, t1, t2, t3, t4, t5, t6, t7;\n"
            "  .reg .f32 f0, f1, f2, f3, f4, f5, f6, f7, g0, g1, g2, g3, g4, g5, g6, g7, s;\n"
            "  mov.f32 s, $9;\n"
            "  shl.b32 t0, $1, 16; and.b32 t1, $1, 0xffff0000; mov.b32 f0, t0; mov.b32 f1, t1;\n"
            "  shl.b32 t2, $5, 16; and.b32 t3, $5, 0xffff0000; mov.b32 g0, t2; mov.b32 g1, t3;\n"
            "  fma.rn.f32 s, f0, g0, s; fma.rn.f32 s, f1, g1, s;\n"
            "  shl.b32 t0, $2, 16; and.b32 t1, $2, 0xffff0000; mov.b32 f2, t0; mov.b32 f3, t1;\n"
            "  shl.b32 t2, $6, 16; and.b32 t3, $6, 0xffff0000; mov.b32 g2, t2; mov.b32 g3, t3;\n"
            "  fma.rn.f32 s, f2, g2, s; fma.rn.f32 s, f3, g3, s;\n"
            "  shl.b32 t4, $3, 16; and.b32 t5, $3, 0xffff0000; mov.b32 f4, t4; mov.b32 f5, t5;\n"
            "  shl.b32 t6, $7, 16; and.b32 t7, $7, 0xffff0000; mov.b32 g4, t6; mov.b32 g5, t7;\n"
            "  fma.rn.f32 s, f4, g4, s; fma.rn.f32 s, f5, g5, s;\n"
            "  shl.b32 t4, $4, 16; and.b32 t5, $4, 0xffff0000; mov.b32 f6, t4; mov.b32 f7, t5;\n"
            "  shl.b32 t6, $8, 16; and.b32 t7, $8, 0xffff0000; mov.b32 g6, t6; mov.b32 g7, t7;\n"
            "  fma.rn.f32 s, f6, g6, s; fma.rn.f32 s, f7, g7, s;\n"
            "  mov.f32 $0, s;\n"
            "}",
            "=f,r,r,r,r,r,r,r,r,f",
            loc,
            ip,
        )
    )


@dsl_user_op
def _e4m3x4_to_f32x4(w_u32: Int32, *, loc=None, ip=None):
    res = _asm(
        _struct(4, T.f32()),
        [_v(w_u32, loc, ip)],
        "{\n"
        "  .reg .b16 b0, b1, h0, h1, h2, h3;\n"
        "  .reg .b32 p0, p1;\n"
        "  mov.b32 {b0, b1}, $4;\n"
        "  cvt.rn.f16x2.e4m3x2 p0, b0;\n"
        "  cvt.rn.f16x2.e4m3x2 p1, b1;\n"
        "  mov.b32 {h0, h1}, p0;\n"
        "  mov.b32 {h2, h3}, p1;\n"
        "  cvt.f32.f16 $0, h0; cvt.f32.f16 $1, h1; cvt.f32.f16 $2, h2; cvt.f32.f16 $3, h3;\n"
        "}",
        "=f,=f,=f,=f,r",
        loc,
        ip,
    )
    return _unpack(res, 4, Float32, T.f32(), loc, ip)


@dsl_user_op
def _dot4_bf16_f32w(
    x01: Int32,
    x23: Int32,
    w0: Float32,
    w1: Float32,
    w2: Float32,
    w3: Float32,
    acc: Float32,
    *,
    loc=None,
    ip=None,
) -> Float32:
    return Float32(
        _asm(
            T.f32(),
            [
                _v(x01, loc, ip),
                _v(x23, loc, ip),
                _v(w0, loc, ip),
                _v(w1, loc, ip),
                _v(w2, loc, ip),
                _v(w3, loc, ip),
                _v(acc, loc, ip),
            ],
            "{\n"
            "  .reg .b32 t0, t1, t2, t3;\n"
            "  .reg .f32 x0, x1, x2, x3, s;\n"
            "  mov.f32 s, $7;\n"
            "  shl.b32 t0, $1, 16; and.b32 t1, $1, 0xffff0000; mov.b32 x0, t0; mov.b32 x1, t1;\n"
            "  shl.b32 t2, $2, 16; and.b32 t3, $2, 0xffff0000; mov.b32 x2, t2; mov.b32 x3, t3;\n"
            "  fma.rn.f32 s, x0, $3, s; fma.rn.f32 s, x1, $4, s;\n"
            "  fma.rn.f32 s, x2, $5, s; fma.rn.f32 s, x3, $6, s;\n"
            "  mov.f32 $0, s;\n"
            "}",
            "=f,r,r,f,f,f,f,f",
            loc,
            ip,
        )
    )


def _warp_sum_f32(v: Float32) -> Float32:
    v = v + cute.arch.shuffle_sync_bfly(v, 16)
    v = v + cute.arch.shuffle_sync_bfly(v, 8)
    v = v + cute.arch.shuffle_sync_bfly(v, 4)
    v = v + cute.arch.shuffle_sync_bfly(v, 2)
    v = v + cute.arch.shuffle_sync_bfly(v, 1)
    return v


def _warp_max_f32(v: Float32) -> Float32:
    v = _max_f32(v, cute.arch.shuffle_sync_bfly(v, 16))
    v = _max_f32(v, cute.arch.shuffle_sync_bfly(v, 8))
    v = _max_f32(v, cute.arch.shuffle_sync_bfly(v, 4))
    v = _max_f32(v, cute.arch.shuffle_sync_bfly(v, 2))
    v = _max_f32(v, cute.arch.shuffle_sync_bfly(v, 1))
    return v


@cute.jit
def _cta16_sum_f32(val: Float32, warp: Int32, lane: Int32, s_buf) -> Float32:
    wsum = _warp_sum_f32(val)
    if lane == Int32(0):
        s_buf[warp] = wsum
    cute.arch.sync_threads()
    if warp == Int32(0):
        v = s_buf[lane] if lane < Int32(16) else Float32(0.0)
        v = v + cute.arch.shuffle_sync_bfly(v, 8)
        v = v + cute.arch.shuffle_sync_bfly(v, 4)
        v = v + cute.arch.shuffle_sync_bfly(v, 2)
        v = v + cute.arch.shuffle_sync_bfly(v, 1)
        if lane == Int32(0):
            s_buf[0] = v
    cute.arch.sync_threads()
    return s_buf[0]


@cute.jit
def _cta16_max_f32(val: Float32, warp: Int32, lane: Int32, s_buf) -> Float32:
    wmax = _warp_max_f32(val)
    if lane == Int32(0):
        s_buf[warp] = wmax
    cute.arch.sync_threads()
    if warp == Int32(0):
        v = s_buf[lane] if lane < Int32(16) else Float32(0.0)
        v = _max_f32(v, cute.arch.shuffle_sync_bfly(v, 8))
        v = _max_f32(v, cute.arch.shuffle_sync_bfly(v, 4))
        v = _max_f32(v, cute.arch.shuffle_sync_bfly(v, 2))
        v = _max_f32(v, cute.arch.shuffle_sync_bfly(v, 1))
        if lane == Int32(0):
            s_buf[0] = v
    cute.arch.sync_threads()
    return s_buf[0]


@cute.jit
def _zc_rmsnorm_epilogue_512(
    row: Int32,
    tid: Int32,
    warp: Int32,
    lane: Int32,
    s_buf,
    r0: Float32,
    r1: Float32,
    r2: Float32,
    r3: Float32,
    r4: Float32,
    r5: Float32,
    r6: Float32,
    r7: Float32,
    w_base: Int64,
    out_bf16_base: Int64,
    out_fp8_base: Int64,
    out_scale_base: Int64,
    eps: Float32,
    write_bf16: bool,
    write_fp8: bool,
):
    """Zero-centred RMSNorm for 512 threads x 8 elems = 4096 with optional rowwise FP8 quant."""
    ss = r0 * r0 + r1 * r1 + r2 * r2 + r3 * r3 + r4 * r4 + r5 * r5 + r6 * r6 + r7 * r7
    tot_ss = _cta16_sum_f32(ss, warp, lane, s_buf)
    inv_rms = _rsqrt_exact_f32(tot_ss * Float32(1.0 / float(HIDDEN)) + eps)

    w_off = Int64(tid) * 32
    w0, w1, w2, w3 = _ldg_v4_f32(w_base + w_off)
    w4, w5, w6, w7 = _ldg_v4_f32(w_base + w_off + 16)

    y0 = r0 * inv_rms * (Float32(1.0) + w0)
    y1 = r1 * inv_rms * (Float32(1.0) + w1)
    y2 = r2 * inv_rms * (Float32(1.0) + w2)
    y3 = r3 * inv_rms * (Float32(1.0) + w3)
    y4 = r4 * inv_rms * (Float32(1.0) + w4)
    y5 = r5 * inv_rms * (Float32(1.0) + w5)
    y6 = r6 * inv_rms * (Float32(1.0) + w6)
    y7 = r7 * inv_rms * (Float32(1.0) + w7)

    if const_expr(write_bf16):
        b0 = _f32x2_to_bf16x2(y0, y1)
        b1 = _f32x2_to_bf16x2(y2, y3)
        b2 = _f32x2_to_bf16x2(y4, y5)
        b3 = _f32x2_to_bf16x2(y6, y7)
        _stg_v4_u32(
            out_bf16_base + Int64(row) * Int64(HIDDEN * 2) + Int64(tid) * 16, b0, b1, b2, b3
        )

    if const_expr(write_fp8):
        m01 = _max_f32(_abs_f32(y0), _abs_f32(y1))
        m23 = _max_f32(_abs_f32(y2), _abs_f32(y3))
        m45 = _max_f32(_abs_f32(y4), _abs_f32(y5))
        m67 = _max_f32(_abs_f32(y6), _abs_f32(y7))
        t_amax = _max_f32(_max_f32(m01, m23), _max_f32(m45, m67))
        row_amax = _max_f32(_cta16_max_f32(t_amax, warp, lane, s_buf), Float32(1e-6))
        scale = row_amax * Float32(1.0 / 448.0)
        inv_s = Float32(448.0) / row_amax
        q0 = _f32x4_to_e4m3x4_u32(y0 * inv_s, y1 * inv_s, y2 * inv_s, y3 * inv_s)
        q1 = _f32x4_to_e4m3x4_u32(y4 * inv_s, y5 * inv_s, y6 * inv_s, y7 * inv_s)
        _stg_v2_u32(out_fp8_base + Int64(row) * Int64(HIDDEN) + Int64(tid) * 8, q0, q1)
        if tid == Int32(0):
            _stg_f32(out_scale_base + Int64(row) * 4, scale)


class Step5MtpEmbedDualNormConcatCute:
    """Single-launch ``concat([zc_rmsnorm(embed[ids], enorm), zc_rmsnorm(h, hnorm)])``."""

    def __init__(self, h_is_fp32: bool = True, id_bytes: int = 8):
        self.h_is_fp32 = bool(h_is_fp32)
        self.id_bytes = int(id_bytes)

    @cute.jit
    def __call__(
        self,
        ids_ptr: Int64,
        embed_ptr: Int64,
        h_ptr: Int64,
        enorm_ptr: Int64,
        hnorm_ptr: Int64,
        out_cat_ptr: Int64,
        rows: Int32,
        eps: Float32,
        stream: cuda_drv.CUstream,
    ):
        @cute.struct
        class SharedStorage:
            warp_sums: cute.struct.MemRange[Float32, 16]

        self.shared_storage = SharedStorage
        self.kernel(ids_ptr, embed_ptr, h_ptr, enorm_ptr, hnorm_ptr, out_cat_ptr, eps).launch(
            grid=[rows, 1, 1], block=[512, 1, 1], stream=stream
        )

    @cute.kernel
    def kernel(
        self,
        ids_ptr: Int64,
        embed_ptr: Int64,
        h_ptr: Int64,
        enorm_ptr: Int64,
        hnorm_ptr: Int64,
        out_cat_ptr: Int64,
        eps: Float32,
    ):
        row, _, _ = cute.arch.block_idx()
        tid, _, _ = cute.arch.thread_idx()
        warp = cute.arch.warp_idx()
        lane = cute.arch.lane_idx()

        smem = SmemAllocator()
        storage = smem.allocate(self.shared_storage)
        s_buf = cute.make_tensor(storage.warp_sums.data_ptr(), cute.make_layout((16,)))

        tok_id = _ldg_u32(ids_ptr + Int64(row) * Int64(self.id_bytes))
        e_row = embed_ptr + Int64(tok_id) * Int64(HIDDEN * 2) + Int64(tid) * 16
        eb0, eb1, eb2, eb3 = _ldg_v4_u32(e_row)
        e0, e1 = _bf16x2_to_f32x2(eb0)
        e2, e3 = _bf16x2_to_f32x2(eb1)
        e4, e5 = _bf16x2_to_f32x2(eb2)
        e6, e7 = _bf16x2_to_f32x2(eb3)

        if const_expr(self.h_is_fp32):
            h_off = h_ptr + Int64(row) * Int64(HIDDEN * 4) + Int64(tid) * 32
            h0, h1, h2, h3 = _ldg_v4_f32(h_off)
            h4, h5, h6, h7 = _ldg_v4_f32(h_off + 16)
        else:
            hb0, hb1, hb2, hb3 = _ldg_v4_u32(
                h_ptr + Int64(row) * Int64(HIDDEN * 2) + Int64(tid) * 16
            )
            h0, h1 = _bf16x2_to_f32x2(hb0)
            h2, h3 = _bf16x2_to_f32x2(hb1)
            h4, h5 = _bf16x2_to_f32x2(hb2)
            h6, h7 = _bf16x2_to_f32x2(hb3)

        ss_e = e0 * e0 + e1 * e1 + e2 * e2 + e3 * e3 + e4 * e4 + e5 * e5 + e6 * e6 + e7 * e7
        inv_e = _rsqrt_exact_f32(
            _cta16_sum_f32(ss_e, warp, lane, s_buf) * Float32(1.0 / float(HIDDEN)) + eps
        )
        w_off = Int64(tid) * 32
        ew0, ew1, ew2, ew3 = _ldg_v4_f32(enorm_ptr + w_off)
        ew4, ew5, ew6, ew7 = _ldg_v4_f32(enorm_ptr + w_off + 16)
        out_row = out_cat_ptr + Int64(row) * Int64(2 * HIDDEN * 2)
        _stg_v4_u32(
            out_row + Int64(tid) * 16,
            _f32x2_to_bf16x2(e0 * inv_e * (Float32(1.0) + ew0), e1 * inv_e * (Float32(1.0) + ew1)),
            _f32x2_to_bf16x2(e2 * inv_e * (Float32(1.0) + ew2), e3 * inv_e * (Float32(1.0) + ew3)),
            _f32x2_to_bf16x2(e4 * inv_e * (Float32(1.0) + ew4), e5 * inv_e * (Float32(1.0) + ew5)),
            _f32x2_to_bf16x2(e6 * inv_e * (Float32(1.0) + ew6), e7 * inv_e * (Float32(1.0) + ew7)),
        )

        ss_h = h0 * h0 + h1 * h1 + h2 * h2 + h3 * h3 + h4 * h4 + h5 * h5 + h6 * h6 + h7 * h7
        inv_h = _rsqrt_exact_f32(
            _cta16_sum_f32(ss_h, warp, lane, s_buf) * Float32(1.0 / float(HIDDEN)) + eps
        )
        hw0, hw1, hw2, hw3 = _ldg_v4_f32(hnorm_ptr + w_off)
        hw4, hw5, hw6, hw7 = _ldg_v4_f32(hnorm_ptr + w_off + 16)
        _stg_v4_u32(
            out_row + Int64(HIDDEN * 2) + Int64(tid) * 16,
            _f32x2_to_bf16x2(h0 * inv_h * (Float32(1.0) + hw0), h1 * inv_h * (Float32(1.0) + hw1)),
            _f32x2_to_bf16x2(h2 * inv_h * (Float32(1.0) + hw2), h3 * inv_h * (Float32(1.0) + hw3)),
            _f32x2_to_bf16x2(h4 * inv_h * (Float32(1.0) + hw4), h5 * inv_h * (Float32(1.0) + hw5)),
            _f32x2_to_bf16x2(h6 * inv_h * (Float32(1.0) + hw6), h7 * inv_h * (Float32(1.0) + hw7)),
        )


Step5MtpEmbedDualNormConcatCute.kernel.set_name_prefix(
    Step5MtpEmbedDualNormConcatCute.__name__,
    remove_cutlass_symbol=True,
    keep_mangled_name=False,
)


class Step5MtpInitResNormCute:
    """Single-launch optional FP32 residual init + zero-centred RMSNorm (+ optional FP8 quant)."""

    def __init__(self, write_res: bool = True, write_bf16: bool = True, write_fp8: bool = False):
        self.write_res = bool(write_res)
        self.write_bf16 = bool(write_bf16)
        self.write_fp8 = bool(write_fp8)

    @cute.jit
    def __call__(
        self,
        h_bf16_ptr: Int64,
        res_fp32_ptr: Int64,
        w_ptr: Int64,
        out_bf16_ptr: Int64,
        out_fp8_ptr: Int64,
        out_scale_ptr: Int64,
        rows: Int32,
        eps: Float32,
        stream: cuda_drv.CUstream,
    ):
        @cute.struct
        class SharedStorage:
            warp_sums: cute.struct.MemRange[Float32, 16]

        self.shared_storage = SharedStorage
        self.kernel(
            h_bf16_ptr, res_fp32_ptr, w_ptr, out_bf16_ptr, out_fp8_ptr, out_scale_ptr, eps
        ).launch(grid=[rows, 1, 1], block=[512, 1, 1], stream=stream)

    @cute.kernel
    def kernel(
        self,
        h_bf16_ptr: Int64,
        res_fp32_ptr: Int64,
        w_ptr: Int64,
        out_bf16_ptr: Int64,
        out_fp8_ptr: Int64,
        out_scale_ptr: Int64,
        eps: Float32,
    ):
        row, _, _ = cute.arch.block_idx()
        tid, _, _ = cute.arch.thread_idx()
        warp = cute.arch.warp_idx()
        lane = cute.arch.lane_idx()

        smem = SmemAllocator()
        storage = smem.allocate(self.shared_storage)
        s_buf = cute.make_tensor(storage.warp_sums.data_ptr(), cute.make_layout((16,)))

        b0, b1, b2, b3 = _ldg_v4_u32(h_bf16_ptr + Int64(row) * Int64(HIDDEN * 2) + Int64(tid) * 16)
        r0, r1 = _bf16x2_to_f32x2(b0)
        r2, r3 = _bf16x2_to_f32x2(b1)
        r4, r5 = _bf16x2_to_f32x2(b2)
        r6, r7 = _bf16x2_to_f32x2(b3)

        if const_expr(self.write_res):
            res_off = res_fp32_ptr + Int64(row) * Int64(HIDDEN * 4) + Int64(tid) * 32
            _stg_v4_f32(res_off, r0, r1, r2, r3)
            _stg_v4_f32(res_off + 16, r4, r5, r6, r7)

        _zc_rmsnorm_epilogue_512(
            row,
            tid,
            warp,
            lane,
            s_buf,
            r0,
            r1,
            r2,
            r3,
            r4,
            r5,
            r6,
            r7,
            w_ptr,
            out_bf16_ptr,
            out_fp8_ptr,
            out_scale_ptr,
            eps,
            self.write_bf16,
            self.write_fp8,
        )


Step5MtpInitResNormCute.kernel.set_name_prefix(
    Step5MtpInitResNormCute.__name__,
    remove_cutlass_symbol=True,
    keep_mangled_name=False,
)


class Step5MtpAddResNormFp8Cute:
    """Single-launch ``res_fp32 += delta_bf16`` + optional zero-centred RMSNorm (+ FP8 quant)."""

    def __init__(self, do_norm: bool = True, write_bf16: bool = True, write_fp8: bool = False):
        self.do_norm = bool(do_norm)
        self.write_bf16 = bool(write_bf16)
        self.write_fp8 = bool(write_fp8)

    @cute.jit
    def __call__(
        self,
        delta_ptr: Int64,
        res_fp32_ptr: Int64,
        w_ptr: Int64,
        out_bf16_ptr: Int64,
        out_fp8_ptr: Int64,
        out_scale_ptr: Int64,
        rows: Int32,
        eps: Float32,
        stream: cuda_drv.CUstream,
    ):
        @cute.struct
        class SharedStorage:
            warp_sums: cute.struct.MemRange[Float32, 16]

        self.shared_storage = SharedStorage
        self.kernel(
            delta_ptr, res_fp32_ptr, w_ptr, out_bf16_ptr, out_fp8_ptr, out_scale_ptr, eps
        ).launch(grid=[rows, 1, 1], block=[512, 1, 1], stream=stream)

    @cute.kernel
    def kernel(
        self,
        delta_ptr: Int64,
        res_fp32_ptr: Int64,
        w_ptr: Int64,
        out_bf16_ptr: Int64,
        out_fp8_ptr: Int64,
        out_scale_ptr: Int64,
        eps: Float32,
    ):
        row, _, _ = cute.arch.block_idx()
        tid, _, _ = cute.arch.thread_idx()
        warp = cute.arch.warp_idx()
        lane = cute.arch.lane_idx()

        smem = SmemAllocator()
        storage = smem.allocate(self.shared_storage)
        s_buf = cute.make_tensor(storage.warp_sums.data_ptr(), cute.make_layout((16,)))

        d0, d1, d2, d3 = _ldg_v4_u32(delta_ptr + Int64(row) * Int64(HIDDEN * 2) + Int64(tid) * 16)
        df0, df1 = _bf16x2_to_f32x2(d0)
        df2, df3 = _bf16x2_to_f32x2(d1)
        df4, df5 = _bf16x2_to_f32x2(d2)
        df6, df7 = _bf16x2_to_f32x2(d3)

        res_off = res_fp32_ptr + Int64(row) * Int64(HIDDEN * 4) + Int64(tid) * 32
        rv0, rv1, rv2, rv3 = _ldg_v4_f32(res_off)
        rv4, rv5, rv6, rv7 = _ldg_v4_f32(res_off + 16)

        r0, r1, r2, r3 = rv0 + df0, rv1 + df1, rv2 + df2, rv3 + df3
        r4, r5, r6, r7 = rv4 + df4, rv5 + df5, rv6 + df6, rv7 + df7
        _stg_v4_f32(res_off, r0, r1, r2, r3)
        _stg_v4_f32(res_off + 16, r4, r5, r6, r7)

        if const_expr(self.do_norm):
            _zc_rmsnorm_epilogue_512(
                row,
                tid,
                warp,
                lane,
                s_buf,
                r0,
                r1,
                r2,
                r3,
                r4,
                r5,
                r6,
                r7,
                w_ptr,
                out_bf16_ptr,
                out_fp8_ptr,
                out_scale_ptr,
                eps,
                self.write_bf16,
                self.write_fp8,
            )
        elif const_expr(self.write_bf16):
            _stg_v4_u32(
                out_bf16_ptr + Int64(row) * Int64(HIDDEN * 2) + Int64(tid) * 16,
                _f32x2_to_bf16x2(r0, r1),
                _f32x2_to_bf16x2(r2, r3),
                _f32x2_to_bf16x2(r4, r5),
                _f32x2_to_bf16x2(r6, r7),
            )


Step5MtpAddResNormFp8Cute.kernel.set_name_prefix(
    Step5MtpAddResNormFp8Cute.__name__,
    remove_cutlass_symbol=True,
    keep_mangled_name=False,
)


class Step5MtpBf16GemvCute:
    """32-lane K-cooperative BF16 GEMV for ``M in {1, 2}`` (``K % 64 == 0``)."""

    def __init__(self, k_dim: int, m_batch: int = 1, n_warps: int = 4):
        assert k_dim % 64 == 0 and m_batch in (1, 2)
        self.k_dim = int(k_dim)
        self.m_batch = int(m_batch)
        self.n_warps = int(n_warps)

    @cute.jit
    def __call__(
        self,
        x_ptr: Int64,
        w_ptr: Int64,
        out_ptr: Int64,
        n_dim: Int32,
        grid_x: Int32,
        stream: cuda_drv.CUstream,
    ):
        self.kernel(x_ptr, w_ptr, out_ptr, n_dim).launch(
            grid=[grid_x, 1, 1], block=[self.n_warps * 32, 1, 1], stream=stream
        )

    @cute.kernel
    def kernel(self, x_ptr: Int64, w_ptr: Int64, out_ptr: Int64, n_dim: Int32):
        bid, _, _ = cute.arch.block_idx()
        warp = cute.arch.warp_idx()
        lane = cute.arch.lane_idx()
        n_row = bid * Int32(self.n_warps) + warp
        if n_row < n_dim:
            k_stride_b = Int64(self.k_dim) * 2
            w_base = w_ptr + Int64(n_row) * k_stride_b
            a0 = Float32(0.0)
            a1 = Float32(0.0)
            lane_b = Int64(lane) * 16
            k_full = (self.k_dim // 256) * 256
            for k in cutlass.range(0, k_full, 256, unroll=2):
                off = Int64(k) * 2 + lane_b
                w0, w1, w2, w3 = _ldg_cs_v4_u32(w_base + off)
                x0, x1, x2, x3 = _ldg_nc_v4_u32(x_ptr + off)
                a0 = _dot8_bf16_u32x4(x0, x1, x2, x3, w0, w1, w2, w3, a0)
                if const_expr(self.m_batch == 2):
                    x0, x1, x2, x3 = _ldg_nc_v4_u32(x_ptr + k_stride_b + off)
                    a1 = _dot8_bf16_u32x4(x0, x1, x2, x3, w0, w1, w2, w3, a1)
            if const_expr(k_full < self.k_dim):
                if Int32(k_full) + lane * Int32(8) < Int32(self.k_dim):
                    off = Int64(k_full) * 2 + lane_b
                    w0, w1, w2, w3 = _ldg_cs_v4_u32(w_base + off)
                    x0, x1, x2, x3 = _ldg_nc_v4_u32(x_ptr + off)
                    a0 = _dot8_bf16_u32x4(x0, x1, x2, x3, w0, w1, w2, w3, a0)
                    if const_expr(self.m_batch == 2):
                        x0, x1, x2, x3 = _ldg_nc_v4_u32(x_ptr + k_stride_b + off)
                        a1 = _dot8_bf16_u32x4(x0, x1, x2, x3, w0, w1, w2, w3, a1)
            a0 = _warp_sum_f32(a0)
            if const_expr(self.m_batch == 2):
                a1 = _warp_sum_f32(a1)
            if lane == Int32(0):
                _stg_u16(out_ptr + Int64(n_row) * 2, _f32_to_bf16_u32(a0))
                if const_expr(self.m_batch == 2):
                    _stg_u16(out_ptr + Int64(n_dim) * 2 + Int64(n_row) * 2, _f32_to_bf16_u32(a1))


Step5MtpBf16GemvCute.kernel.set_name_prefix(
    Step5MtpBf16GemvCute.__name__,
    remove_cutlass_symbol=True,
    keep_mangled_name=False,
)


class Step5MtpRowwiseFp8W8A16GemvCute:
    """32-lane K-cooperative W8A16 rowwise-FP8 GEMV for ``M in {1, 2}`` (``K % 512 == 0``)."""

    def __init__(self, k_dim: int, m_batch: int = 1, n_warps: int = 4):
        assert k_dim % 512 == 0 and m_batch in (1, 2)
        self.k_dim = int(k_dim)
        self.m_batch = int(m_batch)
        self.n_warps = int(n_warps)

    @cute.jit
    def __call__(
        self,
        x_ptr: Int64,
        w_ptr: Int64,
        sw_ptr: Int64,
        out_ptr: Int64,
        n_dim: Int32,
        grid_x: Int32,
        stream: cuda_drv.CUstream,
    ):
        self.kernel(x_ptr, w_ptr, sw_ptr, out_ptr, n_dim).launch(
            grid=[grid_x, 1, 1], block=[self.n_warps * 32, 1, 1], stream=stream
        )

    @cute.kernel
    def kernel(self, x_ptr: Int64, w_ptr: Int64, sw_ptr: Int64, out_ptr: Int64, n_dim: Int32):
        bid, _, _ = cute.arch.block_idx()
        warp = cute.arch.warp_idx()
        lane = cute.arch.lane_idx()
        n_row = bid * Int32(self.n_warps) + warp
        if n_row < n_dim:
            w_base = w_ptr + Int64(n_row) * Int64(self.k_dim)
            x_stride_b = Int64(self.k_dim) * 2
            a0 = Float32(0.0)
            a1 = Float32(0.0)
            lane_w = Int64(lane) * 16
            lane_x = Int64(lane) * 32
            for k in cutlass.range(0, self.k_dim, 512, unroll=2):
                w0, w1, w2, w3 = _ldg_cs_v4_u32(w_base + Int64(k) + lane_w)
                f0, f1, f2, f3 = _e4m3x4_to_f32x4(w0)
                f4, f5, f6, f7 = _e4m3x4_to_f32x4(w1)
                f8, f9, fa, fb = _e4m3x4_to_f32x4(w2)
                fc, fd, fe, ff = _e4m3x4_to_f32x4(w3)

                xoff = Int64(k) * 2 + lane_x
                xa, xb, xc, xd = _ldg_nc_v4_u32(x_ptr + xoff)
                xe, xf, xg, xh = _ldg_nc_v4_u32(x_ptr + xoff + 16)
                a0 = _dot4_bf16_f32w(xa, xb, f0, f1, f2, f3, a0)
                a0 = _dot4_bf16_f32w(xc, xd, f4, f5, f6, f7, a0)
                a0 = _dot4_bf16_f32w(xe, xf, f8, f9, fa, fb, a0)
                a0 = _dot4_bf16_f32w(xg, xh, fc, fd, fe, ff, a0)

                if const_expr(self.m_batch == 2):
                    xa, xb, xc, xd = _ldg_nc_v4_u32(x_ptr + x_stride_b + xoff)
                    xe, xf, xg, xh = _ldg_nc_v4_u32(x_ptr + x_stride_b + xoff + 16)
                    a1 = _dot4_bf16_f32w(xa, xb, f0, f1, f2, f3, a1)
                    a1 = _dot4_bf16_f32w(xc, xd, f4, f5, f6, f7, a1)
                    a1 = _dot4_bf16_f32w(xe, xf, f8, f9, fa, fb, a1)
                    a1 = _dot4_bf16_f32w(xg, xh, fc, fd, fe, ff, a1)

            a0 = _warp_sum_f32(a0)
            if const_expr(self.m_batch == 2):
                a1 = _warp_sum_f32(a1)
            if lane == Int32(0):
                sw = _ldg_nc_f32(sw_ptr + Int64(n_row) * 4)
                _stg_u16(out_ptr + Int64(n_row) * 2, _f32_to_bf16_u32(a0 * sw))
                if const_expr(self.m_batch == 2):
                    _stg_u16(
                        out_ptr + Int64(n_dim) * 2 + Int64(n_row) * 2,
                        _f32_to_bf16_u32(a1 * sw),
                    )


Step5MtpRowwiseFp8W8A16GemvCute.kernel.set_name_prefix(
    Step5MtpRowwiseFp8W8A16GemvCute.__name__,
    remove_cutlass_symbol=True,
    keep_mangled_name=False,
)


def _cur_stream(device: torch.device) -> cuda_drv.CUstream:
    return cuda_drv.CUstream(torch.cuda.current_stream(device).cuda_stream)


def cute_mtp_embed_dual_norm_concat(
    input_ids: torch.Tensor,
    embed_w: torch.Tensor,
    hidden: torch.Tensor,
    enorm_w: torch.Tensor,
    hnorm_w: torch.Tensor,
    out_cat: Optional[torch.Tensor] = None,
    eps: float = DEFAULT_EPS,
) -> torch.Tensor:
    """Single-launch ``concat([zc_rmsnorm(embed[ids], enorm), zc_rmsnorm(h, hnorm)])``."""
    ids_c = input_ids.contiguous().view(-1)
    h_c = hidden.contiguous()
    rows = ids_c.shape[0]
    if out_cat is None:
        out_cat = torch.empty((rows, 2 * HIDDEN), dtype=torch.bfloat16, device=h_c.device)
    if rows == 0:
        return out_cat
    h_fp32 = h_c.dtype == torch.float32
    id_b = ids_c.element_size()
    key = ("embed_dual_norm", h_fp32, id_b)
    fn = _MTP_KERN_CACHE.get(key)
    if fn is None:
        kern = Step5MtpEmbedDualNormConcatCute(h_is_fp32=h_fp32, id_bytes=id_b)
        fn = cute.compile(
            kern,
            Int64(0),
            Int64(0),
            Int64(0),
            Int64(0),
            Int64(0),
            Int64(0),
            Int32(1),
            Float32(DEFAULT_EPS),
            cuda_drv.CUstream(0),
        )
        _MTP_KERN_CACHE[key] = fn
    fn(
        Int64(ids_c.data_ptr()),
        Int64(embed_w.data_ptr()),
        Int64(h_c.data_ptr()),
        Int64(enorm_w.data_ptr()),
        Int64(hnorm_w.data_ptr()),
        Int64(out_cat.data_ptr()),
        Int32(rows),
        Float32(eps),
        _cur_stream(h_c.device),
    )
    return out_cat


def cute_mtp_init_res_norm(
    h_bf16: torch.Tensor,
    norm_w: torch.Tensor,
    *,
    res_fp32: Optional[torch.Tensor] = None,
    out_bf16: Optional[torch.Tensor] = None,
    out_fp8: Optional[torch.Tensor] = None,
    out_scale: Optional[torch.Tensor] = None,
    eps: float = DEFAULT_EPS,
) -> None:
    """Single-launch optional FP32 residual init + zero-centred RMSNorm (+ optional FP8 quant)."""
    h_c = h_bf16.contiguous()
    rows = h_c.shape[0]
    if rows == 0:
        return
    w_res = res_fp32 is not None
    w_bf16 = out_bf16 is not None
    w_fp8 = out_fp8 is not None
    key = ("init_res_norm", w_res, w_bf16, w_fp8)
    fn = _MTP_KERN_CACHE.get(key)
    if fn is None:
        kern = Step5MtpInitResNormCute(write_res=w_res, write_bf16=w_bf16, write_fp8=w_fp8)
        fn = cute.compile(
            kern,
            Int64(0),
            Int64(0),
            Int64(0),
            Int64(0),
            Int64(0),
            Int64(0),
            Int32(1),
            Float32(DEFAULT_EPS),
            cuda_drv.CUstream(0),
        )
        _MTP_KERN_CACHE[key] = fn
    fn(
        Int64(h_c.data_ptr()),
        Int64(res_fp32.data_ptr() if w_res else 0),
        Int64(norm_w.data_ptr()),
        Int64(out_bf16.data_ptr() if w_bf16 else 0),
        Int64(out_fp8.data_ptr() if w_fp8 else 0),
        Int64(out_scale.data_ptr() if w_fp8 else 0),
        Int32(rows),
        Float32(eps),
        _cur_stream(h_c.device),
    )


def cute_mtp_add_res_norm_fp8(
    delta_bf16: torch.Tensor,
    res_fp32: torch.Tensor,
    norm_w: Optional[torch.Tensor] = None,
    *,
    out_bf16: Optional[torch.Tensor] = None,
    out_fp8: Optional[torch.Tensor] = None,
    out_scale: Optional[torch.Tensor] = None,
    eps: float = DEFAULT_EPS,
) -> None:
    """Single-launch ``res_fp32 += float(delta_bf16)`` + optional RMSNorm / BF16 cast / FP8 quant."""
    d_c = delta_bf16.contiguous()
    rows = d_c.shape[0]
    if rows == 0:
        return
    do_norm = norm_w is not None and (out_bf16 is not None or out_fp8 is not None)
    w_bf16 = out_bf16 is not None
    w_fp8 = out_fp8 is not None
    key = ("add_res_norm", do_norm, w_bf16, w_fp8)
    fn = _MTP_KERN_CACHE.get(key)
    if fn is None:
        kern = Step5MtpAddResNormFp8Cute(do_norm=do_norm, write_bf16=w_bf16, write_fp8=w_fp8)
        fn = cute.compile(
            kern,
            Int64(0),
            Int64(0),
            Int64(0),
            Int64(0),
            Int64(0),
            Int64(0),
            Int32(1),
            Float32(DEFAULT_EPS),
            cuda_drv.CUstream(0),
        )
        _MTP_KERN_CACHE[key] = fn
    fn(
        Int64(d_c.data_ptr()),
        Int64(res_fp32.data_ptr()),
        Int64(norm_w.data_ptr() if do_norm else 0),
        Int64(out_bf16.data_ptr() if w_bf16 else 0),
        Int64(out_fp8.data_ptr() if w_fp8 else 0),
        Int64(out_scale.data_ptr() if w_fp8 else 0),
        Int32(rows),
        Float32(eps),
        _cur_stream(d_c.device),
    )


def cute_mtp_bf16_gemv(
    x: torch.Tensor,
    w_nk: torch.Tensor,
    out: Optional[torch.Tensor] = None,
    n_warps: int = 4,
) -> torch.Tensor:
    """32-lane K-cooperative BF16 GEMV for ``M in {1, 2}`` (``K % 64 == 0``)."""
    x_c = x.contiguous()
    m_rows, k_dim = x_c.shape
    n_dim = w_nk.shape[0]
    if out is None:
        out = torch.empty((m_rows, n_dim), dtype=torch.bfloat16, device=x_c.device)
    key = ("bf16_gemv", k_dim, m_rows, n_warps)
    fn = _MTP_KERN_CACHE.get(key)
    if fn is None:
        kern = Step5MtpBf16GemvCute(k_dim=k_dim, m_batch=m_rows, n_warps=n_warps)
        fn = cute.compile(
            kern, Int64(0), Int64(0), Int64(0), Int32(8), Int32(1), cuda_drv.CUstream(0)
        )
        _MTP_KERN_CACHE[key] = fn
    grid_x = (n_dim + n_warps - 1) // n_warps
    fn(
        Int64(x_c.data_ptr()),
        Int64(w_nk.data_ptr()),
        Int64(out.data_ptr()),
        Int32(n_dim),
        Int32(grid_x),
        _cur_stream(x_c.device),
    )
    return out


def cute_mtp_fp8_w8a16_gemv(
    x_bf16: torch.Tensor,
    w_fp8_nk: torch.Tensor,
    sw_n: torch.Tensor,
    out: Optional[torch.Tensor] = None,
    n_warps: int = 4,
) -> torch.Tensor:
    """32-lane K-cooperative W8A16 rowwise-FP8 GEMV for ``M in {1, 2}`` (``K % 512 == 0``)."""
    x_c = x_bf16.contiguous()
    m_rows, k_dim = x_c.shape
    n_dim = w_fp8_nk.shape[0]
    if out is None:
        out = torch.empty((m_rows, n_dim), dtype=torch.bfloat16, device=x_c.device)
    key = ("fp8_w8a16_gemv", k_dim, m_rows, n_warps)
    fn = _MTP_KERN_CACHE.get(key)
    if fn is None:
        kern = Step5MtpRowwiseFp8W8A16GemvCute(k_dim=k_dim, m_batch=m_rows, n_warps=n_warps)
        fn = cute.compile(
            kern,
            Int64(0),
            Int64(0),
            Int64(0),
            Int64(0),
            Int32(8),
            Int32(1),
            cuda_drv.CUstream(0),
        )
        _MTP_KERN_CACHE[key] = fn
    grid_x = (n_dim + n_warps - 1) // n_warps
    fn(
        Int64(x_c.data_ptr()),
        Int64(w_fp8_nk.data_ptr()),
        Int64(sw_n.data_ptr()),
        Int64(out.data_ptr()),
        Int32(n_dim),
        Int32(grid_x),
        _cur_stream(x_c.device),
    )
    return out
