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
"""Explicit FP32 arithmetic, distributed shared memory and peer handshakes."""

from __future__ import annotations

from cutlass import Float32, Int32, Int64
from cutlass._mlir.dialects import llvm
from cutlass.cutlass_dsl import T, dsl_user_op


def _asm(ret, args, text, cons, side_effects, loc, ip):
    return llvm.inline_asm(
        ret,
        args,
        text,
        cons,
        has_side_effects=side_effects,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )


def _f(x, loc, ip):
    return Float32(x).ir_value(loc=loc, ip=ip)


def _i(x, loc, ip):
    return Int32(x).ir_value(loc=loc, ip=ip)


def _l(x, loc, ip):
    return Int64(x).ir_value(loc=loc, ip=ip)


def _unpack(out, ty, n, cls, loc, ip):
    return tuple(cls(llvm.extractvalue(ty, out, [i], loc=loc, ip=ip)) for i in range(n))


@dsl_user_op
def add_rn(a, b, *, loc=None, ip=None) -> Float32:
    return Float32(
        _asm(
            T.f32(),
            [_f(a, loc, ip), _f(b, loc, ip)],
            "add.rn.f32 $0, $1, $2;",
            "=f,f,f",
            False,
            loc,
            ip,
        )
    )


@dsl_user_op
def sub_rn(a, b, *, loc=None, ip=None) -> Float32:
    return Float32(
        _asm(
            T.f32(),
            [_f(a, loc, ip), _f(b, loc, ip)],
            "sub.rn.f32 $0, $1, $2;",
            "=f,f,f",
            False,
            loc,
            ip,
        )
    )


@dsl_user_op
def mul_rn(a, b, *, loc=None, ip=None) -> Float32:
    return Float32(
        _asm(
            T.f32(),
            [_f(a, loc, ip), _f(b, loc, ip)],
            "mul.rn.f32 $0, $1, $2;",
            "=f,f,f",
            False,
            loc,
            ip,
        )
    )


@dsl_user_op
def div_rn(a, b, *, loc=None, ip=None) -> Float32:
    return Float32(
        _asm(
            T.f32(),
            [_f(a, loc, ip), _f(b, loc, ip)],
            "div.rn.f32 $0, $1, $2;",
            "=f,f,f",
            False,
            loc,
            ip,
        )
    )


@dsl_user_op
def fast_expf(x, *, loc=None, ip=None) -> Float32:
    """``__expf`` as libdevice ``__nv_fast_expf`` without the FTZ reflect: ``ex2.approx.f32(x * log2e)``."""
    return Float32(
        _asm(
            T.f32(),
            [_f(x, loc, ip)],
            "{\n\t.reg .f32 t;\n\tmul.rn.f32 t, $1, 0f3FB8AA3B;\n\tex2.approx.f32 $0, t;\n\t}\n",
            "=f,f",
            False,
            loc,
            ip,
        )
    )


@dsl_user_op
def fixed_of(x, e, *, loc=None, ip=None) -> Int64:
    """Bin value in units of 2^-45. ``floor(x * 2^(max(e, 1) - 105))`` for a u64 ``x`` (PTX shifts clamp at 64)."""
    return Int64(
        _asm(
            T.i64(),
            [_l(x, loc, ip), _i(e, loc, ip)],
            "{\n\t.reg .s32 ee, nn;\n\t.reg .pred p;\n\t.reg .b64 a, b;\n\t"
            "max.s32 ee, $2, 1;\n\tsub.s32 ee, ee, 105;\n\tsetp.ge.s32 p, ee, 0;\n\tneg.s32 nn, ee;\n\t"
            "shl.b64 a, $1, ee;\n\tshr.u64 b, $1, nn;\n\tselp.b64 $0, a, b, p;\n\t}\n",
            "=l,l,r",
            False,
            loc,
            ip,
        )
    )


@dsl_user_op
def fixed_target(x, *, loc=None, ip=None) -> Int64:
    """``floor(x * 2^45)`` for a non-negative float32 ``x``, from its bits (exact)."""
    return Int64(
        _asm(
            T.i64(),
            [_f(x, loc, ip)],
            "{\n\t.reg .b32 k, m, e, nn;\n\t.reg .pred p, q;\n\t.reg .b64 mm, a, b;\n\t"
            "mov.b32 k, $1;\n\tshr.u32 e, k, 23;\n\tand.b32 m, k, 0x7FFFFF;\n\tsetp.gt.s32 q, e, 0;\n\t"
            "@q or.b32 m, m, 0x800000;\n\tcvt.u64.u32 mm, m;\n\t"
            "max.s32 e, e, 1;\n\tsub.s32 e, e, 105;\n\tsetp.ge.s32 p, e, 0;\n\tneg.s32 nn, e;\n\t"
            "shl.b64 a, mm, e;\n\tshr.u64 b, mm, nn;\n\tselp.b64 $0, a, b, p;\n\t}\n",
            "=l,f",
            False,
            loc,
            ip,
        )
    )


@dsl_user_op
def f32_of_fixed(x, *, loc=None, ip=None) -> Float32:
    """``RN_f32(x) * 2^-45`` for a u64 ``x`` (``cvt.rn.f32.u64``, then an exact power-of-two scale)."""
    return Float32(
        _asm(
            T.f32(),
            [_l(x, loc, ip)],
            "{\n\t.reg .f32 a;\n\tcvt.rn.f32.u64 a, $1;\n\tmul.rn.f32 $0, a, 0f29000000;\n\t}\n",
            "=f,l",
            False,
            loc,
            ip,
        )
    )


@dsl_user_op
def shfl_down_b64(x, d, *, loc=None, ip=None) -> Int64:
    return Int64(
        _asm(
            T.i64(),
            [_l(x, loc, ip), _i(d, loc, ip)],
            "{\n\t.reg .b32 lo, hi;\n\tmov.b64 {lo, hi}, $1;\n\t"
            "shfl.sync.down.b32 lo, lo, $2, 31, -1;\n\tshfl.sync.down.b32 hi, hi, $2, 31, -1;\n\t"
            "mov.b64 $0, {lo, hi};\n\t}\n",
            "=l,l,r",
            True,
            loc,
            ip,
        )
    )


@dsl_user_op
def f32_bits(x, *, loc=None, ip=None) -> Int32:
    return Int32(_asm(T.i32(), [_f(x, loc, ip)], "mov.b32 $0, $1;", "=r,f", False, loc, ip))


@dsl_user_op
def bits_f32(x, *, loc=None, ip=None) -> Float32:
    return Float32(_asm(T.f32(), [_i(x, loc, ip)], "mov.b32 $0, $1;", "=f,r", False, loc, ip))


@dsl_user_op
def u32_to_f32_rn(x, *, loc=None, ip=None) -> Float32:
    return Float32(
        _asm(T.f32(), [_i(x, loc, ip)], "cvt.rn.f32.u32 $0, $1;", "=f,r", False, loc, ip)
    )


@dsl_user_op
def mulhi_u32(a, b, *, loc=None, ip=None) -> Int32:
    return Int32(
        _asm(
            T.i32(),
            [_i(a, loc, ip), _i(b, loc, ip)],
            "mul.hi.u32 $0, $1, $2;",
            "=r,r,r",
            False,
            loc,
            ip,
        )
    )


@dsl_user_op
def mullo_u32(a, b, *, loc=None, ip=None) -> Int32:
    return Int32(
        _asm(
            T.i32(),
            [_i(a, loc, ip), _i(b, loc, ip)],
            "mul.lo.u32 $0, $1, $2;",
            "=r,r,r",
            False,
            loc,
            ip,
        )
    )


@dsl_user_op
def xor_u32(a, b, *, loc=None, ip=None) -> Int32:
    return Int32(
        _asm(
            T.i32(),
            [_i(a, loc, ip), _i(b, loc, ip)],
            "xor.b32 $0, $1, $2;",
            "=r,r,r",
            False,
            loc,
            ip,
        )
    )


@dsl_user_op
def add_u32(a, b, *, loc=None, ip=None) -> Int32:
    return Int32(
        _asm(
            T.i32(),
            [_i(a, loc, ip), _i(b, loc, ip)],
            "add.u32 $0, $1, $2;",
            "=r,r,r",
            False,
            loc,
            ip,
        )
    )


@dsl_user_op
def shfl_xor_b32(x, d, *, loc=None, ip=None) -> Int32:
    return Int32(
        _asm(
            T.i32(),
            [_i(x, loc, ip), _i(d, loc, ip)],
            "shfl.sync.bfly.b32 $0, $1, $2, 31, -1;",
            "=r,r,r",
            True,
            loc,
            ip,
        )
    )


@dsl_user_op
def shfl_up_b32(x, d, *, loc=None, ip=None) -> Int32:
    return Int32(
        _asm(
            T.i32(),
            [_i(x, loc, ip), _i(d, loc, ip)],
            "shfl.sync.up.b32 $0, $1, $2, 0, -1;",
            "=r,r,r",
            True,
            loc,
            ip,
        )
    )


@dsl_user_op
def shfl_idx_b32(x, src, *, loc=None, ip=None) -> Int32:
    return Int32(
        _asm(
            T.i32(),
            [_i(x, loc, ip), _i(src, loc, ip)],
            "shfl.sync.idx.b32 $0, $1, $2, 31, -1;",
            "=r,r,r",
            True,
            loc,
            ip,
        )
    )


@dsl_user_op
def ld_g_v4f32(addr, *, loc=None, ip=None):
    out = _asm(
        llvm.StructType.get_literal([T.f32()] * 4),
        [_l(addr, loc, ip)],
        "ld.global.v4.f32 {$0, $1, $2, $3}, [$4];",
        "=f,=f,=f,=f,l",
        True,
        loc,
        ip,
    )
    return _unpack(out, T.f32(), 4, Float32, loc, ip)


@dsl_user_op
def ld_g_v2b32(addr, *, loc=None, ip=None):
    out = _asm(
        llvm.StructType.get_literal([T.i32()] * 2),
        [_l(addr, loc, ip)],
        "ld.global.v2.b32 {$0, $1}, [$2];",
        "=r,=r,l",
        True,
        loc,
        ip,
    )
    return _unpack(out, T.i32(), 2, Int32, loc, ip)


@dsl_user_op
def ld_g_v4b32(addr, *, loc=None, ip=None):
    out = _asm(
        llvm.StructType.get_literal([T.i32()] * 4),
        [_l(addr, loc, ip)],
        "ld.global.v4.b32 {$0, $1, $2, $3}, [$4];",
        "=r,=r,=r,=r,l",
        True,
        loc,
        ip,
    )
    return _unpack(out, T.i32(), 4, Int32, loc, ip)


@dsl_user_op
def ld_g_f32(addr, *, loc=None, ip=None) -> Float32:
    return Float32(
        _asm(T.f32(), [_l(addr, loc, ip)], "ld.global.f32 $0, [$1];", "=f,l", True, loc, ip)
    )


@dsl_user_op
def ld_g_s32(addr, *, loc=None, ip=None) -> Int32:
    return Int32(
        _asm(T.i32(), [_l(addr, loc, ip)], "ld.global.s32 $0, [$1];", "=r,l", True, loc, ip)
    )


@dsl_user_op
def ld_g_s64(addr, *, loc=None, ip=None) -> Int64:
    return Int64(
        _asm(T.i64(), [_l(addr, loc, ip)], "ld.global.s64 $0, [$1];", "=l,l", True, loc, ip)
    )


@dsl_user_op
def st_g_v4f32(addr, a, b, c, d, *, loc=None, ip=None) -> None:
    _asm(
        None,
        [_l(addr, loc, ip), _f(a, loc, ip), _f(b, loc, ip), _f(c, loc, ip), _f(d, loc, ip)],
        "st.global.v4.f32 [$0], {$1, $2, $3, $4};",
        "l,f,f,f,f",
        True,
        loc,
        ip,
    )


@dsl_user_op
def st_g_v4b32(addr, a, b, c, d, *, loc=None, ip=None) -> None:
    _asm(
        None,
        [_l(addr, loc, ip), _i(a, loc, ip), _i(b, loc, ip), _i(c, loc, ip), _i(d, loc, ip)],
        "st.global.v4.b32 [$0], {$1, $2, $3, $4};",
        "l,r,r,r,r",
        True,
        loc,
        ip,
    )


@dsl_user_op
def st_g_s32(addr, v, *, loc=None, ip=None) -> None:
    _asm(None, [_l(addr, loc, ip), _i(v, loc, ip)], "st.global.s32 [$0], $1;", "l,r", True, loc, ip)


@dsl_user_op
def st_s_v4f32(addr, a, b, c, d, *, loc=None, ip=None) -> None:
    _asm(
        None,
        [_i(addr, loc, ip), _f(a, loc, ip), _f(b, loc, ip), _f(c, loc, ip), _f(d, loc, ip)],
        "st.shared.v4.f32 [$0], {$1, $2, $3, $4};",
        "r,f,f,f,f",
        True,
        loc,
        ip,
    )


@dsl_user_op
def ld_s_v4f32(addr, *, loc=None, ip=None):
    out = _asm(
        llvm.StructType.get_literal([T.f32()] * 4),
        [_i(addr, loc, ip)],
        "ld.shared.v4.f32 {$0, $1, $2, $3}, [$4];",
        "=f,=f,=f,=f,r",
        True,
        loc,
        ip,
    )
    return _unpack(out, T.f32(), 4, Float32, loc, ip)


@dsl_user_op
def st_s_f32(addr, v, *, loc=None, ip=None) -> None:
    _asm(None, [_i(addr, loc, ip), _f(v, loc, ip)], "st.shared.f32 [$0], $1;", "r,f", True, loc, ip)


@dsl_user_op
def ld_s_f32(addr, *, loc=None, ip=None) -> Float32:
    return Float32(
        _asm(T.f32(), [_i(addr, loc, ip)], "ld.shared.f32 $0, [$1];", "=f,r", True, loc, ip)
    )


@dsl_user_op
def st_s_s32(addr, v, *, loc=None, ip=None) -> None:
    _asm(None, [_i(addr, loc, ip), _i(v, loc, ip)], "st.shared.s32 [$0], $1;", "r,r", True, loc, ip)


@dsl_user_op
def ld_s_s32(addr, *, loc=None, ip=None) -> Int32:
    return Int32(
        _asm(T.i32(), [_i(addr, loc, ip)], "ld.shared.s32 $0, [$1];", "=r,r", True, loc, ip)
    )


@dsl_user_op
def st_s_u64(addr, v, *, loc=None, ip=None) -> None:
    _asm(None, [_i(addr, loc, ip), _l(v, loc, ip)], "st.shared.u64 [$0], $1;", "r,l", True, loc, ip)


@dsl_user_op
def ld_s_u64(addr, *, loc=None, ip=None) -> Int64:
    return Int64(
        _asm(T.i64(), [_i(addr, loc, ip)], "ld.shared.u64 $0, [$1];", "=l,r", True, loc, ip)
    )


@dsl_user_op
def atom_s_min_s32(addr, v, *, loc=None, ip=None) -> None:
    _asm(
        None,
        [_i(addr, loc, ip), _i(v, loc, ip)],
        "red.shared.min.s32 [$0], $1;",
        "r,r",
        True,
        loc,
        ip,
    )


@dsl_user_op
def atom_s_max_s32(addr, v, *, loc=None, ip=None) -> None:
    _asm(
        None,
        [_i(addr, loc, ip), _i(v, loc, ip)],
        "red.shared.max.s32 [$0], $1;",
        "r,r",
        True,
        loc,
        ip,
    )


@dsl_user_op
def mapa(addr, rank, *, loc=None, ip=None) -> Int32:
    """This CTA's shared address ``addr`` in CTA ``rank`` of the cluster (``mapa.shared::cluster``)."""
    return Int32(
        _asm(
            T.i32(),
            [_i(addr, loc, ip), _i(rank, loc, ip)],
            "mapa.shared::cluster.u32 $0, $1, $2;",
            "=r,r,r",
            False,
            loc,
            ip,
        )
    )


@dsl_user_op
def ld_c_f32(addr, *, loc=None, ip=None) -> Float32:
    return Float32(
        _asm(
            T.f32(), [_i(addr, loc, ip)], "ld.shared::cluster.f32 $0, [$1];", "=f,r", True, loc, ip
        )
    )


@dsl_user_op
def ld_c_s32(addr, *, loc=None, ip=None) -> Int32:
    return Int32(
        _asm(
            T.i32(), [_i(addr, loc, ip)], "ld.shared::cluster.s32 $0, [$1];", "=r,r", True, loc, ip
        )
    )


@dsl_user_op
def ld_c_v2f32(addr, *, loc=None, ip=None):
    out = _asm(
        llvm.StructType.get_literal([T.f32()] * 2),
        [_i(addr, loc, ip)],
        "ld.shared::cluster.v2.f32 {$0, $1}, [$2];",
        "=f,=f,r",
        True,
        loc,
        ip,
    )
    return _unpack(out, T.f32(), 2, Float32, loc, ip)


@dsl_user_op
def ld_c_v4f32(addr, *, loc=None, ip=None):
    out = _asm(
        llvm.StructType.get_literal([T.f32()] * 4),
        [_i(addr, loc, ip)],
        "ld.shared::cluster.v4.f32 {$0, $1, $2, $3}, [$4];",
        "=f,=f,=f,=f,r",
        True,
        loc,
        ip,
    )
    return _unpack(out, T.f32(), 4, Float32, loc, ip)


@dsl_user_op
def cluster_sync(*, loc=None, ip=None) -> None:
    """Every thread of every CTA: release this CTA's shared-memory writes, wait for the whole cluster."""
    _asm(
        None,
        [],
        "barrier.cluster.arrive.release.aligned;\n\tbarrier.cluster.wait.acquire.aligned;",
        "",
        True,
        loc,
        ip,
    )


@dsl_user_op
def cta_sync(*, loc=None, ip=None) -> None:
    _asm(None, [], "bar.sync 0;", "", True, loc, ip)


@dsl_user_op
def cluster_ctarank(*, loc=None, ip=None) -> Int32:
    return Int32(_asm(T.i32(), [], "mov.u32 $0, %cluster_ctarank;", "=r", False, loc, ip))


@dsl_user_op
def cluster_id_x(*, loc=None, ip=None) -> Int32:
    return Int32(_asm(T.i32(), [], "mov.u32 $0, %clusterid.x;", "=r", False, loc, ip))


@dsl_user_op
def griddep_wait(*, loc=None, ip=None) -> None:
    _asm(None, [], "griddepcontrol.wait;", "", True, loc, ip)


@dsl_user_op
def griddep_launch(*, loc=None, ip=None) -> None:
    _asm(None, [], "griddepcontrol.launch_dependents;", "", True, loc, ip)


@dsl_user_op
def st_c_s32(addr, v, *, loc=None, ip=None) -> None:
    _asm(
        None,
        [_i(addr, loc, ip), _i(v, loc, ip)],
        "st.shared::cluster.s32 [$0], $1;",
        "r,r",
        True,
        loc,
        ip,
    )


@dsl_user_op
def st_c_u64(addr, v, *, loc=None, ip=None) -> None:
    _asm(
        None,
        [_i(addr, loc, ip), _l(v, loc, ip)],
        "st.shared::cluster.u64 [$0], $1;",
        "r,l",
        True,
        loc,
        ip,
    )


@dsl_user_op
def atom_s_add_u32(addr, v, *, loc=None, ip=None) -> None:
    _asm(
        None,
        [_i(addr, loc, ip), _i(v, loc, ip)],
        "red.shared.add.u32 [$0], $1;",
        "r,r",
        True,
        loc,
        ip,
    )


@dsl_user_op
def red_c_add_u32(addr, v, *, loc=None, ip=None) -> None:
    _asm(
        None,
        [_i(addr, loc, ip), _i(v, loc, ip)],
        "red.shared::cluster.add.u32 [$0], $1;",
        "r,r",
        True,
        loc,
        ip,
    )


@dsl_user_op
def st_s_v4b32(addr, a, b, c, d, *, loc=None, ip=None) -> None:
    _asm(
        None,
        [_i(addr, loc, ip), _i(a, loc, ip), _i(b, loc, ip), _i(c, loc, ip), _i(d, loc, ip)],
        "st.shared.v4.b32 [$0], {$1, $2, $3, $4};",
        "r,r,r,r,r",
        True,
        loc,
        ip,
    )


@dsl_user_op
def ld_s_v4b32(addr, *, loc=None, ip=None):
    out = _asm(
        llvm.StructType.get_literal([T.i32()] * 4),
        [_i(addr, loc, ip)],
        "ld.shared.v4.b32 {$0, $1, $2, $3}, [$4];",
        "=r,=r,=r,=r,r",
        True,
        loc,
        ip,
    )
    return _unpack(out, T.i32(), 4, Int32, loc, ip)


@dsl_user_op
def vote_any(pred, *, loc=None, ip=None) -> Int32:
    """1 if any lane of the warp has ``pred`` != 0 (``vote.sync.any.pred``)."""
    return Int32(
        _asm(
            T.i32(),
            [_i(pred, loc, ip)],
            "{\n\t.reg .pred p, q;\n\tsetp.ne.s32 p, $1, 0;\n\tvote.sync.any.pred q, p, -1;\n\t"
            "selp.s32 $0, 1, 0, q;\n\t}\n",
            "=r,r",
            True,
            loc,
            ip,
        )
    )


@dsl_user_op
def sel_s32(c, a, b, *, loc=None, ip=None) -> Int32:
    """c != 0 ? a : b (branch-free)."""
    return Int32(
        _asm(
            T.i32(),
            [_i(c, loc, ip), _i(a, loc, ip), _i(b, loc, ip)],
            "{\n\t.reg .pred p;\n\tsetp.ne.s32 p, $1, 0;\n\tselp.b32 $0, $2, $3, p;\n\t}\n",
            "=r,r,r,r",
            False,
            loc,
            ip,
        )
    )


def _poll_text(n: int, stride: int) -> str:
    loads = "".join(
        f"ld.volatile.global.v2.b32 {{${2 * m}, ${2 * m + 1}}}, [${2 * n + 1}+{stride * m}];\n\t"
        for m in range(n)
    )
    chk = "".join(
        f"setp.eq.b32 p, ${2 * m}, 0xFFFFFFFF;\n\t"
        f"setp.eq.or.b32 p, ${2 * m + 1}, 0xFFFFFFFF, p;\n\tselp.b32 e, 1, 0, p;\n\tor.b32 bad, bad, e;\n\t"
        for m in range(n)
    )
    return (
        "{\n\t.reg .pred p, q;\n\t.reg .u64 t0, t1;\n\t.reg .b32 bad, e;\n\t"
        "mov.u64 t0, %globaltimer;\n"
        "MARKOV_BPOLL:\n\t" + loads + "mov.b32 bad, 0;\n\t" + chk + "setp.eq.b32 p, bad, 0;\n\t"
        "@p bra MARKOV_BDONE;\n\t"
        "mov.u64 t1, %globaltimer;\n\t"
        "sub.u64 t1, t1, t0;\n\t"
        f"setp.lt.u64 q, t1, ${2 * n + 2};\n\t"
        "@q bra MARKOV_BPOLL;\n"
        "MARKOV_BDONE:\n\t"
        f"selp.s32 ${2 * n}, 1, 0, p;\n\t}}"
    )


@dsl_user_op
def poll_bias(addr, timeout_ns, n: int, stride: int, *, loc=None, ip=None):
    """Spin on ``n`` 8-byte Lamport entries at ``addr + stride * m`` until no 32-bit word is the 0xFFFFFFFF sentinel
    (or ``timeout_ns``); returns the ``2 n`` words and an ok flag. ld.volatile: served from L2, where peers' stores
    land."""
    out = _asm(
        llvm.StructType.get_literal([T.i32()] * (2 * n + 1)),
        [_l(addr, loc, ip), _l(timeout_ns, loc, ip)],
        _poll_text(n, stride),
        ",".join(["=r"] * (2 * n + 1)) + ",l,l,~{memory}",
        True,
        loc,
        ip,
    )
    return tuple(
        Int32(llvm.extractvalue(T.i32(), out, [i], loc=loc, ip=ip)) for i in range(2 * n + 1)
    )


@dsl_user_op
def reset_bias(addr, n: int, stride: int, *, loc=None, ip=None) -> None:
    """Store the sentinel back into the ``n`` entries ``poll_bias`` read."""
    text = (
        "{\n\t.reg .b32 s;\n\tmov.b32 s, 0xFFFFFFFF;\n\t"
        + "".join(f"st.global.v2.b32 [$0+{stride * m}], {{s, s}};\n\t" for m in range(n))
        + "}"
    )
    _asm(None, [_l(addr, loc, ip)], text, "l,~{memory}", True, loc, ip)


@dsl_user_op
def poll_flag(addr, tag, timeout_ns, *, loc=None, ip=None):
    """Spin (ld.acquire.gpu) on the 64-bit flag word until its high half is ``tag``; returns (low half, ok)."""
    out = _asm(
        llvm.StructType.get_literal([T.i32()] * 2),
        [_l(addr, loc, ip), _i(tag, loc, ip), _l(timeout_ns, loc, ip)],
        "{\n\t.reg .pred p, q;\n\t.reg .u64 t0, t1, w;\n\t.reg .b32 lo, hi;\n\t"
        "mov.u64 t0, %globaltimer;\n"
        "MARKOV_FPOLL:\n\t"
        "ld.acquire.gpu.global.b64 w, [$2];\n\t"
        "mov.b64 {lo, hi}, w;\n\t"
        "setp.eq.b32 p, hi, $3;\n\t"
        "@p bra MARKOV_FDONE;\n\t"
        "mov.u64 t1, %globaltimer;\n\t"
        "sub.u64 t1, t1, t0;\n\t"
        "setp.lt.u64 q, t1, $4;\n\t"
        "@q bra MARKOV_FPOLL;\n"
        "MARKOV_FDONE:\n\t"
        "mov.b32 $0, lo;\n\t"
        "selp.s32 $1, 1, 0, p;\n\t}",
        "=r,=r,l,r,l,~{memory}",
        True,
        loc,
        ip,
    )
    return tuple(Int32(llvm.extractvalue(T.i32(), out, [i], loc=loc, ip=ip)) for i in range(2))


@dsl_user_op
def st_release_flag(addr, tag, token, *, loc=None, ip=None) -> None:
    _asm(
        None,
        [_l(addr, loc, ip), _i(token, loc, ip), _i(tag, loc, ip)],
        "{\n\t.reg .b64 w;\n\tmov.b64 w, {$1, $2};\n\tst.release.gpu.global.b64 [$0], w;\n\t}",
        "l,r,r,~{memory}",
        True,
        loc,
        ip,
    )


@dsl_user_op
def ld_relaxed_s32(addr, *, loc=None, ip=None) -> Int32:
    return Int32(
        _asm(
            T.i32(),
            [_l(addr, loc, ip)],
            "ld.relaxed.gpu.global.s32 $0, [$1];",
            "=r,l,~{memory}",
            True,
            loc,
            ip,
        )
    )


@dsl_user_op
def atom_add_acq_rel(addr, v, *, loc=None, ip=None) -> Int32:
    return Int32(
        _asm(
            T.i32(),
            [_l(addr, loc, ip), _i(v, loc, ip)],
            "atom.acq_rel.gpu.global.add.s32 $0, [$1], $2;",
            "=r,l,r,~{memory}",
            True,
            loc,
            ip,
        )
    )


@dsl_user_op
def st_relaxed_s32(addr, v, *, loc=None, ip=None) -> None:
    _asm(
        None,
        [_l(addr, loc, ip), _i(v, loc, ip)],
        "st.relaxed.gpu.global.s32 [$0], $1;",
        "l,r,~{memory}",
        True,
        loc,
        ip,
    )


@dsl_user_op
def trap(*, loc=None, ip=None) -> None:
    _asm(None, [], "trap;", "", True, loc, ip)


@dsl_user_op
def ld_nc_v4b32(addr, *, loc=None, ip=None):
    out = _asm(
        llvm.StructType.get_literal([T.i32()] * 4),
        [_l(addr, loc, ip)],
        "ld.global.nc.v4.b32 {$0, $1, $2, $3}, [$4];",
        "=r,=r,=r,=r,l",
        True,
        loc,
        ip,
    )
    return tuple(Int32(llvm.extractvalue(T.i32(), out, [i], loc=loc, ip=ip)) for i in range(4))


@dsl_user_op
def st_vol_v4b32(addr, a, b, c, d, *, loc=None, ip=None) -> None:
    _asm(
        None,
        [_l(addr, loc, ip), _i(a, loc, ip), _i(b, loc, ip), _i(c, loc, ip), _i(d, loc, ip)],
        "st.volatile.global.v4.b32 [$0], {$1, $2, $3, $4};",
        "l,r,r,r,r,~{memory}",
        True,
        loc,
        ip,
    )


@dsl_user_op
def st_s_bf16_rn(addr, v, *, loc=None, ip=None) -> None:
    """``bf16_rn(v)`` -> 2 bytes of shared memory (cvt.rn.bf16.f32: NaN -> 0x7FFF)."""
    _asm(
        None,
        [_i(addr, loc, ip), Float32(v).ir_value(loc=loc, ip=ip)],
        "{\n\t.reg .b16 h;\n\tcvt.rn.bf16.f32 h, $1;\n\tst.shared.b16 [$0], h;\n\t}",
        "r,f,~{memory}",
        True,
        loc,
        ip,
    )


@dsl_user_op
def mbar_init(addr, count, *, loc=None, ip=None) -> None:
    _asm(
        None,
        [_i(addr, loc, ip), _i(count, loc, ip)],
        "mbarrier.init.shared::cta.b64 [$0], $1;",
        "r,r,~{memory}",
        True,
        loc,
        ip,
    )


@dsl_user_op
def mbar_init_fence(*, loc=None, ip=None) -> None:
    _asm(None, [], "fence.mbarrier_init.release.cluster;", "~{memory}", True, loc, ip)


@dsl_user_op
def bulk_load(dst_smem, src_gmem, nbytes, mbar, *, loc=None, ip=None) -> None:
    """expect_tx(nbytes) + one 1D bulk copy global -> this CTA's shared memory completing on ``mbar``."""
    _asm(
        None,
        [_i(dst_smem, loc, ip), _l(src_gmem, loc, ip), _i(nbytes, loc, ip), _i(mbar, loc, ip)],
        "mbarrier.arrive.expect_tx.shared::cta.b64 _, [$3], $2;\n\t"
        "cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes [$0], [$1], $2, [$3];",
        "r,l,r,r,~{memory}",
        True,
        loc,
        ip,
    )


@dsl_user_op
def mbar_wait(addr, parity, *, loc=None, ip=None) -> None:
    _asm(
        None,
        [_i(addr, loc, ip), _i(parity, loc, ip)],
        "{\n\t.reg .pred p;\n"
        "MARKOV_MBW:\n\t"
        "mbarrier.try_wait.parity.shared::cta.b64 p, [$0], $1;\n\t"
        "@!p bra MARKOV_MBW;\n\t}",
        "r,r,~{memory}",
        True,
        loc,
        ip,
    )
