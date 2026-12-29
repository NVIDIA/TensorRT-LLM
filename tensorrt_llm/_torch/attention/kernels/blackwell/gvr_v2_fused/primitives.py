# Copyright (c) 2026, NVIDIA CORPORATION. All rights reserved.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Clean-room low-level PTX and CuTe DSL primitives for SM100 GVR V2 prefill."""

from __future__ import annotations

import cutlass
import cutlass.cute as cute
from cutlass._mlir import ir
from cutlass._mlir.dialects import llvm, nvvm
from cutlass.cutlass_dsl import dsl_user_op


class FixedStage:
    """Static stage descriptor for 2-stage ring buffers."""

    __slots__ = ("index", "phase")

    def __init__(self, index: int, phase) -> None:
        self.index = cutlass.Int32(index)
        self.phase = phase


@dsl_user_op
def subset_barrier(*, barrier_id, number_of_threads, loc=None, ip=None):
    """Named CTA barrier for warp-specialized producer/consumer groups."""
    bid = cutlass.Int32(barrier_id).ir_value(loc=loc, ip=ip)
    count = cutlass.Int32(number_of_threads).ir_value(loc=loc, ip=ip)
    nvvm.barrier_cta_sync(bid, thread_count=count, aligned=False, loc=loc, ip=ip)


@dsl_user_op
def get_lt_mask(*, loc=None, ip=None):
    return cutlass.Uint32(
        llvm.inline_asm(
            ir.IntegerType.get_signless(32),
            [],
            "mov.u32 $0, %lanemask_lt;",
            "=r",
            has_side_effects=False,
            loc=loc,
            ip=ip,
        )
    )


@dsl_user_op
def get_eq_mask(*, loc=None, ip=None):
    return cutlass.Uint32(
        llvm.inline_asm(
            ir.IntegerType.get_signless(32),
            [],
            "mov.u32 $0, %lanemask_eq;",
            "=r",
            has_side_effects=False,
            loc=loc,
            ip=ip,
        )
    )


@dsl_user_op
def popc32(x: cutlass.Uint32, *, loc=None, ip=None):
    return cutlass.Int32(
        llvm.inline_asm(
            ir.IntegerType.get_signless(32),
            [cutlass.Uint32(x).ir_value(loc=loc, ip=ip)],
            "popc.b32 $0, $1;",
            "=r,r",
            has_side_effects=False,
            loc=loc,
            ip=ip,
        )
    )


@dsl_user_op
def clz32(x: cutlass.Uint32, *, loc=None, ip=None):
    return cutlass.Int32(
        llvm.inline_asm(
            ir.IntegerType.get_signless(32),
            [cutlass.Uint32(x).ir_value(loc=loc, ip=ip)],
            "clz.b32 $0, $1;",
            "=r,r",
            has_side_effects=False,
            loc=loc,
            ip=ip,
        )
    )


@dsl_user_op
def f32_to_u32(x: cutlass.Float32, *, loc=None, ip=None):
    return cutlass.Uint32(
        llvm.inline_asm(
            ir.IntegerType.get_signless(32),
            [cutlass.Float32(x).ir_value(loc=loc, ip=ip)],
            "mov.b32 $0, $1;",
            "=r,f",
            has_side_effects=False,
            loc=loc,
            ip=ip,
        )
    )


@dsl_user_op
def u32_to_f32(x: cutlass.Uint32, *, loc=None, ip=None):
    return cutlass.Float32(
        llvm.inline_asm(
            ir.F32Type.get(),
            [cutlass.Uint32(x).ir_value(loc=loc, ip=ip)],
            "mov.b32 $0, $1;",
            "=f,r",
            has_side_effects=False,
            loc=loc,
            ip=ip,
        )
    )


@dsl_user_op
def f32_to_ord32_exact(x: cutlass.Float32, *, loc=None, ip=None):
    """Order-preserving IEEE-754 float32 -> uint32 mapping matching CUDA top-k semantics.

    Canonicalizes -0.0 to +0.0 and maps NaN to 0xFFFFFFFF (top-most, consistent with
    exact CUDA comparator), +Inf to 0xFF800000, -Inf to 0x007FFFFF.
    """
    return cutlass.Uint32(
        llvm.inline_asm(
            ir.IntegerType.get_signless(32),
            [cutlass.Float32(x).ir_value(loc=loc, ip=ip)],
            "{\n"
            "  .reg .b32 b, abs_b, mask, ord;\n"
            "  .reg .pred is_nan, is_neg, is_nz;\n"
            "  mov.b32 b, $1;\n"
            "  and.b32 abs_b, b, 0x7fffffff;\n"
            "  setp.gt.u32 is_nan, abs_b, 0x7f800000;\n"
            "  setp.eq.u32 is_nz, b, 0x80000000;\n"
            "  selp.b32 b, 0, b, is_nz;\n"
            "  setp.lt.s32 is_neg, b, 0;\n"
            "  selp.b32 mask, 0xffffffff, 0x80000000, is_neg;\n"
            "  xor.b32 ord, b, mask;\n"
            "  selp.b32 $0, 0xffffffff, ord, is_nan;\n"
            "}",
            "=r,f",
            has_side_effects=False,
            loc=loc,
            ip=ip,
        )
    )


@dsl_user_op
def sqrt_approx_f32(x: cutlass.Float32, *, loc=None, ip=None):
    return cutlass.Float32(
        llvm.inline_asm(
            ir.F32Type.get(),
            [cutlass.Float32(x).ir_value(loc=loc, ip=ip)],
            "sqrt.approx.f32 $0, $1;",
            "=f,f",
            has_side_effects=False,
            loc=loc,
            ip=ip,
        )
    )


@dsl_user_op
def u32_gt(a: cutlass.Uint32, b: cutlass.Uint32, *, loc=None, ip=None):
    return cutlass.Boolean(
        llvm.inline_asm(
            ir.IntegerType.get_signless(1),
            [
                cutlass.Uint32(a).ir_value(loc=loc, ip=ip),
                cutlass.Uint32(b).ir_value(loc=loc, ip=ip),
            ],
            "setp.gt.u32 $0, $1, $2;",
            "=b,r,r",
            has_side_effects=False,
            loc=loc,
            ip=ip,
        )
    )


@dsl_user_op
def u32_lt(a: cutlass.Uint32, b: cutlass.Uint32, *, loc=None, ip=None):
    return cutlass.Boolean(
        llvm.inline_asm(
            ir.IntegerType.get_signless(1),
            [
                cutlass.Uint32(a).ir_value(loc=loc, ip=ip),
                cutlass.Uint32(b).ir_value(loc=loc, ip=ip),
            ],
            "setp.lt.u32 $0, $1, $2;",
            "=b,r,r",
            has_side_effects=False,
            loc=loc,
            ip=ip,
        )
    )


@dsl_user_op
def f32_to_ord32_nan_low(x: cutlass.Float32, *, loc=None, ip=None):
    """Order-preserving IEEE-754 float32 -> uint32 with NaN ordered lowest (0x00000000)."""
    return cutlass.Uint32(
        llvm.inline_asm(
            ir.IntegerType.get_signless(32),
            [cutlass.Float32(x).ir_value(loc=loc, ip=ip)],
            "{\n"
            "  .reg .b32 b, abs_b, mask, ord;\n"
            "  .reg .pred is_nan, is_neg, is_nz;\n"
            "  mov.b32 b, $1;\n"
            "  and.b32 abs_b, b, 0x7fffffff;\n"
            "  setp.gt.u32 is_nan, abs_b, 0x7f800000;\n"
            "  setp.eq.u32 is_nz, b, 0x80000000;\n"
            "  selp.b32 b, 0, b, is_nz;\n"
            "  setp.lt.s32 is_neg, b, 0;\n"
            "  selp.b32 mask, 0xffffffff, 0x80000000, is_neg;\n"
            "  xor.b32 ord, b, mask;\n"
            "  selp.b32 $0, 0, ord, is_nan;\n"
            "}",
            "=r,f",
            has_side_effects=False,
            loc=loc,
            ip=ip,
        )
    )


@dsl_user_op
def relu_f32_keep_nan(x: cutlass.Float32, *, loc=None, ip=None):
    """IEEE ReLU(x) that preserves NaN (maps x < 0 -> 0.0, NaN -> NaN)."""
    return cutlass.Float32(
        llvm.inline_asm(
            ir.F32Type.get(),
            [cutlass.Float32(x).ir_value(loc=loc, ip=ip)],
            "{\n"
            "  .reg .pred is_lt;\n"
            "  setp.lt.f32 is_lt, $1, 0f00000000;\n"
            "  selp.f32 $0, 0f00000000, $1, is_lt;\n"
            "}",
            "=f,f",
            has_side_effects=False,
            loc=loc,
            ip=ip,
        )
    )


@dsl_user_op
def pdl_launch_dependents(*, loc=None, ip=None):
    llvm.inline_asm(
        None,
        [],
        "griddepcontrol.launch_dependents;",
        "~{memory}",
        has_side_effects=True,
        loc=loc,
        ip=ip,
    )


@dsl_user_op
def pdl_wait(*, loc=None, ip=None):
    llvm.inline_asm(
        None,
        [],
        "griddepcontrol.wait;",
        "~{memory}",
        has_side_effects=True,
        loc=loc,
        ip=ip,
    )


@dsl_user_op
def cvt_rp_f16_bits(x: cutlass.Float32, *, loc=None, ip=None):
    """Round-up (+inf) float32 -> IEEE FP16 raw 16-bit pattern in low bits of Uint32."""
    return cutlass.Uint32(
        llvm.inline_asm(
            ir.IntegerType.get_signless(32),
            [cutlass.Float32(x).ir_value(loc=loc, ip=ip)],
            "{ .reg .b16 h; cvt.rp.f16.f32 h, $1; cvt.u32.u16 $0, h; }",
            "=r,f",
            has_side_effects=False,
            loc=loc,
            ip=ip,
        )
    )


@dsl_user_op
def cvt_rm_f16_bits(x: cutlass.Float32, *, loc=None, ip=None):
    """Round-down (-inf) float32 -> IEEE FP16 raw 16-bit pattern in low bits of Uint32."""
    return cutlass.Uint32(
        llvm.inline_asm(
            ir.IntegerType.get_signless(32),
            [cutlass.Float32(x).ir_value(loc=loc, ip=ip)],
            "{ .reg .b16 h; cvt.rm.f16.f32 h, $1; cvt.u32.u16 $0, h; }",
            "=r,f",
            has_side_effects=False,
            loc=loc,
            ip=ip,
        )
    )


@dsl_user_op
def f2fp_relu(f_lo: cutlass.Float32, f_hi: cutlass.Float32, *, loc=None, ip=None):
    """Convert two FP32 values to packed FP16x2 with ReLU clamp."""
    return cutlass.Uint32(
        llvm.inline_asm(
            ir.IntegerType.get_signless(32),
            [
                cutlass.Float32(f_hi).ir_value(loc=loc, ip=ip),
                cutlass.Float32(f_lo).ir_value(loc=loc, ip=ip),
            ],
            "cvt.rn.relu.f16x2.f32 $0, $1, $2;",
            "=r,f,f",
            has_side_effects=False,
            loc=loc,
            ip=ip,
        )
    )


@dsl_user_op
def hfma2(a: cutlass.Uint32, b: cutlass.Uint32, c: cutlass.Uint32, *, loc=None, ip=None):
    return cutlass.Uint32(
        llvm.inline_asm(
            ir.IntegerType.get_signless(32),
            [
                cutlass.Uint32(a).ir_value(loc=loc, ip=ip),
                cutlass.Uint32(b).ir_value(loc=loc, ip=ip),
                cutlass.Uint32(c).ir_value(loc=loc, ip=ip),
            ],
            "fma.rn.f16x2 $0, $1, $2, $3;",
            "=r,r,r,r",
            has_side_effects=False,
            loc=loc,
            ip=ip,
        )
    )


@dsl_user_op
def hmul2(a: cutlass.Uint32, b: cutlass.Uint32, *, loc=None, ip=None):
    return cutlass.Uint32(
        llvm.inline_asm(
            ir.IntegerType.get_signless(32),
            [
                cutlass.Uint32(a).ir_value(loc=loc, ip=ip),
                cutlass.Uint32(b).ir_value(loc=loc, ip=ip),
            ],
            "mul.rn.f16x2 $0, $1, $2;",
            "=r,r,r",
            has_side_effects=False,
            loc=loc,
            ip=ip,
        )
    )


@dsl_user_op
def hadd2(a: cutlass.Uint32, b: cutlass.Uint32, *, loc=None, ip=None):
    return cutlass.Uint32(
        llvm.inline_asm(
            ir.IntegerType.get_signless(32),
            [
                cutlass.Uint32(a).ir_value(loc=loc, ip=ip),
                cutlass.Uint32(b).ir_value(loc=loc, ip=ip),
            ],
            "add.rn.f16x2 $0, $1, $2;",
            "=r,r,r",
            has_side_effects=False,
            loc=loc,
            ip=ip,
        )
    )


@dsl_user_op
def hadd_pair_geu_raw12(acc: cutlass.Uint32, tau16: cutlass.Uint32, *, loc=None, ip=None):
    """Sum two lanes of FP16x2, test >= tau16 (unordered), and extract sortable 12-bit upper code."""
    i32 = ir.IntegerType.get_signless(32)
    st_ty = llvm.StructType.get_literal([i32, i32])
    st = llvm.inline_asm(
        st_ty,
        [
            cutlass.Uint32(acc).ir_value(loc=loc, ip=ip),
            cutlass.Uint32(tau16).ir_value(loc=loc, ip=ip),
        ],
        "{\n"
        "  .reg .b16 lo, hi, s, t;\n"
        "  .reg .b32 sb, mask, ord;\n"
        "  .reg .pred p, neg;\n"
        "  mov.b32 {lo, hi}, $2;\n"
        "  add.rn.f16 s, lo, hi;\n"
        "  cvt.u16.u32 t, $3;\n"
        "  setp.geu.f16 p, s, t;\n"
        "  selp.s32 $0, 1, 0, p;\n"
        "  cvt.u32.u16 sb, s;\n"
        "  setp.ne.u32 neg, (sb & 0x8000), 0;\n"
        "  selp.b32 mask, 0xffff, 0x8000, neg;\n"
        "  xor.b32 ord, sb, mask;\n"
        "  shr.u32 $1, ord, 4;\n"
        "}",
        "=r,=r,r,r",
        has_side_effects=False,
        loc=loc,
        ip=ip,
    )
    return (
        cutlass.Int32(llvm.extractvalue(i32, st, [0], loc=loc, ip=ip)),
        cutlass.Int32(llvm.extractvalue(i32, st, [1], loc=loc, ip=ip)),
    )


@dsl_user_op
def hadd_pair_geu_raw12_safe(acc: cutlass.Uint32, tau16: cutlass.Uint32, *, loc=None, ip=None):
    """PTX-safe version without inline expression inside setp operand."""
    i32 = ir.IntegerType.get_signless(32)
    st_ty = llvm.StructType.get_literal([i32, i32])
    st = llvm.inline_asm(
        st_ty,
        [
            cutlass.Uint32(acc).ir_value(loc=loc, ip=ip),
            cutlass.Uint32(tau16).ir_value(loc=loc, ip=ip),
        ],
        "{\n"
        "  .reg .b16 lo, hi, s, t;\n"
        "  .reg .b32 sb, sgn, mask, ord;\n"
        "  .reg .pred p, neg;\n"
        "  mov.b32 {lo, hi}, $2;\n"
        "  add.rn.f16 s, lo, hi;\n"
        "  cvt.u16.u32 t, $3;\n"
        "  setp.geu.f16 p, s, t;\n"
        "  selp.s32 $0, 1, 0, p;\n"
        "  cvt.u32.u16 sb, s;\n"
        "  and.b32 sgn, sb, 0x8000;\n"
        "  setp.ne.u32 neg, sgn, 0;\n"
        "  selp.b32 mask, 0xffff, 0x8000, neg;\n"
        "  xor.b32 ord, sb, mask;\n"
        "  shr.u32 $1, ord, 4;\n"
        "}",
        "=r,=r,r,r",
        has_side_effects=False,
        loc=loc,
        ip=ip,
    )
    return (
        cutlass.Int32(llvm.extractvalue(i32, st, [0], loc=loc, ip=ip)),
        cutlass.Int32(llvm.extractvalue(i32, st, [1], loc=loc, ip=ip)),
    )


@dsl_user_op
def relu_f32(x: cutlass.Float32, *, loc=None, ip=None):
    return cutlass.Float32(
        llvm.inline_asm(
            ir.F32Type.get(),
            [cutlass.Float32(x).ir_value(loc=loc, ip=ip)],
            "max.f32 $0, $1, 0f00000000;",
            "=f,f",
            has_side_effects=False,
            loc=loc,
            ip=ip,
        )
    )


@dsl_user_op
def f32_to_i32_floor(x: cutlass.Float32, *, loc=None, ip=None):
    return cutlass.Int32(
        llvm.inline_asm(
            ir.IntegerType.get_signless(32),
            [cutlass.Float32(x).ir_value(loc=loc, ip=ip)],
            "cvt.rmi.s32.f32 $0, $1;",
            "=r,f",
            has_side_effects=False,
            loc=loc,
            ip=ip,
        )
    )


@dsl_user_op
def ld_shared_b32(smem_ptr, *, loc=None, ip=None):
    return cutlass.Int32(
        llvm.inline_asm(
            ir.IntegerType.get_signless(32),
            [smem_ptr.toint(loc=loc, ip=ip).ir_value(loc=loc, ip=ip)],
            "ld.shared.b32 $0, [$1];",
            "=r,r",
            has_side_effects=True,
            loc=loc,
            ip=ip,
        )
    )


@dsl_user_op
def st_shared_b32(smem_ptr, val: cutlass.Int32, *, loc=None, ip=None):
    llvm.inline_asm(
        None,
        [
            smem_ptr.toint(loc=loc, ip=ip).ir_value(loc=loc, ip=ip),
            cutlass.Int32(val).ir_value(loc=loc, ip=ip),
        ],
        "st.shared.b32 [$0], $1;",
        "r,r,~{memory}",
        has_side_effects=True,
        loc=loc,
        ip=ip,
    )


@dsl_user_op
def smem_atomic_add_i32(smem_ptr, val: cutlass.Int32, *, loc=None, ip=None):
    llvm.inline_asm(
        None,
        [
            smem_ptr.toint(loc=loc, ip=ip).ir_value(loc=loc, ip=ip),
            cutlass.Int32(val).ir_value(loc=loc, ip=ip),
        ],
        "red.shared.add.s32 [$0], $1;",
        "r,r,~{memory}",
        has_side_effects=True,
        loc=loc,
        ip=ip,
    )


@dsl_user_op
def smem_atomic_add_ret_i32(smem_ptr, val: cutlass.Int32, *, loc=None, ip=None):
    return cutlass.Int32(
        llvm.inline_asm(
            ir.IntegerType.get_signless(32),
            [
                smem_ptr.toint(loc=loc, ip=ip).ir_value(loc=loc, ip=ip),
                cutlass.Int32(val).ir_value(loc=loc, ip=ip),
            ],
            "atom.shared.add.s32 $0, [$1], $2;",
            "=r,r,r,~{memory}",
            has_side_effects=True,
            loc=loc,
            ip=ip,
        )
    )


@dsl_user_op
def stg_cs_i32(ptr, val: cutlass.Int32, *, loc=None, ip=None):
    llvm.inline_asm(
        None,
        [
            ptr.toint(loc=loc, ip=ip).ir_value(loc=loc, ip=ip),
            cutlass.Int32(val).ir_value(loc=loc, ip=ip),
        ],
        "st.global.cs.s32 [$0], $1;",
        "l,r,~{memory}",
        has_side_effects=True,
        loc=loc,
        ip=ip,
    )


@dsl_user_op
def ldg_nc_v4_i32(ptr, *, loc=None, ip=None):
    i32 = ir.IntegerType.get_signless(32)
    st_ty = llvm.StructType.get_literal([i32, i32, i32, i32])
    st = llvm.inline_asm(
        st_ty,
        [ptr.toint(loc=loc, ip=ip).ir_value(loc=loc, ip=ip)],
        "ld.global.nc.v4.s32 {$0, $1, $2, $3}, [$4];",
        "=r,=r,=r,=r,l",
        has_side_effects=False,
        loc=loc,
        ip=ip,
    )
    return (
        cutlass.Int32(llvm.extractvalue(i32, st, [0], loc=loc, ip=ip)),
        cutlass.Int32(llvm.extractvalue(i32, st, [1], loc=loc, ip=ip)),
        cutlass.Int32(llvm.extractvalue(i32, st, [2], loc=loc, ip=ip)),
        cutlass.Int32(llvm.extractvalue(i32, st, [3], loc=loc, ip=ip)),
    )


@dsl_user_op
def cp_async_cg_16b(g_ptr, s_ptr, *, loc=None, ip=None):
    llvm.inline_asm(
        None,
        [
            s_ptr.toint(loc=loc, ip=ip).ir_value(loc=loc, ip=ip),
            g_ptr.toint(loc=loc, ip=ip).ir_value(loc=loc, ip=ip),
        ],
        "cp.async.cg.shared.global.L2::128B [$0], [$1], 16;",
        "r,l,~{memory}",
        has_side_effects=True,
        loc=loc,
        ip=ip,
    )


@dsl_user_op
def cp_async_ca_16b(g_ptr, s_ptr, *, loc=None, ip=None):
    llvm.inline_asm(
        None,
        [
            s_ptr.toint(loc=loc, ip=ip).ir_value(loc=loc, ip=ip),
            g_ptr.toint(loc=loc, ip=ip).ir_value(loc=loc, ip=ip),
        ],
        "cp.async.ca.shared.global.L2::128B [$0], [$1], 16;",
        "r,l,~{memory}",
        has_side_effects=True,
        loc=loc,
        ip=ip,
    )


@dsl_user_op
def cp_async_ca_4b(g_ptr, s_ptr, *, loc=None, ip=None):
    llvm.inline_asm(
        None,
        [
            s_ptr.toint(loc=loc, ip=ip).ir_value(loc=loc, ip=ip),
            g_ptr.toint(loc=loc, ip=ip).ir_value(loc=loc, ip=ip),
        ],
        "cp.async.ca.shared.global [$0], [$1], 4;",
        "r,l,~{memory}",
        has_side_effects=True,
        loc=loc,
        ip=ip,
    )


@dsl_user_op
def cp_async_commit(*, loc=None, ip=None):
    llvm.inline_asm(
        None, [], "cp.async.commit_group;", "~{memory}", has_side_effects=True, loc=loc, ip=ip
    )


@dsl_user_op
def cp_async_wait_0(*, loc=None, ip=None):
    llvm.inline_asm(
        None, [], "cp.async.wait_group 0;", "~{memory}", has_side_effects=True, loc=loc, ip=ip
    )


@dsl_user_op
def cp_async_wait_1(*, loc=None, ip=None):
    llvm.inline_asm(
        None, [], "cp.async.wait_group 1;", "~{memory}", has_side_effects=True, loc=loc, ip=ip
    )


@dsl_user_op
def mbar_init(mbar_ptr, count: cutlass.Int32, *, loc=None, ip=None):
    llvm.inline_asm(
        None,
        [
            mbar_ptr.toint(loc=loc, ip=ip).ir_value(loc=loc, ip=ip),
            cutlass.Int32(count).ir_value(loc=loc, ip=ip),
        ],
        "mbarrier.init.shared::cta.b64 [$0], $1;",
        "r,r,~{memory}",
        has_side_effects=True,
        loc=loc,
        ip=ip,
    )


@dsl_user_op
def mbar_arrive(mbar_ptr, *, loc=None, ip=None):
    llvm.inline_asm(
        None,
        [mbar_ptr.toint(loc=loc, ip=ip).ir_value(loc=loc, ip=ip)],
        "{ .reg .b64 d; mbarrier.arrive.shared::cta.b64 d, [$0]; }",
        "r,~{memory}",
        has_side_effects=True,
        loc=loc,
        ip=ip,
    )


@dsl_user_op
def mbar_wait(mbar_ptr, phase: cutlass.Int32, *, loc=None, ip=None):
    llvm.inline_asm(
        None,
        [
            mbar_ptr.toint(loc=loc, ip=ip).ir_value(loc=loc, ip=ip),
            cutlass.Int32(phase).ir_value(loc=loc, ip=ip),
        ],
        "{\n"
        "  .reg .pred p;\n"
        "  L_WAIT:\n"
        "  mbarrier.try_wait.parity.shared::cta.b64 p, [$0], $1;\n"
        "  @!p bra L_WAIT;\n"
        "}",
        "r,r,~{memory}",
        has_side_effects=True,
        loc=loc,
        ip=ip,
    )


@dsl_user_op
def tmem_alloc_cols(smem_ptr, cols: int, *, loc=None, ip=None):
    llvm.inline_asm(
        None,
        [smem_ptr.toint(loc=loc, ip=ip).ir_value(loc=loc, ip=ip)],
        f"tcgen05.alloc.cta_group::1.sync.aligned.shared::cta.b32 [$0], {cols};",
        "r,~{memory}",
        has_side_effects=True,
        loc=loc,
        ip=ip,
    )


@dsl_user_op
def tmem_relinquish_alloc(*, loc=None, ip=None):
    llvm.inline_asm(
        None,
        [],
        "tcgen05.relinquish_alloc_permit.cta_group::1.sync.aligned;",
        "~{memory}",
        has_side_effects=True,
        loc=loc,
        ip=ip,
    )


@dsl_user_op
def tmem_dealloc_cols(tmem_addr: cutlass.Uint32, cols: int, *, loc=None, ip=None):
    llvm.inline_asm(
        None,
        [cutlass.Uint32(tmem_addr).ir_value(loc=loc, ip=ip)],
        f"tcgen05.dealloc.cta_group::1.sync.aligned.b32 $0, {cols};",
        "r,~{memory}",
        has_side_effects=True,
        loc=loc,
        ip=ip,
    )


@dsl_user_op
def fence_mbar_init(*, loc=None, ip=None):
    llvm.inline_asm(
        None,
        [],
        "fence.mbarrier_init.release.cluster;",
        "~{memory}",
        has_side_effects=True,
        loc=loc,
        ip=ip,
    )


@dsl_user_op
def tcgen05_commit_mbar(mbar_ptr, *, loc=None, ip=None):
    llvm.inline_asm(
        None,
        [mbar_ptr.toint(loc=loc, ip=ip).ir_value(loc=loc, ip=ip)],
        "tcgen05.commit.cta_group::1.mbarrier::arrive::one.b64 [$0];",
        "r,~{memory}",
        has_side_effects=True,
        loc=loc,
        ip=ip,
    )


@dsl_user_op
def tmem_wait_and_arrive(mbar_ptr, is_lane0, *, loc=None, ip=None):
    llvm.inline_asm(
        None,
        [
            mbar_ptr.toint(loc=loc, ip=ip).ir_value(loc=loc, ip=ip),
            cutlass.Int32(is_lane0).ir_value(loc=loc, ip=ip),
        ],
        "{\n"
        "  .reg .pred p0;\n"
        "  .reg .b64 dummy;\n"
        "  tcgen05.wait::ld.sync.aligned;\n"
        "  bar.warp.sync 0xffffffff;\n"
        "  setp.ne.s32 p0, $1, 0;\n"
        "  @p0 mbarrier.arrive.shared::cta.b64 dummy, [$0];\n"
        "}",
        "r,r,~{memory}",
        has_side_effects=True,
        loc=loc,
        ip=ip,
    )


@dsl_user_op
def tmem_wait_ld(*, loc=None, ip=None):
    llvm.inline_asm(
        None,
        [],
        "tcgen05.wait::ld.sync.aligned;",
        "~{memory}",
        has_side_effects=True,
        loc=loc,
        ip=ip,
    )


@dsl_user_op
def tmem_fence_before(*, loc=None, ip=None):
    llvm.inline_asm(
        None,
        [],
        "tcgen05.fence::before_thread_sync;",
        "~{memory}",
        has_side_effects=True,
        loc=loc,
        ip=ip,
    )


@dsl_user_op
def tmem_fence_after(*, loc=None, ip=None):
    llvm.inline_asm(
        None,
        [],
        "tcgen05.fence::after_thread_sync;",
        "~{memory}",
        has_side_effects=True,
        loc=loc,
        ip=ip,
    )


@dsl_user_op
def ldtm_x32_nowait(tmem_addr: cutlass.Uint32, *, loc=None, ip=None):
    f32 = ir.F32Type.get()
    st_ty = llvm.StructType.get_literal([f32] * 32)
    out_ops = ",".join(f"${i}" for i in range(32))
    out_cons = ",".join("=f" for _ in range(32))
    st = llvm.inline_asm(
        st_ty,
        [cutlass.Uint32(tmem_addr).ir_value(loc=loc, ip=ip)],
        f"tcgen05.ld.sync.aligned.32x32b.x32.b32 {{{out_ops}}}, [$32];",
        f"{out_cons},r",
        has_side_effects=True,
        loc=loc,
        ip=ip,
    )
    return [cutlass.Float32(llvm.extractvalue(f32, st, [i], loc=loc, ip=ip)) for i in range(32)]


@dsl_user_op
def ldtm_x16_nowait(tmem_addr: cutlass.Uint32, *, loc=None, ip=None):
    f32 = ir.F32Type.get()
    st_ty = llvm.StructType.get_literal([f32] * 16)
    out_ops = ",".join(f"${i}" for i in range(16))
    out_cons = ",".join("=f" for _ in range(16))
    st = llvm.inline_asm(
        st_ty,
        [cutlass.Uint32(tmem_addr).ir_value(loc=loc, ip=ip)],
        f"tcgen05.ld.sync.aligned.32x32b.x16.b32 {{{out_ops}}}, [$16];",
        f"{out_cons},r",
        has_side_effects=True,
        loc=loc,
        ip=ip,
    )
    return [cutlass.Float32(llvm.extractvalue(f32, st, [i], loc=loc, ip=ip)) for i in range(16)]


@dsl_user_op
def large_scale_word(word: cutlass.Int32, *, loc=None, ip=None):
    """True if any of the 4 UE8M0 bytes in word exceeds 159 (fp16-safe ceiling)."""
    return cutlass.Boolean(
        llvm.inline_asm(
            ir.IntegerType.get_signless(1),
            [cutlass.Int32(word).ir_value(loc=loc, ip=ip)],
            "{\n"
            "  .reg .u32 b0, b1, b2, b3, m01, m23, m;\n"
            "  and.b32 b0, $1, 255;\n"
            "  bfe.u32 b1, $1, 8, 8;\n"
            "  bfe.u32 b2, $1, 16, 8;\n"
            "  shr.u32 b3, $1, 24;\n"
            "  max.u32 m01, b0, b1;\n"
            "  max.u32 m23, b2, b3;\n"
            "  max.u32 m, m01, m23;\n"
            "  setp.gt.u32 $0, m, 159;\n"
            "}",
            "=b,r",
            has_side_effects=False,
            loc=loc,
            ip=ip,
        )
    )


@cute.jit
def utccp_smem_warp_transpose(smem_ptr) -> None:
    """Warp-cooperative bank-conflict-free transpose of a 512B (128xInt32) UTCCP scale tile."""
    lane_idx = cute.arch.lane_idx()
    vals = cute.make_rmem_tensor((4,), cutlass.Int32)
    for i in cutlass.range_constexpr(4):
        off = (i ^ (lane_idx >> 3)) * 32 + lane_idx
        vals[i] = ld_shared_b32(smem_ptr + off)
    cute.arch.sync_warp(-1)
    for i in cutlass.range_constexpr(4):
        off = lane_idx * 4 + (i ^ (lane_idx >> 3))
        st_shared_b32(smem_ptr + off, vals[i])
