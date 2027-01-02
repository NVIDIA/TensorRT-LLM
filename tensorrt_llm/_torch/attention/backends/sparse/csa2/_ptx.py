# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""PTX helpers of the CSA2 reindex-select and full-logits CuTe DSL kernels, imported inside their kernel factories."""

from cutlass import Int32, Int64, Uint32
from cutlass._mlir.dialects import llvm
from cutlass.cutlass_dsl import T, dsl_user_op


def _asm(operands, text, constraints, result=None, loc=None, ip=None):
    return llvm.inline_asm(
        result,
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
def cp_async_16(dst, src, *, loc=None, ip=None):
    _asm(
        [Int32(dst).ir_value(loc=loc, ip=ip), Int64(src).ir_value(loc=loc, ip=ip)],
        "cp.async.cg.shared.global [$0], [$1], 16;",
        "r, l",
        loc=loc,
        ip=ip,
    )


@dsl_user_op
def cp_async_4(dst, src, *, loc=None, ip=None):
    _asm(
        [Int32(dst).ir_value(loc=loc, ip=ip), Int64(src).ir_value(loc=loc, ip=ip)],
        "cp.async.ca.shared.global [$0], [$1], 4;",
        "r, l",
        loc=loc,
        ip=ip,
    )


@dsl_user_op
def cp_async_arrive_noinc(mbar, *, loc=None, ip=None):
    _asm(
        [Int32(mbar).ir_value(loc=loc, ip=ip)],
        "cp.async.mbarrier.arrive.noinc.shared::cta.b64 [$0];",
        "r",
        loc=loc,
        ip=ip,
    )


@dsl_user_op
def tcgen05_before_thread_sync(*, loc=None, ip=None):
    _asm([], "tcgen05.fence::before_thread_sync;", "", loc=loc, ip=ip)


@dsl_user_op
def tcgen05_after_thread_sync(*, loc=None, ip=None):
    _asm([], "tcgen05.fence::after_thread_sync;", "", loc=loc, ip=ip)


@dsl_user_op
def st_shared_u16(addr, value, *, loc=None, ip=None):
    _asm(
        [Int32(addr).ir_value(loc=loc, ip=ip), Uint32(value).ir_value(loc=loc, ip=ip)],
        "{\n.reg .b16 h;\ncvt.u16.u32 h, $1;\nst.shared.b16 [$0], h;\n}",
        "r, r",
        loc=loc,
        ip=ip,
    )


@dsl_user_op
def red_add_cta(addr, value, *, loc=None, ip=None):
    """``red`` (no return value) at CTA scope lets ptxas aggregate the adds per warp."""
    _asm(
        [Int32(addr).ir_value(loc=loc, ip=ip), Int32(value).ir_value(loc=loc, ip=ip)],
        "red.relaxed.cta.shared::cta.add.u32 [$0], $1;",
        "r, r",
        loc=loc,
        ip=ip,
    )


@dsl_user_op
def st_cluster_v4(cluster_addr, a, b, c, d, *, loc=None, ip=None):
    _asm(
        [Int32(cluster_addr).ir_value(loc=loc, ip=ip)]
        + [Int32(v).ir_value(loc=loc, ip=ip) for v in (a, b, c, d)],
        "st.shared::cluster.v4.b32 [$0], {$1, $2, $3, $4};",
        "r, r, r, r, r",
        loc=loc,
        ip=ip,
    )


@dsl_user_op
def tmem_ld_32x32b_x32(taddr, *, loc=None, ip=None):
    """Thread t gets TMEM lane taddr.lane + t, columns [col, col + 32), as raw 32-bit words."""
    i32 = T.i32()
    regs = ", ".join(f"${k}" for k in range(32))
    text = (
        f"tcgen05.ld.sync.aligned.32x32b.x32.b32 {{{regs}}}, [$32];\ntcgen05.wait::ld.sync.aligned;"
    )
    res = _asm(
        [Int32(taddr).ir_value(loc=loc, ip=ip)],
        text,
        ",".join(["=r"] * 32 + ["r"]),
        result=llvm.StructType.get_literal([i32] * 32),
        loc=loc,
        ip=ip,
    )
    return [Uint32(llvm.extractvalue(i32, res, [k], loc=loc, ip=ip)) for k in range(32)]
