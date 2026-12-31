# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""PTX helpers of this ModelCore's MegaMoE kernel that the MegaMoE helper library does not carry."""

from __future__ import annotations

from typing import Optional

from cutlass._mlir import ir
from cutlass._mlir.dialects import llvm
from cutlass.cutlass_dsl import Int32, Int64, T, dsl_user_op


@dsl_user_op
def stg_relaxed_sys_b64(
    address: Int64,
    value: Int64,
    *,
    loc: Optional[ir.Location] = None,
    ip: Optional[ir.InsertionPoint] = None,
) -> None:
    """Strong (relaxed, system scope) 64-bit store: single-copy atomic against `ld_relaxed_sys_b64` on any GPU."""
    llvm.inline_asm(
        None,
        [address.ir_value(loc=loc, ip=ip), value.ir_value(loc=loc, ip=ip)],
        "st.relaxed.sys.global.u64 [$0], $1;",
        "l,l",
        has_side_effects=True,
        asm_dialect=0,
        loc=loc,
        ip=ip,
    )


@dsl_user_op
def ld_relaxed_sys_b64(
    address: Int64,
    *,
    loc: Optional[ir.Location] = None,
    ip: Optional[ir.InsertionPoint] = None,
) -> Int64:
    """Strong (relaxed, system scope) 64-bit load: never served from L1, so a poll loop sees peers' stores."""
    return Int64(
        llvm.inline_asm(
            T.i64(),
            [address.ir_value(loc=loc, ip=ip)],
            "ld.relaxed.sys.global.u64 $0, [$1];",
            "=l,l",
            has_side_effects=True,
            is_align_stack=False,
            asm_dialect=llvm.AsmDialect.AD_ATT,
            loc=loc,
            ip=ip,
        )
    )


@dsl_user_op
def prefetch_bulk_l2(
    address: Int64,
    num_bytes: Int32,
    *,
    loc: Optional[ir.Location] = None,
    ip: Optional[ir.InsertionPoint] = None,
) -> None:
    """Prefetch [address, address + num_bytes) into L2 (a 16-byte aligned address, a multiple of 16 bytes). A cache
    hint: nothing is loaded into shared memory or registers."""
    llvm.inline_asm(
        None,
        [address.ir_value(loc=loc, ip=ip), num_bytes.ir_value(loc=loc, ip=ip)],
        "cp.async.bulk.prefetch.L2.global [$0], $1;",
        "l,r",
        has_side_effects=True,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )
