# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Issue a tile's two-CTA FP8 UMMAs in one PTX block.

Build each shared-memory descriptor once and add immediate offsets for the
remaining MMAs so one elected lane can issue them back to back.
"""

from collections.abc import Sequence

import cutlass
from cutlass._mlir import ir
from cutlass._mlir.dialects import llvm
from cutlass.cutlass_dsl import dsl_user_op


@dsl_user_op
def umma_2cta_f8(
    d_tmem: cutlass.Int32,
    addrs: Sequence[cutlass.Int32],
    his: Sequence[int],
    mmas: list[tuple[int, int, int, int]],
    idesc: int,
    accumulate: cutlass.Int32 | int,
    *,
    loc: ir.Location | None = None,
    ip: ir.InsertionPoint | None = None,
) -> None:
    """Issue ``len(mmas)`` MMAs into tensor memory ``d_tmem`` (call from one elected thread).

    ``addrs[i]`` is a shared-memory byte address (1024-aligned tile start) and ``his[i]`` the
    high 50 bits of its descriptor (layout type, SBO, version; the low 14 bits are the start
    address in 16-byte units). MMA ``j`` = ``(a, a_off, b, b_off)`` reads A at descriptor
    ``desc(addrs[a]) + a_off`` and B at ``desc(addrs[b]) + b_off`` (offsets in 16-byte units).
    The first MMA accumulates into D iff ``accumulate`` is non-zero, the others always do."""
    n = len(addrs)
    lines = [
        "{",
        ".reg .b64 " + ", ".join(f"d{i}" for i in range(n)) + ", ta, tb;",
        ".reg .b32 t, id;",
        ".reg .pred pacc, pon;",
        f"setp.ne.b32 pacc, ${n + 1}, 0;",
        "setp.eq.b32 pon, 0, 0;",
        f"mov.b32 id, {idesc};",
    ]
    for i in range(n):
        lines += [
            f"shr.u32 t, ${i + 1}, 4;",
            "and.b32 t, t, 16383;",
            f"cvt.u64.u32 d{i}, t;",
            f"or.b64 d{i}, d{i}, {his[i]:#x};",
        ]
    for j, (a, a_off, b, b_off) in enumerate(mmas):
        lines += [
            f"add.s64 ta, d{a}, {a_off};",
            f"add.s64 tb, d{b}, {b_off};",
            f"tcgen05.mma.cta_group::2.kind::f8f6f4 [$0], ta, tb, id, {'pacc' if j == 0 else 'pon'};",
        ]
    lines.append("}")
    llvm.inline_asm(
        None,
        [cutlass.Int32(d_tmem).ir_value(loc=loc, ip=ip)]
        + [cutlass.Int32(x).ir_value(loc=loc, ip=ip) for x in addrs]
        + [cutlass.Int32(accumulate).ir_value(loc=loc, ip=ip)],
        "\n".join(lines),
        ",".join(["r"] * (n + 2)),
        has_side_effects=True,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )


__all__ = ["umma_2cta_f8"]
