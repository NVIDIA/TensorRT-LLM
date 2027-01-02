# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""A scan step's index-K page and key-scale TMA loads as one PTX block (SM100).

``cute.copy`` with a TMA atom wraps every load in its own elected branch (ELECT, VOTE, branch,
descriptor address load, operand broadcasts), inflating loader loop instructions per pair step.
One elected thread issues all loads for a step. TMA requires uniform operands.
The compiler serializes loads when the operands differ across lanes.
"""

from collections.abc import Sequence

import cutlass
import cutlass.cute as cute
from cutlass._mlir import ir
from cutlass._mlir.dialects import cute as _cute_ir
from cutlass._mlir.dialects import cute_nvgpu as _cute_nvgpu_ir
from cutlass._mlir.dialects import llvm
from cutlass.cute.typing import AddressSpace
from cutlass.cutlass_dsl import dsl_user_op

# Clearing bit 24 of a shared::cluster address selects the even (leader) CTA of a 2-CTA pair.
_CTA_GROUP_2_MBAR_MASK = 0xFEFFFFFF


def _desc_i64(
    tma_atom: cute.CopyAtom, loc: ir.Location | None, ip: ir.InsertionPoint | None
) -> ir.Value:
    exec_atom = _cute_nvgpu_ir.atom_make_exec_tma(tma_atom._trait.value, loc=loc, ip=ip)
    desc_ptr_ty = _cute_ir.PtrType.get(
        _cute_nvgpu_ir.TmaDescriptorTiledType.get(), AddressSpace.generic, 64
    )
    desc_ptr = _cute_nvgpu_ir.get_tma_desc_addr(desc_ptr_ty, exec_atom, loc=loc, ip=ip)
    return desc_ptr.toint().ir_value(loc=loc, ip=ip)


@dsl_user_op
def tma_scan_step(
    ik_atom: cute.CopyAtom,
    is_atom: cute.CopyAtom,
    ik_dsts: Sequence[cutlass.Int32],
    ik_bar: cutlass.Int32,
    is_dsts: Sequence[cutlass.Int32],
    is_bar: cutlass.Int32,
    blks: Sequence[cutlass.Int32],
    cache_policy: cutlass.Int64 | None = None,
    *,
    loc: ir.Location | None = None,
    ip: ir.InsertionPoint | None = None,
) -> None:
    """Load index keys and scales for the pages in ``blks``.
    Key tiles complete on the leader's ``ik_bar``. Scale tiles complete on ``is_bar``.
    Each load uses the optional L2 cache policy.
    Shared-memory operands are 32-bit shared-window addresses. Call from
    one (elected) thread."""
    n = len(blks)
    assert len(ik_dsts) == n and len(is_dsts) == n
    operands = [
        _desc_i64(ik_atom, loc, ip),
        _desc_i64(is_atom, loc, ip),
        (cutlass.Int32(ik_bar) & cutlass.Int32(_CTA_GROUP_2_MBAR_MASK)).ir_value(loc=loc, ip=ip),
        cutlass.Int32(is_bar).ir_value(loc=loc, ip=ip),
    ]
    operands += [cutlass.Int32(x).ir_value(loc=loc, ip=ip) for x in blks]
    operands += [cutlass.Int32(x).ir_value(loc=loc, ip=ip) for x in ik_dsts]
    operands += [cutlass.Int32(x).ir_value(loc=loc, ip=ip) for x in is_dsts]
    hint = ""
    pol = ""
    if cache_policy is not None:
        pol = f", ${len(operands)}"
        operands.append(cutlass.Int64(cache_policy).ir_value(loc=loc, ip=ip))
        hint = ".L2::cache_hint"
    lines = ["{", ".reg .b32 z;", "mov.b32 z, 0;"]
    for i in range(n):
        blk, ikd, isd = f"${4 + i}", f"${4 + n + i}", f"${4 + 2 * n + i}"
        lines.append(
            "cp.async.bulk.tensor.3d.shared::cluster.global.mbarrier::complete_tx::bytes"
            f".cta_group::2{hint} [{ikd}], [$0, {{z, z, {blk}}}], [$2]{pol};"
        )
        lines.append(
            "cp.async.bulk.tensor.2d.shared::cluster.global.mbarrier::complete_tx::bytes"
            f"{hint} [{isd}], [$1, {{z, {blk}}}], [$3]{pol};"
        )
    lines.append("}")
    llvm.inline_asm(
        None,
        operands,
        "\n".join(lines),
        ",".join(["l", "l"] + ["r"] * (2 + 3 * n) + ["l"] * (cache_policy is not None)),
        has_side_effects=True,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )


__all__ = ["tma_scan_step"]
