# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Failure path of a bounded fine-grained-sync wait.

A consumer that polls an input for ``fgs.SPIN_LIMIT`` rounds without seeing it written calls :func:`wait_timeout`:
the thread prints the wait site and its block, then traps, so a missed producer stops the step with a named edge
instead of a silent hang.
"""

import cutlass.cute as cute
from cutlass._mlir.dialects import llvm
from cutlass.cutlass_dsl import dsl_user_op


@dsl_user_op
def _trap(*, loc=None, ip=None):
    llvm.inline_asm(
        None,
        [],
        "trap;",
        "",
        has_side_effects=True,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )


def wait_timeout(site: str):
    """Print ``site`` with this thread's block and thread index, then trap. Call it from traced kernel code."""
    bx, by, bz = cute.arch.block_idx()
    tx, _, _ = cute.arch.thread_idx()
    cute.printf(
        "Kimi K3 FGS wait timeout: " + site + " block (%d, %d, %d) thread %d", bx, by, bz, tx
    )
    _trap()
