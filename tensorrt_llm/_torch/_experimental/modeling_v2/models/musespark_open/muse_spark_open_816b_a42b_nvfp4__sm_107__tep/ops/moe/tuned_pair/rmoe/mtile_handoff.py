# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The tuned pair's FC1 / FC2 hand-off primitives: the in-tree Rubin MoE ones
(``cute_dsl_kernels/rubin/moe/mtile_handoff.py``, re-exported unchanged) plus the bulk L2 prefetch the tuned FC1
issues for the FC2 weights (``pf_fc2`` / ``pf_self``)."""

from cutlass._mlir.dialects import llvm
from cutlass.cutlass_dsl import Int32, Int64, dsl_user_op

from tensorrt_llm._torch.cute_dsl_kernels.rubin.moe.mtile_handoff import (  # noqa: F401 (re-exported)
    COUNTER_STRIDE_WORDS,
    atom_add_relaxed_gpu,
    fence_acq_rel_gpu,
    fence_proxy_async_global,
    ld_acquire_gpu,
    nanosleep,
    ready_addr,
    red_add_release_gpu,
    st_relaxed_gpu,
)


@dsl_user_op
def prefetch_l2_bulk(addr: Int64, size: Int32, *, loc=None, ip=None) -> None:
    """Bulk L2 prefetch of ``size`` bytes (multiple of 16) at global byte address ``addr`` (16-aligned)."""
    llvm.inline_asm(
        None,
        [Int64(addr).ir_value(loc=loc, ip=ip), Int32(size).ir_value(loc=loc, ip=ip)],
        "cp.async.bulk.prefetch.L2.global [$0], $1;",
        "l,r",
        has_side_effects=True,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )
