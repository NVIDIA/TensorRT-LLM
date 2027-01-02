# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Asynchronous copies for CuTe DSL kernels: per-thread ``cp.async`` (LDGSTS) and DSMEM bulk copies."""

import cutlass
import cutlass.cute as cute
from cutlass._mlir import ir
from cutlass._mlir.dialects import llvm
from cutlass.cutlass_dsl import dsl_user_op
from cutlass.experimental import primitives as prims


@cute.jit
def cluster_wait(ptr: cute.Pointer, phase: cutlass.Int32) -> None:
    """Acquire the peer's data before issuing a two-CTA MMA or reusing its operands."""
    while not prims.mbarrier_wait_parity(
        ptr,
        phase,
        prims.MBarrierWait.TRY,
        scope=prims.MBarrierScope.CLUSTER,
        order=prims.MemOrder.ACQUIRE,
    ):
        pass
    prims.tcgen05_fence(prims.Tcgen05Fence.AFTER_THREAD_SYNC)


@cute.jit
def cluster_arrive(
    ptr: cute.Pointer, rank: cutlass.Int32, publish_smem: cutlass.Constexpr = True
) -> None:
    """Release shared data and order asynchronous MMA operations before signaling a peer."""
    prims.tcgen05_fence(prims.Tcgen05Fence.BEFORE_THREAD_SYNC)
    remote = prims.mapa(ptr, rank)
    if cutlass.const_expr(publish_smem):
        # Ready signals publish only the local shared tile. Empty signals also order peer reads.
        prims.fence_sync_restrict(prims.MemOrder.RELEASE)
        prims.mbarrier_arrive(remote, scope=prims.MemScope.CLUSTER, relaxed=True)
    else:
        prims.mbarrier_arrive(remote, scope=prims.MemScope.CLUSTER)


@dsl_user_op
def cp_async_16_zfill(
    smem_addr: cutlass.Int32,
    gmem_addr: cutlass.Int64,
    src_bytes: cutlass.Int32,
    *,
    loc: ir.Location | None = None,
    ip: ir.InsertionPoint | None = None,
) -> None:
    """Copy 16 bytes from global ``gmem_addr`` to shared ``smem_addr`` (L2 only, ``.cg``).

    Only the first ``src_bytes`` (0 or 16) are read; the rest of the 16 bytes are zero filled, so
    ``src_bytes == 0`` writes zeros without touching global memory. Completion is tracked with
    ``cp.async.mbarrier.arrive`` or ``cp.async.wait_group``.
    """
    llvm.inline_asm(
        None,
        [
            cutlass.Int32(smem_addr).ir_value(loc=loc, ip=ip),
            cutlass.Int64(gmem_addr).ir_value(loc=loc, ip=ip),
            cutlass.Int32(src_bytes).ir_value(loc=loc, ip=ip),
        ],
        "cp.async.cg.shared.global [$0], [$1], 16, $2;",
        "r, l, r",
        has_side_effects=True,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
    )


@dsl_user_op
def cp_async_4(
    smem_addr: cutlass.Int32,
    gmem_addr: cutlass.Int64,
    *,
    loc: ir.Location | None = None,
    ip: ir.InsertionPoint | None = None,
) -> None:
    """Copy 4 bytes from global ``gmem_addr`` to shared ``smem_addr`` (``.ca``; both 4-byte
    aligned). Completion is tracked with ``cp.async.wait_group``."""
    llvm.inline_asm(
        None,
        [
            cutlass.Int32(smem_addr).ir_value(loc=loc, ip=ip),
            cutlass.Int64(gmem_addr).ir_value(loc=loc, ip=ip),
        ],
        "cp.async.ca.shared.global [$0], [$1], 4;",
        "r, l",
        has_side_effects=True,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
    )


@dsl_user_op
def map_shared_rank(
    smem_addr: cutlass.Int32,
    cta_rank: cutlass.Int32,
    *,
    loc: ir.Location | None = None,
    ip: ir.InsertionPoint | None = None,
) -> cutlass.Int32:
    """``shared::cluster`` address of the same shared-memory offset in CTA ``cta_rank``."""
    return cutlass.Int32(
        llvm.inline_asm(
            ir.IntegerType.get_signless(32),
            [
                cutlass.Int32(smem_addr).ir_value(loc=loc, ip=ip),
                cutlass.Int32(cta_rank).ir_value(loc=loc, ip=ip),
            ],
            "mapa.shared::cluster.u32 $0, $1, $2;",
            "=r, r, r",
            has_side_effects=False,
            is_align_stack=False,
            asm_dialect=llvm.AsmDialect.AD_ATT,
        )
    )


@dsl_user_op
def bulk_copy_s2s(
    dst_addr: cutlass.Int32,
    src_addr: cutlass.Int32,
    nbytes: int,
    mbar_addr: cutlass.Int32,
    *,
    loc: ir.Location | None = None,
    ip: ir.InsertionPoint | None = None,
) -> None:
    """Bulk-copy ``nbytes`` from this CTA's shared memory to ``dst_addr`` (``shared::cluster``).

    Completion is signalled with ``complete_tx`` on ``mbar_addr``, which must be in the
    destination CTA. ``nbytes`` and both addresses must be multiples of 16.
    """
    llvm.inline_asm(
        None,
        [
            cutlass.Int32(dst_addr).ir_value(loc=loc, ip=ip),
            cutlass.Int32(src_addr).ir_value(loc=loc, ip=ip),
            cutlass.Int32(nbytes).ir_value(loc=loc, ip=ip),
            cutlass.Int32(mbar_addr).ir_value(loc=loc, ip=ip),
        ],
        "cp.async.bulk.shared::cluster.shared::cta.mbarrier::complete_tx::bytes [$0], [$1], $2, [$3];",
        "r, r, r, r",
        has_side_effects=True,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
    )


@dsl_user_op
def bulk_prefetch_l2(
    gmem_addr: cutlass.Int64,
    nbytes: int,
    *,
    loc: ir.Location | None = None,
    ip: ir.InsertionPoint | None = None,
) -> None:
    """Prefetch ``nbytes`` (a multiple of 16) of global memory at ``gmem_addr`` into L2."""
    llvm.inline_asm(
        None,
        [
            cutlass.Int64(gmem_addr).ir_value(loc=loc, ip=ip),
            cutlass.Int32(nbytes).ir_value(loc=loc, ip=ip),
        ],
        "cp.async.bulk.prefetch.L2.global [$0], $1;",
        "l, r",
        has_side_effects=True,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
    )


@dsl_user_op
def st_global_v8_b32(
    gmem_addr: cutlass.Int64,
    words: list[cutlass.Int32],
    *,
    loc: ir.Location | None = None,
    ip: ir.InsertionPoint | None = None,
) -> None:
    """Store eight 32-bit ``words`` (one 32-byte aligned vector) at ``gmem_addr``, not
    allocating in L1."""
    llvm.inline_asm(
        None,
        [cutlass.Int64(gmem_addr).ir_value(loc=loc, ip=ip)]
        + [cutlass.Int32(w).ir_value(loc=loc, ip=ip) for w in words],
        "st.global.L1::no_allocate.v8.b32 [$0], {$1, $2, $3, $4, $5, $6, $7, $8};",
        "l, r, r, r, r, r, r, r, r",
        has_side_effects=True,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
    )


@dsl_user_op
def st_async_v1_f32(
    dst_addr: cutlass.Int32,
    val: cutlass.Float32,
    mbar_addr: cutlass.Int32,
    *,
    loc: ir.Location | None = None,
    ip: ir.InsertionPoint | None = None,
) -> None:
    """Store a float to ``dst_addr`` (``shared::cluster``), completing 4 transaction bytes on
    ``mbar_addr``, which must be in the destination CTA."""
    llvm.inline_asm(
        None,
        [
            cutlass.Int32(dst_addr).ir_value(loc=loc, ip=ip),
            cutlass.Float32(val).ir_value(loc=loc, ip=ip),
            cutlass.Int32(mbar_addr).ir_value(loc=loc, ip=ip),
        ],
        "st.async.shared::cluster.mbarrier::complete_tx::bytes.b32 [$0], $1, [$2];",
        "r, f, r",
        has_side_effects=True,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
    )


@dsl_user_op
def st_shared_v4_b32(
    addr: cutlass.Int32,
    v0: cutlass.Int32,
    v1: cutlass.Int32,
    v2: cutlass.Int32,
    v3: cutlass.Int32,
    *,
    loc: ir.Location | None = None,
    ip: ir.InsertionPoint | None = None,
) -> None:
    """Store 16 bytes to this CTA's shared memory at ``addr`` (16-byte aligned)."""
    llvm.inline_asm(
        None,
        [
            cutlass.Int32(addr).ir_value(loc=loc, ip=ip),
            cutlass.Int32(v0).ir_value(loc=loc, ip=ip),
            cutlass.Int32(v1).ir_value(loc=loc, ip=ip),
            cutlass.Int32(v2).ir_value(loc=loc, ip=ip),
            cutlass.Int32(v3).ir_value(loc=loc, ip=ip),
        ],
        "st.shared.v4.b32 [$0], {$1, $2, $3, $4};",
        "r, r, r, r, r",
        has_side_effects=True,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
    )


__all__ = [
    "bulk_copy_s2s",
    "bulk_prefetch_l2",
    "cp_async_4",
    "cp_async_16_zfill",
    "map_shared_rank",
    "st_async_v1_f32",
    "st_shared_v4_b32",
    "st_global_v8_b32",
]
