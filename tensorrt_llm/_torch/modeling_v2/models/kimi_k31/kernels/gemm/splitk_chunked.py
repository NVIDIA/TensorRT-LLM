# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
# Adapted from FlashInfer (Apache-2.0): flashinfer/gemm/kernels/dense_bf16_gemm_sm100_splitk.py
"""Low-M BF16 GEMM with a cluster split-K over front-heavy K chunks (SM100 / SM103).

Each of the ``split_k`` cluster ranks accumulates a contiguous K slice of 128-wide K tiles in FP32: the first
``K tiles % split_k`` ranks take one K tile more (front-heavy, matching cuBLAS's split-K partition; equal slices when
``split_k`` divides ``K tiles``). Peers publish their FP32 partials into rank 0's shared-memory mailbox in 16-byte
thread-interleaved groups (1-way bank-conflict-free ``st.async.v4`` / ``ld.shared.v4``); rank 0 accumulates them in
rank order with packed ``FADD2`` and rounds once to BF16.

All mbarrier waits use tight ``mbarrier.test_wait`` loops (zero ``TRYWAIT`` / ``NANOSLEEP.SYNCS``), launch dynamic
shared memory is sized to the tactic's footprint (enabling co-residency with concurrent streams and PDL neighbors),
and TMEM allocation is sized to ``cta_n`` (32 / 64 / 128 columns). Under PDL, the weight TMA warp prefetches ahead
of ``griddepcontrol.wait`` while the activation TMA warp waits and issues ``griddepcontrol.launch_dependents`` after
issuing its loads.

The kernel serves both FlashInfer's narrow token tiles (``mma_n in {8, 16, 32}``) and wide token tiles up to
:data:`WIDE_MMA_N_MAX` at any token count, over cluster split-K sizes 1 through 8.
"""

from __future__ import annotations

import dataclasses
import functools
import os
import threading
from typing import Optional, Tuple

import cuda.bindings.driver as _cuda
import cutlass
import cutlass.cute as cute
import cutlass.utils as utils
import cutlass.utils.blackwell_helpers as sm100_utils
import torch
from cutlass import Int32, Int64
from cutlass._mlir.dialects import llvm
from cutlass.cute import experimental as cute_ext
from cutlass.cute.nvgpu import cpasync, tcgen05
from cutlass.cute.runtime import from_dlpack
from cutlass.cutlass_dsl import T, dsl_user_op

#: Per-CTA dynamic SMEM capacity on SM100 / SM103 (227 KiB).
_SMEM_CAPACITY_BYTES = utils.get_smem_capacity_in_bytes("sm_100")

#: K extent of one CTA tile.
_CTA_K = 128

#: Supported kernel-M (output-N) tiles.
_SUPPORTED_MMA_M = (64, 128)

#: Supported narrow kernel-N (public-M) tiles.
_SUPPORTED_MMA_N = (8, 16, 32)

#: Supported portable cluster split-K sizes; split 1 elides the cluster/DSMEM path.
_SUPPORTED_SPLIT_K = (1, 2, 3, 4, 5, 6, 7, 8)

#: Largest public M for narrow-tile validation.
_MAX_M = 32

#: Largest wide token tile (kernel-N) held in epilogue registers and rank-0 DSMEM mailbox.
WIDE_MMA_N_MAX = 128

#: Bytes per FP32 partial exchanged through DSMEM.
_FP32_BYTES = 4

#: Alignment of the DSMEM reduction mailbox, in bytes.
_MAILBOX_ALIGN_BYTES = 128

#: Size and alignment of one mbarrier, in bytes.
_MBARRIER_BYTES = 8

#: Size and alignment of the TMEM base pointer slot, in bytes.
_TMEM_POINTER_BYTES = 4

#: Bytes per BF16/FP16 operand element.
_AB_ELEMENT_BYTES = 2

#: Alignment of the A/B shared-memory staging buffers, in bytes.
_AB_BUFFER_ALIGN_BYTES = 1024

#: A/B pipeline stage bounds.
_MIN_AB_STAGES = 1
_MAX_AB_STAGES = 18

#: L2 eviction hint for streamed cold weight tiles (CacheHintSm90::EVICT_FIRST).
_EVICT_FIRST = 0x12F0000000000000

#: Cluster rank that reduces peers' partials and stores the output tile.
OWNER_RANK = 0

#: (mma_m, mma_n, split_k, ab_stages) of the kernels this module serves.
SplitKConfig = Tuple[int, int, int, int]


@dataclasses.dataclass(frozen=True)
class SplitKTactic:
    """One specialization; ``mma_m`` carries public N and ``mma_n`` carries public M."""

    mma_m: int
    mma_n: int
    split_k: int
    ab_stages: int


def _align_up(value: int, alignment: int) -> int:
    return ((value + alignment - 1) // alignment) * alignment


def num_tmem_cols_for(cta_n: int) -> int:
    """Smallest valid ``tcgen05.alloc`` TMEM column count (power of 2 in [32, 512]) covering ``cta_n``."""
    return max(32, 1 << (cta_n - 1).bit_length())


def smem_bytes(
    tactic: SplitKTactic, ab_stages: int, *, has_bias: bool = False, stage_weights: bool = False
) -> int:
    """Exact dynamic shared-memory footprint matching :meth:`ChunkedSplitKGemmKernel.kernel`."""
    cursor = (
        _align_up(
            tactic.mma_m * _CTA_K * _AB_ELEMENT_BYTES * ab_stages,
            _AB_BUFFER_ALIGN_BYTES,
        )
        + tactic.mma_n * _CTA_K * _AB_ELEMENT_BYTES * ab_stages
    )
    cursor = _align_up(cursor, _MBARRIER_BYTES)
    cursor += (4 if stage_weights else 2) * ab_stages * _MBARRIER_BYTES
    cursor += (3 if has_bias else 2) * _MBARRIER_BYTES
    cursor = _align_up(cursor, _TMEM_POINTER_BYTES)
    cursor += _TMEM_POINTER_BYTES
    if tactic.split_k == 1:
        return cursor
    return (
        _align_up(
            _align_up(cursor, _MAILBOX_ALIGN_BYTES)
            + (tactic.split_k - 1) * tactic.mma_m * tactic.mma_n * _FP32_BYTES,
            _MBARRIER_BYTES,
        )
        + _MBARRIER_BYTES
    )


def launch_smem_bytes(
    tactic: SplitKTactic,
    *,
    has_bias: bool = False,
    smem_capacity: int = _SMEM_CAPACITY_BYTES,
    stage_weights: bool = False,
) -> int:
    """Dynamic shared memory requested at kernel launch (1 KiB aligned with 1 KiB safety headroom)."""
    raw = smem_bytes(tactic, tactic.ab_stages, has_bias=has_bias, stage_weights=stage_weights)
    return min(_align_up(raw, 1024) + 1024, smem_capacity)


_MBAR_WAIT_LABEL_ID = [0]


@dsl_user_op
def _mbarrier_test_wait_cta(
    mbar_ptr: "cute.Pointer",
    phase: "Int32",
    *,
    loc=None,
    ip=None,
) -> None:
    """Spin on ``mbarrier.test_wait`` (CTA acquire) until ``mbar_ptr`` completes ``phase``."""
    _MBAR_WAIT_LABEL_ID[0] += 1
    label = f"SPLITKC_CTA_WAIT_{_MBAR_WAIT_LABEL_ID[0]}"
    llvm.inline_asm(
        None,
        [
            mbar_ptr.toint(loc=loc, ip=ip).ir_value(),
            phase.ir_value(loc=loc, ip=ip),
        ],
        "{\n\t.reg .pred p;\n\t"
        f"{label}:\n\t"
        "mbarrier.test_wait.parity.acquire.cta.shared::cta.b64 p, [$0], $1;\n\t"
        f"@!p bra {label};\n\t}}",
        "r,r",
        has_side_effects=True,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )


@dsl_user_op
def _mbarrier_test_wait_cluster(
    mbar_ptr: "cute.Pointer",
    phase: "Int32",
    *,
    loc=None,
    ip=None,
) -> None:
    """Spin on ``mbarrier.test_wait`` (cluster acquire) until peer ``st.async`` completes ``phase``."""
    _MBAR_WAIT_LABEL_ID[0] += 1
    label = f"SPLITKC_CLUS_WAIT_{_MBAR_WAIT_LABEL_ID[0]}"
    llvm.inline_asm(
        None,
        [
            mbar_ptr.toint(loc=loc, ip=ip).ir_value(),
            phase.ir_value(loc=loc, ip=ip),
        ],
        "{\n\t.reg .pred p;\n\t"
        f"{label}:\n\t"
        "mbarrier.test_wait.parity.acquire.cluster.shared::cta.b64 p, [$0], $1;\n\t"
        f"@!p bra {label};\n\t}}",
        "r,r",
        has_side_effects=True,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )


@dsl_user_op
def _map_shared_rank(
    smem_ptr: "cute.Pointer",
    peer_cta_rank_in_cluster: "Int32",
    *,
    loc=None,
    ip=None,
) -> "Int32":
    """Map an SMEM pointer into a peer CTA's address space."""
    return Int32(
        llvm.inline_asm(
            T.i32(),
            [
                smem_ptr.toint(loc=loc, ip=ip).ir_value(),
                peer_cta_rank_in_cluster.ir_value(),
            ],
            "mapa.shared::cluster.u32 $0, $1, $2;",
            "=r,r,r",
            has_side_effects=False,
            is_align_stack=False,
            asm_dialect=llvm.AsmDialect.AD_ATT,
            loc=loc,
            ip=ip,
        )
    )


@dsl_user_op
def _store_shared_remote_v4(
    value0,
    value1,
    value2,
    value3,
    smem_ptr: "cute.Pointer",
    mbar_ptr: "cute.Pointer",
    peer_cta_rank_in_cluster: "Int32",
    *,
    loc=None,
    ip=None,
) -> None:
    """Publish four FP32 partials into a peer's SMEM, crediting 16 bytes."""
    llvm.inline_asm(
        None,
        [
            _map_shared_rank(smem_ptr, peer_cta_rank_in_cluster, loc=loc, ip=ip).ir_value(),
            value0.bitcast(Int32).ir_value(loc=loc, ip=ip),
            value1.bitcast(Int32).ir_value(loc=loc, ip=ip),
            value2.bitcast(Int32).ir_value(loc=loc, ip=ip),
            value3.bitcast(Int32).ir_value(loc=loc, ip=ip),
            _map_shared_rank(mbar_ptr, peer_cta_rank_in_cluster, loc=loc, ip=ip).ir_value(),
        ],
        "st.async.shared::cluster.mbarrier::complete_tx::bytes.v4.b32 "
        "[$0], {$1, $2, $3, $4}, [$5];",
        "r,r,r,r,r,r",
        has_side_effects=True,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )


@dsl_user_op
def _load_shared_f32x4(smem_ptr: "cute.Pointer", *, loc=None, ip=None):
    """Load four contiguous FP32 values via 128-bit ``ld.shared.v4.f32``."""
    out = llvm.inline_asm(
        llvm.StructType.get_literal([T.f32()] * 4),
        [smem_ptr.toint(loc=loc, ip=ip).ir_value()],
        "ld.shared.v4.f32 {$0, $1, $2, $3}, [$4];",
        "=f,=f,=f,=f,r",
        has_side_effects=True,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )
    return (
        cutlass.Float32(llvm.extractvalue(T.f32(), out, [0], loc=loc, ip=ip)),
        cutlass.Float32(llvm.extractvalue(T.f32(), out, [1], loc=loc, ip=ip)),
        cutlass.Float32(llvm.extractvalue(T.f32(), out, [2], loc=loc, ip=ip)),
        cutlass.Float32(llvm.extractvalue(T.f32(), out, [3], loc=loc, ip=ip)),
    )


@dsl_user_op
def _add_f32x2(a0, a1, b0, b1, *, loc=None, ip=None):
    """Packed IEEE-754 round-to-nearest-even 2x FP32 add (Blackwell ``FADD2``)."""
    out = llvm.inline_asm(
        llvm.StructType.get_literal([T.f32(), T.f32()]),
        [
            a0.ir_value(loc=loc, ip=ip),
            a1.ir_value(loc=loc, ip=ip),
            b0.ir_value(loc=loc, ip=ip),
            b1.ir_value(loc=loc, ip=ip),
        ],
        "{\n\t.reg .b64 va, vb, vc;\n\t"
        "mov.b64 va, {$2, $3};\n\t"
        "mov.b64 vb, {$4, $5};\n\t"
        "add.rn.f32x2 vc, va, vb;\n\t"
        "mov.b64 {$0, $1}, vc;\n\t}",
        "=f,=f,f,f,f,f",
        has_side_effects=False,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )
    return (
        cutlass.Float32(llvm.extractvalue(T.f32(), out, [0], loc=loc, ip=ip)),
        cutlass.Float32(llvm.extractvalue(T.f32(), out, [1], loc=loc, ip=ip)),
    )


@dsl_user_op
def _tcgen05_fence(*, before: bool, loc=None, ip=None) -> None:
    """``tcgen05.fence::{before,after}_thread_sync`` around mbarrier hand-offs."""
    llvm.inline_asm(
        None,
        [],
        f"tcgen05.fence::{'before' if before else 'after'}_thread_sync;",
        "",
        has_side_effects=True,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )


@dsl_user_op
def _epilog_bar_sync(*, loc=None, ip=None) -> None:
    """Synchronize only the 128 epilogue threads via named barrier 1."""
    llvm.inline_asm(
        None,
        [],
        "bar.sync 1, 128;",
        "",
        has_side_effects=True,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )


@dsl_user_op
def _load_shared_f32x2(smem_ptr: "cute.Pointer", *, loc=None, ip=None):
    """Load two contiguous FP32 values via 64-bit ``ld.shared.v2.f32``."""
    out = llvm.inline_asm(
        llvm.StructType.get_literal([T.f32(), T.f32()]),
        [smem_ptr.toint(loc=loc, ip=ip).ir_value()],
        "ld.shared.v2.f32 {$0, $1}, [$2];",
        "=f,=f,r",
        has_side_effects=True,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )
    return (
        cutlass.Float32(llvm.extractvalue(T.f32(), out, [0], loc=loc, ip=ip)),
        cutlass.Float32(llvm.extractvalue(T.f32(), out, [1], loc=loc, ip=ip)),
    )


@cute.jit
def _situ_mul_bf16x2(g0, g1, u0, u1, table: cute.Tensor):
    values = cute.make_rmem_tensor((4,), cutlass.BFloat16)
    values[0], values[1] = cutlass.BFloat16(g0), cutlass.BFloat16(g1)
    values[2], values[3] = cutlass.BFloat16(u0), cutlass.BFloat16(u1)
    codes = cute.recast_tensor(values, cutlass.Uint16)
    result = cute.make_rmem_tensor((2,), cutlass.BFloat16)
    for i in cutlass.range_constexpr(2):
        gate = table[Int32(codes[i])]
        up = table[(1 << 16) + Int32(codes[2 + i])]
        result[i] = cutlass.BFloat16(gate * up)
    return cute.recast_tensor(result, Int32)[0]


@dsl_user_op
def _silu_mul_bf16x2(g0, g1, u0, u1, *, loc=None, ip=None) -> "Int32":
    """Compute ``bf16x2(silu(g0) * u0, silu(g1) * u1)`` with ``g0/u0`` in the low 16 bits."""
    return Int32(
        llvm.inline_asm(
            T.i32(),
            [
                g0.ir_value(loc=loc, ip=ip),
                g1.ir_value(loc=loc, ip=ip),
                u0.ir_value(loc=loc, ip=ip),
                u1.ir_value(loc=loc, ip=ip),
            ],
            "{\n\t.reg .f32 t0, t1, e0, e1, d0, d1, r0, r1, y0, y1;\n\t"
            "mul.rn.ftz.f32 t0, $1, 0fBFB8AA3B;\n\t"
            "mul.rn.ftz.f32 t1, $2, 0fBFB8AA3B;\n\t"
            "ex2.approx.ftz.f32 e0, t0;\n\t"
            "ex2.approx.ftz.f32 e1, t1;\n\t"
            "add.rn.f32 d0, e0, 0f3F800000;\n\t"
            "add.rn.f32 d1, e1, 0f3F800000;\n\t"
            "rcp.approx.ftz.f32 r0, d0;\n\t"
            "rcp.approx.ftz.f32 r1, d1;\n\t"
            "mul.rn.f32 y0, $1, r0;\n\t"
            "mul.rn.f32 y1, $2, r1;\n\t"
            "mul.rn.f32 y0, y0, $3;\n\t"
            "mul.rn.f32 y1, y1, $4;\n\t"
            "cvt.rn.bf16x2.f32 $0, y1, y0;\n\t}",
            "=r,f,f,f,f",
            has_side_effects=False,
            is_align_stack=False,
            asm_dialect=llvm.AsmDialect.AD_ATT,
            loc=loc,
            ip=ip,
        )
    )


@dsl_user_op
def _store_global_b32(addr: "Int64", word: "Int32", *, loc=None, ip=None) -> None:
    """Store 32 bits (two packed BF16 values) to global memory."""
    llvm.inline_asm(
        None,
        [addr.ir_value(loc=loc, ip=ip), word.ir_value(loc=loc, ip=ip)],
        "st.global.b32 [$0], $1;",
        "l,r",
        has_side_effects=True,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )


@dsl_user_op
def _route_load(addr, *, loc=None, ip=None):
    return Int32(
        llvm.inline_asm(
            T.i32(),
            [Int64(addr).ir_value(loc=loc, ip=ip)],
            "ld.acquire.gpu.global.s32 $0,[$1];",
            "=r,l",
            has_side_effects=True,
            asm_dialect=llvm.AsmDialect.AD_ATT,
            loc=loc,
            ip=ip,
        )
    )


@dsl_user_op
def _route_max(v, *, loc=None, ip=None):
    return Int32(
        llvm.inline_asm(
            T.i32(),
            [Int32(v).ir_value(loc=loc, ip=ip)],
            "redux.sync.max.s32 $0,$1,-1;",
            "=r,r",
            has_side_effects=False,
            asm_dialect=llvm.AsmDialect.AD_ATT,
            loc=loc,
            ip=ip,
        )
    )


@dsl_user_op
def prefetch_l2_64k(addr, *, loc=None, ip=None):
    """Prefetch 64 KiB from a 16-byte aligned global address into L2."""
    llvm.inline_asm(
        None,
        [Int64(addr).ir_value(loc=loc, ip=ip)],
        "cp.async.bulk.prefetch.L2.global [$0],65536;",
        "l",
        has_side_effects=True,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )


# Seven 128×128 BF16 tiles use 448 columns of a 512-column TMEM allocation.
_WEIGHT_TMEM_TILES = 7
_WEIGHT_TMEM_BASE = 32


@cute.experimental.jit
def _bf16_k_major_descriptor(address):
    # SW128, 16-byte leading offset, 1,024-byte stride offset, matrix descriptor version 1.
    return cutlass.Uint64((cutlass.Uint32(address) & 0x3FFFF) >> 4) | cutlass.Uint64(
        (1 << 16) | (64 << 32) | (1 << 46) | (2 << 61)
    )


@dsl_user_op
def _copy_bf16_weight(destination, descriptor, *, loc=None, ip=None):
    llvm.inline_asm(
        None,
        [Int32(destination).ir_value(loc=loc, ip=ip), descriptor.ir_value(loc=loc, ip=ip)],
        "tcgen05.cp.cta_group::1.128x256b [$0], $1;",
        "r,l",
        has_side_effects=True,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )


@dsl_user_op
def _mma_with_tmem_weight(accumulator, weight, activation, accumulate, *, loc=None, ip=None):
    # M128 N8 K16, BF16 A and B, FP32 accumulation.
    instruction = (1 << 4) | (1 << 7) | (1 << 10) | (1 << 17) | (8 << 24)
    llvm.inline_asm(
        None,
        [
            Int32(accumulator).ir_value(loc=loc, ip=ip),
            Int32(weight).ir_value(loc=loc, ip=ip),
            activation.ir_value(loc=loc, ip=ip),
            Int32(accumulate).ir_value(loc=loc, ip=ip),
        ],
        "{ .reg .pred p; setp.ne.u32 p,$3,0; tcgen05.mma.cta_group::1.kind::f16 "
        f"[$0],[$1],$2,{instruction},p; }}",
        "r,r,l,r",
        has_side_effects=True,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )


@dsl_user_op
def _activation_ready(barrier, *, loc=None, ip=None):
    return Int32(
        llvm.inline_asm(
            T.i32(),
            [barrier.toint(loc=loc, ip=ip).ir_value()],
            "{ .reg .pred ready; mbarrier.test_wait.parity.shared::cta.b64 ready,[$1],0; "
            "selp.u32 $0,1,0,ready; }",
            "=r,r",
            has_side_effects=True,
            is_align_stack=False,
            asm_dialect=llvm.AsmDialect.AD_ATT,
            loc=loc,
            ip=ip,
        )
    )


class ChunkedSplitKGemmKernel:
    """Blackwell cluster split-K BF16/FP16 GEMM with front-heavy K chunks."""

    def __init__(
        self,
        *,
        tactic: SplitKTactic,
        use_pdl: bool,
        has_bias: bool = False,
        fuse_swiglu: bool = False,
        fuse_situ: bool = False,
        arch: str = "sm_100",
        release_ahead: int = 0,
        stage_weights: bool = False,
        prefetch_qkvg: bool = False,
    ) -> None:
        if release_ahead < 0:
            raise ValueError(f"release_ahead must be non-negative, got {release_ahead}")
        self.forecast = 0
        self.prefetch_frequent_at_long_context = False
        self.release_ahead = release_ahead
        self.verify_qkvg = (
            use_pdl
            and not (stage_weights or has_bias or fuse_swiglu or fuse_situ)
            and release_ahead == 6
            and tactic == SplitKTactic(128, 8, 4, 6)
        )
        self.stage_weights = stage_weights
        self.prefetch_qkvg = prefetch_qkvg
        self.acc_dtype = cutlass.Float32
        self.arch = arch
        self.cta_m = tactic.mma_m
        self.cta_n = tactic.mma_n
        self.cta_k = _CTA_K
        self.num_ab_stage = tactic.ab_stages
        self.split_k = tactic.split_k
        self.use_pdl = use_pdl
        self.has_bias = has_bias
        self.fuse_situ = fuse_situ
        self.fuse_gate = fuse_swiglu or fuse_situ
        if self.fuse_gate and has_bias:
            raise ValueError("fuse_swiglu does not support has_bias=True")
        if self.fuse_gate and (
            tactic.mma_n * _FP32_BYTES > _CTA_K * _AB_ELEMENT_BYTES * tactic.ab_stages
        ):
            raise ValueError(
                f"fuse_swiglu SMEM alias requires cta_n * 4 <= cta_k * 2 * ab_stages; "
                f"got cta_n={tactic.mma_n}, ab_stages={tactic.ab_stages}"
            )
        self.smem_bytes = launch_smem_bytes(
            tactic,
            has_bias=has_bias,
            smem_capacity=utils.get_smem_capacity_in_bytes(arch),
            stage_weights=stage_weights,
        )
        self.num_tmem_cols = 512 if stage_weights else num_tmem_cols_for(tactic.mma_n)

        self.threads_per_cta = 256
        self.epilog_threads = 128
        self.mma_tiler_mn = (tactic.mma_m, tactic.mma_n)
        self.cta_group = tcgen05.CtaGroup.ONE
        self.tma_op = cute_ext.OperationTypeEnum.SM90_TMA_LOAD
        self.cluster_shape = (1, tactic.split_k, 1)

        values_per_thread = (tactic.mma_m * tactic.mma_n) // self.epilog_threads
        if values_per_thread % 4:
            raise ValueError(
                f"CTA tile ({tactic.mma_m}, {tactic.mma_n}) gives "
                f"{values_per_thread} "
                "values per epilogue thread; remote stores require a multiple of 4"
            )
        self.mailbox_elements = (tactic.split_k - 1) * self.epilog_threads * values_per_thread
        self.expected_transaction_bytes = self.mailbox_elements * _FP32_BYTES

    @cute.experimental.jit
    def __call__(
        self,
        a: cute.Tensor,
        b: cute.Tensor,
        c: cute.Tensor,
        bias: cute.Tensor,
        stream: _cuda.CUstream,
        prior_ids: Int64 = 0,
        expert_w1: Int64 = 0,
        kv_length: Int64 = 0,
    ):
        if cutlass.const_expr(self.fuse_situ):
            # Present each CTA with half a tile from each plane of the [gate; up] weight.
            half = self.cta_m // 2
            rows = a.shape[0]
            row_stride = a.stride[0]
            a = cute.make_tensor(
                a.iterator,
                cute.make_layout(
                    ((half, 2, rows // self.cta_m), a.shape[1], a.shape[2]),
                    stride=(
                        (row_stride, (rows // 2) * row_stride, half * row_stride),
                        a.stride[1],
                        a.stride[2],
                    ),
                ),
            )
        ab_dtype = a.element_type
        tiled_mma = sm100_utils.make_trivial_tiled_mma(
            ab_dtype,
            ab_dtype,
            utils.LayoutEnum.from_tensor(a).mma_major_mode(),
            utils.LayoutEnum.from_tensor(b).mma_major_mode(),
            self.acc_dtype,
            self.cta_group,
            self.mma_tiler_mn,
        )
        mnk_tiler = (self.mma_tiler_mn[0], self.mma_tiler_mn[1], self.cta_k)
        a_smem_layout_staged = sm100_utils.make_smem_layout_a(
            tiled_mma, mnk_tiler, ab_dtype, self.num_ab_stage
        )
        a_smem_layout = cute.slice_(a_smem_layout_staged, (None, None, None, 0))
        tma_atom_a, tma_tensor_a = cute.nvgpu.make_tiled_tma_atom_A(
            cpasync.CopyBulkTensorTileG2SOp(),
            a,
            a_smem_layout,
            mnk_tiler,
            tiled_mma,
            (1, 1, 1, 1),
        )
        # Grid-x covers weight output tiles (2 * N_out for fuse_swiglu); Grid-y packs token tile and cluster rank.
        grid_m = (
            cute.ceil_div(cute.size(a.layout.shape[0]), self.cta_m)
            if cutlass.const_expr(self.fuse_gate)
            else cute.ceil_div(c.layout.shape[0], self.cta_m)
        )
        self.kernel(
            tiled_mma,
            tma_atom_a,
            tma_tensor_a,
            b,
            c,
            bias,
            prior_ids,
            expert_w1,
            kv_length,
            a_smem_layout_staged,
        ).launch(
            grid=(
                grid_m,
                cute.ceil_div(c.layout.shape[1], self.cta_n) * self.split_k,
                c.layout.shape[2],
            ),
            block=(self.threads_per_cta, 1, 1),
            cluster=self.cluster_shape,
            smem=cute.Int64(self.smem_bytes),
            stream=stream,
            use_pdl=self.use_pdl,
        )

    @cute.experimental.kernel
    def kernel(
        self,
        tiled_mma: cute.TiledMma,
        tma_atom_a: cute.CopyAtom,
        mA: cute.Tensor,  # (Gemm_M, Gemm_K, Gemm_L) TMA coordinate tensor
        mB: cute.Tensor,  # (Gemm_N, Gemm_K, Gemm_L), K-major
        mC: cute.Tensor,  # (Gemm_M, Gemm_N, Gemm_L), M-major
        mBias: cute.Tensor,  # Broadcast bias; dead when has_bias=False
        prior_ids: Int64,
        expert_w1: Int64,
        kv_length: Int64,
        a_smem_layout_staged: cute.ComposedLayout,
    ):
        """Allocate storage and dispatch the specialized warps."""
        stages = self.num_ab_stage

        ab_dtype = mB.element_type
        mnk_tiler = (self.mma_tiler_mn[0], self.mma_tiler_mn[1], self.cta_k)
        block_idx = cute.arch.block_idx()
        bidx = block_idx[0]
        if cutlass.const_expr(self.split_k > 1):
            split_rank = cute.arch.make_warp_uniform(cute.arch.block_idx_in_cluster())
            n_idx = block_idx[1] // self.split_k
        else:
            split_rank = Int32(0)
            n_idx = block_idx[1]
        l_idx = block_idx[2]
        warp_idx = cute.arch.make_warp_uniform(cute.arch.warp_idx())

        sA = cute_ext.allocate(
            ab_dtype,
            cute.AddressSpace.smem,
            a_smem_layout_staged,
            alignment=_AB_BUFFER_ALIGN_BYTES,
        )
        sB = cute_ext.allocate(
            ab_dtype,
            cute.AddressSpace.smem,
            sm100_utils.make_smem_layout_b(tiled_mma, mnk_tiler, ab_dtype, stages),
            alignment=_AB_BUFFER_ALIGN_BYTES,
        )

        acc_layout = cute_ext.make_tmem_layout_acc(tiled_mma, self.mma_tiler_mn, acc_stage=1)
        c_tiler_mn = (self.cta_m, self.cta_n)

        bar_full = cute_ext.allocate(
            cutlass.Int64,
            cute.AddressSpace.smem,
            cute.make_layout(stages),
            alignment=_MBARRIER_BYTES,
        ).iterator
        bar_empty = cute_ext.allocate(
            cutlass.Int64,
            cute.AddressSpace.smem,
            cute.make_layout(stages),
            alignment=_MBARRIER_BYTES,
        ).iterator
        if cutlass.const_expr(self.stage_weights):
            weight_full = cute_ext.allocate(
                cutlass.Int64,
                cute.AddressSpace.smem,
                cute.make_layout(stages),
                alignment=_MBARRIER_BYTES,
            ).iterator
            weight_empty = cute_ext.allocate(
                cutlass.Int64,
                cute.AddressSpace.smem,
                cute.make_layout(stages),
                alignment=_MBARRIER_BYTES,
            ).iterator
        else:
            weight_full, weight_empty = bar_full, bar_empty
        if cutlass.const_expr(self.has_bias):
            bar_tma_epilog = cute_ext.allocate(
                cutlass.Int64,
                cute.AddressSpace.smem,
                cute.make_layout(1),
                alignment=_MBARRIER_BYTES,
            ).iterator
        else:
            bar_tma_epilog = bar_full
        bar_mma_epilog = cute_ext.allocate(
            cutlass.Int64,
            cute.AddressSpace.smem,
            cute.make_layout(1),
            alignment=_MBARRIER_BYTES,
        ).iterator
        bar_tmem_alloc = cute_ext.allocate(
            cutlass.Int64,
            cute.AddressSpace.smem,
            cute.make_layout(1),
            alignment=_MBARRIER_BYTES,
        ).iterator
        tmem_base_ptr = cute_ext.allocate(
            cutlass.Int32,
            cute.AddressSpace.smem,
            cute.make_layout(1),
            alignment=_TMEM_POINTER_BYTES,
        ).iterator

        if cutlass.const_expr(self.split_k > 1):
            mailbox = cute_ext.allocate(
                cutlass.Float32,
                cute.AddressSpace.smem,
                cute.make_layout(self.mailbox_elements),
                alignment=_MAILBOX_ALIGN_BYTES,
            )
            bar_reduce = cute_ext.allocate(
                cutlass.Int64,
                cute.AddressSpace.smem,
                cute.make_layout(1),
                alignment=_MBARRIER_BYTES,
            ).iterator
        else:
            mailbox = sA
            bar_reduce = bar_mma_epilog

        if warp_idx == 0:
            with cute.arch.elect_one():
                for i in range(stages):
                    if cutlass.const_expr(self.stage_weights):
                        cute.arch.mbarrier_init(weight_full + i, 1)
                        cute.arch.mbarrier_init(weight_empty + i, 1)
                        cute.arch.mbarrier_init(bar_full + i, 1)
                    else:
                        cute.arch.mbarrier_init(bar_full + i, 2)
                    cute.arch.mbarrier_init(bar_empty + i, 1)
                if cutlass.const_expr(self.has_bias):
                    cute.arch.mbarrier_init(bar_tma_epilog, 32)
                cute.arch.mbarrier_init(bar_mma_epilog, 1)
                cute.arch.mbarrier_init(bar_tmem_alloc, 160)
                if cutlass.const_expr(self.split_k > 1):
                    # Owner arrival plus peer transaction-byte credits.
                    cute.arch.mbarrier_init(bar_reduce, 1)

        cute.arch.mbarrier_init_fence()
        if cutlass.const_expr(self.split_k > 1):
            # Publish peer barriers before cross-CTA stores.
            cute.arch.cluster_arrive_relaxed()
        else:
            cute.arch.barrier()

        # Front-heavy K chunks: the first (K tiles % split) ranks take one 128-wide K tile more.
        k_tiles = cute.size(mB, mode=[1]) // self.cta_k
        if cutlass.const_expr(self.split_k > 1):
            base = k_tiles // self.split_k
            extra = k_tiles - base * self.split_k
            k_tile_count = base
            k_tile_start = split_rank * base + extra
            if split_rank < extra:
                k_tile_count = base + 1
                k_tile_start = split_rank * base + split_rank
            cute.arch.cluster_wait()
        else:
            k_tile_count = k_tiles
            k_tile_start = Int32(0)

        gA = cute.local_tile(
            mA,
            cute.slice_(mnk_tiler, (None, 0, None)),
            (None, None, None),
        )
        tCgA = tiled_mma.get_slice(0).partition_A(gA)
        tAsA, tAgA = cpasync.tma_partition(
            tma_atom_a,
            0,
            cute.make_layout(1),
            cute.group_modes(sA, 0, 3),
            cute.group_modes(tCgA, 0, 3),
        )

        if warp_idx == 0:
            cpasync.prefetch_descriptor(tma_atom_a)
            self.dma_warp_a(
                weight_full,
                weight_empty,
                tma_atom_a,
                tAgA[(None, bidx, None, l_idx)],
                tAsA,
                cute.size_in_bytes(
                    ab_dtype,
                    cute.slice_(a_smem_layout_staged, (None, None, None, 0)),
                ),
                k_tile_start,
                k_tile_count,
            )
        elif warp_idx == 1:
            self.dma_warp(
                bar_full,
                bar_empty,
                bar_tma_epilog,
                cute.local_tile(mB, (self.cta_n, self.cta_k), (n_idx, None, l_idx)),
                sB,
                cute_ext.get_cta_v_map_ab(mB, mnk_tiler, tiled_mma, "B"),
                k_tile_start,
                k_tile_count,
                False,
            )
        elif warp_idx == 3:
            if cutlass.const_expr(self.forecast > 0):
                # Four CTAs partition each predicted expert's W13. A wrong prediction only warms unused bytes.
                worker = block_idx[0] * Int32(self.split_k) + block_idx[1]
                if worker < 16:
                    long_context = _route_load(kv_length) > Int32(32768 * 16)
                    if long_context == cutlass.const_expr(self.prefetch_frequent_at_long_context):
                        lane = cute.arch.lane_idx()
                        entries = [
                            _route_load(prior_ids + Int64(lane + 32 * i) * 4) for i in range(4)
                        ]
                        selected = Int32(0)
                        for _ in cutlass.range(0, worker // 4 + 1, 1, unroll=1):
                            selected = _route_max(
                                cutlass.max(
                                    cutlass.max(entries[0], entries[1]),
                                    cutlass.max(entries[2], entries[3]),
                                )
                            )
                            for i in cutlass.range_constexpr(4):
                                entries[i] = cutlass.select_(
                                    entries[i] == selected, Int32(0), entries[i]
                                )
                        expert = Int32(1023) - (selected & Int32(1023))
                        valid = (selected > 0) & (expert >= 0) & (expert < 448)
                        if cutlass.const_expr(self.prefetch_frequent_at_long_context):
                            # The high bits are the number of preceding rows routed to this expert.
                            valid = valid & (selected >= Int32(4 << 10))
                        if valid:
                            hint_address = expert_w1 + Int64(expert) * Int64(1376256)
                            for segment in cutlass.range_constexpr(6):
                                chunk = (worker & 3) + 4 * segment
                                if chunk < 21:
                                    with cute.arch.elect_one():
                                        prefetch_l2_64k(hint_address + Int64(chunk) * 65536)
        elif warp_idx == 2:
            self.mma_warp(
                weight_full,
                weight_empty,
                bar_full,
                bar_empty,
                bar_mma_epilog,
                bar_tmem_alloc,
                tiled_mma,
                sA,
                sB,
                tmem_base_ptr,
                acc_layout,
                self.cta_k // cute.size(tiled_mma.shape_mnk, mode=[2]),
                k_tile_count,
            )
        elif warp_idx >= 4:
            if cutlass.const_expr(self.prefetch_qkvg):
                # The four epilogue warps prefetch K tiles 39 through 50 of the
                # 56-tile TP8 projection while the main loop reads the first tiles.
                for section in cutlass.range_constexpr(3):
                    tile = Int32(39) + warp_idx - 4 + Int32(section * 4)
                    if tile < k_tile_count:
                        with cute.arch.elect_one():
                            cute.prefetch(tma_atom_a, tAgA[(None, bidx, tile, l_idx)])
            if cutlass.const_expr(self.verify_qkvg):
                # While the first six K tiles fill shared memory, each epilogue
                # warp warms a disjoint weight stripe in L2 without taking a slot.
                verify_tile = k_tile_start + stages + (warp_idx - 4)
                if k_tile_count >= stages + self.epilog_threads // 32:
                    with cute.arch.elect_one():
                        cute.prefetch(tma_atom_a, tAgA[(None, bidx, verify_tile, l_idx)])
            if cutlass.const_expr(self.fuse_gate):
                self.epilog_warp_gated(
                    bar_mma_epilog,
                    bar_tmem_alloc,
                    tmem_base_ptr,
                    acc_layout,
                    sA,
                    mC,
                    mBias,
                    bidx,
                    n_idx,
                    l_idx,
                    cute.arch.thread_idx()[0] - 128,
                    mC.element_type,
                    utils.LayoutEnum.from_tensor(mC),
                    mailbox,
                    bar_reduce,
                    split_rank,
                )
            else:
                self.epilog_warp(
                    bar_tma_epilog,
                    bar_mma_epilog,
                    bar_tmem_alloc,
                    tmem_base_ptr,
                    acc_layout,
                    cute.local_tile(mC, c_tiler_mn, (bidx, n_idx, l_idx)),
                    cute.local_tile(mBias, c_tiler_mn, (bidx, n_idx, l_idx)),
                    cute.arch.thread_idx()[0] - 128,
                    mC.element_type,
                    utils.LayoutEnum.from_tensor(mC),
                    mailbox,
                    bar_reduce,
                    split_rank,
                )

    @cute.experimental.jit
    def dma_warp_a(
        self,
        bar_full,
        bar_empty,
        tma_atom_a: cute.CopyAtom,
        tAgA_slice: cute.Tensor,
        tAsA: cute.Tensor,
        tx_bytes: cutlass.Constexpr,
        k_tile_start: cutlass.Int32,
        k_tile_count: cutlass.Int32,
    ):
        stages = self.num_ab_stage
        empty_phase = Int32(1)
        for k_tile in cutlass.range(k_tile_count, unroll=1):
            stage = k_tile % stages
            _mbarrier_test_wait_cta(bar_empty + stage, empty_phase)
            with cute.arch.elect_one():
                cute.arch.mbarrier_arrive_and_expect_tx(bar_full + stage, tx_bytes)
            cute.copy(
                tma_atom_a,
                tAgA_slice[(None, k_tile_start + k_tile)],
                tAsA[(None, stage)],
                tma_bar_ptr=bar_full + stage,
                cache_policy=Int64(_EVICT_FIRST),
            )
            if stage == stages - 1:
                empty_phase = empty_phase ^ 1

        self._drain_producer(bar_empty, empty_phase, k_tile_count)

    @cute.experimental.jit
    def dma_warp(
        self,
        bar_full,
        bar_empty,
        bar_tma_epilog,
        g_tile: cute.Tensor,
        s_tile: cute.Tensor,
        cta_v_map: cute.Layout,
        k_tile_start: cutlass.Int32,
        k_tile_count: cutlass.Int32,
        is_a: cutlass.Constexpr,
    ):
        stages = self.num_ab_stage
        early_preexit = cutlass.const_expr(self.num_ab_stage <= 3)
        if cutlass.const_expr(not is_a and self.use_pdl):
            cute.arch.griddepcontrol_wait()
            # Short-K tactics (<= 3 stages, all K tiles resident up front) release dependents
            # immediately after ACQBULK; deeper-K pipelines fire after issuing the K loop so
            # downstream kernels do not contend for HBM bandwidth mid-stream.
            if cutlass.const_expr(early_preexit):
                cute.arch.griddepcontrol_launch_dependents()

        empty_phase = Int32(1)
        for k_tile in cutlass.range(k_tile_count, unroll=1):
            stage = k_tile % stages
            _mbarrier_test_wait_cta(bar_empty + stage, empty_phase)
            with cute.arch.elect_one():
                cute.arch.mbarrier_arrive_and_expect_tx(
                    bar_full + stage,
                    cute.size_in_bytes(
                        s_tile.element_type,
                        cute.slice_(s_tile.layout, (None, None, None, 0)),
                    ),
                )
            cute_ext.tma_load(
                g_tile[None, None, k_tile_start + k_tile],
                s_tile[None, None, None, stage],
                (bar_full + stage).value,
                cta_v_map=cta_v_map,
                tma_operation_type=self.tma_op,
                update_expect_tx=False,
            )
            if cutlass.const_expr(
                not is_a and self.use_pdl and not early_preexit and self.release_ahead > 0
            ):
                if k_tile + Int32(self.release_ahead + 1) == k_tile_count:
                    cute.arch.griddepcontrol_launch_dependents()
            if stage == stages - 1:
                empty_phase = empty_phase ^ 1

        # Release dependents from the activation warp so PREEXIT is strictly ordered after
        # ACQBULK even when k_tile_count <= ab_stages (or <= release_ahead), while still firing
        # ab_stages K tiles ahead of MMA completion.
        if cutlass.const_expr(not is_a and self.use_pdl and not early_preexit):
            if cutlass.const_expr(self.release_ahead == 0):
                cute.arch.griddepcontrol_launch_dependents()
            elif k_tile_count <= Int32(self.release_ahead):
                cute.arch.griddepcontrol_launch_dependents()
        if cutlass.const_expr(not is_a and self.has_bias):
            cute.arch.mbarrier_arrive(bar_tma_epilog)
        self._drain_producer(bar_empty, empty_phase, k_tile_count)

    @cute.experimental.jit
    def _drain_producer(
        self,
        bar_empty,
        empty_phase: cutlass.Int32,
        k_tile_count: cutlass.Int32,
    ):
        stages = self.num_ab_stage
        for tail in cutlass.range(stages, unroll=1):
            stage = (tail + k_tile_count) % stages
            _mbarrier_test_wait_cta(bar_empty + stage, empty_phase)
            if stage == stages - 1:
                empty_phase = empty_phase ^ 1

    @cute.experimental.jit
    def mma_warp(
        self,
        weight_full,
        weight_empty,
        bar_full,
        bar_empty,
        bar_mma_epilog,
        bar_tmem_alloc,
        tiled_mma: cute.TiledMma,
        sA: cute.Tensor,
        sB: cute.Tensor,
        tmem_base_ptr,
        acc_layout: cutlass.Constexpr,
        mma_inst_tile_k: cutlass.Constexpr,
        k_tile_count: cutlass.Int32,
    ):
        num_tmem_cols = self.num_tmem_cols
        cute.arch.alloc_tmem(num_tmem_cols, tmem_base_ptr, is_two_cta=False)
        _tcgen05_fence(before=True)
        cute.arch.mbarrier_arrive(bar_tmem_alloc)
        cute.arch.relinquish_tmem_alloc_permit(is_two_cta=False)

        tmem_ptr = cute.arch.retrieve_tmem_ptr(self.acc_dtype, 16, tmem_base_ptr)
        accumulator = cute.make_tensor(tmem_ptr, acc_layout)[None, None, None, 0]
        mma_atom = cute.make_mma_atom(tiled_mma.op)
        staged = Int32(0)
        if cutlass.const_expr(self.stage_weights):
            # A and B have separate credits. Release a shared weight stage as soon as its
            # copy into tensor memory finishes, allowing the immutable-weight TMA to refill it.
            for tile in cutlass.range_constexpr(_WEIGHT_TMEM_TILES):
                if staged == tile and cute.arch.make_warp_uniform(_activation_ready(bar_full)) == 0:
                    weight_stage = tile % self.num_ab_stage
                    _mbarrier_test_wait_cta(
                        weight_full + weight_stage, Int32((tile // self.num_ab_stage) % 2)
                    )
                    _tcgen05_fence(before=False)
                    with cute.arch.elect_one():
                        for block in cutlass.range_constexpr(8):
                            address = (
                                sA.iterator.toint()
                                + weight_stage * 32768
                                + (block // 4) * 16384
                                + (block % 4) * 32
                            )
                            tile_column = _WEIGHT_TMEM_BASE + tile * 64 + block * 8
                            _copy_bf16_weight(
                                tmem_ptr.toint() + tile_column, _bf16_k_major_descriptor(address)
                            )
                        tcgen05.commit(weight_empty + weight_stage, None, self.cta_group)
                    staged += 1
        full_phase = Int32(0)
        for k_tile in cutlass.range(k_tile_count, unroll=1):
            stage = k_tile % self.num_ab_stage
            _mbarrier_test_wait_cta(bar_full + stage, full_phase)
            if cutlass.const_expr(self.stage_weights) and k_tile < staged:
                _tcgen05_fence(before=False)
                with cute.arch.elect_one():
                    for block in cutlass.range_constexpr(8):
                        address = (
                            sB.iterator.toint()
                            + stage * 2048
                            + (block // 4) * 1024
                            + (block % 4) * 32
                        )
                        tile_column = _WEIGHT_TMEM_BASE + k_tile * 64 + block * 8
                        _mma_with_tmem_weight(
                            tmem_ptr.toint(),
                            tmem_ptr.toint() + tile_column,
                            _bf16_k_major_descriptor(address),
                            Int32((k_tile != 0) | (block != 0)),
                        )
            else:
                if cutlass.const_expr(self.stage_weights):
                    _mbarrier_test_wait_cta(weight_full + stage, full_phase)
                _tcgen05_fence(before=False)
                for k_block in range(mma_inst_tile_k):
                    if k_block == 0:
                        mma_atom.set(tcgen05.Field.ACCUMULATE, k_tile != 0)
                    else:
                        mma_atom.set(tcgen05.Field.ACCUMULATE, True)
                    cute_ext.dot(
                        mma_atom,
                        cute.append_ones(sA[None, None, k_block, stage], up_to_rank=3),
                        cute.append_ones(sB[None, None, k_block, stage], up_to_rank=3),
                        accumulator,
                    )
                if cutlass.const_expr(self.stage_weights):
                    with cute.arch.elect_one():
                        tcgen05.commit(weight_empty + stage, None, self.cta_group)
            with cute.arch.elect_one():
                tcgen05.commit(bar_empty + stage, None, self.cta_group)
            if stage == self.num_ab_stage - 1:
                full_phase = full_phase ^ 1

        with cute.arch.elect_one():
            tcgen05.commit(bar_mma_epilog, None, self.cta_group)
        # Ensure phase 0 (allocation + epilogue first arrival) completes before arriving on phase 1.
        _mbarrier_test_wait_cta(bar_tmem_alloc, Int32(0))
        cute.arch.mbarrier_arrive(bar_tmem_alloc)
        _mbarrier_test_wait_cta(bar_tmem_alloc, Int32(1))
        _tcgen05_fence(before=False)
        cute.arch.dealloc_tmem(tmem_ptr, num_tmem_cols, is_two_cta=False)

    @cute.experimental.jit
    def epilog_warp(
        self,
        bar_tma_epilog,
        bar_mma_epilog,
        bar_tmem_alloc,
        tmem_base_ptr,
        acc_layout: cutlass.Constexpr,
        gD_tile: cute.Tensor,
        gBias_tile: cute.Tensor,
        epi_tid: cutlass.Int32,
        c_dtype: cutlass.Constexpr,
        d_layout: cutlass.Constexpr,
        mailbox,
        bar_reduce,
        split_rank: cutlass.Int32,
    ):
        # Wait until MMA publishes the TMEM base pointer.
        cute.arch.mbarrier_arrive(bar_tmem_alloc)
        _mbarrier_test_wait_cta(bar_tmem_alloc, Int32(0))
        _tcgen05_fence(before=False)

        acc_view = cute.make_tensor(
            cute.arch.retrieve_tmem_ptr(self.acc_dtype, 16, tmem_base_ptr),
            acc_layout,
        )[((None, None), 0, 0, 0)]

        epi_tile = (self.cta_m, self.cta_n)
        tiled_copy_t2r = cute.nvgpu.tcgen05.make_tmem_copy(
            sm100_utils.get_tmem_load_op(
                (self.cta_m, self.cta_n, self.cta_k),
                d_layout,
                c_dtype,
                self.acc_dtype,
                epi_tile,
                False,
            ),
            acc_view,
        )
        gD_epi = cute.flat_divide(gD_tile, epi_tile)

        rmem_layout = cute_ext.make_t2r_rmem_layout(tiled_copy_t2r, gD_epi, epi_tid)
        rAcc = cute_ext.allocate(
            self.acc_dtype,
            cute.AddressSpace.rmem,
            rmem_layout,
            alignment=32,
        )
        rD = cute_ext.allocate(
            c_dtype,
            cute.AddressSpace.rmem,
            rmem_layout,
            alignment=32,
        )
        thr_t2r = tiled_copy_t2r.get_slice(epi_tid)

        if cutlass.const_expr(self.has_bias):
            bias_dtype = gBias_tile.element_type
            rBias = cute_ext.allocate(
                bias_dtype,
                cute.AddressSpace.rmem,
                rmem_layout,
                alignment=32,
            )
            rBiasAcc = cute_ext.allocate(
                self.acc_dtype,
                cute.AddressSpace.rmem,
                rmem_layout,
                alignment=32,
            )
            if split_rank == OWNER_RANK:
                _mbarrier_test_wait_cta(bar_tma_epilog, Int32(0))
                cute_ext.partition_and_copy(
                    cute.make_tiled_copy_D(
                        cute.make_copy_atom(cute.nvgpu.CopyUniversalOp(), bias_dtype),
                        tiled_copy_t2r,
                    ).get_slice(epi_tid),
                    cute.flat_divide(gBias_tile, epi_tile)[None, None, 0, 0],
                    rBias,
                )
                rBiasAcc.store(rBias.load().to(self.acc_dtype))

        _mbarrier_test_wait_cta(bar_mma_epilog, Int32(0))
        _tcgen05_fence(before=False)
        cute_ext.partition_and_copy(thr_t2r, acc_view, rAcc)
        cute.arch.fence_view_async_tmem_load()
        _tcgen05_fence(before=True)
        cute.arch.mbarrier_arrive(bar_tmem_alloc)

        # Peers publish FP32 partials in 16-byte thread-interleaved groups (1-way conflict-free);
        # rank 0 reduces in rank order with packed FADD2 and stores once.
        if cutlass.const_expr(self.split_k > 1):
            assert cute.size(rmem_layout) == self.mailbox_elements // (
                (self.split_k - 1) * self.epilog_threads
            )
            values_per_thread = cutlass.const_expr(cute.size(rmem_layout))
            values_per_peer = cutlass.const_expr(self.epilog_threads * values_per_thread)
            group_stride = cutlass.const_expr(self.epilog_threads * 4)
            if split_rank != OWNER_RANK:
                peer_base = (split_rank - Int32(1)) * values_per_peer + epi_tid * Int32(4)
                for value_idx in cutlass.range_constexpr(0, values_per_thread, 4):
                    group = cutlass.const_expr(value_idx // 4)
                    _store_shared_remote_v4(
                        rAcc[value_idx],
                        rAcc[value_idx + 1],
                        rAcc[value_idx + 2],
                        rAcc[value_idx + 3],
                        mailbox.iterator + peer_base + Int32(group * group_stride),
                        bar_reduce,
                        Int32(OWNER_RANK),
                    )
            else:
                if epi_tid == 0:
                    cute.arch.mbarrier_arrive_and_expect_tx(
                        bar_reduce, self.expected_transaction_bytes
                    )
                _mbarrier_test_wait_cluster(bar_reduce, Int32(0))
                tid_off = epi_tid * Int32(4)
                for peer in cutlass.range_constexpr(self.split_k - 1):
                    peer_off = Int32(peer * values_per_peer) + tid_off
                    for value_idx in cutlass.range_constexpr(0, values_per_thread, 4):
                        group = cutlass.const_expr(value_idx // 4)
                        p0, p1, p2, p3 = _load_shared_f32x4(
                            mailbox.iterator + peer_off + Int32(group * group_stride)
                        )
                        s0, s1 = _add_f32x2(rAcc[value_idx], rAcc[value_idx + 1], p0, p1)
                        s2, s3 = _add_f32x2(rAcc[value_idx + 2], rAcc[value_idx + 3], p2, p3)
                        rAcc[value_idx] = s0
                        rAcc[value_idx + 1] = s1
                        rAcc[value_idx + 2] = s2
                        rAcc[value_idx + 3] = s3

        if split_rank == OWNER_RANK:
            if cutlass.const_expr(self.has_bias):
                rAcc.store(rAcc.load() + rBiasAcc.load())

            rD.store(rAcc.load().to(c_dtype))
            # Preserve TMEM coordinates; the copy predicates output tails.
            cute_ext.partition_and_copy(thr_t2r, rD, gD_epi[None, None, 0, 0])

    @cute.experimental.jit
    def epilog_warp_gated(
        self,
        bar_mma_epilog,
        bar_tmem_alloc,
        tmem_base_ptr,
        acc_layout: cutlass.Constexpr,
        sA: cute.Tensor,
        mC: cute.Tensor,
        table: cute.Tensor,
        bidx: cutlass.Int32,
        n_idx: cutlass.Int32,
        l_idx: cutlass.Int32,
        epi_tid: cutlass.Int32,
        c_dtype: cutlass.Constexpr,
        d_layout: cutlass.Constexpr,
        mailbox,
        bar_reduce,
        split_rank: cutlass.Int32,
    ):
        """Apply the gated activation to paired gate and up weight tiles."""
        cute.arch.mbarrier_arrive(bar_tmem_alloc)
        _mbarrier_test_wait_cta(bar_tmem_alloc, Int32(0))
        _tcgen05_fence(before=False)

        acc_view = cute.make_tensor(
            cute.arch.retrieve_tmem_ptr(self.acc_dtype, 16, tmem_base_ptr),
            acc_layout,
        )[((None, None), 0, 0, 0)]

        sOut_ptr = cute.recast_ptr(sA.iterator, dtype=self.acc_dtype)
        sOut = cute.make_tensor(
            sOut_ptr,
            cute.make_layout((self.cta_m, self.cta_n), stride=(1, self.cta_m)),
        )
        epi_tile = (self.cta_m, self.cta_n)
        tiled_copy_t2r = cute.nvgpu.tcgen05.make_tmem_copy(
            sm100_utils.get_tmem_load_op(
                (self.cta_m, self.cta_n, self.cta_k),
                d_layout,
                c_dtype,
                self.acc_dtype,
                epi_tile,
                False,
            ),
            acc_view,
        )
        sOut_epi = cute.flat_divide(sOut, epi_tile)
        rmem_layout = cute_ext.make_t2r_rmem_layout(tiled_copy_t2r, sOut_epi, epi_tid)
        rAcc = cute_ext.allocate(
            self.acc_dtype,
            cute.AddressSpace.rmem,
            rmem_layout,
            alignment=32,
        )
        thr_t2r = tiled_copy_t2r.get_slice(epi_tid)

        _mbarrier_test_wait_cta(bar_mma_epilog, Int32(0))
        _tcgen05_fence(before=False)
        cute_ext.partition_and_copy(thr_t2r, acc_view, rAcc)
        cute.arch.fence_view_async_tmem_load()
        _tcgen05_fence(before=True)
        cute.arch.mbarrier_arrive(bar_tmem_alloc)

        if cutlass.const_expr(self.split_k > 1):
            assert cute.size(rmem_layout) == self.mailbox_elements // (
                (self.split_k - 1) * self.epilog_threads
            )
            values_per_thread = cutlass.const_expr(cute.size(rmem_layout))
            values_per_peer = cutlass.const_expr(self.epilog_threads * values_per_thread)
            group_stride = cutlass.const_expr(self.epilog_threads * 4)
            if split_rank != OWNER_RANK:
                peer_base = (split_rank - Int32(1)) * values_per_peer + epi_tid * Int32(4)
                for value_idx in cutlass.range_constexpr(0, values_per_thread, 4):
                    group = cutlass.const_expr(value_idx // 4)
                    _store_shared_remote_v4(
                        rAcc[value_idx],
                        rAcc[value_idx + 1],
                        rAcc[value_idx + 2],
                        rAcc[value_idx + 3],
                        mailbox.iterator + peer_base + Int32(group * group_stride),
                        bar_reduce,
                        Int32(OWNER_RANK),
                    )
            else:
                if epi_tid == 0:
                    cute.arch.mbarrier_arrive_and_expect_tx(
                        bar_reduce, self.expected_transaction_bytes
                    )
                _mbarrier_test_wait_cluster(bar_reduce, Int32(0))
                tid_off = epi_tid * Int32(4)
                for peer in cutlass.range_constexpr(self.split_k - 1):
                    peer_off = Int32(peer * values_per_peer) + tid_off
                    for value_idx in cutlass.range_constexpr(0, values_per_thread, 4):
                        group = cutlass.const_expr(value_idx // 4)
                        p0, p1, p2, p3 = _load_shared_f32x4(
                            mailbox.iterator + peer_off + Int32(group * group_stride)
                        )
                        s0, s1 = _add_f32x2(rAcc[value_idx], rAcc[value_idx + 1], p0, p1)
                        s2, s3 = _add_f32x2(rAcc[value_idx + 2], rAcc[value_idx + 3], p2, p3)
                        rAcc[value_idx] = s0
                        rAcc[value_idx + 1] = s1
                        rAcc[value_idx + 2] = s2
                        rAcc[value_idx + 3] = s3

        if split_rank == OWNER_RANK:
            # Stage reduced FP32 tile into idle sA SMEM (zero extra SMEM bytes), then apply
            # vectorized SiLU-and-mul and coalesced 32-bit stores directly to mC [N_out, M].
            cute_ext.partition_and_copy(thr_t2r, rAcc, sOut_epi[None, None, 0, 0])
            _epilog_bar_sync()

            half = cutlass.const_expr(self.cta_m // 2)
            half_pairs = cutlass.const_expr(half // 2)
            pairs_per_thread = cutlass.const_expr((half * self.cta_n) // (2 * self.epilog_threads))
            n_out_total = cute.size(mC, mode=[0])
            m_total = cute.size(mC, mode=[1])
            out_base = Int64(mC.iterator.toint())
            batch_row_base = Int64(l_idx) * Int64(m_total)
            tile_feat_base = Int64(bidx) * Int64(half)
            tile_tok_base = n_idx * Int32(self.cta_n)

            for pair_step in cutlass.range_constexpr(pairs_per_thread):
                pair_idx = Int32(pair_step * self.epilog_threads) + epi_tid
                f2 = (pair_idx % Int32(half_pairs)) * Int32(2)
                tok = pair_idx // Int32(half_pairs)
                tok_global = tile_tok_base + tok
                feat_global = tile_feat_base + Int64(f2)
                if tok_global < m_total and feat_global < Int64(n_out_total):
                    smem_off = tok * Int32(self.cta_m) + f2
                    g0, g1 = _load_shared_f32x2(sOut_ptr + smem_off)
                    u0, u1 = _load_shared_f32x2(sOut_ptr + smem_off + Int32(half))
                    if cutlass.const_expr(self.fuse_situ):
                        packed = _situ_mul_bf16x2(g0, g1, u0, u1, table)
                    else:
                        packed = _silu_mul_bf16x2(g0, g1, u0, u1)
                    addr = out_base + (
                        (batch_row_base + Int64(tok_global)) * Int64(n_out_total) + feat_global
                    ) * Int64(2)
                    _store_global_b32(addr, packed)


ChunkedSplitKGemmKernel.kernel.set_name_prefix(
    ChunkedSplitKGemmKernel.__name__, remove_cutlass_symbol=True, keep_mangled_name=False
)


@cute.experimental.jit
def _bmm_no_bias(
    gemm_op: cutlass.Constexpr,
    a: cute.Tensor,
    b: cute.Tensor,
    c: cute.Tensor,
    stream: _cuda.CUstream,
    table: Optional[cute.Tensor] = None,
):
    c = cute.make_tensor(c.iterator, cute.select(c.layout, mode=[1, 2, 0]))
    gemm_op(
        cute.make_tensor(a.iterator, cute.select(a.layout, mode=[1, 2, 0])),
        cute.make_tensor(b.iterator, cute.select(b.layout, mode=[2, 1, 0])),
        c,
        c if cutlass.const_expr(table is None) else table,
        stream,
    )


@cute.experimental.jit
def _bmm_with_route_hint(
    op: cutlass.Constexpr,
    a: cute.Tensor,
    b: cute.Tensor,
    c: cute.Tensor,
    hist: Int64,
    weights: Int64,
    kv_length: Int64,
    stream: _cuda.CUstream,
):
    v = cute.make_tensor(c.iterator, cute.select(c.layout, mode=[1, 2, 0]))
    op(
        cute.make_tensor(a.iterator, cute.select(a.layout, mode=[1, 2, 0])),
        cute.make_tensor(b.iterator, cute.select(b.layout, mode=[2, 1, 0])),
        v,
        v,
        stream,
        hist,
        weights,
        kv_length,
    )


def _from_dlpack_dynamic(tensor: torch.Tensor, leading_dim: int, assumed_align: int = 32):
    return from_dlpack(tensor.detach(), assumed_align=assumed_align).mark_layout_dynamic(
        leading_dim=leading_dim
    )


def _detect_leading_dim(tensor: torch.Tensor) -> int:
    # Ignore synthetic batch stride, including 1x1.
    for dim, stride in enumerate(tensor.stride()[1:], start=1):
        if stride == 1:
            return dim
    raise ValueError("tensor has no stride-1 dimension")


def _make_layout_tensor(
    shape: tuple[int, ...],
    dtype: torch.dtype,
    leading_dim: int,
    device: torch.device,
) -> torch.Tensor:
    permutation = [dim for dim in range(len(shape)) if dim != leading_dim] + [leading_dim]
    return torch.empty(
        tuple(shape[dim] for dim in permutation), dtype=dtype, device=device
    ).permute([permutation.index(dim) for dim in range(len(shape))])


def _make_compile_repr_tensors(
    dtype: torch.dtype,
    a_leading: int,
    b_leading: int,
    c_leading: int,
    device: torch.device,
    *,
    fuse_swiglu: bool = False,
):
    m, n, k, batch = 128 if fuse_swiglu else 64, 8, _CTA_K, 1
    c_n = m // 2 if fuse_swiglu else n
    # Match _to_cute_swap shapes: A=[1, N, K], B=[1, K, M], C=[1, N_out, M].
    if fuse_swiglu:
        shapes = (
            ((batch, m, k), a_leading),
            ((batch, k, n), b_leading),
            ((batch, c_n, n), c_leading),
        )
    else:
        shapes = (
            ((batch, n, k), a_leading),
            ((batch, k, m), b_leading),
            ((batch, n, m), c_leading),
        )
    return tuple(
        _from_dlpack_dynamic(_make_layout_tensor(shape, dtype, leading_dim, device), leading_dim)
        for shape, leading_dim in shapes
    )


def _to_cute_swap(a: torch.Tensor, b: torch.Tensor, out: torch.Tensor):
    tensors = (
        b.unsqueeze(0).transpose(-2, -1),
        a.unsqueeze(0).transpose(-2, -1),
        out.unsqueeze(0).transpose(-2, -1),
    )
    leading_dims = tuple(_detect_leading_dim(tensor) for tensor in tensors)
    return (
        *(
            _from_dlpack_dynamic(tensor, leading_dim)
            for tensor, leading_dim in zip(tensors, leading_dims, strict=True)
        ),
        leading_dims,
    )


def _arch_for_device(device_index: int) -> str:
    if torch.cuda.get_device_capability(device_index) == (10, 7):
        return "sm_107"
    return "sm_100"


@functools.cache
def _is_sm103(device_index: int) -> bool:
    return torch.cuda.get_device_capability(device_index) == (10, 3)


_compiled_tactics = {}
_tactic_compile_lock = threading.Lock()


def _compiled(
    config: SplitKConfig,
    pdl: bool,
    leading_dims: Tuple[int, int, int],
    device: int,
    dtype: torch.dtype = torch.bfloat16,
    fuse_swiglu: bool = False,
    fuse_situ: bool = False,
    release_ahead: int = 0,
    forecast: int = 0,
    stage_weights: bool = False,
    prefetch_frequent_at_long_context: bool = False,
    prefetch_qkvg: bool = False,
):
    """The kernel compiled for ``config`` on ``device`` (one JIT per key; before CUDA-graph capture)."""
    key = (
        config,
        pdl,
        leading_dims,
        device,
        dtype,
        fuse_swiglu,
        fuse_situ,
        release_ahead,
        forecast,
        stage_weights,
        prefetch_frequent_at_long_context,
        prefetch_qkvg,
    )
    hit = _compiled_tactics.get(key)
    if hit is not None:
        return hit
    with _tactic_compile_lock:
        if key not in _compiled_tactics:
            _compiled_tactics[key] = _compile_tactic(
                config,
                pdl,
                leading_dims,
                device,
                dtype,
                fuse_swiglu,
                fuse_situ,
                release_ahead,
                forecast,
                stage_weights,
                prefetch_frequent_at_long_context,
                prefetch_qkvg,
            )
        return _compiled_tactics[key]


def _compile_tactic(
    config: SplitKConfig,
    pdl: bool,
    leading_dims: Tuple[int, int, int],
    device: int,
    dtype: torch.dtype = torch.bfloat16,
    fuse_swiglu: bool = False,
    fuse_situ: bool = False,
    release_ahead: int = 0,
    forecast: int = 0,
    stage_weights: bool = False,
    prefetch_frequent_at_long_context: bool = False,
    prefetch_qkvg: bool = False,
):
    """The kernel compiled for ``config`` on ``device`` (one JIT per key; before CUDA-graph capture)."""
    cuda_device = torch.device("cuda", device)
    with torch.cuda.device(cuda_device):
        kernel = ChunkedSplitKGemmKernel(
            tactic=SplitKTactic(*config),
            use_pdl=pdl,
            has_bias=False,
            fuse_swiglu=fuse_swiglu,
            fuse_situ=fuse_situ,
            arch=_arch_for_device(device),
            release_ahead=release_ahead,
            stage_weights=stage_weights,
            prefetch_qkvg=prefetch_qkvg,
        )
        compile_tensors = _make_compile_repr_tensors(
            dtype, *leading_dims, cuda_device, fuse_swiglu=fuse_swiglu or fuse_situ
        )
        stream = _cuda.CUstream(torch.cuda.current_stream(cuda_device).cuda_stream)
        if forecast:
            kernel.forecast = forecast
            kernel.prefetch_frequent_at_long_context = prefetch_frequent_at_long_context
            return cute_ext.compile(
                _bmm_with_route_hint,
                kernel,
                *compile_tensors,
                Int64(0),
                Int64(0),
                Int64(0),
                stream,
            )
        if fuse_situ:
            table = from_dlpack(torch.empty(2 << 16, dtype=torch.float32, device=cuda_device))
            return cute_ext.compile(_bmm_no_bias, kernel, *compile_tensors, stream, table)
        return cute_ext.compile(_bmm_no_bias, kernel, *compile_tensors, stream)


def validate_config(config: SplitKConfig, m: int, k: int, *, fuse_swiglu: bool = False) -> None:
    """Raise ValueError when ``config`` cannot serve ``[m, k]`` rows.

    Accepts narrow token tiles up to 32 rows or wide token tiles (a multiple of 8 up to
    :data:`WIDE_MMA_N_MAX` on 64-row weight tiles, of 16 on 128-row ones) at any row count, with
    ``split_k`` in 1..8 and its stages and mailbox inside shared memory.
    """
    mma_m, mma_n, split_k, stages = config
    narrow = mma_n in _SUPPORTED_MMA_N and m <= _MAX_M
    wide = mma_n % (8 if mma_m == 64 else 16) == 0 and 8 <= mma_n <= WIDE_MMA_N_MAX
    smem_alias_ok = not fuse_swiglu or (mma_n * _FP32_BYTES <= _CTA_K * _AB_ELEMENT_BYTES * stages)
    if (
        mma_m not in _SUPPORTED_MMA_M
        or not (narrow or wide)
        or split_k not in _SUPPORTED_SPLIT_K
        or m < 1
        or k % _CTA_K
        or k // _CTA_K < split_k
        or not _MIN_AB_STAGES <= stages <= _MAX_AB_STAGES
        or not smem_alias_ok
        or smem_bytes(SplitKTactic(*config), stages) > _SMEM_CAPACITY_BYTES
    ):
        raise ValueError(f"no chunked split-K config {config} for M={m}, K={k}")


def permute_gate_up_weight(weight: torch.Tensor, cta_m: int) -> torch.Tensor:
    """Permute ``[2 * inter, K]`` ``[gate; up]`` rows into per-``cta_m`` ``[gate_half; up_half]`` tiles."""
    if weight.ndim != 2:
        raise ValueError(f"weight must be 2D [2 * inter, K]; got {tuple(weight.shape)}")
    n_total, k = weight.shape
    if cta_m not in _SUPPORTED_MMA_M or n_total % cta_m != 0:
        raise ValueError(
            f"weight rows ({n_total}) must be a multiple of cta_m ({cta_m} in {_SUPPORTED_MMA_M})"
        )
    inter = n_total // 2
    half = cta_m // 2
    g = weight[:inter].reshape(inter // half, half, k)
    u = weight[inter:].reshape(inter // half, half, k)
    return torch.stack((g, u), dim=1).reshape(n_total, k).contiguous()


def dspark_fused_gate_up_silu_enabled() -> bool:
    """Whether the fused ChunkedSplitK gate_up + SiLU-and-mul path is enabled."""
    return os.environ.get("TRTLLM_K31_DSPARK_FUSED_GATE_UP_SILU", "1") != "0"


def dspark_gate_up_swiglu_config(m: int, n_gate_up: int, k: int) -> Optional[SplitKConfig]:
    """Select a ChunkedSplitK fused-SwiGLU tactic for DSpark ``gate_up_proj [n_gate_up, k]``."""
    if m < 1 or m > 64 or k % _CTA_K != 0 or n_gate_up % 64 != 0:
        return None
    k_tiles = k // _CTA_K
    if k_tiles < 1:
        return None

    # Measured SM103 tactics for K=7168 across TP32 (896), TP16 (1792), TP8 (3584), and D=128 variants.
    if k == 7168:
        if n_gate_up == 896:  # TP32 (2 * 14336 / 32)
            if m <= 8:
                return (64, 8, 4, 10)
            if m <= 16:
                return (64, 16, 4, 9)
            if m <= 32:
                return (64, 32, 4, 7)
            return (64, 64, 4, 5)
        if n_gate_up == 1792:  # TP16 (2 * 14336 / 16)
            if m <= 8:
                return (64, 8, 4, 10)
            if m <= 16:
                return (64, 16, 4, 10)
            if m <= 32:
                return (64, 32, 4, 7)
            return (64, 64, 2, 6)
        if n_gate_up == 3584:  # TP8 (2 * 14336 / 8)
            if m <= 8:
                return (64, 8, 2, 10)
            if m <= 16:
                return (64, 16, 2, 9)
            if m <= 32:
                return (64, 32, 2, 8)
            if m <= 48:
                return (64, 48, 2, 7)
            return (64, 64, 2, 5)
        if n_gate_up in (512, 1024, 2048, 4096):  # [16384/tp, 7168] DSpark variants
            split_k = 8 if n_gate_up <= 1024 else (4 if n_gate_up == 2048 else 2)
            if m <= 8:
                return (64, 8, split_k, 4 if split_k == 8 else 8)
            if m <= 16:
                return (64, 16, min(split_k, 8), 4 if split_k == 8 else 8)
            if m <= 32:
                return (64, 32, min(split_k, 4), 7)
            if m <= 48:
                return (64, 48, 2, 7)
            return (64, 64, min(split_k, 2), 5)

    # Generic fallback for arbitrary valid gate_up shapes (e.g. unit tests / other TP sizes).
    mma_m = 64
    mma_n = 8 if m <= 8 else (16 if m <= 16 else (32 if m <= 32 else (48 if m <= 48 else 64)))
    n_tiles = n_gate_up // mma_m
    target_ctas = 112
    split_k = min(8, k_tiles, max(1, target_ctas // max(1, n_tiles)))
    for stages in range(min(k_tiles, 10), 0, -1):
        cfg = (mma_m, mma_n, split_k, stages)
        try:
            validate_config(cfg, m, k, fuse_swiglu=True)
            return cfg
        except ValueError:
            continue
    return None


def run_chunked_splitk(
    a: torch.Tensor, w_t: torch.Tensor, out: torch.Tensor, pdl: bool, config: SplitKConfig
) -> torch.Tensor:
    """``out = a @ w_t`` (``a [M, K]`` row-major, ``w_t [K, N]`` a row-major weight's transpose, BF16)."""
    validate_config(config, a.shape[0], a.shape[1])
    device_index = a.device.index if a.device.index is not None else torch.cuda.current_device()
    with torch.cuda.device(a.device):
        t_a, t_b, t_c, leading_dims = _to_cute_swap(a, w_t, out)
        cfg_tuple = tuple(config)
        release_ahead = 0
        stage_weights = False
        prefetch_qkvg = False
        if (
            pdl
            and a.shape == (8, 7168)
            and a.dtype == torch.bfloat16
            and (
                (out.shape[1] == 3040 and cfg_tuple == (128, 8, 3, 6))
                or (out.shape[1] == 3072 and cfg_tuple == (128, 8, 4, 6))
            )
            and _is_sm103(device_index)
        ):
            release_ahead = 6
            stage_weights = out.shape[1] == 3040
        elif (
            pdl
            and a.shape[1] == 7168
            and a.dtype == torch.bfloat16
            and 33 <= a.shape[0] <= 48
            and out.shape[1] in (3040, 3072)
            and cfg_tuple == (64, 24, 1, 9)
            and _is_sm103(device_index)
        ):
            # The next grid can become resident during the last 18 K tiles.
            # Its grid dependency still protects the completed BF16 output.
            release_ahead = 18
        elif (
            pdl
            and a.shape[1] == 7168
            and a.dtype == torch.bfloat16
            and out.shape[1] == 3808
            and (
                (a.shape[0] == 24 and cfg_tuple == (64, 24, 2, 9))
                or (a.shape[0] == 30 and cfg_tuple == (64, 32, 2, 9))
            )
            and _is_sm103(device_index)
        ):
            # Start the query normalization grid halfway through each 28-tile K partition.
            release_ahead = 14
        elif (
            pdl
            and a.shape[1] == 7168
            and a.dtype == torch.bfloat16
            and out.shape[1] == 6144
            and (
                (a.shape[0] == 24 and cfg_tuple == (64, 24, 1, 9))
                or (a.shape[0] == 30 and cfg_tuple == (64, 32, 1, 8))
            )
            and _is_sm103(device_index)
        ):
            release_ahead = 10
            prefetch_qkvg = True
        if release_ahead:
            from ..moe.route_weight_lookahead import projection_history

            history = projection_history(w_t)
            if history is not None:
                compiled = _compiled(
                    cfg_tuple,
                    bool(pdl),
                    leading_dims,
                    device_index,
                    a.dtype,
                    release_ahead=release_ahead,
                    forecast=4,
                    stage_weights=stage_weights,
                    prefetch_qkvg=prefetch_qkvg,
                    prefetch_frequent_at_long_context=history.long_kda_capture,
                )
                compiled(
                    t_a,
                    t_b,
                    t_c,
                    Int64(history.entries.data_ptr()),
                    Int64(history.up.data_ptr()),
                    Int64(history.kv_lengths.data_ptr()),
                    _cuda.CUstream(torch.cuda.current_stream(a.device).cuda_stream),
                )
                return out
            compiled = _compiled(
                cfg_tuple,
                bool(pdl),
                leading_dims,
                device_index,
                a.dtype,
                release_ahead=release_ahead,
                stage_weights=stage_weights,
                prefetch_qkvg=prefetch_qkvg,
            )
        else:
            compiled = _compiled(cfg_tuple, bool(pdl), leading_dims, device_index, a.dtype)
        compiled(t_a, t_b, t_c, _cuda.CUstream(torch.cuda.current_stream(a.device).cuda_stream))
    return out


def run_chunked_splitk_gate_up(
    a: torch.Tensor,
    weight_t: torch.Tensor,
    out: torch.Tensor,
    pdl: bool,
    config: SplitKConfig,
    *,
    situ_table: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """Apply SwiGLU to tile-interleaved weights, or SiTU to contiguous [gate; up] weights using its FP32 factors."""
    validate_config(config, a.shape[0], a.shape[1], fuse_swiglu=True)
    if a.dtype != torch.bfloat16 or weight_t.dtype != torch.bfloat16 or out.dtype != torch.bfloat16:
        raise ValueError("The gated split-K GEMM requires BF16 tensors")
    if weight_t.shape[1] != 2 * out.shape[1] or weight_t.shape[1] % config[0] != 0:
        raise ValueError(
            f"weight_t [K, {weight_t.shape[1]}] incompatible with out [M, {out.shape[1]}] and "
            f"cta_m={config[0]}"
        )
    if situ_table is not None and (
        situ_table.shape != (2 << 16,)
        or situ_table.device != a.device
        or situ_table.dtype != torch.float32
        or not situ_table.is_contiguous()
    ):
        raise ValueError(
            "SiTU requires two contiguous FP32 planes of 65536 factors on the input device"
        )
    device_index = a.device.index if a.device.index is not None else torch.cuda.current_device()
    with torch.cuda.device(a.device):
        t_a, t_b, t_c, leading_dims = _to_cute_swap(a, weight_t, out)
        compiled = _compiled(
            tuple(config),
            bool(pdl),
            leading_dims,
            device_index,
            a.dtype,
            fuse_swiglu=situ_table is None,
            fuse_situ=situ_table is not None,
        )
        stream = _cuda.CUstream(torch.cuda.current_stream(a.device).cuda_stream)
        if situ_table is None:
            compiled(t_a, t_b, t_c, stream)
        else:
            compiled(t_a, t_b, t_c, stream, from_dlpack(situ_table))
    return out


def run_chunked_splitk_swiglu(
    a: torch.Tensor, w_perm_t: torch.Tensor, out: torch.Tensor, pdl: bool, config: SplitKConfig
) -> torch.Tensor:
    """Fused BF16 SwiGLU for per-tile interleaved gate and up weights."""
    return run_chunked_splitk_gate_up(a, w_perm_t, out, pdl, config)
