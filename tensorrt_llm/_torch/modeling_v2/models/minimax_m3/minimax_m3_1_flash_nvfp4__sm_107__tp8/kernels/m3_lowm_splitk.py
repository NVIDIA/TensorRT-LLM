# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES.
# SPDX-License-Identifier: Apache-2.0
"""Blackwell low-M BF16/FP16 GEMM with an in-kernel cluster split-K reduction.

This target's copy of FlashInfer's ``flashinfer/gemm/kernels/dense_bf16_gemm_sm100_splitk.py`` (the Eagle3
drafter's low-M linears, modeling's ``DRAFT_LOWM_OWN_SPLITK``): the same kernel and the same split order at every
tactic, bit for bit FlashInfer's output (spec/test_modeling_v2_m3_lowm_splitk.py). The one change: the owner rank's
final cast and store is one method, ``_store_tile``, the seam for the drafter-boundary push epilogue and, on the A side,
the SwiGLU prologue that follow.

Each cluster rank accumulates an exact K slice in FP32. Peers publish partials
to rank 0 through DSMEM; rank 0 reduces, casts, and stores once. The public
``A[M, K] @ B[K, N]`` problem is swapped internally, so tile dimensions below
use kernel coordinates: kernel-M carries public N and kernel-N carries public M.
"""

from __future__ import annotations

import dataclasses
from pathlib import Path

import cuda.bindings.driver as _cuda
import cutlass
import cutlass.cute as cute
import cutlass.utils as utils
import cutlass.utils.blackwell_helpers as sm100_utils
from cutlass import Int32
from cutlass._mlir.dialects import llvm
from cutlass.cute import experimental as cute_ext
from cutlass.cute.nvgpu import tcgen05
from cutlass.cute.runtime import from_dlpack
from cutlass.cutlass_dsl import T, dsl_user_op
from cutlass.experimental import primitives as prims

from tensorrt_llm._torch.modeling_v2.models.minimax_m3 import cute_aot

#: Per-CTA SMEM capacity reported by CuTeDSL on SM100/SM103.
_SMEM_CAPACITY_BYTES = utils.get_smem_capacity_in_bytes("sm_100")

#: K extent of one CTA tile.
_CTA_K = 128  # capacity: fixed: a kernel tile constant

#: Kernel-M tiles; 64 increases CTA count for low-M decode shapes.
_SUPPORTED_MMA_M = (64, 128)

#: Kernel-N carries public M, which is limited to 32.
_SUPPORTED_MMA_N = (8, 16, 32)

#: Physical cluster-K sizes; split 1 compiles out the DSMEM path.
_SUPPORTED_SPLIT_K = (1, 2, 3, 4)

#: Largest public M this low-M policy serves.
_MAX_M = 32  # capacity: fixed: the copied FlashInfer kernel's row bound

#: Bytes per FP32 partial exchanged through DSMEM.
_FP32_BYTES = 4

#: DSMEM mailbox base alignment, in bytes.
_MAILBOX_ALIGN_BYTES = 128

#: Size and alignment of one mbarrier, in bytes.
_MBARRIER_BYTES = 8

#: Size and alignment of the TMEM base pointer slot.
_TMEM_POINTER_BYTES = 4

#: Bytes per BF16/FP16 element.
_AB_ELEMENT_BYTES = 2

#: Alignment of the output staging tile ``sD`` (its allocation in ``kernel``).
_SD_ALIGN_BYTES = 16  # capacity: fixed: an alignment

#: Alignment of the A and B operand shared-memory buffers.
_AB_BUFFER_ALIGN_BYTES = 1024  # capacity: fixed: an alignment

#: A and B operand pipeline stage bounds. One stage is useful only for a single K tile.
_MIN_AB_STAGES = 1  # capacity: fixed: pipeline stages
_DEFAULT_MIN_AB_STAGES = 2
_MAX_AB_STAGES = 12  # capacity: fixed: pipeline stages


@dataclasses.dataclass(frozen=True)
class SplitKTactic:
    """One specialization; mma_m carries public N and mma_n carries public M."""

    mma_m: int
    mma_n: int
    split_k: int
    ab_stages: int


def _align_up(value: int, alignment: int) -> int:
    return ((value + alignment - 1) // alignment) * alignment


def _smem_bytes(
    tactic: SplitKTactic,
    ab_stages: int,
) -> int:
    """Mirror the device allocator's shared-memory layout."""
    cursor = (
        _align_up(
            tactic.mma_m * _CTA_K * _AB_ELEMENT_BYTES * ab_stages,
            _AB_BUFFER_ALIGN_BYTES,
        )
        + tactic.mma_n * _CTA_K * _AB_ELEMENT_BYTES * ab_stages
    )

    cursor = _align_up(cursor, _MBARRIER_BYTES)
    cursor += 2 * ab_stages * _MBARRIER_BYTES
    cursor += 3 * _MBARRIER_BYTES
    cursor = _align_up(cursor, _TMEM_POINTER_BYTES)
    cursor += _TMEM_POINTER_BYTES
    # sD: the owner's BF16/FP16 output tile (the push epilogue's staging), allocated by every variant.
    cursor = _align_up(cursor, _SD_ALIGN_BYTES)
    cursor += tactic.mma_m * tactic.mma_n * _AB_ELEMENT_BYTES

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


def _max_ab_stages_for(
    tactic: SplitKTactic,
    smem_capacity: int,
) -> int:
    return next(
        (
            stages
            for stages in range(_MAX_AB_STAGES, -1, -1)
            if _smem_bytes(tactic, stages) <= smem_capacity
        ),
        0,
    )


def validate_tactic(
    tactic: SplitKTactic,
    m: int,
    n: int,
    k: int,
    *,
    smem_capacity: int = _SMEM_CAPACITY_BYTES,
) -> None:
    """Reject a tactic that cannot serve ``(m, n, k)``."""
    if tactic.mma_m not in _SUPPORTED_MMA_M:
        raise ValueError(f"unsupported mma_m={tactic.mma_m}")
    if tactic.mma_n not in _SUPPORTED_MMA_N:
        raise ValueError(f"unsupported mma_n={tactic.mma_n}")
    if tactic.split_k not in _SUPPORTED_SPLIT_K:
        raise ValueError(f"unsupported split_k={tactic.split_k}")
    if not _MIN_AB_STAGES <= tactic.ab_stages <= _MAX_AB_STAGES:
        raise ValueError(
            f"ab_stages must be in [{_MIN_AB_STAGES}, {_MAX_AB_STAGES}], got {tactic.ab_stages}"
        )
    if not 1 <= m <= _MAX_M:
        raise ValueError(f"this low-M policy requires 1 <= M <= {_MAX_M}, got {m}")
    if n <= 0:
        raise ValueError(f"N must be positive, got {n}")
    if k <= 0 or k % _CTA_K or (k // _CTA_K) % tactic.split_k:
        raise ValueError(
            f"K={k} with CTA_K={_CTA_K} does not divide evenly across split_k={tactic.split_k}"
        )
    smem_bytes = _smem_bytes(tactic, tactic.ab_stages)
    if smem_bytes > smem_capacity:
        raise ValueError(
            f"tactic {tactic} needs {smem_bytes} B of shared memory but only "
            f"{smem_capacity} B are available; max ab_stages is "
            f"{_max_ab_stages_for(tactic, smem_capacity)}"
        )


def autotune_tactics(
    m: int,
    n: int,
    k: int,
    *,
    smem_capacity: int = _SMEM_CAPACITY_BYTES,
) -> list[SplitKTactic]:
    """Return valid tactics in the shape-specific stage window."""
    tactics: list[SplitKTactic] = []
    for mma_m in _SUPPORTED_MMA_M:
        for mma_n in _SUPPORTED_MMA_N:
            for split_k in _SUPPORTED_SPLIT_K:
                min_stages = _MIN_AB_STAGES if k == _CTA_K else _DEFAULT_MIN_AB_STAGES
                base = SplitKTactic(mma_m, mma_n, split_k, min_stages)
                try:
                    validate_tactic(base, m, n, k, smem_capacity=smem_capacity)
                except ValueError:
                    continue
                max_stages = _max_ab_stages_for(base, smem_capacity)
                # Short K favors shallow pipelines; long K stays near the cap.
                tactics.extend(
                    dataclasses.replace(base, ab_stages=ab_stages)
                    for ab_stages in (
                        range(min_stages, min(max_stages, 6) + 1)
                        if k <= 4 * _CTA_K
                        else range(
                            min(max(5, max_stages - 2), max_stages),
                            max_stages + 1,
                        )
                    )
                )
    return tactics


def default_tactic(m: int, n: int, k: int) -> SplitKTactic:
    """Choose the default occupancy-oriented tactic."""
    if n <= 512:
        mma_m = 64
        mma_n = 16 if n == 512 and m > 24 else 8
        requested_split = 4
    else:
        mma_n = 8 if m <= 8 else 16 if m <= 16 else 32
        if n <= 3072:
            mma_m = 128 if m <= 16 else 64
            requested_split = 4 if m <= 16 else 2
        elif n < 8192:
            mma_m = 64
            requested_split = 2
        else:
            mma_m = 128 if k <= 1024 and m <= 24 else 64
            requested_split = 1

    if k <= 4 * _CTA_K:
        requested_split = 1
    split_k = next(
        split_k
        for split_k in reversed(_SUPPORTED_SPLIT_K)
        if split_k <= requested_split and (k // _CTA_K) % split_k == 0
    )
    tactic = SplitKTactic(mma_m, mma_n, split_k, _MIN_AB_STAGES)
    max_stages = _max_ab_stages_for(tactic, _SMEM_CAPACITY_BYTES)
    tactic = dataclasses.replace(
        tactic,
        ab_stages=(
            _MIN_AB_STAGES
            if k == _CTA_K
            else _DEFAULT_MIN_AB_STAGES
            if k <= 2 * _CTA_K and m > 8
            else min(max_stages, 6)
            if k <= 4 * _CTA_K
            else max_stages
        ),
    )
    validate_tactic(tactic, m, n, k)
    return tactic


__all__ = [
    "SplitKTactic",
    "autotune_tactics",
    "default_tactic",
    "run_splitk_dense",
    "run_splitk_dense_swiglu",
    "compile_swiglu_push",
]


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
    )


@dsl_user_op
def _silu_mul_f32(g, u, *, loc=None, ip=None):
    """silu(g) * (u + 0) in FP32 for one gate / up pair: the instruction sequence of the Triton silu_and_mul kernel at
    its defaults (no limit, alpha 1, beta 0), so the bf16 rounding after it is bit for bit the Triton activation."""
    return cutlass.Float32(
        llvm.inline_asm(
            T.f32(),
            [
                cutlass.Float32(g).ir_value(loc=loc, ip=ip),
                cutlass.Float32(u).ir_value(loc=loc, ip=ip),
            ],
            "{\n\t.reg .f32 t, e, s, p, q, one, zero;\n\t"
            "mul.rn.f32 t, $1, 0fBFB8AA3B;\n\tex2.approx.f32 e, t;\n\t"
            "mov.f32 one, 0f3F800000;\n\tadd.rn.f32 e, e, one;\n\tdiv.full.f32 s, one, e;\n\t"
            "mul.rn.f32 p, $1, s;\n\tmov.f32 zero, 0f00000000;\n\tadd.rn.f32 q, $2, zero;\n\t"
            "mul.rn.f32 $0, q, p;\n\t}",
            "=f,f,f",
            has_side_effects=False,
            is_align_stack=False,
            asm_dialect=llvm.AsmDialect.AD_ATT,
        )
    )


@dsl_user_op
def _ld_bf16_f32(addr, *, loc=None, ip=None):
    """The bf16 at global byte address ``addr``, widened to FP32 (exact)."""
    return cutlass.Float32(
        llvm.inline_asm(
            T.f32(),
            [cutlass.Int64(addr).ir_value(loc=loc, ip=ip)],
            "{\n\t.reg .b16 h;\n\tld.global.b16 h, [$1];\n\tcvt.f32.bf16 $0, h;\n\t}",
            "=f,l",
            has_side_effects=True,
            is_align_stack=False,
            asm_dialect=llvm.AsmDialect.AD_ATT,
        )
    )


@dsl_user_op
def _st_f32_bf16(addr, value, *, loc=None, ip=None) -> None:
    """``value`` rounded to bf16 (round to nearest even) at global byte address ``addr``."""
    llvm.inline_asm(
        None,
        [
            cutlass.Int64(addr).ir_value(loc=loc, ip=ip),
            cutlass.Float32(value).ir_value(loc=loc, ip=ip),
        ],
        "{\n\t.reg .b16 h;\n\tcvt.rn.bf16.f32 h, $1;\n\tst.global.b16 [$0], h;\n\t}",
        "l,f",
        has_side_effects=True,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
    )


@dsl_user_op
def _fence_proxy_async_global(*, loc=None, ip=None) -> None:
    """Order this thread's generic global stores before later async-proxy (TMA) reads of them."""
    llvm.inline_asm(
        None,
        [],
        "fence.proxy.async.global;",
        "",
        has_side_effects=True,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
    )


#: Rank that gathers partials and stores the output.
OWNER_RANK = 0  # capacity: fixed: a split index, not a size


# The drafter-boundary push (``ar_push``, modeling's DRAFT_AR_PUSH): the exchange words of
# kernels/m3_mc_allreduce, as m3_mx_gemv's ``ar`` push stores them.
@dsl_user_op
def _ld_volatile_s32(addr, *, loc=None, ip=None):
    return Int32(
        llvm.inline_asm(
            T.i32(),
            [cutlass.Int64(addr).ir_value(loc=loc, ip=ip)],
            "ld.volatile.global.s32 $0, [$1];",
            "=r,l",
            has_side_effects=True,
            is_align_stack=False,
            asm_dialect=llvm.AsmDialect.AD_ATT,
        )
    )


@dsl_user_op
def _st_global_b32(addr, value, *, loc=None, ip=None):
    llvm.inline_asm(
        None,
        [cutlass.Int64(addr).ir_value(loc=loc, ip=ip), Int32(value).ir_value(loc=loc, ip=ip)],
        "st.global.b32 [$0], $1;",
        "l,r",
        has_side_effects=True,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
    )


@dsl_user_op
def _bf16x2_word(lo, hi, *, loc=None, ip=None):
    """bf16(lo) | bf16(hi) << 16 (RN), -0.0 halves turned into +0.0 (0x80000000 marks an empty exchange word)."""
    return Int32(
        llvm.inline_asm(
            T.i32(),
            [
                cutlass.Float32(hi).ir_value(loc=loc, ip=ip),
                cutlass.Float32(lo).ir_value(loc=loc, ip=ip),
            ],
            "{\n\t.reg .b32 w, l, h;\n\t.reg .pred pl, ph;\n\tcvt.rn.bf16x2.f32 w, $1, $2;\n\t"
            "and.b32 l, w, 0xFFFF;\n\tsetp.eq.u32 pl, l, 0x8000;\n\t@pl and.b32 w, w, 0xFFFF0000;\n\t"
            "shr.u32 h, w, 16;\n\tsetp.eq.u32 ph, h, 0x8000;\n\t@ph and.b32 w, w, 0x0000FFFF;\n\t"
            "mov.b32 $0, w;\n\t}",
            "=r,f,f",
            has_side_effects=False,
            is_align_stack=False,
            asm_dialect=llvm.AsmDialect.AD_ATT,
        )
    )


class SplitKDenseGemmKernel:
    """Standalone BF16/FP16 GEMM with a cluster-local split-K reduction."""

    def __init__(
        self,
        *,
        tactic: SplitKTactic,
        use_pdl: bool,
        has_bias: bool,
        b_swiglu: bool = False,
        ar_push: bool = False,
    ) -> None:
        self.ar_push = ar_push
        self.acc_dtype = cutlass.Float32
        # The B operand (public A, the activation) is silu(gate) * up of a [M, 2K] gate | up tensor: the B DMA warp
        # writes its CTA's K-slice of it to the B tensor (a scratch) before its unchanged TMA loop reads it back.
        self.b_swiglu = b_swiglu
        self.cta_m = tactic.mma_m
        self.cta_n = tactic.mma_n
        self.cta_k = _CTA_K
        self.num_ab_stage = tactic.ab_stages
        self.split_k = tactic.split_k
        self.use_pdl = use_pdl
        self.has_bias = has_bias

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
        g: cute.Tensor,
        u: cute.Tensor,
        gu_ld: cutlass.Int32,
        b_ld: cutlass.Int32,
        stream: _cuda.CUstream,
        ar_ws: cutlass.Int64 = cutlass.Int64(0),
        ar_flags: cutlass.Int64 = cutlass.Int64(0),
        ar_rank: Int32 = Int32(0),
        ar_world: Int32 = Int32(1),
        ar_maxt: Int32 = Int32(8),
        ar_tokens: Int32 = Int32(0),
        ar_n: Int32 = Int32(0),
    ):
        # Grid-y packs output-N tile and cluster rank.
        self.kernel(
            a,
            b,
            c,
            bias,
            g,
            u,
            gu_ld,
            b_ld,
            ar_ws,
            ar_flags,
            ar_rank,
            ar_world,
            ar_maxt,
            ar_tokens,
            ar_n,
        ).launch(
            grid=(
                cute.ceil_div(c.layout.shape[0], self.cta_m),
                cute.ceil_div(c.layout.shape[1], self.cta_n) * self.split_k,
                c.layout.shape[2],
            ),
            block=(self.threads_per_cta, 1, 1),
            cluster=self.cluster_shape,
            smem=cute.Int64(utils.get_smem_capacity_in_bytes("sm_100")),
            stream=stream,
            use_pdl=self.use_pdl,
        )

    @cute.experimental.kernel
    def kernel(
        self,
        mA: cute.Tensor,  # (Gemm_M, Gemm_K, Gemm_L), K-major
        mB: cute.Tensor,  # (Gemm_N, Gemm_K, Gemm_L), K-major
        mC: cute.Tensor,  # (Gemm_M, Gemm_N, Gemm_L), M-major
        mBias: cute.Tensor,  # Broadcast bias; dead when has_bias=False
        mG: cute.Tensor,  # b_swiglu: the gate half (Gemm_N, Gemm_K, Gemm_L); dead otherwise
        mU: cute.Tensor,  # b_swiglu: the up half, same layout; dead otherwise
        gu_ld: cutlass.Int32,  # b_swiglu: elements between gate (and up) rows
        b_ld: cutlass.Int32,  # b_swiglu: elements between B rows
        ar_ws: cutlass.Int64,  # ar_push: the boundary all-reduce's multicast exchange words (int32)
        ar_flags: cutlass.Int64,  # ar_push: its per-(token, cluster CTA) call flags (parity = flag & 1)
        ar_rank: Int32,
        ar_world: Int32,
        ar_maxt: Int32,  # the bucket's tokens
        ar_tokens: Int32,  # rows pushed (public M)
        ar_n: Int32,  # public N (the hidden size): the exchange row width
    ):
        """Allocate storage and dispatch the specialized warps."""
        stages = self.num_ab_stage

        ab_dtype = mA.element_type
        tiled_mma = sm100_utils.make_trivial_tiled_mma(
            ab_dtype,
            ab_dtype,
            utils.LayoutEnum.from_tensor(mA).mma_major_mode(),
            utils.LayoutEnum.from_tensor(mB).mma_major_mode(),
            self.acc_dtype,
            self.cta_group,
            self.mma_tiler_mn,
        )

        mnk_tiler = (self.mma_tiler_mn[0], self.mma_tiler_mn[1], self.cta_k)
        block_idx = cute.arch.block_idx()
        bidx = block_idx[0]
        split_rank = cute.arch.make_warp_uniform(cute.arch.block_idx_in_cluster())
        n_idx = block_idx[1] // self.split_k
        l_idx = block_idx[2]
        warp_idx = cute.arch.make_warp_uniform(cute.arch.warp_idx())

        sA = cute_ext.allocate(
            ab_dtype,
            cute.AddressSpace.smem,
            sm100_utils.make_smem_layout_a(tiled_mma, mnk_tiler, ab_dtype, stages),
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
        bar_tma_epilog = cute_ext.allocate(
            cutlass.Int64,
            cute.AddressSpace.smem,
            cute.make_layout(1),
            alignment=_MBARRIER_BYTES,
        ).iterator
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
        # ar_push: the owner's BF16 tile (kernel-M = output column, kernel-N = token), M-major.
        sD = cute_ext.allocate(
            mC.element_type,
            cute.AddressSpace.smem,
            cute.make_layout((self.cta_m, self.cta_n), stride=(1, self.cta_m)),
            alignment=16,
        )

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
            # Dummy operands for the compile-time-elided reduction.
            mailbox = sA
            bar_reduce = bar_mma_epilog

        if warp_idx == 0:
            with cute.arch.elect_one():
                for i in range(stages):
                    cute.arch.mbarrier_init(bar_full + i, 2)
                    cute.arch.mbarrier_init(bar_empty + i, 1)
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

        # Host validation guarantees an equal, tail-free K partition.
        k_tile_count = cute.size(mA, mode=[1]) // self.cta_k // self.split_k
        k_tile_start = split_rank * k_tile_count

        if cutlass.const_expr(self.split_k > 1):
            cute.arch.cluster_wait()

        # Warp 3 is idle; warps 4-7 run the epilogue.
        if warp_idx == 0:
            self.dma_warp(
                bar_full,
                bar_empty,
                bar_tma_epilog,
                cute.local_tile(mA, (self.cta_m, self.cta_k), (bidx, None, l_idx)),
                sA,
                cute_ext.get_cta_v_map_ab(mA, mnk_tiler, tiled_mma, "A"),
                k_tile_start,
                k_tile_count,
                True,
                cutlass.Int64(0),
                cutlass.Int64(0),
                cutlass.Int64(0),
                Int32(0),
                Int32(0),
                Int32(0),
                Int32(0),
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
                mG.iterator.toint(),
                mU.iterator.toint(),
                mB.iterator.toint(),
                gu_ld,
                b_ld,
                n_idx * Int32(self.cta_n),
                Int32(cute.size(mB, mode=[0])) - n_idx * Int32(self.cta_n),
            )
        elif warp_idx == 2:
            self.mma_warp(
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
                sD,
                bidx,
                ar_ws,
                ar_flags,
                ar_rank,
                ar_world,
                ar_maxt,
                ar_tokens,
                ar_n,
            )

    @cute.experimental.jit
    def _swiglu_to_b(
        self,
        gate_base: cutlass.Int64,
        up_base: cutlass.Int64,
        out_base: cutlass.Int64,
        gu_ld: cutlass.Int32,
        b_ld: cutlass.Int32,
        row0: cutlass.Int32,
        rows_valid: cutlass.Int32,
        k_tile_start: cutlass.Int32,
        k_tile_count: cutlass.Int32,
    ):
        """This CTA's K-slice of the activation, silu(gate) * up rounded to bf16, into the B tensor's valid rows (TMA
        fills the rest with zeros), through raw global addresses (the B tensor is in the TMA chain); then the stores
        are made visible to the TMA reads that follow."""
        lane = cute.arch.lane_idx()
        per_tile = cutlass.const_expr(self.cta_n * self.cta_k)
        for k_tile in cutlass.range(k_tile_count, unroll=1):
            k0 = (k_tile_start + k_tile) * Int32(self.cta_k)
            for j in cutlass.range_constexpr(per_tile // 32):
                idx = Int32(j * 32) + lane
                row = idx // Int32(self.cta_k)
                col = k0 + idx % Int32(self.cta_k)
                if row < rows_valid:
                    src = (
                        cutlass.Int64(row0 + row) * cutlass.Int64(gu_ld) + cutlass.Int64(col)
                    ) * cutlass.Int64(2)
                    dst = (
                        cutlass.Int64(row0 + row) * cutlass.Int64(b_ld) + cutlass.Int64(col)
                    ) * cutlass.Int64(2)
                    act = _silu_mul_f32(_ld_bf16_f32(gate_base + src), _ld_bf16_f32(up_base + src))
                    _st_f32_bf16(out_base + dst, act)
        _fence_proxy_async_global()
        cute.arch.sync_warp()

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
        gate_base: cutlass.Int64,
        up_base: cutlass.Int64,
        out_base: cutlass.Int64,
        gu_ld: cutlass.Int32,
        b_ld: cutlass.Int32,
        row0: cutlass.Int32,
        rows_valid: cutlass.Int32,
    ):
        stages = self.num_ab_stage
        if cutlass.const_expr(not is_a and self.use_pdl):
            cute.arch.griddepcontrol_wait()
        if cutlass.const_expr(not is_a and self.b_swiglu):
            self._swiglu_to_b(
                gate_base,
                up_base,
                out_base,
                gu_ld,
                b_ld,
                row0,
                rows_valid,
                k_tile_start,
                k_tile_count,
            )

        empty_phase = cutlass.Int32(1)
        for k_tile in cutlass.range(k_tile_count, unroll=1):
            stage = k_tile % stages
            cute.arch.mbarrier_wait(bar_empty + stage, empty_phase)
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
            if stage == stages - 1:
                empty_phase = empty_phase ^ 1

        if cutlass.const_expr(is_a and self.use_pdl and not self.ar_push):
            # ar_push: the dependent is a prepushed all-reduce, which skips its grid wait: it is released only after
            # this grid's own grid wait and its pushes, in the owner's _store_tile (the prepushed >= 2 contract).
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
            cute.arch.mbarrier_wait(bar_empty + stage, empty_phase)
            if stage == stages - 1:
                empty_phase = empty_phase ^ 1

    @cute.experimental.jit
    def mma_warp(
        self,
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
        num_tmem_cols = 256
        cute.arch.alloc_tmem(num_tmem_cols, tmem_base_ptr, is_two_cta=False)
        cute.arch.mbarrier_arrive(bar_tmem_alloc)
        cute.arch.relinquish_tmem_alloc_permit(is_two_cta=False)

        tmem_ptr = cute.arch.retrieve_tmem_ptr(self.acc_dtype, 16, tmem_base_ptr)
        accumulator = cute.make_tensor(tmem_ptr, acc_layout)[None, None, None, 0]
        mma_atom = cute.make_mma_atom(tiled_mma.op)
        full_phase = cutlass.Int32(0)
        for k_tile in cutlass.range(k_tile_count, unroll=1):
            stage = k_tile % self.num_ab_stage
            cute.arch.mbarrier_wait(bar_full + stage, full_phase)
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
            with cute.arch.elect_one():
                tcgen05.commit(bar_empty + stage, None, self.cta_group)
            if stage == self.num_ab_stage - 1:
                full_phase = full_phase ^ 1

        with cute.arch.elect_one():
            tcgen05.commit(bar_mma_epilog, None, self.cta_group)
        # The release arrival must land in phase 1. Made while phase 0 is still
        # open, it counts toward phase 0, and the parity-1 wait can then pass
        # before the epilogue has read TMEM.
        cute.arch.mbarrier_wait(bar_tmem_alloc, 0)
        cute.arch.mbarrier_arrive(bar_tmem_alloc)
        cute.arch.mbarrier_wait(bar_tmem_alloc, 1)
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
        sD: cute.Tensor,
        bidx: cutlass.Int32,
        ar_ws: cutlass.Int64,
        ar_flags: cutlass.Int64,
        ar_rank: cutlass.Int32,
        ar_world: cutlass.Int32,
        ar_maxt: cutlass.Int32,
        ar_tokens: cutlass.Int32,
        ar_n: cutlass.Int32,
    ):
        # Wait until MMA publishes the TMEM base pointer.
        cute.arch.mbarrier_arrive(bar_tmem_alloc)
        cute.arch.mbarrier_wait(bar_tmem_alloc, 0)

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

        # Match each epilogue thread's TMEM partition in RMEM.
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
                cute.arch.mbarrier_wait(bar_tma_epilog, 0)
                cute_ext.partition_and_copy(
                    cute.make_tiled_copy_D(
                        cute.make_copy_atom(cute.nvgpu.CopyUniversalOp(), bias_dtype),
                        tiled_copy_t2r,
                    ).get_slice(epi_tid),
                    cute.flat_divide(gBias_tile, epi_tile)[None, None, 0, 0],
                    rBias,
                )
                rBiasAcc.store(rBias.load().to(self.acc_dtype))

        cute.arch.mbarrier_wait(bar_mma_epilog, 0)
        cute_ext.partition_and_copy(thr_t2r, acc_view, rAcc)
        # Make tcgen05.ld visible before TMEM release and RMEM use.
        cute.arch.fence_view_async_tmem_load()
        cute.arch.mbarrier_arrive(bar_tmem_alloc)

        # Peers publish FP32 partials; only rank 0 reduces and stores.
        if cutlass.const_expr(self.split_k > 1):
            assert cute.size(rmem_layout) == self.mailbox_elements // (
                (self.split_k - 1) * self.epilog_threads
            )
            values_per_thread = cutlass.const_expr(cute.size(rmem_layout))
            values_per_peer = cutlass.const_expr(self.epilog_threads * values_per_thread)
            if split_rank != OWNER_RANK:
                for value_idx in cutlass.range_constexpr(0, values_per_thread, 4):
                    _store_shared_remote_v4(
                        rAcc[value_idx],
                        rAcc[value_idx + 1],
                        rAcc[value_idx + 2],
                        rAcc[value_idx + 3],
                        mailbox.iterator
                        + (split_rank - Int32(1)) * values_per_peer
                        + epi_tid * values_per_thread
                        + value_idx,
                        bar_reduce,
                        Int32(OWNER_RANK),
                    )
            else:
                if epi_tid == 0:
                    cute.arch.mbarrier_arrive_and_expect_tx(
                        bar_reduce, self.expected_transaction_bytes
                    )
                # The peers' st.async complete-tx releases at cluster scope. A
                # relaxed cluster-scope wait observes the completion, and the
                # acquire fence restricted to shared::cluster orders the mailbox
                # reads after it (PTX ISA memory model, acquire pattern). A
                # cluster-scope acquire on the wait itself would also invalidate
                # L1 for global data, which this reduction does not need.
                while not prims.mbarrier_try_wait_parity(
                    bar_reduce,
                    0,
                    scope=prims.MBarrierScope.CLUSTER,
                    order=prims.MemOrder.RELAXED,
                ):
                    pass
                prims.fence_sync_restrict(prims.MemOrder.ACQUIRE)
                for peer in cutlass.range_constexpr(self.split_k - 1):
                    for value_idx in cutlass.range_constexpr(values_per_thread):
                        rAcc[value_idx] = (
                            rAcc[value_idx]
                            + mailbox[
                                peer * values_per_peer + epi_tid * values_per_thread + value_idx
                            ]
                        )

        if split_rank == OWNER_RANK:
            if cutlass.const_expr(self.has_bias):
                rAcc.store(rAcc.load() + rBiasAcc.load())
            self._store_tile(thr_t2r, rAcc, rD, gD_epi, c_dtype)
            if cutlass.const_expr(self.ar_push):
                self._push_tile(
                    thr_t2r,
                    rD,
                    sD,
                    epi_tid,
                    bidx,
                    ar_ws,
                    ar_flags,
                    ar_rank,
                    ar_world,
                    ar_maxt,
                    ar_tokens,
                    ar_n,
                )

        # The reduction mbarrier covers remote stores; no cluster barrier needed.

    @cute.experimental.jit
    def _store_tile(self, thr_t2r, rAcc, rD, gD_epi, c_dtype: cutlass.Constexpr):
        """The owner rank's reduced FP32 tile: one cast to ``c_dtype`` and the store to global memory."""
        rD.store(rAcc.load().to(c_dtype))
        # Preserve TMEM coordinates; the copy predicates output tails.
        cute_ext.partition_and_copy(thr_t2r, rD, gD_epi[None, None, 0, 0])

    @cute.experimental.jit
    def _push_tile(
        self,
        thr_t2r,
        rD,
        sD,
        epi_tid: cutlass.Int32,
        bidx: cutlass.Int32,
        ar_ws: cutlass.Int64,
        ar_flags: cutlass.Int64,
        ar_rank: cutlass.Int32,
        ar_world: cutlass.Int32,
        ar_maxt: cutlass.Int32,
        ar_tokens: cutlass.Int32,
        ar_n: cutlass.Int32,
    ):
        """ar_push: the owner's tile rows into the boundary all-reduce's exchange, as its own push of the output
        would store them (kernels/m3_mc_allreduce: word (t, column pair) at the call parity of the (t, column / (N / 8))
        cluster CTA, -0.0 halves as +0.0), then the release of the dependents (the prepushed all-reduce)."""
        cute_ext.partition_and_copy(thr_t2r, rD, sD)
        cute.arch.barrier(barrier_id=1, number_of_threads=self.epilog_threads)
        if cutlass.const_expr(self.use_pdl):
            cute.arch.griddepcontrol_wait()
        pairs = self.cta_m // 2
        col0 = bidx * self.cta_m
        half = cutlass.Int64(ar_maxt) * cutlass.Int64(ar_world) * cutlass.Int64(ar_n // 2)
        for w0 in cutlass.range_constexpr(0, pairs * self.cta_n, self.epilog_threads):
            word = epi_tid + w0
            t = word // pairs
            p = word % pairs
            if t < ar_tokens:
                n = col0 + 2 * p
                par = _ld_volatile_s32(
                    ar_flags + cutlass.Int64(4) * cutlass.Int64(t * 8 + n // (ar_n // 8))
                ) & Int32(1)
                off = (
                    cutlass.Int64(par) * half
                    + cutlass.Int64(t * ar_world + ar_rank) * cutlass.Int64(ar_n // 2)
                    + cutlass.Int64(n // 2)
                )
                _st_global_b32(
                    ar_ws + off * cutlass.Int64(4),
                    _bf16x2_word(
                        sD[2 * p, t].to(cutlass.Float32), sD[2 * p + 1, t].to(cutlass.Float32)
                    ),
                )
        if cutlass.const_expr(self.use_pdl):
            cute.arch.griddepcontrol_launch_dependents()


import torch as _torch  # noqa: E402 (as in FlashInfer)

_SUPPORTED_TORCH_DTYPES = (_torch.bfloat16, _torch.float16)


@cute.experimental.jit
def _bmm_no_bias(
    gemm_op: cutlass.Constexpr,
    a: cute.Tensor,
    b: cute.Tensor,
    c: cute.Tensor,
    stream: _cuda.CUstream,
):
    c = cute.make_tensor(c.iterator, cute.select(c.layout, mode=[1, 2, 0]))
    b_sel = cute.make_tensor(b.iterator, cute.select(b.layout, mode=[2, 1, 0]))
    gemm_op(
        cute.make_tensor(a.iterator, cute.select(a.layout, mode=[1, 2, 0])),
        b_sel,
        c,
        cute.make_tensor(c.iterator, cute.select(c.layout, mode=[0, 1, 2])),
        b_sel,
        b_sel,
        Int32(0),
        Int32(0),
        stream,
    )


@cute.experimental.jit
def _bmm_swiglu(
    gemm_op: cutlass.Constexpr,
    a: cute.Tensor,
    b: cute.Tensor,
    c: cute.Tensor,
    g: cute.Tensor,
    u: cute.Tensor,
    gu_ld: cutlass.Int32,
    b_ld: cutlass.Int32,
    stream: _cuda.CUstream,
):
    """_bmm_no_bias with the B operand built in the kernel from g / u (laid out as b, rows gu_ld apart; B rows b_ld
    apart)."""
    c = cute.make_tensor(c.iterator, cute.select(c.layout, mode=[1, 2, 0]))
    gemm_op(
        cute.make_tensor(a.iterator, cute.select(a.layout, mode=[1, 2, 0])),
        cute.make_tensor(b.iterator, cute.select(b.layout, mode=[2, 1, 0])),
        c,
        cute.make_tensor(c.iterator, cute.select(c.layout, mode=[0, 1, 2])),
        cute.make_tensor(g.iterator, cute.select(g.layout, mode=[2, 1, 0])),
        cute.make_tensor(u.iterator, cute.select(u.layout, mode=[2, 1, 0])),
        gu_ld,
        b_ld,
        stream,
    )


@cute.experimental.jit
def _bmm_push(
    gemm_op: cutlass.Constexpr,
    a: cute.Tensor,
    b: cute.Tensor,
    c: cute.Tensor,
    stream: _cuda.CUstream,
    ar_ws: cutlass.Int64,
    ar_flags: cutlass.Int64,
    ar_rank: Int32,
    ar_world: Int32,
    ar_maxt: Int32,
    ar_tokens: Int32,
    ar_n: Int32,
):
    c = cute.make_tensor(c.iterator, cute.select(c.layout, mode=[1, 2, 0]))
    gemm_op(
        cute.make_tensor(a.iterator, cute.select(a.layout, mode=[1, 2, 0])),
        cute.make_tensor(b.iterator, cute.select(b.layout, mode=[2, 1, 0])),
        c,
        cute.make_tensor(c.iterator, cute.select(c.layout, mode=[0, 1, 2])),
        cute.make_tensor(b.iterator, cute.select(b.layout, mode=[2, 1, 0])),
        cute.make_tensor(b.iterator, cute.select(b.layout, mode=[2, 1, 0])),
        Int32(0),
        Int32(0),
        stream,
        ar_ws,
        ar_flags,
        ar_rank,
        ar_world,
        ar_maxt,
        ar_tokens,
        ar_n,
    )


@cute.experimental.jit
def _bmm_swiglu_push(
    gemm_op: cutlass.Constexpr,
    a: cute.Tensor,
    b: cute.Tensor,
    c: cute.Tensor,
    g: cute.Tensor,
    u: cute.Tensor,
    gu_ld: cutlass.Int32,
    b_ld: cutlass.Int32,
    stream: _cuda.CUstream,
    ar_ws: cutlass.Int64,
    ar_flags: cutlass.Int64,
    ar_rank: Int32,
    ar_world: Int32,
    ar_maxt: Int32,
    ar_tokens: Int32,
    ar_n: Int32,
):
    """_bmm_swiglu that also pushes the output rows (_bmm_push's exchange)."""
    c = cute.make_tensor(c.iterator, cute.select(c.layout, mode=[1, 2, 0]))
    gemm_op(
        cute.make_tensor(a.iterator, cute.select(a.layout, mode=[1, 2, 0])),
        cute.make_tensor(b.iterator, cute.select(b.layout, mode=[2, 1, 0])),
        c,
        cute.make_tensor(c.iterator, cute.select(c.layout, mode=[0, 1, 2])),
        cute.make_tensor(g.iterator, cute.select(g.layout, mode=[2, 1, 0])),
        cute.make_tensor(u.iterator, cute.select(u.layout, mode=[2, 1, 0])),
        gu_ld,
        b_ld,
        stream,
        ar_ws,
        ar_flags,
        ar_rank,
        ar_world,
        ar_maxt,
        ar_tokens,
        ar_n,
    )


@cute.experimental.jit
def _bmm_bias(
    gemm_op: cutlass.Constexpr,
    a: cute.Tensor,
    b: cute.Tensor,
    c: cute.Tensor,
    bias: cute.Tensor,
    stream: _cuda.CUstream,
):
    b_sel = cute.make_tensor(b.iterator, cute.select(b.layout, mode=[2, 1, 0]))
    gemm_op(
        cute.make_tensor(a.iterator, cute.select(a.layout, mode=[1, 2, 0])),
        b_sel,
        cute.make_tensor(c.iterator, cute.select(c.layout, mode=[1, 2, 0])),
        cute.make_tensor(bias.iterator, cute.select(bias.layout, mode=[1, 2, 0])),
        b_sel,
        b_sel,
        Int32(0),
        Int32(0),
        stream,
    )


def _from_dlpack_dynamic(tensor, leading_dim: int, assumed_align: int = 32):
    return from_dlpack(tensor, assumed_align=assumed_align).mark_layout_dynamic(
        leading_dim=leading_dim
    )


def _detect_leading_dim(tensor: _torch.Tensor) -> int:
    # Ignore synthetic batch stride, including 1x1.
    for dim, stride in enumerate(tensor.stride()[1:], start=1):
        if stride == 1:
            return dim
    raise ValueError("tensor has no stride-1 dimension")


def _make_layout_tensor(
    shape: tuple[int, ...], dtype: _torch.dtype, leading_dim: int
) -> _torch.Tensor:
    permutation = [dim for dim in range(len(shape)) if dim != leading_dim] + [leading_dim]
    return _torch.empty(
        tuple(shape[dim] for dim in permutation), dtype=dtype, device="cuda"
    ).permute([permutation.index(dim) for dim in range(len(shape))])


def _make_compile_repr_tensors(
    dtype: _torch.dtype,
    has_bias: bool,
    a_leading: int,
    b_leading: int,
    c_leading: int,
):
    m, n, k, batch = 64, 8, _CTA_K, 1
    tensors = tuple(
        _from_dlpack_dynamic(_make_layout_tensor(shape, dtype, leading_dim), leading_dim)
        for shape, leading_dim in (
            ((batch, n, k), a_leading),
            ((batch, k, m), b_leading),
            ((batch, n, m), c_leading),
        )
    )
    if not has_bias:
        return (*tensors, None)
    return (
        *tensors,
        _from_dlpack_dynamic(
            _torch.empty((n,), dtype=dtype, device="cuda").as_strided(
                size=(batch, n, m), stride=(0, 1, 0)
            ),
            1,
            2,
        ),
    )


def _to_cute_swap(a, b, out, bias):
    a_swap = b.unsqueeze(0).transpose(-2, -1)
    b_swap = a.unsqueeze(0).transpose(-2, -1)
    c_swap = out.unsqueeze(0).transpose(-2, -1)
    leading_dims = tuple(_detect_leading_dim(tensor) for tensor in (a_swap, b_swap, c_swap))
    cute_tensors = tuple(
        _from_dlpack_dynamic(tensor, leading_dim)
        for tensor, leading_dim in zip((a_swap, b_swap, c_swap), leading_dims, strict=True)
    )
    if bias is None:
        return (*cute_tensors, None, leading_dims)
    return (
        *cute_tensors,
        _from_dlpack_dynamic(
            bias.as_strided(size=(1, c_swap.shape[1], c_swap.shape[2]), stride=(0, 1, 0)),
            1,
            2,
        ),
        leading_dims,
    )


@cute_aot.cached_compile("m3_lowm_splitk._get_compiled_splitk_kernel", lambda: _aot_sources())
def _get_compiled_splitk_kernel(
    dtype,
    tactic: SplitKTactic,
    use_pdl: bool,
    has_bias: bool,
    leading_dims: tuple[int, int, int],
    b_swiglu: bool = False,
):
    if dtype not in _SUPPORTED_TORCH_DTYPES:
        raise ValueError(f"split-K dense GEMM supports {_SUPPORTED_TORCH_DTYPES}; got {dtype}")

    kernel = SplitKDenseGemmKernel(
        tactic=tactic,
        use_pdl=use_pdl,
        has_bias=has_bias,
        b_swiglu=b_swiglu,
    )
    compile_tensors = _make_compile_repr_tensors(dtype, has_bias, *leading_dims)
    stream = _cuda.CUstream(_torch.cuda.current_stream().cuda_stream)
    if b_swiglu:
        # The gate / up halves are laid out as the B operand (public A) is.
        gu = _make_compile_repr_tensors(dtype, False, *leading_dims)[0]
        compiled = cute_ext.compile(
            _bmm_swiglu, kernel, *compile_tensors[:3], gu, gu, Int32(2), Int32(1), stream
        )
    elif has_bias:
        compiled = cute_ext.compile(_bmm_bias, kernel, *compile_tensors, stream)
    else:
        compiled = cute_ext.compile(_bmm_no_bias, kernel, *compile_tensors[:3], stream)
    return compiled


def _validate_runtime_tensors(a, b, bias, out) -> tuple[int, int, int]:
    tensors = (a, b, out) + ((bias,) if bias is not None else ())
    if any(not isinstance(tensor, _torch.Tensor) for tensor in tensors):
        raise ValueError("a, b, out, and bias must be torch tensors")
    if a.ndim != 2 or b.ndim != 2 or out.ndim != 2:
        raise ValueError("split-K dense GEMM accepts only 2D tensors")
    if a.device.type != "cuda" or any(tensor.device != a.device for tensor in tensors):
        raise ValueError("all tensors must be on the same CUDA device")
    if a.dtype not in _SUPPORTED_TORCH_DTYPES or any(tensor.dtype != a.dtype for tensor in tensors):
        raise ValueError("a, b, out, and bias must share BF16 or FP16 dtype")
    if any(not (tensor.is_contiguous() or tensor.t().is_contiguous()) for tensor in (a, b, out)):
        raise ValueError("a, b, and out must be dense row-major or column-major matrices")
    if any(tensor.data_ptr() % 32 for tensor in (a, b, out)):
        raise ValueError("a, b, and out must be 32-byte aligned")

    m, k = a.shape
    if b.shape[0] != k:
        raise ValueError(f"incompatible shapes: a is {tuple(a.shape)}, b is {tuple(b.shape)}")
    n = b.shape[1]
    if out.shape != (m, n):
        raise ValueError(f"out must have shape {(m, n)}, got {tuple(out.shape)}")
    if bias is not None and (bias.ndim != 1 or bias.shape[0] != n or not bias.is_contiguous()):
        raise ValueError(
            f"bias must be contiguous with shape {(n,)}, "
            f"got shape {tuple(bias.shape)} and stride {bias.stride()}"
        )

    return m, n, k


def run_splitk_dense(
    a,
    b,
    bias,
    out,
    pdl: bool,
    tactic: SplitKTactic,
):
    """Run ``A[M,K] @ B[K,N]`` with the ``mm_bf16`` layouts."""
    validate_tactic(tactic, *_validate_runtime_tensors(a, b, bias, out))
    has_bias = bias is not None
    cute_tensors = _to_cute_swap(a, b, out, bias)
    compiled = _get_compiled_splitk_kernel(
        dtype=a.dtype,
        tactic=tactic,
        use_pdl=pdl,
        has_bias=has_bias,
        leading_dims=cute_tensors[4],
    )
    stream = _cuda.CUstream(_torch.cuda.current_stream(a.device).cuda_stream)
    if has_bias:
        compiled(*cute_tensors[:4], stream)
    else:
        compiled(*cute_tensors[:3], stream)
    return out


@cute_aot.cached_compile("m3_lowm_splitk._get_compiled_swiglu_push", lambda: _aot_sources())
def _get_compiled_swiglu_push(
    dtype, tactic: SplitKTactic, use_pdl: bool, leading_dims: tuple[int, int, int]
):
    """The SwiGLU B load and the ar push in one kernel (the drafter down projection at a pushed boundary)."""
    kernel = SplitKDenseGemmKernel(
        tactic=tactic, use_pdl=use_pdl, has_bias=False, b_swiglu=True, ar_push=True
    )
    compile_tensors = _make_compile_repr_tensors(dtype, False, *leading_dims)
    gu = _make_compile_repr_tensors(dtype, False, *leading_dims)[0]
    stream = _cuda.CUstream(_torch.cuda.current_stream().cuda_stream)
    z64, z32 = cutlass.Int64(0), Int32(0)
    return cute_ext.compile(
        _bmm_swiglu_push, kernel, *compile_tensors[:3], gu, gu, Int32(2), Int32(1), stream,
        z64, z64, z32, Int32(1), Int32(8), z32, Int32(6144),
    )  # fmt: skip


def compile_swiglu_push(scratch, b, out, pdl: bool, tactic) -> None:
    """Compile (only) the SwiGLU + push variant of ``run_splitk_dense_swiglu`` for these operands' layouts."""
    cute_tensors = _to_cute_swap(scratch, b, out, None)
    _get_compiled_swiglu_push(scratch.dtype, SplitKTactic(*tactic), pdl, cute_tensors[4])


def run_splitk_dense_swiglu(
    gate_up, b, out, pdl: bool, tactic: SplitKTactic, scratch, ar: tuple = None
):
    """``out = silu_and_mul(gate_up) @ b`` in one launch: ``gate_up`` [M, 2K] (gate then up, contiguous rows) is
    activated by the B DMA warp (the Triton silu_and_mul arithmetic at its defaults, bit for bit) into ``scratch``
    [>= M, K], which the unchanged GEMM then reads; the output is bit for bit ``run_splitk_dense(silu_and_mul(gate_up),
    b, None, out, pdl, tactic)``. ``scratch`` must not be read or written by anything else while the kernel runs. With
    ``ar`` (``run_splitk_dense_push``'s tuple) the rows are also pushed into the drafter boundary all-reduce's
    exchange, from the same kernel."""
    if gate_up.ndim != 2 or gate_up.shape[1] % 2 or not gate_up.is_contiguous():
        raise ValueError("gate_up must be a contiguous [M, 2K] matrix")
    m, k = gate_up.shape[0], gate_up.shape[1] // 2
    a = scratch[:m]
    if a.shape != (m, k) or not a.is_contiguous():
        raise ValueError(f"scratch must be a contiguous [>= {m}, {k}] matrix")
    gate, up = gate_up[:, :k], gate_up[:, k:]
    validate_tactic(tactic, *_validate_runtime_tensors(a, b, None, out))
    if gate_up.device != a.device:
        # The B DMA warp reads gate_up by its raw address.
        raise ValueError("gate_up must be on the GEMM's CUDA device")
    if any(t.data_ptr() % 32 for t in (gate, up)) or gate.dtype != a.dtype:
        raise ValueError("gate / up halves must be 32-byte aligned and of the GEMM dtype")
    if ar is not None:
        _check_push_rows(out, tactic)
    cute_tensors = _to_cute_swap(a, b, out, None)
    g_swap = gate.unsqueeze(0).transpose(-2, -1)
    u_swap = up.unsqueeze(0).transpose(-2, -1)
    lead = cute_tensors[4][1]
    if _detect_leading_dim(g_swap) != lead or _detect_leading_dim(u_swap) != lead:
        raise ValueError("gate / up must share the activation's K-major layout")
    stream = _cuda.CUstream(_torch.cuda.current_stream(a.device).cuda_stream)
    operands = (
        *cute_tensors[:3],
        _from_dlpack_dynamic(g_swap, lead),
        _from_dlpack_dynamic(u_swap, lead),
        Int32(gate_up.stride(0)),
        Int32(a.stride(0)),
        stream,
    )
    if ar is None:
        compiled = _get_compiled_splitk_kernel(
            dtype=a.dtype,
            tactic=tactic,
            use_pdl=pdl,
            has_bias=False,
            leading_dims=cute_tensors[4],
            b_swiglu=True,
        )
        compiled(*operands)
        return out
    compiled = _get_compiled_swiglu_push(a.dtype, tactic, pdl, cute_tensors[4])
    ws, flags, rank, world, maxt = ar
    compiled(
        *operands,
        cutlass.Int64(ws),
        cutlass.Int64(flags),
        Int32(rank),
        Int32(world),
        Int32(maxt),
        Int32(out.shape[0]),
        Int32(out.shape[1]),
    )
    return out


def _check_push_rows(out, tactic: SplitKTactic) -> None:
    """The push epilogue addresses the exchange by the token's index within its CTA's row tile: one tile only."""
    if out.shape[0] > tactic.mma_n:
        raise ValueError(
            f"the push variants serve one row tile: M={out.shape[0]} exceeds mma_n={tactic.mma_n}"
        )


@cute_aot.cached_compile("m3_lowm_splitk._get_compiled_push", lambda: _aot_sources())
def _get_compiled_push(
    dtype, tactic: SplitKTactic, use_pdl: bool, leading_dims: tuple[int, int, int]
):
    kernel = SplitKDenseGemmKernel(tactic=tactic, use_pdl=use_pdl, has_bias=False, ar_push=True)
    compile_tensors = _make_compile_repr_tensors(dtype, False, *leading_dims)
    stream = _cuda.CUstream(_torch.cuda.current_stream().cuda_stream)
    z64, z32 = cutlass.Int64(0), Int32(0)
    return cute_ext.compile(
        _bmm_push,
        kernel,
        *compile_tensors[:3],
        stream,
        z64,
        z64,
        z32,
        Int32(1),
        Int32(8),
        z32,
        Int32(6144),
    )


def compile_push(a, b, out, pdl: bool, tactic) -> None:
    """Compile (only) the push variant of ``run_splitk_dense_push`` for these operands' shapes and layouts."""
    cute_tensors = _to_cute_swap(a, b, out, None)
    _get_compiled_push(a.dtype, SplitKTactic(*tactic), pdl, cute_tensors[4])


def run_splitk_dense_push(a, b, out, pdl: bool, tactic: SplitKTactic, ar: tuple):
    """``run_splitk_dense`` without bias that also pushes ``out``'s rows into a drafter boundary all-reduce's exchange;
    ``ar`` = (multicast words address, flags address, rank, world, bucket tokens) of the 8-token bucket."""
    validate_tactic(tactic, *_validate_runtime_tensors(a, b, None, out))
    _check_push_rows(out, tactic)
    cute_tensors = _to_cute_swap(a, b, out, None)
    compiled = _get_compiled_push(a.dtype, tactic, pdl, cute_tensors[4])
    stream = _cuda.CUstream(_torch.cuda.current_stream(a.device).cuda_stream)
    ws, flags, rank, world, maxt = ar
    compiled(
        *cute_tensors[:3],
        stream,
        cutlass.Int64(ws),
        cutlass.Int64(flags),
        Int32(rank),
        Int32(world),
        Int32(maxt),
        Int32(out.shape[0]),
        Int32(out.shape[1]),
    )
    return out


def _aot_sources():
    """The ``sources`` of this module's shipped AOT objects: the Python files of the model family package (its
    targets and the family code they import) and of the shared Blackwell kernel helpers."""
    family = Path(__file__).resolve().parents[2]
    shared = cute_aot.BLACKWELL_DIR
    return cute_aot.py_files(str(family), str(shared))
