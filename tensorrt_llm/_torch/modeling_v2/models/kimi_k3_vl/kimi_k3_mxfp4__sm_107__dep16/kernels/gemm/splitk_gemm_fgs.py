# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES.
# SPDX-License-Identifier: Apache-2.0
#
# Derived from FlashInfer
# flashinfer/gemm/kernels/dense_bf16_gemm_sm100_splitk.py, Apache-2.0.
"""Low-M BF16/FP16 split-K GEMM with an optional fine-grained-sync activation consumer (SM107).

Each cluster rank accumulates an exact K slice in FP32. Peers publish partials
to rank 0 through DSMEM; rank 0 reduces, casts, and stores once. The public
``A[M, K] @ B[K, N]`` problem is swapped internally, so tile dimensions below
use kernel coordinates: kernel-M carries public N (weights) and kernel-N
carries public M (activations).

Compile-time consumer roles, with the FlashInfer warp layout kept unchanged:

- ``retry_warp``: full barriers are v1 (primary + conditional phase), the MMA
  warp waits on the conditional phase, and warp 3 validates every activation
  stage on the primary phase before releasing it. The empty barrier counts the
  MMA commit and the retry release.
- ``report_valid``: the activation TMA checks the bf16/fp16 ``-0.0`` sentinel per
  16 B (``SentinelPattern.PER_16BYTES_8000``). A stage whose primary phase
  completes with sentinel data is re-armed and re-loaded by warp 3 into the
  same stage. Requires ``retry_warp``. Only the first element of each 16 B
  chunk is compared, and box rows beyond M (TMA zero fill) report valid.
- ``pdl_wait_activation``: ``griddepcontrol.wait`` before the first activation
  load. Weights are always loaded before it.
- ``ready_wait``: a launch with a nonzero ``ready`` address replaces that wait by
  a per-row one: the activation warp waits until the int32 word of every row of
  its tile is nonzero (``ld.acquire.gpu``), and waits for the grid dependency
  only after its last load, so the grid still completes after its producer. A
  zero address takes the ``griddepcontrol.wait`` path in the same binary.
- ``l2_prefetch``: the otherwise idle warp 3 prefetches the weight k tiles
  beyond the stage ring into L2 at launch. Not with ``retry_warp``.

Compile-time producer roles (the output is a report_valid consumer's input):

- ``pzo``: the output is narrowed with ``cvt.rn.pzo`` (-0.0 stored as +0.0).
- ``early_trigger``: ``griddepcontrol.launch_dependents`` at kernel entry
  instead of after the weight loads.
- ``addend``: the bias operand is a full ``[M, N]`` tensor added after the
  output rounding, ``out = round(f32(round(A @ B)) + f32(addend))``, the
  result of a rounded GEMM followed by a separate elementwise add.
- ``tma_store``: the TMEM fragment gives each thread 2 B per output element, so
  a 16 B output chunk would be written by several threads. The owner instead
  stages its tile in shared memory (the A stage buffers, idle after the last
  MMA) and writes it with one TMA store (``cp.async.bulk.tensor``, out-of-bounds
  rows and columns clipped by the tensor map), whose 16 B chunks a consumer that
  checks element 0 per 16 B sees whole; the issuing warp waits for the bulk
  group's smem reads before the CTA exits. Needs a row-major output with
  N % 8 == 0.

The kernel never writes sentinels; the caller owns sentinel initialization of
the activation buffer.
"""

from __future__ import annotations

import dataclasses
import functools

import cuda.bindings.driver as _cuda
import cutlass
import cutlass.cute as cute
import cutlass.utils as utils
import cutlass.utils.blackwell_helpers as sm100_utils
import torch as _torch
from cutlass import Int32
from cutlass._mlir.dialects import llvm
from cutlass.cute import experimental as cute_ext
from cutlass.cute.nvgpu import tcgen05
from cutlass.cute.runtime import from_dlpack
from cutlass.cutlass_dsl import T, dsl_user_op

from ..fgs.wait_timeout import wait_timeout

#: Per-CTA SMEM capacity reported by CuTeDSL on SM100/SM103.
_SMEM_CAPACITY_BYTES = utils.get_smem_capacity_in_bytes("sm_100")

#: K extent of one CTA tile.
_CTA_K = 128

#: Kernel-M tiles; 64 increases CTA count for low-M decode shapes.
_SUPPORTED_MMA_M = (64, 128)

#: Kernel-N carries public M, which is limited to 32.
_SUPPORTED_MMA_N = (8, 16, 32)

#: Physical cluster-K sizes; split 1 compiles out the DSMEM path.
_SUPPORTED_SPLIT_K = (1, 2, 3, 4)

#: Largest public M this low-M policy serves.
_MAX_M = 32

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

#: Alignment of the A/B shared-memory buffers.
_AB_BUFFER_ALIGN_BYTES = 1024

#: A/B pipeline stage bounds. One stage is useful only for a single K tile.
_MIN_AB_STAGES = 1
_DEFAULT_MIN_AB_STAGES = 2
_MAX_AB_STAGES = 12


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
    if k <= 0 or k % _CTA_K or k // _CTA_K < tactic.split_k:
        raise ValueError(
            f"K={k} needs a multiple of CTA_K={_CTA_K} with at least split_k={tactic.split_k} tiles"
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
    "run_splitk_dense_fgs",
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
def _ld_acquire_b32(addr, *, loc=None, ip=None) -> Int32:
    return Int32(
        llvm.inline_asm(
            T.i32(),
            [cutlass.Int64(addr).ir_value(loc=loc, ip=ip)],
            "ld.acquire.gpu.global.b32 $0, [$1];",
            "=r,l",
            has_side_effects=True,
            is_align_stack=False,
            asm_dialect=llvm.AsmDialect.AD_ATT,
        )
    )


@dsl_user_op
def _fence_proxy_async_global(*, loc=None, ip=None) -> None:
    llvm.inline_asm(
        None,
        [],
        "fence.proxy.async.global;",
        "",
        has_side_effects=True,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
    )


@dsl_user_op
def _prefetch_l2(addr, *, loc=None, ip=None) -> None:
    llvm.inline_asm(
        None,
        [cutlass.Int64(addr).ir_value(loc=loc, ip=ip)],
        "prefetch.global.L2::evict_last [$0];",
        "l",
        has_side_effects=True,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
    )


#: Rank that gathers partials and stores the output.
OWNER_RANK = 0


#: Warp that validates and re-issues activation stages.
RETRY_WARP = 3

#: Named barrier of the epilogue warps (tma_store staging).
EPILOG_BARRIER = 1

#: Epilogue warp that issues the tma_store of the staged tile.
TMA_STORE_WARP = 4

#: Slots of the retry counter: activation re-issues, stages that exceeded retry_limit.
RETRY_COUNTER_SLOTS = 2


class SplitKFgsGemmKernel:
    """BF16/FP16 GEMM with a cluster-local split-K reduction and an optional FGS activation consumer."""

    def __init__(
        self,
        *,
        tactic: SplitKTactic,
        use_pdl: bool,
        has_bias: bool,
        report_valid: bool,
        retry_warp: bool,
        pdl_wait_activation: bool,
        retry_limit: int = 0,
        exact_smem: bool = False,
        smem_carveout: int | None = None,
        pzo: bool = False,
        early_trigger: bool = False,
        addend: bool = False,
        ready_wait: bool = False,
        l2_prefetch: bool = False,
        tma_store: bool = False,
    ) -> None:
        if addend and not has_bias:
            raise ValueError("addend is passed as the bias operand")
        if report_valid and not retry_warp:
            raise ValueError("report_valid needs retry_warp to re-issue invalid stages")
        if retry_limit and not report_valid:
            raise ValueError("retry_limit applies only with report_valid")
        if ready_wait and (report_valid or not pdl_wait_activation):
            raise ValueError("ready_wait replaces the plain activation wait")
        if has_bias and use_pdl and not pdl_wait_activation:
            raise ValueError(
                "the bias / addend is not a slot: it needs pdl_wait_activation under PDL"
            )
        self.acc_dtype = cutlass.Float32
        self.cta_m = tactic.mma_m
        self.cta_n = tactic.mma_n
        self.cta_k = _CTA_K
        self.num_ab_stage = tactic.ab_stages
        self.split_k = tactic.split_k
        self.use_pdl = use_pdl
        self.has_bias = has_bias
        self.report_valid = report_valid
        self.retry_warp = retry_warp
        self.pdl_wait_activation = pdl_wait_activation
        self.pzo = pzo
        self.early_trigger = early_trigger and use_pdl
        self.tma_store = tma_store
        self.addend = addend
        self.ready_wait = ready_wait
        self.l2_prefetch = l2_prefetch
        # Per-CTA re-issue budget after which the CTA prints the wait site and
        # traps, so a never-published stage stops the step instead of hanging
        # it. 0 retries forever.
        self.retry_limit = retry_limit
        # FlashInfer requests the whole SM100 capacity, which keeps every other
        # CTA off the SM; exact_smem requests the tactic's footprint (plus the
        # worst-case padding to the 1 KiB-aligned A buffer) instead.
        self.launch_smem = (
            _align_up(
                _smem_bytes(tactic, tactic.ab_stages) + _AB_BUFFER_ALIGN_BYTES,
                _MAILBOX_ALIGN_BYTES,
            )
            if exact_smem
            else _SMEM_CAPACITY_BYTES
        )
        self.launch_attrs = (
            {} if smem_carveout is None else {"preferred_smem_carveout": smem_carveout}
        )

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
        retry_count: cute.Tensor,
        ready_addr: cutlass.Int64,
        stream: _cuda.CUstream,
    ):
        # Grid-y packs output-N tile and cluster rank.
        self.kernel(a, b, c, bias, retry_count, ready_addr).launch(
            grid=(
                cute.ceil_div(c.layout.shape[0], self.cta_m),
                cute.ceil_div(c.layout.shape[1], self.cta_n) * self.split_k,
                c.layout.shape[2],
            ),
            block=(self.threads_per_cta, 1, 1),
            cluster=self.cluster_shape,
            smem=cute.Int64(self.launch_smem),
            stream=stream,
            use_pdl=self.use_pdl,
            **self.launch_attrs,
        )

    @cute.experimental.kernel
    def kernel(
        self,
        mA: cute.Tensor,  # (Gemm_M, Gemm_K, Gemm_L), K-major
        mB: cute.Tensor,  # (Gemm_N, Gemm_K, Gemm_L), K-major
        mC: cute.Tensor,  # (Gemm_M, Gemm_N, Gemm_L), M-major
        mBias: cute.Tensor,  # Broadcast bias; dead when has_bias=False
        mRetry: cute.Tensor,  # Int32 (re-issues, stages released invalid); dead without retry_warp
        ready_addr: cutlass.Int64,  # Int32 per public-M row; 0 or dead without ready_wait
    ):
        """Allocate storage and dispatch the specialized warps."""
        if cutlass.const_expr(self.early_trigger):
            cute.arch.griddepcontrol_launch_dependents()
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
                    if cutlass.const_expr(self.retry_warp):
                        # Weight and activation warps each arrive once.
                        cute.arch.mbarrier_v1_init(bar_full + i, 2)
                        # MMA commit plus retry-warp release.
                        cute.arch.mbarrier_init(bar_empty + i, 2)
                    else:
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

        # Tail-free K tiles; the first (tiles % split_k) ranks take one extra tile.
        k_tiles = cute.size(mA, mode=[1]) // self.cta_k
        k_tile_count = k_tiles // self.split_k
        k_extra = k_tiles - k_tile_count * self.split_k
        k_tile_start = split_rank * k_tile_count + cutlass.min(split_rank, k_extra)
        if split_rank < k_extra:
            k_tile_count = k_tile_count + 1

        if cutlass.const_expr(self.split_k > 1):
            cute.arch.cluster_wait()

        # Warp 3 retries activation stages (idle without retry_warp); warps
        # 4-7 run the epilogue.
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
                ready_addr,
                n_idx * self.cta_n,
                cute.size(mB, mode=[0]),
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
                ready_addr,
                n_idx * self.cta_n,
                cute.size(mB, mode=[0]),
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
        elif warp_idx == RETRY_WARP:
            if cutlass.const_expr(self.retry_warp):
                self.retry_warp_loop(
                    bar_full,
                    bar_empty,
                    cute.local_tile(mB, (self.cta_n, self.cta_k), (n_idx, None, l_idx)),
                    sB,
                    cute_ext.get_cta_v_map_ab(mB, mnk_tiler, tiled_mma, "B"),
                    k_tile_start,
                    k_tile_count,
                    mRetry,
                )
            elif cutlass.const_expr(self.l2_prefetch):
                self.prefetch_l2_warp(mA, bidx, k_tile_start, k_tile_count)
        elif warp_idx >= 4:
            self.epilog_warp(
                warp_idx,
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
                sA.iterator,
            )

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
        ready_addr: cutlass.Int64,
        row0: cutlass.Int32,
        rows: cutlass.Int32,
    ):
        stages = self.num_ab_stage
        if cutlass.const_expr(not is_a and self.ready_wait):
            if ready_addr != 0:
                lane = cute.arch.lane_idx()
                for r in cutlass.range(
                    lane, cutlass.min(rows - row0, Int32(self.cta_n)), 32, unroll=1
                ):
                    while _ld_acquire_b32(ready_addr + cutlass.Int64(row0 + r) * 4) == 0:
                        pass
                cute.arch.sync_warp()
                # TMA reads the rows other lanes acquired.
                _fence_proxy_async_global()
            else:
                cute.arch.griddepcontrol_wait()
        elif cutlass.const_expr(not is_a and self.use_pdl and self.pdl_wait_activation):
            cute.arch.griddepcontrol_wait()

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
                report_valid=(not is_a) and self.report_valid,
            )
            if stage == stages - 1:
                empty_phase = empty_phase ^ 1

        if cutlass.const_expr(is_a and self.use_pdl and not self.early_trigger):
            cute.arch.griddepcontrol_launch_dependents()
        if cutlass.const_expr(not is_a and self.ready_wait):
            if ready_addr != 0:
                cute.arch.griddepcontrol_wait()
        if cutlass.const_expr(not is_a and self.has_bias):
            cute.arch.mbarrier_arrive(bar_tma_epilog)
        self._drain_producer(bar_empty, empty_phase, k_tile_count)

    @cute.experimental.jit
    def prefetch_l2_warp(self, mA, bidx, k_tile_start, k_tile_count):
        """Pull the weight k tiles beyond the stage ring into L2 at launch, one 128 B line per prefetch."""
        rows = cutlass.min(cute.size(mA, mode=[0]) - bidx * self.cta_m, Int32(self.cta_m))
        row_bytes = cutlass.Int64(cute.size(mA, mode=[1])) * _AB_ELEMENT_BYTES
        k_lines = self.cta_k * _AB_ELEMENT_BYTES // 128
        first = cutlass.min(k_tile_start + self.num_ab_stage, k_tile_start + k_tile_count)
        lines = (k_tile_start + k_tile_count - first) * k_lines
        base = (
            mA.iterator.toint()
            + cutlass.Int64(bidx * self.cta_m) * row_bytes
            + cutlass.Int64(first * self.cta_k * _AB_ELEMENT_BYTES)
        )
        for i in cutlass.range(cute.arch.lane_idx(), rows * lines, 32, unroll=1):
            r = i // lines
            _prefetch_l2(base + cutlass.Int64(r) * row_bytes + cutlass.Int64((i - r * lines) * 128))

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
    def retry_warp_loop(
        self,
        bar_full,
        bar_empty,
        g_tile: cute.Tensor,
        s_tile: cute.Tensor,
        cta_v_map: cute.Layout,
        k_tile_start: cutlass.Int32,
        k_tile_count: cutlass.Int32,
        mRetry: cute.Tensor,
    ):
        """Release each activation stage once its primary phase completes with valid data.

        The k tiles in flight always lie in [base, base + stages): the producers
        refill a stage only after it is released, and k tile t lives in stage
        t % stages. Bit s of ``done`` marks stage s's tile in that window as
        released; bit s of ``parity`` is the primary-phase parity stage s
        completes next. Invalid stages are re-armed and re-loaded into the same
        stage and revisited on the next sweep, so several stages can retry at once.
        """
        stages = self.num_ab_stage
        tx_bytes = cute.size_in_bytes(
            s_tile.element_type,
            cute.slice_(s_tile.layout, (None, None, None, 0)),
        )
        base = Int32(0)
        base_stage = Int32(0)
        done = Int32(0)
        parity = Int32(0)
        retries = Int32(0)
        unchecked = Int32(0)
        while base < k_tile_count:
            stage = base_stage
            for i in cutlass.range(stages, unroll=1):
                bit = Int32(1) << stage
                if base + i < k_tile_count and (done & bit) == 0:
                    complete, invalid = cute.arch.mbarrier_try_wait_primary(
                        bar_full + stage, (parity >> stage) & 1
                    )
                    if complete:
                        parity = parity ^ bit
                        if invalid:
                            retries = retries + 1
                            give_up = cutlass.Boolean(False)
                            if cutlass.const_expr(self.retry_limit > 0):
                                give_up = retries > self.retry_limit
                            if give_up:
                                unchecked = unchecked + 1
                                wait_timeout("split-K GEMM activation")
                                with cute.arch.elect_one():
                                    cute.arch.mbarrier_arrive(bar_full + stage)
                                    cute.arch.mbarrier_arrive(bar_full + stage)
                            else:
                                # Re-arm with both producer arrivals; only the
                                # activation bytes are re-loaded.
                                with cute.arch.elect_one():
                                    cute.arch.mbarrier_arrive_and_expect_tx(
                                        bar_full + stage, tx_bytes
                                    )
                                    cute.arch.mbarrier_arrive(bar_full + stage)
                                cute_ext.tma_load(
                                    g_tile[None, None, k_tile_start + base + i],
                                    s_tile[None, None, None, stage],
                                    (bar_full + stage).value,
                                    cta_v_map=cta_v_map,
                                    tma_operation_type=self.tma_op,
                                    update_expect_tx=False,
                                    report_valid=self.report_valid,
                                )
                        else:
                            done = done | bit
                            with cute.arch.elect_one():
                                cute.arch.mbarrier_arrive(bar_empty + stage)
                stage = stage + 1
                if stage == stages:
                    stage = Int32(0)
            while (done >> base_stage) & 1 == 1:
                done = done ^ (Int32(1) << base_stage)
                base = base + 1
                base_stage = base_stage + 1
                if base_stage == stages:
                    base_stage = Int32(0)

        with cute.arch.elect_one():
            if retries > 0:
                cute.arch.atomic_add(mRetry.iterator, retries)
            if unchecked > 0:
                cute.arch.atomic_add(mRetry.iterator + 1, unchecked)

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
            if cutlass.const_expr(self.retry_warp):
                cute.arch.mbarrier_wait_conditional(bar_full + stage, full_phase)
            else:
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
        cute.arch.mbarrier_arrive(bar_tmem_alloc)
        cute.arch.mbarrier_wait(bar_tmem_alloc, 1)
        cute.arch.dealloc_tmem(tmem_ptr, num_tmem_cols, is_two_cta=False)

    @cute.experimental.jit
    def epilog_warp(
        self,
        warp_idx: cutlass.Int32,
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
        stage_ptr,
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
                cute.arch.mbarrier_wait(bar_reduce, 0)
                for peer in cutlass.range_constexpr(self.split_k - 1):
                    for value_idx in cutlass.range_constexpr(values_per_thread):
                        rAcc[value_idx] = (
                            rAcc[value_idx]
                            + mailbox[
                                peer * values_per_peer + epi_tid * values_per_thread + value_idx
                            ]
                        )

        if split_rank == OWNER_RANK:
            if cutlass.const_expr(self.addend):
                rAcc.store(rAcc.load().to(c_dtype).to(self.acc_dtype) + rBiasAcc.load())
            elif cutlass.const_expr(self.has_bias):
                rAcc.store(rAcc.load() + rBiasAcc.load())

            if cutlass.const_expr(self.pzo):
                rD.store(rAcc.load().to(c_dtype, pzo=True))
            else:
                rD.store(rAcc.load().to(c_dtype))
            if cutlass.const_expr(self.tma_store):
                # Kernel-M (public N) is contiguous in both the staged tile and the output.
                sD = cute.make_tensor(
                    cute.recast_ptr(stage_ptr, dtype=c_dtype),
                    cute.make_layout((self.cta_m, self.cta_n), stride=(1, self.cta_m)),
                )
                cute_ext.partition_and_copy(thr_t2r, rD, sD)
            if cutlass.const_expr(self.tma_store):
                cute.arch.fence_proxy("async.shared", space="cta")
                cute.arch.barrier(barrier_id=EPILOG_BARRIER, number_of_threads=self.epilog_threads)
                if warp_idx == TMA_STORE_WARP:
                    cute_ext.tma_store(sD, gD_tile)
                    cute.arch.cp_async_bulk_commit_group()
                    cute.arch.cp_async_bulk_wait_group(0, read=True)
            else:
                # Preserve TMEM coordinates; the copy predicates output tails.
                cute_ext.partition_and_copy(thr_t2r, rD, gD_epi[None, None, 0, 0])

        # The reduction mbarrier covers remote stores; no cluster barrier needed.


SplitKFgsGemmKernel.kernel.set_name_prefix(
    SplitKFgsGemmKernel.__name__, remove_cutlass_symbol=True, keep_mangled_name=False
)


_SUPPORTED_TORCH_DTYPES = (_torch.bfloat16, _torch.float16)


@cute.experimental.jit
def _bmm_no_bias(
    gemm_op: cutlass.Constexpr,
    a: cute.Tensor,
    b: cute.Tensor,
    c: cute.Tensor,
    retry_count: cute.Tensor,
    ready_addr: cutlass.Int64,
    stream: _cuda.CUstream,
):
    c = cute.make_tensor(c.iterator, cute.select(c.layout, mode=[1, 2, 0]))
    gemm_op(
        cute.make_tensor(a.iterator, cute.select(a.layout, mode=[1, 2, 0])),
        cute.make_tensor(b.iterator, cute.select(b.layout, mode=[2, 1, 0])),
        c,
        cute.make_tensor(c.iterator, cute.select(c.layout, mode=[0, 1, 2])),
        retry_count,
        ready_addr,
        stream,
    )


@cute.experimental.jit
def _bmm_bias(
    gemm_op: cutlass.Constexpr,
    a: cute.Tensor,
    b: cute.Tensor,
    c: cute.Tensor,
    bias: cute.Tensor,
    retry_count: cute.Tensor,
    ready_addr: cutlass.Int64,
    stream: _cuda.CUstream,
):
    gemm_op(
        cute.make_tensor(a.iterator, cute.select(a.layout, mode=[1, 2, 0])),
        cute.make_tensor(b.iterator, cute.select(b.layout, mode=[2, 1, 0])),
        cute.make_tensor(c.iterator, cute.select(c.layout, mode=[1, 2, 0])),
        cute.make_tensor(bias.iterator, cute.select(bias.layout, mode=[1, 2, 0])),
        retry_count,
        ready_addr,
        stream,
    )


def _from_dlpack_dynamic(tensor, leading_dim: int, assumed_align: int = 32):
    return from_dlpack(tensor.detach(), assumed_align=assumed_align).mark_layout_dynamic(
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


def _retry_tensor(retry_counter: _torch.Tensor):
    return from_dlpack(retry_counter, assumed_align=4)


def _make_compile_repr_tensors(
    dtype: _torch.dtype,
    has_bias: bool,
    a_leading: int,
    b_leading: int,
    c_leading: int,
    addend: bool = False,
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
    retry = _retry_tensor(_torch.zeros(RETRY_COUNTER_SLOTS, dtype=_torch.int32, device="cuda"))
    if not has_bias:
        return (*tensors, None, retry)
    if addend:
        return (
            *tensors,
            _from_dlpack_dynamic(
                _torch.empty((batch, m, n), dtype=dtype, device="cuda").transpose(-2, -1), 1
            ),
            retry,
        )
    return (
        *tensors,
        _from_dlpack_dynamic(
            _torch.empty((n,), dtype=dtype, device="cuda").as_strided(
                size=(batch, n, m), stride=(0, 1, 0)
            ),
            1,
            2,
        ),
        retry,
    )


def _to_cute_swap(a, b, out, bias, addend=False):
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
        None
        if bias is None
        else _from_dlpack_dynamic(bias.unsqueeze(0).transpose(-2, -1), 1)
        if addend
        else _from_dlpack_dynamic(bias.as_strided(size=tensors[2].shape, stride=(0, 1, 0)), 1, 2),
        leading_dims,
    )


@functools.cache
def _get_compiled_splitk_kernel(
    device_index: int,
    dtype,
    tactic: SplitKTactic,
    use_pdl: bool,
    has_bias: bool,
    leading_dims: tuple[int, int, int],
    report_valid: bool,
    retry_warp: bool,
    pdl_wait_activation: bool,
    retry_limit: int,
    exact_smem: bool,
    smem_carveout: int | None,
    pzo: bool = False,
    early_trigger: bool = False,
    addend: bool = False,
    ready_wait: bool = False,
    l2_prefetch: bool = False,
    tma_store: bool = False,
):
    if dtype not in _SUPPORTED_TORCH_DTYPES:
        raise ValueError(f"split-K dense GEMM supports {_SUPPORTED_TORCH_DTYPES}; got {dtype}")

    with _torch.cuda.device(device_index):
        compile_tensors = _make_compile_repr_tensors(dtype, has_bias, *leading_dims, addend=addend)
        kernel = SplitKFgsGemmKernel(
            tactic=tactic,
            use_pdl=use_pdl,
            has_bias=has_bias,
            report_valid=report_valid,
            retry_warp=retry_warp,
            pdl_wait_activation=pdl_wait_activation,
            retry_limit=retry_limit,
            exact_smem=exact_smem,
            smem_carveout=smem_carveout,
            pzo=pzo,
            early_trigger=early_trigger,
            addend=addend,
            ready_wait=ready_wait,
            l2_prefetch=l2_prefetch,
            tma_store=tma_store,
        )
        stream = _cuda.CUstream(_torch.cuda.current_stream().cuda_stream)
        ready_addr = cutlass.Int64(0)
        if has_bias:
            return cute_ext.compile(_bmm_bias, kernel, *compile_tensors, ready_addr, stream)
        return cute_ext.compile(
            _bmm_no_bias,
            kernel,
            *compile_tensors[:3],
            compile_tensors[4],
            ready_addr,
            stream,
        )


def _validate_runtime_tensors(a, b, bias, out, addend=False) -> tuple[int, int, int]:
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
    if addend:
        if bias is None or bias.shape != (m, n) or bias.stride(-1) != 1 or bias.data_ptr() % 32:
            raise ValueError(f"addend must be a row-major, 32-byte aligned [{m}, {n}] tensor")
    elif bias is not None and (bias.ndim != 1 or bias.shape[0] != n or not bias.is_contiguous()):
        raise ValueError(
            f"bias must be contiguous with shape {(n,)}, "
            f"got shape {tuple(bias.shape)} and stride {bias.stride()}"
        )

    return m, n, k


_SCRATCH_RETRY_COUNTERS: dict[int, _torch.Tensor] = {}


def _scratch_retry_counter(device: _torch.device) -> _torch.Tensor:
    index = device.index if device.index is not None else _torch.cuda.current_device()
    if index not in _SCRATCH_RETRY_COUNTERS:
        if _torch.cuda.is_current_stream_capturing():
            raise RuntimeError(
                "split-K FGS GEMM: allocate the retry counter before CUDA graph capture (reserve_scratch)"
            )
        _SCRATCH_RETRY_COUNTERS[index] = _torch.zeros(
            RETRY_COUNTER_SLOTS, dtype=_torch.int32, device=device
        )
    return _SCRATCH_RETRY_COUNTERS[index]


def run_splitk_dense_fgs(
    a,
    b,
    bias,
    out,
    pdl: bool,
    tactic: SplitKTactic,
    *,
    report_valid: bool = True,
    retry_warp: bool = True,
    pdl_wait_activation: bool = False,
    retry_counter: _torch.Tensor | None = None,
    retry_limit: int = 0,
    exact_smem: bool = False,
    smem_carveout: int | None = None,
    pzo: bool = False,
    early_trigger: bool = False,
    addend: bool = False,
    ready: _torch.Tensor | None = None,
    ready_wait: bool = False,
    l2_prefetch: bool = False,
    tma_store: bool = False,
):
    """Run ``A[M,K] @ B[K,N]`` with the ``mm_bf16`` layouts; ``a`` is the FGS-checked operand.

    ``retry_counter`` (int32, ``RETRY_COUNTER_SLOTS`` elements) accumulates the
    activation re-issues. A CTA that exceeds ``retry_limit`` re-issues traps
    with the wait site. ``exact_smem`` and
    ``smem_carveout`` (percent, CUDA preferred carveout) let a consumer CTA share
    an SM with a concurrently running producer. ``pzo``, ``early_trigger`` and
    ``tma_store`` are the producer roles (module docstring). ``addend`` takes ``bias`` as a ``[M, N]``
    tensor added after the output rounding. ``ready`` (int32 per row of ``a``,
    needs ``ready_wait``) makes the activation loads wait per row instead of on
    the grid dependency.
    """
    m, n, k = _validate_runtime_tensors(a, b, bias, out, addend)
    validate_tactic(tactic, m, n, k)
    if tma_store and (out.stride(-1) != 1 or n % 8):
        raise ValueError("tma_store needs a row-major output with N % 8 == 0")
    if retry_counter is None:
        retry_counter = _scratch_retry_counter(a.device)
    elif (
        retry_counter.dtype != _torch.int32
        or retry_counter.numel() != RETRY_COUNTER_SLOTS
        or retry_counter.device != a.device
    ):
        raise ValueError(f"retry_counter must be int32[{RETRY_COUNTER_SLOTS}] on {a.device}")
    if ready is not None and (
        not ready_wait
        or ready.dtype != _torch.int32
        or ready.numel() < m
        or not ready.is_contiguous()
        or ready.device != a.device
    ):
        raise ValueError(f"ready must be a contiguous int32[>= {m}] on {a.device} with ready_wait")
    has_bias = bias is not None
    with _torch.cuda.device(a.device):
        tensors = _to_cute_swap(a, b, out, bias, addend)
        compiled = _get_compiled_splitk_kernel(
            device_index=a.get_device(),
            dtype=a.dtype,
            tactic=tactic,
            use_pdl=pdl,
            has_bias=has_bias,
            leading_dims=tensors[4],
            report_valid=report_valid,
            retry_warp=retry_warp,
            pdl_wait_activation=pdl_wait_activation,
            retry_limit=retry_limit,
            exact_smem=exact_smem,
            smem_carveout=smem_carveout,
            pzo=pzo,
            early_trigger=early_trigger,
            addend=addend,
            ready_wait=ready_wait,
            l2_prefetch=l2_prefetch,
            tma_store=tma_store,
        )
        compiled(
            *(tensors[:4] if has_bias else tensors[:3]),
            _retry_tensor(retry_counter),
            ready.data_ptr() if ready is not None else 0,
            _cuda.CUstream(_torch.cuda.current_stream(a.device).cuda_stream),
        )
    return out
