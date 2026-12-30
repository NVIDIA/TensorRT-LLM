# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
# Adapted from FlashInfer (Apache-2.0): flashinfer/gemm/kernels/dense_bf16_gemm_sm100_splitk.py
"""Step-5 BF16 output projection with a Lamport push epilogue.

This subset of kimi_k31/kernels/comm/bf16_ar_push_gemm.py uses Step-5's
local Lamport primitives. The projection runtime owns the TP4 and TP8 tactics.

The swap-AB tcgen05 kernel tiles output channels on M and tokens on N.
Each cluster rank accumulates a K slice in FP32. Rank zero sums the slices
in rank order, rounds once to BF16 and pushes the output to peer slots.
Only the token producer releases dependent grids, after its own PDL wait.
"""

from __future__ import annotations

import dataclasses
import functools

import cuda.bindings.driver as _cuda
import cutlass
import cutlass.cute as cute
import cutlass.utils as utils
import cutlass.utils.blackwell_helpers as sm100_utils
import torch
from cutlass import Int32
from cutlass._mlir.dialects import llvm
from cutlass.cute import experimental as cute_ext
from cutlass.cute.nvgpu import cpasync, tcgen05
from cutlass.cute.runtime import from_dlpack
from cutlass.cutlass_dsl import T, dsl_user_op
from cutlass.experimental import primitives as prims

from . import step5_lamport as _lam
from .step5_lamport import mbarrier_test_wait_acquire_cluster

#: Per-CTA SMEM capacity reported by CuTeDSL on SM100/SM103.
_SMEM_CAPACITY_BYTES = utils.get_smem_capacity_in_bytes("sm_100")

#: K extent of one CTA tile.
_CTA_K = 128

#: Bytes per FP32 partial exchanged through DSMEM.
_FP32_BYTES = 4

#: DSMEM mailbox base alignment, in bytes.
_MAILBOX_ALIGN_BYTES = 128

#: Size and alignment of one mbarrier, in bytes.
_MBARRIER_BYTES = 8

#: Size and alignment of the TMEM base pointer slot.
_TMEM_POINTER_BYTES = 4

#: Alignment of the staged output tile.
_TRANSPOSE_ALIGN_BYTES = 128

#: Bytes per BF16/FP16 element.
_AB_ELEMENT_BYTES = 2

#: Alignment of the A/B shared-memory buffers.
_AB_BUFFER_ALIGN_BYTES = 1024

#: L2 eviction hint for streamed weight tiles (CacheHintSm90::EVICT_FIRST).
_EVICT_FIRST = 0x12F0000000000000

#: Launch SMEM padding window to stay in the 132 KiB carveout for 1-CTA/SM tactics whose raw
#: footprint sits in (100 KiB, 113.5 KiB] (where two CTAs would fit in 228 KiB and trigger
#: carveout reconfiguration). Padding to 120 KiB (> 113.5 KiB, <= 131 KiB) enforces 1 CTA/SM
#: inside the 132 KiB carveout.
_CARVEOUT_132K_MIN_BYTES = 100 * 1024

_CARVEOUT_132K_PAD_BYTES = 120 * 1024


@dataclasses.dataclass(frozen=True)
class SplitKTactic:
    """One specialization; mma_m carries public N and mma_n carries public M."""

    mma_m: int
    mma_n: int
    split_k: int
    ab_stages: int
    prefetch_last: bool = False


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
    # Output tile staged for 16-byte multicast stores.
    cursor = (
        _align_up(cursor, _TRANSPOSE_ALIGN_BYTES) + tactic.mma_m * tactic.mma_n * _AB_ELEMENT_BYTES
    )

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


#: Rank that gathers partials and stores the output.
OWNER_RANK = 0

#: Named barrier of the four epilogue warps (0 is the CTA barrier).
_EPILOG_BARRIER_ID = 3

_MBAR_WAIT_LABEL_ID = [0]


@dsl_user_op
def _mbarrier_test_wait_cta(
    mbar_ptr: "cute.Pointer",
    phase,
    *,
    loc=None,
    ip=None,
) -> None:
    """Spin on ``mbarrier.test_wait`` (CTA acquire) until ``mbar_ptr`` completes ``phase``."""
    _MBAR_WAIT_LABEL_ID[0] += 1
    label = f"PUSH_GEMM_WAIT_{_MBAR_WAIT_LABEL_ID[0]}"
    llvm.inline_asm(
        None,
        [
            mbar_ptr.toint(loc=loc, ip=ip).ir_value(),
            Int32(phase).ir_value(loc=loc, ip=ip),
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
def _load_shared_u32x4(smem_ptr: "cute.Pointer", *, loc=None, ip=None):
    from cutlass._mlir import ir
    from cutlass._mlir.dialects import vector

    out = llvm.inline_asm(
        llvm.StructType.get_literal([T.i32()] * 4),
        [smem_ptr.toint(loc=loc, ip=ip).ir_value()],
        "ld.shared.v4.u32 {$0, $1, $2, $3}, [$4];",
        "=r,=r,=r,=r,r",
        has_side_effects=True,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
    )
    packed = vector.from_elements(
        ir.VectorType.get([4], T.i32()),
        [llvm.extractvalue(T.i32(), out, [i]) for i in range(4)],
    )
    return cute.TensorSSA(packed, 4, cutlass.Uint32)


@dsl_user_op
def _load_shared_f32x4(smem_ptr: "cute.Pointer", *, loc=None, ip=None):
    """Four FP32 values from one 16-byte shared-memory vector."""
    out = llvm.inline_asm(
        llvm.StructType.get_literal([T.f32()] * 4),
        [smem_ptr.toint(loc=loc, ip=ip).ir_value()],
        "ld.shared.v4.f32 {$0, $1, $2, $3}, [$4];",
        "=f,=f,=f,=f,r",
        has_side_effects=True,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
    )
    return [cutlass.Float32(llvm.extractvalue(T.f32(), out, [i])) for i in range(4)]


#: Largest token count the kernel serves.
MAX_M = 192


class Bf16ArPushGemmKernel:
    """BF16 GEMM with a cluster-local split-K reduction whose epilogue pushes the BF16 output
    into the Lamport slots of the next MNNVL all-reduce (see the module docstring)."""

    def __init__(
        self,
        *,
        tactic: SplitKTactic,
        use_pdl: bool,
        hidden_dim: int,
        world: int,
        one_shot: bool,
        local_output: bool = False,
    ) -> None:
        self.hidden_dim = hidden_dim
        self.world = world
        self.one_shot = one_shot
        self.local_output = local_output
        smem_bytes = min(
            _align_up(_smem_bytes(tactic, tactic.ab_stages), 1024) + 1024, _SMEM_CAPACITY_BYTES
        )
        if _CARVEOUT_132K_MIN_BYTES < smem_bytes < _CARVEOUT_132K_PAD_BYTES:
            smem_bytes = _CARVEOUT_132K_PAD_BYTES
        self.smem_bytes = smem_bytes
        self.acc_dtype = cutlass.Float32
        self.cta_m = tactic.mma_m
        self.cta_n = tactic.mma_n
        self.cta_k = _CTA_K
        self.num_tmem_cols = max(32, 1 << (tactic.mma_n - 1).bit_length())
        self.num_ab_stage = tactic.ab_stages
        self.prefetch_last = tactic.prefetch_last
        self.split_k = tactic.split_k
        self.use_pdl = use_pdl
        self.has_bias = False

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
        peer_ptrs: cutlass.Int64,
        mc_base: cutlass.Int64,
        flags: cutlass.Int64,
        rank: cutlass.Int32,
        stream: _cuda.CUstream,
    ):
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
        # Grid-y packs output-N tile and cluster rank.
        self.kernel(
            tiled_mma,
            tma_atom_a,
            tma_tensor_a,
            b,
            c,
            a_smem_layout_staged,
            peer_ptrs,
            mc_base,
            flags,
            rank,
        ).launch(
            grid=(
                cute.ceil_div(c.layout.shape[0], self.cta_m),
                cute.ceil_div(c.layout.shape[1], self.cta_n) * self.split_k,
                c.layout.shape[2],
            ),
            block=(self.threads_per_cta, 1, 1),
            cluster=self.cluster_shape,
            # The tactic's own footprint (padded into 132 KiB carveout when in
            # (100 KiB, 120 KiB)) so small tiles can run two CTAs per SM while
            # single-CTA tiles avoid 228 KiB carveout reconfiguration.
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
        mC: cute.Tensor,  # (Gemm_M, Gemm_N, Gemm_L), M-major: only its tiling is used
        a_smem_layout_staged: cute.ComposedLayout,
        peer_ptrs: cutlass.Int64,
        mc_base: cutlass.Int64,
        flags: cutlass.Int64,
        rank: cutlass.Int32,
    ):
        """Allocate storage and dispatch the specialized warps."""
        stages = self.num_ab_stage

        ab_dtype = mB.element_type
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
        # Column-contiguous output tile: lets the owner store 16-byte vectors
        # (the TMEM partition gives each thread one column of many tokens).
        staging = cute_ext.allocate(
            mC.element_type,
            cute.AddressSpace.smem,
            cute.make_layout((self.cta_m, self.cta_n), stride=(1, self.cta_m)),
            alignment=_TRANSPOSE_ALIGN_BYTES,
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

        # Host validation guarantees an equal K partition; a K tail (one split only) is the last tile, whose
        # columns past K the TMA loads as zeros.
        k_tile_count = cute.ceil_div(cute.size(mB, mode=[1]), self.cta_k) // self.split_k
        k_tile_start = split_rank * k_tile_count

        if cutlass.const_expr(self.split_k > 1):
            cute.arch.cluster_wait()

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
                bar_full,
                bar_empty,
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
        elif warp_idx == 3:
            if cutlass.const_expr(self.prefetch_last):
                # Each split stages five weight tiles. Prefetch the sixth while KDA produces the activation.
                last = k_tile_start + k_tile_count - Int32(1)
                with cute.arch.elect_one():
                    cute.prefetch(tma_atom_a, tAgA[(None, bidx, last, l_idx)])
        elif warp_idx >= 4:
            self.epilog_warp(
                bar_tma_epilog,
                bar_mma_epilog,
                bar_tmem_alloc,
                tmem_base_ptr,
                acc_layout,
                cute.local_tile(mC, c_tiler_mn, (bidx, n_idx, l_idx)),
                cute.arch.thread_idx()[0] - 128,
                mC.element_type,
                utils.LayoutEnum.from_tensor(mC),
                mailbox,
                bar_reduce,
                split_rank,
                staging,
                cute.size(mC, mode=[1]),
                n_idx,
                bidx,
                peer_ptrs,
                mc_base,
                flags,
                rank,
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
        empty_phase = cutlass.Int32(1)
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
                cache_policy=cutlass.Int64(_EVICT_FIRST),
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
        if cutlass.const_expr(not is_a and self.use_pdl):
            cute.arch.griddepcontrol_wait()
            # The dependent (the consumer that finishes the all-reduce) reads the workspace's
            # rotation state as soon as it is resident: release it only once this grid has
            # passed its own wait, i.e. every earlier grid (the previous call included) is done.
            cute.arch.griddepcontrol_launch_dependents()

        empty_phase = cutlass.Int32(1)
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
            if stage == stages - 1:
                empty_phase = empty_phase ^ 1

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
        prims.tcgen05_fence(prims.Tcgen05Fence.BEFORE_THREAD_SYNC)
        cute.arch.mbarrier_arrive(bar_tmem_alloc)
        cute.arch.relinquish_tmem_alloc_permit(is_two_cta=False)

        tmem_ptr = cute.arch.retrieve_tmem_ptr(self.acc_dtype, 16, tmem_base_ptr)
        accumulator = cute.make_tensor(tmem_ptr, acc_layout)[None, None, None, 0]
        mma_atom = cute.make_mma_atom(tiled_mma.op)
        full_phase = cutlass.Int32(0)
        for k_tile in cutlass.range(k_tile_count, unroll=1):
            stage = k_tile % self.num_ab_stage
            _mbarrier_test_wait_cta(bar_full + stage, full_phase)
            prims.tcgen05_fence(prims.Tcgen05Fence.AFTER_THREAD_SYNC)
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
        # Phase 0 (the allocation, with the epilogue's first arrivals) completes before this warp's phase-1 arrival.
        _mbarrier_test_wait_cta(bar_tmem_alloc, 0)
        cute.arch.mbarrier_arrive(bar_tmem_alloc)
        _mbarrier_test_wait_cta(bar_tmem_alloc, 1)
        prims.tcgen05_fence(prims.Tcgen05Fence.AFTER_THREAD_SYNC)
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
        epi_tid: cutlass.Int32,
        c_dtype: cutlass.Constexpr,
        d_layout: cutlass.Constexpr,
        mailbox,
        bar_reduce,
        split_rank: cutlass.Int32,
        staging: cute.Tensor,
        rows: cutlass.Int32,
        n_idx: cutlass.Int32,
        m_idx: cutlass.Int32,
        peer_ptrs: cutlass.Int64,
        mc_base: cutlass.Int64,
        flags: cutlass.Int64,
        rank: cutlass.Int32,
    ):
        # Wait until MMA publishes the TMEM base pointer.
        cute.arch.mbarrier_arrive(bar_tmem_alloc)
        _mbarrier_test_wait_cta(bar_tmem_alloc, 0)
        prims.tcgen05_fence(prims.Tcgen05Fence.AFTER_THREAD_SYNC)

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

        # Hoist PDL wait, Lamport rotation state, and peer pointer / destination slot computation
        # before waiting on bar_mma_epilog so global memory latency overlaps with MMA execution.
        chunks_per_token = self.cta_m // 8
        total_chunks = self.cta_n * chunks_per_token
        n_push_iters = (total_chunks + self.epilog_threads - 1) // self.epilog_threads
        dst_addrs = cute.make_rmem_tensor((n_push_iters,), cutlass.Int64)
        if split_rank == OWNER_RANK:
            if cutlass.const_expr(self.use_pdl):
                cute.arch.griddepcontrol_wait()
            cur, nbytes = Int32(0), Int32(0)
            if cutlass.const_expr(not self.local_output):
                cur, _d, nbytes, _s = _lam.ld_volatile_v4(flags)
            for i in cutlass.range_constexpr(n_push_iters):
                chunk = epi_tid + Int32(i * self.epilog_threads)
                token = chunk // Int32(chunks_per_token)
                column = (chunk - token * Int32(chunks_per_token)) * Int32(8)
                tok = n_idx * Int32(self.cta_n) + token
                if chunk < Int32(total_chunks) and tok < rows:
                    if cutlass.const_expr(self.local_output):
                        dst_addrs[i] = (
                            gD_tile.iterator.toint()
                            + cutlass.Int64(token * self.hidden_dim + column) * 2
                        )
                    else:
                        dst_addrs[i] = _lam.push_slot(
                            peer_ptrs,
                            mc_base,
                            cur,
                            nbytes,
                            tok,
                            rank,
                            m_idx * Int32(self.cta_m) + column,
                            self.world,
                            self.hidden_dim,
                            self.one_shot,
                        )

        _mbarrier_test_wait_cta(bar_mma_epilog, 0)
        prims.tcgen05_fence(prims.Tcgen05Fence.AFTER_THREAD_SYNC)
        cute_ext.partition_and_copy(thr_t2r, acc_view, rAcc)
        # Make tcgen05.ld visible before TMEM release and RMEM use.
        cute.arch.fence_view_async_tmem_load()
        prims.tcgen05_fence(prims.Tcgen05Fence.BEFORE_THREAD_SYNC)
        cute.arch.mbarrier_arrive(bar_tmem_alloc)

        # Peers publish FP32 partials; only rank 0 reduces and stores. The mailbox holds, per peer
        # and per 4-value group, the 128 epilogue threads' 16-byte vectors side by side, so the
        # peers' remote stores and the owner's loads are bank-conflict free.
        if cutlass.const_expr(self.split_k > 1):
            assert cute.size(rmem_layout) == self.mailbox_elements // (
                (self.split_k - 1) * self.epilog_threads
            )
            values_per_thread = cutlass.const_expr(cute.size(rmem_layout))
            values_per_peer = cutlass.const_expr(self.epilog_threads * values_per_thread)
            group_stride = cutlass.const_expr(self.epilog_threads * 4)
            if split_rank != OWNER_RANK:
                for value_idx in cutlass.range_constexpr(0, values_per_thread, 4):
                    _store_shared_remote_v4(
                        rAcc[value_idx],
                        rAcc[value_idx + 1],
                        rAcc[value_idx + 2],
                        rAcc[value_idx + 3],
                        mailbox.iterator
                        + (split_rank - Int32(1)) * values_per_peer
                        + (value_idx // 4) * group_stride
                        + epi_tid * 4,
                        bar_reduce,
                        Int32(OWNER_RANK),
                    )
            else:
                if epi_tid == 0:
                    cute.arch.mbarrier_arrive_and_expect_tx(
                        bar_reduce, self.expected_transaction_bytes
                    )
                while mbarrier_test_wait_acquire_cluster(bar_reduce.toint(), Int32(0)) == 0:
                    pass
                # Rank order: ((rank 0 + rank 1) + rank 2) + rank 3, per value.
                for peer in cutlass.range_constexpr(self.split_k - 1):
                    for value_idx in cutlass.range_constexpr(0, values_per_thread, 4):
                        partials = _load_shared_f32x4(
                            mailbox.iterator
                            + peer * values_per_peer
                            + (value_idx // 4) * group_stride
                            + epi_tid * 4
                        )
                        for lane_value in cutlass.range_constexpr(4):
                            rAcc[value_idx + lane_value] = (
                                rAcc[value_idx + lane_value] + partials[lane_value]
                            )

        if split_rank == OWNER_RANK:
            # Round to BF16 (push_v4 sends -0 as +0, as the MNNVL all-reduce's copy phase does).
            rD.store(rAcc.load().to(c_dtype))
            cute_ext.partition_and_copy(thr_t2r, rD, staging)
            cute.arch.barrier(barrier_id=_EPILOG_BARRIER_ID, number_of_threads=self.epilog_threads)
            for i in cutlass.range_constexpr(n_push_iters):
                chunk = epi_tid + Int32(i * self.epilog_threads)
                token = chunk // Int32(chunks_per_token)
                column = (chunk - token * Int32(chunks_per_token)) * Int32(8)
                tok = n_idx * Int32(self.cta_n) + token
                if chunk < Int32(total_chunks) and tok < rows:
                    packed = _load_shared_u32x4(
                        staging.iterator + token * Int32(self.cta_m) + column
                    )
                    _lam.push_v4(
                        dst_addrs[i], packed[0], packed[1], packed[2], packed[3], self.one_shot
                    )


Bf16ArPushGemmKernel.kernel.set_name_prefix(
    Bf16ArPushGemmKernel.__name__, remove_cutlass_symbol=True, keep_mangled_name=False
)


@cute.experimental.jit
def _launch(
    gemm_op: cutlass.Constexpr,
    weight: cute.Tensor,
    tokens: cute.Tensor,
    out: cute.Tensor,
    rows: Int32,
    peer_ptrs: cutlass.Int64,
    mc_base: cutlass.Int64,
    flags: cutlass.Int64,
    rank: Int32,
    hidden_dim: cutlass.Constexpr,
    tokens_row_stride: cutlass.Constexpr,
    stream: _cuda.CUstream,
):
    """``weight`` [N, K] and ``tokens`` [M, K] K-major (row stride ``tokens_row_stride``); ``out``
    [M, N] gives the output tiling only."""
    k = cute.size(weight, mode=[1])
    m_a = cute.make_tensor(weight.iterator, cute.make_layout((hidden_dim, k, 1), stride=(k, 1, 0)))
    m_b = cute.make_tensor(
        tokens.iterator, cute.make_layout((rows, k, 1), stride=(tokens_row_stride, 1, 0))
    )
    m_c = cute.make_tensor(
        out.iterator, cute.make_layout((hidden_dim, rows, 1), stride=(1, hidden_dim, 0))
    )
    gemm_op(m_a, m_b, m_c, peer_ptrs, mc_base, flags, rank, stream)


@functools.cache
def _compiled(
    tactic: SplitKTactic,
    n: int,
    k: int,
    tokens_row_stride: int,
    world: int,
    one_shot: bool,
    use_pdl: bool,
    device_index: int,
    local_output: bool = False,
):
    device = torch.device("cuda", device_index)
    kernel = Bf16ArPushGemmKernel(
        tactic=tactic,
        use_pdl=use_pdl,
        hidden_dim=n,
        world=world,
        one_shot=one_shot,
        local_output=local_output,
    )
    weight = torch.empty((n, k), dtype=torch.bfloat16, device=device)
    if tokens_row_stride == k:
        tokens = torch.empty((MAX_M, k), dtype=torch.bfloat16, device=device)
        tokens_arg = from_dlpack(tokens, assumed_align=32).mark_compact_shape_dynamic(
            mode=0, stride_order=(0, 1)
        )
    else:
        tokens = torch.empty((MAX_M, tokens_row_stride), dtype=torch.bfloat16, device=device)[:, :k]
        tokens_arg = from_dlpack(tokens, assumed_align=32).mark_layout_dynamic(leading_dim=1)
    out = torch.empty((MAX_M, n), dtype=torch.bfloat16, device=device)
    return cute_ext.compile(
        _launch,
        kernel,
        from_dlpack(weight, assumed_align=32),
        tokens_arg,
        from_dlpack(out, assumed_align=32).mark_compact_shape_dynamic(mode=0, stride_order=(0, 1)),
        Int32(MAX_M),
        cutlass.Int64(0),
        cutlass.Int64(0),
        cutlass.Int64(0),
        Int32(0),
        n,
        tokens_row_stride,
        _cuda.CUstream(torch.cuda.current_stream(device).cuda_stream),
    )
