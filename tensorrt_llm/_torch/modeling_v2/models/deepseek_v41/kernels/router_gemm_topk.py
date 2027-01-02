# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""DeepSeek-V4 MoE router on SM107: the BF16 router GEMM with sqrt-softplus top-k routing in its epilogue; ids and
weights are bitwise ``DeepSeekV4MoeRoutingMethod.apply`` of the FP32 logits."""

import functools
from typing import Tuple

import cutlass
import cutlass.cute as cute
import cutlass.pipeline as pipeline
import cutlass.utils as utils
import torch
from cuda.bindings.driver import CUstream
from cutlass._mlir.dialects import arith, llvm
from cutlass.cute.nvgpu import cpasync, tcgen05
from cutlass.cutlass_dsl import dsl_user_op
from cutlass.pipeline import pipeline_init_arrive, pipeline_init_wait

from tensorrt_llm._torch.kernels.blackwell.custom_pipeline import PipelineTmaUmma, PipelineUmmaAsync
from tensorrt_llm._torch.kernels.blackwell.utils import (
    TRTLLM_ENABLE_PDL,
    griddepcontrol_launch_dependents,
    griddepcontrol_wait,
)
from tensorrt_llm._torch.kernels.rubin.dense_bf16_gemm_persistent import PersistentDenseGemmKernel
from tensorrt_llm._torch.moe.kernels.blackwell.dsv4_route_quant import (
    _add_rn,
    _bits,
    _from_bits,
    _mul_rn,
    _ordered,
)

Int32, Int64, Float32 = cutlass.Int32, cutlass.Int64, cutlass.Float32


def _ordered_asm(result_type, operands, code: str, constraints: str, loc, ip):
    """Inline PTX kept in program order (memory ordering across CTAs and barriers)."""
    return llvm.inline_asm(
        result_type,
        [operand.ir_value(loc=loc, ip=ip) for operand in operands],
        code,
        constraints,
        has_side_effects=True,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )


# Per row and expert half: top-k keys, experts and unbiased scores (as bits).
_SLOTS = 3
# Experts per TMEM load (32x32b.x32: a thread per row).
_COLS_PER_LOAD = 32


@dsl_user_op
def _select(cond, if_value, else_value, *, loc=None, ip=None):
    kind = type(if_value)
    return kind(
        arith.select(
            cutlass.Boolean(cond).ir_value(loc=loc, ip=ip),
            kind(if_value).ir_value(loc=loc, ip=ip),
            kind(else_value).ir_value(loc=loc, ip=ip),
            loc=loc,
            ip=ip,
        )
    )


@dsl_user_op
def _st_async_cluster(
    addr: Int32, rank: Int32, value: Int32, mbar: Int32, *, loc=None, ip=None
) -> None:
    """``st.async`` of ``value`` to cluster CTA ``rank`` at the shared address ``addr`` of this CTA; its 4 bytes
    complete the transaction count of that CTA's mbarrier at this CTA's shared address ``mbar``."""
    _ordered_asm(
        None,
        [Int32(addr), Int32(rank), Int32(value), Int32(mbar)],
        "{\n.reg .b32 remote, remote_bar;\nmapa.shared::cluster.u32 remote, $0, $1;\n"
        "mapa.shared::cluster.u32 remote_bar, $3, $1;\n"
        "st.async.shared::cluster.mbarrier::complete_tx::bytes.b32 [remote], $2, [remote_bar];\n}",
        "r,r,r,r",
        loc,
        ip,
    )


@dsl_user_op
def _arm_tx(addr: Int32, tx_bytes: Int32, *, loc=None, ip=None) -> None:
    """Arrive on the local mbarrier at shared address ``addr``, expecting ``tx_bytes`` more transaction bytes."""
    _ordered_asm(
        None,
        [Int32(addr), Int32(tx_bytes)],
        "mbarrier.arrive.expect_tx.shared::cta.b64 _, [$0], $1;",
        "r,r",
        loc,
        ip,
    )


@dsl_user_op
def _arrive_cluster(addr: Int32, rank: Int32, *, loc=None, ip=None) -> None:
    """Release-arrive at cluster scope on the mbarrier of cluster CTA ``rank`` at this CTA's shared address."""
    _ordered_asm(
        None,
        [Int32(addr), Int32(rank)],
        "{\n.reg .b32 remote;\nmapa.shared::cluster.u32 remote, $0, $1;\n"
        "mbarrier.arrive.release.cluster.shared::cluster.b64 _, [remote];\n}",
        "r,r",
        loc,
        ip,
    )


@dsl_user_op
def _wait_cluster(addr: Int32, phase: Int32, *, loc=None, ip=None) -> None:
    """Acquire-wait at cluster scope until the phase of parity ``phase`` of the local mbarrier has completed."""
    _ordered_asm(
        None,
        [Int32(addr), Int32(phase)],
        "{\n.reg .pred done;\nWAIT_PHASE:\n"
        "mbarrier.try_wait.parity.acquire.cluster.shared::cta.b64 done, [$0], $1;\n"
        "@!done bra WAIT_PHASE;\n}",
        "r,r",
        loc,
        ip,
    )


class Sm107RouterGemmTopKKernel(PersistentDenseGemmKernel):
    """``ids, weights = route(x @ w.T)`` for ``num_experts`` experts in two halves of N; 2-CTA MMA, M 256."""

    def __init__(self, num_experts: int, top_k: int, max_num_ab_stage: int = 0):
        # a row block's two expert halves run in one (2, 2) cluster, which merges their picks
        super().__init__(
            acc_dtype=cutlass.Float32,
            use_2cta_instrs=True,
            mma_tiler_mn=(256, num_experts // 2),
            cluster_shape_mn=(2, 2),
            use_tma_store=False,
            max_num_ab_stage=max_num_ab_stage,
        )
        self.num_experts = num_experts
        self.top_k = top_k
        epilogue_groups = 3
        if (num_experts // 2) // _COLS_PER_LOAD % epilogue_groups:
            raise ValueError("the three epilogue groups must split a tile's TMEM loads evenly")
        self.epilogue_groups = epilogue_groups
        # Groups of four epilogue warps; each scores 1 / epilogue_groups of a tile's experts for all its rows.
        self.epilogue_warp_id = tuple(range(4 * epilogue_groups))
        self.mma_warp_id = 4 * epilogue_groups
        self.tma_warp_id = 4 * epilogue_groups + 1
        self.threads_per_cta = 32 * (4 * epilogue_groups + 2)
        self.group_bar_id = 4

    def _setup_attributes(self):
        tiled_mma = self._create_tiled_mma()
        mma_inst_shape_k = cute.size(tiled_mma.shape_mnk, mode=[2])
        self.mma_tiler = (self.mma_tiler[0], self.mma_tiler[1], mma_inst_shape_k * 4)
        self.cta_tile_shape_mnk = (
            self.mma_tiler[0] // cute.size(tiled_mma.thr_id.shape),
            self.mma_tiler[1],
            self.mma_tiler[2],
        )
        self.cluster_layout_vmnk = cute.tiled_divide(
            cute.make_layout((*self.cluster_shape_mn, 1)), (tiled_mma.thr_id.shape,)
        )
        self.num_mcast_ctas_a = cute.size(self.cluster_layout_vmnk.shape[2])
        self.num_mcast_ctas_b = cute.size(self.cluster_layout_vmnk.shape[1])
        self.is_a_mcast = self.num_mcast_ctas_a > 1
        self.is_b_mcast = self.num_mcast_ctas_b > 1
        self.epi_tile = (self.cta_tile_shape_mnk[0], 32)
        self.num_acc_stage = 2
        a_stage = utils.sm100.make_smem_layout_a(tiled_mma, self.mma_tiler, self.a_dtype, 1)
        b_stage = utils.sm100.make_smem_layout_b(tiled_mma, self.mma_tiler, self.b_dtype, 1)
        ab_bytes = cute.size_in_bytes(self.a_dtype, a_stage) + cute.size_in_bytes(
            self.b_dtype, b_stage
        )
        # Barriers, TMEM holder, selection bias, the later groups' picks and the other half's picks and barriers.
        reserved = (
            2048
            + 4 * self.num_experts
            + 4 * 2 * (self.epilogue_groups - 1) * 128 * _SLOTS * self.top_k
            + 4 * 2 * 128 * _SLOTS * self.top_k
            + 64
        )
        self.num_ab_stage = (utils.get_smem_capacity_in_bytes() - reserved) // ab_bytes
        if self._max_num_ab_stage > 0:
            self.num_ab_stage = min(self.num_ab_stage, self._max_num_ab_stage)
        self.a_smem_layout_staged = utils.sm100.make_smem_layout_a(
            tiled_mma, self.mma_tiler, self.a_dtype, self.num_ab_stage
        )
        self.b_smem_layout_staged = utils.sm100.make_smem_layout_b(
            tiled_mma, self.mma_tiler, self.b_dtype, self.num_ab_stage
        )
        self.num_tmem_alloc_cols = self._compute_num_tmem_alloc_cols(
            tiled_mma, self.mma_tiler, self.num_acc_stage, self.arch
        )

    @cute.jit
    def __call__(
        self,
        x: cute.Tensor,
        w: cute.Tensor,
        bias: cute.Tensor,
        ids: cute.Tensor,
        weights: cute.Tensor,
        routed_scaling_factor: Float32,
        max_active_clusters: cutlass.Constexpr,
        stream: CUstream,
    ):
        m = x.shape[0]
        k = x.shape[1]
        a = cute.make_tensor(x.iterator, cute.make_layout((m, k, 1), stride=(x.stride[0], 1, 0)))
        b = cute.make_tensor(
            w.iterator, cute.make_layout((self.num_experts, k, 1), stride=(w.stride[0], 1, 0))
        )
        self.a_dtype = a.element_type
        self.b_dtype = b.element_type
        self.a_major_mode = utils.LayoutEnum.from_tensor(a).mma_major_mode()
        self.b_major_mode = utils.LayoutEnum.from_tensor(b).mma_major_mode()
        tiled_mma = self._create_tiled_mma()
        self._setup_attributes()
        atom_thr_size = cute.size(tiled_mma.thr_id.shape)

        a_op = utils.sm100.cluster_shape_to_tma_atom_A(self.cluster_shape_mn, tiled_mma.thr_id)
        a_smem_layout = cute.slice_(self.a_smem_layout_staged, (None, None, None, 0))
        tma_atom_a, tma_tensor_a = cute.nvgpu.make_tiled_tma_atom_A(
            a_op, a, a_smem_layout, self.mma_tiler, tiled_mma, self.cluster_layout_vmnk.shape
        )
        b_op = utils.sm100.cluster_shape_to_tma_atom_B(self.cluster_shape_mn, tiled_mma.thr_id)
        b_smem_layout = cute.slice_(self.b_smem_layout_staged, (None, None, None, 0))
        tma_atom_b, tma_tensor_b = cute.nvgpu.make_tiled_tma_atom_B(
            b_op, b, b_smem_layout, self.mma_tiler, tiled_mma, self.cluster_layout_vmnk.shape
        )
        self.num_tma_load_bytes = (
            cute.size_in_bytes(self.a_dtype, a_smem_layout)
            + cute.size_in_bytes(self.b_dtype, b_smem_layout)
        ) * atom_thr_size

        # The logits' shape, for the tile scheduler and the epilogue's coordinates; never accessed.
        c_shape = cute.make_tensor(
            weights.iterator, cute.make_layout((m, self.num_experts, 1), stride=(0, 0, 0))
        )
        self.tile_sched_params, grid = self._compute_grid(
            c_shape,
            self.cta_tile_shape_mnk,
            self.cluster_shape_mn,
            self.swizzle_size,
            self.raster_along,
            max_active_clusters,
        )
        self.kernel(
            tiled_mma,
            tma_atom_a,
            tma_tensor_a,
            tma_atom_b,
            tma_tensor_b,
            c_shape,
            bias,
            ids,
            weights,
            routed_scaling_factor,
            self.cluster_layout_vmnk,
            self.a_smem_layout_staged,
            self.b_smem_layout_staged,
            self.epi_tile,
            self.tile_sched_params,
        ).launch(
            grid=grid,
            block=[self.threads_per_cta, 1, 1],
            cluster=(*self.cluster_shape_mn, 1),
            stream=stream,
            use_pdl=TRTLLM_ENABLE_PDL,
        )

    @cute.jit
    def _insert(
        self,
        keys: cute.Tensor,
        experts: cute.Tensor,
        scores: cute.Tensor,
        key: Int32,
        expert: Int32,
        score: Float32,
        ahead_of_equal: cutlass.Constexpr,
    ):
        """Insert into the top-k kept in descending key order; with ``ahead_of_equal`` the entry goes
        before equal keys, else after them."""
        k = [keys[p] for p in range(self.top_k)]
        e = [experts[p] for p in range(self.top_k)]
        v = [scores[p] for p in range(self.top_k)]
        if cutlass.const_expr(ahead_of_equal):
            c = [key >= k[p] for p in range(self.top_k)]
        else:
            c = [key > k[p] for p in range(self.top_k)]
        keys[0] = _select(c[0], key, k[0])
        experts[0] = _select(c[0], expert, e[0])
        scores[0] = _select(c[0], score, v[0])
        for p in cutlass.range_constexpr(1, self.top_k):
            keys[p] = _select(c[p - 1], k[p - 1], _select(c[p], key, k[p]))
            experts[p] = _select(c[p - 1], e[p - 1], _select(c[p], expert, e[p]))
            scores[p] = _select(c[p - 1], v[p - 1], _select(c[p], score, v[p]))

    @cute.kernel
    def kernel(
        self,
        tiled_mma: cute.TiledMma,
        tma_atom_a: cute.CopyAtom,
        mA_mkl: cute.Tensor,
        tma_atom_b: cute.CopyAtom,
        mB_nkl: cute.Tensor,
        mC_mnl: cute.Tensor,
        bias: cute.Tensor,
        ids: cute.Tensor,
        weights: cute.Tensor,
        routed_scaling_factor: Float32,
        cluster_layout_vmnk: cute.Layout,
        a_smem_layout_staged: cute.ComposedLayout,
        b_smem_layout_staged: cute.ComposedLayout,
        epi_tile: cute.Tile,
        tile_sched_params: utils.PersistentTileSchedulerParams,
    ):
        warp_idx = cute.arch.make_warp_uniform(cute.arch.warp_idx())
        if warp_idx == self.tma_warp_id:
            cpasync.prefetch_descriptor(tma_atom_a)
            cpasync.prefetch_descriptor(tma_atom_b)

        use_2cta_instrs = cute.size(tiled_mma.thr_id.shape) == 2
        bidx, _, _ = cute.arch.block_idx()
        mma_tile_coord_v = bidx % cute.size(tiled_mma.thr_id.shape)
        is_leader_cta = mma_tile_coord_v == 0
        cta_rank_in_cluster = cute.arch.make_warp_uniform(cute.arch.block_idx_in_cluster())
        block_in_cluster_coord_vmnk = cluster_layout_vmnk.get_flat_coord(cta_rank_in_cluster)
        tidx, _, _ = cute.arch.thread_idx()

        @cute.struct
        class SharedStorage:
            ab_full_mbar_ptr: cute.struct.MemRange[cutlass.Int64, self.num_ab_stage * 2]
            acc_full_mbar_ptr: cute.struct.MemRange[cutlass.Int64, self.num_acc_stage * 2]
            tmem_dealloc_mbar: cutlass.Int64
            tmem_holding_buf: cutlass.Int32
            bias: cute.struct.MemRange[cutlass.Float32, self.num_experts]
            picks: cute.struct.MemRange[
                cutlass.Int32, 2 * (self.epilogue_groups - 1) * 128 * _SLOTS * self.top_k
            ]

        smem = utils.SmemAllocator()
        storage = smem.allocate(SharedStorage)

        ab_pipeline_producer_group = pipeline.CooperativeGroup(pipeline.Agent.Thread)
        num_tma_producer = self.num_mcast_ctas_a + self.num_mcast_ctas_b - 1
        ab_pipeline_consumer_group = pipeline.CooperativeGroup(
            pipeline.Agent.Thread, num_tma_producer
        )
        ab_producer, ab_consumer = PipelineTmaUmma.create(
            barrier_storage=storage.ab_full_mbar_ptr.data_ptr(),
            num_stages=self.num_ab_stage,
            producer_group=ab_pipeline_producer_group,
            consumer_group=ab_pipeline_consumer_group,
            tx_count=self.num_tma_load_bytes,
            cta_layout_vmnk=cluster_layout_vmnk,
        ).make_participants()

        acc_pipeline_producer_group = pipeline.CooperativeGroup(pipeline.Agent.Thread)
        num_acc_consumer_threads = len(self.epilogue_warp_id) * (2 if use_2cta_instrs else 1)
        acc_pipeline_consumer_group = pipeline.CooperativeGroup(
            pipeline.Agent.Thread, num_acc_consumer_threads
        )
        acc_pipeline = PipelineUmmaAsync.create(
            barrier_storage=storage.acc_full_mbar_ptr.data_ptr(),
            num_stages=self.num_acc_stage,
            producer_group=acc_pipeline_producer_group,
            consumer_group=acc_pipeline_consumer_group,
            cta_layout_vmnk=cluster_layout_vmnk,
        )

        tmem_alloc_barrier = pipeline.NamedBarrier(
            barrier_id=self.tmem_alloc_sync_bar_id,
            num_threads=32 * len((self.mma_warp_id, *self.epilogue_warp_id)),
        )
        tmem = utils.TmemAllocator(
            storage.tmem_holding_buf.ptr,
            barrier_for_retrieve=tmem_alloc_barrier,
            allocator_warp_id=self.epilogue_warp_id[0],
            is_two_cta=use_2cta_instrs,
            two_cta_tmem_dealloc_mbar_ptr=storage.tmem_dealloc_mbar.ptr,
        )

        sA = smem.allocate_tensor(
            element_type=self.a_dtype,
            layout=a_smem_layout_staged.outer,
            byte_alignment=128,
            swizzle=a_smem_layout_staged.inner,
        )
        sB = smem.allocate_tensor(
            element_type=self.b_dtype,
            layout=b_smem_layout_staged.outer,
            byte_alignment=128,
            swizzle=b_smem_layout_staged.inner,
        )
        # Per tile parity: full (one arrival and the other half's picks as transaction bytes), then empty.
        x_bars = smem.allocate_array(cutlass.Int64, 4, byte_alignment=8)
        x_picks_ptr = smem.allocate_array(
            cutlass.Int32, 2 * 128 * _SLOTS * self.top_k, byte_alignment=16
        )
        if tidx == 0:
            for i in cutlass.range_constexpr(4):
                cute.arch.mbarrier_init(x_bars + i, 1)
            # Both slots are armed before the other half can send into them.
            for i in cutlass.range_constexpr(2):
                _arm_tx(Int32((x_bars + i).toint()), Int32(4 * 128 * _SLOTS * self.top_k))
            cute.arch.mbarrier_init_fence()
        pipeline_init_arrive(cluster_shape_mn=self.cluster_shape_mn, is_relaxed=True)

        a_full_mcast_mask = None
        b_full_mcast_mask = None
        if cutlass.const_expr(self.is_a_mcast or self.is_b_mcast or use_2cta_instrs):
            a_full_mcast_mask = cpasync.create_tma_multicast_mask(
                cluster_layout_vmnk, block_in_cluster_coord_vmnk, mcast_mode=2
            )
            b_full_mcast_mask = cpasync.create_tma_multicast_mask(
                cluster_layout_vmnk, block_in_cluster_coord_vmnk, mcast_mode=1
            )

        gA_mkl = cute.local_tile(
            mA_mkl, cute.slice_(self.mma_tiler, (None, 0, None)), (None, None, None)
        )
        gB_nkl = cute.local_tile(
            mB_nkl, cute.slice_(self.mma_tiler, (0, None, None)), (None, None, None)
        )
        cC_mnl = cute.local_tile(
            cute.make_identity_tensor(mC_mnl.shape),
            cute.slice_(self.mma_tiler, (None, None, 0)),
            (None, None, None),
        )
        k_tile_cnt = cute.size(gA_mkl, mode=[3])

        thr_mma = tiled_mma.get_slice(mma_tile_coord_v)
        tCgA = thr_mma.partition_A(gA_mkl)
        tCgB = thr_mma.partition_B(gB_nkl)
        tCcC = thr_mma.partition_C(cC_mnl)

        a_cta_layout = cute.make_layout(cute.slice_(cluster_layout_vmnk, (0, 0, None, 0)).shape)
        tAsA, tAgA = cpasync.tma_partition(
            tma_atom_a,
            block_in_cluster_coord_vmnk[2],
            a_cta_layout,
            cute.group_modes(sA, 0, 3),
            cute.group_modes(tCgA, 0, 3),
        )
        b_cta_layout = cute.make_layout(cute.slice_(cluster_layout_vmnk, (0, None, 0, 0)).shape)
        tBsB, tBgB = cpasync.tma_partition(
            tma_atom_b,
            block_in_cluster_coord_vmnk[1],
            b_cta_layout,
            cute.group_modes(sB, 0, 3),
            cute.group_modes(tCgB, 0, 3),
        )

        tCrA = tiled_mma.make_fragment_A(sA)
        tCrB = tiled_mma.make_fragment_B(sB)
        acc_shape = tiled_mma.partition_shape_C(self.mma_tiler[:2])
        tCtAcc_fake = tiled_mma.make_fragment_C(cute.append(acc_shape, self.num_acc_stage))

        pipeline_init_wait(cluster_shape_mn=self.cluster_shape_mn)

        tile_sched = utils.StaticPersistentTileScheduler.create(
            tile_sched_params, cute.arch.block_idx(), cute.arch.grid_dim()
        )
        work_tile = tile_sched.initial_work_tile_info()

        griddepcontrol_wait()

        # TMA load warp.
        if warp_idx == self.tma_warp_id:
            while work_tile.is_valid_tile:
                cur_tile_coord = work_tile.tile_idx
                mma_tile_coord_mnl = (
                    cur_tile_coord[0] // cute.size(tiled_mma.thr_id.shape),
                    cur_tile_coord[1],
                    cur_tile_coord[2],
                )
                tAgA_slice = tAgA[(None, mma_tile_coord_mnl[0], None, mma_tile_coord_mnl[2])]
                tBgB_slice = tBgB[(None, mma_tile_coord_mnl[1], None, mma_tile_coord_mnl[2])]
                ab_producer.reset()
                peek_ab_empty_status = ab_producer.try_acquire()
                for k_tile in cutlass.range(0, k_tile_cnt, 1, unroll=1):
                    handle = ab_producer.acquire_and_advance(peek_ab_empty_status)
                    cute.copy(
                        tma_atom_a,
                        tAgA_slice[(None, handle.count)],
                        tAsA[(None, handle.index)],
                        tma_bar_ptr=handle.barrier,
                        mcast_mask=a_full_mcast_mask,
                    )
                    cute.copy(
                        tma_atom_b,
                        tBgB_slice[(None, handle.count)],
                        tBsB[(None, handle.index)],
                        tma_bar_ptr=handle.barrier,
                        mcast_mask=b_full_mcast_mask,
                    )
                    peek_ab_empty_status = cutlass.Boolean(1)
                    if handle.count + 1 < k_tile_cnt:
                        peek_ab_empty_status = ab_producer.try_acquire()
                tile_sched.advance_to_next_work()
                work_tile = tile_sched.get_current_work()
            ab_producer.tail()

        # MMA warp.
        if warp_idx == self.mma_warp_id:
            tmem.wait_for_alloc()
            tmem_ptr = tmem.retrieve_ptr(self.acc_dtype)
            tCtAcc_base = cute.make_tensor(tmem_ptr, tCtAcc_fake.layout)
            acc_producer_state = pipeline.make_pipeline_state(
                pipeline.PipelineUserType.Producer, self.num_acc_stage
            )
            while work_tile.is_valid_tile:
                tCtAcc = tCtAcc_base[(None, None, None, acc_producer_state.index)]
                ab_consumer.reset()
                peek_ab_full_status = cutlass.Boolean(1)
                if is_leader_cta:
                    peek_ab_full_status = ab_consumer.try_wait()
                if is_leader_cta:
                    acc_pipeline.producer_acquire(acc_producer_state)
                tiled_mma.set(tcgen05.Field.ACCUMULATE, False)
                for k_tile in cutlass.range(0, k_tile_cnt, 1, unroll=1):
                    if is_leader_cta:
                        handle = ab_consumer.wait_and_advance(peek_ab_full_status)
                        num_kblocks = cute.size(tCrA, mode=[2])
                        for kblock_idx in cutlass.range(num_kblocks, unroll_full=True):
                            kblock_crd = (None, None, kblock_idx, handle.index)
                            cute.gemm(tiled_mma, tCtAcc, tCrA[kblock_crd], tCrB[kblock_crd], tCtAcc)
                            tiled_mma.set(tcgen05.Field.ACCUMULATE, True)
                        handle.release()
                        peek_ab_full_status = cutlass.Boolean(1)
                        if handle.count + 1 < k_tile_cnt:
                            peek_ab_full_status = ab_consumer.try_wait()
                if is_leader_cta:
                    acc_pipeline.producer_commit(acc_producer_state)
                acc_producer_state.advance()
                tile_sched.advance_to_next_work()
                work_tile = tile_sched.get_current_work()
            acc_pipeline.producer_tail(acc_producer_state)

        # Epilogue warps: route each row over the tile's experts, then merge the two halves.
        if warp_idx < self.mma_warp_id:
            epi_threads = 32 * len(self.epilogue_warp_id)
            group_threads = epi_threads // self.epilogue_groups
            group = warp_idx // (len(self.epilogue_warp_id) // self.epilogue_groups)
            # This thread's TMEM lane: its row within the CTA's 128-row tile.
            lane_row = tidx % group_threads
            row_slots = _SLOTS * self.top_k
            tmem.allocate(self.num_tmem_alloc_cols)
            s_bias = cute.make_tensor(storage.bias.data_ptr(), cute.make_layout(self.num_experts))
            for e in cutlass.range(tidx, self.num_experts, epi_threads):
                s_bias[e] = bias[e]
            s_picks = cute.make_tensor(
                storage.picks.data_ptr(),
                cute.make_layout(
                    (2 * (self.epilogue_groups - 1), group_threads, row_slots),
                    stride=(group_threads * row_slots, 1, group_threads),
                ),
            )
            cute.arch.barrier(barrier_id=self.epilog_sync_bar_id, number_of_threads=epi_threads)

            tmem.wait_for_alloc()
            tmem_ptr = tmem.retrieve_ptr(self.acc_dtype)
            tCtAcc_base = cute.make_tensor(tmem_ptr, tCtAcc_fake.layout)
            acc_consumer_state = pipeline.make_pipeline_state(
                pipeline.PipelineUserType.Consumer, self.num_acc_stage
            )
            copy_atom_t2r = cute.make_copy_atom(
                tcgen05.Ld32x32bOp(tcgen05.Repetition(_COLS_PER_LOAD)), self.acc_dtype
            )
            tAcc_epi = cute.flat_divide(tCtAcc_base[((None, None), 0, 0, None)], epi_tile)
            tiled_copy_t2r = tcgen05.make_tmem_copy(copy_atom_t2r, tAcc_epi[(None, None, 0, 0, 0)])
            thr_copy_t2r = tiled_copy_t2r.get_slice(lane_row)
            tTR_tAcc_base = thr_copy_t2r.partition_S(tAcc_epi)
            cC_mnl_epi = cute.flat_divide(tCcC[((None, None), 0, 0, None, None, None)], epi_tile)
            tTR_rAcc = cute.make_rmem_tensor(
                thr_copy_t2r.partition_D(cC_mnl_epi)[(None, None, None, 0, 0, 0, 0, 0)].shape,
                self.acc_dtype,
            )

            keys = cute.make_rmem_tensor(cute.make_layout(self.top_k), Int32)
            experts = cute.make_rmem_tensor(cute.make_layout(self.top_k), Int32)
            scores = cute.make_rmem_tensor(cute.make_layout(self.top_k), Float32)
            num_rows = mC_mnl.shape[0]
            loads_per_group = self.cta_tile_shape_mnk[1] // _COLS_PER_LOAD // self.epilogue_groups
            x_picks = cute.make_tensor(
                x_picks_ptr,
                cute.make_layout(
                    (2, group_threads, row_slots),
                    stride=(group_threads * row_slots, 1, group_threads),
                ),
            )
            x_base = Int32(x_picks_ptr.toint())
            x_bar_base = Int32(x_bars.toint())
            # The same rows of the other half: cluster rank v + 2 n.
            partner = cta_rank_in_cluster ^ Int32(2)

            while work_tile.is_valid_tile:
                cur_tile_coord = work_tile.tile_idx
                tile_sched.advance_to_next_work()
                work_tile = tile_sched.get_current_work()
                parity = tile_sched.num_tiles_executed % 2

                tTR_tAcc = tTR_tAcc_base[(None, None, None, None, None, acc_consumer_state.index)]
                acc_pipeline.consumer_wait(acc_consumer_state)
                tTR_tAcc = cute.group_modes(tTR_tAcc, 3, cute.rank(tTR_tAcc))
                half = Int32(cur_tile_coord[1])
                row = Int32(cur_tile_coord[0]) * group_threads + lane_row

                for p in cutlass.range_constexpr(self.top_k):
                    keys[p] = Int32(-(2**31))
                    experts[p] = Int32(0)
                    scores[p] = Float32(0.0)
                for load in cutlass.range(loads_per_group):
                    subtile = group * loads_per_group + load
                    cute.copy(tiled_copy_t2r, tTR_tAcc[(None, None, None, subtile)], tTR_rAcc)
                    expert0 = half * self.cta_tile_shape_mnk[1] + subtile * _COLS_PER_LOAD
                    for j in cutlass.range_constexpr(_COLS_PER_LOAD):
                        logit = tTR_rAcc[j]
                        softplus = cute.math.log1p(cute.math.exp(logit))
                        if logit > Float32(20.0):
                            softplus = logit
                        score = cute.math.sqrt(
                            softplus, rounding=cute.math.RoundingMode.NEAREST_EVEN
                        )
                        key = _ordered(_add_rn(score, s_bias[expert0 + j]))
                        self._insert(keys, experts, scores, key, expert0 + j, score, False)
                # The TMEM loads must complete before the MMA may overwrite this accumulator stage.
                cute.arch.fence_view_async_tmem_load()
                with cute.arch.elect_one():
                    acc_pipeline.consumer_release(acc_consumer_state)
                acc_consumer_state.advance()

                if group > 0:
                    slot = parity * (self.epilogue_groups - 1) + group - 1
                    for p in cutlass.range_constexpr(self.top_k):
                        s_picks[slot, lane_row, p] = keys[p]
                        s_picks[slot, lane_row, self.top_k + p] = experts[p]
                        s_picks[slot, lane_row, 2 * self.top_k + p] = _bits(scores[p])
                cute.arch.barrier(barrier_id=self.epilog_sync_bar_id, number_of_threads=epi_threads)
                if group == 0:
                    # Later groups hold later experts: their picks go after equal keys, group by group.
                    for g in cutlass.range_constexpr(self.epilogue_groups - 1):
                        slot = parity * (self.epilogue_groups - 1) + g
                        for p in cutlass.range_constexpr(self.top_k):
                            self._insert(
                                keys,
                                experts,
                                scores,
                                s_picks[slot, lane_row, p],
                                s_picks[slot, lane_row, self.top_k + p],
                                _from_bits(s_picks[slot, lane_row, 2 * self.top_k + p]),
                                False,
                            )

                    # Half 1 sends its picks into half 0, which merges them and routes the rows.
                    uses = (Int32(tile_sched.num_tiles_executed) - 1) // 2
                    full = x_bar_base + parity * 8
                    empty = x_bar_base + 16 + parity * 8
                    x_slot = x_base + (parity * group_threads * row_slots + lane_row) * 4
                    if half == Int32(1):
                        if uses > Int32(0):
                            _wait_cluster(empty, (uses - 1) & 1)
                        for p in cutlass.range_constexpr(self.top_k):
                            _st_async_cluster(
                                x_slot + p * group_threads * 4, partner, keys[p], full
                            )
                            _st_async_cluster(
                                x_slot + (self.top_k + p) * group_threads * 4,
                                partner,
                                experts[p],
                                full,
                            )
                            _st_async_cluster(
                                x_slot + (2 * self.top_k + p) * group_threads * 4,
                                partner,
                                _bits(scores[p]),
                                full,
                            )
                    else:
                        _wait_cluster(full, uses & 1)
                        # The other half's experts follow this half's: after equal keys, in order.
                        for p in cutlass.range_constexpr(self.top_k):
                            self._insert(
                                keys,
                                experts,
                                scores,
                                x_picks[parity, lane_row, p],
                                x_picks[parity, lane_row, self.top_k + p],
                                _from_bits(x_picks[parity, lane_row, 2 * self.top_k + p]),
                                False,
                            )
                        # Every thread has read the slot: re-arm it for its next use, then hand it back.
                        cute.arch.barrier(
                            barrier_id=self.group_bar_id, number_of_threads=group_threads
                        )
                        if tidx == 0:
                            _arm_tx(full, Int32(4 * group_threads * row_slots))
                            _arrive_cluster(empty, partner)
                        if row < num_rows:
                            # gate_forward's butterfly sum of lanes 0 .. top_k - 1, the others zero.
                            total = _add_rn(
                                _add_rn(_add_rn(scores[0], scores[4]), scores[2]),
                                _add_rn(_add_rn(scores[1], scores[5]), scores[3]),
                            )
                            denom = _add_rn(total, Float32(1e-20))
                            for p in cutlass.range_constexpr(self.top_k):
                                weight = cute.math.div(
                                    scores[p],
                                    denom,
                                    rounding=cute.math.RoundingMode.NEAREST_EVEN,
                                )
                                ids[row, p] = experts[p]
                                weights[row, p] = _mul_rn(weight, routed_scaling_factor)

            # Half 1 exits only after half 0 released every slot it filled.
            if group == 0:
                if block_in_cluster_coord_vmnk[2] == 1:
                    done = Int32(tile_sched.num_tiles_executed)
                    if done >= Int32(1):
                        _wait_cluster(x_bar_base + 24, ((done + 1) // 2 - 1) & 1)
                    if done >= Int32(2):
                        _wait_cluster(x_bar_base + 16, (done // 2 - 1) & 1)
            tmem.relinquish_alloc_permit()
            tmem.free(tmem_ptr)

        griddepcontrol_launch_dependents()


Sm107RouterGemmTopKKernel.kernel.set_name_prefix(
    Sm107RouterGemmTopKKernel.__name__, remove_cutlass_symbol=True, keep_mangled_name=False
)


_TOP_K = 6
# The router GEMM's K and expert count this kernel serves.
_HIDDEN_SIZES = (5120,)
_NUM_EXPERTS = (384,)
# A/B pipeline stages: nine keep the TMA producer ahead of the persistent MMA; _setup_attributes bounds the count.
_AB_STAGES = 9


def serves(hidden: int, num_experts: int, top_k: int) -> bool:
    """Whether the kernel serves a router of these shapes (the inputs' layout is ``applies``'s)."""
    return top_k == _TOP_K and hidden in _HIDDEN_SIZES and num_experts in _NUM_EXPERTS


def applies(x: torch.Tensor, weight: torch.Tensor, top_k: int) -> bool:
    """Whether ``router_gemm_topk`` serves ``x @ weight.T`` routed to ``top_k`` experts."""
    num_tokens, hidden = x.shape
    return (
        top_k == _TOP_K
        and num_tokens > 0
        and hidden in _HIDDEN_SIZES
        and weight.shape == (weight.shape[0], hidden)
        and weight.shape[0] in _NUM_EXPERTS
        and x.dtype == torch.bfloat16
        and weight.dtype == torch.bfloat16
        and x.is_contiguous()
        and weight.is_contiguous()
        and x.data_ptr() % 16 == 0
        and weight.data_ptr() % 16 == 0
    )


@functools.cache
def _max_active_clusters(cluster_size: int) -> int:
    return utils.HardwareInfo().get_max_active_clusters(cluster_size)


@functools.cache
def _compile(num_experts: int, hidden: int):
    tokens = cute.sym_int()

    def rows(dtype, width, **kwargs):
        return cute.runtime.make_fake_compact_tensor(
            dtype, (tokens, width), stride_order=(1, 0), **kwargs
        )

    return cute.compile(
        Sm107RouterGemmTopKKernel(num_experts, _TOP_K, _AB_STAGES),
        rows(cutlass.BFloat16, hidden, assumed_align=16),
        cute.runtime.make_fake_compact_tensor(
            cutlass.BFloat16, (num_experts, hidden), stride_order=(1, 0), assumed_align=16
        ),
        cute.runtime.make_fake_compact_tensor(Float32, (num_experts,), stride_order=(0,)),
        rows(Int32, _TOP_K),
        rows(Float32, _TOP_K),
        Float32(1.0),
        _max_active_clusters(4),
        cute.runtime.make_fake_stream(use_tvm_ffi_env_stream=True),
        options="--opt-level 2 --enable-tvm-ffi",
    )


def router_gemm_topk(
    x: torch.Tensor,
    weight: torch.Tensor,
    selection_bias: torch.Tensor,
    top_k: int,
    routed_scaling_factor: float,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """``routing.apply(x @ weight.T)`` for DeepSeek-V4 sqrt-softplus routing in one launch (int32 ids, FP32 weights),
    bitwise gate_forward of the GEMM's FP32 logits."""
    if not applies(x, weight, top_k):
        raise ValueError(
            f"router_gemm_topk does not serve x {tuple(x.shape)} @ weight {tuple(weight.shape)}"
        )
    num_tokens = x.shape[0]
    ids = torch.empty((num_tokens, top_k), dtype=torch.int32, device=x.device)
    weights = torch.empty((num_tokens, top_k), dtype=torch.float32, device=x.device)
    _compile(weight.shape[0], x.shape[1])(
        x,
        weight,
        selection_bias.to(torch.float32).contiguous(),
        ids,
        weights,
        routed_scaling_factor,
    )
    return ids, weights
