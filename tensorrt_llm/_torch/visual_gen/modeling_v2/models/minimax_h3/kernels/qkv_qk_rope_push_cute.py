# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""MiniMax-H3 SM100 fused QKV GEMM + QK-RMSNorm + partial RoPE that stores into the head owners.

PUSH variant of ``qkv_qk_rope_cute.py`` for sync Ulysses with the peer-write exchange
(``tensorrt_llm/_torch/visual_gen/parallel/ulysses_peer_write.py``). The GEMM, the per-head
RMSNorm, the RoPE and every rounding point are those of ``FusedQKVNormRope``: the kernel class
below is that class with another store path, so the values are bit-identical. Only the store
addresses change. Instead of three local ``[S, 7168]`` outputs, every ``(128, 32)`` BF16 subtile
goes straight into the receive planes of the rank that owns its head, at this rank's rows, with
one TMA store. Ulysses then needs no separate Q/K/V transport launch.

The class is a copy and not a mode of ``FusedQKVNormRope`` so that the local kernel, which
every layer without the exchange runs, keeps its three-tensor store path and its generated
code. A change to the shared part belongs in both files.

Destinations (``dsts``), built by ``UlyssesPeerWrite.push_qkv`` as views of every rank's
symmetric slot that start at this rank's first row: one tensor per rank, ``[R, W, 3]``, with
strides ``(W, 1, S * W)`` elements. ``R`` = this rank's rows, ``S`` = the group's rows,
``hpr = 56 / ranks`` heads per rank, ``W = hpr * 128``. The kind (Q, K, V) is the third
coordinate, so the tensors address the rows-first planes ``[3, 1, S, hpr, 128]``.

Dimension 0 of every destination is exactly ``R``, so the TMA unit clips the partial last
128-row block per destination and nothing is stored past this rank's rows. With eight ranks a
rank owns seven heads while an N tile holds two, so four tiles of each kind hold heads of two
owners: the owner is computed per store from the head, never per tile.

The custom operator ``trtllm::minimax_h3_v2_qkv_qk_rope_push`` runs the kernel, then the
exchange's barrier, and returns this rank's planes as a borrowed view (valid until the rank's
next output exchange). It declares no mutated argument, as the peer-write operators do.

Tensor contracts:
    - ``x``: ``[R, 5376]`` BF16 contiguous CUDA
    - ``weight``: ``[21504, 5376]`` BF16 contiguous CUDA stacked ``[Q; K; V]``
    - ``weight_q``, ``weight_k``: ``[128]`` BF16 contiguous CUDA (``eps = 1e-5``)
    - ``cos``, ``sin``: ``[R, 96]`` FP32 contiguous CUDA
    - Returns BF16 ``[3, 1, S, hpr, 128]``.
"""

from collections.abc import Callable

import torch

from tensorrt_llm._torch.visual_gen.parallel.ulysses_peer_write import UlyssesPeerWrite
from tensorrt_llm.logger import logger

from .qkv_qk_rope_cute import (
    _CUTE_DSL_AVAILABLE,
    AB_STAGES,
    C_STAGES,
    CLUSTER_M,
    DEBUG,
    EPS,
    GROUP_M,
    HALF_ROT,
    HEAD_DIM,
    K_DIM,
    N_QKV,
    N_TILES_PER_REGION,
    NUM_HEADS,
    NUM_N_TILES,
    ROT,
    TILE_M,
    TILE_N,
    _ensure_aligned_contiguous,
    qkv_qk_rope_cute_available,
)

# Group sizes the kernel was compiled and checked for. 56 heads divide by each.
PUSH_GROUP_SIZES = (2, 4, 8)
# Columns of one epilogue subtile, and subtiles per head.
_SUBTILE = 32
_QUARTERS = HEAD_DIM // _SUBTILE


def push_store_target(heads_per_rank: int, kind, head, quarter):
    """Where one ``(128, 32)`` subtile goes: ``(destination index, tile coordinates)``.

    ``kind`` is 0, 1 or 2 for Q, K or V, ``head`` the global head and ``quarter`` the 32-column
    quarter of the head. The coordinates follow the 128-row block in the destination's tiling by
    ``(128, 32)``. Plain integer arithmetic: the kernel traces it with device values and the
    host tests run it with Python integers.
    """
    owner = head // heads_per_rank
    local_head = head - owner * heads_per_rank
    return owner, (local_head * _QUARTERS + quarter, kind)


cutlass = None
cute = None
_COMPILE_ERRORS: tuple[type[BaseException], ...] = (OSError,)
if _CUTE_DSL_AVAILABLE:
    import cutlass
    import cutlass.cute as cute
    import cutlass.pipeline as pipeline
    import cutlass.utils as utils
    import cutlass.utils.blackwell_helpers as sm100_utils
    from cutlass.base_dsl.common import DSLBaseError
    from cutlass.cute.nvgpu import cpasync, tcgen05
    from cutlass.cute.runtime import make_fake_compact_tensor, make_fake_stream, make_fake_tensor
    from cutlass.pipeline import pipeline_init_arrive, pipeline_init_wait
    from cutlass.utils.gemm.sm100 import transform_partitioned_tensor_layout

    _COMPILE_ERRORS = (DSLBaseError, OSError)

    from .qkv_qk_rope_cute import (
        _PARTNER_TILES,
        BF16,
        EVICT_FIRST,
        EVICT_LAST,
        F32,
        _add_rn,
        _clc_next,
        _fma_rn,
        _mul_rn,
        _round_bf16,
        _rsqrt_ftz,
        _store_sub,
        _tile_coord,
    )

    @cute.jit
    def _stage_and_push(
        epi_barrier,
        is_store_warp,
        kind,
        slot: cutlass.Constexpr,
        m_blk,
        head,
        quarter,
        policy: cutlass.Constexpr,
        hpr: cutlass.Constexpr,
        num_stores: cutlass.Constexpr,
        atoms,
        s_parts,
        g_parts,
    ):
        # Same staging protocol as ``_stage_and_store`` of the local kernel: every epilogue
        # warp has written one (128, 32) subtile into staging slot `slot`; the store thread
        # waits until at most C_STAGES - 2 older stores still read SMEM, so the slot written
        # next is free after the barrier. The one difference is the destination: the tensor of
        # the rank that owns `head`, selected per store because a tile's two heads can have
        # different owners.
        cute.arch.fence_proxy("async.shared", space="cta")
        if is_store_warp:
            cute.arch.cp_async_bulk_wait_group(C_STAGES - 2, read=True)
        epi_barrier.arrive_and_wait()
        if is_store_warp:
            target = push_store_target(hpr, kind, head, quarter)
            for i in cutlass.range_constexpr(num_stores):
                if target[0] == i:
                    cute.copy(
                        atoms[i],
                        s_parts[i][(None, slot)],
                        g_parts[i][(None, m_blk, *target[1])],
                        cache_policy=cutlass.Int64(policy),
                    )
            cute.arch.cp_async_bulk_commit_group()

    class FusedQKVNormRopePush:
        """``FusedQKVNormRope`` whose epilogue stores each subtile into its head owner's tensor.

        Everything up to the staged BF16 subtile is the local kernel's code, unchanged.
        """

        def __init__(
            self,
            num_ab_stage=AB_STAGES,
            group_m=16,
            cluster_m=2,
            num_dest=2,
            exact=False,
        ):
            self.exact = exact
            self.num_dest = num_dest
            self.hpr = NUM_HEADS // num_dest
            self.num_stores = num_dest
            self.acc_dtype = F32
            self.cluster_shape_mn = (cluster_m, 1)
            self.cluster_m = cluster_m
            # x strip is re-read by every N tile of the group: keep it; weight/outputs stream through
            self.a_policy = EVICT_LAST
            self.b_policy = EVICT_FIRST
            self.c_policy = EVICT_FIRST
            self.cluster_tile_m = 128 * cluster_m
            self.mma_tiler = (TILE_M, TILE_N, 64)
            self.num_ab_stage = num_ab_stage
            self.num_c_stage = C_STAGES
            self.num_acc_stage = 2
            self.group_m = group_m
            self.epi_tile = (128, 32)
            self.epilogue_warp_id = (0, 1, 2, 3)
            self.mma_warp_id = 4
            self.tma_warp_id = 5
            self.sched_warp_id = 6
            self.threads_per_cta = 32 * 7
            self.epilog_sync_bar_id = 1
            self.tmem_alloc_sync_bar_id = 2
            self.num_tmem_alloc_cols = 512

        @cute.jit
        def __call__(
            self,
            x: cute.Tensor,
            weight: cute.Tensor,
            wq: cute.Tensor,
            wk: cute.Tensor,
            cos: cute.Tensor,
            sin: cute.Tensor,
            dsts: list,
            stream,
        ):
            a_major = utils.LayoutEnum.from_tensor(x).mma_major_mode()
            b_major = utils.LayoutEnum.from_tensor(weight).mma_major_mode()
            tiled_mma = sm100_utils.make_trivial_tiled_mma(
                BF16,
                BF16,
                a_major,
                b_major,
                self.acc_dtype,
                tcgen05.CtaGroup.TWO,
                self.mma_tiler[:2],
            )
            cluster_layout_vmnk = cute.tiled_divide(
                cute.make_layout((*self.cluster_shape_mn, 1)), (tiled_mma.thr_id.shape,)
            )

            a_smem_layout_staged = sm100_utils.make_smem_layout_a(
                tiled_mma, self.mma_tiler, BF16, self.num_ab_stage
            )
            b_smem_layout_staged = sm100_utils.make_smem_layout_b(
                tiled_mma, self.mma_tiler, BF16, self.num_ab_stage
            )
            c_smem_layout_staged = sm100_utils.make_smem_layout_epi(
                BF16, utils.LayoutEnum.ROW_MAJOR, self.epi_tile, self.num_c_stage
            )

            a_op = sm100_utils.cluster_shape_to_tma_atom_A(self.cluster_shape_mn, tiled_mma.thr_id)
            a_smem_layout = cute.slice_(a_smem_layout_staged, (None, None, None, 0))
            tma_atom_a, tma_tensor_a = cute.nvgpu.make_tiled_tma_atom_A(
                a_op, x, a_smem_layout, self.mma_tiler, tiled_mma, cluster_layout_vmnk.shape
            )
            b_op = sm100_utils.cluster_shape_to_tma_atom_B(self.cluster_shape_mn, tiled_mma.thr_id)
            b_smem_layout = cute.slice_(b_smem_layout_staged, (None, None, None, 0))
            tma_atom_b, tma_tensor_b = cute.nvgpu.make_tiled_tma_atom_B(
                b_op, weight, b_smem_layout, self.mma_tiler, tiled_mma, cluster_layout_vmnk.shape
            )
            a_copy_size = cute.size_in_bytes(BF16, a_smem_layout)
            b_copy_size = cute.size_in_bytes(BF16, b_smem_layout)
            self.num_tma_load_bytes = (a_copy_size + b_copy_size) * 2

            epi_smem_layout = cute.select(c_smem_layout_staged, mode=[0, 1])
            # One store descriptor per destination tensor. Its dimension 0 is this rank's row
            # count, so the TMA unit clips the partial last 128-row block per destination.
            atoms = []
            tma_dsts = []
            for i in cutlass.range_constexpr(self.num_stores):
                atom_i, tma_i = cpasync.make_tiled_tma_atom(
                    cpasync.CopyBulkTensorTileS2GOp(), dsts[i], epi_smem_layout, self.epi_tile
                )
                atoms.append(atom_i)
                tma_dsts.append(tma_i)

            seq_len = x.shape[0]
            num_m_clusters = (seq_len + self.cluster_tile_m - 1) // self.cluster_tile_m
            total_tiles = num_m_clusters * NUM_N_TILES

            self.qkv_qk_rope_push_kernel(
                tiled_mma,
                tma_atom_a,
                tma_tensor_a,
                tma_atom_b,
                tma_tensor_b,
                atoms,
                tma_dsts,
                wq,
                wk,
                cos,
                sin,
                cluster_layout_vmnk,
                a_smem_layout_staged,
                b_smem_layout_staged,
                c_smem_layout_staged,
                seq_len,
            ).launch(
                grid=(self.cluster_m * total_tiles, 1, 1),
                block=[self.threads_per_cta, 1, 1],
                cluster=(*self.cluster_shape_mn, 1),
                stream=stream,
            )

        @cute.kernel
        def qkv_qk_rope_push_kernel(
            self,
            tiled_mma: cute.TiledMma,
            tma_atom_a: cute.CopyAtom,
            mA: cute.Tensor,
            tma_atom_b: cute.CopyAtom,
            mB: cute.Tensor,
            atoms: list,
            mDs: list,
            mWq: cute.Tensor,
            mWk: cute.Tensor,
            mCos: cute.Tensor,
            mSin: cute.Tensor,
            cluster_layout_vmnk: cute.Layout,
            a_smem_layout_staged: cute.ComposedLayout,
            b_smem_layout_staged: cute.ComposedLayout,
            c_smem_layout_staged: cute.ComposedLayout,
            seq_len: cutlass.Int32,
        ):
            warp_idx = cute.arch.warp_idx()
            warp_idx = cute.arch.make_warp_uniform(warp_idx)

            if warp_idx == self.tma_warp_id:
                cpasync.prefetch_descriptor(tma_atom_a)
                cpasync.prefetch_descriptor(tma_atom_b)
                for i in cutlass.range_constexpr(self.num_stores):
                    cpasync.prefetch_descriptor(atoms[i])

            bidx, bidy, bidz = cute.arch.block_idx()
            mma_tile_coord_v = bidx % 2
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
                clc_mbar_ptr: cute.struct.MemRange[cutlass.Int64, 2]
                clc_response: cute.struct.Align[cute.struct.MemRange[cutlass.Int32, 4], 16]

            smem = utils.SmemAllocator()
            storage = smem.allocate(SharedStorage)

            ab_producer, ab_consumer = pipeline.PipelineTmaUmma.create(
                barrier_storage=storage.ab_full_mbar_ptr.data_ptr(),
                num_stages=self.num_ab_stage,
                producer_group=pipeline.CooperativeGroup(pipeline.Agent.Thread),
                consumer_group=pipeline.CooperativeGroup(pipeline.Agent.Warp),
                tx_count=self.num_tma_load_bytes,
                cta_layout_vmnk=cluster_layout_vmnk,
                enable_multicast_signaling=True,
                defer_sync=True,
            ).make_participants()

            acc_pipeline = pipeline.PipelineUmmaAsync.create(
                barrier_storage=storage.acc_full_mbar_ptr.data_ptr(),
                num_stages=self.num_acc_stage,
                producer_group=pipeline.CooperativeGroup(pipeline.Agent.Thread),
                consumer_group=pipeline.CooperativeGroup(
                    pipeline.Agent.Thread, len(self.epilogue_warp_id) * 2
                ),
                cta_layout_vmnk=cluster_layout_vmnk,
                defer_sync=True,
            )

            # CLC tile-fetch pipeline: the sched warp of CTA 0 produces, every role warp of
            # both CTAs (and the sched warp itself) consumes the 16 B response.
            clc_pipeline = pipeline.PipelineClcFetchAsync.create(
                barrier_storage=storage.clc_mbar_ptr.data_ptr(),
                num_stages=1,
                producer_group=pipeline.CooperativeGroup(pipeline.Agent.Thread),
                consumer_group=pipeline.CooperativeGroup(
                    pipeline.Agent.Thread,
                    32 * (1 + self.cluster_m * (2 + len(self.epilogue_warp_id))),
                ),
                tx_count=16,
                cta_layout_vmnk=cluster_layout_vmnk,
                defer_sync=True,
            )
            clc_response_ptr = storage.clc_response.data_ptr()

            tmem_alloc_barrier = pipeline.NamedBarrier(
                barrier_id=self.tmem_alloc_sync_bar_id,
                num_threads=self.threads_per_cta,
            )
            tmem = utils.TmemAllocator(
                storage.tmem_holding_buf.ptr,
                barrier_for_retrieve=tmem_alloc_barrier,
                allocator_warp_id=self.epilogue_warp_id[0],
                is_two_cta=True,
                two_cta_tmem_dealloc_mbar_ptr=storage.tmem_dealloc_mbar.ptr,
            )

            pipeline_init_arrive(cluster_shape_mn=self.cluster_shape_mn, is_relaxed=True)

            sA = smem.allocate_tensor(
                element_type=BF16,
                layout=a_smem_layout_staged.outer,
                byte_alignment=128,
                swizzle=a_smem_layout_staged.inner,
            )
            sB = smem.allocate_tensor(
                element_type=BF16,
                layout=b_smem_layout_staged.outer,
                byte_alignment=128,
                swizzle=b_smem_layout_staged.inner,
            )
            sC = smem.allocate_tensor(
                element_type=BF16,
                layout=c_smem_layout_staged.outer,
                byte_alignment=128,
                swizzle=c_smem_layout_staged.inner,
            )
            sW = smem.allocate_tensor(
                element_type=F32, layout=cute.make_layout(2 * HEAD_DIM), byte_alignment=16
            )

            a_full_mcast_mask = cpasync.create_tma_multicast_mask(
                cluster_layout_vmnk, block_in_cluster_coord_vmnk, mcast_mode=2
            )
            b_full_mcast_mask = cpasync.create_tma_multicast_mask(
                cluster_layout_vmnk, block_in_cluster_coord_vmnk, mcast_mode=1
            )

            # (bM, bK, RestM, RestK)
            gA = cute.local_tile(mA, cute.slice_(self.mma_tiler, (None, 0, None)), (None, None))
            # (bN, bK, RestN, RestK)
            gB = cute.local_tile(mB, cute.slice_(self.mma_tiler, (0, None, None)), (None, None))
            k_tile_cnt = cute.size(gA, mode=[3])

            thr_mma = tiled_mma.get_slice(mma_tile_coord_v)
            tCgA = thr_mma.partition_A(gA)
            tCgB = thr_mma.partition_B(gB)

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

            # Per-head norm weights staged once in SMEM as fp32: [wq | wk]
            if warp_idx < self.mma_warp_id:
                sW[tidx] = mWq[tidx].to(F32)  # pyrefly: ignore [missing-attribute]
                sW[tidx + HEAD_DIM] = mWk[tidx].to(F32)  # pyrefly: ignore [missing-attribute]

            # TMEM allocation by warp 0; every thread of the CTA syncs at this same barrier
            # (also publishes sW).
            tmem.allocate(self.num_tmem_alloc_cols)
            tmem.wait_for_alloc()
            tmem_ptr = tmem.retrieve_ptr(self.acc_dtype)
            tCtAcc_base = cute.make_tensor(tmem_ptr, tCtAcc_fake.layout)

            num_m_clusters = (seq_len + self.cluster_tile_m - 1) // self.cluster_tile_m
            # 256-row MMA tile index of this CTA pair inside its cluster tile
            pair_in_cluster = block_in_cluster_coord_vmnk[1]
            clc_consumer_state = pipeline.make_pipeline_state(pipeline.PipelineUserType.Consumer, 1)

            #
            # TMA producer warp
            #
            if warp_idx == self.tma_warp_id:
                tile = bidx // self.cluster_m
                tile_valid = cutlass.Boolean(True)
                while tile_valid:
                    m_c, n_t = _tile_coord(tile, num_m_clusters, self.group_m)
                    tAgA_slice = tAgA[(None, m_c * (self.cluster_m // 2) + pair_in_cluster, None)]
                    tBgB_slice = tBgB[(None, n_t, None)]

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
                            cache_policy=cutlass.Int64(self.a_policy),
                        )
                        cute.copy(
                            tma_atom_b,
                            tBgB_slice[(None, handle.count)],
                            tBsB[(None, handle.index)],
                            tma_bar_ptr=handle.barrier,
                            mcast_mask=b_full_mcast_mask,
                            cache_policy=cutlass.Int64(self.b_policy),
                        )
                        peek_ab_empty_status = cutlass.Boolean(1)
                        if handle.count + 1 < k_tile_cnt:
                            peek_ab_empty_status = ab_producer.try_acquire()
                    clc_pipeline.consumer_wait(clc_consumer_state)
                    tile, tile_valid = _clc_next(clc_response_ptr, self.cluster_m)
                    clc_pipeline.consumer_release(clc_consumer_state)
                    clc_consumer_state.advance()
                ab_producer.tail()

            #
            # Scheduler warp: steal the next pending cluster's tile with CLC try_cancel
            #
            if warp_idx == self.sched_warp_id and cta_rank_in_cluster == 0:
                clc_producer_state = pipeline.make_pipeline_state(
                    pipeline.PipelineUserType.ProducerConsumer, 1
                )
                tile_valid = cutlass.Boolean(True)
                while tile_valid:
                    clc_pipeline.producer_acquire(clc_producer_state)
                    mbar = clc_pipeline.producer_get_barrier(clc_producer_state)
                    with cute.arch.elect_one():
                        cute.arch.issue_clc_query(mbar, clc_response_ptr)
                    clc_producer_state.advance()
                    clc_pipeline.consumer_wait(clc_consumer_state)
                    tile, tile_valid = _clc_next(clc_response_ptr, self.cluster_m)
                    clc_pipeline.consumer_release(clc_consumer_state)
                    clc_consumer_state.advance()
                clc_pipeline.producer_tail(clc_producer_state)

            #
            # MMA warp
            #
            if warp_idx == self.mma_warp_id:
                acc_producer_state = pipeline.make_pipeline_state(
                    pipeline.PipelineUserType.Producer, self.num_acc_stage
                )
                tile = bidx // self.cluster_m
                tile_valid = cutlass.Boolean(True)
                while tile_valid:
                    tCtAcc = tCtAcc_base[(None, None, None, acc_producer_state.index)]
                    ab_consumer.reset()
                    peek_ab_full_status = cutlass.Boolean(1)
                    if is_leader_cta:
                        peek_ab_full_status = ab_consumer.try_wait()
                    if is_leader_cta:
                        acc_pipeline.producer_acquire(acc_producer_state)
                    for k_tile in cutlass.range(0, k_tile_cnt, 1, unroll=1):
                        if is_leader_cta:
                            handle = ab_consumer.wait_and_advance(peek_ab_full_status)
                            tiled_mma.set(tcgen05.Field.ACCUMULATE, k_tile != 0)
                            tile_crd = (None, None, None, handle.index)
                            cute.gemm(tiled_mma, tCtAcc, tCrA[tile_crd], tCrB[tile_crd], tCtAcc)
                            handle.release()
                            peek_ab_full_status = cutlass.Boolean(1)
                            if handle.count + 1 < k_tile_cnt:
                                peek_ab_full_status = ab_consumer.try_wait()
                    if is_leader_cta:
                        acc_pipeline.producer_commit(acc_producer_state)
                    acc_producer_state.advance()
                    clc_pipeline.consumer_wait(clc_consumer_state)
                    tile, tile_valid = _clc_next(clc_response_ptr, self.cluster_m)
                    clc_pipeline.consumer_release(clc_consumer_state)
                    clc_consumer_state.advance()
                acc_pipeline.producer_tail(acc_producer_state)

            #
            # Epilogue warps: TMEM -> RMEM -> (RMSNorm + RoPE) -> SMEM -> TMA store
            #
            if warp_idx < self.mma_warp_id:
                # ((128,1),(256,1),STAGE)
                tAcc = transform_partitioned_tensor_layout(tCtAcc_base)
                # (128, 32, 1, 8, STAGE) and (128, 16, 1, 16, STAGE)
                tAcc_epi = cute.flat_divide(tAcc, self.epi_tile)
                tAcc_e16 = cute.flat_divide(tAcc, (128, 16))

                copy_atom_t2r = cute.make_copy_atom(
                    tcgen05.copy.Ld32x32bOp(tcgen05.copy.Repetition.x32), self.acc_dtype
                )
                tiled_copy_t2r = tcgen05.make_tmem_copy(
                    copy_atom_t2r, tAcc_epi[(None, None, 0, 0, 0)]
                )
                thr_copy_t2r = tiled_copy_t2r.get_slice(tidx)
                # (T2R, T2R_M, T2R_N, EPI_M, EPI_N, STAGE)
                tTR_tAcc = thr_copy_t2r.partition_S(tAcc_epi)
                tTR_cEpi = thr_copy_t2r.partition_D(cute.make_identity_tensor(self.epi_tile))

                copy_atom_t2r16 = cute.make_copy_atom(
                    tcgen05.copy.Ld32x32bOp(tcgen05.copy.Repetition.x16), self.acc_dtype
                )
                tiled_copy_t2r16 = tcgen05.make_tmem_copy(
                    copy_atom_t2r16, tAcc_e16[(None, None, 0, 0, 0)]
                )
                thr_copy_t2r16 = tiled_copy_t2r16.get_slice(tidx)
                tTR16_tAcc = thr_copy_t2r16.partition_S(tAcc_e16)
                tTR16_c = thr_copy_t2r16.partition_D(cute.make_identity_tensor((128, 16)))
                if cutlass.const_expr(DEBUG):
                    print("tAcc_epi", tAcc_epi.layout)
                    print("tTR_tAcc", tTR_tAcc.layout)
                    print("tTR_cEpi", tTR_cEpi)
                    print("tTR16_tAcc", tTR16_tAcc.layout)
                    print("tTR16_c", tTR16_c)
                    print("sC", sC.layout)

                rOwn = cute.make_rmem_tensor(tTR_cEpi.shape, F32)
                rPlo = cute.make_rmem_tensor(tTR16_c.shape, F32)
                rPhi = cute.make_rmem_tensor(tTR16_c.shape, F32)
                rCos = cute.make_rmem_tensor((32,), F32)
                rSin = cute.make_rmem_tensor((32,), F32)

                copy_atom_r2s = sm100_utils.get_smem_store_op(
                    utils.LayoutEnum.ROW_MAJOR, BF16, self.acc_dtype, tiled_copy_t2r
                )
                tiled_copy_r2s = cute.make_tiled_copy_D(copy_atom_r2s, tiled_copy_t2r)
                thr_copy_r2s = tiled_copy_r2s.get_slice(tidx)
                tRS_sC = thr_copy_r2s.partition_D(sC)
                tTR_rC = cute.make_rmem_tensor(tTR_cEpi.shape, BF16)
                tRS_rC = tiled_copy_r2s.retile(tTR_rC)

                # TMA store partitions per destination: ((ATOM_V, REST_V), RestM, RestN, Kind)
                s_parts = []
                g_parts = []
                for i in cutlass.range_constexpr(self.num_stores):
                    gD = cute.local_tile(mDs[i], self.epi_tile, (None, None, None))
                    s_i, g_i = cpasync.tma_partition(
                        atoms[i],
                        0,
                        cute.make_layout(1),
                        cute.group_modes(sC, 0, 2),
                        cute.group_modes(gD, 0, 2),
                    )
                    s_parts.append(s_i)
                    g_parts.append(g_i)

                epi_barrier = pipeline.NamedBarrier(
                    barrier_id=self.epilog_sync_bar_id, num_threads=32 * len(self.epilogue_warp_id)
                )
                acc_consumer_state = pipeline.make_pipeline_state(
                    pipeline.PipelineUserType.Consumer, self.num_acc_stage
                )
                is_store_warp = warp_idx == self.epilogue_warp_id[0]

                tile = bidx // self.cluster_m
                tile_valid = cutlass.Boolean(True)
                while tile_valid:
                    m_c, n_t = _tile_coord(tile, num_m_clusters, self.group_m)
                    region = n_t // N_TILES_PER_REGION
                    nl = n_t - region * N_TILES_PER_REGION
                    cta_m_blk = (
                        m_c * (self.cluster_m // 2) + pair_in_cluster
                    ) * 2 + mma_tile_coord_v
                    row_ld = cutlass.min(cta_m_blk * 128 + tidx, seq_len - 1)
                    acc_stage = acc_consumer_state.index

                    acc_pipeline.consumer_wait(acc_consumer_state)
                    if region != 2:
                        wbase = region * HEAD_DIM
                        cos_v = cute.logical_divide(mCos[(row_ld, None)], cute.make_layout(32))
                        sin_v = cute.logical_divide(mSin[(row_ld, None)], cute.make_layout(32))

                        # pass 1: per-head 1/rms of the bf16-rounded projection
                        if cutlass.const_expr(self.exact):
                            # the SM 107 Triton reduction tree, operation for operation
                            rstd = []
                            for h in cutlass.range_constexpr(2):
                                ch = []
                                for c in cutlass.range_constexpr(4):
                                    cute.copy(
                                        tiled_copy_t2r,
                                        tTR_tAcc[(None, None, None, 0, h * 4 + c, acc_stage)],
                                        rOwn,
                                    )
                                    _round_bf16(rOwn)
                                    h_pair = []
                                    for hc in cutlass.range_constexpr(4):
                                        b0 = hc * 8
                                        q0 = _mul_rn(rOwn[b0 + 0], rOwn[b0 + 0])
                                        q1 = _mul_rn(rOwn[b0 + 1], rOwn[b0 + 1])
                                        q2 = _mul_rn(rOwn[b0 + 2], rOwn[b0 + 2])
                                        q3 = _mul_rn(rOwn[b0 + 3], rOwn[b0 + 3])
                                        q4 = _mul_rn(rOwn[b0 + 4], rOwn[b0 + 4])
                                        q5 = _mul_rn(rOwn[b0 + 5], rOwn[b0 + 5])
                                        q6 = _mul_rn(rOwn[b0 + 6], rOwn[b0 + 6])
                                        q7 = _mul_rn(rOwn[b0 + 7], rOwn[b0 + 7])
                                        even = _add_rn(_add_rn(q0, q2), _add_rn(q4, q6))
                                        odd = _add_rn(_add_rn(q1, q3), _add_rn(q5, q7))
                                        h_pair.append(_add_rn(even, odd))
                                    ch.append(_add_rn(h_pair[0], h_pair[1]))
                                    ch.append(_add_rn(h_pair[2], h_pair[3]))
                                s4_0 = _add_rn(ch[0], ch[4])
                                s4_1 = _add_rn(ch[1], ch[5])
                                s4_2 = _add_rn(ch[2], ch[6])
                                s4_3 = _add_rn(ch[3], ch[7])
                                sum_sq = _add_rn(_add_rn(s4_0, s4_2), _add_rn(s4_1, s4_3))
                                rstd.append(
                                    _rsqrt_ftz(_fma_rn(sum_sq, F32(1.0 / HEAD_DIM), F32(EPS)))
                                )
                        else:
                            rstd = []
                            for h in cutlass.range_constexpr(2):
                                ss = F32(0.0)
                                for c in cutlass.range_constexpr(4):
                                    cute.copy(
                                        tiled_copy_t2r,
                                        tTR_tAcc[(None, None, None, 0, h * 4 + c, acc_stage)],
                                        rOwn,
                                    )
                                    v = rOwn.load().to(BF16).to(F32)
                                    ss = ss + (v * v).reduce(cute.ReductionOp.ADD, F32(0.0), 0)
                                # CuTe generates the rsqrt wrapper at module load.
                                rstd.append(
                                    cute.math.rsqrt(  # pyrefly: ignore[missing-attribute]
                                        ss * F32(1.0 / HEAD_DIM) + F32(EPS), fastmath=True
                                    )
                                )

                        # pass 2: rotary subtiles (cols 0..95), cos/sin shared by both heads
                        for s in cutlass.range_constexpr(3):
                            cute.autovec_copy(cos_v[(None, s)], rCos)
                            cute.autovec_copy(sin_v[(None, s)], rSin)
                            for h in cutlass.range_constexpr(2):
                                cute.copy(
                                    tiled_copy_t2r,
                                    tTR_tAcc[(None, None, None, 0, h * 4 + s, acc_stage)],
                                    rOwn,
                                )
                                cute.copy(
                                    tiled_copy_t2r16,
                                    tTR16_tAcc[
                                        (
                                            None,
                                            None,
                                            None,
                                            0,
                                            h * 8 + _PARTNER_TILES[s][0],
                                            acc_stage,
                                        )
                                    ],
                                    rPlo,
                                )
                                cute.copy(
                                    tiled_copy_t2r16,
                                    tTR16_tAcc[
                                        (
                                            None,
                                            None,
                                            None,
                                            0,
                                            h * 8 + _PARTNER_TILES[s][1],
                                            acc_stage,
                                        )
                                    ],
                                    rPhi,
                                )
                                _round_bf16(rOwn)
                                _round_bf16(rPlo)
                                _round_bf16(rPhi)
                                r = rstd[h]
                                for i in cutlass.range_constexpr(32):
                                    j = 32 * s + i
                                    pj = j + HALF_ROT if j < HALF_ROT else j - HALF_ROT
                                    xp = rPlo[i] if i < 16 else rPhi[i - 16]
                                    if cutlass.const_expr(self.exact):
                                        y = _mul_rn(_mul_rn(rOwn[i], r), sW[wbase + j])
                                        yp = _mul_rn(_mul_rn(xp, r), sW[wbase + pj])
                                        rot_yp = -yp if cutlass.const_expr(j < HALF_ROT) else yp
                                        term2 = _mul_rn(rot_yp, rSin[i])
                                        rOwn[i] = _fma_rn(y, rCos[i], term2)
                                    else:
                                        a = rOwn[i] * r * sW[wbase + j]
                                        b = xp * r * sW[wbase + pj]
                                        if cutlass.const_expr(j < HALF_ROT):
                                            rOwn[i] = a * rCos[i] - b * rSin[i]
                                        else:
                                            rOwn[i] = a * rCos[i] + b * rSin[i]
                                _store_sub(
                                    tiled_copy_r2s, tRS_rC, tRS_sC, rOwn, (2 * s + h) % C_STAGES
                                )
                                _stage_and_push(
                                    epi_barrier,
                                    is_store_warp,
                                    region,
                                    (2 * s + h) % C_STAGES,
                                    cta_m_blk,
                                    nl * 2 + h,
                                    s,
                                    self.c_policy,
                                    self.hpr,
                                    self.num_stores,
                                    atoms,
                                    s_parts,
                                    g_parts,
                                )

                        # pass-through dims [96, 128)
                        for h in cutlass.range_constexpr(2):
                            cute.copy(
                                tiled_copy_t2r,
                                tTR_tAcc[(None, None, None, 0, h * 4 + 3, acc_stage)],
                                rOwn,
                            )
                            _round_bf16(rOwn)
                            r = rstd[h]
                            for i in cutlass.range_constexpr(32):
                                if cutlass.const_expr(self.exact):
                                    rOwn[i] = _mul_rn(_mul_rn(rOwn[i], r), sW[wbase + 96 + i])
                                else:
                                    rOwn[i] = rOwn[i] * r * sW[wbase + 96 + i]
                            _store_sub(tiled_copy_r2s, tRS_rC, tRS_sC, rOwn, (6 + h) % C_STAGES)
                            _stage_and_push(
                                epi_barrier,
                                is_store_warp,
                                region,
                                (6 + h) % C_STAGES,
                                cta_m_blk,
                                nl * 2 + h,
                                3,
                                self.c_policy,
                                self.hpr,
                                self.num_stores,
                                atoms,
                                s_parts,
                                g_parts,
                            )
                    else:
                        for sub in cutlass.range_constexpr(8):
                            cute.copy(
                                tiled_copy_t2r,
                                tTR_tAcc[(None, None, None, 0, sub, acc_stage)],
                                rOwn,
                            )
                            _store_sub(tiled_copy_r2s, tRS_rC, tRS_sC, rOwn, sub % C_STAGES)
                            _stage_and_push(
                                epi_barrier,
                                is_store_warp,
                                region,
                                sub % C_STAGES,
                                cta_m_blk,
                                nl * 2 + sub // 4,
                                sub % 4,
                                self.c_policy,
                                self.hpr,
                                self.num_stores,
                                atoms,
                                s_parts,
                                g_parts,
                            )

                    # accumulator fully read: hand TMEM back to the MMA warp
                    cute.arch.fence_view_async_tmem_load()
                    with cute.arch.elect_one():
                        acc_pipeline.consumer_release(acc_consumer_state)
                    acc_consumer_state.advance()
                    clc_pipeline.consumer_wait(clc_consumer_state)
                    tile, tile_valid = _clc_next(clc_response_ptr, self.cluster_m)
                    clc_pipeline.consumer_release(clc_consumer_state)
                    clc_consumer_state.advance()

                if warp_idx == self.epilogue_warp_id[0]:
                    cute.arch.cp_async_bulk_wait_group(0, read=False)
                epi_barrier.arrive_and_wait()
                tmem.relinquish_alloc_permit()
                tmem.free(tmem_ptr)

    FusedQKVNormRopePush.qkv_qk_rope_push_kernel.set_name_prefix(
        FusedQKVNormRopePush.__name__,
        remove_cutlass_symbol=True,
        keep_mangled_name=False,
    )


_cache = {}


def qkv_qk_rope_push_available(device: torch.device | None = None) -> bool:
    """Return True when the CuTe-DSL PUSH kernel can run on ``device``."""
    return qkv_qk_rope_cute_available(device)


def _fake_destinations(rows, group_size: int) -> list:
    """Compile-time stand-ins of the destination tensors: rows and plane stride stay symbolic."""
    heads_per_rank = NUM_HEADS // group_size
    width = heads_per_rank * HEAD_DIM
    # Elements between two kinds: the group's rows times the row width, known only at run time.
    plane = cute.sym_int()
    shape, stride = (rows, width, 3), (width, 1, plane)
    return [
        make_fake_tensor(BF16, shape, stride=stride, assumed_align=16) for _ in range(group_size)
    ]


def _compile_push(group_size: int, *, exact: bool = False) -> Callable[..., None]:
    """Compile the PUSH kernel for one group size. Needs no GPU."""
    if NUM_HEADS % group_size:
        raise ValueError(f"No PUSH kernel for {group_size} ranks")
    op = FusedQKVNormRopePush(
        cluster_m=CLUSTER_M, group_m=GROUP_M, num_dest=group_size, exact=exact
    )
    s_sym = cute.sym_int()
    x_f = make_fake_compact_tensor(BF16, (s_sym, K_DIM), stride_order=(1, 0), assumed_align=16)
    w_f = make_fake_compact_tensor(BF16, (N_QKV, K_DIM), stride_order=(1, 0), assumed_align=16)
    wq_f = make_fake_compact_tensor(BF16, (HEAD_DIM,), assumed_align=16)
    wk_f = make_fake_compact_tensor(BF16, (HEAD_DIM,), assumed_align=16)
    cos_f = make_fake_compact_tensor(F32, (s_sym, ROT), stride_order=(1, 0), assumed_align=16)
    sin_f = make_fake_compact_tensor(F32, (s_sym, ROT), stride_order=(1, 0), assumed_align=16)
    stream = make_fake_stream(use_tvm_ffi_env_stream=True)
    return cute.compile(
        op,
        x_f,
        w_f,
        wq_f,
        wk_f,
        cos_f,
        sin_f,
        _fake_destinations(s_sym, group_size),
        stream,
        options="--enable-tvm-ffi",
    )


def _get_compiled(device: torch.device, group_size: int) -> Callable[..., None]:
    exact = torch.cuda.get_device_capability(device) in ((10, 3), (10, 7))
    key = (device.index, group_size, exact)
    fn = _cache.get(key)
    if fn is None:
        with torch.cuda.device(device):
            fn = _compile_push(group_size, exact=exact)
            _cache[key] = fn
    return fn


def warm_push_kernel(group_size: int) -> bool:
    """Compile the PUSH kernel for the current CUDA device before the first exchange needs it.

    Call it at load time, once the group's exchange is available: ``prepare`` has then checked
    that the exchange runs on the current device. The first exchange would compile the kernel
    between a store and a barrier, where an error leaves the peers waiting. Returns False when
    the kernel cannot run here (no SM100 device or no CuTe DSL) or does not compile: the caller
    then does not push and projects Q/K/V locally. Nothing is remembered about a failed compile.
    Other errors propagate.
    """
    if not qkv_qk_rope_push_available():
        return False
    device = torch.device("cuda", torch.cuda.current_device())
    try:
        _get_compiled(device, group_size)
    except _COMPILE_ERRORS as exc:
        logger.warning(
            f"The PUSH QKV kernel for {group_size} ranks does not compile on {device}; "
            f"this rank projects Q/K/V locally: {exc}"
        )
        return False
    return True


@torch.no_grad()
def run_push(
    x: torch.Tensor,
    weight: torch.Tensor,
    weight_q: torch.Tensor,
    weight_k: torch.Tensor,
    cos: torch.Tensor,
    sin: torch.Tensor,
    destinations: list[torch.Tensor],
) -> None:
    """Execute the compiled PUSH kernel: Q/K/V of ``x`` go into ``destinations``.

    Args:
        x: BF16 ``[R, 5376]``, contiguous, 16-byte aligned.
        weight: BF16 ``[21504, 5376]``, contiguous, 16-byte aligned.
        weight_q: BF16 ``[128]`` Q norm weight.
        weight_k: BF16 ``[128]`` K norm weight.
        cos: FP32 ``[R, 96]``.
        sin: FP32 ``[R, 96]``.
        destinations: One tensor per rank as the module docstring lays them out, in rank
            order.
    """
    fn = _get_compiled(x.device, len(destinations))
    fn(x, weight, weight_q, weight_k, cos, sin, list(destinations))


def _push_input_error(
    x: torch.Tensor,
    weight: torch.Tensor,
    weight_q: torch.Tensor,
    weight_k: torch.Tensor,
    cos: torch.Tensor,
    sin: torch.Tensor,
) -> str:
    """Why the PUSH kernel cannot take these inputs on this rank; empty when it can."""
    if x.ndim != 2 or x.shape[1] != K_DIM or x.shape[0] < 1:
        return f"expected x [rows, {K_DIM}], got {tuple(x.shape)}"
    if tuple(weight.shape) != (N_QKV, K_DIM):
        return f"expected weight [{N_QKV}, {K_DIM}], got {tuple(weight.shape)}"
    if not qkv_qk_rope_push_available(x.device):
        return f"the CuTe-DSL PUSH kernel is not available on {x.device}"
    rows = x.shape[0]
    for name, tensor, shape in (
        ("weight_q", weight_q, (HEAD_DIM,)),
        ("weight_k", weight_k, (HEAD_DIM,)),
        ("cos", cos, (rows, ROT)),
        ("sin", sin, (rows, ROT)),
    ):
        if tuple(tensor.shape) != shape:
            return f"expected {name} {list(shape)}, got {tuple(tensor.shape)}"
    for name, tensor in (
        ("x", x),
        ("weight", weight),
        ("weight_q", weight_q),
        ("weight_k", weight_k),
    ):
        if tensor.dtype != torch.bfloat16 or tensor.device != x.device:
            return f"{name} must be BF16 on {x.device}, got {tensor.dtype} on {tensor.device}"
    for name, tensor in (("cos", cos), ("sin", sin)):
        if tensor.device != x.device:
            return f"{name} must be on {x.device}, got {tensor.device}"
    return ""


def _destination_error(destinations: list[torch.Tensor], rows: int, group_size: int) -> str:
    """Why these destination tensors cannot be handed to the kernel; empty when they can."""
    heads_per_rank = NUM_HEADS // group_size
    width = heads_per_rank * HEAD_DIM
    if len(destinations) != group_size:
        return f"{len(destinations)} destinations for {group_size} ranks"
    shape, strides = (rows, width, 3), (width, 1)
    plane = destinations[0].stride(2)
    for index, tensor in enumerate(destinations):
        if tensor.dtype != torch.bfloat16 or tuple(tensor.shape) != shape:
            return (
                f"destination {index} is {tensor.dtype} {tuple(tensor.shape)}, expected BF16 "
                f"{shape}"
            )
        if tuple(tensor.stride()[:2]) != strides or tensor.stride(2) != plane:
            return f"destination {index} has strides {tuple(tensor.stride())}"
        # The TMA descriptor takes a 16-byte aligned base and strides in multiples of 16 bytes.
        if tensor.data_ptr() % 16 or (plane * tensor.element_size()) % 16:
            return (
                f"destination {index} at {tensor.data_ptr():#x} with plane stride {plane} "
                "elements is not 16-byte aligned"
            )
    return ""


# Registered for every device type, as the peer-write operators are: the kernel refuses what it
# cannot run, and a CPU test can drive the operator with a stand-in kernel and stand-in buffers.
@torch.library.custom_op(
    "trtllm::minimax_h3_v2_qkv_qk_rope_push",
    mutates_args=(),
    tags=(torch.Tag.needs_fixed_stride_order,),
)
def qkv_qk_rope_push(
    x: torch.Tensor,
    weight: torch.Tensor,
    weight_q: torch.Tensor,
    weight_k: torch.Tensor,
    cos: torch.Tensor,
    sin: torch.Tensor,
    exchange_id: int,
    group_size: int,
) -> torch.Tensor:
    """Fused H3 QKV GEMM + QK-Norm + partial RoPE that stores into the head owners' planes.

    Kernel, then the exchange's Q/K/V barrier, then this rank's planes ``[3, 1, S, hpr, 128]``
    as a borrowed view. Every rank of the group must make the same call: a rank that cannot
    run it raises, it never takes another path.
    """
    exchange = UlyssesPeerWrite.lookup(exchange_id, group_size)

    def store(destinations: list[torch.Tensor]) -> None:
        # Inside the exchange's critical section: an error here leaves the exchange refusing
        # further calls, because the peers are about to wait for this rank in the barrier.
        reason = _push_input_error(x, weight, weight_q, weight_k, cos, sin) or _destination_error(
            destinations, x.shape[0], group_size
        )
        if reason:
            raise RuntimeError(
                f"The PUSH QKV kernel cannot run on rank {exchange.rank}: {reason}. The op's "
                "decline_reason was not asked or did not decline this call, so the other "
                "ranks wait for this rank in the exchange's barrier. Restart the worker "
                "processes."
            )
        cos_f32 = cos if cos.dtype == torch.float32 else cos.float()
        sin_f32 = sin if sin.dtype == torch.float32 else sin.float()
        run_push(
            _ensure_aligned_contiguous(x),
            _ensure_aligned_contiguous(weight),
            _ensure_aligned_contiguous(weight_q),
            _ensure_aligned_contiguous(weight_k),
            _ensure_aligned_contiguous(cos_f32),
            _ensure_aligned_contiguous(sin_f32),
            destinations,
        )

    return exchange.push_qkv(x.shape[0], NUM_HEADS, HEAD_DIM, store)


@qkv_qk_rope_push.register_fake
def _qkv_qk_rope_push_fake(
    x: torch.Tensor,
    weight: torch.Tensor,
    weight_q: torch.Tensor,
    weight_k: torch.Tensor,
    cos: torch.Tensor,
    sin: torch.Tensor,
    exchange_id: int,
    group_size: int,
) -> torch.Tensor:
    heads_per_rank, sequence = NUM_HEADS // group_size, x.shape[0] * group_size
    return x.new_empty((3, 1, sequence, heads_per_rank, HEAD_DIM))
