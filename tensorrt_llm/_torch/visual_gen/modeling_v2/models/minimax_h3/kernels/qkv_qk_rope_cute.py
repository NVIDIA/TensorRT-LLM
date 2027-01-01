# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""MiniMax-H3 SM100/SM103/SM107 CuTe-DSL fused QKV GEMM + QK-RMSNorm + Partial RoPE kernel.

Persistent warp-specialized 2-CTA CuTe-DSL QKV+QK-Norm+RoPE
tcgen05 GEMM with fused per-head Q/K RMSNorm and split-half partial RoPE epilogue
(outputting contiguous ``(q_out, k_out, v_out)`` directly via TMA stores) in an opaque
``torch.library.custom_op("trtllm::minimax_h3_v2_qkv_qk_rope_cute")`` safe for
``torch.compile(fullgraph=True)``.

Tensor contracts:
    - ``x``: ``[S, 5376]`` BF16 contiguous CUDA
    - ``weight``: ``[21504, 5376]`` BF16 contiguous CUDA stacked ``[Q; K; V]``
    - ``weight_q``, ``weight_k``: ``[128]`` BF16 contiguous CUDA (``eps = 1e-5``)
    - ``cos``, ``sin``: ``[S, 96]`` FP32 contiguous CUDA where
      ``cos = cat([cos_half, cos_half], dim=-1)`` (already produced once per request by
      ``MiniMaxH3RotaryPosEmbed`` in ``prepare_static_context``)
    - Returns ``(q_out, k_out, v_out)``, each contiguous ``[S, 7168]`` BF16 CUDA.
"""

import torch
import torch.nn.functional as F

from tensorrt_llm._torch.cute_dsl_utils import IS_CUTLASS_DSL_AVAILABLE, cute_dsl_target_matches
from tensorrt_llm._utils import get_sm_version

from .fused_rope import apply_minimax_h3_qk_norm_rope_bf16

# Problem constants (fixed by the MiniMax-H3 attention geometry).
K_DIM = 5376
NUM_HEADS = 56
HEAD_DIM = 128
HD = NUM_HEADS * HEAD_DIM  # 7168
N_QKV = 3 * HD  # 21504
ROT = 96
HALF_ROT = ROT // 2
EPS = 1e-5
DEBUG = False
AB_STAGES = 6
C_STAGES = 4  # output staging ring of (128, 32) subtiles

TILE_M = 256  # 2-CTA MMA tile M (each CTA owns 128 rows)
TILE_N = 256  # two heads per tile
N_TILES_PER_REGION = HD // TILE_N  # 28 tiles in each of Q / K / V
NUM_N_TILES = N_QKV // TILE_N  # 84

CLUSTER_M = 2
GROUP_M = 16

_CUTE_DSL_AVAILABLE = False
cutlass = None
cute = None
dsl_user_op = None
if IS_CUTLASS_DSL_AVAILABLE:
    try:
        import cutlass
        import cutlass.cute as cute
        import cutlass.pipeline as pipeline
        import cutlass.utils as utils
        import cutlass.utils.blackwell_helpers as sm100_utils
        import tvm_ffi  # noqa: F401
        from cutlass._mlir.dialects import llvm
        from cutlass.cute.nvgpu import cpasync, tcgen05
        from cutlass.cute.runtime import make_fake_compact_tensor, make_fake_stream
        from cutlass.cutlass_dsl import T, dsl_user_op
        from cutlass.experimental import primitives as prims
        from cutlass.pipeline import pipeline_init_arrive, pipeline_init_wait
        from cutlass.utils.gemm.sm100 import transform_partitioned_tensor_layout

        _CUTE_DSL_AVAILABLE = True
    except ImportError:
        _CUTE_DSL_AVAILABLE = False


if _CUTE_DSL_AVAILABLE and cutlass is not None and cute is not None and dsl_user_op is not None:
    BF16 = cutlass.BFloat16
    F32 = cutlass.Float32

    def _asm(ret, args, s, cons, side=False, loc=None, ip=None):
        return llvm.inline_asm(
            ret,
            args,
            s,
            cons,
            has_side_effects=side,
            is_align_stack=False,
            asm_dialect=llvm.AsmDialect.AD_ATT,
            loc=loc,
            ip=ip,
        )

    @dsl_user_op
    def _fma_rn(a: F32, b: F32, c: F32, *, loc=None, ip=None) -> F32:
        return F32(
            _asm(
                T.f32(),
                [
                    F32(a).ir_value(loc=loc, ip=ip),
                    F32(b).ir_value(loc=loc, ip=ip),
                    F32(c).ir_value(loc=loc, ip=ip),
                ],
                "fma.rn.f32 $0, $1, $2, $3;",
                "=f,f,f,f",
                loc=loc,
                ip=ip,
            )
        )

    @dsl_user_op
    def _mul_rn(a: F32, b: F32, *, loc=None, ip=None) -> F32:
        return F32(
            _asm(
                T.f32(),
                [F32(a).ir_value(loc=loc, ip=ip), F32(b).ir_value(loc=loc, ip=ip)],
                "mul.rn.f32 $0, $1, $2;",
                "=f,f,f",
                loc=loc,
                ip=ip,
            )
        )

    @dsl_user_op
    def _add_rn(a: F32, b: F32, *, loc=None, ip=None) -> F32:
        return F32(
            _asm(
                T.f32(),
                [F32(a).ir_value(loc=loc, ip=ip), F32(b).ir_value(loc=loc, ip=ip)],
                "add.rn.f32 $0, $1, $2;",
                "=f,f,f",
                loc=loc,
                ip=ip,
            )
        )

    @dsl_user_op
    def _rsqrt_ftz(a: F32, *, loc=None, ip=None) -> F32:
        return F32(
            _asm(
                T.f32(),
                [F32(a).ir_value(loc=loc, ip=ip)],
                "rsqrt.approx.ftz.f32 $0, $1;",
                "=f,f",
                loc=loc,
                ip=ip,
            )
        )

    # L2 eviction-priority cache policies (createpolicy encodings, fraction 1.0)
    EVICT_FIRST = 0x12F0000000000000
    EVICT_LAST = 0x14F0000000000000

    def _tile_coord(tile, num_m_clusters, group_m):
        # Grouped rasterization: group_m M-clusters sweep all N tiles before moving on,
        # so the x rows of a group stay L2-resident while the weight streams by.
        tiles_per_group = group_m * NUM_N_TILES
        g = tile // tiles_per_group
        first_m = g * group_m
        gm = cutlass.min(num_m_clusters - first_m, group_m)
        r = tile - g * tiles_per_group
        m_c = first_m + r % gm
        n_t = r // gm
        return m_c, n_t

    def _round_bf16(frag):
        frag.store(frag.load().to(BF16).to(F32))

    def _clc_next(clc_response_ptr, cluster_m):
        # CLC response: ctaid of the first CTA of the canceled cluster; tile id = x / cluster_m.
        x_idx, _, _, vld = cute.arch.clc_response(clc_response_ptr)
        cute.arch.fence_proxy("async.shared", space="cta")
        return x_idx // cluster_m, vld != 0

    def _store_sub(tiled_copy_r2s, tRS_rC, tRS_sC, frag, sub):
        tRS_rC.store(tiled_copy_r2s.retile(frag).load().to(BF16))
        cute.copy(tiled_copy_r2s, tRS_rC, tRS_sC[(None, None, None, sub)])

    @cute.jit
    def _stage_and_store(
        epi_barrier,
        is_store_warp,
        region,
        slot: cutlass.Constexpr,
        m_blk,
        n_sub,
        policy: cutlass.Constexpr,
        atom_q,
        s_q,
        g_q,
        atom_k,
        s_k,
        g_k,
        atom_v,
        s_v,
        g_v,
    ):
        # Every epilogue warp has written one (128, 32) subtile into staging slot `slot`.
        # Before the barrier the store thread waits until at most C_STAGES - 2 older stores
        # are still reading SMEM, so after it the next slot (written next by all warps) is
        # free. The subtile then goes out right away, spreading the output stores over the
        # epilogue instead of one burst competing with the operand loads.
        cute.arch.fence_proxy("async.shared", space="cta")
        if is_store_warp:
            cute.arch.cp_async_bulk_wait_group(C_STAGES - 2, read=True)
        prims.barrier_cta_sync(epi_barrier.barrier_id, thread_count=epi_barrier.num_threads)
        if is_store_warp:
            if region == 0:
                cute.copy(
                    atom_q,
                    s_q[(None, slot)],
                    g_q[(None, m_blk, n_sub)],
                    cache_policy=cutlass.Int64(policy),
                )
            elif region == 1:
                cute.copy(
                    atom_k,
                    s_k[(None, slot)],
                    g_k[(None, m_blk, n_sub)],
                    cache_policy=cutlass.Int64(policy),
                )
            else:
                cute.copy(
                    atom_v,
                    s_v[(None, slot)],
                    g_v[(None, m_blk, n_sub)],
                    cache_policy=cutlass.Int64(policy),
                )
            cute.arch.cp_async_bulk_commit_group()

    # Partner (x16) TMEM column tiles for the rotary output subtiles s = 0, 1, 2:
    # output col j pairs with j + 48 (j < 48) or j - 48 (j >= 48).
    _PARTNER_TILES = ((3, 4), (5, 0), (1, 2))

    class FusedQKVNormRope:
        def __init__(
            self,
            num_ab_stage=AB_STAGES,
            group_m=16,
            max_active_clusters=74,
            cluster_m=2,
            exact=False,
        ):
            self.acc_dtype = F32
            self.exact = exact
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
            self.max_active_clusters = max_active_clusters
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
            q_out: cute.Tensor,
            k_out: cute.Tensor,
            v_out: cute.Tensor,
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
            tma_atom_q, tma_tensor_q = cpasync.make_tiled_tma_atom(
                cpasync.CopyBulkTensorTileS2GOp(), q_out, epi_smem_layout, self.epi_tile
            )
            tma_atom_k, tma_tensor_k = cpasync.make_tiled_tma_atom(
                cpasync.CopyBulkTensorTileS2GOp(), k_out, epi_smem_layout, self.epi_tile
            )
            tma_atom_v, tma_tensor_v = cpasync.make_tiled_tma_atom(
                cpasync.CopyBulkTensorTileS2GOp(), v_out, epi_smem_layout, self.epi_tile
            )

            seq_len = x.shape[0]
            num_m_clusters = (seq_len + self.cluster_tile_m - 1) // self.cluster_tile_m
            total_tiles = num_m_clusters * NUM_N_TILES

            self.qkv_qk_rope_cute_kernel(
                tiled_mma,
                tma_atom_a,
                tma_tensor_a,
                tma_atom_b,
                tma_tensor_b,
                tma_atom_q,
                tma_tensor_q,
                tma_atom_k,
                tma_tensor_k,
                tma_atom_v,
                tma_tensor_v,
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
        def qkv_qk_rope_cute_kernel(
            self,
            tiled_mma: cute.TiledMma,
            tma_atom_a: cute.CopyAtom,
            mA: cute.Tensor,
            tma_atom_b: cute.CopyAtom,
            mB: cute.Tensor,
            tma_atom_q: cute.CopyAtom,
            mQ: cute.Tensor,
            tma_atom_k: cute.CopyAtom,
            mK: cute.Tensor,
            tma_atom_v: cute.CopyAtom,
            mV: cute.Tensor,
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
                cpasync.prefetch_descriptor(tma_atom_q)
                cpasync.prefetch_descriptor(tma_atom_k)
                cpasync.prefetch_descriptor(tma_atom_v)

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
                sW[tidx] = F32(mWq[tidx])
                sW[tidx + HEAD_DIM] = F32(mWk[tidx])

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

                # TMA store partitions: ((ATOM_V, REST_V), RestM, RestN)
                gQ = cute.local_tile(mQ, self.epi_tile, (None, None))
                gK = cute.local_tile(mK, self.epi_tile, (None, None))
                gV = cute.local_tile(mV, self.epi_tile, (None, None))
                bSG_sQ, bSG_gQ = cpasync.tma_partition(
                    tma_atom_q,
                    0,
                    cute.make_layout(1),
                    cute.group_modes(sC, 0, 2),
                    cute.group_modes(gQ, 0, 2),
                )
                bSG_sK, bSG_gK = cpasync.tma_partition(
                    tma_atom_k,
                    0,
                    cute.make_layout(1),
                    cute.group_modes(sC, 0, 2),
                    cute.group_modes(gK, 0, 2),
                )
                bSG_sV, bSG_gV = cpasync.tma_partition(
                    tma_atom_v,
                    0,
                    cute.make_layout(1),
                    cute.group_modes(sC, 0, 2),
                    cute.group_modes(gV, 0, 2),
                )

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
                            # the unfused path's Triton reduction tree, operation for operation
                            # (SM103 and SM107)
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
                                _stage_and_store(
                                    epi_barrier,
                                    is_store_warp,
                                    region,
                                    (2 * s + h) % C_STAGES,
                                    cta_m_blk,
                                    nl * 8 + h * 4 + s,
                                    self.c_policy,
                                    tma_atom_q,
                                    bSG_sQ,
                                    bSG_gQ,
                                    tma_atom_k,
                                    bSG_sK,
                                    bSG_gK,
                                    tma_atom_v,
                                    bSG_sV,
                                    bSG_gV,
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
                            _stage_and_store(
                                epi_barrier,
                                is_store_warp,
                                region,
                                (6 + h) % C_STAGES,
                                cta_m_blk,
                                nl * 8 + h * 4 + 3,
                                self.c_policy,
                                tma_atom_q,
                                bSG_sQ,
                                bSG_gQ,
                                tma_atom_k,
                                bSG_sK,
                                bSG_gK,
                                tma_atom_v,
                                bSG_sV,
                                bSG_gV,
                            )
                    else:
                        for sub in cutlass.range_constexpr(8):
                            cute.copy(
                                tiled_copy_t2r,
                                tTR_tAcc[(None, None, None, 0, sub, acc_stage)],
                                rOwn,
                            )
                            _store_sub(tiled_copy_r2s, tRS_rC, tRS_sC, rOwn, sub % C_STAGES)
                            _stage_and_store(
                                epi_barrier,
                                is_store_warp,
                                region,
                                sub % C_STAGES,
                                cta_m_blk,
                                nl * 8 + sub,
                                self.c_policy,
                                tma_atom_q,
                                bSG_sQ,
                                bSG_gQ,
                                tma_atom_k,
                                bSG_sK,
                                bSG_gK,
                                tma_atom_v,
                                bSG_sV,
                                bSG_gV,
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
                prims.barrier_cta_sync(epi_barrier.barrier_id, thread_count=epi_barrier.num_threads)
                tmem.relinquish_alloc_permit()
                tmem.free(tmem_ptr)

    FusedQKVNormRope.qkv_qk_rope_cute_kernel.set_name_prefix(
        FusedQKVNormRope.__name__,
        remove_cutlass_symbol=True,
        keep_mangled_name=False,
    )


_cache = {}


# SM 103 and SM 107 run the kernel with the Triton reduction tree (exact against the unfused path).
_EXACT_CAPABILITIES = ((10, 3), (10, 7))
_SUPPORTED_CAPABILITIES = ((10, 0), *_EXACT_CAPABILITIES)


def _is_supported_device(device: torch.device | None = None) -> bool:
    if not torch.cuda.is_available():
        return False
    if device is None:
        return get_sm_version() in (100, 103, 107)
    if device.type != "cuda":
        return False
    return torch.cuda.get_device_capability(device) in _SUPPORTED_CAPABILITIES


def qkv_qk_rope_cute_available(device: torch.device | None = None) -> bool:
    """Return True when the CuTe-DSL fused QKV+QK-Norm+RoPE kernel can run on ``device``."""
    return (
        _CUTE_DSL_AVAILABLE
        and _is_supported_device(device)
        and cute_dsl_target_matches(torch.cuda.get_device_capability(device))
    )


def _ensure_aligned_contiguous(tensor: torch.Tensor) -> torch.Tensor:
    if not tensor.is_contiguous():
        tensor = tensor.contiguous()
    if (tensor.data_ptr() & 15) != 0:
        tensor = tensor.clone()
    return tensor


def _get_compiled(device: torch.device):
    capability = torch.cuda.get_device_capability(device)
    key = (device.index, capability)
    fn = _cache.get(key)
    if fn is None:
        with torch.cuda.device(device):
            mac = 148 // CLUSTER_M
            try:
                mac = utils.HardwareInfo().get_max_active_clusters(CLUSTER_M)
            except Exception:
                pass
            op = FusedQKVNormRope(
                max_active_clusters=mac,
                cluster_m=CLUSTER_M,
                group_m=GROUP_M,
                exact=capability in _EXACT_CAPABILITIES,
            )
            s_sym = cute.sym_int()
            x_f = make_fake_compact_tensor(
                BF16, (s_sym, K_DIM), stride_order=(1, 0), assumed_align=16
            )
            w_f = make_fake_compact_tensor(
                BF16, (N_QKV, K_DIM), stride_order=(1, 0), assumed_align=16
            )
            wq_f = make_fake_compact_tensor(BF16, (HEAD_DIM,), assumed_align=16)
            wk_f = make_fake_compact_tensor(BF16, (HEAD_DIM,), assumed_align=16)
            cos_f = make_fake_compact_tensor(
                F32, (s_sym, ROT), stride_order=(1, 0), assumed_align=16
            )
            sin_f = make_fake_compact_tensor(
                F32, (s_sym, ROT), stride_order=(1, 0), assumed_align=16
            )
            q_f = make_fake_compact_tensor(BF16, (s_sym, HD), stride_order=(1, 0), assumed_align=16)
            k_f = make_fake_compact_tensor(BF16, (s_sym, HD), stride_order=(1, 0), assumed_align=16)
            v_f = make_fake_compact_tensor(BF16, (s_sym, HD), stride_order=(1, 0), assumed_align=16)
            stream = make_fake_stream(use_tvm_ffi_env_stream=True)
            # CuTe DSL JITs for its process target. Availability checks it against the device.
            fn = cute.compile(
                op,
                x_f,
                w_f,
                wq_f,
                wk_f,
                cos_f,
                sin_f,
                q_f,
                k_f,
                v_f,
                stream,
                options="--enable-tvm-ffi",
            )
            _cache[key] = fn
    return fn


@torch.no_grad()
def run(
    x: torch.Tensor,
    weight: torch.Tensor,
    weight_q: torch.Tensor,
    weight_k: torch.Tensor,
    cos: torch.Tensor,
    sin: torch.Tensor,
    q_out: torch.Tensor,
    k_out: torch.Tensor,
    v_out: torch.Tensor,
) -> None:
    """Execute the compiled CuTe-DSL fused QKV+QK-Norm+RoPE kernel into preallocated outputs."""
    fn = _get_compiled(x.device)
    fn(x, weight, weight_q, weight_k, cos, sin, q_out, k_out, v_out)


def _fallback_qkv_qk_epilogue(
    x: torch.Tensor,
    weight: torch.Tensor,
    weight_q: torch.Tensor,
    weight_k: torch.Tensor,
    cos: torch.Tensor,
    sin: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    qkv = F.linear(x, weight).contiguous()
    seq_len = x.shape[0]
    qkv_3d = qkv.view(1, seq_len, N_QKV)
    v_out = qkv[:, 2 * HD :].contiguous()
    q_3d, k_3d = apply_minimax_h3_qk_norm_rope_bf16(
        qkv_3d,
        weight_q.contiguous(),
        weight_k.contiguous(),
        cos,
        sin,
        EPS,
        NUM_HEADS,
        HEAD_DIM,
    )
    return q_3d.view(seq_len, HD), k_3d.view(seq_len, HD), v_out


@torch.library.custom_op(
    "trtllm::minimax_h3_v2_qkv_qk_rope_cute",
    mutates_args=(),
    device_types="cuda",
    tags=(torch.Tag.needs_fixed_stride_order,),
)
def qkv_qk_rope_cute(
    x: torch.Tensor,
    weight: torch.Tensor,
    weight_q: torch.Tensor,
    weight_k: torch.Tensor,
    cos: torch.Tensor,
    sin: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Opaque custom op for fused H3 QKV GEMM + QK-Norm + Partial RoPE (``torch.compile(fullgraph=True)``-safe)."""
    if x.ndim != 2 or x.shape[1] != K_DIM:
        raise ValueError(f"Expected x [S, {K_DIM}], got {tuple(x.shape)}.")
    if weight.shape != (N_QKV, K_DIM):
        raise ValueError(f"Expected weight [{N_QKV}, {K_DIM}], got {tuple(weight.shape)}.")
    seq_len = x.shape[0]
    if seq_len == 0:
        return (
            torch.empty((0, HD), dtype=x.dtype, device=x.device),
            torch.empty((0, HD), dtype=x.dtype, device=x.device),
            torch.empty((0, HD), dtype=x.dtype, device=x.device),
        )
    if (
        qkv_qk_rope_cute_available(x.device)
        and weight.is_cuda
        and weight_q.is_cuda
        and weight_k.is_cuda
        and cos.is_cuda
        and sin.is_cuda
        and weight.device == x.device
        and weight_q.device == x.device
        and weight_k.device == x.device
        and cos.device == x.device
        and sin.device == x.device
        and x.dtype == torch.bfloat16
        and weight.dtype == torch.bfloat16
        and weight_q.dtype == torch.bfloat16
        and weight_k.dtype == torch.bfloat16
        and weight_q.shape == (HEAD_DIM,)
        and weight_k.shape == (HEAD_DIM,)
        and cos.shape == (seq_len, ROT)
        and sin.shape == (seq_len, ROT)
    ):
        x_c = _ensure_aligned_contiguous(x)
        w_c = _ensure_aligned_contiguous(weight)
        wq_c = _ensure_aligned_contiguous(weight_q)
        wk_c = _ensure_aligned_contiguous(weight_k)
        cos_f32 = cos if cos.dtype == torch.float32 else cos.float()
        sin_f32 = sin if sin.dtype == torch.float32 else sin.float()
        cos_c = _ensure_aligned_contiguous(cos_f32)
        sin_c = _ensure_aligned_contiguous(sin_f32)
        q_out = torch.empty((seq_len, HD), dtype=torch.bfloat16, device=x_c.device)
        k_out = torch.empty((seq_len, HD), dtype=torch.bfloat16, device=x_c.device)
        v_out = torch.empty((seq_len, HD), dtype=torch.bfloat16, device=x_c.device)
        run(x_c, w_c, wq_c, wk_c, cos_c, sin_c, q_out, k_out, v_out)
        return q_out, k_out, v_out
    return _fallback_qkv_qk_epilogue(x, weight, weight_q, weight_k, cos, sin)


@qkv_qk_rope_cute.register_fake
def _(
    x: torch.Tensor,
    weight: torch.Tensor,
    weight_q: torch.Tensor,
    weight_k: torch.Tensor,
    cos: torch.Tensor,
    sin: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    seq_len = x.shape[0]
    return (
        torch.empty((seq_len, HD), dtype=x.dtype, device=x.device),
        torch.empty((seq_len, HD), dtype=x.dtype, device=x.device),
        torch.empty((seq_len, HD), dtype=x.dtype, device=x.device),
    )
