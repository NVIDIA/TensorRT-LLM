# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""MiniMax-H3 Blackwell SM100 CuTe-DSL fused QKV GEMM + QK-RMSNorm + Partial RoPE kernel.

SM100 Blackwell persistent warp-specialized 2-CTA CuTe-DSL QKV+QK-Norm+RoPE
tcgen05 GEMM with fused per-head Q/K RMSNorm and split-half partial RoPE epilogue
(outputting contiguous ``(q_out, k_out, v_out)`` directly via TMA stores) in an opaque
``torch.library.custom_op("trtllm::minimax_h3_v2_qkv_qk_rope_cute_u2")`` safe for
``torch.compile(fullgraph=True)``.

Includes Ulysses-2 extensions:
    - ``FusedQKVNormRopeU2Half``: peer-first 2-chunk head-split (42 N-tiles per launch),
      hiding 100% of peer CE DMA & barrier while cutting weight loads from 3x to 1x.
    - ``FusedQKVNormRopeU2HalfNorm``: head-split kernel fused with in-register per-head
      Q/K max squared L2 norm reduction (with exact valid-row masking and NaN/Inf -> +Inf
      nonfinite guard), eliminating ``h3_dit_attn_norm_partials_cute`` (1.30 TB/req HBM).
    - ``FusedQKVNormRopeU2PeerFirst``: single-launch 84-tile kernel with peer-first N-tile
      rasterization for direct-peer NVLink TMA store evaluation.
"""

import torch
import torch.nn.functional as F

from tensorrt_llm._torch.cute_dsl_utils import IS_CUTLASS_DSL_AVAILABLE
from tensorrt_llm._utils import get_sm_version
from tensorrt_llm.logger import logger

from ...kernels.fused_rope import apply_minimax_h3_qk_norm_rope_bf16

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
HALF_HEADS = NUM_HEADS // 2  # 28 heads per Ulysses-2 rank half
HALF_HD = HALF_HEADS * HEAD_DIM  # 3584
N_TILES_PER_HALF = HALF_HD // TILE_N  # 14 tiles per Ulysses-2 rank half
NUM_HALF_N_TILES = 3 * N_TILES_PER_HALF  # 42 tiles (14 Q + 14 K + 14 V) per rank half
NUM_N_TILES = N_QKV // TILE_N  # 84

CLUSTER_M = 2
GROUP_M = 16

_CUTE_DSL_AVAILABLE = False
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
        from cutlass.pipeline import pipeline_init_arrive, pipeline_init_wait
        from cutlass.utils.gemm.sm100 import transform_partitioned_tensor_layout

        _CUTE_DSL_AVAILABLE = True
    except ImportError:
        _CUTE_DSL_AVAILABLE = False


if _CUTE_DSL_AVAILABLE:
    BF16 = cutlass.BFloat16
    F32 = cutlass.Float32

    # L2 eviction-priority cache policies (createpolicy encodings, fraction 1.0)
    EVICT_FIRST = 0x12F0000000000000
    EVICT_LAST = 0x14F0000000000000

    @dsl_user_op
    def _atomic_max_nonneg_f32(addr: cutlass.Int64, val: cutlass.Float32, *, loc=None, ip=None):
        """Atomic max of a non-negative IEEE-754 f32 (including +0.0 and +Inf) via u32 bitcast."""
        llvm.inline_asm(
            T.i32(),
            [
                cutlass.Int64(addr).ir_value(loc=loc, ip=ip),
                cutlass.Float32(val).ir_value(loc=loc, ip=ip),
            ],
            "{\n.reg .u32 u;\nmov.b32 u, $2;\natom.global.max.u32 $0, [$1], u;\n}",
            "=r,l,f",
            has_side_effects=True,
            is_align_stack=False,
            asm_dialect=llvm.AsmDialect.AD_ATT,
            loc=loc,
            ip=ip,
        )

    @dsl_user_op
    def _cert_fma_bf16_pair(a, b, acc0, acc1, *, loc=None, ip=None):
        # Match dit_attn_cute.sumsq_bf16x2 on the BF16 values actually stored.
        res = llvm.inline_asm(
            llvm.StructType.get_literal([T.f32(), T.f32()]),
            [
                F32(a).ir_value(loc=loc, ip=ip),
                F32(b).ir_value(loc=loc, ip=ip),
                F32(acc0).ir_value(loc=loc, ip=ip),
                F32(acc1).ir_value(loc=loc, ip=ip),
            ],
            "{ .reg .b16 lo, hi; cvt.rn.bf16.f32 lo, $2; "
            "cvt.rn.bf16.f32 hi, $3; "
            "fma.rn.f32.bf16 $0, lo, lo, $4; "
            "fma.rn.f32.bf16 $1, hi, hi, $5; }",
            "=f,=f,f,f,f,f",
            has_side_effects=False,
            is_align_stack=False,
            asm_dialect=llvm.AsmDialect.AD_ATT,
            loc=loc,
            ip=ip,
        )
        return (
            F32(llvm.extractvalue(T.f32(), res, [0], loc=loc, ip=ip)),
            F32(llvm.extractvalue(T.f32(), res, [1], loc=loc, ip=ip)),
        )

    @dsl_user_op
    def _cert_add_rn(a, b, *, loc=None, ip=None):
        return F32(
            llvm.inline_asm(
                T.f32(),
                [F32(a).ir_value(loc=loc, ip=ip), F32(b).ir_value(loc=loc, ip=ip)],
                "add.rn.f32 $0, $1, $2;",
                "=f,f,f",
                has_side_effects=False,
                is_align_stack=False,
                asm_dialect=llvm.AsmDialect.AD_ATT,
                loc=loc,
                ip=ip,
            )
        )

    @cute.jit
    def _cert_lane16_from_output(values: cute.Tensor, start: cutlass.Constexpr):
        even = F32(0.0)
        odd = F32(0.0)
        for j in cutlass.range_constexpr(8):
            even, odd = _cert_fma_bf16_pair(
                values[start + 2 * j], values[start + 2 * j + 1], even, odd
            )
        return _cert_add_rn(even, odd)

    @cute.jit
    def _cert_reduce8_like_scan(lanes: cute.Tensor, head: cutlass.Constexpr):
        # cute.arch.warp_reduction(..., threads_in_group=8) uses XOR4,2,1.
        a0 = _cert_add_rn(lanes[head, 0], lanes[head, 4])
        a1 = _cert_add_rn(lanes[head, 1], lanes[head, 5])
        a2 = _cert_add_rn(lanes[head, 2], lanes[head, 6])
        a3 = _cert_add_rn(lanes[head, 3], lanes[head, 7])
        return _cert_add_rn(_cert_add_rn(a0, a2), _cert_add_rn(a1, a3))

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

    def _tile_coord_half(tile, num_m_clusters, group_m, half_id):
        # Grouped rasterization restricted to one 28-head Ulysses-2 half (42 N-tiles).
        tiles_per_group = group_m * NUM_HALF_N_TILES
        g = tile // tiles_per_group
        first_m = g * group_m
        gm = cutlass.min(num_m_clusters - first_m, group_m)
        r = tile - g * tiles_per_group
        m_c = first_m + r % gm
        h_nt = r // gm
        region = h_nt // N_TILES_PER_HALF
        nl_half = h_nt - region * N_TILES_PER_HALF
        n_t_weight = region * N_TILES_PER_REGION + half_id * N_TILES_PER_HALF + nl_half
        return m_c, n_t_weight, region, nl_half

    def _tile_coord_peer_first(tile, num_m_clusters, group_m, peer_half, split_heads=HALF_HEADS):
        # Within each M-group, sweep all N-tiles touching peer_half (Q, K, V) before local-only
        # N-tiles so direct-peer NVLink TMA stores drain behind local-half compute in the tail.
        tiles_per_group = group_m * NUM_N_TILES
        g = tile // tiles_per_group
        first_m = g * group_m
        gm = cutlass.min(num_m_clusters - first_m, group_m)
        r = tile - g * tiles_per_group
        m_c = first_m + r % gm
        n_ord = r // gm
        if cutlass.const_expr(split_heads == HALF_HEADS):
            is_local = n_ord // NUM_HALF_N_TILES
            h_nt = n_ord - is_local * NUM_HALF_N_TILES
            region = h_nt // N_TILES_PER_HALF
            nl_half = h_nt - region * N_TILES_PER_HALF
            half = peer_half + is_local * (1 - 2 * peer_half)
            n_t = region * N_TILES_PER_REGION + half * N_TILES_PER_HALF + nl_half
            return m_c, n_t
        peer_nt_per_region = (
            (split_heads + 1) // 2 if peer_half == 0 else (N_TILES_PER_REGION - (split_heads // 2))
        )
        local_nt_per_region = N_TILES_PER_REGION - peer_nt_per_region
        num_peer_nt = 3 * peer_nt_per_region
        if cutlass.const_expr(local_nt_per_region == 0 or peer_nt_per_region == 0):
            region = n_ord // N_TILES_PER_REGION
            nt_r = n_ord - region * N_TILES_PER_REGION
            return m_c, region * N_TILES_PER_REGION + nt_r
        is_local = cutlass.Int32(n_ord >= num_peer_nt)
        is_peer = cutlass.Int32(1) - is_local
        p_region = n_ord // peer_nt_per_region
        p_idx = n_ord - p_region * peer_nt_per_region
        l_ord = cutlass.max(n_ord - num_peer_nt, 0)
        l_region = l_ord // local_nt_per_region
        l_idx = l_ord - l_region * local_nt_per_region
        region = is_peer * p_region + is_local * l_region
        if cutlass.const_expr(peer_half == 0):
            nt_r = is_peer * p_idx + is_local * (peer_nt_per_region + l_idx)
        else:
            nt_r = is_peer * (local_nt_per_region + p_idx) + is_local * l_idx
        n_t = region * N_TILES_PER_REGION + nt_r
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
        cute.arch.fence_proxy("async.shared", space="cta")
        if is_store_warp:
            cute.arch.cp_async_bulk_wait_group(C_STAGES - 2, read=True)
        epi_barrier.arrive_and_wait()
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
        def __init__(self, num_ab_stage=AB_STAGES, group_m=16, max_active_clusters=74, cluster_m=2):
            self.acc_dtype = F32
            self.cluster_shape_mn = (cluster_m, 1)
            self.cluster_m = cluster_m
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

            gA = cute.local_tile(mA, cute.slice_(self.mma_tiler, (None, 0, None)), (None, None))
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

            if warp_idx < self.mma_warp_id:
                sW[tidx] = mWq[tidx].to(F32)
                sW[tidx + HEAD_DIM] = mWk[tidx].to(F32)

            tmem.allocate(self.num_tmem_alloc_cols)
            tmem.wait_for_alloc()
            tmem_ptr = tmem.retrieve_ptr(self.acc_dtype)
            tCtAcc_base = cute.make_tensor(tmem_ptr, tCtAcc_fake.layout)

            num_m_clusters = (seq_len + self.cluster_tile_m - 1) // self.cluster_tile_m
            pair_in_cluster = block_in_cluster_coord_vmnk[1]
            clc_consumer_state = pipeline.make_pipeline_state(pipeline.PipelineUserType.Consumer, 1)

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

            if warp_idx < self.mma_warp_id:
                tAcc = transform_partitioned_tensor_layout(tCtAcc_base)
                tAcc_epi = cute.flat_divide(tAcc, self.epi_tile)
                tAcc_e16 = cute.flat_divide(tAcc, (128, 16))

                copy_atom_t2r = cute.make_copy_atom(
                    tcgen05.copy.Ld32x32bOp(tcgen05.copy.Repetition.x32), self.acc_dtype
                )
                tiled_copy_t2r = tcgen05.make_tmem_copy(
                    copy_atom_t2r, tAcc_epi[(None, None, 0, 0, 0)]
                )
                thr_copy_t2r = tiled_copy_t2r.get_slice(tidx)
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
                            rstd.append(
                                cute.math.rsqrt(ss * F32(1.0 / HEAD_DIM) + F32(EPS), fastmath=True)
                            )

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

                        for h in cutlass.range_constexpr(2):
                            cute.copy(
                                tiled_copy_t2r,
                                tTR_tAcc[(None, None, None, 0, h * 4 + 3, acc_stage)],
                                rOwn,
                            )
                            _round_bf16(rOwn)
                            r = rstd[h]
                            for i in cutlass.range_constexpr(32):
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

    @cute.jit
    def _stage_and_store_u2(
        epi_barrier,
        is_store_warp,
        out_id,
        slot: cutlass.Constexpr,
        m_blk,
        n_sub,
        policy: cutlass.Constexpr,
        atom_q0,
        s_q0,
        g_q0,
        atom_q1,
        s_q1,
        g_q1,
        atom_k0,
        s_k0,
        g_k0,
        atom_k1,
        s_k1,
        g_k1,
        atom_v0,
        s_v0,
        g_v0,
        atom_v1,
        s_v1,
        g_v1,
    ):
        cute.arch.fence_proxy("async.shared", space="cta")
        if is_store_warp:
            cute.arch.cp_async_bulk_wait_group(C_STAGES - 2, read=True)
        epi_barrier.arrive_and_wait()
        if is_store_warp:
            if out_id == 0:
                cute.copy(
                    atom_q0,
                    s_q0[(None, slot)],
                    g_q0[(None, m_blk, n_sub)],
                    cache_policy=cutlass.Int64(policy),
                )
            elif out_id == 1:
                cute.copy(
                    atom_q1,
                    s_q1[(None, slot)],
                    g_q1[(None, m_blk, n_sub)],
                    cache_policy=cutlass.Int64(policy),
                )
            elif out_id == 2:
                cute.copy(
                    atom_k0,
                    s_k0[(None, slot)],
                    g_k0[(None, m_blk, n_sub)],
                    cache_policy=cutlass.Int64(policy),
                )
            elif out_id == 3:
                cute.copy(
                    atom_k1,
                    s_k1[(None, slot)],
                    g_k1[(None, m_blk, n_sub)],
                    cache_policy=cutlass.Int64(policy),
                )
            elif out_id == 4:
                cute.copy(
                    atom_v0,
                    s_v0[(None, slot)],
                    g_v0[(None, m_blk, n_sub)],
                    cache_policy=cutlass.Int64(policy),
                )
            else:
                cute.copy(
                    atom_v1,
                    s_v1[(None, slot)],
                    g_v1[(None, m_blk, n_sub)],
                    cache_policy=cutlass.Int64(policy),
                )
            cute.arch.cp_async_bulk_commit_group()

    class FusedQKVNormRopeU2:
        """2-rank Ulysses multi-slice variant writing six contiguous ``[S, 3584]`` NHD halves."""

        def __init__(self, num_ab_stage=AB_STAGES, group_m=16, max_active_clusters=74, cluster_m=2):
            self.acc_dtype = F32
            self.cluster_shape_mn = (cluster_m, 1)
            self.cluster_m = cluster_m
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
            q0_out: cute.Tensor,
            q1_out: cute.Tensor,
            k0_out: cute.Tensor,
            k1_out: cute.Tensor,
            v0_out: cute.Tensor,
            v1_out: cute.Tensor,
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
            tma_atom_q0, tma_tensor_q0 = cpasync.make_tiled_tma_atom(
                cpasync.CopyBulkTensorTileS2GOp(), q0_out, epi_smem_layout, self.epi_tile
            )
            tma_atom_q1, tma_tensor_q1 = cpasync.make_tiled_tma_atom(
                cpasync.CopyBulkTensorTileS2GOp(), q1_out, epi_smem_layout, self.epi_tile
            )
            tma_atom_k0, tma_tensor_k0 = cpasync.make_tiled_tma_atom(
                cpasync.CopyBulkTensorTileS2GOp(), k0_out, epi_smem_layout, self.epi_tile
            )
            tma_atom_k1, tma_tensor_k1 = cpasync.make_tiled_tma_atom(
                cpasync.CopyBulkTensorTileS2GOp(), k1_out, epi_smem_layout, self.epi_tile
            )
            tma_atom_v0, tma_tensor_v0 = cpasync.make_tiled_tma_atom(
                cpasync.CopyBulkTensorTileS2GOp(), v0_out, epi_smem_layout, self.epi_tile
            )
            tma_atom_v1, tma_tensor_v1 = cpasync.make_tiled_tma_atom(
                cpasync.CopyBulkTensorTileS2GOp(), v1_out, epi_smem_layout, self.epi_tile
            )

            seq_len = x.shape[0]
            num_m_clusters = (seq_len + self.cluster_tile_m - 1) // self.cluster_tile_m
            total_tiles = num_m_clusters * NUM_N_TILES

            self.qkv_qk_rope_u2_cute_kernel(
                tiled_mma,
                tma_atom_a,
                tma_tensor_a,
                tma_atom_b,
                tma_tensor_b,
                tma_atom_q0,
                tma_tensor_q0,
                tma_atom_q1,
                tma_tensor_q1,
                tma_atom_k0,
                tma_tensor_k0,
                tma_atom_k1,
                tma_tensor_k1,
                tma_atom_v0,
                tma_tensor_v0,
                tma_atom_v1,
                tma_tensor_v1,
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
        def qkv_qk_rope_u2_cute_kernel(
            self,
            tiled_mma: cute.TiledMma,
            tma_atom_a: cute.CopyAtom,
            mA: cute.Tensor,
            tma_atom_b: cute.CopyAtom,
            mB: cute.Tensor,
            tma_atom_q0: cute.CopyAtom,
            mQ0: cute.Tensor,
            tma_atom_q1: cute.CopyAtom,
            mQ1: cute.Tensor,
            tma_atom_k0: cute.CopyAtom,
            mK0: cute.Tensor,
            tma_atom_k1: cute.CopyAtom,
            mK1: cute.Tensor,
            tma_atom_v0: cute.CopyAtom,
            mV0: cute.Tensor,
            tma_atom_v1: cute.CopyAtom,
            mV1: cute.Tensor,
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
                cpasync.prefetch_descriptor(tma_atom_q0)
                cpasync.prefetch_descriptor(tma_atom_q1)
                cpasync.prefetch_descriptor(tma_atom_k0)
                cpasync.prefetch_descriptor(tma_atom_k1)
                cpasync.prefetch_descriptor(tma_atom_v0)
                cpasync.prefetch_descriptor(tma_atom_v1)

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

            gA = cute.local_tile(mA, cute.slice_(self.mma_tiler, (None, 0, None)), (None, None))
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

            if warp_idx < self.mma_warp_id:
                sW[tidx] = mWq[tidx].to(F32)
                sW[tidx + HEAD_DIM] = mWk[tidx].to(F32)

            tmem.allocate(self.num_tmem_alloc_cols)
            tmem.wait_for_alloc()
            tmem_ptr = tmem.retrieve_ptr(self.acc_dtype)
            tCtAcc_base = cute.make_tensor(tmem_ptr, tCtAcc_fake.layout)

            num_m_clusters = (seq_len + self.cluster_tile_m - 1) // self.cluster_tile_m
            pair_in_cluster = block_in_cluster_coord_vmnk[1]
            clc_consumer_state = pipeline.make_pipeline_state(pipeline.PipelineUserType.Consumer, 1)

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

            if warp_idx < self.mma_warp_id:
                tAcc = transform_partitioned_tensor_layout(tCtAcc_base)
                tAcc_epi = cute.flat_divide(tAcc, self.epi_tile)
                tAcc_e16 = cute.flat_divide(tAcc, (128, 16))

                copy_atom_t2r = cute.make_copy_atom(
                    tcgen05.copy.Ld32x32bOp(tcgen05.copy.Repetition.x32), self.acc_dtype
                )
                tiled_copy_t2r = tcgen05.make_tmem_copy(
                    copy_atom_t2r, tAcc_epi[(None, None, 0, 0, 0)]
                )
                thr_copy_t2r = tiled_copy_t2r.get_slice(tidx)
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

                gQ0 = cute.local_tile(mQ0, self.epi_tile, (None, None))
                gQ1 = cute.local_tile(mQ1, self.epi_tile, (None, None))
                gK0 = cute.local_tile(mK0, self.epi_tile, (None, None))
                gK1 = cute.local_tile(mK1, self.epi_tile, (None, None))
                gV0 = cute.local_tile(mV0, self.epi_tile, (None, None))
                gV1 = cute.local_tile(mV1, self.epi_tile, (None, None))

                sC_grp = cute.group_modes(sC, 0, 2)
                one_layout = cute.make_layout(1)
                bSG_sQ0, bSG_gQ0 = cpasync.tma_partition(
                    tma_atom_q0, 0, one_layout, sC_grp, cute.group_modes(gQ0, 0, 2)
                )
                bSG_sQ1, bSG_gQ1 = cpasync.tma_partition(
                    tma_atom_q1, 0, one_layout, sC_grp, cute.group_modes(gQ1, 0, 2)
                )
                bSG_sK0, bSG_gK0 = cpasync.tma_partition(
                    tma_atom_k0, 0, one_layout, sC_grp, cute.group_modes(gK0, 0, 2)
                )
                bSG_sK1, bSG_gK1 = cpasync.tma_partition(
                    tma_atom_k1, 0, one_layout, sC_grp, cute.group_modes(gK1, 0, 2)
                )
                bSG_sV0, bSG_gV0 = cpasync.tma_partition(
                    tma_atom_v0, 0, one_layout, sC_grp, cute.group_modes(gV0, 0, 2)
                )
                bSG_sV1, bSG_gV1 = cpasync.tma_partition(
                    tma_atom_v1, 0, one_layout, sC_grp, cute.group_modes(gV1, 0, 2)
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
                    out_id = n_t // N_TILES_PER_HALF
                    nl_half = n_t - out_id * N_TILES_PER_HALF
                    region = out_id // 2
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
                            rstd.append(
                                cute.math.rsqrt(ss * F32(1.0 / HEAD_DIM) + F32(EPS), fastmath=True)
                            )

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
                                    a = rOwn[i] * r * sW[wbase + j]
                                    b = xp * r * sW[wbase + pj]
                                    if cutlass.const_expr(j < HALF_ROT):
                                        rOwn[i] = a * rCos[i] - b * rSin[i]
                                    else:
                                        rOwn[i] = a * rCos[i] + b * rSin[i]
                                _store_sub(
                                    tiled_copy_r2s, tRS_rC, tRS_sC, rOwn, (2 * s + h) % C_STAGES
                                )
                                _stage_and_store_u2(
                                    epi_barrier,
                                    is_store_warp,
                                    out_id,
                                    (2 * s + h) % C_STAGES,
                                    cta_m_blk,
                                    nl_half * 8 + h * 4 + s,
                                    self.c_policy,
                                    tma_atom_q0,
                                    bSG_sQ0,
                                    bSG_gQ0,
                                    tma_atom_q1,
                                    bSG_sQ1,
                                    bSG_gQ1,
                                    tma_atom_k0,
                                    bSG_sK0,
                                    bSG_gK0,
                                    tma_atom_k1,
                                    bSG_sK1,
                                    bSG_gK1,
                                    tma_atom_v0,
                                    bSG_sV0,
                                    bSG_gV0,
                                    tma_atom_v1,
                                    bSG_sV1,
                                    bSG_gV1,
                                )

                        for h in cutlass.range_constexpr(2):
                            cute.copy(
                                tiled_copy_t2r,
                                tTR_tAcc[(None, None, None, 0, h * 4 + 3, acc_stage)],
                                rOwn,
                            )
                            _round_bf16(rOwn)
                            r = rstd[h]
                            for i in cutlass.range_constexpr(32):
                                rOwn[i] = rOwn[i] * r * sW[wbase + 96 + i]
                            _store_sub(tiled_copy_r2s, tRS_rC, tRS_sC, rOwn, (6 + h) % C_STAGES)
                            _stage_and_store_u2(
                                epi_barrier,
                                is_store_warp,
                                out_id,
                                (6 + h) % C_STAGES,
                                cta_m_blk,
                                nl_half * 8 + h * 4 + 3,
                                self.c_policy,
                                tma_atom_q0,
                                bSG_sQ0,
                                bSG_gQ0,
                                tma_atom_q1,
                                bSG_sQ1,
                                bSG_gQ1,
                                tma_atom_k0,
                                bSG_sK0,
                                bSG_gK0,
                                tma_atom_k1,
                                bSG_sK1,
                                bSG_gK1,
                                tma_atom_v0,
                                bSG_sV0,
                                bSG_gV0,
                                tma_atom_v1,
                                bSG_sV1,
                                bSG_gV1,
                            )
                    else:
                        for sub in cutlass.range_constexpr(8):
                            cute.copy(
                                tiled_copy_t2r,
                                tTR_tAcc[(None, None, None, 0, sub, acc_stage)],
                                rOwn,
                            )
                            _store_sub(tiled_copy_r2s, tRS_rC, tRS_sC, rOwn, sub % C_STAGES)
                            _stage_and_store_u2(
                                epi_barrier,
                                is_store_warp,
                                out_id,
                                sub % C_STAGES,
                                cta_m_blk,
                                nl_half * 8 + sub,
                                self.c_policy,
                                tma_atom_q0,
                                bSG_sQ0,
                                bSG_gQ0,
                                tma_atom_q1,
                                bSG_sQ1,
                                bSG_gQ1,
                                tma_atom_k0,
                                bSG_sK0,
                                bSG_gK0,
                                tma_atom_k1,
                                bSG_sK1,
                                bSG_gK1,
                                tma_atom_v0,
                                bSG_sV0,
                                bSG_gV0,
                                tma_atom_v1,
                                bSG_sV1,
                                bSG_gV1,
                            )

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

    class FusedQKVNormRopeU2Half:
        """2-rank Ulysses head-split variant computing one 28-head half (42 N-tiles) per launch."""

        def __init__(
            self,
            half_id: int,
            num_ab_stage=AB_STAGES,
            group_m=16,
            max_active_clusters=74,
            cluster_m=2,
        ):
            assert half_id in (0, 1)
            self.half_id = half_id
            self.acc_dtype = F32
            self.cluster_shape_mn = (cluster_m, 1)
            self.cluster_m = cluster_m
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
            total_tiles = num_m_clusters * NUM_HALF_N_TILES

            self.qkv_qk_rope_u2_half_cute_kernel(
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
        def qkv_qk_rope_u2_half_cute_kernel(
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

            gA = cute.local_tile(mA, cute.slice_(self.mma_tiler, (None, 0, None)), (None, None))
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

            if warp_idx < self.mma_warp_id:
                sW[tidx] = mWq[tidx].to(F32)
                sW[tidx + HEAD_DIM] = mWk[tidx].to(F32)

            tmem.allocate(self.num_tmem_alloc_cols)
            tmem.wait_for_alloc()
            tmem_ptr = tmem.retrieve_ptr(self.acc_dtype)
            tCtAcc_base = cute.make_tensor(tmem_ptr, tCtAcc_fake.layout)

            num_m_clusters = (seq_len + self.cluster_tile_m - 1) // self.cluster_tile_m
            pair_in_cluster = block_in_cluster_coord_vmnk[1]
            clc_consumer_state = pipeline.make_pipeline_state(pipeline.PipelineUserType.Consumer, 1)

            if warp_idx == self.tma_warp_id:
                tile = bidx // self.cluster_m
                tile_valid = cutlass.Boolean(True)
                while tile_valid:
                    m_c, n_t_weight, _, _ = _tile_coord_half(
                        tile, num_m_clusters, self.group_m, self.half_id
                    )
                    tAgA_slice = tAgA[(None, m_c * (self.cluster_m // 2) + pair_in_cluster, None)]
                    tBgB_slice = tBgB[(None, n_t_weight, None)]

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

            if warp_idx < self.mma_warp_id:
                tAcc = transform_partitioned_tensor_layout(tCtAcc_base)
                tAcc_epi = cute.flat_divide(tAcc, self.epi_tile)
                tAcc_e16 = cute.flat_divide(tAcc, (128, 16))

                copy_atom_t2r = cute.make_copy_atom(
                    tcgen05.copy.Ld32x32bOp(tcgen05.copy.Repetition.x32), self.acc_dtype
                )
                tiled_copy_t2r = tcgen05.make_tmem_copy(
                    copy_atom_t2r, tAcc_epi[(None, None, 0, 0, 0)]
                )
                thr_copy_t2r = tiled_copy_t2r.get_slice(tidx)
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
                    m_c, _, region, nl_half = _tile_coord_half(
                        tile, num_m_clusters, self.group_m, self.half_id
                    )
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
                            rstd.append(
                                cute.math.rsqrt(ss * F32(1.0 / HEAD_DIM) + F32(EPS), fastmath=True)
                            )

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
                                    nl_half * 8 + h * 4 + s,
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

                        for h in cutlass.range_constexpr(2):
                            cute.copy(
                                tiled_copy_t2r,
                                tTR_tAcc[(None, None, None, 0, h * 4 + 3, acc_stage)],
                                rOwn,
                            )
                            _round_bf16(rOwn)
                            r = rstd[h]
                            for i in cutlass.range_constexpr(32):
                                rOwn[i] = rOwn[i] * r * sW[wbase + 96 + i]
                            _store_sub(tiled_copy_r2s, tRS_rC, tRS_sC, rOwn, (6 + h) % C_STAGES)
                            _stage_and_store(
                                epi_barrier,
                                is_store_warp,
                                region,
                                (6 + h) % C_STAGES,
                                cta_m_blk,
                                nl_half * 8 + h * 4 + 3,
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
                                nl_half * 8 + sub,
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

    class FusedQKVNormRopeU2HalfNorm:
        """Head-split Ulysses-2 QKV kernel with fused in-register Q/K squared-norm certification.

        While staging each BF16-rounded Q/K subtile into SMEM, accumulates the per-head row
        squared L2 norm in registers, masks out padded rows beyond runtime ``valid_rows``,
        maps any nonfinite value (NaN/Inf) to ``+Inf``, reduces across warps in SMEM, and
        updates ``norm_max[region, head]`` (shape ``[2, 28]`` FP32, caller zero-initialized)
        via one uint32-bitcast ``atom.global.max.u32`` per CTA tile.
        """

        def __init__(
            self,
            half_id: int,
            num_ab_stage=AB_STAGES,
            group_m=16,
            max_active_clusters=74,
            cluster_m=2,
        ):
            assert half_id in (0, 1)
            self.half_id = half_id
            self.acc_dtype = F32
            self.cluster_shape_mn = (cluster_m, 1)
            self.cluster_m = cluster_m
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
            norm_max: cute.Tensor,
            valid_rows: cutlass.Int32,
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
            total_tiles = num_m_clusters * NUM_HALF_N_TILES

            self.qkv_qk_rope_u2_half_norm_cute_kernel(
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
                norm_max,
                cluster_layout_vmnk,
                a_smem_layout_staged,
                b_smem_layout_staged,
                c_smem_layout_staged,
                seq_len,
                valid_rows,
            ).launch(
                grid=(self.cluster_m * total_tiles, 1, 1),
                block=[self.threads_per_cta, 1, 1],
                cluster=(*self.cluster_shape_mn, 1),
                stream=stream,
            )

        @cute.kernel
        def qkv_qk_rope_u2_half_norm_cute_kernel(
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
            mNormMax: cute.Tensor,
            cluster_layout_vmnk: cute.Layout,
            a_smem_layout_staged: cute.ComposedLayout,
            b_smem_layout_staged: cute.ComposedLayout,
            c_smem_layout_staged: cute.ComposedLayout,
            seq_len: cutlass.Int32,
            valid_rows: cutlass.Int32,
        ):
            # Compute global base address once at entry so SSA value dominates all regions.
            norm_base_addr = mNormMax.iterator.toint()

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
            sNormMax = smem.allocate_tensor(
                element_type=F32, layout=cute.make_layout((2, 4)), byte_alignment=16
            )

            a_full_mcast_mask = cpasync.create_tma_multicast_mask(
                cluster_layout_vmnk, block_in_cluster_coord_vmnk, mcast_mode=2
            )
            b_full_mcast_mask = cpasync.create_tma_multicast_mask(
                cluster_layout_vmnk, block_in_cluster_coord_vmnk, mcast_mode=1
            )

            gA = cute.local_tile(mA, cute.slice_(self.mma_tiler, (None, 0, None)), (None, None))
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

            if warp_idx < self.mma_warp_id:
                sW[tidx] = mWq[tidx].to(F32)
                sW[tidx + HEAD_DIM] = mWk[tidx].to(F32)

            tmem.allocate(self.num_tmem_alloc_cols)
            tmem.wait_for_alloc()
            tmem_ptr = tmem.retrieve_ptr(self.acc_dtype)
            tCtAcc_base = cute.make_tensor(tmem_ptr, tCtAcc_fake.layout)

            num_m_clusters = (seq_len + self.cluster_tile_m - 1) // self.cluster_tile_m
            pair_in_cluster = block_in_cluster_coord_vmnk[1]
            clc_consumer_state = pipeline.make_pipeline_state(pipeline.PipelineUserType.Consumer, 1)

            if warp_idx == self.tma_warp_id:
                tile = bidx // self.cluster_m
                tile_valid = cutlass.Boolean(True)
                while tile_valid:
                    m_c, n_t_weight, _, _ = _tile_coord_half(
                        tile, num_m_clusters, self.group_m, self.half_id
                    )
                    tAgA_slice = tAgA[(None, m_c * (self.cluster_m // 2) + pair_in_cluster, None)]
                    tBgB_slice = tBgB[(None, n_t_weight, None)]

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

            if warp_idx < self.mma_warp_id:
                tAcc = transform_partitioned_tensor_layout(tCtAcc_base)
                tAcc_epi = cute.flat_divide(tAcc, self.epi_tile)
                tAcc_e16 = cute.flat_divide(tAcc, (128, 16))

                copy_atom_t2r = cute.make_copy_atom(
                    tcgen05.copy.Ld32x32bOp(tcgen05.copy.Repetition.x32), self.acc_dtype
                )
                tiled_copy_t2r = tcgen05.make_tmem_copy(
                    copy_atom_t2r, tAcc_epi[(None, None, 0, 0, 0)]
                )
                thr_copy_t2r = tiled_copy_t2r.get_slice(tidx)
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
                    m_c, _, region, nl_half = _tile_coord_half(
                        tile, num_m_clusters, self.group_m, self.half_id
                    )
                    cta_m_blk = (
                        m_c * (self.cluster_m // 2) + pair_in_cluster
                    ) * 2 + mma_tile_coord_v
                    row_actual = cta_m_blk * 128 + tidx
                    row_ld = cutlass.min(row_actual, seq_len - 1)
                    acc_stage = acc_consumer_state.index

                    acc_pipeline.consumer_wait(acc_consumer_state)
                    if region != 2:
                        wbase = region * HEAD_DIM
                        cos_v = cute.logical_divide(mCos[(row_ld, None)], cute.make_layout(32))
                        sin_v = cute.logical_divide(mSin[(row_ld, None)], cute.make_layout(32))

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
                            rstd.append(
                                cute.math.rsqrt(ss * F32(1.0 / HEAD_DIM) + F32(EPS), fastmath=True)
                            )

                        cert_lanes = cute.make_rmem_tensor((2, 8), F32)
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
                                    a = rOwn[i] * r * sW[wbase + j]
                                    b = xp * r * sW[wbase + pj]
                                    if cutlass.const_expr(j < HALF_ROT):
                                        rOwn[i] = a * rCos[i] - b * rSin[i]
                                    else:
                                        rOwn[i] = a * rCos[i] + b * rSin[i]
                                for part in cutlass.range_constexpr(2):
                                    cert_lanes[h, 2 * s + part] = _cert_lane16_from_output(
                                        rOwn, 16 * part
                                    )
                                _store_sub(
                                    tiled_copy_r2s, tRS_rC, tRS_sC, rOwn, (2 * s + h) % C_STAGES
                                )
                                _stage_and_store(
                                    epi_barrier,
                                    is_store_warp,
                                    region,
                                    (2 * s + h) % C_STAGES,
                                    cta_m_blk,
                                    nl_half * 8 + h * 4 + s,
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

                        for h in cutlass.range_constexpr(2):
                            cute.copy(
                                tiled_copy_t2r,
                                tTR_tAcc[(None, None, None, 0, h * 4 + 3, acc_stage)],
                                rOwn,
                            )
                            _round_bf16(rOwn)
                            r = rstd[h]
                            for i in cutlass.range_constexpr(32):
                                rOwn[i] = rOwn[i] * r * sW[wbase + 96 + i]
                            for part in cutlass.range_constexpr(2):
                                cert_lanes[h, 6 + part] = _cert_lane16_from_output(rOwn, 16 * part)
                            _store_sub(tiled_copy_r2s, tRS_rC, tRS_sC, rOwn, (6 + h) % C_STAGES)
                            _stage_and_store(
                                epi_barrier,
                                is_store_warp,
                                region,
                                (6 + h) % C_STAGES,
                                cta_m_blk,
                                nl_half * 8 + h * 4 + 3,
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

                        q_ss0 = _cert_reduce8_like_scan(cert_lanes, 0)
                        q_ss1 = _cert_reduce8_like_scan(cert_lanes, 1)
                        # Mask padded/OOB rows and guard NaN/Inf -> +Inf before warp reduction.
                        if row_actual >= valid_rows:
                            q_ss0 = F32(0.0)
                            q_ss1 = F32(0.0)
                        else:
                            if not (q_ss0 < F32.inf):
                                q_ss0 = F32.inf
                            if not (q_ss1 < F32.inf):
                                q_ss1 = F32.inf

                        q_ss0 = cute.arch.warp_reduction(q_ss0, cute.arch.fmax)
                        q_ss1 = cute.arch.warp_reduction(q_ss1, cute.arch.fmax)
                        lane_idx = tidx % 32
                        if lane_idx == 0:
                            sNormMax[0, warp_idx] = q_ss0
                            sNormMax[1, warp_idx] = q_ss1
                        epi_barrier.arrive_and_wait()
                        if is_store_warp and lane_idx < 2:
                            m0 = cute.arch.fmax(sNormMax[lane_idx, 0], sNormMax[lane_idx, 1])
                            m1 = cute.arch.fmax(sNormMax[lane_idx, 2], sNormMax[lane_idx, 3])
                            cta_max = cute.arch.fmax(cute.arch.fmax(m0, m1), F32(0.0))
                            if cta_max > F32(0.0):
                                head_idx = nl_half * 2 + lane_idx
                                elem_off = cutlass.Int64(region * HALF_HEADS + head_idx)
                                _atomic_max_nonneg_f32(
                                    norm_base_addr + elem_off * cutlass.Int64(4), cta_max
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
                                nl_half * 8 + sub,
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

    class FusedQKVNormRopeU2PeerFirst:
        """Single-launch 2-rank Ulysses kernel with peer-first N-tile ordering for direct-peer TMA."""

        def __init__(
            self,
            peer_half: int,
            split_heads: int = HALF_HEADS,
            num_ab_stage=AB_STAGES,
            group_m=16,
            max_active_clusters=74,
            cluster_m=2,
        ):
            assert peer_half in (0, 1)
            assert 1 <= split_heads < NUM_HEADS
            self.peer_half = peer_half
            self.split_heads = split_heads
            self.acc_dtype = F32
            self.cluster_shape_mn = (cluster_m, 1)
            self.cluster_m = cluster_m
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
            q0_out: cute.Tensor,
            q1_out: cute.Tensor,
            k0_out: cute.Tensor,
            k1_out: cute.Tensor,
            v0_out: cute.Tensor,
            v1_out: cute.Tensor,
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
            tma_atom_q0, tma_tensor_q0 = cpasync.make_tiled_tma_atom(
                cpasync.CopyBulkTensorTileS2GOp(), q0_out, epi_smem_layout, self.epi_tile
            )
            tma_atom_q1, tma_tensor_q1 = cpasync.make_tiled_tma_atom(
                cpasync.CopyBulkTensorTileS2GOp(), q1_out, epi_smem_layout, self.epi_tile
            )
            tma_atom_k0, tma_tensor_k0 = cpasync.make_tiled_tma_atom(
                cpasync.CopyBulkTensorTileS2GOp(), k0_out, epi_smem_layout, self.epi_tile
            )
            tma_atom_k1, tma_tensor_k1 = cpasync.make_tiled_tma_atom(
                cpasync.CopyBulkTensorTileS2GOp(), k1_out, epi_smem_layout, self.epi_tile
            )
            tma_atom_v0, tma_tensor_v0 = cpasync.make_tiled_tma_atom(
                cpasync.CopyBulkTensorTileS2GOp(), v0_out, epi_smem_layout, self.epi_tile
            )
            tma_atom_v1, tma_tensor_v1 = cpasync.make_tiled_tma_atom(
                cpasync.CopyBulkTensorTileS2GOp(), v1_out, epi_smem_layout, self.epi_tile
            )

            seq_len = x.shape[0]
            num_m_clusters = (seq_len + self.cluster_tile_m - 1) // self.cluster_tile_m
            total_tiles = num_m_clusters * NUM_N_TILES

            self.qkv_qk_rope_u2_peer_first_cute_kernel(
                tiled_mma,
                tma_atom_a,
                tma_tensor_a,
                tma_atom_b,
                tma_tensor_b,
                tma_atom_q0,
                tma_tensor_q0,
                tma_atom_q1,
                tma_tensor_q1,
                tma_atom_k0,
                tma_tensor_k0,
                tma_atom_k1,
                tma_tensor_k1,
                tma_atom_v0,
                tma_tensor_v0,
                tma_atom_v1,
                tma_tensor_v1,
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
        def qkv_qk_rope_u2_peer_first_cute_kernel(
            self,
            tiled_mma: cute.TiledMma,
            tma_atom_a: cute.CopyAtom,
            mA: cute.Tensor,
            tma_atom_b: cute.CopyAtom,
            mB: cute.Tensor,
            tma_atom_q0: cute.CopyAtom,
            mQ0: cute.Tensor,
            tma_atom_q1: cute.CopyAtom,
            mQ1: cute.Tensor,
            tma_atom_k0: cute.CopyAtom,
            mK0: cute.Tensor,
            tma_atom_k1: cute.CopyAtom,
            mK1: cute.Tensor,
            tma_atom_v0: cute.CopyAtom,
            mV0: cute.Tensor,
            tma_atom_v1: cute.CopyAtom,
            mV1: cute.Tensor,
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
                cpasync.prefetch_descriptor(tma_atom_q0)
                cpasync.prefetch_descriptor(tma_atom_q1)
                cpasync.prefetch_descriptor(tma_atom_k0)
                cpasync.prefetch_descriptor(tma_atom_k1)
                cpasync.prefetch_descriptor(tma_atom_v0)
                cpasync.prefetch_descriptor(tma_atom_v1)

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

            gA = cute.local_tile(mA, cute.slice_(self.mma_tiler, (None, 0, None)), (None, None))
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

            if warp_idx < self.mma_warp_id:
                sW[tidx] = mWq[tidx].to(F32)
                sW[tidx + HEAD_DIM] = mWk[tidx].to(F32)

            tmem.allocate(self.num_tmem_alloc_cols)
            tmem.wait_for_alloc()
            tmem_ptr = tmem.retrieve_ptr(self.acc_dtype)
            tCtAcc_base = cute.make_tensor(tmem_ptr, tCtAcc_fake.layout)

            num_m_clusters = (seq_len + self.cluster_tile_m - 1) // self.cluster_tile_m
            pair_in_cluster = block_in_cluster_coord_vmnk[1]
            clc_consumer_state = pipeline.make_pipeline_state(pipeline.PipelineUserType.Consumer, 1)

            if warp_idx == self.tma_warp_id:
                tile = bidx // self.cluster_m
                tile_valid = cutlass.Boolean(True)
                while tile_valid:
                    m_c, n_t = _tile_coord_peer_first(
                        tile, num_m_clusters, self.group_m, self.peer_half, self.split_heads
                    )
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

            if warp_idx < self.mma_warp_id:
                tAcc = transform_partitioned_tensor_layout(tCtAcc_base)
                tAcc_epi = cute.flat_divide(tAcc, self.epi_tile)
                tAcc_e16 = cute.flat_divide(tAcc, (128, 16))

                copy_atom_t2r = cute.make_copy_atom(
                    tcgen05.copy.Ld32x32bOp(tcgen05.copy.Repetition.x32), self.acc_dtype
                )
                tiled_copy_t2r = tcgen05.make_tmem_copy(
                    copy_atom_t2r, tAcc_epi[(None, None, 0, 0, 0)]
                )
                thr_copy_t2r = tiled_copy_t2r.get_slice(tidx)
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

                gQ0 = cute.local_tile(mQ0, self.epi_tile, (None, None))
                gQ1 = cute.local_tile(mQ1, self.epi_tile, (None, None))
                gK0 = cute.local_tile(mK0, self.epi_tile, (None, None))
                gK1 = cute.local_tile(mK1, self.epi_tile, (None, None))
                gV0 = cute.local_tile(mV0, self.epi_tile, (None, None))
                gV1 = cute.local_tile(mV1, self.epi_tile, (None, None))

                sC_grp = cute.group_modes(sC, 0, 2)
                one_layout = cute.make_layout(1)
                bSG_sQ0, bSG_gQ0 = cpasync.tma_partition(
                    tma_atom_q0, 0, one_layout, sC_grp, cute.group_modes(gQ0, 0, 2)
                )
                bSG_sQ1, bSG_gQ1 = cpasync.tma_partition(
                    tma_atom_q1, 0, one_layout, sC_grp, cute.group_modes(gQ1, 0, 2)
                )
                bSG_sK0, bSG_gK0 = cpasync.tma_partition(
                    tma_atom_k0, 0, one_layout, sC_grp, cute.group_modes(gK0, 0, 2)
                )
                bSG_sK1, bSG_gK1 = cpasync.tma_partition(
                    tma_atom_k1, 0, one_layout, sC_grp, cute.group_modes(gK1, 0, 2)
                )
                bSG_sV0, bSG_gV0 = cpasync.tma_partition(
                    tma_atom_v0, 0, one_layout, sC_grp, cute.group_modes(gV0, 0, 2)
                )
                bSG_sV1, bSG_gV1 = cpasync.tma_partition(
                    tma_atom_v1, 0, one_layout, sC_grp, cute.group_modes(gV1, 0, 2)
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
                    m_c, n_t = _tile_coord_peer_first(
                        tile, num_m_clusters, self.group_m, self.peer_half, self.split_heads
                    )
                    region = n_t // N_TILES_PER_REGION
                    nt_r = n_t - region * N_TILES_PER_REGION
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
                            rstd.append(
                                cute.math.rsqrt(ss * F32(1.0 / HEAD_DIM) + F32(EPS), fastmath=True)
                            )

                        for s in cutlass.range_constexpr(3):
                            cute.autovec_copy(cos_v[(None, s)], rCos)
                            cute.autovec_copy(sin_v[(None, s)], rSin)
                            for h in cutlass.range_constexpr(2):
                                global_h = nt_r * 2 + h
                                is_h1 = cutlass.Int32(global_h >= self.split_heads)
                                out_id_h = region * 2 + is_h1
                                local_h = global_h - is_h1 * self.split_heads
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
                                    a = rOwn[i] * r * sW[wbase + j]
                                    b = xp * r * sW[wbase + pj]
                                    if cutlass.const_expr(j < HALF_ROT):
                                        rOwn[i] = a * rCos[i] - b * rSin[i]
                                    else:
                                        rOwn[i] = a * rCos[i] + b * rSin[i]
                                _store_sub(
                                    tiled_copy_r2s, tRS_rC, tRS_sC, rOwn, (2 * s + h) % C_STAGES
                                )
                                _stage_and_store_u2(
                                    epi_barrier,
                                    is_store_warp,
                                    out_id_h,
                                    (2 * s + h) % C_STAGES,
                                    cta_m_blk,
                                    local_h * 4 + s,
                                    self.c_policy,
                                    tma_atom_q0,
                                    bSG_sQ0,
                                    bSG_gQ0,
                                    tma_atom_q1,
                                    bSG_sQ1,
                                    bSG_gQ1,
                                    tma_atom_k0,
                                    bSG_sK0,
                                    bSG_gK0,
                                    tma_atom_k1,
                                    bSG_sK1,
                                    bSG_gK1,
                                    tma_atom_v0,
                                    bSG_sV0,
                                    bSG_gV0,
                                    tma_atom_v1,
                                    bSG_sV1,
                                    bSG_gV1,
                                )

                        for h in cutlass.range_constexpr(2):
                            global_h = nt_r * 2 + h
                            is_h1 = cutlass.Int32(global_h >= self.split_heads)
                            out_id_h = region * 2 + is_h1
                            local_h = global_h - is_h1 * self.split_heads
                            cute.copy(
                                tiled_copy_t2r,
                                tTR_tAcc[(None, None, None, 0, h * 4 + 3, acc_stage)],
                                rOwn,
                            )
                            _round_bf16(rOwn)
                            r = rstd[h]
                            for i in cutlass.range_constexpr(32):
                                rOwn[i] = rOwn[i] * r * sW[wbase + 96 + i]
                            _store_sub(tiled_copy_r2s, tRS_rC, tRS_sC, rOwn, (6 + h) % C_STAGES)
                            _stage_and_store_u2(
                                epi_barrier,
                                is_store_warp,
                                out_id_h,
                                (6 + h) % C_STAGES,
                                cta_m_blk,
                                local_h * 4 + 3,
                                self.c_policy,
                                tma_atom_q0,
                                bSG_sQ0,
                                bSG_gQ0,
                                tma_atom_q1,
                                bSG_sQ1,
                                bSG_gQ1,
                                tma_atom_k0,
                                bSG_sK0,
                                bSG_gK0,
                                tma_atom_k1,
                                bSG_sK1,
                                bSG_gK1,
                                tma_atom_v0,
                                bSG_sV0,
                                bSG_gV0,
                                tma_atom_v1,
                                bSG_sV1,
                                bSG_gV1,
                            )
                    else:
                        for h in cutlass.range_constexpr(2):
                            global_h = nt_r * 2 + h
                            is_h1 = cutlass.Int32(global_h >= self.split_heads)
                            out_id_h = region * 2 + is_h1
                            local_h = global_h - is_h1 * self.split_heads
                            for s in cutlass.range_constexpr(4):
                                sub = h * 4 + s
                                cute.copy(
                                    tiled_copy_t2r,
                                    tTR_tAcc[(None, None, None, 0, sub, acc_stage)],
                                    rOwn,
                                )
                                _store_sub(tiled_copy_r2s, tRS_rC, tRS_sC, rOwn, sub % C_STAGES)
                                _stage_and_store_u2(
                                    epi_barrier,
                                    is_store_warp,
                                    out_id_h,
                                    sub % C_STAGES,
                                    cta_m_blk,
                                    local_h * 4 + s,
                                    self.c_policy,
                                    tma_atom_q0,
                                    bSG_sQ0,
                                    bSG_gQ0,
                                    tma_atom_q1,
                                    bSG_sQ1,
                                    bSG_gQ1,
                                    tma_atom_k0,
                                    bSG_sK0,
                                    bSG_gK0,
                                    tma_atom_k1,
                                    bSG_sK1,
                                    bSG_gK1,
                                    tma_atom_v0,
                                    bSG_sV0,
                                    bSG_gV0,
                                    tma_atom_v1,
                                    bSG_sV1,
                                    bSG_gV1,
                                )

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

    class FusedQKVNormRopeU2PeerFirstNorm:
        """Single-launch direct-peer TMA Ulysses-2 QKV kernel + fused in-register Q/K norm max."""

        def __init__(
            self,
            peer_half: int,
            split_heads: int = HALF_HEADS,
            norm_stride: int = HALF_HEADS,
            num_ab_stage=AB_STAGES,
            group_m=16,
            max_active_clusters=74,
            cluster_m=2,
        ):
            assert peer_half in (0, 1)
            assert 1 <= split_heads < NUM_HEADS
            assert norm_stride >= max(split_heads, NUM_HEADS - split_heads)
            self.peer_half = peer_half
            self.split_heads = split_heads
            self.norm_stride = norm_stride
            self.acc_dtype = F32
            self.cluster_shape_mn = (cluster_m, 1)
            self.cluster_m = cluster_m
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
            q0_out: cute.Tensor,
            q1_out: cute.Tensor,
            k0_out: cute.Tensor,
            k1_out: cute.Tensor,
            v0_out: cute.Tensor,
            v1_out: cute.Tensor,
            norm_local: cute.Tensor,
            norm_send: cute.Tensor,
            valid_rows: cutlass.Int32,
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
            tma_atom_q0, tma_tensor_q0 = cpasync.make_tiled_tma_atom(
                cpasync.CopyBulkTensorTileS2GOp(), q0_out, epi_smem_layout, self.epi_tile
            )
            tma_atom_q1, tma_tensor_q1 = cpasync.make_tiled_tma_atom(
                cpasync.CopyBulkTensorTileS2GOp(), q1_out, epi_smem_layout, self.epi_tile
            )
            tma_atom_k0, tma_tensor_k0 = cpasync.make_tiled_tma_atom(
                cpasync.CopyBulkTensorTileS2GOp(), k0_out, epi_smem_layout, self.epi_tile
            )
            tma_atom_k1, tma_tensor_k1 = cpasync.make_tiled_tma_atom(
                cpasync.CopyBulkTensorTileS2GOp(), k1_out, epi_smem_layout, self.epi_tile
            )
            tma_atom_v0, tma_tensor_v0 = cpasync.make_tiled_tma_atom(
                cpasync.CopyBulkTensorTileS2GOp(), v0_out, epi_smem_layout, self.epi_tile
            )
            tma_atom_v1, tma_tensor_v1 = cpasync.make_tiled_tma_atom(
                cpasync.CopyBulkTensorTileS2GOp(), v1_out, epi_smem_layout, self.epi_tile
            )

            seq_len = x.shape[0]
            num_m_clusters = (seq_len + self.cluster_tile_m - 1) // self.cluster_tile_m
            total_tiles = num_m_clusters * NUM_N_TILES

            self.qkv_qk_rope_u2_peer_first_norm_cute_kernel(
                tiled_mma,
                tma_atom_a,
                tma_tensor_a,
                tma_atom_b,
                tma_tensor_b,
                tma_atom_q0,
                tma_tensor_q0,
                tma_atom_q1,
                tma_tensor_q1,
                tma_atom_k0,
                tma_tensor_k0,
                tma_atom_k1,
                tma_tensor_k1,
                tma_atom_v0,
                tma_tensor_v0,
                tma_atom_v1,
                tma_tensor_v1,
                wq,
                wk,
                cos,
                sin,
                norm_local,
                norm_send,
                cluster_layout_vmnk,
                a_smem_layout_staged,
                b_smem_layout_staged,
                c_smem_layout_staged,
                seq_len,
                valid_rows,
            ).launch(
                grid=(self.cluster_m * total_tiles, 1, 1),
                block=[self.threads_per_cta, 1, 1],
                cluster=(*self.cluster_shape_mn, 1),
                stream=stream,
            )

        @cute.kernel
        def qkv_qk_rope_u2_peer_first_norm_cute_kernel(
            self,
            tiled_mma: cute.TiledMma,
            tma_atom_a: cute.CopyAtom,
            mA: cute.Tensor,
            tma_atom_b: cute.CopyAtom,
            mB: cute.Tensor,
            tma_atom_q0: cute.CopyAtom,
            mQ0: cute.Tensor,
            tma_atom_q1: cute.CopyAtom,
            mQ1: cute.Tensor,
            tma_atom_k0: cute.CopyAtom,
            mK0: cute.Tensor,
            tma_atom_k1: cute.CopyAtom,
            mK1: cute.Tensor,
            tma_atom_v0: cute.CopyAtom,
            mV0: cute.Tensor,
            tma_atom_v1: cute.CopyAtom,
            mV1: cute.Tensor,
            mWq: cute.Tensor,
            mWk: cute.Tensor,
            mCos: cute.Tensor,
            mSin: cute.Tensor,
            mNormLocal: cute.Tensor,
            mNormSend: cute.Tensor,
            cluster_layout_vmnk: cute.Layout,
            a_smem_layout_staged: cute.ComposedLayout,
            b_smem_layout_staged: cute.ComposedLayout,
            c_smem_layout_staged: cute.ComposedLayout,
            seq_len: cutlass.Int32,
            valid_rows: cutlass.Int32,
        ):
            warp_idx = cute.arch.warp_idx()
            warp_idx = cute.arch.make_warp_uniform(warp_idx)

            if warp_idx == self.tma_warp_id:
                cpasync.prefetch_descriptor(tma_atom_a)
                cpasync.prefetch_descriptor(tma_atom_b)
                cpasync.prefetch_descriptor(tma_atom_q0)
                cpasync.prefetch_descriptor(tma_atom_q1)
                cpasync.prefetch_descriptor(tma_atom_k0)
                cpasync.prefetch_descriptor(tma_atom_k1)
                cpasync.prefetch_descriptor(tma_atom_v0)
                cpasync.prefetch_descriptor(tma_atom_v1)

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
            sNormMax = smem.allocate_tensor(
                element_type=F32, layout=cute.make_layout((2, 4)), byte_alignment=16
            )

            a_full_mcast_mask = cpasync.create_tma_multicast_mask(
                cluster_layout_vmnk, block_in_cluster_coord_vmnk, mcast_mode=2
            )
            b_full_mcast_mask = cpasync.create_tma_multicast_mask(
                cluster_layout_vmnk, block_in_cluster_coord_vmnk, mcast_mode=1
            )

            gA = cute.local_tile(mA, cute.slice_(self.mma_tiler, (None, 0, None)), (None, None))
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

            if warp_idx < self.mma_warp_id:
                sW[tidx] = mWq[tidx].to(F32)
                sW[tidx + HEAD_DIM] = mWk[tidx].to(F32)

            tmem.allocate(self.num_tmem_alloc_cols)
            tmem.wait_for_alloc()
            tmem_ptr = tmem.retrieve_ptr(self.acc_dtype)
            tCtAcc_base = cute.make_tensor(tmem_ptr, tCtAcc_fake.layout)

            num_m_clusters = (seq_len + self.cluster_tile_m - 1) // self.cluster_tile_m
            pair_in_cluster = block_in_cluster_coord_vmnk[1]
            clc_consumer_state = pipeline.make_pipeline_state(pipeline.PipelineUserType.Consumer, 1)
            norm_local_addr = mNormLocal.iterator.toint().to(cutlass.Int64)
            norm_send_addr = mNormSend.iterator.toint().to(cutlass.Int64)

            if warp_idx == self.tma_warp_id:
                tile = bidx // self.cluster_m
                tile_valid = cutlass.Boolean(True)
                while tile_valid:
                    m_c, n_t = _tile_coord_peer_first(
                        tile, num_m_clusters, self.group_m, self.peer_half, self.split_heads
                    )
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

            if warp_idx < self.mma_warp_id:
                tAcc = transform_partitioned_tensor_layout(tCtAcc_base)
                tAcc_epi = cute.flat_divide(tAcc, self.epi_tile)
                tAcc_e16 = cute.flat_divide(tAcc, (128, 16))

                copy_atom_t2r = cute.make_copy_atom(
                    tcgen05.copy.Ld32x32bOp(tcgen05.copy.Repetition.x32), self.acc_dtype
                )
                tiled_copy_t2r = tcgen05.make_tmem_copy(
                    copy_atom_t2r, tAcc_epi[(None, None, 0, 0, 0)]
                )
                thr_copy_t2r = tiled_copy_t2r.get_slice(tidx)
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

                gQ0 = cute.local_tile(mQ0, self.epi_tile, (None, None))
                gQ1 = cute.local_tile(mQ1, self.epi_tile, (None, None))
                gK0 = cute.local_tile(mK0, self.epi_tile, (None, None))
                gK1 = cute.local_tile(mK1, self.epi_tile, (None, None))
                gV0 = cute.local_tile(mV0, self.epi_tile, (None, None))
                gV1 = cute.local_tile(mV1, self.epi_tile, (None, None))

                sC_grp = cute.group_modes(sC, 0, 2)
                one_layout = cute.make_layout(1)
                bSG_sQ0, bSG_gQ0 = cpasync.tma_partition(
                    tma_atom_q0, 0, one_layout, sC_grp, cute.group_modes(gQ0, 0, 2)
                )
                bSG_sQ1, bSG_gQ1 = cpasync.tma_partition(
                    tma_atom_q1, 0, one_layout, sC_grp, cute.group_modes(gQ1, 0, 2)
                )
                bSG_sK0, bSG_gK0 = cpasync.tma_partition(
                    tma_atom_k0, 0, one_layout, sC_grp, cute.group_modes(gK0, 0, 2)
                )
                bSG_sK1, bSG_gK1 = cpasync.tma_partition(
                    tma_atom_k1, 0, one_layout, sC_grp, cute.group_modes(gK1, 0, 2)
                )
                bSG_sV0, bSG_gV0 = cpasync.tma_partition(
                    tma_atom_v0, 0, one_layout, sC_grp, cute.group_modes(gV0, 0, 2)
                )
                bSG_sV1, bSG_gV1 = cpasync.tma_partition(
                    tma_atom_v1, 0, one_layout, sC_grp, cute.group_modes(gV1, 0, 2)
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
                    m_c, n_t = _tile_coord_peer_first(
                        tile, num_m_clusters, self.group_m, self.peer_half, self.split_heads
                    )
                    region = n_t // N_TILES_PER_REGION
                    nt_r = n_t - region * N_TILES_PER_REGION
                    cta_m_blk = (
                        m_c * (self.cluster_m // 2) + pair_in_cluster
                    ) * 2 + mma_tile_coord_v
                    row_actual = cta_m_blk * 128 + tidx
                    row_ld = cutlass.min(row_actual, seq_len - 1)
                    acc_stage = acc_consumer_state.index

                    acc_pipeline.consumer_wait(acc_consumer_state)
                    if region != 2:
                        wbase = region * HEAD_DIM
                        cos_v = cute.logical_divide(mCos[(row_ld, None)], cute.make_layout(32))
                        sin_v = cute.logical_divide(mSin[(row_ld, None)], cute.make_layout(32))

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
                            rstd.append(
                                cute.math.rsqrt(ss * F32(1.0 / HEAD_DIM) + F32(EPS), fastmath=True)
                            )

                        cert_lanes = cute.make_rmem_tensor((2, 8), F32)
                        for s in cutlass.range_constexpr(3):
                            cute.autovec_copy(cos_v[(None, s)], rCos)
                            cute.autovec_copy(sin_v[(None, s)], rSin)
                            for h in cutlass.range_constexpr(2):
                                global_h = nt_r * 2 + h
                                is_h1 = cutlass.Int32(global_h >= self.split_heads)
                                out_id_h = region * 2 + is_h1
                                local_h = global_h - is_h1 * self.split_heads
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
                                    a = rOwn[i] * r * sW[wbase + j]
                                    b = xp * r * sW[wbase + pj]
                                    if cutlass.const_expr(j < HALF_ROT):
                                        rOwn[i] = a * rCos[i] - b * rSin[i]
                                    else:
                                        rOwn[i] = a * rCos[i] + b * rSin[i]
                                for part in cutlass.range_constexpr(2):
                                    cert_lanes[h, 2 * s + part] = _cert_lane16_from_output(
                                        rOwn, 16 * part
                                    )
                                _store_sub(
                                    tiled_copy_r2s, tRS_rC, tRS_sC, rOwn, (2 * s + h) % C_STAGES
                                )
                                _stage_and_store_u2(
                                    epi_barrier,
                                    is_store_warp,
                                    out_id_h,
                                    (2 * s + h) % C_STAGES,
                                    cta_m_blk,
                                    local_h * 4 + s,
                                    self.c_policy,
                                    tma_atom_q0,
                                    bSG_sQ0,
                                    bSG_gQ0,
                                    tma_atom_q1,
                                    bSG_sQ1,
                                    bSG_gQ1,
                                    tma_atom_k0,
                                    bSG_sK0,
                                    bSG_gK0,
                                    tma_atom_k1,
                                    bSG_sK1,
                                    bSG_gK1,
                                    tma_atom_v0,
                                    bSG_sV0,
                                    bSG_gV0,
                                    tma_atom_v1,
                                    bSG_sV1,
                                    bSG_gV1,
                                )

                        for h in cutlass.range_constexpr(2):
                            global_h = nt_r * 2 + h
                            is_h1 = cutlass.Int32(global_h >= self.split_heads)
                            out_id_h = region * 2 + is_h1
                            local_h = global_h - is_h1 * self.split_heads
                            cute.copy(
                                tiled_copy_t2r,
                                tTR_tAcc[(None, None, None, 0, h * 4 + 3, acc_stage)],
                                rOwn,
                            )
                            _round_bf16(rOwn)
                            r = rstd[h]
                            for i in cutlass.range_constexpr(32):
                                rOwn[i] = rOwn[i] * r * sW[wbase + 96 + i]
                            for part in cutlass.range_constexpr(2):
                                cert_lanes[h, 6 + part] = _cert_lane16_from_output(rOwn, 16 * part)
                            _store_sub(tiled_copy_r2s, tRS_rC, tRS_sC, rOwn, (6 + h) % C_STAGES)
                            _stage_and_store_u2(
                                epi_barrier,
                                is_store_warp,
                                out_id_h,
                                (6 + h) % C_STAGES,
                                cta_m_blk,
                                local_h * 4 + 3,
                                self.c_policy,
                                tma_atom_q0,
                                bSG_sQ0,
                                bSG_gQ0,
                                tma_atom_q1,
                                bSG_sQ1,
                                bSG_gQ1,
                                tma_atom_k0,
                                bSG_sK0,
                                bSG_gK0,
                                tma_atom_k1,
                                bSG_sK1,
                                bSG_gK1,
                                tma_atom_v0,
                                bSG_sV0,
                                bSG_gV0,
                                tma_atom_v1,
                                bSG_sV1,
                                bSG_gV1,
                            )

                        q_ss0 = _cert_reduce8_like_scan(cert_lanes, 0)
                        q_ss1 = _cert_reduce8_like_scan(cert_lanes, 1)
                        # Mask padded/OOB rows and guard NaN/Inf -> +Inf before warp reduction.
                        if row_actual >= valid_rows:
                            q_ss0 = F32(0.0)
                            q_ss1 = F32(0.0)
                        else:
                            if not (q_ss0 < F32.inf):
                                q_ss0 = F32.inf
                            if not (q_ss1 < F32.inf):
                                q_ss1 = F32.inf

                        q_ss0 = cute.arch.warp_reduction(q_ss0, cute.arch.fmax)
                        q_ss1 = cute.arch.warp_reduction(q_ss1, cute.arch.fmax)
                        lane_idx = tidx % 32
                        if lane_idx == 0:
                            sNormMax[0, warp_idx] = q_ss0
                            sNormMax[1, warp_idx] = q_ss1
                        epi_barrier.arrive_and_wait()
                        if is_store_warp and lane_idx < 2:
                            m0 = cute.arch.fmax(sNormMax[lane_idx, 0], sNormMax[lane_idx, 1])
                            m1 = cute.arch.fmax(sNormMax[lane_idx, 2], sNormMax[lane_idx, 3])
                            cta_max = cute.arch.fmax(cute.arch.fmax(m0, m1), F32(0.0))
                            if cta_max > F32(0.0):
                                global_h = nt_r * 2 + lane_idx
                                h_half = cutlass.Int32(global_h >= self.split_heads)
                                local_h = global_h - h_half * self.split_heads
                                elem_off = cutlass.Int64(region * self.norm_stride + local_h)
                                if h_half == self.peer_half:
                                    _atomic_max_nonneg_f32(
                                        norm_send_addr + elem_off * cutlass.Int64(4), cta_max
                                    )
                                else:
                                    _atomic_max_nonneg_f32(
                                        norm_local_addr + elem_off * cutlass.Int64(4), cta_max
                                    )
                    else:
                        for h in cutlass.range_constexpr(2):
                            global_h = nt_r * 2 + h
                            is_h1 = cutlass.Int32(global_h >= self.split_heads)
                            out_id_h = region * 2 + is_h1
                            local_h = global_h - is_h1 * self.split_heads
                            for s in cutlass.range_constexpr(4):
                                sub = h * 4 + s
                                cute.copy(
                                    tiled_copy_t2r,
                                    tTR_tAcc[(None, None, None, 0, sub, acc_stage)],
                                    rOwn,
                                )
                                _store_sub(tiled_copy_r2s, tRS_rC, tRS_sC, rOwn, sub % C_STAGES)
                                _stage_and_store_u2(
                                    epi_barrier,
                                    is_store_warp,
                                    out_id_h,
                                    sub % C_STAGES,
                                    cta_m_blk,
                                    local_h * 4 + s,
                                    self.c_policy,
                                    tma_atom_q0,
                                    bSG_sQ0,
                                    bSG_gQ0,
                                    tma_atom_q1,
                                    bSG_sQ1,
                                    bSG_gQ1,
                                    tma_atom_k0,
                                    bSG_sK0,
                                    bSG_gK0,
                                    tma_atom_k1,
                                    bSG_sK1,
                                    bSG_gK1,
                                    tma_atom_v0,
                                    bSG_sV0,
                                    bSG_gV0,
                                    tma_atom_v1,
                                    bSG_sV1,
                                    bSG_gV1,
                                )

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


_cache = {}
_qkv_qk_rope_cute_failed = False


def qkv_qk_rope_cute_available() -> bool:
    """Return True when the SM100+ CuTe-DSL fused QKV+QK-Norm+RoPE kernel can run."""
    return (
        not _qkv_qk_rope_cute_failed
        and _CUTE_DSL_AVAILABLE
        and torch.cuda.is_available()
        and get_sm_version() in (100, 103)
    )


def _ensure_aligned_contiguous(tensor: torch.Tensor) -> torch.Tensor:
    if not tensor.is_contiguous():
        tensor = tensor.contiguous()
    if (tensor.data_ptr() & 15) != 0:
        tensor = tensor.clone()
    return tensor


def _get_compiled(device: torch.device):
    key = (device.index,)
    fn = _cache.get(key)
    if fn is None:
        with torch.cuda.device(device):
            mac = 148 // CLUSTER_M
            try:
                mac = utils.HardwareInfo().get_max_active_clusters(CLUSTER_M)
            except Exception:
                pass
            op = FusedQKVNormRope(max_active_clusters=mac, cluster_m=CLUSTER_M, group_m=GROUP_M)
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
    "trtllm::minimax_h3_v2_qkv_qk_rope_cute_u2",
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
    """Opaque custom op for fused H3 QKV GEMM + QK-Norm + Partial RoPE."""
    global _qkv_qk_rope_cute_failed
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
        not _qkv_qk_rope_cute_failed
        and _CUTE_DSL_AVAILABLE
        and x.is_cuda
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
        and tuple(torch.cuda.get_device_capability(x.device)) in ((10, 0), (10, 3))
    ):
        try:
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
        except Exception as exc:
            _qkv_qk_rope_cute_failed = True
            logger.warning(
                f"CuTe-DSL fused QKV+QK-Norm+RoPE failed; falling back to stock path: {exc}"
            )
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


_cache_u2 = {}
_qkv_qk_rope_u2_cute_failed = False


def qkv_qk_rope_u2_cute_available() -> bool:
    """Return True when the SM100+ CuTe-DSL Ulysses-2 multi-slice QKV kernel can run."""
    return (
        not _qkv_qk_rope_u2_cute_failed
        and _CUTE_DSL_AVAILABLE
        and torch.cuda.is_available()
        and get_sm_version() in (100, 103)
    )


def _get_compiled_u2(device: torch.device):
    key = (device.index,)
    fn = _cache_u2.get(key)
    if fn is None:
        with torch.cuda.device(device):
            mac = 148 // CLUSTER_M
            try:
                mac = utils.HardwareInfo().get_max_active_clusters(CLUSTER_M)
            except Exception:
                pass
            op = FusedQKVNormRopeU2(max_active_clusters=mac, cluster_m=CLUSTER_M, group_m=GROUP_M)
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
            q0_f = make_fake_compact_tensor(
                BF16, (s_sym, HALF_HD), stride_order=(1, 0), assumed_align=16
            )
            q1_f = make_fake_compact_tensor(
                BF16, (s_sym, HALF_HD), stride_order=(1, 0), assumed_align=16
            )
            k0_f = make_fake_compact_tensor(
                BF16, (s_sym, HALF_HD), stride_order=(1, 0), assumed_align=16
            )
            k1_f = make_fake_compact_tensor(
                BF16, (s_sym, HALF_HD), stride_order=(1, 0), assumed_align=16
            )
            v0_f = make_fake_compact_tensor(
                BF16, (s_sym, HALF_HD), stride_order=(1, 0), assumed_align=16
            )
            v1_f = make_fake_compact_tensor(
                BF16, (s_sym, HALF_HD), stride_order=(1, 0), assumed_align=16
            )
            stream = make_fake_stream(use_tvm_ffi_env_stream=True)
            fn = cute.compile(
                op,
                x_f,
                w_f,
                wq_f,
                wk_f,
                cos_f,
                sin_f,
                q0_f,
                q1_f,
                k0_f,
                k1_f,
                v0_f,
                v1_f,
                stream,
                options="--enable-tvm-ffi",
            )
            _cache_u2[key] = fn
    return fn


@torch.no_grad()
def run_u2(
    x: torch.Tensor,
    weight: torch.Tensor,
    weight_q: torch.Tensor,
    weight_k: torch.Tensor,
    cos: torch.Tensor,
    sin: torch.Tensor,
    q0_out: torch.Tensor,
    q1_out: torch.Tensor,
    k0_out: torch.Tensor,
    k1_out: torch.Tensor,
    v0_out: torch.Tensor,
    v1_out: torch.Tensor,
) -> None:
    """Execute the compiled Ulysses-2 multi-slice CuTe-DSL QKV kernel into preallocated outputs."""
    fn = _get_compiled_u2(x.device)
    fn(x, weight, weight_q, weight_k, cos, sin, q0_out, q1_out, k0_out, k1_out, v0_out, v1_out)


@torch.no_grad()
def run_u2_into(
    x: torch.Tensor,
    weight: torch.Tensor,
    weight_q: torch.Tensor,
    weight_k: torch.Tensor,
    cos: torch.Tensor,
    sin: torch.Tensor,
    q0_out: torch.Tensor,
    q1_out: torch.Tensor,
    k0_out: torch.Tensor,
    k1_out: torch.Tensor,
    v0_out: torch.Tensor,
    v1_out: torch.Tensor,
) -> bool:
    """Validate inputs/outputs and run the Ulysses-2 multi-slice CuTe-DSL kernel in place."""
    global _qkv_qk_rope_u2_cute_failed
    seq_len = x.shape[0]
    if seq_len == 0:
        return True
    outs = (q0_out, q1_out, k0_out, k1_out, v0_out, v1_out)
    if (
        _qkv_qk_rope_u2_cute_failed
        or not _CUTE_DSL_AVAILABLE
        or not x.is_cuda
        or x.ndim != 2
        or x.shape[1] != K_DIM
        or weight.shape != (N_QKV, K_DIM)
        or weight_q.shape != (HEAD_DIM,)
        or weight_k.shape != (HEAD_DIM,)
        or cos.shape != (seq_len, ROT)
        or sin.shape != (seq_len, ROT)
        or any(t.device != x.device for t in (weight, weight_q, weight_k, cos, sin, *outs))
        or any(t.dtype != torch.bfloat16 for t in (x, weight, weight_q, weight_k, *outs))
        or any(
            t.shape != (seq_len, HALF_HD) or not t.is_contiguous() or (t.data_ptr() & 15) != 0
            for t in outs
        )
        or tuple(torch.cuda.get_device_capability(x.device)) not in ((10, 0), (10, 3))
    ):
        return False
    try:
        x_c = _ensure_aligned_contiguous(x)
        w_c = _ensure_aligned_contiguous(weight)
        wq_c = _ensure_aligned_contiguous(weight_q)
        wk_c = _ensure_aligned_contiguous(weight_k)
        cos_f32 = cos if cos.dtype == torch.float32 else cos.float()
        sin_f32 = sin if sin.dtype == torch.float32 else sin.float()
        cos_c = _ensure_aligned_contiguous(cos_f32)
        sin_c = _ensure_aligned_contiguous(sin_f32)
        run_u2(x_c, w_c, wq_c, wk_c, cos_c, sin_c, q0_out, q1_out, k0_out, k1_out, v0_out, v1_out)
        return True
    except Exception as exc:
        _qkv_qk_rope_u2_cute_failed = True
        logger.warning(
            "CuTe-DSL Ulysses-2 multi-slice QKV+QK-Norm+RoPE failed; "
            f"falling back to stock path: {exc}"
        )
        return False


_cache_u2_half = {}
_qkv_qk_rope_u2_half_cute_failed = False


def qkv_qk_rope_u2_half_cute_available() -> bool:
    """Return True when the SM100+ CuTe-DSL Ulysses-2 head-split QKV kernel can run."""
    return (
        not _qkv_qk_rope_u2_half_cute_failed
        and _CUTE_DSL_AVAILABLE
        and torch.cuda.is_available()
        and get_sm_version() in (100, 103)
    )


def _get_compiled_u2_half(device: torch.device, half_id: int):
    key = (device.index, half_id)
    fn = _cache_u2_half.get(key)
    if fn is None:
        with torch.cuda.device(device):
            mac = 148 // CLUSTER_M
            try:
                mac = utils.HardwareInfo().get_max_active_clusters(CLUSTER_M)
            except Exception:
                pass
            op = FusedQKVNormRopeU2Half(
                half_id=half_id, max_active_clusters=mac, cluster_m=CLUSTER_M, group_m=GROUP_M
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
            q_f = make_fake_compact_tensor(
                BF16, (s_sym, HALF_HD), stride_order=(1, 0), assumed_align=16
            )
            k_f = make_fake_compact_tensor(
                BF16, (s_sym, HALF_HD), stride_order=(1, 0), assumed_align=16
            )
            v_f = make_fake_compact_tensor(
                BF16, (s_sym, HALF_HD), stride_order=(1, 0), assumed_align=16
            )
            stream = make_fake_stream(use_tvm_ffi_env_stream=True)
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
            _cache_u2_half[key] = fn
    return fn


@torch.no_grad()
def run_u2_half(
    x: torch.Tensor,
    weight: torch.Tensor,
    weight_q: torch.Tensor,
    weight_k: torch.Tensor,
    cos: torch.Tensor,
    sin: torch.Tensor,
    q_out: torch.Tensor,
    k_out: torch.Tensor,
    v_out: torch.Tensor,
    half_id: int,
) -> None:
    fn = _get_compiled_u2_half(x.device, half_id)
    fn(x, weight, weight_q, weight_k, cos, sin, q_out, k_out, v_out)


@torch.no_grad()
def run_u2_half_into(
    x: torch.Tensor,
    weight: torch.Tensor,
    weight_q: torch.Tensor,
    weight_k: torch.Tensor,
    cos: torch.Tensor,
    sin: torch.Tensor,
    q_out: torch.Tensor,
    k_out: torch.Tensor,
    v_out: torch.Tensor,
    half_id: int,
) -> bool:
    global _qkv_qk_rope_u2_half_cute_failed
    seq_len = x.shape[0]
    if seq_len == 0:
        return True
    outs = (q_out, k_out, v_out)
    if (
        _qkv_qk_rope_u2_half_cute_failed
        or half_id not in (0, 1)
        or not _CUTE_DSL_AVAILABLE
        or not x.is_cuda
        or x.ndim != 2
        or x.shape[1] != K_DIM
        or weight.shape != (N_QKV, K_DIM)
        or weight_q.shape != (HEAD_DIM,)
        or weight_k.shape != (HEAD_DIM,)
        or cos.shape != (seq_len, ROT)
        or sin.shape != (seq_len, ROT)
        or any(t.device != x.device for t in (weight, weight_q, weight_k, cos, sin, *outs))
        or any(t.dtype != torch.bfloat16 for t in (x, weight, weight_q, weight_k, *outs))
        or any(
            t.shape != (seq_len, HALF_HD) or not t.is_contiguous() or (t.data_ptr() & 15) != 0
            for t in outs
        )
        or tuple(torch.cuda.get_device_capability(x.device)) not in ((10, 0), (10, 3))
    ):
        return False
    try:
        x_c = _ensure_aligned_contiguous(x)
        w_c = _ensure_aligned_contiguous(weight)
        wq_c = _ensure_aligned_contiguous(weight_q)
        wk_c = _ensure_aligned_contiguous(weight_k)
        cos_f32 = cos if cos.dtype == torch.float32 else cos.float()
        sin_f32 = sin if sin.dtype == torch.float32 else sin.float()
        cos_c = _ensure_aligned_contiguous(cos_f32)
        sin_c = _ensure_aligned_contiguous(sin_f32)
        run_u2_half(x_c, w_c, wq_c, wk_c, cos_c, sin_c, q_out, k_out, v_out, half_id)
        return True
    except Exception as exc:
        _qkv_qk_rope_u2_half_cute_failed = True
        logger.warning(
            "CuTe-DSL Ulysses-2 head-split QKV+QK-Norm+RoPE failed; "
            f"falling back to multi-slice path: {exc}"
        )
        return False


_cache_u2_half_norm = {}
_qkv_qk_rope_u2_half_norm_cute_failed = False


def qkv_qk_rope_u2_half_norm_cute_available() -> bool:
    """Return True when the SM100+ fused QKV + Q/K norm-cert head-split kernel can run."""
    return (
        not _qkv_qk_rope_u2_half_norm_cute_failed
        and _CUTE_DSL_AVAILABLE
        and torch.cuda.is_available()
        and get_sm_version() in (100, 103)
    )


def _get_compiled_u2_half_norm(device: torch.device, half_id: int):
    key = (device.index, half_id)
    fn = _cache_u2_half_norm.get(key)
    if fn is None:
        with torch.cuda.device(device):
            mac = 148 // CLUSTER_M
            try:
                mac = utils.HardwareInfo().get_max_active_clusters(CLUSTER_M)
            except Exception:
                pass
            op = FusedQKVNormRopeU2HalfNorm(
                half_id=half_id,
                max_active_clusters=mac,
                cluster_m=CLUSTER_M,
                group_m=GROUP_M,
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
            q_f = make_fake_compact_tensor(
                BF16, (s_sym, HALF_HD), stride_order=(1, 0), assumed_align=16
            )
            k_f = make_fake_compact_tensor(
                BF16, (s_sym, HALF_HD), stride_order=(1, 0), assumed_align=16
            )
            v_f = make_fake_compact_tensor(
                BF16, (s_sym, HALF_HD), stride_order=(1, 0), assumed_align=16
            )
            norm_f = make_fake_compact_tensor(
                F32, (2, HALF_HEADS), stride_order=(1, 0), assumed_align=16
            )
            stream = make_fake_stream(use_tvm_ffi_env_stream=True)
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
                norm_f,
                cutlass.Int32(0),
                stream,
                options="--enable-tvm-ffi",
            )
            _cache_u2_half_norm[key] = fn
    return fn


@torch.no_grad()
def run_u2_half_norm_into(
    x: torch.Tensor,
    weight: torch.Tensor,
    weight_q: torch.Tensor,
    weight_k: torch.Tensor,
    cos: torch.Tensor,
    sin: torch.Tensor,
    q_out: torch.Tensor,
    k_out: torch.Tensor,
    v_out: torch.Tensor,
    norm_max: torch.Tensor,
    half_id: int,
    valid_local_rows: int = -1,
) -> bool:
    """Run one 28-head half kernel with fused Q/K max squared-norm atomic reduction.

    Caller must zero ``norm_max`` (shape ``[2, 28]`` contiguous FP32, 16B-aligned) before launch.
    """
    global _qkv_qk_rope_u2_half_norm_cute_failed
    seq_len = x.shape[0]
    if seq_len == 0:
        return True
    outs = (q_out, k_out, v_out)
    if (
        _qkv_qk_rope_u2_half_norm_cute_failed
        or half_id not in (0, 1)
        or not _CUTE_DSL_AVAILABLE
        or not x.is_cuda
        or x.ndim != 2
        or x.shape[1] != K_DIM
        or weight.shape != (N_QKV, K_DIM)
        or weight_q.shape != (HEAD_DIM,)
        or weight_k.shape != (HEAD_DIM,)
        or cos.shape != (seq_len, ROT)
        or sin.shape != (seq_len, ROT)
        or norm_max.shape != (2, HALF_HEADS)
        or norm_max.dtype != torch.float32
        or not norm_max.is_contiguous()
        or (norm_max.data_ptr() & 15) != 0
        or any(
            t.device != x.device for t in (weight, weight_q, weight_k, cos, sin, norm_max, *outs)
        )
        or any(t.dtype != torch.bfloat16 for t in (x, weight, weight_q, weight_k, *outs))
        or any(
            t.shape != (seq_len, HALF_HD) or not t.is_contiguous() or (t.data_ptr() & 15) != 0
            for t in outs
        )
        or tuple(torch.cuda.get_device_capability(x.device)) not in ((10, 0), (10, 3))
    ):
        return False
    valid_rows = seq_len if valid_local_rows < 0 else max(0, min(seq_len, int(valid_local_rows)))
    try:
        x_c = _ensure_aligned_contiguous(x)
        w_c = _ensure_aligned_contiguous(weight)
        wq_c = _ensure_aligned_contiguous(weight_q)
        wk_c = _ensure_aligned_contiguous(weight_k)
        cos_f32 = cos if cos.dtype == torch.float32 else cos.float()
        sin_f32 = sin if sin.dtype == torch.float32 else sin.float()
        cos_c = _ensure_aligned_contiguous(cos_f32)
        sin_c = _ensure_aligned_contiguous(sin_f32)
        fn = _get_compiled_u2_half_norm(x_c.device, half_id)
        fn(x_c, w_c, wq_c, wk_c, cos_c, sin_c, q_out, k_out, v_out, norm_max, valid_rows)
        return True
    except Exception as exc:
        _qkv_qk_rope_u2_half_norm_cute_failed = True
        logger.warning(
            "CuTe-DSL Ulysses-2 head-split+norm QKV kernel failed; "
            f"falling back to uncertified QKV path: {exc}"
        )
        return False


_cache_u2_peer_first = {}
_qkv_qk_rope_u2_peer_first_failed = False


def qkv_qk_rope_u2_peer_first_available() -> bool:
    """Return True when the SM100+ single-launch peer-first direct-peer QKV kernel can run."""
    return (
        not _qkv_qk_rope_u2_peer_first_failed
        and _CUTE_DSL_AVAILABLE
        and torch.cuda.is_available()
        and get_sm_version() in (100, 103)
    )


def _get_compiled_u2_peer_first(
    device: torch.device,
    peer_half: int,
    split_heads: int = HALF_HEADS,
):
    key = (device.index, peer_half, split_heads)
    fn = _cache_u2_peer_first.get(key)
    if fn is None:
        h0_hd = split_heads * HEAD_DIM
        h1_hd = (NUM_HEADS - split_heads) * HEAD_DIM
        with torch.cuda.device(device):
            mac = 148 // CLUSTER_M
            try:
                mac = utils.HardwareInfo().get_max_active_clusters(CLUSTER_M)
            except Exception:
                pass
            op = FusedQKVNormRopeU2PeerFirst(
                peer_half=peer_half,
                split_heads=split_heads,
                max_active_clusters=mac,
                cluster_m=CLUSTER_M,
                group_m=GROUP_M,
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
            q0_f = make_fake_compact_tensor(
                BF16, (s_sym, h0_hd), stride_order=(1, 0), assumed_align=16
            )
            q1_f = make_fake_compact_tensor(
                BF16, (s_sym, h1_hd), stride_order=(1, 0), assumed_align=16
            )
            k0_f = make_fake_compact_tensor(
                BF16, (s_sym, h0_hd), stride_order=(1, 0), assumed_align=16
            )
            k1_f = make_fake_compact_tensor(
                BF16, (s_sym, h1_hd), stride_order=(1, 0), assumed_align=16
            )
            v0_f = make_fake_compact_tensor(
                BF16, (s_sym, h0_hd), stride_order=(1, 0), assumed_align=16
            )
            v1_f = make_fake_compact_tensor(
                BF16, (s_sym, h1_hd), stride_order=(1, 0), assumed_align=16
            )
            stream = make_fake_stream(use_tvm_ffi_env_stream=True)
            fn = cute.compile(
                op,
                x_f,
                w_f,
                wq_f,
                wk_f,
                cos_f,
                sin_f,
                q0_f,
                q1_f,
                k0_f,
                k1_f,
                v0_f,
                v1_f,
                stream,
                options="--enable-tvm-ffi",
            )
            _cache_u2_peer_first[key] = fn
    return fn


@torch.no_grad()
def run_u2_peer_first_into(
    x: torch.Tensor,
    weight: torch.Tensor,
    weight_q: torch.Tensor,
    weight_k: torch.Tensor,
    cos: torch.Tensor,
    sin: torch.Tensor,
    q0_out: torch.Tensor,
    q1_out: torch.Tensor,
    k0_out: torch.Tensor,
    k1_out: torch.Tensor,
    v0_out: torch.Tensor,
    v1_out: torch.Tensor,
    peer_half: int,
    split_heads: int = HALF_HEADS,
) -> bool:
    """Execute single-launch peer-first Ulysses-2 QKV kernel (local or direct-peer outputs)."""
    global _qkv_qk_rope_u2_peer_first_failed
    seq_len = x.shape[0]
    if seq_len == 0:
        return True
    if not (1 <= split_heads < NUM_HEADS):
        return False
    h0_hd = split_heads * HEAD_DIM
    h1_hd = (NUM_HEADS - split_heads) * HEAD_DIM
    outs0 = (q0_out, k0_out, v0_out)
    outs1 = (q1_out, k1_out, v1_out)
    outs = (*outs0, *outs1)
    if (
        _qkv_qk_rope_u2_peer_first_failed
        or peer_half not in (0, 1)
        or not _CUTE_DSL_AVAILABLE
        or not x.is_cuda
        or x.ndim != 2
        or x.shape[1] != K_DIM
        or weight.shape != (N_QKV, K_DIM)
        or weight_q.shape != (HEAD_DIM,)
        or weight_k.shape != (HEAD_DIM,)
        or cos.shape != (seq_len, ROT)
        or sin.shape != (seq_len, ROT)
        or any(t.device != x.device for t in (weight, weight_q, weight_k, cos, sin, *outs))
        or any(t.dtype != torch.bfloat16 for t in (x, weight, weight_q, weight_k, *outs))
        or any(
            t.shape != (seq_len, h0_hd) or not t.is_contiguous() or (t.data_ptr() & 15) != 0
            for t in outs0
        )
        or any(
            t.shape != (seq_len, h1_hd) or not t.is_contiguous() or (t.data_ptr() & 15) != 0
            for t in outs1
        )
        or tuple(torch.cuda.get_device_capability(x.device)) not in ((10, 0), (10, 3))
    ):
        return False
    try:
        x_c = _ensure_aligned_contiguous(x)
        w_c = _ensure_aligned_contiguous(weight)
        wq_c = _ensure_aligned_contiguous(weight_q)
        wk_c = _ensure_aligned_contiguous(weight_k)
        cos_f32 = cos if cos.dtype == torch.float32 else cos.float()
        sin_f32 = sin if sin.dtype == torch.float32 else sin.float()
        cos_c = _ensure_aligned_contiguous(cos_f32)
        sin_c = _ensure_aligned_contiguous(sin_f32)
        fn = _get_compiled_u2_peer_first(x_c.device, peer_half, split_heads)
        fn(
            x_c,
            w_c,
            wq_c,
            wk_c,
            cos_c,
            sin_c,
            q0_out,
            q1_out,
            k0_out,
            k1_out,
            v0_out,
            v1_out,
        )
        return True
    except Exception as exc:
        _qkv_qk_rope_u2_peer_first_failed = True
        logger.warning(
            "CuTe-DSL Ulysses-2 peer-first QKV kernel failed; "
            f"falling back to head-split CE path: {exc}"
        )
        return False


_cache_u2_peer_first_norm = {}
_qkv_qk_rope_u2_peer_first_norm_failed = False


def qkv_qk_rope_u2_peer_first_norm_available() -> bool:
    """Return True when the SM100+ direct-peer TMA QKV + fused Q/K norm kernel can run."""
    return (
        not _qkv_qk_rope_u2_peer_first_norm_failed
        and _CUTE_DSL_AVAILABLE
        and torch.cuda.is_available()
        and get_sm_version() in (100, 103)
    )


def _get_compiled_u2_peer_first_norm(
    device: torch.device,
    peer_half: int,
    split_heads: int = HALF_HEADS,
    norm_stride: int = HALF_HEADS,
):
    key = (device.index, peer_half, split_heads, norm_stride)
    fn = _cache_u2_peer_first_norm.get(key)
    if fn is None:
        h0_hd = split_heads * HEAD_DIM
        h1_hd = (NUM_HEADS - split_heads) * HEAD_DIM
        with torch.cuda.device(device):
            mac = 148 // CLUSTER_M
            try:
                mac = utils.HardwareInfo().get_max_active_clusters(CLUSTER_M)
            except Exception:
                pass
            op = FusedQKVNormRopeU2PeerFirstNorm(
                peer_half=peer_half,
                split_heads=split_heads,
                norm_stride=norm_stride,
                max_active_clusters=mac,
                cluster_m=CLUSTER_M,
                group_m=GROUP_M,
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
            q0_f = make_fake_compact_tensor(
                BF16, (s_sym, h0_hd), stride_order=(1, 0), assumed_align=16
            )
            q1_f = make_fake_compact_tensor(
                BF16, (s_sym, h1_hd), stride_order=(1, 0), assumed_align=16
            )
            k0_f = make_fake_compact_tensor(
                BF16, (s_sym, h0_hd), stride_order=(1, 0), assumed_align=16
            )
            k1_f = make_fake_compact_tensor(
                BF16, (s_sym, h1_hd), stride_order=(1, 0), assumed_align=16
            )
            v0_f = make_fake_compact_tensor(
                BF16, (s_sym, h0_hd), stride_order=(1, 0), assumed_align=16
            )
            v1_f = make_fake_compact_tensor(
                BF16, (s_sym, h1_hd), stride_order=(1, 0), assumed_align=16
            )
            norm_local_f = make_fake_compact_tensor(
                F32, (2, norm_stride), stride_order=(1, 0), assumed_align=16
            )
            norm_send_f = make_fake_compact_tensor(
                F32, (2, norm_stride), stride_order=(1, 0), assumed_align=16
            )
            stream = make_fake_stream(use_tvm_ffi_env_stream=True)
            fn = cute.compile(
                op,
                x_f,
                w_f,
                wq_f,
                wk_f,
                cos_f,
                sin_f,
                q0_f,
                q1_f,
                k0_f,
                k1_f,
                v0_f,
                v1_f,
                norm_local_f,
                norm_send_f,
                cutlass.Int32(0),
                stream,
                options="--enable-tvm-ffi",
            )
            _cache_u2_peer_first_norm[key] = fn
    return fn


def precompile_u2_peer_first(
    device: torch.device,
    *,
    peer_half: int,
    split_heads: int = HALF_HEADS,
    norm_stride: int = 64,
) -> None:
    """Warmup-compile both PeerFirst and PeerFirstNorm kernels for ``(peer_half, split_heads)``."""
    if not (1 <= split_heads < NUM_HEADS) or peer_half not in (0, 1):
        return
    if qkv_qk_rope_u2_peer_first_available():
        _get_compiled_u2_peer_first(device, peer_half, split_heads)
    if qkv_qk_rope_u2_peer_first_norm_available():
        _get_compiled_u2_peer_first_norm(device, peer_half, split_heads, norm_stride)


@torch.no_grad()
def run_u2_peer_first_norm_into(
    x: torch.Tensor,
    weight: torch.Tensor,
    weight_q: torch.Tensor,
    weight_k: torch.Tensor,
    cos: torch.Tensor,
    sin: torch.Tensor,
    q0_out: torch.Tensor,
    q1_out: torch.Tensor,
    k0_out: torch.Tensor,
    k1_out: torch.Tensor,
    v0_out: torch.Tensor,
    v1_out: torch.Tensor,
    norm_local: torch.Tensor,
    norm_send: torch.Tensor,
    peer_half: int,
    valid_local_rows: int = -1,
    split_heads: int = HALF_HEADS,
) -> bool:
    """Execute single-launch direct-peer TMA Ulysses-2 QKV + fused Q/K squared-norm max.

    ``norm_local`` and ``norm_send`` must each be pre-zeroed ``[2, C]`` FP32 tensors on ``x.device``
    with matching ``C >= max(split_heads, 56 - split_heads)``.
    """
    global _qkv_qk_rope_u2_peer_first_norm_failed
    seq_len = x.shape[0]
    if seq_len == 0:
        return True
    if not (1 <= split_heads < NUM_HEADS):
        return False
    h0_hd = split_heads * HEAD_DIM
    h1_hd = (NUM_HEADS - split_heads) * HEAD_DIM
    min_norm_cols = max(split_heads, NUM_HEADS - split_heads)
    norm_stride = norm_local.shape[1] if norm_local.ndim == 2 else -1
    outs0 = (q0_out, k0_out, v0_out)
    outs1 = (q1_out, k1_out, v1_out)
    outs = (*outs0, *outs1)
    norms = (norm_local, norm_send)
    if (
        _qkv_qk_rope_u2_peer_first_norm_failed
        or peer_half not in (0, 1)
        or not _CUTE_DSL_AVAILABLE
        or not x.is_cuda
        or x.ndim != 2
        or x.shape[1] != K_DIM
        or weight.shape != (N_QKV, K_DIM)
        or weight_q.shape != (HEAD_DIM,)
        or weight_k.shape != (HEAD_DIM,)
        or cos.shape != (seq_len, ROT)
        or sin.shape != (seq_len, ROT)
        or norm_stride < min_norm_cols
        or any(
            n.shape != (2, norm_stride)
            or n.dtype != torch.float32
            or not n.is_contiguous()
            or (n.data_ptr() & 15) != 0
            for n in norms
        )
        or any(t.device != x.device for t in (weight, weight_q, weight_k, cos, sin, *outs, *norms))
        or any(t.dtype != torch.bfloat16 for t in (x, weight, weight_q, weight_k, *outs))
        or any(
            t.shape != (seq_len, h0_hd) or not t.is_contiguous() or (t.data_ptr() & 15) != 0
            for t in outs0
        )
        or any(
            t.shape != (seq_len, h1_hd) or not t.is_contiguous() or (t.data_ptr() & 15) != 0
            for t in outs1
        )
        or tuple(torch.cuda.get_device_capability(x.device)) not in ((10, 0), (10, 3))
    ):
        return False
    valid_rows = seq_len if valid_local_rows < 0 else max(0, min(seq_len, int(valid_local_rows)))
    try:
        x_c = _ensure_aligned_contiguous(x)
        w_c = _ensure_aligned_contiguous(weight)
        wq_c = _ensure_aligned_contiguous(weight_q)
        wk_c = _ensure_aligned_contiguous(weight_k)
        cos_f32 = cos if cos.dtype == torch.float32 else cos.float()
        sin_f32 = sin if sin.dtype == torch.float32 else sin.float()
        cos_c = _ensure_aligned_contiguous(cos_f32)
        sin_c = _ensure_aligned_contiguous(sin_f32)
        fn = _get_compiled_u2_peer_first_norm(x_c.device, peer_half, split_heads, norm_stride)
        fn(
            x_c,
            w_c,
            wq_c,
            wk_c,
            cos_c,
            sin_c,
            q0_out,
            q1_out,
            k0_out,
            k1_out,
            v0_out,
            v1_out,
            norm_local,
            norm_send,
            valid_rows,
        )
        return True
    except Exception as exc:
        _qkv_qk_rope_u2_peer_first_norm_failed = True
        logger.warning(
            "CuTe-DSL Ulysses-2 direct-peer+norm QKV kernel failed; "
            f"falling back to head-split+norm CE path: {exc}"
        )
        return False


@torch.library.custom_op(
    "trtllm::minimax_h3_v2_qkv_qk_rope_u2_cute_u2",
    mutates_args=(),
    device_types="cuda",
    tags=(torch.Tag.needs_fixed_stride_order,),
)
def qkv_qk_rope_u2_cute(
    x: torch.Tensor,
    weight: torch.Tensor,
    weight_q: torch.Tensor,
    weight_k: torch.Tensor,
    cos: torch.Tensor,
    sin: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Opaque custom op for 2-rank Ulysses multi-slice QKV GEMM + QK-Norm + Partial RoPE."""
    if x.ndim != 2 or x.shape[1] != K_DIM:
        raise ValueError(f"Expected x [S, {K_DIM}], got {tuple(x.shape)}.")
    if weight.shape != (N_QKV, K_DIM):
        raise ValueError(f"Expected weight [{N_QKV}, {K_DIM}], got {tuple(weight.shape)}.")
    seq_len = x.shape[0]
    q0 = torch.empty((seq_len, HALF_HD), dtype=x.dtype, device=x.device)
    q1 = torch.empty((seq_len, HALF_HD), dtype=x.dtype, device=x.device)
    k0 = torch.empty((seq_len, HALF_HD), dtype=x.dtype, device=x.device)
    k1 = torch.empty((seq_len, HALF_HD), dtype=x.dtype, device=x.device)
    v0 = torch.empty((seq_len, HALF_HD), dtype=x.dtype, device=x.device)
    v1 = torch.empty((seq_len, HALF_HD), dtype=x.dtype, device=x.device)
    if seq_len == 0:
        return q0, q1, k0, k1, v0, v1
    if run_u2_into(x, weight, weight_q, weight_k, cos, sin, q0, q1, k0, k1, v0, v1):
        return q0, q1, k0, k1, v0, v1
    q_full, k_full, v_full = _fallback_qkv_qk_epilogue(x, weight, weight_q, weight_k, cos, sin)
    return (
        q_full[:, :HALF_HD].contiguous(),
        q_full[:, HALF_HD:].contiguous(),
        k_full[:, :HALF_HD].contiguous(),
        k_full[:, HALF_HD:].contiguous(),
        v_full[:, :HALF_HD].contiguous(),
        v_full[:, HALF_HD:].contiguous(),
    )


@qkv_qk_rope_u2_cute.register_fake
def _(
    x: torch.Tensor,
    weight: torch.Tensor,
    weight_q: torch.Tensor,
    weight_k: torch.Tensor,
    cos: torch.Tensor,
    sin: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    seq_len = x.shape[0]
    return tuple(torch.empty((seq_len, HALF_HD), dtype=x.dtype, device=x.device) for _ in range(6))
