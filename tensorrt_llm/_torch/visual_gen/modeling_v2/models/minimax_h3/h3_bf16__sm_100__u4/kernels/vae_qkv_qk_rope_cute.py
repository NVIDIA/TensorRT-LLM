# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

# Target-local kernel: diverges from stock by 8-CTA (4, 2) dual-multicast clusters,
# zero-spill in-place epilogue register aliasing, and 1-barrier ring-buffer TMA stores.

"""Blackwell SM100+ CuTe-DSL fused Video VAE QKV GEMM + bias + QK-RMSNorm + partial RoPE.

SM100 Blackwell 8-CTA preferred ``(4, 2)`` (fallback ``(2, 2)``) dual-multicast persistent CLC
CuTe-DSL Video VAE QKV+QK-Norm+RoPE kernel (``qkv_c4x2_st6_alast_fast``) exposed via the
``torch.compile(fullgraph=True)`` and CUDA-graph safe custom op
``trtllm::minimax_h3_v2_vae_qkv_qk_rope_cute_u4``.

Key SM100 GB200 optimizations over the stock ``(2, 1)`` kernel:
  - Preferred ``(4, 2)`` (fallback ``(2, 2)``) 8-CTA cluster multicast: 19 exact clusters on
    152-SM GB200 with both 2x A-multicast and 2x B-multicast (2x L2 read traffic cut).
  - 3-stage CLC lookahead (``CLC_STAGES=3``) eliminating inter-tile CLC query round-trip stalls.
  - Zero-spill in-place epilogue: eliminates redundant 64-element FP32 register copy and aliases
    the 64-element FP16 bias load onto ``scores`` prior to output write (-96 regs/thread ->
    <= 255 SM100 register cap, zero local-memory spilling), with FMA-fused split-half RoPE.
  - 1-barrier ring-buffer epilogue TMA store with hoisted ``bSG_s/g`` partitions
    (``cp_async_bulk_wait_group(STORE_STAGES - 2, read=True)``), halving epilogue barriers and
    overlapping warps 1..3 head compute with warp 0 TMA store issue.
  - Explicit TMA L2 cache policies: prioritizes both 25.2 MB packed QKV weights and the active
    3-4 MB Full-N activation strip (``A=EVICT_LAST, B=EVICT_LAST``) over the 1.1 GB write-only
    Q/K/V output stream (``C=EVICT_FIRST``).
  - 6-stage SMEM operand pipeline (224 KB <= 227 KB SM100 SMEM cap), non-blocking TMA warp
    startup (excluded from TMEM alloc barrier), and dynamic ``M = cute.sym_int()`` single
    compilation per device via TVM-FFI env stream.

Contract:
    - ``x``:      CUDA FP16 ``[B, T, 2048]`` (contiguous)
    - ``weight``: CUDA FP16 ``[6144, 2048]`` packed ``[Q; K; V]`` (contiguous)
    - ``bias``:   CUDA FP16 ``[6144]`` packed ``[Q; K; V]`` (contiguous)
    - ``cos``:    CUDA FP32 ``[B, T, 48]`` (contiguous)
    - ``sin``:    CUDA FP32 ``[B, T, 48]`` (contiguous)
    - Returns contiguous CUDA FP16 ``(q_out, k_out, v_out)`` each shaped ``[B, T, 32, 64]``
      (Q and K have weightless FP32 per-head RMSNorm ``eps=1e-5`` + partial 48/64 split-half RoPE
      applied in-register inside the GEMM epilogue; V is bias-added and written contiguously).
"""

from __future__ import annotations

import torch

from tensorrt_llm._utils import get_sm_version

cute = None
cutlass = None
try:
    import cutlass
    import cutlass.cute as cute
    import cutlass.pipeline as pipeline
    import cutlass.utils as utils
    import cutlass.utils.blackwell_helpers as sm100
    import tvm_ffi  # noqa: F401
    from cutlass.cute.nvgpu import cpasync, tcgen05
    from cutlass.cute.runtime import make_fake_stream
    from cutlass.pipeline import pipeline_init_arrive, pipeline_init_wait

    _CUTE_AVAILABLE = True
except ImportError:
    _CUTE_AVAILABLE = False

VAE_QKV_SEQ_LEN = 1797
VAE_QKV_HIDDEN_DIM = 2048
VAE_QKV_QKV_DIM = 6144
VAE_QKV_NUM_HEADS = 32
VAE_QKV_HEAD_DIM = 64
VAE_QKV_ROTARY_DIM = 48
VAE_QKV_HALF_ROTARY_DIM = 24
VAE_QKV_EPS = 1e-5

_L2_EVICT_FIRST = 0x12F0000000000000
_L2_EVICT_LAST = 0x14F0000000000000


if _CUTE_AVAILABLE and cute is not None and cutlass is not None:
    F16 = cutlass.Float16
    F32 = cutlass.Float32

    @cute.jit
    def _val_pair(values, offset):
        return (values[offset], values[offset + 1])

    @cute.jit
    def _add_sq_pairs(values, left, right):
        a = _val_pair(values, left)
        b = _val_pair(values, right)
        return cute.arch.fma_packed_f32x2(a, a, cute.arch.mul_packed_f32x2(b, b))

    @cute.jit
    def _rotate_head_inplace(values, cos_row, sin_row, scores):
        """In-place weightless FP32 RMSNorm (D=64, eps=1e-5) + partial 48/64 split-half RoPE.

        Expects ``sin_row[0..23]`` pre-negated so both halves execute fused FMA pairs.
        """
        pairs = cute.make_rmem_tensor((2, 4), F32)
        for i in cutlass.range_constexpr(4):
            j = 2 * i
            a = _add_sq_pairs(values, j, j + 32)
            b = _add_sq_pairs(values, j + 16, j + 48)
            c = _add_sq_pairs(values, j + 8, j + 40)
            d = _add_sq_pairs(values, j + 24, j + 56)
            ab = cute.arch.add_packed_f32x2(a, b)
            cd = cute.arch.add_packed_f32x2(c, d)
            pairs[0, i], pairs[1, i] = cute.arch.add_packed_f32x2(ab, cd)
        even = (pairs[0, 0] + pairs[0, 2]) + (pairs[0, 1] + pairs[0, 3])
        odd = (pairs[1, 0] + pairs[1, 2]) + (pairs[1, 1] + pairs[1, 3])
        inv_rms = cute.math.rsqrt((even + odd) * (1.0 / 64.0) + 1.0e-5, fastmath=True)
        pair_scale = (inv_rms, inv_rms)
        for i in cutlass.range_constexpr(12):
            lo = 2 * i
            hi = lo + 24
            a = cute.arch.mul_packed_f32x2(_val_pair(values, lo), pair_scale)
            b = cute.arch.mul_packed_f32x2(_val_pair(values, hi), pair_scale)
            ls = cute.arch.mul_packed_f32x2(b, _val_pair(sin_row, lo))
            rs = cute.arch.mul_packed_f32x2(a, _val_pair(sin_row, hi))
            values[lo], values[lo + 1] = cute.arch.fma_packed_f32x2(a, _val_pair(cos_row, lo), ls)
            values[hi], values[hi + 1] = cute.arch.fma_packed_f32x2(b, _val_pair(cos_row, hi), rs)
        for i in cutlass.range_constexpr(8):
            j = 48 + 2 * i
            values[j], values[j + 1] = cute.arch.mul_packed_f32x2(_val_pair(values, j), pair_scale)
        scores.store(values.load().to(F16))

    class _VaeQkvQkRopeSm100:
        """SM100 8-CTA preferred (4,2) fallback (2,2) dual-mcast persistent CLC Video VAE QKV kernel."""

        def __init__(self):
            self.acc_dtype = F32
            self.cta_group = tcgen05.CtaGroup.TWO
            self.mma_tiler_mn = (256, 256)
            self.k_tile = 64
            self.mma_tiler = (256, 256, self.k_tile)
            self.out_cta_tile = (128, 256)
            self.epi_tile = (128, 64)
            self.cluster_shape_mn = (2, 2)
            self.preferred_cluster_mn = (4, 2)
            self.slot_m = 4
            self.slot_n = 2
            self.num_n_tiles = VAE_QKV_QKV_DIM // 256  # 24
            self.num_n_clusters = self.num_n_tiles // self.slot_n  # 12
            self.num_ab_stage = 6
            self.num_acc_stage = 2
            self.num_c_stage = 2
            self.clc_stages = 3
            self.epilogue_warp_id = (0, 1, 2, 3)
            self.mma_warp_id = 4
            self.tma_warp_id = 5
            self.sched_warp_id = 6
            self.threads_per_cta = 32 * 7
            self.epilog_sync_bar_id = 1
            self.tmem_alloc_sync_bar_id = 2

        def _setup_attributes(self):
            mma_op = tcgen05.MmaF16BF16Op(
                F16,
                F32,
                (self.mma_tiler_mn[0], self.mma_tiler_mn[1], 16),
                self.cta_group,
                tcgen05.OperandSource.SMEM,
                tcgen05.OperandMajorMode.K,
                tcgen05.OperandMajorMode.K,
            )
            self.tiled_mma = cute.make_tiled_mma(mma_op)
            thr_id = self.tiled_mma.thr_id.shape

            self.cluster_layout_vmnk = cute.tiled_divide(
                cute.make_layout((*self.cluster_shape_mn, 1)),
                (thr_id,),
            )
            self.pref_cluster_layout_vmnk = cute.tiled_divide(
                cute.make_layout((*self.preferred_cluster_mn, 1)),
                (thr_id,),
            )
            self.a_smem_layout_staged = sm100.make_smem_layout_a(
                self.tiled_mma, self.mma_tiler, F16, self.num_ab_stage
            )
            self.b_smem_layout_staged = sm100.make_smem_layout_b(
                self.tiled_mma, self.mma_tiler, F16, self.num_ab_stage
            )
            epi_layout = (
                cute.make_layout(self.epi_tile[0]),
                cute.make_layout(self.epi_tile[1]),
            )
            self.c_smem_layout_staged = sm100.make_smem_layout_epi(
                F16, utils.LayoutEnum.ROW_MAJOR, epi_layout, self.num_c_stage
            )
            self.num_tmem_alloc_cols = self.mma_tiler_mn[1] * self.num_acc_stage

        @cute.jit
        def __call__(
            self,
            mX: cute.Tensor,  # (S, 2048) FP16
            mW: cute.Tensor,  # (6144, 2048) FP16
            mBias: cute.Tensor,  # (6144,) FP16
            mCos: cute.Tensor,  # (S, 48) FP32
            mSin: cute.Tensor,  # (S, 48) FP32
            mQ: cute.Tensor,  # (S, 2048) FP16
            mK: cute.Tensor,  # (S, 2048) FP16
            mV: cute.Tensor,  # (S, 2048) FP16
            stream,
        ):
            S = mX.shape[0]
            a = cute.make_tensor(
                mX.iterator,
                cute.make_layout((S, VAE_QKV_HIDDEN_DIM, 1), stride=(VAE_QKV_HIDDEN_DIM, 1, 0)),
            )
            b = cute.make_tensor(
                mW.iterator,
                cute.make_layout(
                    (VAE_QKV_QKV_DIM, VAE_QKV_HIDDEN_DIM, 1),
                    stride=(VAE_QKV_HIDDEN_DIM, 1, 0),
                ),
            )
            q_2d = cute.make_tensor(
                mQ.iterator,
                cute.make_layout((S, VAE_QKV_HIDDEN_DIM), stride=(VAE_QKV_HIDDEN_DIM, 1)),
            )
            k_2d = cute.make_tensor(
                mK.iterator,
                cute.make_layout((S, VAE_QKV_HIDDEN_DIM), stride=(VAE_QKV_HIDDEN_DIM, 1)),
            )
            v_2d = cute.make_tensor(
                mV.iterator,
                cute.make_layout((S, VAE_QKV_HIDDEN_DIM), stride=(VAE_QKV_HIDDEN_DIM, 1)),
            )

            self._setup_attributes()
            tiled_mma = self.tiled_mma
            atom_thr_size = cute.size(tiled_mma.thr_id.shape)

            a_smem_stage = cute.slice_(self.a_smem_layout_staged, (None, None, None, 0))
            b_smem_stage = cute.slice_(self.b_smem_layout_staged, (None, None, None, 0))

            def make_ab_atoms(cluster_mn, cluster_layout_vmnk):
                a_op = utils.sm100.cluster_shape_to_tma_atom_A(cluster_mn, tiled_mma.thr_id)
                atom_a, tensor_a = cute.nvgpu.make_tiled_tma_atom_A(
                    a_op,
                    a,
                    a_smem_stage,
                    self.mma_tiler,
                    tiled_mma,
                    cluster_layout_vmnk.shape,
                )
                b_op = utils.sm100.cluster_shape_to_tma_atom_B(cluster_mn, tiled_mma.thr_id)
                atom_b, tensor_b = cute.nvgpu.make_tiled_tma_atom_B(
                    b_op,
                    b,
                    b_smem_stage,
                    self.mma_tiler,
                    tiled_mma,
                    cluster_layout_vmnk.shape,
                )
                return atom_a, tensor_a, atom_b, tensor_b

            tma_atom_a, tma_tensor_a, tma_atom_b, tma_tensor_b = make_ab_atoms(
                self.cluster_shape_mn, self.cluster_layout_vmnk
            )
            tma_atom_a_p, tma_tensor_a_p, tma_atom_b_p, tma_tensor_b_p = make_ab_atoms(
                self.preferred_cluster_mn, self.pref_cluster_layout_vmnk
            )

            a_copy_size = cute.size_in_bytes(F16, a_smem_stage)
            b_copy_size = cute.size_in_bytes(F16, b_smem_stage)
            self.num_tma_load_bytes = (a_copy_size + b_copy_size) * atom_thr_size

            epi_layout = (
                cute.make_layout(self.epi_tile[0]),
                cute.make_layout(self.epi_tile[1]),
            )
            out_stage = cute.slice_(self.c_smem_layout_staged, (None, None, 0))
            store_op = cpasync.CopyBulkTensorTileS2GOp()
            store_q, mQ_tma = cpasync.make_tiled_tma_atom(store_op, q_2d, out_stage, epi_layout)
            store_k, mK_tma = cpasync.make_tiled_tma_atom(store_op, k_2d, out_stage, epi_layout)
            store_v, mV_tma = cpasync.make_tiled_tma_atom(store_op, v_2d, out_stage, epi_layout)

            slot_tile_m = self.out_cta_tile[0] * self.slot_m
            num_m_clusters = (S + (slot_tile_m - 1)) // slot_tile_m
            num_slot_tiles = num_m_clusters * self.num_n_clusters
            grid = (self.slot_m, self.slot_n, num_slot_tiles)

            self._kernel(
                tiled_mma,
                tma_atom_a_p,
                tma_tensor_a_p,
                tma_atom_b_p,
                tma_tensor_b_p,
                tma_atom_a,
                tma_tensor_a,
                tma_atom_b,
                tma_tensor_b,
                store_q,
                mQ_tma,
                store_k,
                mK_tma,
                store_v,
                mV_tma,
                mBias,
                mCos,
                mSin,
                self.pref_cluster_layout_vmnk,
                self.cluster_layout_vmnk,
                self.a_smem_layout_staged,
                self.b_smem_layout_staged,
                self.c_smem_layout_staged,
                S,
            ).launch(
                grid=grid,
                block=[self.threads_per_cta, 1, 1],
                cluster=(*self.preferred_cluster_mn, 1),
                fallback_cluster=(*self.cluster_shape_mn, 1),
                stream=stream,
                smem_merge_branch_allocs=True,
            )

        @cute.jit
        def _clc_next(self, clc_pipeline, clc_state, clc_response_ptr, x_in_cl, y_in_cl):
            clc_pipeline.consumer_wait(clc_state)
            resp_ptr = (clc_response_ptr + clc_state.index * 4).align(16)
            rx, ry, rz, vld = cute.arch.clc_response(resp_ptr)
            cute.arch.fence_proxy("async.shared", space="cta")
            clc_pipeline.consumer_release(clc_state)
            clc_state.advance()
            return rx + x_in_cl, ry + y_in_cl, rz, vld != 0, clc_state

        @cute.kernel
        def _kernel(
            self,
            tiled_mma: cute.TiledMma,
            tma_atom_a_p: cute.CopyAtom,
            mA_mkl_p: cute.Tensor,
            tma_atom_b_p: cute.CopyAtom,
            mB_nkl_p: cute.Tensor,
            tma_atom_a: cute.CopyAtom,
            mA_mkl: cute.Tensor,
            tma_atom_b: cute.CopyAtom,
            mB_nkl: cute.Tensor,
            store_q: cute.CopyAtom,
            mQ_tma: cute.Tensor,
            store_k: cute.CopyAtom,
            mK_tma: cute.Tensor,
            store_v: cute.CopyAtom,
            mV_tma: cute.Tensor,
            mBias: cute.Tensor,
            mCos: cute.Tensor,
            mSin: cute.Tensor,
            pref_cluster_layout_vmnk: cute.Layout,
            cluster_layout_vmnk: cute.Layout,
            a_smem_layout_staged: cute.ComposedLayout,
            b_smem_layout_staged: cute.ComposedLayout,
            c_smem_layout_staged: cute.ComposedLayout,
            S: cutlass.Int32,
        ):
            cbdim_x, cbdim_y, _ = cute.arch.block_in_cluster_dim()
            if cbdim_x == self.preferred_cluster_mn[0] and cbdim_y == self.preferred_cluster_mn[1]:
                self._body(
                    tiled_mma,
                    tma_atom_a_p,
                    mA_mkl_p,
                    tma_atom_b_p,
                    mB_nkl_p,
                    store_q,
                    mQ_tma,
                    store_k,
                    mK_tma,
                    store_v,
                    mV_tma,
                    mBias,
                    mCos,
                    mSin,
                    pref_cluster_layout_vmnk,
                    a_smem_layout_staged,
                    b_smem_layout_staged,
                    c_smem_layout_staged,
                    S,
                    self.preferred_cluster_mn,
                )
            else:
                self._body(
                    tiled_mma,
                    tma_atom_a,
                    mA_mkl,
                    tma_atom_b,
                    mB_nkl,
                    store_q,
                    mQ_tma,
                    store_k,
                    mK_tma,
                    store_v,
                    mV_tma,
                    mBias,
                    mCos,
                    mSin,
                    cluster_layout_vmnk,
                    a_smem_layout_staged,
                    b_smem_layout_staged,
                    c_smem_layout_staged,
                    S,
                    self.cluster_shape_mn,
                )

        @cute.jit
        def _body(
            self,
            tiled_mma: cute.TiledMma,
            tma_atom_a: cute.CopyAtom,
            mA_mkl: cute.Tensor,
            tma_atom_b: cute.CopyAtom,
            mB_nkl: cute.Tensor,
            store_q: cute.CopyAtom,
            mQ_tma: cute.Tensor,
            store_k: cute.CopyAtom,
            mK_tma: cute.Tensor,
            store_v: cute.CopyAtom,
            mV_tma: cute.Tensor,
            mBias: cute.Tensor,
            mCos: cute.Tensor,
            mSin: cute.Tensor,
            cluster_layout_vmnk: cute.Layout,
            a_smem_layout_staged: cute.ComposedLayout,
            b_smem_layout_staged: cute.ComposedLayout,
            c_smem_layout_staged: cute.ComposedLayout,
            S: cutlass.Int32,
            cluster_shape_mn: cutlass.Constexpr,
        ):
            warp_idx = cute.arch.make_warp_uniform(cute.arch.warp_idx())
            tid, _, _ = cute.arch.thread_idx()

            if warp_idx == self.tma_warp_id:
                cpasync.prefetch_descriptor(tma_atom_a)
                cpasync.prefetch_descriptor(tma_atom_b)
            if warp_idx == self.epilogue_warp_id[0]:
                cpasync.prefetch_descriptor(store_q)
                cpasync.prefetch_descriptor(store_k)
                cpasync.prefetch_descriptor(store_v)

            atom_thr_size = cute.size(tiled_mma.thr_id.shape)
            bidx, bidy, bidz = cute.arch.block_idx()
            mma_tile_coord_v = bidx % atom_thr_size
            is_leader_cta = mma_tile_coord_v == 0
            pairs_per_slot = self.slot_m // atom_thr_size
            cta_rank_in_cluster = cute.arch.make_warp_uniform(cute.arch.block_idx_in_cluster())
            block_in_cluster_coord_vmnk = cluster_layout_vmnk.get_flat_coord(cta_rank_in_cluster)
            x_in_cl = (
                block_in_cluster_coord_vmnk[0] + block_in_cluster_coord_vmnk[1] * atom_thr_size
            )
            y_in_cl = block_in_cluster_coord_vmnk[2]

            @cute.struct
            class SharedStorage:
                ab_full_mbar_ptr: cute.struct.MemRange[cutlass.Int64, self.num_ab_stage * 2]
                acc_full_mbar_ptr: cute.struct.MemRange[cutlass.Int64, self.num_acc_stage * 2]
                tmem_dealloc_mbar: cutlass.Int64
                tmem_holding_buf: cutlass.Int32
                clc_mbar_ptr: cute.struct.MemRange[cutlass.Int64, self.clc_stages * 2]
                clc_response: cute.struct.Align[
                    cute.struct.MemRange[cutlass.Int32, self.clc_stages * 4], 16
                ]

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

            acc_pipe = pipeline.PipelineUmmaAsync.create(
                barrier_storage=storage.acc_full_mbar_ptr.data_ptr(),
                num_stages=self.num_acc_stage,
                producer_group=pipeline.CooperativeGroup(pipeline.Agent.Thread),
                consumer_group=pipeline.CooperativeGroup(
                    pipeline.Agent.Thread, len(self.epilogue_warp_id) * 2
                ),
                cta_layout_vmnk=cluster_layout_vmnk,
                defer_sync=True,
            )

            cluster_size = cluster_shape_mn[0] * cluster_shape_mn[1]
            num_role_warps = 2 + len(self.epilogue_warp_id)
            clc_pipeline = pipeline.PipelineClcFetchAsync.create(
                barrier_storage=storage.clc_mbar_ptr.data_ptr(),
                num_stages=self.clc_stages,
                producer_group=pipeline.CooperativeGroup(pipeline.Agent.Thread),
                consumer_group=pipeline.CooperativeGroup(
                    pipeline.Agent.Thread, 32 * (1 + cluster_size * num_role_warps)
                ),
                tx_count=16,
                cta_layout_vmnk=cluster_layout_vmnk,
                defer_sync=True,
            )
            clc_response_ptr = storage.clc_response.data_ptr()
            clc_state = pipeline.make_pipeline_state(
                pipeline.PipelineUserType.Consumer, self.clc_stages
            )

            tmem_alloc_barrier = pipeline.NamedBarrier(
                barrier_id=self.tmem_alloc_sync_bar_id,
                num_threads=32 * len((self.mma_warp_id, *self.epilogue_warp_id)),
            )
            tmem = utils.TmemAllocator(
                storage.tmem_holding_buf.ptr,
                barrier_for_retrieve=tmem_alloc_barrier,
                allocator_warp_id=self.epilogue_warp_id[0],
                is_two_cta=True,
                two_cta_tmem_dealloc_mbar_ptr=storage.tmem_dealloc_mbar.ptr,
            )

            pipeline_init_arrive(cluster_shape_mn=cluster_shape_mn, is_relaxed=True)

            sA = smem.allocate_tensor(
                element_type=F16,
                layout=a_smem_layout_staged.outer,
                byte_alignment=128,
                swizzle=a_smem_layout_staged.inner,
            )
            sB = smem.allocate_tensor(
                element_type=F16,
                layout=b_smem_layout_staged.outer,
                byte_alignment=128,
                swizzle=b_smem_layout_staged.inner,
            )
            sOut = smem.allocate_tensor(
                element_type=F16,
                layout=c_smem_layout_staged.outer,
                byte_alignment=128,
                swizzle=c_smem_layout_staged.inner,
            )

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
            k_tile_cnt = cute.size(gA_mkl, mode=[3])

            thr_mma = tiled_mma.get_slice(mma_tile_coord_v)
            tCgA = thr_mma.partition_A(gA_mkl)
            tCgB = thr_mma.partition_B(gB_nkl)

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

            pipeline_init_wait(cluster_shape_mn=cluster_shape_mn)

            tmem.allocate(self.num_tmem_alloc_cols)
            if warp_idx != self.tma_warp_id and warp_idx != self.sched_warp_id:
                tmem.wait_for_alloc()

            # CLC scheduler warp (3-stage lookahead)
            if warp_idx == self.sched_warp_id:
                if cta_rank_in_cluster == 0:
                    clc_prod_state = pipeline.make_pipeline_state(
                        pipeline.PipelineUserType.ProducerConsumer, self.clc_stages
                    )
                    valid = cutlass.Boolean(True)
                    while valid:
                        clc_pipeline.producer_acquire(clc_prod_state)
                        mbar_addr = clc_pipeline.producer_get_barrier(clc_prod_state)
                        q_resp = (clc_response_ptr + clc_prod_state.index * 4).align(16)
                        with cute.arch.elect_one():
                            cute.arch.issue_clc_query(mbar_addr, q_resp)
                        clc_prod_state.advance()
                        _, _, _, valid, clc_state = self._clc_next(
                            clc_pipeline, clc_state, clc_response_ptr, 0, 0
                        )
                    clc_pipeline.producer_tail(clc_prod_state)

            # TMA load warp (A=EVICT_LAST, B=EVICT_LAST -> keep both inputs hot over QKV writes)
            if warp_idx == self.tma_warp_id:
                tile_idx = bidz
                x_cta = bidx
                y_cta = bidy
                valid = cutlass.Boolean(True)
                while valid:
                    m_cl = tile_idx // self.num_n_clusters
                    n_cl = tile_idx - m_cl * self.num_n_clusters
                    pair_in_slot = x_cta // atom_thr_size
                    m_tile = m_cl * pairs_per_slot + pair_in_slot
                    n_tile = n_cl * self.slot_n + y_cta
                    tAgA_slice = tAgA[(None, m_tile, None, 0)]
                    tBgB_slice = tBgB[(None, n_tile, None, 0)]

                    ab_producer.reset()
                    peek_ab_empty_status = ab_producer.try_acquire()
                    for _k_tile in cutlass.range(0, k_tile_cnt, 1, unroll=1):
                        handle = ab_producer.acquire_and_advance(peek_ab_empty_status)
                        cute.copy(
                            tma_atom_a,
                            tAgA_slice[(None, handle.count)],
                            tAsA[(None, handle.index)],
                            tma_bar_ptr=handle.barrier,
                            mcast_mask=a_full_mcast_mask,
                            cache_policy=cutlass.Int64(_L2_EVICT_LAST),
                        )
                        cute.copy(
                            tma_atom_b,
                            tBgB_slice[(None, handle.count)],
                            tBsB[(None, handle.index)],
                            tma_bar_ptr=handle.barrier,
                            mcast_mask=b_full_mcast_mask,
                            cache_policy=cutlass.Int64(_L2_EVICT_LAST),
                        )
                        peek_ab_empty_status = cutlass.Boolean(1)
                        if handle.count + 1 < k_tile_cnt:
                            peek_ab_empty_status = ab_producer.try_acquire()

                    x_cta, y_cta, tile_idx, valid, clc_state = self._clc_next(
                        clc_pipeline, clc_state, clc_response_ptr, x_in_cl, y_in_cl
                    )
                ab_producer.tail()

            # MMA warp
            if warp_idx == self.mma_warp_id:
                tmem_ptr = tmem.retrieve_ptr(self.acc_dtype)
                tCtAcc_base = cute.make_tensor(tmem_ptr, tCtAcc_fake.layout)
                acc_producer_state = pipeline.make_pipeline_state(
                    pipeline.PipelineUserType.Producer, self.num_acc_stage
                )
                tile_idx = bidz
                x_cta = bidx
                valid = cutlass.Boolean(True)
                while valid:
                    m_cl = tile_idx // self.num_n_clusters
                    pair_row0 = (
                        m_cl * self.slot_m + (x_cta - mma_tile_coord_v)
                    ) * self.out_cta_tile[0]
                    pair_active = pair_row0 < S

                    tCtAcc0 = tCtAcc_base[(None, None, None, acc_producer_state.index)]
                    ab_consumer.reset()
                    peek_ab_full_status = cutlass.Boolean(1)
                    if is_leader_cta:
                        peek_ab_full_status = ab_consumer.try_wait()
                        acc_pipe.producer_acquire(acc_producer_state)

                    if pair_active:
                        for k_tile in cutlass.range(0, k_tile_cnt, 1, unroll=1):
                            if is_leader_cta:
                                handle = ab_consumer.wait_and_advance(peek_ab_full_status)
                                tile_crd = (None, None, None, handle.index)
                                tiled_mma.set(tcgen05.Field.ACCUMULATE, k_tile != 0)
                                cute.gemm(
                                    tiled_mma,
                                    tCtAcc0,
                                    tCrA[tile_crd],
                                    tCrB[tile_crd],
                                    tCtAcc0,
                                )
                                handle.release()
                                peek_ab_full_status = cutlass.Boolean(1)
                                if handle.count + 1 < k_tile_cnt:
                                    peek_ab_full_status = ab_consumer.try_wait()
                    else:
                        for _k_tile in cutlass.range(k_tile_cnt, unroll=1):
                            if is_leader_cta:
                                handle = ab_consumer.wait_and_advance(peek_ab_full_status)
                                handle.release()
                                peek_ab_full_status = cutlass.Boolean(1)
                                if handle.count + 1 < k_tile_cnt:
                                    peek_ab_full_status = ab_consumer.try_wait()

                    if is_leader_cta:
                        acc_pipe.producer_commit(acc_producer_state)
                    acc_producer_state.advance()

                    x_cta, _, tile_idx, valid, clc_state = self._clc_next(
                        clc_pipeline, clc_state, clc_response_ptr, x_in_cl, y_in_cl
                    )
                acc_pipe.producer_tail(acc_producer_state)

            # Epilogue warps (0..3): zero-spill in-place norm+RoPE + 1-barrier hoisted TMA store
            if warp_idx < self.mma_warp_id:
                tmem_ptr = tmem.retrieve_ptr(self.acc_dtype)
                tCtAcc_base = cute.make_tensor(tmem_ptr, tCtAcc_fake.layout)

                c_proto = tCtAcc_base[(None, None), 0, 0, 0]
                heads_proto = cute.flat_divide(c_proto, self.epi_tile)
                t2r_atom = cute.make_copy_atom(tcgen05.Ld32x32bOp(tcgen05.Repetition.x64), F32)
                t2r = tcgen05.make_tmem_copy(t2r_atom, heads_proto[None, None, 0, 0])
                thread_copy = t2r.get_slice(tid)
                coord_head = thread_copy.partition_D(cute.make_identity_tensor(self.epi_tile))
                output_slots = thread_copy.partition_D(sOut)

                row_cos = cute.make_rmem_tensor((VAE_QKV_ROTARY_DIM,), F32)
                row_sin = cute.make_rmem_tensor((VAE_QKV_ROTARY_DIM,), F32)
                regs = cute.make_rmem_tensor(coord_head.shape, F32)
                scores = cute.make_rmem_tensor(coord_head.shape, F16)
                bias_view = cute.make_tensor(scores.iterator, cute.make_layout(VAE_QKV_HEAD_DIM))
                bias_heads = cute.make_tensor(
                    mBias.iterator,
                    cute.make_layout((96, VAE_QKV_HEAD_DIM), stride=(VAE_QKV_HEAD_DIM, 1)),
                )

                epilog_sync_barrier = pipeline.NamedBarrier(
                    barrier_id=self.epilog_sync_bar_id, num_threads=128
                )
                is_store_warp = warp_idx == self.epilogue_warp_id[0]

                gQ = cute.local_tile(mQ_tma, self.epi_tile, (None, None))
                gK = cute.local_tile(mK_tma, self.epi_tile, (None, None))
                gV = cute.local_tile(mV_tma, self.epi_tile, (None, None))
                bSG_sQ, bSG_gQ = cpasync.tma_partition(
                    store_q,
                    0,
                    cute.make_layout(1),
                    cute.group_modes(sOut, 0, 2),
                    cute.group_modes(gQ, 0, 2),
                )
                bSG_sK, bSG_gK = cpasync.tma_partition(
                    store_k,
                    0,
                    cute.make_layout(1),
                    cute.group_modes(sOut, 0, 2),
                    cute.group_modes(gK, 0, 2),
                )
                bSG_sV, bSG_gV = cpasync.tma_partition(
                    store_v,
                    0,
                    cute.make_layout(1),
                    cute.group_modes(sOut, 0, 2),
                    cute.group_modes(gV, 0, 2),
                )

                acc_cs = pipeline.make_pipeline_state(
                    pipeline.PipelineUserType.Consumer, self.num_acc_stage
                )

                tile_idx = bidz
                x_cta = bidx
                y_cta = bidy
                heads_emitted = cutlass.Int32(0)
                valid = cutlass.Boolean(True)
                while valid:
                    m_cl = tile_idx // self.num_n_clusters
                    n_cl = tile_idx - m_cl * self.num_n_clusters
                    cta_m = m_cl * self.slot_m + x_cta
                    nt = n_cl * self.slot_n + y_cta

                    if cta_m * self.out_cta_tile[0] < S:
                        is_qk = nt < 16
                        region = nt // 8
                        row = cutlass.min(cta_m * self.out_cta_tile[0] + tid, S - 1)
                        if is_qk:
                            cute.autovec_copy(mCos[row, None], row_cos)
                            cute.autovec_copy(mSin[row, None], row_sin)
                            for jj in cutlass.range_constexpr(VAE_QKV_HALF_ROTARY_DIM):
                                row_sin[jj] = -row_sin[jj]

                        acc_pipe.consumer_wait(acc_cs)
                        c_tile = tCtAcc_base[(None, None), 0, 0, acc_cs.index]
                        heads = cute.flat_divide(c_tile, self.epi_tile)
                        source = thread_copy.partition_S(heads)

                        for h in cutlass.range_constexpr(4):
                            packed_head = nt * 4 + h
                            head_in_region = packed_head % VAE_QKV_NUM_HEADS

                            cute.autovec_copy(bias_heads[packed_head, None], bias_view)
                            cute.copy(t2r, source[None, None, None, 0, h], regs)

                            if cutlass.const_expr(h == 3):
                                cute.arch.fence_view_async_tmem_load()
                                with cute.arch.elect_one():
                                    acc_pipe.consumer_release(acc_cs)
                                acc_cs.advance()

                            projected = (regs.load() + scores.load().to(F32)).to(F16)
                            if is_qk:
                                regs.store(projected.to(F32))
                                _rotate_head_inplace(regs, row_cos, row_sin, scores)
                            else:
                                scores.store(projected)

                            c_buffer = heads_emitted % self.num_c_stage
                            cute.autovec_copy(scores, output_slots[None, None, None, c_buffer])
                            cute.arch.fence_proxy("async.shared", space="cta")
                            if is_store_warp:
                                cute.arch.cp_async_bulk_wait_group(self.num_c_stage - 2, read=True)
                            epilog_sync_barrier.arrive_and_wait()
                            if is_store_warp:
                                if region == 0:
                                    cute.copy(
                                        store_q,
                                        bSG_sQ[(None, c_buffer)],
                                        bSG_gQ[(None, cta_m, head_in_region)],
                                        cache_policy=cutlass.Int64(_L2_EVICT_FIRST),
                                    )
                                elif region == 1:
                                    cute.copy(
                                        store_k,
                                        bSG_sK[(None, c_buffer)],
                                        bSG_gK[(None, cta_m, head_in_region)],
                                        cache_policy=cutlass.Int64(_L2_EVICT_FIRST),
                                    )
                                else:
                                    cute.copy(
                                        store_v,
                                        bSG_sV[(None, c_buffer)],
                                        bSG_gV[(None, cta_m, head_in_region)],
                                        cache_policy=cutlass.Int64(_L2_EVICT_FIRST),
                                    )
                                cute.arch.cp_async_bulk_commit_group()
                            heads_emitted += 1
                    else:
                        acc_pipe.consumer_wait(acc_cs)
                        with cute.arch.elect_one():
                            acc_pipe.consumer_release(acc_cs)
                        acc_cs.advance()

                    x_cta, y_cta, tile_idx, valid, clc_state = self._clc_next(
                        clc_pipeline, clc_state, clc_response_ptr, x_in_cl, y_in_cl
                    )

                if is_store_warp:
                    cute.arch.cp_async_bulk_wait_group(0, read=False)
                epilog_sync_barrier.arrive_and_wait()
                tmem.relinquish_alloc_permit()
                tmem.free(tmem_ptr)

    _VaeQkvQkRopeSm100._kernel.set_name_prefix(
        _VaeQkvQkRopeSm100.__name__,
        remove_cutlass_symbol=True,
        keep_mangled_name=False,
    )

    _compiled: dict[int, object] = {}

    def _get_compiled_kernel(device_index: int):
        executable = _compiled.get(device_index)
        if executable is not None:
            return executable
        kernel = _VaeQkvQkRopeSm100()
        rows = cute.sym_int()
        x_fake = cute.runtime.make_fake_tensor(
            F16, (rows, VAE_QKV_HIDDEN_DIM), stride=(VAE_QKV_HIDDEN_DIM, 1), assumed_align=32
        )
        w_fake = cute.runtime.make_fake_tensor(
            F16,
            (VAE_QKV_QKV_DIM, VAE_QKV_HIDDEN_DIM),
            stride=(VAE_QKV_HIDDEN_DIM, 1),
            assumed_align=32,
        )
        b_fake = cute.runtime.make_fake_tensor(
            F16, (VAE_QKV_QKV_DIM,), stride=(1,), assumed_align=32
        )
        cos_fake = cute.runtime.make_fake_tensor(
            F32, (rows, VAE_QKV_ROTARY_DIM), stride=(VAE_QKV_ROTARY_DIM, 1), assumed_align=16
        )
        sin_fake = cute.runtime.make_fake_tensor(
            F32, (rows, VAE_QKV_ROTARY_DIM), stride=(VAE_QKV_ROTARY_DIM, 1), assumed_align=16
        )
        q_fake = cute.runtime.make_fake_tensor(
            F16, (rows, VAE_QKV_HIDDEN_DIM), stride=(VAE_QKV_HIDDEN_DIM, 1), assumed_align=32
        )
        k_fake = cute.runtime.make_fake_tensor(
            F16, (rows, VAE_QKV_HIDDEN_DIM), stride=(VAE_QKV_HIDDEN_DIM, 1), assumed_align=32
        )
        v_fake = cute.runtime.make_fake_tensor(
            F16, (rows, VAE_QKV_HIDDEN_DIM), stride=(VAE_QKV_HIDDEN_DIM, 1), assumed_align=32
        )
        executable = cute.compile(
            kernel,
            x_fake,
            w_fake,
            b_fake,
            cos_fake,
            sin_fake,
            q_fake,
            k_fake,
            v_fake,
            make_fake_stream(use_tvm_ffi_env_stream=True),
            options="--enable-tvm-ffi",
        )
        _compiled[device_index] = executable
        return executable

    def _run_vae_qkv_qk_rope_cute(x, weight, bias, cos, sin, q_out, k_out, v_out):
        device_index = x.device.index if x.device.index is not None else torch.cuda.current_device()
        executable = _get_compiled_kernel(device_index)
        rows = x.shape[0] * x.shape[1]
        executable(
            x.view(rows, VAE_QKV_HIDDEN_DIM),
            weight,
            bias,
            cos.view(rows, VAE_QKV_ROTARY_DIM),
            sin.view(rows, VAE_QKV_ROTARY_DIM),
            q_out.view(rows, VAE_QKV_HIDDEN_DIM),
            k_out.view(rows, VAE_QKV_HIDDEN_DIM),
            v_out.view(rows, VAE_QKV_HIDDEN_DIM),
        )


def vae_qkv_qk_rope_cute_available() -> bool:
    """Return True when Blackwell SM100+ CuTe-DSL fused Video VAE QKV+QK-Norm+RoPE is usable."""
    return _CUTE_AVAILABLE and torch.cuda.is_available() and get_sm_version() in (100, 103)


def _ensure_aligned_32(t: torch.Tensor) -> torch.Tensor:
    """Ensure ``t`` is contiguous and 32-byte aligned for TMA / vectorized loads."""
    if not t.is_contiguous():
        t = t.contiguous()
    if t.data_ptr() % 32 != 0:
        t = t.clone()
    return t


@torch.library.custom_op(
    "trtllm::minimax_h3_v2_vae_qkv_qk_rope_cute_u4",
    mutates_args=(),
    device_types="cuda",
    tags=(torch.Tag.needs_fixed_stride_order,),
)
def _vae_qkv_qk_rope_cute_op(
    x: torch.Tensor,
    weight: torch.Tensor,
    bias: torch.Tensor,
    cos: torch.Tensor,
    sin: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Opaque Blackwell SM100+ CuTe-DSL fused QKV GEMM + bias + QK-RMSNorm + partial 48/64 RoPE."""
    if not _CUTE_AVAILABLE:
        raise RuntimeError("CuTe-DSL (nvidia-cutlass-dsl) or tvm_ffi is not available")
    if not x.is_cuda or x.dtype != torch.float16 or x.ndim != 3 or x.shape[2] != VAE_QKV_HIDDEN_DIM:
        raise ValueError(
            f"Expected CUDA FP16 x of shape [B, T, {VAE_QKV_HIDDEN_DIM}], got {tuple(x.shape)} {x.dtype}"
        )
    if (
        weight.device != x.device
        or weight.dtype != torch.float16
        or weight.shape != (VAE_QKV_QKV_DIM, VAE_QKV_HIDDEN_DIM)
    ):
        raise ValueError(
            f"Expected CUDA FP16 weight [{VAE_QKV_QKV_DIM}, {VAE_QKV_HIDDEN_DIM}] on x.device, "
            f"got {tuple(weight.shape)} {weight.dtype}"
        )
    if bias.device != x.device or bias.dtype != torch.float16 or bias.shape != (VAE_QKV_QKV_DIM,):
        raise ValueError(
            f"Expected CUDA FP16 bias [{VAE_QKV_QKV_DIM}] on x.device, got {tuple(bias.shape)} {bias.dtype}"
        )
    batch, seq_len, _ = x.shape
    expected_rope = (batch, seq_len, VAE_QKV_ROTARY_DIM)
    for table, name in ((cos, "cos"), (sin, "sin")):
        if (
            table.device != x.device
            or table.dtype != torch.float32
            or tuple(table.shape) != expected_rope
        ):
            raise ValueError(
                f"Expected CUDA FP32 {name} of shape {expected_rope} on x.device, "
                f"got {tuple(table.shape)} {table.dtype}"
            )

    out_shape = (batch, seq_len, VAE_QKV_NUM_HEADS, VAE_QKV_HEAD_DIM)
    q_out = torch.empty(out_shape, dtype=torch.float16, device=x.device)
    k_out = torch.empty(out_shape, dtype=torch.float16, device=x.device)
    v_out = torch.empty(out_shape, dtype=torch.float16, device=x.device)
    if batch == 0 or seq_len == 0:
        return q_out, k_out, v_out

    x_c = _ensure_aligned_32(x)
    w_c = _ensure_aligned_32(weight)
    b_c = _ensure_aligned_32(bias)
    cos_c = _ensure_aligned_32(cos)
    sin_c = _ensure_aligned_32(sin)

    with torch.cuda.device(x_c.device):
        _run_vae_qkv_qk_rope_cute(x_c, w_c, b_c, cos_c, sin_c, q_out, k_out, v_out)
    return q_out, k_out, v_out


@_vae_qkv_qk_rope_cute_op.register_fake
def _(
    x: torch.Tensor,
    weight: torch.Tensor,
    bias: torch.Tensor,
    cos: torch.Tensor,
    sin: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    out_shape = (x.shape[0], x.shape[1], VAE_QKV_NUM_HEADS, VAE_QKV_HEAD_DIM)
    return (
        x.new_empty(out_shape, dtype=torch.float16),
        x.new_empty(out_shape, dtype=torch.float16),
        x.new_empty(out_shape, dtype=torch.float16),
    )


def vae_qkv_qk_rope_cute(
    x: torch.Tensor,
    weight: torch.Tensor,
    bias: torch.Tensor,
    cos: torch.Tensor,
    sin: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Blackwell SM100+ CuTe-DSL fused Video VAE QKV GEMM + bias + QK-RMSNorm + partial 48/64 RoPE."""
    if torch.is_grad_enabled() and any(t.requires_grad for t in (x, weight, bias, cos, sin)):
        raise ValueError(
            "MiniMax-H3 CuTe-DSL fused Video VAE QKV+QK-Norm+RoPE does not support autograd"
        )
    return torch.ops.trtllm.minimax_h3_v2_vae_qkv_qk_rope_cute_u4(x, weight, bias, cos, sin)
