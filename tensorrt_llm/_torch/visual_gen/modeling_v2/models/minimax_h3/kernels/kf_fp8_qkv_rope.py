# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""MiniMax-H3 Blackwell SM100 CuTe-DSL fused static-FP8 QKV GEMM + QK-RMSNorm + Partial RoPE.

Harvested from Kernel Factory campaign ``jv876d1asx6rn9wsaqwnef8yxw`` round ``r01``
(candidate ``39a4830beeefb05a61909eed82f44459c2a97e5ebd8b4f1c2422317f28c4e799``,
``h3_fp8_singleton_transposed_nt8``, 2.724 ms on B200, 65/65 correct).

Tensor contracts:
    - ``x``: ``[M, 5376]`` ``float8_e4m3fn`` contiguous CUDA
    - ``weight``: ``[21504, 5376]`` ``float8_e4m3fn`` contiguous CUDA stacked ``[Q; K; V]``
    - ``scale_a``, ``scale_b``: 1-element ``float32`` CUDA (dequantization scales)
    - ``weight_q``, ``weight_k``: ``[128]`` ``bfloat16`` contiguous CUDA (``eps = 1e-5``)
    - ``cos``, ``sin``: ``[M, 96]`` ``float32`` (or ``bfloat16``, cast to ``float32``) CUDA
    - Returns ``(q_out, k_out, v_out)``, each contiguous ``[M, 7168]`` ``bfloat16`` CUDA.
"""

import torch

from tensorrt_llm._torch.cute_dsl_utils import IS_CUTLASS_DSL_AVAILABLE

K_DIM = 5376
HEADS_PER_PLANE = 56
NUM_HEADS = HEADS_PER_PLANE
HEAD_DIM = 128
HD = NUM_HEADS * HEAD_DIM  # 7168
N_QKV = 3 * HD  # 21504
ROT = 96
EPS = 1e-5

_CUTE_DSL_AVAILABLE = False
if IS_CUTLASS_DSL_AVAILABLE:
    try:
        import cuda.bindings.driver as cuda
        import cutlass
        import cutlass.cute as cute
        import cutlass.pipeline as pipeline
        import cutlass.utils as utils
        from cutlass.cute.nvgpu import cpasync, tcgen05
        from cutlass.cute.runtime import from_dlpack
        from cutlass.experimental.primitives import barrier_cta_sync
        from cutlass.utils import blackwell_helpers as sm100

        _CUTE_DSL_AVAILABLE = True
    except ImportError:
        _CUTE_DSL_AVAILABLE = False


def kf_fp8_qkv_rope_available(device: torch.device | None = None) -> bool:
    """Return True when the Blackwell SM100 CuTe-DSL fused FP8 QKV+QK-Norm+RoPE kernel can run."""
    if not _CUTE_DSL_AVAILABLE or not torch.cuda.is_available():
        return False
    if device is not None and device.type != "cuda":
        return False
    return torch.cuda.get_device_capability(device) == (10, 0)


if _CUTE_DSL_AVAILABLE:
    FP8 = cutlass.Float8E4M3FN
    FP32 = cutlass.Float32
    BF16 = cutlass.BFloat16

    # --- Direct register QK RMSNorm + split-half partial RoPE epilogue (epilogue_direct.py) ---
    @cute.jit
    def prepare_rows(raw, scale_a, scale_b):
        # Match stock cublas_scaled_mm (alpha = scale_a * scale_b -> BF16) +
        # _minimax_h3_qk_norm_rope_kernel (BF16 -> FP32 load + exact rsqrt).
        scale = scale_a * scale_b
        even0 = FP32(0.0)
        odd0 = FP32(0.0)
        even1 = FP32(0.0)
        odd1 = FP32(0.0)
        for group in cutlass.range_constexpr(16):
            index = 4 * group
            x0 = (raw[index] * scale).to(BF16).to(FP32)
            x1 = (raw[index + 1] * scale).to(BF16).to(FP32)
            x2 = (raw[index + 2] * scale).to(BF16).to(FP32)
            x3 = (raw[index + 3] * scale).to(BF16).to(FP32)
            raw[index] = x0
            raw[index + 1] = x1
            raw[index + 2] = x2
            raw[index + 3] = x3
            even0 += x0 * x0
            odd0 += x1 * x1
            even1 += x2 * x2
            odd1 += x3 * x3

        sum0 = cute.arch.warp_reduction_sum(even0 + odd0, threads_in_group=4)
        sum1 = cute.arch.warp_reduction_sum(even1 + odd1, threads_in_group=4)
        inv0 = cute.math.rsqrt(sum0 * FP32(1.0 / 128.0) + FP32(1.0e-5), fastmath=False)
        inv1 = cute.math.rsqrt(sum1 * FP32(1.0 / 128.0) + FP32(1.0e-5), fastmath=False)
        return inv0, inv1

    @cute.jit
    def _rotate_head_row(
        accumulator: cute.Tensor,
        output: cute.Tensor,
        rms_weight: cute.Tensor,
        cos: cute.Tensor,
        sin: cute.Tensor,
        row: cutlass.Int32,
        start_col: cutlass.Int32,
        row_register: cutlass.Constexpr,
        inv_rms: cutlass.Float32,
    ):
        # A split-half partner is six eight-column groups away and is already
        # in this lane. Use the actual angles of both dimensions.
        for group in cutlass.range_constexpr(6):
            l_reg = 4 * group + row_register
            r_reg = l_reg + 24
            l_col = start_col + 8 * group
            r_col = l_col + 48
            for pair_col in cutlass.range_constexpr(2):
                lo_dim = l_col + pair_col
                hi_dim = r_col + pair_col
                lo = (accumulator[l_reg + pair_col] * inv_rms) * rms_weight[lo_dim].to(
                    cutlass.Float32
                )
                hi = (accumulator[r_reg + pair_col] * inv_rms) * rms_weight[hi_dim].to(
                    cutlass.Float32
                )
                lo_rot = lo * cos[(row, lo_dim)] + (-hi) * sin[(row, lo_dim)]
                hi_rot = hi * cos[(row, hi_dim)] + lo * sin[(row, hi_dim)]
                output[l_reg + pair_col] = lo_rot.to(cutlass.BFloat16)
                output[r_reg + pair_col] = hi_rot.to(cutlass.BFloat16)

        for group in cutlass.range_constexpr(12, 16):
            reg = 4 * group + row_register
            col = start_col + 8 * group
            for pair_col in cutlass.range_constexpr(2):
                value = (accumulator[reg + pair_col] * inv_rms) * rms_weight[col + pair_col].to(
                    cutlass.Float32
                )
                output[reg + pair_col] = value.to(cutlass.BFloat16)

    @cute.jit
    def qk_epilogue_direct(
        accumulator: cute.Tensor,
        output: cute.Tensor,
        rms_weight: cute.Tensor,
        cos: cute.Tensor,
        sin: cute.Tensor,
        atom_row: cutlass.Int32,
        start_col: cutlass.Int32,
        m_extent: cutlass.Int32,
        scale_a: cutlass.Float32,
        scale_b: cutlass.Float32,
    ):
        """Transform one Ld16x256b.x16 atom's registers in destination-passing style.

        The caller passes the first global row owned by this lane in atom_row,
        and the first head-relative column in start_col. In physical warp order,
        atom_row is atom tile origin + lane // 4 and start_col is 2 * (lane % 4).
        The other row is eight rows later. Both fragments follow the raw copy
        atom's value order. This helper overwrites the accumulator with its
        scaled values and fills the unretiled BF16 destination fragment.
        """
        # TMA clips the final output tile. Bound auxiliary reads for its invalid
        # rows while preserving the uniform participation required by shuffle.
        row0 = cutlass.min(atom_row, m_extent - 1)
        row1 = cutlass.min(atom_row + 8, m_extent - 1)
        inverse_first, inverse_second = prepare_rows(accumulator, scale_a, scale_b)
        _rotate_head_row(
            accumulator, output, rms_weight, cos, sin, row0, start_col, 0, inverse_first
        )
        _rotate_head_row(
            accumulator, output, rms_weight, cos, sin, row1, start_col, 2, inverse_second
        )

    # --- Small-M (1 < M <= 64) path (small_head.py) ---
    SMALL_TILE = (64, 128, 128)
    SMALL_OUTPUT_TILE = SMALL_TILE[:2]
    SMALL_AB_STAGES = 4
    SMALL_K_STEPS = 5376 // SMALL_TILE[2]
    SMALL_THREADS = 192

    @cute.struct
    class SmallBarriers:
        ab: cute.struct.MemRange[cutlass.Int64, 2 * SMALL_AB_STAGES]
        acc: cute.struct.MemRange[cutlass.Int64, 2]
        tmem_ptr: cutlass.Int32

    @cute.kernel
    def h3_kf_fp8_qkv_rope_gemm_small(
        mma: cute.TiledMma,
        atom_a: cute.CopyAtom,
        a: cute.Tensor,
        atom_b: cute.CopyAtom,
        b: cute.Tensor,
        atom_q: cute.CopyAtom,
        atom_k: cute.CopyAtom,
        atom_v: cute.CopyAtom,
        q_coords: cute.Tensor,
        a_layout: cute.ComposedLayout,
        b_layout: cute.ComposedLayout,
        out_layout: cute.ComposedLayout,
        scale_a: cute.Tensor,
        scale_b: cute.Tensor,
        weight_q: cute.Tensor,
        weight_k: cute.Tensor,
        cos: cute.Tensor,
        sin: cute.Tensor,
    ):
        warp = cute.arch.make_warp_uniform(cute.arch.warp_idx())
        tid, _, _ = cute.arch.thread_idx()
        channel_tile, _, _ = cute.arch.block_idx()
        cta_layout = cute.make_layout((1, 1, 1, 1))
        allocator = utils.SmemAllocator()
        bar = allocator.allocate(SmallBarriers)
        ab_prod, ab_cons = pipeline.PipelineTmaUmma.create(
            barrier_storage=bar.ab.data_ptr(),
            num_stages=SMALL_AB_STAGES,
            producer_group=pipeline.CooperativeGroup(pipeline.Agent.Thread),
            consumer_group=pipeline.CooperativeGroup(pipeline.Agent.Thread),
            tx_count=(SMALL_TILE[0] + SMALL_TILE[1]) * SMALL_TILE[2],
            cta_layout_vmnk=cta_layout,
            defer_sync=True,
        ).make_participants()
        acc_prod, acc_cons = pipeline.PipelineUmmaAsync.create(
            barrier_storage=bar.acc.data_ptr(),
            num_stages=1,
            producer_group=pipeline.CooperativeGroup(pipeline.Agent.Thread),
            consumer_group=pipeline.CooperativeGroup(pipeline.Agent.Thread, 4),
            cta_layout_vmnk=cta_layout,
            defer_sync=True,
        ).make_participants()
        tmem = utils.TmemAllocator(
            bar.tmem_ptr.ptr,
            barrier_for_retrieve=pipeline.NamedBarrier(barrier_id=2, num_threads=SMALL_THREADS),
            allocator_warp_id=0,
        )
        pipeline.pipeline_init_arrive(cluster_shape_mn=cta_layout, is_relaxed=True)
        sa = allocator.allocate_tensor(FP8, a_layout.outer, 128, swizzle=a_layout.inner)
        sb = allocator.allocate_tensor(FP8, b_layout.outer, 128, swizzle=b_layout.inner)
        sd = allocator.allocate_tensor(BF16, out_layout.outer, 128, swizzle=out_layout.inner)
        acc_layout = mma.make_fragment_C(mma.partition_shape_C(SMALL_OUTPUT_TILE)).layout
        pipeline.pipeline_init_wait(cluster_shape_mn=cta_layout)
        tmem.allocate(SMALL_TILE[1])
        tmem.wait_for_alloc()
        tmem_ptr = tmem.retrieve_ptr(FP32)
        acc = cute.make_tensor(tmem_ptr, acc_layout)
        # A second resident block can allocate its own accumulator immediately.
        tmem.relinquish_alloc_permit()

        if warp == 5:
            mma_slice = mma.get_slice(0)
            a_tile = cute.local_tile(a, (SMALL_TILE[0], SMALL_TILE[2]), (0, None))
            b_tile = cute.local_tile(b, (SMALL_TILE[1], SMALL_TILE[2]), (channel_tile, None))
            a_smem, a_global = cpasync.tma_partition(
                atom_a,
                0,
                cute.make_layout(1),
                cute.group_modes(sa, 0, 3),
                cute.group_modes(mma_slice.partition_A(a_tile), 0, 3),
            )
            b_smem, b_global = cpasync.tma_partition(
                atom_b,
                0,
                cute.make_layout(1),
                cute.group_modes(sb, 0, 3),
                cute.group_modes(mma_slice.partition_B(b_tile), 0, 3),
            )
            ready = ab_prod.try_acquire()
            for step in cutlass.range(SMALL_K_STEPS, unroll=1):
                slot = ab_prod.acquire_and_advance(ready)
                cute.copy(
                    atom_a, a_global[None, step], a_smem[None, slot.index], tma_bar_ptr=slot.barrier
                )
                cute.copy(
                    atom_b, b_global[None, step], b_smem[None, slot.index], tma_bar_ptr=slot.barrier
                )
                if step + 1 < SMALL_K_STEPS:
                    ready = ab_prod.try_acquire()
            ab_prod.tail()

        elif warp == 4:
            frag_a = mma.make_fragment_A(sa)
            frag_b = mma.make_fragment_B(sb)
            acc_slot = acc_prod.acquire_and_advance()
            ready = ab_cons.try_wait()
            mma.set(tcgen05.Field.ACCUMULATE, False)
            for step in cutlass.range(SMALL_K_STEPS, unroll=1):
                slot = ab_cons.wait_and_advance(ready)
                for kk in cutlass.range_constexpr(cute.size(frag_a, mode=[2])):
                    cute.gemm(
                        mma,
                        acc,
                        frag_a[None, None, kk, slot.index],
                        frag_b[None, None, kk, slot.index],
                        acc,
                    )
                    mma.set(tcgen05.Field.ACCUMULATE, True)
                slot.release()
                if step + 1 < SMALL_K_STEPS:
                    ready = ab_cons.try_wait()
            acc_slot.commit()
            acc_prod.tail()

        else:
            # M=64 uses 16 datapaths in each of the four TMEM subpartitions.
            # Each epilogue warp drains its token rows across the entire head.
            matrix = acc[(None, None), 0, 0]
            atom_load = cute.make_copy_atom(tcgen05.Ld16x256bOp(tcgen05.Repetition.x16), FP32)
            load = tcgen05.make_tmem_copy(atom_load, matrix)
            load_thr = load.get_slice(tid)
            src = load_thr.partition_S(matrix)
            coords = load_thr.partition_D(cute.make_identity_tensor(SMALL_OUTPUT_TILE))
            registers = cute.make_rmem_tensor(coords.shape, FP32)
            packed = cute.make_rmem_tensor(coords.shape, BF16)
            store_atom = sm100.get_smem_store_op(utils.LayoutEnum.ROW_MAJOR, BF16, FP32, load)
            store = cute.make_tiled_copy_D(store_atom, load)
            store_dst = store.get_slice(tid).partition_D(sd)
            tma_s, tma_d = cpasync.tma_partition(
                atom_q,
                0,
                cute.make_layout(1),
                cute.group_modes(sd, 0, 2),
                cute.group_modes(cute.flat_divide(q_coords, SMALL_OUTPUT_TILE), 0, 2),
            )
            factor_a = scale_a[0]
            factor_b = scale_b[0]
            plane = channel_tile // HEADS_PER_PLANE
            head = channel_tile % HEADS_PER_PLANE
            acc_slot = acc_cons.wait_and_advance()
            if warp * 16 < cos.shape[0]:
                cute.copy(load, src, registers)
                if plane < 2:
                    weight = weight_q
                    if plane == 1:
                        weight = weight_k
                    row, column = coords[0, 0, 0]
                    qk_epilogue_direct(
                        registers[None, 0, 0],
                        packed[None, 0, 0],
                        weight,
                        cos,
                        sin,
                        row,
                        column,
                        cos.shape[0],
                        factor_a,
                        factor_b,
                    )
                else:
                    packed.store((registers.load() * (factor_a * factor_b)).to(BF16))
            else:
                # Fully clipped row groups still initialize their TMA staging bytes.
                packed.fill(BF16(0.0))
            cute.copy(store, store.retile(packed), store_dst[None, None, None, 0])
            cute.arch.fence_proxy("async.shared", space="cta")
            barrier_cta_sync(1, thread_count=128)
            if warp == 0:
                if plane == 0:
                    cute.copy(atom_q, tma_s[None, 0], tma_d[None, 0, head])
                elif plane == 1:
                    cute.copy(atom_k, tma_s[None, 0], tma_d[None, 0, head])
                else:
                    cute.copy(atom_v, tma_s[None, 0], tma_d[None, 0, head])
                cute.arch.cp_async_bulk_commit_group()
                cute.arch.cp_async_bulk_wait_group(0, read=False)
            barrier_cta_sync(1, thread_count=128)
            with cute.arch.elect_one():
                acc_slot.release()
            tmem.free(tmem_ptr)

    @cute.jit
    def _launch_small(
        x: cute.Tensor,
        weight: cute.Tensor,
        scale_a: cute.Tensor,
        scale_b: cute.Tensor,
        weight_q: cute.Tensor,
        weight_k: cute.Tensor,
        cos: cute.Tensor,
        sin: cute.Tensor,
        q: cute.Tensor,
        k: cute.Tensor,
        v: cute.Tensor,
        stream: cuda.CUstream,
    ):
        m = x.shape[0]
        mma = sm100.make_trivial_tiled_mma(
            FP8,
            FP8,
            tcgen05.OperandMajorMode.K,
            tcgen05.OperandMajorMode.K,
            FP32,
            tcgen05.CtaGroup.ONE,
            SMALL_OUTPUT_TILE,
        )
        cluster = (1, 1, 1)
        layout = cute.tiled_divide(cute.make_layout(cluster), (mma.thr_id.shape,))
        la = sm100.make_smem_layout_a(mma, SMALL_TILE, FP8, SMALL_AB_STAGES)
        lb = sm100.make_smem_layout_b(mma, SMALL_TILE, FP8, SMALL_AB_STAGES)
        ld = sm100.make_smem_layout_epi(BF16, utils.LayoutEnum.ROW_MAJOR, SMALL_OUTPUT_TILE, 1)
        atom_a, a = cute.nvgpu.make_tiled_tma_atom_A(
            sm100.cluster_shape_to_tma_atom_A(cluster, mma.thr_id),
            x,
            cute.slice_(la, (None, None, None, 0)),
            SMALL_TILE,
            mma,
            layout.shape,
        )
        atom_b, b = cute.nvgpu.make_tiled_tma_atom_B(
            sm100.cluster_shape_to_tma_atom_B(cluster, mma.thr_id),
            weight,
            cute.slice_(lb, (None, None, None, 0)),
            SMALL_TILE,
            mma,
            layout.shape,
        )
        out_layout = cute.make_layout((m, 7168), stride=(7168, 1))
        stage = cute.slice_(ld, (None, None, 0))
        atom_q, q_coords = cpasync.make_tiled_tma_atom(
            cpasync.CopyBulkTensorTileS2GOp(),
            cute.make_tensor(q.iterator, out_layout),
            stage,
            SMALL_OUTPUT_TILE,
        )
        atom_k, _ = cpasync.make_tiled_tma_atom(
            cpasync.CopyBulkTensorTileS2GOp(),
            cute.make_tensor(k.iterator, out_layout),
            stage,
            SMALL_OUTPUT_TILE,
        )
        atom_v, _ = cpasync.make_tiled_tma_atom(
            cpasync.CopyBulkTensorTileS2GOp(),
            cute.make_tensor(v.iterator, out_layout),
            stage,
            SMALL_OUTPUT_TILE,
        )
        h3_kf_fp8_qkv_rope_gemm_small(
            mma,
            atom_a,
            a,
            atom_b,
            b,
            atom_q,
            atom_k,
            atom_v,
            q_coords,
            la,
            lb,
            ld,
            scale_a,
            scale_b,
            weight_q,
            weight_k,
            cos,
            sin,
        ).launch(grid=(3 * HEADS_PER_PLANE, 1, 1), block=(SMALL_THREADS, 1, 1), stream=stream)

    # --- Singleton-M (M == 1) path (singleton_head.py) ---
    # Logical MMA order is (head dimension, token, contraction).
    SINGLETON_TILE = (128, 8, 256)
    SINGLETON_AB_STAGES = 3
    SINGLETON_K_STEPS = 5376 // SINGLETON_TILE[2]
    SINGLETON_THREADS = 128

    @cute.struct
    class SingletonBarriers:
        ab: cute.struct.MemRange[cutlass.Int64, 2 * SINGLETON_AB_STAGES]
        mma_done: cutlass.Int64
        tmem_ptr: cutlass.Int32

    @cute.kernel
    def h3_kf_fp8_qkv_rope_gemm_singleton(
        mma: cute.TiledMma,
        atom_a: cute.CopyAtom,
        a: cute.Tensor,
        atom_b: cute.CopyAtom,
        b: cute.Tensor,
        a_layout: cute.ComposedLayout,
        b_layout: cute.ComposedLayout,
        scale_a: cute.Tensor,
        scale_b: cute.Tensor,
        weight_q: cute.Tensor,
        weight_k: cute.Tensor,
        cos: cute.Tensor,
        sin: cute.Tensor,
        q: cute.Tensor,
        k: cute.Tensor,
        v: cute.Tensor,
    ):
        warp = cute.arch.make_warp_uniform(cute.arch.warp_idx())
        tid, _, _ = cute.arch.thread_idx()
        output_head, _, _ = cute.arch.block_idx()
        cta_layout = cute.make_layout((1, 1, 1, 1))
        allocator = utils.SmemAllocator()
        bar = allocator.allocate(SingletonBarriers)
        ab_prod, ab_cons = pipeline.PipelineTmaUmma.create(
            barrier_storage=bar.ab.data_ptr(),
            num_stages=SINGLETON_AB_STAGES,
            producer_group=pipeline.CooperativeGroup(pipeline.Agent.Thread),
            consumer_group=pipeline.CooperativeGroup(pipeline.Agent.Thread),
            tx_count=(SINGLETON_TILE[0] + SINGLETON_TILE[1]) * SINGLETON_TILE[2],
            cta_layout_vmnk=cta_layout,
            defer_sync=True,
        ).make_participants()
        if warp == 0:
            with cute.arch.elect_one():
                cute.arch.mbarrier_init(bar.mma_done.ptr, 1)
        tmem = utils.TmemAllocator(
            bar.tmem_ptr.ptr,
            barrier_for_retrieve=pipeline.NamedBarrier(barrier_id=2, num_threads=SINGLETON_THREADS),
            allocator_warp_id=0,
        )
        pipeline.pipeline_init_arrive(cluster_shape_mn=cta_layout, is_relaxed=True)
        sa = allocator.allocate_tensor(FP8, a_layout.outer, 128, swizzle=a_layout.inner)
        sb = allocator.allocate_tensor(FP8, b_layout.outer, 128, swizzle=b_layout.inner)
        scaled_values = allocator.allocate_tensor(FP32, cute.make_layout(SINGLETON_TILE[0]), 16)
        warp_sums = allocator.allocate_tensor(FP32, cute.make_layout(SINGLETON_THREADS // 32), 16)
        acc_layout = mma.make_fragment_C(mma.partition_shape_C(SINGLETON_TILE[:2])).layout
        pipeline.pipeline_init_wait(cluster_shape_mn=cta_layout)
        tmem.allocate(32)
        tmem.wait_for_alloc()
        tmem_ptr = tmem.retrieve_ptr(FP32)
        acc = cute.make_tensor(tmem_ptr, acc_layout)
        tmem.relinquish_alloc_permit()

        if warp == 0:
            mma_slice = mma.get_slice(0)
            a_tile = cute.local_tile(a, (SINGLETON_TILE[0], SINGLETON_TILE[2]), (output_head, None))
            b_tile = cute.local_tile(b, (SINGLETON_TILE[1], SINGLETON_TILE[2]), (0, None))
            a_smem, a_global = cpasync.tma_partition(
                atom_a,
                0,
                cute.make_layout(1),
                cute.group_modes(sa, 0, 3),
                cute.group_modes(mma_slice.partition_A(a_tile), 0, 3),
            )
            b_smem, b_global = cpasync.tma_partition(
                atom_b,
                0,
                cute.make_layout(1),
                cute.group_modes(sb, 0, 3),
                cute.group_modes(mma_slice.partition_B(b_tile), 0, 3),
            )
            ready = ab_prod.try_acquire()
            for step in cutlass.range(SINGLETON_K_STEPS, unroll=1):
                slot = ab_prod.acquire_and_advance(ready)
                cute.copy(
                    atom_a, a_global[None, step], a_smem[None, slot.index], tma_bar_ptr=slot.barrier
                )
                cute.copy(
                    atom_b, b_global[None, step], b_smem[None, slot.index], tma_bar_ptr=slot.barrier
                )
                if step + 1 < SINGLETON_K_STEPS:
                    ready = ab_prod.try_acquire()
            ab_prod.tail()

        elif warp == 1:
            frag_a = mma.make_fragment_A(sa)
            frag_b = mma.make_fragment_B(sb)
            ready = ab_cons.try_wait()
            mma.set(tcgen05.Field.ACCUMULATE, False)
            for step in cutlass.range(SINGLETON_K_STEPS, unroll=1):
                slot = ab_cons.wait_and_advance(ready)
                for kk in cutlass.range_constexpr(cute.size(frag_a, mode=[2])):
                    cute.gemm(
                        mma,
                        acc,
                        frag_a[None, None, kk, slot.index],
                        frag_b[None, None, kk, slot.index],
                        acc,
                    )
                    mma.set(tcgen05.Field.ACCUMULATE, True)
                slot.release()
                if step + 1 < SINGLETON_K_STEPS:
                    ready = ab_cons.try_wait()
            with cute.arch.elect_one():
                tcgen05.commit(bar.mma_done.ptr, None, tcgen05.CtaGroup.ONE)

        # All four warps read one TMEM token column, one channel per lane.
        cute.arch.mbarrier_wait(bar.mma_done.ptr, 0)
        matrix = acc[(None, None), 0, 0]
        atom_load = cute.make_copy_atom(tcgen05.Ld32x32bOp(tcgen05.Repetition.x1), FP32)
        load = tcgen05.make_tmem_copy(atom_load, matrix)
        load_thr = load.get_slice(tid)
        src = load_thr.partition_S(matrix)
        coords = load_thr.partition_D(cute.make_identity_tensor(SINGLETON_TILE[:2]))
        fragment = cute.make_rmem_tensor(coords[None, None, 0].shape, FP32)
        cute.copy(load, src[None, None, 0], fragment)
        channel, _ = coords[0, 0, 0]
        value = (fragment[0] * (scale_a[0] * scale_b[0])).to(BF16).to(FP32)
        plane = output_head // HEADS_PER_PLANE
        head = output_head % HEADS_PER_PLANE
        output_column = head * SINGLETON_TILE[0] + channel

        if plane < 2:
            scaled_values[channel] = value
            warp_sq = cute.arch.warp_reduction_sum(value * value)
            with cute.arch.elect_one():
                warp_sums[warp] = warp_sq
            cute.arch.sync_threads()
            sum_sq = (warp_sums[0] + warp_sums[1]) + (warp_sums[2] + warp_sums[3])
            inv_rms = cute.math.rsqrt(sum_sq * FP32(1.0 / 128.0) + FP32(1.0e-5), fastmath=False)

            gain = weight_q
            if plane == 1:
                gain = weight_k
            result = (value * inv_rms) * gain[channel].to(FP32)
            if channel < 96:
                partner = channel - 48
                if channel < 48:
                    partner = channel + 48
                rotated = (scaled_values[partner] * inv_rms) * gain[partner].to(FP32)
                if channel < 48:
                    rotated = -rotated
                result = result * cos[0, channel] + rotated * sin[0, channel]

            if plane == 0:
                q[0, output_column] = result.to(BF16)
            else:
                k[0, output_column] = result.to(BF16)
        else:
            v[0, output_column] = value.to(BF16)

        cute.arch.sync_threads()
        tmem.free(tmem_ptr)

    @cute.jit
    def _launch_singleton(
        x: cute.Tensor,
        weight: cute.Tensor,
        scale_a: cute.Tensor,
        scale_b: cute.Tensor,
        weight_q: cute.Tensor,
        weight_k: cute.Tensor,
        cos: cute.Tensor,
        sin: cute.Tensor,
        q: cute.Tensor,
        k: cute.Tensor,
        v: cute.Tensor,
        stream: cuda.CUstream,
    ):
        mma = sm100.make_trivial_tiled_mma(
            FP8,
            FP8,
            tcgen05.OperandMajorMode.K,
            tcgen05.OperandMajorMode.K,
            FP32,
            tcgen05.CtaGroup.ONE,
            SINGLETON_TILE[:2],
        )
        cluster = (1, 1, 1)
        layout = cute.tiled_divide(cute.make_layout(cluster), (mma.thr_id.shape,))
        la = sm100.make_smem_layout_a(mma, SINGLETON_TILE, FP8, SINGLETON_AB_STAGES)
        lb = sm100.make_smem_layout_b(mma, SINGLETON_TILE, FP8, SINGLETON_AB_STAGES)
        atom_a, a = cute.nvgpu.make_tiled_tma_atom_A(
            sm100.cluster_shape_to_tma_atom_A(cluster, mma.thr_id),
            weight,
            cute.slice_(la, (None, None, None, 0)),
            SINGLETON_TILE,
            mma,
            layout.shape,
        )
        atom_b, b = cute.nvgpu.make_tiled_tma_atom_B(
            sm100.cluster_shape_to_tma_atom_B(cluster, mma.thr_id),
            x,
            cute.slice_(lb, (None, None, None, 0)),
            SINGLETON_TILE,
            mma,
            layout.shape,
        )
        h3_kf_fp8_qkv_rope_gemm_singleton(
            mma,
            atom_a,
            a,
            atom_b,
            b,
            la,
            lb,
            scale_a,
            scale_b,
            weight_q,
            weight_k,
            cos,
            sin,
            q,
            k,
            v,
        ).launch(grid=(3 * HEADS_PER_PLANE, 1, 1), block=(SINGLETON_THREADS, 1, 1), stream=stream)

    # --- Main (M > 64) persistent 2-CTA path (kernel.py) ---
    # Logical GEMM axes are (tokens, QKV channels, contraction).
    TILE = (256, 256, 128)
    CLUSTER = (4, 2, 1)
    SMALL_CLUSTER = (2, 1, 1)
    EPILOGUE = (128, 128)
    STORE_STRIPE = (32, 128)
    A_STAGES = 6
    B_STAGES = 6
    ACC_STAGES = 2
    STORE_STAGES = 1
    K_STAGES = 5376 // TILE[2]
    WORKER_THREADS = 224
    MAX_GRID_Z = 65535
    PANEL_TILES = 14
    # TMA cache policy for output data that has no further reads in this kernel.
    TMA_L2_EVICT_FIRST = 0x12F0000000000000

    @cute.struct
    class MainBarriers:
        a_ring: cute.struct.MemRange[cutlass.Int64, 2 * A_STAGES]
        b_ring: cute.struct.MemRange[cutlass.Int64, 2 * B_STAGES]
        acc: cute.struct.MemRange[cutlass.Int64, 2 * ACC_STAGES]
        clc: cute.struct.MemRange[cutlass.Int64, 2]
        clc_answer: cute.struct.Align[cute.struct.MemRange[cutlass.Int32, 4], 16]
        dealloc: cutlass.Int64
        tmem_ptr: cutlass.Int32

    @cute.jit
    def _scheduled_tile(work, token_groups, logical_cluster: cutlass.Constexpr):
        # X and Y locate a tile within the original logical cluster rectangle.
        # Preserve them even when that rectangle is launched as fallback pairs.
        cta_x, cta_y, linear = work.tile_idx
        panel_groups = PANEL_TILES // logical_cluster[1]
        token_group = (linear // panel_groups) % token_groups
        channel_group = (
            linear // (panel_groups * token_groups) * panel_groups + linear % panel_groups
        )
        return token_group * logical_cluster[0] + cta_x, channel_group * logical_cluster[1] + cta_y

    @cute.jit
    def _next_work(current, scheduler, clc_pipe, clc_state, work_count, use_clc: cutlass.Constexpr):
        if cutlass.const_expr(use_clc):
            clc_pipe.consumer_wait(clc_state)
            next_work = scheduler.get_current_work()
            clc_pipe.consumer_release(clc_state)
        else:
            x, y, z = current.tile_idx
            z += cute.arch.grid_dim()[2]
            next_work = utils.WorkTileInfo((x, y, z), z < work_count)
        return next_work

    @cute.jit
    def _load_operand(
        atom,
        tensor,
        scratch,
        partitioned,
        cluster_coord,
        cluster_layout,
        producer,
        work,
        scheduler,
        clc_pipe,
        token_groups,
        work_count,
        cluster_shape: cutlass.Constexpr,
        logical_cluster: cutlass.Constexpr,
        is_a: cutlass.Constexpr,
        use_clc: cutlass.Constexpr,
    ):
        if cutlass.const_expr(is_a):
            g = cute.local_tile(tensor, (TILE[0], TILE[2]), (None, None))
            g = partitioned.partition_A(g)
            multicast_axis = 2
            multicast_size = cluster_shape[1]
        else:
            g = cute.local_tile(tensor, (TILE[1], TILE[2]), (None, None))
            g = partitioned.partition_B(g)
            multicast_axis = 1
            multicast_size = cluster_shape[0] // 2
        mask = cpasync.create_tma_multicast_mask(
            cluster_layout, cluster_coord, mcast_mode=multicast_axis
        )
        shared_part, global_part = cpasync.tma_partition(
            atom,
            cluster_coord[multicast_axis],
            cute.make_layout(multicast_size),
            cute.group_modes(scratch, 0, 3),
            cute.group_modes(g, 0, 3),
        )
        clc_state = None
        if cutlass.const_expr(use_clc):
            clc_state = pipeline.make_pipeline_state(pipeline.PipelineUserType.Consumer, 1)
        while work.is_valid_tile:
            token_subtile, channel_tile = _scheduled_tile(work, token_groups, logical_cluster)
            if cutlass.const_expr(is_a):
                tile = token_subtile // 2
            else:
                tile = channel_tile
            source = global_part[None, tile, None]
            producer.reset()
            ready = producer.try_acquire()
            for step in cutlass.range(K_STAGES, unroll=1):
                slot = producer.acquire_and_advance(ready)
                cute.copy(
                    atom,
                    source[None, step],
                    shared_part[None, slot.index],
                    tma_bar_ptr=slot.barrier,
                    mcast_mask=mask,
                )
                if step + 1 < K_STAGES:
                    ready = producer.try_acquire()
            work = _next_work(work, scheduler, clc_pipe, clc_state, work_count, use_clc)
            if cutlass.const_expr(use_clc):
                clc_state.advance()
        producer.tail()

    @cute.jit
    def _cluster_mainloop(
        mma: cute.TiledMma,
        atom_a: cute.CopyAtom,
        a: cute.Tensor,
        atom_b: cute.CopyAtom,
        b: cute.Tensor,
        atom_q: cute.CopyAtom,
        atom_k: cute.CopyAtom,
        atom_v: cute.CopyAtom,
        q: cute.Tensor,
        la: cute.ComposedLayout,
        lb: cute.ComposedLayout,
        ld: cute.ComposedLayout,
        cluster_layout: cute.Layout,
        sched_params: utils.ClcDynamicPersistentTileSchedulerParams,
        scale_a: cute.Tensor,
        scale_b: cute.Tensor,
        weight_q: cute.Tensor,
        weight_k: cute.Tensor,
        cos: cute.Tensor,
        sin: cute.Tensor,
        cluster_shape: cutlass.Constexpr,
        logical_cluster: cutlass.Constexpr,
        use_clc: cutlass.Constexpr,
    ):
        warp = cute.arch.make_warp_uniform(cute.arch.warp_idx())
        tid, _, _ = cute.arch.thread_idx()
        cta, _, _ = cute.arch.block_idx()
        cta_v = cta % 2
        rank = cute.arch.make_warp_uniform(cute.arch.block_idx_in_cluster())
        coord = cluster_layout.get_flat_coord(rank)
        allocator = utils.SmemAllocator()
        bar = allocator.allocate(MainBarriers)

        producer_thread = pipeline.CooperativeGroup(pipeline.Agent.Thread)
        # A's empty credits come from the MMA pairs with the same M tile.
        a_prod, a_cons = pipeline.PipelineTmaUmma.create(
            barrier_storage=bar.a_ring.data_ptr(),
            num_stages=A_STAGES,
            producer_group=producer_thread,
            consumer_group=pipeline.CooperativeGroup(pipeline.Agent.Thread, cluster_shape[1]),
            tx_count=FP8.width // 8 * TILE[0] * TILE[2],
            cta_layout_vmnk=cluster_layout,
            mcast_mode_mn=(1, 0),
            defer_sync=True,
        ).make_participants()
        # B's empty credits come from the MMA pairs with the same N tile.
        b_prod, b_cons = pipeline.PipelineTmaUmma.create(
            barrier_storage=bar.b_ring.data_ptr(),
            num_stages=B_STAGES,
            producer_group=producer_thread,
            consumer_group=pipeline.CooperativeGroup(pipeline.Agent.Thread, cluster_shape[0] // 2),
            tx_count=FP8.width // 8 * TILE[1] * TILE[2],
            cta_layout_vmnk=cluster_layout,
            mcast_mode_mn=(0, 1),
            defer_sync=True,
        ).make_participants()
        acc_prod, acc_cons = pipeline.PipelineUmmaAsync.create(
            barrier_storage=bar.acc.data_ptr(),
            num_stages=ACC_STAGES,
            producer_group=pipeline.CooperativeGroup(pipeline.Agent.Thread),
            consumer_group=pipeline.CooperativeGroup(pipeline.Agent.Thread, 8),
            cta_layout_vmnk=cluster_layout,
            defer_sync=True,
        ).make_participants()
        # Four epilogue warps, one MMA warp, and two DMA warps consume each
        # response in every CTA. The first CTA's query warp also consumes it.
        clc_pipe = None
        block_threads = WORKER_THREADS
        if cutlass.const_expr(use_clc):
            cluster_ctas = cluster_shape[0] * cluster_shape[1]
            clc_pipe = pipeline.PipelineClcFetchAsync.create(
                barrier_storage=bar.clc.data_ptr(),
                num_stages=1,
                producer_group=producer_thread,
                consumer_group=pipeline.CooperativeGroup(
                    pipeline.Agent.Thread, 32 * (1 + 7 * cluster_ctas)
                ),
                tx_count=16,
                cta_layout_vmnk=cluster_layout,
                defer_sync=True,
            )
            block_threads += 32
        tmem = utils.TmemAllocator(
            bar.tmem_ptr.ptr,
            barrier_for_retrieve=pipeline.NamedBarrier(barrier_id=2, num_threads=block_threads),
            allocator_warp_id=0,
            is_two_cta=True,
            two_cta_tmem_dealloc_mbar_ptr=bar.dealloc.ptr,
        )
        pipeline.pipeline_init_arrive(cluster_shape_mn=cluster_layout, is_relaxed=True)

        sa = allocator.allocate_tensor(FP8, la.outer, 128, swizzle=la.inner)
        sb = allocator.allocate_tensor(FP8, lb.outer, 128, swizzle=lb.inner)
        sd = allocator.allocate_tensor(BF16, ld.outer, 128, swizzle=ld.inner)
        mma_cta = mma.get_slice(cta_v)
        acc_layout = mma.make_fragment_C(
            cute.append(mma.partition_shape_C(TILE[:2]), ACC_STAGES)
        ).layout
        pipeline.pipeline_init_wait(cluster_shape_mn=cluster_layout)
        tmem.allocate(TILE[1] * ACC_STAGES)
        tmem.wait_for_alloc()
        tmem_ptr = tmem.retrieve_ptr(FP32)
        acc = cute.make_tensor(tmem_ptr, acc_layout)

        token_groups = cute.ceil_div(cos.shape[0], logical_cluster[0] * EPILOGUE[0])
        work_count = token_groups * (84 // logical_cluster[1])
        scheduler = None
        if cutlass.const_expr(use_clc):
            scheduler = utils.ClcDynamicPersistentTileScheduler.create(
                sched_params,
                cute.arch.block_idx(),
                cute.arch.grid_dim(),
                bar.clc_answer.data_ptr(),
            )
            work = scheduler.initial_work_tile_info()
        else:
            work = utils.WorkTileInfo(cute.arch.block_idx(), cutlass.Boolean(True))
        if warp == 5:
            _load_operand(
                atom_a,
                a,
                sa,
                mma_cta,
                coord,
                cluster_layout,
                a_prod,
                work,
                scheduler,
                clc_pipe,
                token_groups,
                work_count,
                cluster_shape,
                logical_cluster,
                True,
                use_clc,
            )

        elif warp == 6:
            _load_operand(
                atom_b,
                b,
                sb,
                mma_cta,
                coord,
                cluster_layout,
                b_prod,
                work,
                scheduler,
                clc_pipe,
                token_groups,
                work_count,
                cluster_shape,
                logical_cluster,
                False,
                use_clc,
            )

        elif warp == 7:
            if cutlass.const_expr(use_clc):
                if rank == 0:
                    issue_state = pipeline.make_pipeline_state(
                        pipeline.PipelineUserType.Producer, 1
                    )
                    clc_state = pipeline.make_pipeline_state(pipeline.PipelineUserType.Consumer, 1)
                    while work.is_valid_tile:
                        clc_pipe.producer_acquire(issue_state)
                        scheduler.advance_to_next_work(clc_pipe.producer_get_barrier(issue_state))
                        issue_state.advance()
                        work = _next_work(work, scheduler, clc_pipe, clc_state, work_count, use_clc)
                        clc_state.advance()
                    clc_pipe.producer_tail(issue_state)

        elif warp == 4:
            frag_a = mma.make_fragment_A(sa)
            frag_b = mma.make_fragment_B(sb)
            clc_state = None
            if cutlass.const_expr(use_clc):
                clc_state = pipeline.make_pipeline_state(pipeline.PipelineUserType.Consumer, 1)
            while work.is_valid_tile:
                if cta_v == 0:
                    empty = acc_prod.acquire_and_advance()
                    tile_acc = acc[None, None, None, empty.index]
                    a_cons.reset()
                    b_cons.reset()
                    a_ready = a_cons.try_wait()
                    b_ready = b_cons.try_wait()
                    mma.set(tcgen05.Field.ACCUMULATE, False)
                    for step in cutlass.range(K_STAGES, unroll=1):
                        a_full = a_cons.wait_and_advance(a_ready)
                        b_full = b_cons.wait_and_advance(b_ready)
                        for kk in cutlass.range_constexpr(cute.size(frag_a, mode=[2])):
                            cute.gemm(
                                mma,
                                tile_acc,
                                frag_a[None, None, kk, a_full.index],
                                frag_b[None, None, kk, b_full.index],
                                tile_acc,
                            )
                            mma.set(tcgen05.Field.ACCUMULATE, True)
                        a_full.release()
                        b_full.release()
                        if step + 1 < K_STAGES:
                            a_ready = a_cons.try_wait()
                            b_ready = b_cons.try_wait()
                    empty.commit()
                work = _next_work(work, scheduler, clc_pipe, clc_state, work_count, use_clc)
                if cutlass.const_expr(use_clc):
                    clc_state.advance()
            if cta_v == 0:
                acc_prod.tail()

        elif warp < 4:
            clc_state = None
            if cutlass.const_expr(use_clc):
                clc_state = pipeline.make_pipeline_state(pipeline.PipelineUserType.Consumer, 1)
            acc_matrix = acc[(None, None), 0, 0, None]
            acc_chunks = cute.flat_divide(acc_matrix, EPILOGUE)
            atom_load = cute.make_copy_atom(tcgen05.Ld16x256bOp(tcgen05.Repetition.x16), FP32)
            load = tcgen05.make_tmem_copy(atom_load, acc_chunks[None, None, 0, 0, 0])
            load_thr = load.get_slice(tid)
            src = load_thr.partition_S(acc_chunks)
            epi_coords = load_thr.partition_D(cute.make_identity_tensor(EPILOGUE))
            registers = cute.make_rmem_tensor(epi_coords.shape, FP32)
            packed = cute.make_rmem_tensor(epi_coords.shape, BF16)
            packed_copy = sm100.get_smem_store_op(utils.LayoutEnum.ROW_MAJOR, BF16, FP32, load)
            to_store = cute.make_tiled_copy_D(packed_copy, load)
            store_dst = to_store.get_slice(tid).partition_D(sd)
            store_regs = to_store.retile(packed)
            local_d = cute.group_modes(cute.flat_divide(sd[None, None, 0], STORE_STRIPE), 0, 2)
            global_d = cute.group_modes(cute.flat_divide(q, STORE_STRIPE), 0, 2)
            tma_s, tma_d = cpasync.tma_partition(atom_q, 0, cute.make_layout(1), local_d, global_d)
            store_pipe = pipeline.PipelineTmaStore.create(
                num_stages=1,
                producer_group=pipeline.CooperativeGroup(pipeline.Agent.Thread, 32),
            )
            factor_a = scale_a[0]
            factor_b = scale_b[0]
            chunks = TILE[1] // EPILOGUE[1]

            while work.is_valid_tile:
                token_subtile, channel_tile = _scheduled_tile(work, token_groups, logical_cluster)
                first_head = (channel_tile % 28) * chunks
                plane = channel_tile // 28
                full = acc_cons.wait_and_advance()
                coeff = weight_q
                if plane == 1:
                    coeff = weight_k

                for part in cutlass.range(chunks, unroll=1):
                    head = first_head + part
                    for row_group in cutlass.range_constexpr(cute.size(registers, mode=[1])):
                        atom_acc = registers[None, row_group, 0]
                        atom_out = packed[None, row_group, 0]
                        cute.copy(load, src[None, row_group, 0, 0, part, full.index], atom_acc)
                        atom_row, atom_col = epi_coords[0, row_group, 0]
                        if plane < 2:
                            qk_epilogue_direct(
                                atom_acc,
                                atom_out,
                                coeff,
                                cos,
                                sin,
                                token_subtile * EPILOGUE[0] + atom_row,
                                atom_col,
                                cos.shape[0],
                                factor_a,
                                factor_b,
                            )
                        else:
                            atom_out.store((atom_acc.load() * (factor_a * factor_b)).to(BF16))
                        if cutlass.const_expr(row_group == 0):
                            # Reuse the stripe only after the old store read it.
                            store_pipe.producer_acquire()
                            cute.arch.sync_warp()
                        cute.copy(
                            to_store,
                            store_regs[None, row_group, None],
                            store_dst[None, row_group, None, 0],
                        )

                    # Both 16-row fragments belong to this warp's 32-row stripe.
                    local_row = warp
                    global_row = token_subtile * (EPILOGUE[0] // STORE_STRIPE[0]) + local_row
                    cute.arch.fence_proxy("async.shared", space="cta")
                    cute.arch.sync_warp()
                    if plane == 0:
                        cute.copy(
                            atom_q,
                            tma_s[None, local_row, 0],
                            tma_d[None, global_row, head],
                            cache_policy=cutlass.Int64(TMA_L2_EVICT_FIRST),
                        )
                    elif plane == 1:
                        cute.copy(
                            atom_k,
                            tma_s[None, local_row, 0],
                            tma_d[None, global_row, head],
                            cache_policy=cutlass.Int64(TMA_L2_EVICT_FIRST),
                        )
                    else:
                        cute.copy(
                            atom_v,
                            tma_s[None, local_row, 0],
                            tma_d[None, global_row, head],
                            cache_policy=cutlass.Int64(TMA_L2_EVICT_FIRST),
                        )
                    store_pipe.producer_commit()

                with cute.arch.elect_one():
                    full.release()
                work = _next_work(work, scheduler, clc_pipe, clc_state, work_count, use_clc)
                if cutlass.const_expr(use_clc):
                    clc_state.advance()

            store_pipe.producer_tail()
            barrier_cta_sync(1, thread_count=128)
            tmem.relinquish_alloc_permit()
            tmem.free(tmem_ptr)

    @cute.kernel
    def h3_kf_fp8_qkv_rope_gemm(
        mma,
        atom_a,
        a,
        atom_b,
        b,
        fallback_a,
        fa,
        fallback_b,
        fb,
        atom_q,
        atom_k,
        atom_v,
        q,
        la,
        lb,
        ld,
        layout,
        fallback_layout,
        params,
        fallback_params,
        scale_a,
        scale_b,
        weight_q,
        weight_k,
        cos,
        sin,
        logical_cluster: cutlass.Constexpr,
        use_clc: cutlass.Constexpr,
    ):
        if cutlass.const_expr(logical_cluster == CLUSTER):
            width, height, _ = cute.arch.block_in_cluster_dim()
            if width == CLUSTER[0] and height == CLUSTER[1]:
                _cluster_mainloop(
                    mma,
                    atom_a,
                    a,
                    atom_b,
                    b,
                    atom_q,
                    atom_k,
                    atom_v,
                    q,
                    la,
                    lb,
                    ld,
                    layout,
                    params,
                    scale_a,
                    scale_b,
                    weight_q,
                    weight_k,
                    cos,
                    sin,
                    CLUSTER,
                    logical_cluster,
                    use_clc,
                )
            else:
                _cluster_mainloop(
                    mma,
                    fallback_a,
                    fa,
                    fallback_b,
                    fb,
                    atom_q,
                    atom_k,
                    atom_v,
                    q,
                    la,
                    lb,
                    ld,
                    fallback_layout,
                    fallback_params,
                    scale_a,
                    scale_b,
                    weight_q,
                    weight_k,
                    cos,
                    sin,
                    SMALL_CLUSTER,
                    logical_cluster,
                    use_clc,
                )
        else:
            _cluster_mainloop(
                mma,
                fallback_a,
                fa,
                fallback_b,
                fb,
                atom_q,
                atom_k,
                atom_v,
                q,
                la,
                lb,
                ld,
                fallback_layout,
                fallback_params,
                scale_a,
                scale_b,
                weight_q,
                weight_k,
                cos,
                sin,
                SMALL_CLUSTER,
                logical_cluster,
                use_clc,
            )

    @cute.jit
    def _operand_maps(mma, x, weight, la, lb, cluster_shape: cutlass.Constexpr):
        layout = cute.tiled_divide(cute.make_layout(cluster_shape), (mma.thr_id.shape,))
        atom_a, a = cute.nvgpu.make_tiled_tma_atom_A(
            sm100.cluster_shape_to_tma_atom_A(cluster_shape, mma.thr_id),
            x,
            cute.slice_(la, (None, None, None, 0)),
            TILE,
            mma,
            layout.shape,
        )
        atom_b, b = cute.nvgpu.make_tiled_tma_atom_B(
            sm100.cluster_shape_to_tma_atom_B(cluster_shape, mma.thr_id),
            weight,
            cute.slice_(lb, (None, None, None, 0)),
            TILE,
            mma,
            layout.shape,
        )
        return atom_a, a, atom_b, b, layout

    @cute.jit
    def _launch(
        x: cute.Tensor,
        weight: cute.Tensor,
        scale_a: cute.Tensor,
        scale_b: cute.Tensor,
        weight_q: cute.Tensor,
        weight_k: cute.Tensor,
        cos: cute.Tensor,
        sin: cute.Tensor,
        q: cute.Tensor,
        k: cute.Tensor,
        v: cute.Tensor,
        stream: cuda.CUstream,
        logical_cluster: cutlass.Constexpr,
        use_clc: cutlass.Constexpr,
        static_workers: cutlass.Constexpr,
    ):
        m = x.shape[0]
        mma = sm100.make_trivial_tiled_mma(
            FP8,
            FP8,
            tcgen05.OperandMajorMode.K,
            tcgen05.OperandMajorMode.K,
            FP32,
            tcgen05.CtaGroup.TWO,
            TILE[:2],
        )
        la = sm100.make_smem_layout_a(mma, TILE, FP8, A_STAGES)
        lb = sm100.make_smem_layout_b(mma, TILE, FP8, B_STAGES)
        ld = sm100.make_smem_layout_epi(BF16, utils.LayoutEnum.ROW_MAJOR, EPILOGUE, STORE_STAGES)

        fallback_a, fa, fallback_b, fb, fallback_layout = _operand_maps(
            mma,
            x,
            weight,
            la,
            lb,
            SMALL_CLUSTER,
        )
        if cutlass.const_expr(logical_cluster == CLUSTER):
            atom_a, a, atom_b, b, layout = _operand_maps(mma, x, weight, la, lb, CLUSTER)
            launch_fallback = SMALL_CLUSTER
        else:
            atom_a, a, atom_b, b, layout = fallback_a, fa, fallback_b, fb, fallback_layout
            launch_fallback = None
        dlayout = cute.make_layout((m, 7168), stride=(7168, 1))
        stripe_layout = cute.flat_divide(cute.slice_(ld, (None, None, 0)), STORE_STRIPE)
        smem_dl = cute.slice_(stripe_layout, (None, None, 0, 0))
        atom_q, gq = cpasync.make_tiled_tma_atom(
            cpasync.CopyBulkTensorTileS2GOp(),
            cute.make_tensor(q.iterator, dlayout),
            smem_dl,
            STORE_STRIPE,
        )
        atom_k, _ = cpasync.make_tiled_tma_atom(
            cpasync.CopyBulkTensorTileS2GOp(),
            cute.make_tensor(k.iterator, dlayout),
            smem_dl,
            STORE_STRIPE,
        )
        atom_v, _ = cpasync.make_tiled_tma_atom(
            cpasync.CopyBulkTensorTileS2GOp(),
            cute.make_tensor(v.iterator, dlayout),
            smem_dl,
            STORE_STRIPE,
        )
        token_groups = cute.ceil_div(m, logical_cluster[0] * EPILOGUE[0])
        grid_z = token_groups * (84 // logical_cluster[1])
        block_threads = WORKER_THREADS
        params = None
        fallback_params = None
        if cutlass.const_expr(use_clc):
            # Preserve the raw CLC coordinates in both physical cluster sizes.
            logical_grid = (logical_cluster[0], logical_cluster[1], grid_z)
            params = utils.ClcDynamicPersistentTileSchedulerParams(logical_grid, logical_cluster)
            fallback_params = utils.ClcDynamicPersistentTileSchedulerParams(
                logical_grid, SMALL_CLUSTER
            )
            block_threads += 32
        else:
            grid_z = cutlass.min(grid_z, static_workers)
        h3_kf_fp8_qkv_rope_gemm(
            mma,
            atom_a,
            a,
            atom_b,
            b,
            fallback_a,
            fa,
            fallback_b,
            fb,
            atom_q,
            atom_k,
            atom_v,
            gq,
            la,
            lb,
            ld,
            layout,
            fallback_layout,
            params,
            fallback_params,
            scale_a,
            scale_b,
            weight_q,
            weight_k,
            cos,
            sin,
            logical_cluster,
            use_clc,
        ).launch(
            grid=(logical_cluster[0], logical_cluster[1], grid_z),
            block=(block_threads, 1, 1),
            cluster=logical_cluster,
            fallback_cluster=launch_fallback,
            stream=stream,
            smem_merge_branch_allocs=True,
        )

    _compiled = {}

    @torch.no_grad()
    def run(
        x: torch.Tensor,
        weight: torch.Tensor,
        scale_a: torch.Tensor,
        scale_b: torch.Tensor,
        weight_q: torch.Tensor,
        weight_k: torch.Tensor,
        cos: torch.Tensor,
        sin: torch.Tensor,
        q_out: torch.Tensor,
        k_out: torch.Tensor,
        v_out: torch.Tensor,
    ) -> None:
        """Execute the compiled CuTe-DSL fused FP8 QKV+QK-Norm+RoPE kernel into preallocated outputs."""
        with torch.cuda.device(x.device):
            stream = cuda.CUstream(torch.cuda.current_stream(x.device).cuda_stream)
            x_u8 = x.detach().view(torch.uint8)
            w_u8 = weight.detach().view(torch.uint8)
            a = from_dlpack(x_u8, assumed_align=16)
            b = from_dlpack(w_u8, assumed_align=16)
            a.element_type = FP8
            b.element_type = FP8
            if x.shape[0] == 1:
                # Keep the row mode in the input and output TMA maps.
                a.mark_compact_shape_dynamic(mode=0, stride_order=(0, 1))
            sa_d = scale_a.detach()
            sb_d = scale_b.detach()
            wq_d = weight_q.detach()
            wk_d = weight_k.detach()
            cos_d = cos.detach()
            sin_d = sin.detach()
            q_d = q_out.detach()
            k_d = k_out.detach()
            v_d = v_out.detach()
            sa = from_dlpack(sa_d, assumed_align=4)
            sb = from_dlpack(sb_d, assumed_align=4)
            wq = from_dlpack(wq_d, assumed_align=16)
            wk = from_dlpack(wk_d, assumed_align=16)
            cos_t = from_dlpack(cos_d, assumed_align=16)
            sin_t = from_dlpack(sin_d, assumed_align=16)
            q_t = from_dlpack(q_d, assumed_align=16)
            k_t = from_dlpack(k_d, assumed_align=16)
            v_t = from_dlpack(v_d, assumed_align=16)
            args = (a, b, sa, sb, wq, wk, cos_t, sin_t, q_t, k_t, v_t, stream)
            dev_idx = x.device.index if x.device.index is not None else torch.cuda.current_device()
            key = (dev_idx, x.shape[0])
            compiled = _compiled.get(key)
            if compiled is None:
                m = x.shape[0]
                if m == 1:
                    compiled = cute.compile(_launch_singleton, *args)
                elif m <= 64:
                    compiled = cute.compile(_launch_small, *args)
                else:
                    logical_cluster = CLUSTER if m >= 2 * TILE[0] else SMALL_CLUSTER
                    cluster_rows = logical_cluster[0] * EPILOGUE[0]
                    token_groups = (m + cluster_rows - 1) // cluster_rows
                    use_clc = token_groups * (84 // logical_cluster[1]) <= MAX_GRID_Z
                    static_workers = 1
                    if not use_clc:
                        device_sms = torch.cuda.get_device_properties(
                            x.device
                        ).multi_processor_count
                        static_workers = device_sms // (logical_cluster[0] * logical_cluster[1])
                    compiled = cute.compile(
                        _launch, *args, logical_cluster, use_clc, static_workers
                    )
                _compiled[key] = compiled
            compiled(*args)


def _ensure_aligned_contiguous(tensor: torch.Tensor, align: int = 16) -> torch.Tensor:
    tensor = tensor.detach()
    if not tensor.is_contiguous():
        tensor = tensor.contiguous()
    if align > 1 and (tensor.data_ptr() % align) != 0:
        tensor = tensor.clone()
    return tensor


@torch.library.custom_op(
    "trtllm::minimax_h3_kf_fp8_qkv_rope",
    mutates_args=(),
    device_types="cuda",
    tags=(torch.Tag.needs_fixed_stride_order,),
)
def kf_fp8_qkv_rope(
    x: torch.Tensor,
    weight: torch.Tensor,
    scale_a: torch.Tensor,
    scale_b: torch.Tensor,
    weight_q: torch.Tensor,
    weight_k: torch.Tensor,
    cos: torch.Tensor,
    sin: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Opaque custom op for fused static-FP8 H3 QKV GEMM + QK-RMSNorm + Partial RoPE."""
    if not _CUTE_DSL_AVAILABLE:
        raise RuntimeError("CuTe-DSL (nvidia-cutlass-dsl) is not available")
    if not x.is_cuda or x.dtype != torch.float8_e4m3fn or x.ndim != 2 or x.shape[1] != K_DIM:
        raise ValueError(
            f"Expected CUDA float8_e4m3fn x [M, {K_DIM}], got {tuple(x.shape)} {x.dtype}"
        )
    if (
        weight.device != x.device
        or weight.dtype != torch.float8_e4m3fn
        or weight.shape != (N_QKV, K_DIM)
    ):
        raise ValueError(
            f"Expected CUDA float8_e4m3fn weight [{N_QKV}, {K_DIM}] on x.device, "
            f"got {tuple(weight.shape)} {weight.dtype}"
        )
    if scale_a.device != x.device or scale_a.numel() != 1:
        raise ValueError(f"Expected 1-element CUDA scale_a on x.device, got {tuple(scale_a.shape)}")
    if scale_b.device != x.device or scale_b.numel() != 1:
        raise ValueError(f"Expected 1-element CUDA scale_b on x.device, got {tuple(scale_b.shape)}")
    seq_len = x.shape[0]
    if seq_len == 0:
        return (
            torch.empty((0, HD), dtype=torch.bfloat16, device=x.device),
            torch.empty((0, HD), dtype=torch.bfloat16, device=x.device),
            torch.empty((0, HD), dtype=torch.bfloat16, device=x.device),
        )
    if (
        weight_q.device != x.device
        or weight_q.dtype != torch.bfloat16
        or weight_q.shape != (HEAD_DIM,)
    ):
        raise ValueError(
            f"Expected CUDA bfloat16 weight_q [{HEAD_DIM}] on x.device, "
            f"got {tuple(weight_q.shape)} {weight_q.dtype}"
        )
    if (
        weight_k.device != x.device
        or weight_k.dtype != torch.bfloat16
        or weight_k.shape != (HEAD_DIM,)
    ):
        raise ValueError(
            f"Expected CUDA bfloat16 weight_k [{HEAD_DIM}] on x.device, "
            f"got {tuple(weight_k.shape)} {weight_k.dtype}"
        )
    if (
        cos.device != x.device
        or sin.device != x.device
        or cos.shape != (seq_len, ROT)
        or sin.shape != (seq_len, ROT)
    ):
        raise ValueError(
            f"Expected CUDA cos/sin [{seq_len}, {ROT}] on x.device, "
            f"got {tuple(cos.shape)} / {tuple(sin.shape)}"
        )

    x_c = _ensure_aligned_contiguous(x, align=16)
    w_c = _ensure_aligned_contiguous(weight, align=16)
    sa_f32 = scale_a.reshape(1)
    if sa_f32.dtype != torch.float32:
        sa_f32 = sa_f32.float()
    sa_c = _ensure_aligned_contiguous(sa_f32, align=4)
    sb_f32 = scale_b.reshape(1)
    if sb_f32.dtype != torch.float32:
        sb_f32 = sb_f32.float()
    sb_c = _ensure_aligned_contiguous(sb_f32, align=4)
    wq_c = _ensure_aligned_contiguous(weight_q, align=16)
    wk_c = _ensure_aligned_contiguous(weight_k, align=16)
    cos_f32 = cos if cos.dtype == torch.float32 else cos.float()
    sin_f32 = sin if sin.dtype == torch.float32 else sin.float()
    cos_c = _ensure_aligned_contiguous(cos_f32, align=16)
    sin_c = _ensure_aligned_contiguous(sin_f32, align=16)

    q_out = torch.empty((seq_len, HD), dtype=torch.bfloat16, device=x_c.device)
    k_out = torch.empty((seq_len, HD), dtype=torch.bfloat16, device=x_c.device)
    v_out = torch.empty((seq_len, HD), dtype=torch.bfloat16, device=x_c.device)
    run(x_c, w_c, sa_c, sb_c, wq_c, wk_c, cos_c, sin_c, q_out, k_out, v_out)
    return q_out, k_out, v_out


@kf_fp8_qkv_rope.register_fake
def _(
    x: torch.Tensor,
    weight: torch.Tensor,
    scale_a: torch.Tensor,
    scale_b: torch.Tensor,
    weight_q: torch.Tensor,
    weight_k: torch.Tensor,
    cos: torch.Tensor,
    sin: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    seq_len = x.shape[0]
    return (
        torch.empty((seq_len, HD), dtype=torch.bfloat16, device=x.device),
        torch.empty((seq_len, HD), dtype=torch.bfloat16, device=x.device),
        torch.empty((seq_len, HD), dtype=torch.bfloat16, device=x.device),
    )
