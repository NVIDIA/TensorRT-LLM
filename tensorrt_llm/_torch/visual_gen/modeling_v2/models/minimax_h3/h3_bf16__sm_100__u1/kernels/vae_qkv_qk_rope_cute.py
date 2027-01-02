# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

# Target-local kernel: diverges from stock by 6-stage AB pipeline, TMA L2 eviction hints
# (b_hint=last, c_hint=first), SM-derived CTA-pair count, and dynamic sequence length.

"""Blackwell SM100+ CuTe-DSL fused Video VAE QKV GEMM + bias + QK-RMSNorm + partial RoPE.

Uses a 6-stage AB pipeline with TMA L2 eviction hints (``b_hint="last"``, ``c_hint="first"``)
and dynamic CTA-pair count derived from the device SM count.

Contract:
    - ``x``:      CUDA FP16 ``[B, T, 2048]`` (contiguous)
    - ``weight``: CUDA FP16 ``[6144, 2048]`` packed ``[Q; K; V]`` (contiguous)
    - ``bias``:   CUDA FP16 ``[6144]`` packed ``[Q; K; V]`` (contiguous)
    - ``cos``:    CUDA FP32 ``[B, T, 48]`` (contiguous)
    - ``sin``:    CUDA FP32 ``[B, T, 48]`` (contiguous)
    - Returns contiguous CUDA FP16 ``(q_out, k_out, v_out)`` each shaped ``[B, T, 32, 64]``.
"""

import torch

from tensorrt_llm._utils import get_sm_version

cute = None
cutlass = None
try:
    import cuda.bindings.driver as cuda
    import cutlass
    import cutlass.cute as cute
    import cutlass.pipeline as pipeline
    import cutlass.utils as utils
    import cutlass.utils.blackwell_helpers as sm100
    from cutlass.cute.nvgpu import cpasync, tcgen05
    from cutlass.cute.runtime import from_dlpack, make_fake_stream

    _CUTE_AVAILABLE = True
except ImportError:
    _CUTE_AVAILABLE = False

VAE_QKV_SEQ_LEN = 1797
VAE_QKV_HIDDEN_DIM = 2048
VAE_QKV_QKV_DIM = 6144
VAE_QKV_NUM_HEADS = 32
VAE_QKV_HEAD_DIM = 64
VAE_QKV_ROTARY_DIM = 48
VAE_QKV_EPS = 1e-5

L2_HINTS = {
    "normal": 0x1000000000000000,
    "first": 0x12F0000000000000,
    "last": 0x14F0000000000000,
}
_HINT_STR_TO_CODE = {None: 0, "first": 1, "last": 2, "normal": 3}
_HINT_CODE_TO_POLICY = {
    0: L2_HINTS["normal"],
    1: L2_HINTS["first"],
    2: L2_HINTS["last"],
    3: L2_HINTS["normal"],
}

# Certified SM100 configuration (ab6_l2): 6-stage AB pipeline, L2 weight pinning, streaming stores.
_AB_STAGES = 6
_A_HINT_CODE = _HINT_STR_TO_CODE[None]
_B_HINT_CODE = _HINT_STR_TO_CODE["last"]
_C_HINT_CODE = _HINT_STR_TO_CODE["first"]
_GROUP_M = 1


if _CUTE_AVAILABLE and cute is not None and cutlass is not None:
    F16 = cutlass.Float16
    F32 = cutlass.Float32
    N = 256
    K_TILE = 64
    ACC_STAGES = 2
    CLC_STAGES = 3
    STORE_STAGES = 2
    EPI_TILE = (128, 64)
    CTA_ROWS = 128
    CLUSTER = (2, 1, 1)
    TILE = (256, N, K_TILE)
    TAIL_TILE = (128, N, K_TILE)
    N_TILES = 6144 // N
    EPILOGUE_WARPS = 4
    MMA_WARP = 4
    TMA_WARP = 5
    STORE_WARP = 6
    THREADS = 32 * (STORE_WARP + 1)
    # The TMA warp issues CLC queries as well as consuming their responses.
    CLC_CONSUMERS = (STORE_WARP + 1) * CLUSTER[0]

    @cute.struct
    class Barriers:
        # Sized for max supported AB pipeline depth (6 stages; +16 B vs 5 stages).
        operands: cute.struct.MemRange[cutlass.Int64, 2 * 6]
        accumulator: cute.struct.MemRange[cutlass.Int64, 2 * ACC_STAGES]
        deallocate: cutlass.Int64
        tmem_base: cutlass.Int32
        stores: cute.struct.MemRange[cutlass.Int64, 2 * STORE_STAGES]
        clc: cute.struct.MemRange[cutlass.Int64, 2 * CLC_STAGES]
        clc_response: cute.struct.Align[cute.struct.MemRange[cutlass.Int32, 4 * CLC_STAGES], 16]

    @cute.jit
    def _decode_tile_mn(tile, num_m_tiles, group_m: cutlass.Constexpr):
        if cutlass.const_expr(group_m <= 1):
            mt = tile // N_TILES
            nt = tile - mt * N_TILES
        else:
            gsz = group_m * N_TILES
            grp = tile // gsz
            rem = tile - grp * gsz
            gm = cutlass.min(group_m, num_m_tiles - grp * group_m)
            nt = rem // gm
            mt = grp * group_m + (rem - nt * gm)
        return mt, nt

    @cute.jit
    def value_pair(values, offset):
        return (values[offset], values[offset + 1])

    @cute.jit
    def add_square_pairs(values, left, right):
        a = value_pair(values, left)
        b = value_pair(values, right)
        return cute.arch.fma_packed_f32x2(a, a, cute.arch.mul_packed_f32x2(b, b))

    @cute.jit
    def rotate_head(values, cos_row, sin_row, scores):
        pairs = cute.make_rmem_tensor((2, 4), F32)
        for i in cutlass.range_constexpr(4):
            j = 2 * i
            a = add_square_pairs(values, j, j + 32)
            b = add_square_pairs(values, j + 16, j + 48)
            c = add_square_pairs(values, j + 8, j + 40)
            d = add_square_pairs(values, j + 24, j + 56)
            ab = cute.arch.add_packed_f32x2(a, b)
            cd = cute.arch.add_packed_f32x2(c, d)
            pairs[0, i], pairs[1, i] = cute.arch.add_packed_f32x2(ab, cd)
        even = (pairs[0, 0] + pairs[0, 2]) + (pairs[0, 1] + pairs[0, 3])
        odd = (pairs[1, 0] + pairs[1, 2]) + (pairs[1, 1] + pairs[1, 3])
        inverse = cute.math.rsqrt((even + odd) * (1.0 / 64.0) + 1.0e-5, fastmath=True)
        pair_scale = (inverse, inverse)
        for i in cutlass.range_constexpr(12):
            lo = 2 * i
            hi = lo + 24
            a = cute.arch.mul_packed_f32x2(value_pair(values, lo), pair_scale)
            b = cute.arch.mul_packed_f32x2(value_pair(values, hi), pair_scale)
            lc = cute.arch.mul_packed_f32x2(a, value_pair(cos_row, lo))
            ls = cute.arch.mul_packed_f32x2(b, value_pair(sin_row, lo))
            rc = cute.arch.mul_packed_f32x2(b, value_pair(cos_row, hi))
            rs = cute.arch.mul_packed_f32x2(a, value_pair(sin_row, hi))
            values[lo], values[lo + 1] = cute.arch.add_packed_f32x2(lc, ls)
            values[hi], values[hi + 1] = cute.arch.add_packed_f32x2(rc, rs)
        for i in cutlass.range_constexpr(8):
            j = 48 + 2 * i
            values[j], values[j + 1] = cute.arch.mul_packed_f32x2(
                value_pair(values, j),
                pair_scale,
            )
        scores.store(values.load().to(F16))

    @cute.jit
    def consume_clc_response(clc_fetch, clc_read, scheduler, responses):
        tile_x = cutlass.Int32(0)
        valid = cutlass.Int32(0)
        if cute.arch.lane_idx() == 0:
            clc_fetch.consumer_wait(clc_read)
            response = (responses + clc_read.index * 4).align(16)
            work = scheduler.work_tile_info_from_clc_response(response)
            tile_x = work.tile_idx[0]
            valid = cutlass.Int32(work.is_valid_tile)
            clc_fetch.consumer_release(clc_read)
        tile_x = cute.arch.shuffle_sync(tile_x, 0)
        valid = cute.arch.shuffle_sync(valid, 0)
        return utils.WorkTileInfo(
            (tile_x, cutlass.Int32(0), cutlass.Int32(0)),
            cutlass.Boolean(valid),
        )

    @cute.jit
    def store_partition(atom, output, shared, mt, head):
        tile = cute.local_tile(output, EPI_TILE, (mt, head))
        return cpasync.tma_partition(
            atom,
            0,
            cute.make_layout(1),
            cute.group_modes(shared, 0, 2),
            cute.group_modes(tile, 0, 2),
        )

    @cute.jit
    def store_head_direct(scores, out, row, head):
        layout = cute.make_layout(64)
        offset = cutlass.Int64(row) * 2048 + head * 64
        dst = cute.make_tensor((out.iterator + offset).align(32), layout)
        cute.autovec_copy(cute.make_tensor(scores.iterator, layout), dst)

    @cute.jit
    def project_k(c, a_smem, b_smem, ab_pipe, state, height: cutlass.Constexpr):
        mma = cute.make_tiled_mma(
            tcgen05.MmaF16BF16Op(
                F16,
                F32,
                (height, N, 16),
                tcgen05.CtaGroup.TWO,
                tcgen05.OperandSource.SMEM,
                tcgen05.OperandMajorMode.K,
                tcgen05.OperandMajorMode.K,
            )
        )
        a_frag = mma.make_fragment_A(a_smem)
        b_frag = mma.make_fragment_B(b_smem)
        mma.set(tcgen05.Field.ACCUMULATE, False)
        for ki in cutlass.range(2048 // K_TILE, unroll=2):
            ab_pipe.consumer_wait(state)
            for ki16 in cutlass.range_constexpr(K_TILE // 16):
                selector = (None, None, ki16, state.index)
                cute.gemm(mma, c, a_frag[selector], b_frag[selector], c)
                mma.set(tcgen05.Field.ACCUMULATE, True)
            ab_pipe.consumer_release(state)
            state.advance()
        return state

    @cute.jit
    def finish_tile(
        c,
        indices,
        full,
        tid,
        row_base,
        nt,
        rows,
        bias,
        cos_row,
        sin_row,
        q,
        k,
        v,
        small: cutlass.Constexpr,
    ):
        tile_m = CTA_ROWS
        tile_n = cute.make_layout(64)
        n_subtiles = N // 64
        if cutlass.const_expr(small):
            tile_m = TAIL_TILE[0] // 2
            tile_n = cute.make_layout((64, 2), stride=(1, N // 2))
            n_subtiles = N // 128
        epi_tile = (cute.make_layout(tile_m), tile_n)
        heads = cute.flat_divide(c, epi_tile)
        coords = cute.flat_divide(indices, epi_tile)
        atom = cute.make_copy_atom(tcgen05.Ld32x32bOp(tcgen05.Repetition.x64), F32)
        copy = tcgen05.make_tmem_copy(atom, heads[None, None, 0, 0])
        thread = copy.get_slice(tid)
        source = thread.partition_S(heads)
        coords = thread.partition_D(coords)
        head_indices = coords[None, None, None, 0, 0]
        row = row_base + head_indices[0][0]
        raw = cute.make_rmem_tensor(head_indices.shape, F32)
        values = cute.make_rmem_tensor(head_indices.shape, F32)
        scores = cute.make_rmem_tensor(head_indices.shape, F16)
        bias_head = cute.make_rmem_tensor(64, F16)
        bias_heads = cute.make_tensor(bias.iterator, cute.make_layout((96, 64), stride=(64, 1)))
        for h in range(n_subtiles):
            _, output_col = coords[None, None, None, 0, h][0]
            packed_head = nt * (N // 64) + output_col // 64
            cute.autovec_copy(bias_heads[packed_head, None], bias_head)
            cute.copy(copy, source[None, None, None, 0, h], raw)
            if h == n_subtiles - 1:
                cute.arch.fence_view_async_tmem_load()
                with cute.arch.elect_one():
                    full.release()
            bias_values = cute.make_tensor(bias_head.iterator, raw.layout)
            projected = (raw.load() + bias_values.load().to(F32)).to(F16)
            if packed_head < 64:
                values.store(projected.to(F32))
                rotate_head(values, cos_row, sin_row, scores)
            else:
                scores.store(projected)
            if row < rows:
                if packed_head < 32:
                    store_head_direct(scores, q, row, packed_head)
                elif packed_head < 64:
                    store_head_direct(scores, k, row, packed_head - 32)
                else:
                    store_head_direct(scores, v, row, packed_head - 64)

    @cute.kernel
    def h3_vae_qkv_qk_rope_cute(
        mma,
        atom_a,
        map_a,
        atom_b,
        map_b,
        layout_a,
        layout_b,
        cluster_layout,
        scheduler_params,
        bias,
        cos,
        sin,
        q,
        k,
        v,
        store_q,
        store_k,
        store_v,
        layout_out,
        tail_mma,
        tail_atom_a,
        tail_map_a,
        tail_layout_a,
        q_direct,
        k_direct,
        v_direct,
        small_grid: cutlass.Constexpr,
        ab_stages: cutlass.Constexpr,
        a_hint_code: cutlass.Constexpr,
        b_hint_code: cutlass.Constexpr,
        c_hint_code: cutlass.Constexpr,
        group_m: cutlass.Constexpr,
    ):
        tid, _, _ = cute.arch.thread_idx()
        warp = cute.arch.make_warp_uniform(cute.arch.warp_idx())
        rank = cute.arch.block_idx_in_cluster()
        coord = cluster_layout.get_flat_coord(rank)
        leader = coord[0] == 0

        alloc = utils.SmemAllocator()
        bars = alloc.allocate(Barriers)
        a_smem = alloc.allocate_tensor(F16, layout_a.outer, 128, layout_a.inner)
        b_smem = alloc.allocate_tensor(F16, layout_b.outer, 128, layout_b.inner)
        out_smem = alloc.allocate_tensor(F16, layout_out.outer, 128, layout_out.inner)
        tmem = utils.TmemAllocator(
            bars.tmem_base.ptr,
            barrier_for_retrieve=pipeline.NamedBarrier(barrier_id=1, num_threads=THREADS),
            allocator_warp_id=0,
            is_two_cta=True,
            two_cta_tmem_dealloc_mbar_ptr=bars.deallocate.ptr,
        )

        single = pipeline.CooperativeGroup(pipeline.Agent.Thread)
        mma_consumers = pipeline.CooperativeGroup(pipeline.Agent.Thread, size=1)
        epi_consumers = pipeline.CooperativeGroup(pipeline.Agent.Thread, size=8)
        ab_pipe = pipeline.PipelineTmaUmma.create(
            barrier_storage=bars.operands.data_ptr(),
            num_stages=ab_stages,
            producer_group=single,
            consumer_group=mma_consumers,
            tx_count=(CTA_ROWS * K_TILE + (N // 2) * K_TILE) * 2 * 2,
            cta_layout_vmnk=cluster_layout,
            defer_sync=True,
        )
        ab_write, _ = ab_pipe.make_participants()
        acc_write, acc_read = pipeline.PipelineUmmaAsync.create(
            barrier_storage=bars.accumulator.data_ptr(),
            num_stages=ACC_STAGES,
            producer_group=single,
            consumer_group=epi_consumers,
            cta_layout_vmnk=cluster_layout,
            defer_sync=True,
        ).make_participants()
        store_pipe = pipeline.PipelineAsync.create(
            barrier_storage=bars.stores.data_ptr(),
            num_stages=STORE_STAGES,
            producer_group=pipeline.CooperativeGroup(pipeline.Agent.Thread, size=EPILOGUE_WARPS),
            consumer_group=single,
            defer_sync=True,
        )
        store_write, store_read = store_pipe.make_participants()
        clc_fetch = pipeline.PipelineClcFetchAsync.create(
            barrier_storage=bars.clc.data_ptr(),
            num_stages=CLC_STAGES,
            producer_group=single,
            consumer_group=pipeline.CooperativeGroup(
                pipeline.Agent.Thread,
                size=CLC_CONSUMERS,
            ),
            tx_count=16,
            cta_layout_vmnk=cluster_layout,
            defer_sync=True,
        )
        clc_read = pipeline.make_pipeline_state(pipeline.PipelineUserType.Consumer, CLC_STAGES)

        pipeline.pipeline_init_arrive(cluster_shape_mn=CLUSTER, is_relaxed=True)

        a_tiles = cute.local_tile(map_a, (TILE[0], K_TILE), (None, None))
        b_tiles = cute.local_tile(map_b, (N, K_TILE), (None, None))
        mma_slice = mma.get_slice(coord[0])
        a_slice = mma_slice.partition_A(a_tiles)
        b_slice = mma_slice.partition_B(b_tiles)

        a_copy_dst, a_copy_src = cpasync.tma_partition(
            atom_a,
            0,
            cute.make_layout(1),
            cute.group_modes(a_smem, 0, 3),
            cute.group_modes(a_slice, 0, 3),
        )
        b_copy_dst, b_copy_src = cpasync.tma_partition(
            atom_b,
            0,
            cute.make_layout(1),
            cute.group_modes(b_smem, 0, 3),
            cute.group_modes(b_slice, 0, 3),
        )
        tail_a_smem = cute.make_tensor(a_smem.iterator, tail_layout_a.outer)
        tail_a_tiles = cute.local_tile(tail_map_a, (TAIL_TILE[0], K_TILE), (None, None))
        tail_a_slice = tail_mma.get_slice(coord[0]).partition_A(tail_a_tiles)
        tail_a_dst, tail_a_src = cpasync.tma_partition(
            tail_atom_a,
            0,
            cute.make_layout(1),
            cute.group_modes(tail_a_smem, 0, 3),
            cute.group_modes(tail_a_slice, 0, 3),
        )
        tail_c_shape = tail_mma.partition_shape_C(TAIL_TILE[:2])
        tail_c_layout = tail_mma.make_fragment_C(tail_c_shape).layout
        c_shape = mma.partition_shape_C((TILE[0], N))
        c_layout = mma.make_fragment_C(cute.append(c_shape, ACC_STAGES)).layout

        if warp == TMA_WARP:
            cpasync.prefetch_descriptor(atom_a)
            cpasync.prefetch_descriptor(atom_b)
            cpasync.prefetch_descriptor(tail_atom_a)
        if warp == STORE_WARP:
            cpasync.prefetch_descriptor(store_q)
            cpasync.prefetch_descriptor(store_k)
            cpasync.prefetch_descriptor(store_v)
        pipeline.pipeline_init_wait(cluster_shape_mn=CLUSTER)

        tmem.allocate(N * ACC_STAGES)
        tmem.wait_for_alloc()
        ptr = tmem.retrieve_ptr(F32)
        tmem.relinquish_alloc_permit()

        scheduler = utils.ClcDynamicPersistentTileScheduler.create(
            scheduler_params,
            cute.arch.block_idx(),
            cute.arch.grid_dim(),
            bars.clc_response.data_ptr(),
        )
        work = scheduler.initial_work_tile_info()
        rows = cos.shape[0]
        tile_height = TAIL_TILE[0] if small_grid else TILE[0]
        num_m_tiles = cute.ceil_div(rows, tile_height)
        last_row_tile = num_m_tiles - 1
        last_rows = rows - last_row_tile * tile_height

        if warp == TMA_WARP:
            clc_write = pipeline.make_pipeline_state(
                pipeline.PipelineUserType.ProducerConsumer,
                CLC_STAGES,
            )
            while work.is_valid_tile:
                if leader:
                    clc_fetch.producer_acquire(clc_write)
                    response = (bars.clc_response.data_ptr() + clc_write.index * 4).align(16)
                    with cute.arch.elect_one():
                        cute.arch.issue_clc_query(
                            clc_fetch.producer_get_barrier(clc_write), response
                        )
                    clc_write.advance()
                tile = work.tile_idx[0] // CLUSTER[0]
                mt, nt = _decode_tile_mn(tile, num_m_tiles, group_m)
                use_tail = cutlass.Boolean(small_grid) | (
                    (mt == last_row_tile) & (last_rows <= TAIL_TILE[0])
                )
                tx = (CTA_ROWS + (N // 2)) * K_TILE * 4
                if use_tail:
                    tx = (TAIL_TILE[0] // 2 + (N // 2)) * K_TILE * 4
                for ki in range(2048 // K_TILE):
                    empty = ab_write.acquire_and_advance(expected_tx=cutlass.Int32(tx))
                    if use_tail:
                        if cutlass.const_expr(a_hint_code == 0):
                            cute.copy(
                                tail_atom_a,
                                tail_a_src[None, mt * (tile_height // TAIL_TILE[0]), ki],
                                tail_a_dst[None, empty.index],
                                tma_bar_ptr=empty.barrier,
                            )
                        else:
                            cute.copy(
                                tail_atom_a,
                                tail_a_src[None, mt * (tile_height // TAIL_TILE[0]), ki],
                                tail_a_dst[None, empty.index],
                                tma_bar_ptr=empty.barrier,
                                cache_policy=cutlass.Int64(_HINT_CODE_TO_POLICY[a_hint_code]),
                            )
                    else:
                        if cutlass.const_expr(a_hint_code == 0):
                            cute.copy(
                                atom_a,
                                a_copy_src[None, mt, ki],
                                a_copy_dst[None, empty.index],
                                tma_bar_ptr=empty.barrier,
                            )
                        else:
                            cute.copy(
                                atom_a,
                                a_copy_src[None, mt, ki],
                                a_copy_dst[None, empty.index],
                                tma_bar_ptr=empty.barrier,
                                cache_policy=cutlass.Int64(_HINT_CODE_TO_POLICY[a_hint_code]),
                            )
                    if cutlass.const_expr(b_hint_code == 0):
                        cute.copy(
                            atom_b,
                            b_copy_src[None, nt, ki],
                            b_copy_dst[None, empty.index],
                            tma_bar_ptr=empty.barrier,
                        )
                    else:
                        cute.copy(
                            atom_b,
                            b_copy_src[None, nt, ki],
                            b_copy_dst[None, empty.index],
                            tma_bar_ptr=empty.barrier,
                            cache_policy=cutlass.Int64(_HINT_CODE_TO_POLICY[b_hint_code]),
                        )
                work = consume_clc_response(
                    clc_fetch,
                    clc_read,
                    scheduler,
                    bars.clc_response.data_ptr(),
                )
                clc_read.advance()
            ab_write.tail()
            if leader:
                clc_fetch.producer_tail(clc_write)
        elif warp == MMA_WARP:
            accum = cute.make_tensor(ptr, c_layout)
            ab_state = pipeline.make_pipeline_state(pipeline.PipelineUserType.Consumer, ab_stages)
            while work.is_valid_tile:
                if leader:
                    tile = work.tile_idx[0] // CLUSTER[0]
                    mt, _ = _decode_tile_mn(tile, num_m_tiles, group_m)
                    use_tail = cutlass.Boolean(small_grid) | (
                        (mt == last_row_tile) & (last_rows <= TAIL_TILE[0])
                    )
                    empty_acc = acc_write.acquire_and_advance()
                    if use_tail:
                        c = cute.make_tensor(ptr + N * empty_acc.index, tail_c_layout)
                        ab_state = project_k(
                            c, tail_a_smem, b_smem, ab_pipe, ab_state, TAIL_TILE[0]
                        )
                    else:
                        c = accum[None, None, None, empty_acc.index]
                        ab_state = project_k(c, a_smem, b_smem, ab_pipe, ab_state, TILE[0])
                    empty_acc.commit()
                work = consume_clc_response(
                    clc_fetch,
                    clc_read,
                    scheduler,
                    bars.clc_response.data_ptr(),
                )
                clc_read.advance()
            if leader:
                acc_write.tail()
        elif warp == STORE_WARP:
            done = pipeline.make_pipeline_state(pipeline.PipelineUserType.Consumer, STORE_STAGES)
            pending = cutlass.Boolean(False)
            while work.is_valid_tile:
                tile = work.tile_idx[0] // CLUSTER[0]
                mt, nt = _decode_tile_mn(tile, num_m_tiles, group_m)
                row_tile = mt * CLUSTER[0] + coord[0]
                use_tail = cutlass.Boolean(small_grid) | (
                    (mt == last_row_tile) & (last_rows <= TAIL_TILE[0])
                )
                if (nt == 0) & (mt < last_row_tile) & (~cutlass.Boolean(small_grid)):
                    for ki in cutlass.range_constexpr(8):
                        cute.prefetch(atom_a, a_copy_src[None, mt + 1, ki])
                if not use_tail:
                    for h in range(N // 64):
                        packed_head = nt * (N // 64) + h
                        head = packed_head % 32
                        full_store = store_read.wait_and_advance()
                        if packed_head < 32:
                            src, dst = store_partition(store_q, q, out_smem, row_tile, head)
                            if cutlass.const_expr(c_hint_code == 0):
                                cute.copy(store_q, src[None, full_store.index], dst)
                            else:
                                cute.copy(
                                    store_q,
                                    src[None, full_store.index],
                                    dst,
                                    cache_policy=cutlass.Int64(_HINT_CODE_TO_POLICY[c_hint_code]),
                                )
                        elif packed_head < 64:
                            src, dst = store_partition(store_k, k, out_smem, row_tile, head)
                            if cutlass.const_expr(c_hint_code == 0):
                                cute.copy(store_k, src[None, full_store.index], dst)
                            else:
                                cute.copy(
                                    store_k,
                                    src[None, full_store.index],
                                    dst,
                                    cache_policy=cutlass.Int64(_HINT_CODE_TO_POLICY[c_hint_code]),
                                )
                        else:
                            src, dst = store_partition(store_v, v, out_smem, row_tile, head)
                            if cutlass.const_expr(c_hint_code == 0):
                                cute.copy(store_v, src[None, full_store.index], dst)
                            else:
                                cute.copy(
                                    store_v,
                                    src[None, full_store.index],
                                    dst,
                                    cache_policy=cutlass.Int64(_HINT_CODE_TO_POLICY[c_hint_code]),
                                )
                        cute.arch.cp_async_bulk_commit_group()
                        if pending:
                            cute.arch.cp_async_bulk_wait_group(1, read=True)
                            cute.arch.sync_warp()
                            with cute.arch.elect_one():
                                store_pipe.consumer_release(done)
                            done.advance()
                        pending = cutlass.Boolean(True)
                work = consume_clc_response(
                    clc_fetch,
                    clc_read,
                    scheduler,
                    bars.clc_response.data_ptr(),
                )
                clc_read.advance()
            if pending:
                cute.arch.cp_async_bulk_wait_group(0, read=False)
                cute.arch.sync_warp()
                with cute.arch.elect_one():
                    store_pipe.consumer_release(done)
        elif warp < EPILOGUE_WARPS:
            accum = cute.make_tensor(ptr, c_layout)
            tail_slice = tail_mma.get_slice(coord[0])
            tail_coords = tail_slice.partition_C(cute.make_identity_tensor(TAIL_TILE[:2]))
            while work.is_valid_tile:
                tile = work.tile_idx[0] // CLUSTER[0]
                mt, nt = _decode_tile_mn(tile, num_m_tiles, group_m)
                use_tail = cutlass.Boolean(small_grid) | (
                    (mt == last_row_tile) & (last_rows <= TAIL_TILE[0])
                )
                row_base = mt * TILE[0] + coord[0] * CTA_ROWS
                is_qk = nt < (4096 // N)
                row_idx = row_base + tid
                if use_tail:
                    row_idx = (
                        mt * tile_height
                        + coord[0] * (TAIL_TILE[0] // 2)
                        + tid % (TAIL_TILE[0] // 2)
                    )
                row = cutlass.min(row_idx, rows - 1)
                row_cos = cute.make_rmem_tensor((48,), F32)
                row_sin = cute.make_rmem_tensor((48,), F32)
                if is_qk:
                    cute.autovec_copy(cos[row, None], row_cos)
                    cute.autovec_copy(sin[row, None], row_sin)
                    for j in cutlass.range_constexpr(24):
                        row_sin[j] = -row_sin[j]

                full_acc = acc_read.wait_and_advance()
                if use_tail:
                    tail_c = cute.make_tensor(ptr + N * full_acc.index, tail_c_layout)
                    finish_tile(
                        tail_c[(None, None), 0, 0],
                        tail_coords[(None, None), 0, 0],
                        full_acc,
                        tid,
                        mt * tile_height,
                        nt,
                        rows,
                        bias,
                        row_cos,
                        row_sin,
                        q_direct,
                        k_direct,
                        v_direct,
                        True,
                    )
                else:
                    c_tile = accum[(None, None), 0, 0, full_acc.index]
                    heads = cute.flat_divide(c_tile, EPI_TILE)
                    t2r_atom = cute.make_copy_atom(tcgen05.Ld32x32bOp(tcgen05.Repetition.x64), F32)
                    t2r = tcgen05.make_tmem_copy(t2r_atom, heads[None, None, 0, 0])
                    thread_copy = t2r.get_slice(tid)
                    source = thread_copy.partition_S(heads)
                    coord_head = thread_copy.partition_D(cute.make_identity_tensor(EPI_TILE))
                    output_slots = thread_copy.partition_D(out_smem)
                    regs = cute.make_rmem_tensor(coord_head.shape, F32)
                    scores = cute.make_rmem_tensor(coord_head.shape, F16)
                    bias_head = cute.make_rmem_tensor((64,), F16)
                    bias_heads = cute.make_tensor(
                        bias.iterator,
                        cute.make_layout((96, 64), stride=(64, 1)),
                    )
                    values = cute.make_rmem_tensor(coord_head.shape, F32)

                    for h in range(N // 64):
                        packed_head = nt * (N // 64) + h
                        cute.autovec_copy(bias_heads[packed_head, None], bias_head)
                        cute.copy(t2r, source[None, None, None, 0, h], regs)
                        if h == N // 64 - 1:
                            cute.arch.fence_view_async_tmem_load()
                            with cute.arch.elect_one():
                                full_acc.release()
                        bias_values = cute.make_tensor(bias_head.iterator, regs.layout)
                        projected = (regs.load() + bias_values.load().to(F32)).to(F16)
                        if is_qk:
                            values.store(projected.to(F32))
                            rotate_head(values, row_cos, row_sin, scores)
                        else:
                            scores.store(projected)

                        empty_store = store_write.acquire_and_advance()
                        cute.autovec_copy(scores, output_slots[None, None, None, empty_store.index])
                        cute.arch.fence_view_async_shared()
                        cute.arch.sync_warp()
                        with cute.arch.elect_one():
                            empty_store.commit()

                work = consume_clc_response(
                    clc_fetch,
                    clc_read,
                    scheduler,
                    bars.clc_response.data_ptr(),
                )
                clc_read.advance()

        cute.arch.barrier()
        tmem.free(ptr)

    class _VaeQkvLauncher:
        """Hold compile-time tuning parameters on ``self`` so TVM-FFI sees only (*tensors, stream)."""

        def __init__(
            self,
            *,
            cta_pairs: int,
            ab_stages: int,
            a_hint_code: int,
            b_hint_code: int,
            c_hint_code: int,
            group_m: int,
        ):
            self.cta_pairs = int(cta_pairs)
            self.ab_stages = int(ab_stages)
            self.a_hint_code = int(a_hint_code)
            self.b_hint_code = int(b_hint_code)
            self.c_hint_code = int(c_hint_code)
            self.group_m = int(group_m)

        @cute.jit
        def __call__(
            self,
            x,
            weight,
            bias,
            cos,
            sin,
            q,
            k,
            v,
            stream: cuda.CUstream,
        ):
            mma = cute.make_tiled_mma(
                tcgen05.MmaF16BF16Op(
                    F16,
                    F32,
                    (TILE[0], N, 16),
                    tcgen05.CtaGroup.TWO,
                    tcgen05.OperandSource.SMEM,
                    tcgen05.OperandMajorMode.K,
                    tcgen05.OperandMajorMode.K,
                )
            )
            la = sm100.make_smem_layout_a(mma, TILE, F16, self.ab_stages)
            lb = sm100.make_smem_layout_b(mma, TILE, F16, self.ab_stages)
            cl = cute.tiled_divide(cute.make_layout(CLUSTER), (mma.thr_id,))
            op = cpasync.CopyBulkTensorTileG2SOp(tcgen05.CtaGroup.TWO)
            atom_a, map_a = cute.nvgpu.make_tiled_tma_atom_A(
                op,
                x,
                cute.slice_(la, (None, None, None, 0)),
                TILE,
                mma,
            )
            atom_b, map_b = cute.nvgpu.make_tiled_tma_atom_B(
                op,
                weight,
                cute.slice_(lb, (None, None, None, 0)),
                TILE,
                mma,
            )
            epi_layout = (cute.make_layout(EPI_TILE[0]), cute.make_layout(EPI_TILE[1]))
            layout_out = sm100.make_smem_layout_epi(
                F16, utils.LayoutEnum.ROW_MAJOR, epi_layout, STORE_STAGES
            )
            out_stage = cute.slice_(layout_out, (None, None, 0))
            q_direct, k_direct, v_direct = q, k, v
            store_op = cpasync.CopyBulkTensorTileS2GOp()
            store_q, q = cpasync.make_tiled_tma_atom(store_op, q, out_stage, epi_layout)
            store_k, k = cpasync.make_tiled_tma_atom(store_op, k, out_stage, epi_layout)
            store_v, v = cpasync.make_tiled_tma_atom(store_op, v, out_stage, epi_layout)
            tail_mma = cute.make_tiled_mma(
                tcgen05.MmaF16BF16Op(
                    F16,
                    F32,
                    (TAIL_TILE[0], N, 16),
                    tcgen05.CtaGroup.TWO,
                    tcgen05.OperandSource.SMEM,
                    tcgen05.OperandMajorMode.K,
                    tcgen05.OperandMajorMode.K,
                )
            )
            compact_tail = sm100.make_smem_layout_a(tail_mma, TAIL_TILE, F16, self.ab_stages)
            compact_outer = compact_tail.outer
            padded_outer = cute.make_layout(
                compact_outer.shape,
                stride=(*compact_outer.stride[:3], la.outer.stride[3]),
            )
            tail_layout_a = cute.make_composed_layout(compact_tail.inner, 0, padded_outer)
            tail_atom_a, tail_map_a = cute.nvgpu.make_tiled_tma_atom_A(
                op,
                x,
                cute.slice_(tail_layout_a, (None, None, None, 0)),
                TAIL_TILE,
                tail_mma,
            )
            wide_tiles = cute.ceil_div(x.shape[0], TILE[0]) * N_TILES
            short_tiles = cute.ceil_div(x.shape[0], TAIL_TILE[0]) * N_TILES
            wide_waves = cute.ceil_div(wide_tiles, self.cta_pairs)
            short_waves = cute.ceil_div(short_tiles, self.cta_pairs)
            small_grid = wide_waves <= 4 and short_waves * TAIL_TILE[0] < wide_waves * TILE[0]
            tiles = short_tiles if small_grid else wide_tiles
            scheduler_params = utils.ClcDynamicPersistentTileSchedulerParams(
                (tiles * CLUSTER[0], 1, 1),
                CLUSTER,
            )
            grid = utils.ClcDynamicPersistentTileScheduler.get_grid_shape(scheduler_params)
            h3_vae_qkv_qk_rope_cute(
                mma,
                atom_a,
                map_a,
                atom_b,
                map_b,
                la,
                lb,
                cl,
                scheduler_params,
                bias,
                cos,
                sin,
                q,
                k,
                v,
                store_q,
                store_k,
                store_v,
                layout_out,
                tail_mma,
                tail_atom_a,
                tail_map_a,
                tail_layout_a,
                q_direct,
                k_direct,
                v_direct,
                small_grid,
                self.ab_stages,
                self.a_hint_code,
                self.b_hint_code,
                self.c_hint_code,
                self.group_m,
            ).launch(
                grid=grid,
                block=[THREADS, 1, 1],
                cluster=CLUSTER,
                stream=stream,
            )

    # Cache executable code by (device, token count).
    _compiled: dict[tuple[int, int], object] = {}

    def _run_vae_qkv_qk_rope_cute(x, weight, bias, cos, sin, q_out, k_out, v_out):
        tensors = (
            x.view(-1, VAE_QKV_HIDDEN_DIM),
            weight,
            bias,
            cos.view(-1, VAE_QKV_ROTARY_DIM),
            sin.view(-1, VAE_QKV_ROTARY_DIM),
            q_out.view(-1, VAE_QKV_HIDDEN_DIM),
            k_out.view(-1, VAE_QKV_HIDDEN_DIM),
            v_out.view(-1, VAE_QKV_HIDDEN_DIM),
        )
        device_idx = x.device.index if x.device.index is not None else torch.cuda.current_device()
        key = (device_idx, tensors[0].shape[0])
        executable = _compiled.get(key)
        if executable is None:
            props = torch.cuda.get_device_properties(x.device)
            cta_pairs = max(1, int(props.multi_processor_count) // 2)
            launcher = _VaeQkvLauncher(
                cta_pairs=cta_pairs,
                ab_stages=_AB_STAGES,
                a_hint_code=_A_HINT_CODE,
                b_hint_code=_B_HINT_CODE,
                c_hint_code=_C_HINT_CODE,
                group_m=_GROUP_M,
            )
            args = tuple(from_dlpack(t, assumed_align=32, enable_tvm_ffi=True) for t in tensors)
            stream = make_fake_stream(use_tvm_ffi_env_stream=True)
            executable = cute.compile(
                launcher,
                *args,
                stream,
                options="--enable-tvm-ffi",
            )
            _compiled[key] = executable
        executable(*tensors)


def vae_qkv_qk_rope_cute_available() -> bool:
    """Return True when Blackwell SM100+ CuTe-DSL fused Video VAE QKV+QK-Norm+RoPE is usable."""
    return _CUTE_AVAILABLE and torch.cuda.is_available() and get_sm_version() in (100, 103)


def _ensure_aligned_32(t: torch.Tensor) -> torch.Tensor:
    """Ensure ``t`` is contiguous and 32-byte aligned for TMA / direct 256-bit stores."""
    if not t.is_contiguous():
        t = t.contiguous()
    if t.data_ptr() % 32 != 0:
        t = t.clone()
    return t


@torch.library.custom_op(
    "trtllm::minimax_h3_v2_vae_qkv_qk_rope_cute_u1",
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
        raise RuntimeError("CuTe-DSL (nvidia-cutlass-dsl) is not available")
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
    return torch.ops.trtllm.minimax_h3_v2_vae_qkv_qk_rope_cute_u1(x, weight, bias, cos, sin)


__all__ = [
    "VAE_QKV_EPS",
    "VAE_QKV_HEAD_DIM",
    "VAE_QKV_HIDDEN_DIM",
    "VAE_QKV_NUM_HEADS",
    "VAE_QKV_QKV_DIM",
    "VAE_QKV_ROTARY_DIM",
    "VAE_QKV_SEQ_LEN",
    "vae_qkv_qk_rope_cute",
    "vae_qkv_qk_rope_cute_available",
]
