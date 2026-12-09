# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Blackwell SM100+ CuTe-DSL static-FP8 down_proj GEMM kernel for MiniMax-H3.

Harvested from Kernel Factory campaign ``20j7h73ne16psb07ddpv3xk6g0`` round 1
(``fp8_persistent_swap_clc_single_row_reuse_x``, candidate
``e22483abe98826c2575b0c540c4ff42a6637ae5c686146d0f39b71626f0506fa``,
source_hash ``a1aed8c1de3dc086bb66dfa107d34c662172c4c9d700c8d9ec311064eeda436c``,
B200 KF latency 1.7659 ms vs 1.8826 ms cuBLAS baseline).

Computes static-FP8 ``down_proj`` GEMM ``[M, 14336] x [5376, 14336]^T -> [M, 5376]`` BF16
with per-tensor FP32 scales ``scale_a`` and ``scale_b``, wrapped in an opaque
``torch.library.custom_op("trtllm::minimax_h3_kf_fp8_down_proj")`` safe for
``torch.compile``.
"""

import torch

_CUTE_DSL_AVAILABLE = False
try:
    import cutlass
    import cutlass.cute as cute
    from cuda.bindings import driver as cuda
    from cutlass import pipeline, utils
    from cutlass._mlir.dialects import llvm
    from cutlass.cute.nvgpu import cpasync, tcgen05
    from cutlass.cute.runtime import from_dlpack, make_fake_stream
    from cutlass.cutlass_dsl import dsl_user_op

    _CUTE_DSL_AVAILABLE = True
except ImportError:
    _CUTE_DSL_AVAILABLE = False

K = 14336
N = 5376


if _CUTE_DSL_AVAILABLE:
    FP8 = cutlass.Float8E4M3FN
    FP32 = cutlass.Float32
    BF16 = cutlass.BFloat16

    @dsl_user_op
    def _epilogue_sync(*, loc=None, ip=None):
        # The four epilogue warps synchronize independently of TMA and MMA.
        llvm.inline_asm(
            None,
            [],
            "barrier.cta.sync 1, 128;",
            "~{memory}",
            has_side_effects=True,
            asm_dialect=0,
            loc=loc,
            ip=ip,
        )

    @dsl_user_op
    def _tmem_fence(phase, *, loc=None, ip=None):
        llvm.inline_asm(
            None,
            [],
            f"tcgen05.fence::{phase};",
            "~{memory}",
            has_side_effects=True,
            asm_dialect=0,
            loc=loc,
            ip=ip,
        )

    @dsl_user_op
    def _decode_clc_response(response, *, loc=None, ip=None):
        i32 = cutlass.Int32.mlir_type
        pair = llvm.StructType.get_literal([i32, i32])
        code = """{
            .reg .b128 handle;
            .reg .pred canceled;
            ld.shared.b128 handle, [$2];
            clusterlaunchcontrol.query_cancel.is_canceled.pred.b128 canceled, handle;
            selp.u32 $1, 1, 0, canceled;
            mov.u32 $0, 0;
            @canceled clusterlaunchcontrol.query_cancel.get_first_ctaid::x.b32.b128 $0, handle;
        }"""
        decoded = llvm.inline_asm(
            pair,
            [cutlass.Int32(response.toint()).ir_value()],
            code,
            "=r,=r,r,~{memory}",
            has_side_effects=True,
            asm_dialect=0,
            loc=loc,
            ip=ip,
        )
        return (
            cutlass.Int32(llvm.extractvalue(i32, decoded, [0], loc=loc, ip=ip)),
            cutlass.Int32(llvm.extractvalue(i32, decoded, [1], loc=loc, ip=ip)),
        )

    @cute.jit
    def _next_clc_work(clc, state, response):
        clc.consumer_wait(state)
        block_x, valid = _decode_clc_response(response)
        # The next asynchronous response must follow the generic shared read.
        cute.arch.fence_proxy("async.shared", space="cta")
        clc.consumer_release(state)
        state.advance()
        return block_x // 2, cutlass.Boolean(valid), state

    @cute.jit
    def _matrix_modes(tensor):
        # Fold the MMA atom and its replication into the two matrix dimensions.
        s = tensor.layout.shape
        d = tensor.layout.stride
        layout = cute.make_layout(
            ((s[0][0], s[1]), (s[0][1], s[2]), *s[3:]),
            stride=((d[0][0], d[1]), (d[0][1], d[2]), *d[3:]),
        )
        return cute.make_tensor(tensor.iterator, layout)

    class PersistentGemm:
        store_stages = 2
        acc_stages = 2

        def __init__(self, tile_m, tile_n, ab_stages, weight_band):
            self.tile = (tile_m, tile_n, 128)
            self.ab_stages = ab_stages
            self.weight_band = weight_band

        @cute.jit
        def launch(self, a, b, scale_a, scale_b, out, stream: cuda.CUstream):
            tm, tn, tk = self.tile
            a, b = b, a
            m, n = N, out.shape[0]
            out = cute.make_tensor(out.iterator, cute.make_layout((m, n), stride=(1, N)))
            order = utils.LayoutEnum.COL_MAJOR
            mma = utils.sm100.make_trivial_tiled_mma(
                FP8,
                tcgen05.OperandMajorMode.K,
                tcgen05.OperandMajorMode.K,
                FP32,
                tcgen05.CtaGroup.TWO,
                (tm, tn),
            )
            cluster = (2, 1, 1)
            cluster_layout = cute.tiled_divide(cute.make_layout(cluster), (mma.thr_id.shape,))
            a_staged = utils.sm100.make_smem_layout_a(mma, self.tile, FP8, self.ab_stages)
            b_staged = utils.sm100.make_smem_layout_b(mma, self.tile, FP8, self.ab_stages)
            a_layout = cute.slice_(a_staged, (None, None, None, 0))
            b_layout = cute.slice_(b_staged, (None, None, None, 0))
            a_op = utils.sm100.cluster_shape_to_tma_atom_A((2, 1), mma.thr_id)
            b_op = utils.sm100.cluster_shape_to_tma_atom_B((2, 1), mma.thr_id)
            a_atom, a_coords = cute.nvgpu.make_tiled_tma_atom_A(
                a_op, a, a_layout, self.tile, mma, cluster_layout.shape
            )
            b_atom, b_coords = cute.nvgpu.make_tiled_tma_atom_B(
                b_op, b, b_layout, self.tile, mma, cluster_layout.shape
            )
            tma_bytes = 2 * (cute.size(a_layout) + cute.size(b_layout))
            epi = utils.sm100.compute_epilogue_tile_shape((tm // 2, tn, tk), True, order, BF16)
            c_staged = utils.sm100.make_smem_layout_epi(BF16, order, epi, self.store_stages)
            c_atom, c_coords = cpasync.make_tiled_tma_atom(
                cpasync.CopyBulkTensorTileS2GOp(), out, cute.select(c_staged, mode=[0, 1]), epi
            )
            grid_m = m // tm
            grid_n = cute.ceil_div(n, tn)
            grid_clusters = grid_m * grid_n

            self.h3_kf_fp8_down_proj_gemm(
                mma,
                cluster_layout,
                a_atom,
                a_coords,
                b_atom,
                b_coords,
                c_atom,
                c_coords,
                scale_a,
                scale_b,
                a_staged,
                b_staged,
                c_staged,
                epi,
                order,
                tma_bytes,
                grid_n,
            ).launch(
                grid=(grid_clusters * 2, 1, 1),
                block=(224, 1, 1),
                cluster=cluster,
                stream=stream,
            )

        @cute.jit
        def _tile_coords(self, tile_id, columns: cutlass.Int32):
            band_size = self.weight_band * columns
            band = tile_id // band_size
            offset = tile_id % band_size
            return (
                band * self.weight_band + offset % self.weight_band,
                offset // self.weight_band,
            )

        @cute.kernel
        def h3_kf_fp8_down_proj_gemm(
            self,
            mma,
            cluster_layout,
            a_atom,
            a_coords,
            b_atom,
            b_coords,
            c_atom,
            c_coords,
            scale_a,
            scale_b,
            a_staged,
            b_staged,
            c_staged,
            epi,
            order: cutlass.Constexpr,
            tma_bytes: cutlass.Constexpr,
            grids_n: cutlass.Int32,
        ):
            tm, tn, tk = self.tile
            warp = cute.arch.make_warp_uniform(cute.arch.warp_idx())
            tid, _, _ = cute.arch.thread_idx()
            bx, _, _ = cute.arch.block_idx()
            rank = cute.arch.make_warp_uniform(cute.arch.block_idx_in_cluster())
            leader = rank == 0
            first = bx // 2

            if warp == 5:
                cpasync.prefetch_descriptor(a_atom)
                cpasync.prefetch_descriptor(b_atom)
                cpasync.prefetch_descriptor(c_atom)

            @cute.struct
            class Control:
                ab: cute.struct.MemRange[cutlass.Int64, 2 * self.ab_stages]
                acc: cute.struct.MemRange[cutlass.Int64, 2 * self.acc_stages]
                free: cutlass.Int64
                tmem: cutlass.Int32
                clc_barriers: cute.struct.MemRange[cutlass.Int64, 2]
                clc_response: cute.struct.Align[cute.struct.MemRange[cutlass.Int32, 4], 16]

            smem = utils.SmemAllocator()
            ctrl = smem.allocate(Control)
            shared_a = smem.allocate_tensor(FP8, a_staged.outer, 128, a_staged.inner)
            shared_b = smem.allocate_tensor(FP8, b_staged.outer, 128, b_staged.inner)
            shared_c = smem.allocate_tensor(BF16, c_staged.outer, 128, c_staged.inner)
            producer = pipeline.CooperativeGroup(pipeline.Agent.Thread)
            ab = pipeline.PipelineTmaUmma.create(
                num_stages=self.ab_stages,
                producer_group=producer,
                consumer_group=producer,
                tx_count=tma_bytes,
                barrier_storage=ctrl.ab.data_ptr(),
                cta_layout_vmnk=cluster_layout,
                defer_sync=True,
            )
            acc = pipeline.PipelineUmmaAsync.create(
                num_stages=self.acc_stages,
                producer_group=producer,
                consumer_group=pipeline.CooperativeGroup(pipeline.Agent.Thread, 8),
                barrier_storage=ctrl.acc.data_ptr(),
                cta_layout_vmnk=cluster_layout,
                defer_sync=True,
            )
            clc = pipeline.PipelineClcFetchAsync.create(
                num_stages=1,
                producer_group=producer,
                consumer_group=pipeline.CooperativeGroup(pipeline.Agent.Thread, 13 * 32),
                tx_count=16,
                barrier_storage=ctrl.clc_barriers.data_ptr(),
                cta_layout_vmnk=cluster_layout,
                defer_sync=True,
            )
            response = ctrl.clc_response.data_ptr()
            tmem = utils.TmemAllocator(
                ctrl.tmem.ptr,
                barrier_for_retrieve=pipeline.NamedBarrier(2, 224),
                allocator_warp_id=0,
                is_two_cta=True,
                two_cta_tmem_dealloc_mbar_ptr=ctrl.free.ptr,
            )
            pipeline.pipeline_init_arrive(cluster_shape_mn=cluster_layout, is_relaxed=True)
            mma_lane = mma.get_slice(rank)
            acc_shape = mma.partition_shape_C((tm, tn))
            acc_fragment = mma.make_fragment_C(cute.append(acc_shape, self.acc_stages))
            alloc_cols = utils.get_num_tmem_alloc_cols(acc_fragment)
            pipeline.pipeline_init_wait(cluster_shape_mn=cluster_layout)
            tmem.allocate(alloc_cols)
            tmem.wait_for_alloc()
            clc_state = pipeline.make_pipeline_state(pipeline.PipelineUserType.Consumer, 1)
            work = first
            valid = cutlass.Boolean(True)

            if warp == 6 and leader:
                query_state = pipeline.make_pipeline_state(
                    pipeline.PipelineUserType.ProducerConsumer, 1
                )
                while valid:
                    clc.producer_acquire(query_state)
                    ready = clc.producer_get_barrier(query_state)
                    with cute.arch.elect_one():
                        cute.arch.issue_clc_query(ready, response)
                    query_state.advance()
                    work, valid, clc_state = _next_clc_work(clc, clc_state, response)
                clc.producer_tail(query_state)

            if warp == 5:
                gm_a = cute.local_tile(a_coords, (tm, tk), (None, None))
                gm_b = cute.local_tile(b_coords, (tn, tk), (None, None))
                a_smem, a_global = cpasync.tma_partition(
                    a_atom,
                    0,
                    cute.make_layout(1),
                    cute.group_modes(shared_a, 0, 3),
                    cute.group_modes(mma_lane.partition_A(gm_a), 0, 3),
                )
                b_smem, b_global = cpasync.tma_partition(
                    b_atom,
                    0,
                    cute.make_layout(1),
                    cute.group_modes(shared_b, 0, 3),
                    cute.group_modes(mma_lane.partition_B(gm_b), 0, 3),
                )
                load_state = pipeline.make_pipeline_state(
                    pipeline.PipelineUserType.Producer, self.ab_stages
                )
                while valid:
                    row, col = self._tile_coords(work, grids_n)
                    for kt in cutlass.range(K // tk, unroll=1):
                        ab.producer_acquire(load_state)
                        barrier = ab.producer_get_barrier(load_state)
                        slot = load_state.index
                        cute.copy(
                            a_atom,
                            a_global[None, row, kt],
                            a_smem[None, slot],
                            tma_bar_ptr=barrier,
                        )
                        cute.copy(
                            b_atom,
                            b_global[None, col, kt],
                            b_smem[None, slot],
                            tma_bar_ptr=barrier,
                        )
                        load_state.advance()
                    work, valid, clc_state = _next_clc_work(clc, clc_state, response)
                ab.producer_tail(load_state)

            if warp == 4:
                accumulators = cute.make_tensor(tmem.retrieve_ptr(FP32), acc_fragment.layout)
                a_desc = mma.make_fragment_A(shared_a)
                b_desc = mma.make_fragment_B(shared_b)
                read_state = pipeline.make_pipeline_state(
                    pipeline.PipelineUserType.Consumer, self.ab_stages
                )
                write_state = pipeline.make_pipeline_state(
                    pipeline.PipelineUserType.Producer, self.acc_stages
                )
                while valid:
                    if leader:
                        acc.producer_acquire(write_state)
                        _tmem_fence("after_thread_sync")
                        result = accumulators[None, None, None, write_state.index]
                        mma.set(tcgen05.Field.ACCUMULATE, False)
                        for kt in cutlass.range(K // tk, unroll=1):
                            ab.consumer_wait(read_state)
                            for k_inst in cutlass.range_constexpr(cute.size(a_desc, mode=[2])):
                                coord = (None, None, k_inst, read_state.index)
                                cute.gemm(mma, result, a_desc[coord], b_desc[coord], result)
                                mma.set(tcgen05.Field.ACCUMULATE, True)
                            ab.consumer_release(read_state)
                            read_state.advance()
                        acc.producer_commit(write_state)
                        write_state.advance()
                    work, valid, clc_state = _next_clc_work(clc, clc_state, response)
                if leader:
                    acc.producer_tail(write_state)

            if warp < 4:
                tmem_ptr = tmem.retrieve_ptr(FP32)
                accumulators = cute.make_tensor(tmem_ptr, acc_fragment.layout)
                acc_sub = cute.flat_divide(_matrix_modes(accumulators), epi)
                output_tiles = cute.local_tile(c_coords, (tm, tn), (None, None))
                c_sub = cute.flat_divide(_matrix_modes(mma_lane.partition_C(output_tiles)), epi)

                load_op = utils.sm100.get_tmem_load_op((tm // 2, tn), order, BF16, FP32, epi, True)
                load = tcgen05.make_tmem_copy(load_op, acc_sub[None, None, 0, 0, 0])
                lane_load = load.get_slice(tid)
                reg_src = lane_load.partition_S(acc_sub)
                lane_out = lane_load.partition_D(c_sub)
                reg_fp32 = cute.make_rmem_tensor(lane_out[None, None, None, 0, 0, 0, 0].shape, FP32)
                reg_bf16 = cute.make_rmem_tensor(reg_fp32.shape, BF16)
                store_op = utils.sm100.get_smem_store_op(order, BF16, FP32, load)
                stage_out = cute.make_tiled_copy_D(store_op, load)
                reg_store = stage_out.retile(reg_bf16)
                scaled_src = stage_out.retile(reg_fp32)
                smem_dst = stage_out.get_slice(tid).partition_D(shared_c)
                tma_src, tma_dst = cpasync.tma_partition(
                    c_atom,
                    0,
                    cute.make_layout(1),
                    cute.group_modes(shared_c, 0, 2),
                    cute.group_modes(c_sub, 0, 2),
                )
                store_pipe = pipeline.PipelineTmaStore.create(
                    num_stages=self.store_stages,
                    producer_group=pipeline.CooperativeGroup(pipeline.Agent.Thread, 128),
                )
                state = pipeline.make_pipeline_state(
                    pipeline.PipelineUserType.Consumer, self.acc_stages
                )
                sa = scale_a[0]
                sb = scale_b[0]
                store_index = cutlass.Int32(0)
                while valid:
                    row, col = self._tile_coords(work, grids_n)
                    src = cute.group_modes(reg_src[None, None, None, None, None, state.index], 3, 5)
                    dst = cute.group_modes(tma_dst[None, None, None, row, col], 1, 3)
                    acc.consumer_wait(state)
                    _tmem_fence("after_thread_sync")
                    for sub in cutlass.range_constexpr(cute.size(src, mode=[3])):
                        cute.copy(load, src[None, None, None, sub], reg_fp32)
                        reg_store.store(((scaled_src.load() * sa) * sb).to(BF16))
                        stage = store_index % self.store_stages
                        cute.copy(stage_out, reg_store, smem_dst[None, None, None, stage])
                        cute.arch.fence_proxy("async.shared", space="cta")
                        _epilogue_sync()
                        if warp == 0:
                            cute.copy(c_atom, tma_src[None, stage], dst[None, sub])
                            store_pipe.producer_commit()
                            store_pipe.producer_acquire()
                        _epilogue_sync()
                        store_index += 1
                    cute.arch.fence_view_async_tmem_load()
                    _tmem_fence("before_thread_sync")
                    with cute.arch.elect_one():
                        acc.consumer_release(state)
                    state.advance()
                    work, valid, clc_state = _next_clc_work(clc, clc_state, response)
                if warp == 0:
                    store_pipe.producer_tail()
                _epilogue_sync()
                tmem.relinquish_alloc_permit()
                tmem.free(tmem_ptr)

    @cute.kernel
    def h3_kf_fp8_down_proj_gemv(x, weight, scale_a, scale_b, out):
        block, _, _ = cute.arch.block_idx()
        warp = cute.arch.warp_idx()
        lane = cute.arch.lane_idx()
        first_row = 2 * (block * 4 + warp)
        elements = 16
        step = 32 * elements
        vec = cute.make_layout(elements)
        x_ptr = x.iterator + lane * elements
        w_ptr = weight.iterator + first_row * K + lane * elements
        x_registers = cute.make_rmem_tensor(vec, FP8)
        w_first = cute.make_rmem_tensor(vec, FP8)
        w_second = cute.make_rmem_tensor(vec, FP8)
        acc_first = cute.make_rmem_tensor(vec, FP32)
        acc_second = cute.make_rmem_tensor(vec, FP32)
        acc_first.fill(FP32(0))
        acc_second.fill(FP32(0))
        load = cute.make_copy_atom(cute.nvgpu.CopyG2ROp(), FP8, num_bits_per_copy=128)
        for k_block in cutlass.range(K // step, unroll=2):
            offset = k_block * step
            cute.copy(load, cute.make_tensor((x_ptr + offset).align(16), vec), x_registers)
            cute.copy(load, cute.make_tensor((w_ptr + offset).align(16), vec), w_first)
            cute.copy(load, cute.make_tensor((w_ptr + K + offset).align(16), vec), w_second)
            values = x_registers.load().to(FP32)
            acc_first.store(acc_first.load() + values * w_first.load().to(FP32))
            acc_second.store(acc_second.load() + values * w_second.load().to(FP32))
        sum_first = FP32(0)
        sum_second = FP32(0)
        for elt in cutlass.range_constexpr(elements):
            sum_first += acc_first[elt]
            sum_second += acc_second[elt]
        sum_first = cute.arch.warp_reduction_sum(sum_first)
        sum_second = cute.arch.warp_reduction_sum(sum_second)
        if lane == 0:
            sa = scale_a[0]
            sb = scale_b[0]
            out[0, first_row] = ((sum_first * sa) * sb).to(BF16)
            out[0, first_row + 1] = ((sum_second * sa) * sb).to(BF16)

    PersistentGemm.h3_kf_fp8_down_proj_gemm.set_name_prefix(
        PersistentGemm.__name__,
        remove_cutlass_symbol=True,
        keep_mangled_name=False,
    )

    @cute.jit
    def _launch_gemv_bytes(
        ax,
        bw,
        scale_a,
        scale_b,
        out,
        stream: cuda.CUstream,
    ):
        a = cute.make_tensor(cute.recast_ptr(ax.iterator, dtype=FP8), ax.layout)
        b = cute.make_tensor(cute.recast_ptr(bw.iterator, dtype=FP8), bw.layout)
        h3_kf_fp8_down_proj_gemv(a, b, scale_a, scale_b, out).launch(
            grid=(N // 8, 1, 1),
            block=(128, 1, 1),
            stream=stream,
        )

    @cute.jit
    def _launch_gemm_bytes(
        config: cutlass.Constexpr,
        ax,
        bw,
        scale_a,
        scale_b,
        out,
        stream: cuda.CUstream,
    ):
        a = cute.make_tensor(cute.recast_ptr(ax.iterator, dtype=FP8), ax.layout)
        b = cute.make_tensor(cute.recast_ptr(bw.iterator, dtype=FP8), bw.layout)
        config.launch(a, b, scale_a, scale_b, out, stream)


_compiled: dict[tuple[int, str], object] = {}


def kf_fp8_down_proj_available(device: torch.device | None = None) -> bool:
    """Return True when the SM100 CuTe-DSL static-FP8 down_proj GEMM kernel is usable."""
    if not _CUTE_DSL_AVAILABLE or not torch.cuda.is_available():
        return False
    if device is not None and device.type != "cuda":
        return False
    return torch.cuda.get_device_capability(device) == (10, 0)


def _ensure_aligned_contiguous(tensor: torch.Tensor) -> torch.Tensor:
    if not tensor.is_contiguous():
        tensor = tensor.contiguous()
    if (tensor.data_ptr() & 15) != 0:
        tensor = tensor.clone()
    return tensor


def _ensure_scale_1d_fp32(scale: torch.Tensor, device: torch.device) -> torch.Tensor:
    if scale.device != device or scale.dtype != torch.float32:
        scale = scale.to(device=device, dtype=torch.float32)
    scale = scale.reshape(1)
    if not scale.is_contiguous():
        scale = scale.contiguous()
    if (scale.data_ptr() & 3) != 0:
        scale = scale.clone()
    return scale


def _config_bucket(rows: int) -> tuple[str, object | None]:
    if rows == 1:
        return "gemv", None
    if rows <= 96:
        columns = max(32, ((rows + 31) // 32) * 16)
        return f"s128_{columns}", PersistentGemm(128, columns, 8, 14)
    if rows <= 384:
        columns = ((rows + 95) // 96) * 32
        return f"m256_{columns}", PersistentGemm(256, columns, 8, 7)
    return "l256_256", PersistentGemm(256, 256, 6, 7)


@torch.no_grad()
def run(
    x: torch.Tensor,
    weight: torch.Tensor,
    scale_a: torch.Tensor,
    scale_b: torch.Tensor,
    out: torch.Tensor,
) -> None:
    """Execute the compiled CuTe-DSL static-FP8 down_proj GEMM kernel into preallocated ``out``."""
    device = x.device
    device_idx = device.index if device.index is not None else torch.cuda.current_device()
    rows = x.shape[0]
    bucket, config = _config_bucket(rows)
    key = (device_idx, bucket)
    x_bytes = x.view(torch.uint8)
    w_bytes = weight.view(torch.uint8)
    sa = _ensure_scale_1d_fp32(scale_a, device)
    sb = _ensure_scale_1d_fp32(scale_b, device)
    compiled = _compiled.get(key)
    with torch.cuda.device(device):
        if compiled is None:
            fake_stream = make_fake_stream(use_tvm_ffi_env_stream=True)
            if config is None:
                compiled = cute.compile(
                    _launch_gemv_bytes,
                    from_dlpack(x_bytes, assumed_align=16, enable_tvm_ffi=True),
                    from_dlpack(w_bytes, assumed_align=16, enable_tvm_ffi=True),
                    from_dlpack(sa, assumed_align=4, enable_tvm_ffi=True),
                    from_dlpack(sb, assumed_align=4, enable_tvm_ffi=True),
                    from_dlpack(out, assumed_align=16, enable_tvm_ffi=True),
                    fake_stream,
                    options="--enable-tvm-ffi",
                )
            else:
                s_sym = cute.sym_int()
                ax_f = cute.runtime.make_fake_tensor(
                    cutlass.Uint8, (s_sym, K), stride=(K, 1), assumed_align=16
                )
                bw_f = cute.runtime.make_fake_tensor(
                    cutlass.Uint8, (N, K), stride=(K, 1), assumed_align=16
                )
                sa_f = cute.runtime.make_fake_tensor(
                    cutlass.Float32, (1,), stride=(1,), assumed_align=4
                )
                sb_f = cute.runtime.make_fake_tensor(
                    cutlass.Float32, (1,), stride=(1,), assumed_align=4
                )
                out_f = cute.runtime.make_fake_tensor(
                    cutlass.BFloat16, (s_sym, N), stride=(N, 1), assumed_align=16
                )
                compiled = cute.compile(
                    _launch_gemm_bytes,
                    config,
                    ax_f,
                    bw_f,
                    sa_f,
                    sb_f,
                    out_f,
                    fake_stream,
                    options="--enable-tvm-ffi",
                )
            _compiled[key] = compiled
        compiled(x_bytes, w_bytes, sa, sb, out)


@torch.library.custom_op(
    "trtllm::minimax_h3_kf_fp8_down_proj",
    mutates_args=(),
    device_types="cuda",
    tags=(torch.Tag.needs_fixed_stride_order,),
)
def minimax_h3_kf_fp8_down_proj(
    x: torch.Tensor,
    weight: torch.Tensor,
    scale_a: torch.Tensor,
    scale_b: torch.Tensor,
) -> torch.Tensor:
    """Opaque Blackwell SM100+ CuTe-DSL static-FP8 down_proj GEMM custom op."""
    if not _CUTE_DSL_AVAILABLE:
        raise RuntimeError("CuTe-DSL (nvidia-cutlass-dsl) is not available")
    if (
        not x.is_cuda
        or not weight.is_cuda
        or weight.device != x.device
        or x.dtype != torch.float8_e4m3fn
        or weight.dtype != torch.float8_e4m3fn
    ):
        raise ValueError(
            "minimax_h3_kf_fp8_down_proj requires CUDA float8_e4m3fn x and weight on the same device"
        )
    if x.ndim != 2 or weight.shape != (N, K) or x.shape[1] != K:
        raise ValueError(
            f"Expected x [M, {K}] and weight [{N}, {K}], got x={tuple(x.shape)} weight={tuple(weight.shape)}"
        )
    if scale_a.numel() != 1 or scale_b.numel() != 1:
        raise ValueError(
            f"Expected 1-element scales, got scale_a={tuple(scale_a.shape)} scale_b={tuple(scale_b.shape)}"
        )
    rows = x.shape[0]
    if rows == 0:
        return torch.empty((0, N), dtype=torch.bfloat16, device=x.device)
    x_c = _ensure_aligned_contiguous(x)
    w_c = _ensure_aligned_contiguous(weight)
    out = torch.empty((rows, N), dtype=torch.bfloat16, device=x_c.device)
    run(x_c, w_c, scale_a, scale_b, out)
    return out


@minimax_h3_kf_fp8_down_proj.register_fake
def _(
    x: torch.Tensor,
    weight: torch.Tensor,
    scale_a: torch.Tensor,
    scale_b: torch.Tensor,
) -> torch.Tensor:
    return torch.empty((x.shape[0], weight.shape[0]), dtype=torch.bfloat16, device=x.device)
