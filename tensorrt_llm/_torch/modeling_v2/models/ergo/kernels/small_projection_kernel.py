# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""BF16 output projection for one TP16 verification block on SM103."""

from __future__ import annotations

import cuda.bindings.driver as cuda
import cutlass
import cutlass.cute as cute
from cutlass import BFloat16, Int32, Int64, Uint64, const_expr
from cutlass.experimental.cuda import (
    TensorMap,
    TensorMapFloatOOBFill,
    TensorMapSwizzle,
    create_tensor_map_tiled,
)

from . import paged_attention_ptx as ptx
from .small_projection_ptx import mma_ss_f16, st_g_bf16, tma_load_2d, tmem_dealloc_at

ROWS = 9
INPUT_WIDTH = 512
OUTPUT_WIDTH = 8192
TILE_M = 128
TILE_N = 16
TILE_K = 64
STAGES = INPUT_WIDTH // TILE_K
WEIGHT_BYTES = TILE_M * TILE_K * 2
INPUT_BYTES = TILE_N * TILE_K * 2
STAGE_BYTES = WEIGHT_BYTES + INPUT_BYTES
TMEM_COLUMNS = 32
BARRIERS = 2 * STAGES + 1
# Reserve space for 1 KiB alignment, the tensor memory address and the barrier array.
SMEM_BYTES = STAGES * STAGE_BYTES + 1024 + 128 + 8 * (BARRIERS + 1)


class ErgoSmallProjectionKernel:
    """Project nine tokens onto 128 output channels per CTA.

    The MMA uses weight rows as M and tokens as N. Each CTA reads its weight tile once.
    All eight K tiles fit in shared memory. One warp issues TMA loads and one issues MMA.
    Four warps round the FP32 accumulators to BF16.
    """

    def __init__(self, enable_pdl: bool) -> None:
        self.enable_pdl = enable_pdl

    @cute.jit
    def __call__(self, x: Int64, weight: Int64, out: Int64, stream: cuda.CUstream) -> None:
        # TMA fills the seven unused token columns with zeros.
        x_map = create_tensor_map_tiled(
            x,
            BFloat16,
            [INPUT_WIDTH, ROWS],
            [2 * INPUT_WIDTH // 16],
            [TILE_K, TILE_N],
            swizzle=TensorMapSwizzle.s128b,
            oob_fill=TensorMapFloatOOBFill.none,
        )
        weight_map = create_tensor_map_tiled(
            weight,
            BFloat16,
            [INPUT_WIDTH, OUTPUT_WIDTH],
            [2 * INPUT_WIDTH // 16],
            [TILE_K, TILE_M],
            swizzle=TensorMapSwizzle.s128b,
            oob_fill=TensorMapFloatOOBFill.none,
        )
        self.kernel(x_map, weight_map, out).launch(
            grid=(OUTPUT_WIDTH // TILE_M, 1, 1),
            block=(192, 1, 1),
            smem=SMEM_BYTES,
            stream=stream,
            use_pdl=self.enable_pdl,
            min_blocks_per_mp=1,
        )

    @cute.kernel
    def kernel(
        self,
        x_map: cutlass.GridConstant[TensorMap],
        weight_map: cutlass.GridConstant[TensorMap],
        out: Int64,
    ) -> None:
        bid, _, _ = cute.arch.block_idx()
        warp = cute.arch.make_warp_uniform(cute.arch.warp_idx())
        lane = cute.arch.lane_idx()
        first_channel = Int32(bid) * Int32(TILE_M)
        alloc = cutlass.memory.SmemAllocator()
        weights = alloc.allocate_tensor(
            BFloat16, cute.make_layout((TILE_M * TILE_K, STAGES)), byte_alignment=1024
        )
        inputs = alloc.allocate_tensor(
            BFloat16, cute.make_layout((TILE_N * TILE_K, STAGES)), byte_alignment=1024
        )
        tmem = alloc.allocate_tensor(Int32, cute.make_layout(1), byte_alignment=8)
        full = alloc.allocate_array(Int64, BARRIERS, byte_alignment=8)
        empty = full + STAGES
        complete = full + 2 * STAGES

        if warp == Int32(0):
            with cute.arch.elect_one():
                for stage in cutlass.range_constexpr(STAGES):
                    cute.arch.mbarrier_init(full + stage, 1)
                    cute.arch.mbarrier_init(empty + stage, 1)
                cute.arch.mbarrier_init(complete, 1)
                cute.arch.mbarrier_init_fence()
        if warp == Int32(1):
            ptx.tmem_alloc(tmem.iterator, TMEM_COLUMNS)
            cute.arch.relinquish_tmem_alloc_permit()
        ptx.fence_before_thread_sync()
        cute.arch.barrier()
        ptx.fence_after_thread_sync()
        tbase = tmem[0]
        wb = Int32(weights.iterator.toint())
        xb = Int32(inputs.iterator.toint())

        if warp == Int32(0):
            tw = weight_map.get_ptr().toint()
            tx = x_map.get_ptr().toint()
            with cute.arch.elect_one():
                ptx.tma_prefetch_desc(tw)
                ptx.tma_prefetch_desc(tx)
            # Weights are independent of the previous grid. Issue all weight loads before the wait.
            for stage in cutlass.range_constexpr(STAGES):
                with cute.arch.elect_one():
                    cute.arch.mbarrier_arrive_and_expect_tx(full + stage, STAGE_BYTES)
                    ptx.tma_load_2d_hint(
                        wb + Int32(stage * WEIGHT_BYTES),
                        tw,
                        Int32(stage * TILE_K),
                        first_channel,
                        (full + stage).toint(),
                    )
            if const_expr(self.enable_pdl):
                cute.arch.griddepcontrol_wait()
            for stage in cutlass.range_constexpr(STAGES):
                with cute.arch.elect_one():
                    tma_load_2d(
                        xb + Int32(stage * INPUT_BYTES),
                        tx,
                        Int32(stage * TILE_K),
                        Int32(0),
                        (full + stage).toint(),
                    )
            if const_expr(self.enable_pdl):
                cute.arch.griddepcontrol_launch_dependents()
            # Keep the barriers live until all asynchronous MMA arrivals complete.
            for stage in range(Int32(STAGES)):
                cute.arch.mbarrier_wait(empty + stage, 0)

        if warp == Int32(1):
            instruction = ptx.make_bf16_idesc(TILE_M, TILE_N)
            for stage in range(Int32(STAGES)):
                cute.arch.mbarrier_wait(full + stage, 0)
                ptx.fence_after_thread_sync()
                wd = ptx.make_sdesc_128b_swizzle(0) | Uint64(
                    ((wb + stage * Int32(WEIGHT_BYTES)) >> 4) & 0x3FFF
                )
                xd = ptx.make_sdesc_128b_swizzle(0) | Uint64(
                    ((xb + stage * Int32(INPUT_BYTES)) >> 4) & 0x3FFF
                )
                first = cutlass.select_(stage > Int32(0), Int32(1), Int32(0))
                for part in cutlass.range_constexpr(4):
                    if const_expr(part == 0):
                        accumulate = first
                    else:
                        accumulate = Int32(1)
                    mma_ss_f16(
                        tbase, wd + Uint64(2 * part), xd + Uint64(2 * part), instruction, accumulate
                    )
                ptx.commit(empty + stage)
            ptx.commit(complete)

        if warp >= Int32(2):
            # Each writer waits before it reuses output storage from the previous grid.
            if const_expr(self.enable_pdl):
                cute.arch.griddepcontrol_wait()
            cute.arch.mbarrier_wait(complete, 0)
            ptx.fence_after_thread_sync()
            lane_base = (warp % Int32(4)) * Int32(32)
            channel = Int64(first_channel + lane_base + lane)
            values = ptx.tmem_ld(lane_base, tbase, "32x32b", TILE_N)
            ptx.wait_ld()
            for token in cutlass.range_constexpr(ROWS):
                offset = Int64(2) * (Int64(token * OUTPUT_WIDTH) + channel)
                st_g_bf16(out + offset, values[token])

        ptx.fence_before_thread_sync()
        cute.arch.barrier()
        if warp == Int32(1):
            ptx.fence_after_thread_sync()
            tmem_dealloc_at(tbase, TMEM_COLUMNS)


ErgoSmallProjectionKernel.kernel.set_name_prefix(
    ErgoSmallProjectionKernel.__name__, remove_cutlass_symbol=True, keep_mangled_name=False
)
