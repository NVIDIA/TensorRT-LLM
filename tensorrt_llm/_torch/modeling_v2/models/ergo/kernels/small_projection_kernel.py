# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Small BF16 projections for SM103 verification steps."""

from __future__ import annotations

import cuda.bindings.driver as cuda
import cutlass
import cutlass.cute as cute
from cutlass import BFloat16, Int32, Int64, Uint32, Uint64, const_expr
from cutlass.experimental.cuda import (
    TensorMap,
    TensorMapFloatOOBFill,
    TensorMapSwizzle,
    create_tensor_map_tiled,
)

from . import paged_attention_ptx as ptx
from .small_projection_ptx import (
    mma_ss_f16,
    relu2_bf16x2,
    st_g_bf16,
    tma_load_2d,
    tmem_dealloc_at,
    wait_for_splits,
)

ROWS = 9
INPUT_WIDTH = 512
OUTPUT_WIDTH = 8192
TILE_M = 128
TILE_K = 64
WEIGHT_BYTES = TILE_M * TILE_K * 2
SHARED = 1024
EXPERTS = 256
SPLITS = 11
JOINT_TILES = (SHARED + EXPERTS) // TILE_M
# A TP8 rank's QKV rows: eight query heads, one key head and one value head.
QKV_WIDTH = 1280
# Shared memory for the stage ring; leaves room for barriers and alignment.
RING_BYTES = 224 * 1024


class ErgoSmallProjectionKernel:
    """Compute 128 output channels per CTA. Tokens form the N dimension.

    Output projections use a single CTA per tile. The shared up and router projections
    share a grid with eleven K partitions per tile. The final four warps
    reduce those partitions in a fixed order. The shared rows leave as `relu(x)^2` of their
    BF16 rounding, squared in FP32; the router logits stay FP32.
    With `qkv`, the same partitioned grid projects onto the 1280 QKV rows in BF16.
    Without `cooperative`, the partitioned grid's CTAs become resident one by one, so those that fit
    beside the previous grid's tail stage their weights early.
    """

    def __init__(
        self,
        enable_pdl: bool,
        rows: int = ROWS,
        input_width: int = INPUT_WIDTH,
        qkv: bool = False,
        ring_bytes: int = RING_BYTES,
        cooperative: bool = True,
    ) -> None:
        self.enable_pdl = enable_pdl
        self.rows = rows
        self.k = input_width
        self.joint = self.k == OUTPUT_WIDTH
        assert not qkv or self.joint
        # Partitions wait only for their tile's other partitions. A dependent grid launches only
        # once every CTA has issued its loads, so all CTAs become resident without gang scheduling.
        self.cooperative = cooperative
        # Output channels written in BF16; the router channels after them are FP32 logits.
        self.bf16_width = QKV_WIDTH if qkv else SHARED
        self.qkv = qkv
        self.split = SPLITS if self.joint else 1
        self.tiles = JOINT_TILES if self.joint else OUTPUT_WIDTH // TILE_M
        self.tile_n = (rows + 15) // 16 * 16
        self.tmem_columns = max(32, 1 << (self.tile_n - 1).bit_length())
        self.input_bytes = self.tile_n * TILE_K * 2
        self.stage_bytes = WEIGHT_BYTES + self.input_bytes
        # The first load wave fits the shortest K partition. Reserve room for alignment and barriers.
        self.stages = min(self.k // TILE_K // self.split, ring_bytes // self.stage_bytes)
        self.barriers = 2 * self.stages + 1
        self.smem_bytes = self.stages * self.stage_bytes + 1024 + 128 + 8 * (self.barriers + 1)

    def _tensor_map(self, ptr: Int64, rows: int, tile: int):
        return create_tensor_map_tiled(
            ptr,
            BFloat16,
            [self.k, rows],
            [2 * self.k // 16],
            [TILE_K, tile],
            swizzle=TensorMapSwizzle.s128b,
            oob_fill=TensorMapFloatOOBFill.none,
        )

    @cute.jit
    def __call__(
        self,
        x: Int64,
        weight: Int64,
        router: Int64,
        out: Int64,
        logits: Int64,
        workspace: Int64,
        counters: Int64,
        stream: cuda.CUstream,
    ) -> None:
        x_map = self._tensor_map(x, self.rows, self.tile_n)
        if const_expr(self.qkv):
            weight_map = self._tensor_map(weight, QKV_WIDTH, TILE_M)
            router_map = weight_map
        elif const_expr(self.joint):
            weight_map = self._tensor_map(weight, SHARED, TILE_M)
            router_map = self._tensor_map(router, EXPERTS, TILE_M)
        else:
            weight_map = self._tensor_map(weight, OUTPUT_WIDTH, TILE_M)
            router_map = weight_map
        self.kernel(x_map, weight_map, router_map, out, logits, workspace, counters).launch(
            grid=(self.tiles * self.split, 1, 1),
            block=(192, 1, 1),
            smem=self.smem_bytes,
            stream=stream,
            use_pdl=self.enable_pdl,
            cooperative=self.joint and self.cooperative,
            min_blocks_per_mp=1,
        )

    @cute.kernel
    def kernel(
        self,
        x_map: cutlass.GridConstant[TensorMap],
        weight_map: cutlass.GridConstant[TensorMap],
        router_map: cutlass.GridConstant[TensorMap],
        out: Int64,
        logits: Int64,
        workspace: Int64,
        counters: Int64,
    ) -> None:
        bid, _, _ = cute.arch.block_idx()
        self._project(x_map, weight_map, router_map, out, logits, workspace, counters, Int32(bid))

    @cute.jit
    def _project(
        self,
        x_map,
        weight_map,
        router_map,
        out: Int64,
        logits: Int64,
        workspace: Int64,
        counters: Int64,
        bid: Int32,
    ) -> None:
        tid, _, _ = cute.arch.thread_idx()
        warp = cute.arch.make_warp_uniform(cute.arch.warp_idx())
        lane = cute.arch.lane_idx()
        tile = Int32(bid) // Int32(self.split)
        split = Int32(bid) - tile * Int32(self.split)
        first_channel = tile * Int32(TILE_M)
        begin = split * Int32(self.k // TILE_K) // Int32(self.split)
        steps = (split + Int32(1)) * Int32(self.k // TILE_K) // Int32(self.split) - begin
        alloc = cutlass.memory.SmemAllocator()
        weights = alloc.allocate_tensor(
            BFloat16, cute.make_layout((TILE_M * TILE_K, self.stages)), byte_alignment=1024
        )
        inputs = alloc.allocate_tensor(
            BFloat16, cute.make_layout((self.tile_n * TILE_K, self.stages)), byte_alignment=1024
        )
        tmem = alloc.allocate_tensor(Int32, cute.make_layout(1), byte_alignment=8)
        full = alloc.allocate_array(Int64, self.barriers, byte_alignment=8)
        empty = full + self.stages
        complete = full + 2 * self.stages

        if warp == Int32(0):
            with cute.arch.elect_one():
                for stage in cutlass.range_constexpr(self.stages):
                    cute.arch.mbarrier_init(full + stage, 1)
                    cute.arch.mbarrier_init(empty + stage, 1)
                cute.arch.mbarrier_init(complete, 1)
                cute.arch.mbarrier_init_fence()
        if warp == Int32(1):
            ptx.tmem_alloc(tmem.iterator, self.tmem_columns)
            cute.arch.relinquish_tmem_alloc_permit()
        ptx.fence_before_thread_sync()
        cute.arch.barrier()
        ptx.fence_after_thread_sync()
        tbase = tmem[0]
        wb = Int32(weights.iterator.toint())
        xb = Int32(inputs.iterator.toint())

        if warp == Int32(0):
            tw = weight_map.get_ptr().toint()
            weight_row = first_channel
            if const_expr(self.joint and not self.qkv):
                is_router = first_channel >= Int32(SHARED)
                tw = cutlass.select_(is_router, router_map.get_ptr().toint(), tw)
                weight_row = cutlass.select_(
                    is_router, first_channel - Int32(SHARED), first_channel
                )
            tx = x_map.get_ptr().toint()
            with cute.arch.elect_one():
                ptx.tma_prefetch_desc(tw)
                ptx.tma_prefetch_desc(tx)
            # Weights are independent of the previous grid. Load the first wave early.
            for stage in cutlass.range_constexpr(self.stages):
                with cute.arch.elect_one():
                    cute.arch.mbarrier_arrive_and_expect_tx(full + stage, self.stage_bytes)
                    ptx.tma_load_2d_hint(
                        wb + Int32(stage * WEIGHT_BYTES),
                        tw,
                        (begin + Int32(stage)) * Int32(TILE_K),
                        weight_row,
                        (full + stage).toint(),
                    )
            if const_expr(self.enable_pdl):
                cute.arch.griddepcontrol_wait()
            for stage in cutlass.range_constexpr(self.stages):
                with cute.arch.elect_one():
                    tma_load_2d(
                        xb + Int32(stage * self.input_bytes),
                        tx,
                        (begin + Int32(stage)) * Int32(TILE_K),
                        Int32(0),
                        (full + stage).toint(),
                    )
            if const_expr(self.k // TILE_K > self.stages):
                for j in range(self.stages, steps):
                    stage = j % Int32(self.stages)
                    cute.arch.mbarrier_wait(
                        empty + stage, ((j // Int32(self.stages)) - Int32(1)) & Int32(1)
                    )
                    k = (begin + j) * Int32(TILE_K)
                    with cute.arch.elect_one():
                        cute.arch.mbarrier_arrive_and_expect_tx(full + stage, self.stage_bytes)
                        ptx.tma_load_2d_hint(
                            wb + stage * Int32(WEIGHT_BYTES),
                            tw,
                            k,
                            weight_row,
                            (full + stage).toint(),
                        )
                        tma_load_2d(
                            xb + stage * Int32(self.input_bytes),
                            tx,
                            k,
                            Int32(0),
                            (full + stage).toint(),
                        )
            if const_expr(self.enable_pdl):
                cute.arch.griddepcontrol_launch_dependents()
            # Keep the barriers live until all asynchronous MMA arrivals complete.
            for j in range(steps - Int32(self.stages), steps):
                cute.arch.mbarrier_wait(
                    empty + j % Int32(self.stages), (j // Int32(self.stages)) & Int32(1)
                )

        if warp == Int32(1):
            if const_expr(self.enable_pdl):
                cute.arch.griddepcontrol_wait()
            instruction = ptx.make_bf16_idesc(TILE_M, self.tile_n)
            for j in range(steps):
                stage = j % Int32(self.stages)
                cute.arch.mbarrier_wait(full + stage, (j // Int32(self.stages)) & Int32(1))
                ptx.fence_after_thread_sync()
                wd = ptx.make_sdesc_128b_swizzle(0) | Uint64(
                    ((wb + stage * Int32(WEIGHT_BYTES)) >> 4) & 0x3FFF
                )
                xd = ptx.make_sdesc_128b_swizzle(0) | Uint64(
                    ((xb + stage * Int32(self.input_bytes)) >> 4) & 0x3FFF
                )
                first = cutlass.select_(j > Int32(0), Int32(1), Int32(0))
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
            channel = lane_base + lane
            for start in cutlass.range_constexpr(0, self.tile_n, 16):
                values = ptx.tmem_ld(lane_base, tbase + Int32(start), "32x32b", 16)
                ptx.wait_ld()
                for i in cutlass.range_constexpr(16):
                    if const_expr(start + i < self.rows):
                        if const_expr(self.joint):
                            offset = (Int32(bid) * Int32(self.rows) + Int32(start + i)) * Int32(
                                TILE_M
                            ) + channel
                            ptx.st_g_f32(workspace + Int64(4) * Int64(offset), values[i])
                        else:
                            offset = Int32((start + i) * OUTPUT_WIDTH) + first_channel + channel
                            st_g_bf16(out + Int64(2) * Int64(offset), values[i])
            if const_expr(self.joint):
                self._reduce(tile, split, tid, workspace, counters, out, logits)

        ptx.fence_before_thread_sync()
        cute.arch.barrier()
        if warp == Int32(1):
            ptx.fence_after_thread_sync()
            tmem_dealloc_at(tbase, self.tmem_columns)

    @cute.jit
    def _reduce(
        self,
        tile: Int32,
        split: Int32,
        tid: Int32,
        workspace: Int64,
        counters: Int64,
        out: Int64,
        logits: Int64,
    ) -> None:
        # Each tile has two counters. Every partition publishes its partial before reading the other ten.
        arrived = counters + Int64(4) * Int64(tile)
        done = arrived + Int64(4 * JOINT_TILES)
        ptx.bar_sync(1, 128)
        if tid == Int32(64):
            ptx.fence_acq_rel_gpu()
            ptx.red_release_add_u32(arrived, Uint32(1))
            wait_for_splits(arrived, Uint32(SPLITS))
        ptx.bar_sync(1, 128)

        # Partition the tile into disjoint slices of 16-byte vectors.
        vectors = self.rows * (TILE_M // 4)
        first = split * Int32(vectors) // Int32(SPLITS)
        end = (split + Int32(1)) * Int32(vectors) // Int32(SPLITS)
        base = workspace + Int64(tile) * Int64(SPLITS * vectors * 16)
        for r in cutlass.range_constexpr((vectors + 128 * SPLITS - 1) // (128 * SPLITS)):
            v = first + tid - Int32(64) + Int32(r * 128)
            valid = cutlass.select_(v < end, Int32(1), Int32(0))
            addr = base + Int64(16) * Int64(v)
            acc = ptx.ld_g_v4f32_cg_p(addr, valid)
            for s in cutlass.range_constexpr(1, SPLITS):
                val = ptx.ld_g_v4f32_cg_p(addr + Int64(s * vectors * 16), valid)
                acc = (acc[0] + val[0], acc[1] + val[1], acc[2] + val[2], acc[3] + val[3])
            if v < end:
                row = v // Int32(TILE_M // 4)
                col = tile * Int32(TILE_M) + (v % Int32(TILE_M // 4)) * Int32(4)
                if tile < Int32(self.bf16_width // TILE_M):
                    dst = out + Int64(2) * Int64(row * Int32(self.bf16_width) + col)
                    if const_expr(self.qkv):
                        ptx.st_g_v2b32(
                            dst, ptx.pack_bf16x2(acc[0], acc[1]), ptx.pack_bf16x2(acc[2], acc[3])
                        )
                    else:
                        ptx.st_g_v2b32(
                            dst, relu2_bf16x2(acc[0], acc[1]), relu2_bf16x2(acc[2], acc[3])
                        )
                else:
                    dst = logits + Int64(4) * Int64(row * Int32(EXPERTS) + col - Int32(SHARED))
                    ptx.st_g_v4f32(dst, acc[0], acc[1], acc[2], acc[3])

        # The last reader clears both counters before the next launch can reuse this storage.
        ptx.bar_sync(1, 128)
        if tid == Int32(64):
            if ptx.atom_acq_rel_add_u32(done, Uint32(1)) == Uint32(SPLITS - 1):
                ptx.st_g_u32(arrived, Uint32(0))
                ptx.st_g_u32(done, Uint32(0))


ErgoSmallProjectionKernel.kernel.set_name_prefix(
    ErgoSmallProjectionKernel.__name__, remove_cutlass_symbol=True, keep_mangled_name=False
)
