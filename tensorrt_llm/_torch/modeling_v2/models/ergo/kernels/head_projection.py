# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""BF16 LM-head projections to FP32 logits on SM103: `out[rows, n] = x[rows, k] @ weight[n, k]^T`, rows <= 512.

Persistent CTA pairs (one CTA per SM) take units of 256 vocabulary rows. In a unit each CTA holds 128 of them as
one half of a 2-CTA MMA's M, and the unit's tokens are the MMA's N (one or two instructions of at most 256, each
CTA loading half of each), accumulated over the whole K in ascending order, so every value equals cuBLAS's FP32
product bit for bit. Units left over after the last full round are split into token halves.
"""

from __future__ import annotations

import cuda.bindings.driver as cuda
import cutlass
import cutlass.cute as cute
import torch
from cutlass import BFloat16, Float32, Int32, Int64, Uint64, const_expr
from cutlass.cutlass_dsl import dsl_user_op
from cutlass.experimental.cuda import (
    TensorMap,
    TensorMapFloatOOBFill,
    TensorMapSwizzle,
    create_tensor_map_tiled,
)

from . import paged_attention_ptx as ptx
from .band_projection import (
    PAIR_TILE_M,
    SMEM_LIMIT,
    THREADS,
    TILE_K,
    TILE_M,
    _chunks,
    _cluster_sync,
    _commit_pair,
    _mma_pair,
    _tma_load_2d_pair,
    _tma_load_2d_pair_hint,
    _tmem_alloc_pair,
    _tmem_dealloc_pair,
    _tmem_relinquish_pair,
)
from .paged_attention_ptx import _asm, _ir
from .qkv_projection import cluster_ctarank, mapa

MAX_ROWS = 512
TMEM_COLUMNS = 512
RING_BUDGET = 224 * 1024


def _round16(v: int) -> int:
    return (v + 15) // 16 * 16


def token_tiles(rows: int) -> list[int]:
    """MMA N of each instruction of a whole unit: multiples of 16, at most 256 each."""
    total = _round16(rows)
    if total <= 256:
        return [total]
    first = _round16((rows + 1) // 2)
    return [first, _round16(rows - first)]


def schedule(units: int, pairs: int) -> tuple[int, int, bool]:
    """(whole units every pair takes, pairs that take one more unit, whether those are token halves)."""
    base, extra = divmod(units, pairs)
    split = 0 < 2 * extra <= pairs
    return base, 2 * extra if split else extra, split


@dsl_user_op
def st_g_f32_p(addr: Int64, v: Float32, pred: Int32, *, loc=None, ip=None) -> None:
    """Store one FP32 value where `pred` is set."""
    _asm(
        None,
        _ir((Int64(addr), Float32(v), Int32(pred)), loc, ip),
        "{\n\t.reg .pred p;\n\tsetp.ne.s32 p, $2, 0;\n\t@p st.global.f32 [$0], $1;\n\t}",
        "l,f,r",
        loc=loc,
        ip=ip,
    )


@dsl_user_op
def _arrive_leader(bar: Int32, *, loc=None, ip=None) -> None:
    """Arrive once on the even CTA's mbarrier at this CTA's shared address `bar`."""
    _asm(
        None,
        _ir((Int32(bar),), loc, ip),
        "{\n\t.reg .b32 r;\n\tmapa.shared::cluster.u32 r, $0, 0;\n\t"
        "mbarrier.arrive.release.cluster.shared::cluster.b64 _, [r];\n\t}",
        "r,~{memory}",
        loc=loc,
        ip=ip,
    )


class ErgoPairHeadKernel:
    """Clusters of two CTAs, one per SM: per CTA a TMA warp, an MMA warp (issuing in the even CTA) and four
    epilogue warps storing FP32 straight from TMEM. Both CTAs' loads of a stage complete on the even CTA's
    barrier; its commits arrive on both; both CTAs' epilogues release the accumulator on the even CTA."""

    def __init__(
        self,
        rows: int,
        k: int,
        n: int,
        ctas: int,
        enable_pdl: bool,
        ring_budget: int = RING_BUDGET,
    ) -> None:
        assert 0 < rows <= MAX_ROWS and k % TILE_K == 0 and n % PAIR_TILE_M == 0
        assert ctas % 2 == 0
        self.rows, self.k, self.n, self.ctas = rows, k, n, ctas
        self.enable_pdl = enable_pdl
        self.ksteps = k // TILE_K
        self.tiles = token_tiles(rows)
        self.half_rows = (rows + 1) // 2
        self.half_tile = _round16(self.half_rows)
        self.columns = max(sum(self.tiles), self.half_tile)
        # Every token load is one box of this many rows; the MMA reads the first N / 2 of them.
        self.box = max([t // 2 for t in self.tiles] + [self.half_tile // 2])
        self.pairs = ctas // 2
        self.base, self.extra, self.split = schedule(n // PAIR_TILE_M, self.pairs)
        assert self.base >= 1, "every pair takes at least one whole unit"
        self.weight_bytes = TILE_M * TILE_K * 2
        self.tile_bytes = self.box * TILE_K * 2
        self.input_bytes = len(self.tiles) * self.tile_bytes
        self.stages = min(self.ksteps, ring_budget // (self.weight_bytes + self.input_bytes))
        self.barriers = 2 * self.stages + 2
        self.smem_bytes = (
            self.stages * (self.weight_bytes + self.input_bytes)
            + 1024
            + 128
            + 8 * (self.barriers + 1)
        )
        assert self.stages >= 2 and self.smem_bytes <= SMEM_LIMIT

    @cute.jit
    def __call__(self, x: Int64, weight: Int64, out: Int64, stream: cuda.CUstream) -> None:
        x_map = create_tensor_map_tiled(
            x,
            BFloat16,
            [self.k, self.rows],
            [2 * self.k // 16],
            [TILE_K, self.box],
            swizzle=TensorMapSwizzle.s128b,
            oob_fill=TensorMapFloatOOBFill.none,
        )
        w_map = create_tensor_map_tiled(
            weight,
            BFloat16,
            [self.k, self.n],
            [2 * self.k // 16],
            [TILE_K, TILE_M],
            swizzle=TensorMapSwizzle.s128b,
            oob_fill=TensorMapFloatOOBFill.none,
        )
        self.kernel(x_map, w_map, out).launch(
            grid=(self.ctas, 1, 1),
            block=(THREADS, 1, 1),
            cluster=(2, 1, 1),
            smem=self.smem_bytes,
            stream=stream,
            use_pdl=self.enable_pdl,
            min_blocks_per_mp=1,
        )

    def _unit(self, pair: Int32, u: Int32):
        """(vocabulary tile, whole unit, first token, end token) of the pair's unit `u`."""
        is_extra = u >= Int32(self.base)
        if const_expr(self.split):
            tile = cutlass.select_(
                is_extra,
                Int32(self.base * self.pairs) + pair // Int32(2),
                pair + u * Int32(self.pairs),
            )
            second = cutlass.select_(is_extra, pair % Int32(2), Int32(0))
            whole = cutlass.select_(is_extra, Int32(0), Int32(1))
            first = second * Int32(self.half_rows)
            end = cutlass.select_(
                whole != Int32(0),
                Int32(self.rows),
                cutlass.select_(second != Int32(0), Int32(self.rows), Int32(self.half_rows)),
            )
        else:
            tile = pair + u * Int32(self.pairs)
            whole = Int32(1)
            first = Int32(0)
            end = Int32(self.rows)
        return tile, whole, first, end

    def _units(self, pair: Int32) -> Int32:
        return Int32(self.base) + cutlass.select_(pair < Int32(self.extra), Int32(1), Int32(0))

    def _stage_bytes(self, whole: Int32) -> Int32:
        """Bytes both CTAs load into one stage of a unit."""
        if const_expr(len(self.tiles) == 2):
            return Int32(2 * (self.weight_bytes + self.tile_bytes)) + whole * Int32(
                2 * self.tile_bytes
            )
        return Int32(2 * (self.weight_bytes + self.tile_bytes))

    @cute.kernel
    def kernel(
        self,
        x_map: cutlass.GridConstant[TensorMap],
        w_map: cutlass.GridConstant[TensorMap],
        out: Int64,
    ) -> None:
        warp = cute.arch.make_warp_uniform(cute.arch.warp_idx())
        lane = cute.arch.lane_idx()
        bid, _, _ = cute.arch.block_idx()
        pair = Int32(bid) // Int32(2)
        rank = cluster_ctarank()
        stages = self.stages
        units = self._units(pair)
        steps = units * Int32(self.ksteps)
        alloc = cutlass.memory.SmemAllocator()
        weights = alloc.allocate_tensor(
            BFloat16, cute.make_layout((self.weight_bytes // 2, stages)), byte_alignment=1024
        )
        inputs = alloc.allocate_tensor(
            BFloat16, cute.make_layout((self.input_bytes // 2, stages)), byte_alignment=1024
        )
        tmem = alloc.allocate_tensor(Int32, cute.make_layout(1), byte_alignment=8)
        # Stage loaded, in the even CTA only: both CTAs' weight and token tiles.
        full = alloc.allocate_array(Int64, self.barriers, byte_alignment=8)
        # Stage consumed by the pair's MMAs, in both CTAs.
        empty = full + stages
        # Unit accumulated, in both CTAs.
        done = empty + stages
        # Unit read out of TMEM by both CTAs' epilogue warps, in the even CTA only.
        drained = done + 1

        if warp == Int32(0):
            with cute.arch.elect_one():
                for stage in cutlass.range_constexpr(stages):
                    cute.arch.mbarrier_init(full + stage, 1)
                    cute.arch.mbarrier_init(empty + stage, 1)
                cute.arch.mbarrier_init(done, 1)
                cute.arch.mbarrier_init(drained, 8)
                cute.arch.mbarrier_init_fence()
        if warp == Int32(1):
            _tmem_alloc_pair(tmem.iterator, TMEM_COLUMNS)
            _tmem_relinquish_pair()
        ptx.fence_before_thread_sync()
        cute.arch.barrier()
        # Both CTAs' barriers exist before the other CTA's loads, commits or arrivals can reach them.
        _cluster_sync()
        ptx.fence_after_thread_sync()
        tbase = tmem[0]
        wb = Int32(weights.iterator.toint())
        xb = Int32(inputs.iterator.toint())
        leader_full = mapa(Int32(full.toint()), Int32(0))
        two = const_expr(len(self.tiles) == 2)
        tile1 = const_expr(self.tiles[-1])

        if warp == Int32(0):
            tw = w_map.get_ptr().toint()
            tx = x_map.get_ptr().toint()
            with cute.arch.elect_one():
                ptx.tma_prefetch_desc(tw)
                ptx.tma_prefetch_desc(tx)
            # The first stages' weights are independent of the previous grid: load them before waiting for it.
            vt0, whole0, _, _ = self._unit(pair, Int32(0))
            row_w0 = vt0 * Int32(PAIR_TILE_M) + rank * Int32(TILE_M)
            for stage in cutlass.range_constexpr(stages):
                with cute.arch.elect_one():
                    if rank == Int32(0):
                        cute.arch.mbarrier_arrive_and_expect_tx(
                            full + stage, self._stage_bytes(whole0)
                        )
                    _tma_load_2d_pair_hint(
                        wb + Int32(stage * self.weight_bytes),
                        tw,
                        Int32(stage * TILE_K),
                        row_w0,
                        leader_full + Int32(8 * stage),
                    )
            if const_expr(self.enable_pdl):
                cute.arch.griddepcontrol_wait()
            _, _, first0, _ = self._unit(pair, Int32(0))
            n0 = cutlass.select_(whole0 != Int32(0), Int32(self.tiles[0]), Int32(self.half_tile))
            for stage in cutlass.range_constexpr(stages):
                with cute.arch.elect_one():
                    _tma_load_2d_pair(
                        xb + Int32(stage * self.input_bytes),
                        tx,
                        Int32(stage * TILE_K),
                        first0 + rank * (n0 // Int32(2)),
                        leader_full + Int32(8 * stage),
                    )
                    if const_expr(two):
                        if whole0 != Int32(0):
                            _tma_load_2d_pair(
                                xb + Int32(stage * self.input_bytes + self.tile_bytes),
                                tx,
                                Int32(stage * TILE_K),
                                Int32(self.tiles[0]) + rank * Int32(tile1 // 2),
                                leader_full + Int32(8 * stage),
                            )
            # Every phase is awaited, the last ones too: no commit of the pair arrives after this CTA exits.
            for g in range(steps):
                slot = g % Int32(stages)
                cute.arch.mbarrier_wait(empty + slot, (g // Int32(stages)) & Int32(1))
                q = g + Int32(stages)
                if q < steps:
                    vt, whole, first, _ = self._unit(pair, q // Int32(self.ksteps))
                    kk = (q % Int32(self.ksteps)) * Int32(TILE_K)
                    n_first = cutlass.select_(
                        whole != Int32(0), Int32(self.tiles[0]), Int32(self.half_tile)
                    )
                    with cute.arch.elect_one():
                        if rank == Int32(0):
                            cute.arch.mbarrier_arrive_and_expect_tx(
                                full + slot, self._stage_bytes(whole)
                            )
                        _tma_load_2d_pair_hint(
                            wb + slot * Int32(self.weight_bytes),
                            tw,
                            kk,
                            vt * Int32(PAIR_TILE_M) + rank * Int32(TILE_M),
                            leader_full + Int32(8) * slot,
                        )
                        _tma_load_2d_pair(
                            xb + slot * Int32(self.input_bytes),
                            tx,
                            kk,
                            first + rank * (n_first // Int32(2)),
                            leader_full + Int32(8) * slot,
                        )
                        if const_expr(two):
                            if whole != Int32(0):
                                _tma_load_2d_pair(
                                    xb + slot * Int32(self.input_bytes) + Int32(self.tile_bytes),
                                    tx,
                                    kk,
                                    Int32(self.tiles[0]) + rank * Int32(tile1 // 2),
                                    leader_full + Int32(8) * slot,
                                )
                if q == steps:
                    # The last load is issued.
                    if const_expr(self.enable_pdl):
                        cute.arch.griddepcontrol_launch_dependents()

        if warp == Int32(1):
            if rank == Int32(0):
                whole_desc = ptx.make_bf16_idesc(PAIR_TILE_M, self.tiles[0])
                half_desc = ptx.make_bf16_idesc(PAIR_TILE_M, self.half_tile)
                second_desc = ptx.make_bf16_idesc(PAIR_TILE_M, tile1)
                for u in range(units):
                    _, whole, _, _ = self._unit(pair, u)
                    instruction = cutlass.select_(whole != Int32(0), whole_desc, half_desc)
                    if u > Int32(0):
                        # Both CTAs read the previous unit out of TMEM before it is overwritten.
                        cute.arch.mbarrier_wait(drained, (u - Int32(1)) & Int32(1))
                        ptx.fence_after_thread_sync()
                    for j in range(self.ksteps):
                        g = u * Int32(self.ksteps) + j
                        slot = g % Int32(stages)
                        cute.arch.mbarrier_wait(full + slot, (g // Int32(stages)) & Int32(1))
                        ptx.fence_after_thread_sync()
                        wd = ptx.make_sdesc_128b_swizzle(0) | Uint64(
                            ((wb + slot * Int32(self.weight_bytes)) >> 4) & 0x3FFF
                        )
                        xd = ptx.make_sdesc_128b_swizzle(0) | Uint64(
                            ((xb + slot * Int32(self.input_bytes)) >> 4) & 0x3FFF
                        )
                        xd1 = ptx.make_sdesc_128b_swizzle(0) | Uint64(
                            ((xb + slot * Int32(self.input_bytes) + Int32(self.tile_bytes)) >> 4)
                            & 0x3FFF
                        )
                        started = cutlass.select_(j > Int32(0), Int32(1), Int32(0))
                        for part in cutlass.range_constexpr(4):
                            if const_expr(part == 0):
                                accumulate = started
                            else:
                                accumulate = Int32(1)
                            _mma_pair(
                                tbase,
                                wd + Uint64(2 * part),
                                xd + Uint64(2 * part),
                                instruction,
                                accumulate,
                            )
                            if const_expr(two):
                                if whole != Int32(0):
                                    _mma_pair(
                                        tbase + Int32(self.tiles[0]),
                                        wd + Uint64(2 * part),
                                        xd1 + Uint64(2 * part),
                                        second_desc,
                                        accumulate,
                                    )
                        _commit_pair(Int32((empty + slot).toint()))
                    _commit_pair(Int32(done.toint()))

        if warp >= Int32(2):
            # Each writer waits before it reuses output storage from the previous grid.
            if const_expr(self.enable_pdl):
                cute.arch.griddepcontrol_wait()
            lane_base = (warp % Int32(4)) * Int32(32)
            chunks = _chunks(self.columns)
            for u in range(units):
                vt, whole, first, end = self._unit(pair, u)
                columns = cutlass.select_(
                    whole != Int32(0), Int32(sum(self.tiles)), Int32(self.half_tile)
                )
                vocab = Int64(vt * Int32(PAIR_TILE_M) + rank * Int32(TILE_M) + lane_base + lane)
                cute.arch.mbarrier_wait(done, u & Int32(1))
                ptx.fence_after_thread_sync()
                for ci in cutlass.range_constexpr(len(chunks)):
                    c0, size = chunks[ci]
                    if Int32(c0) < columns:
                        values = ptx.tmem_ld(lane_base, tbase + Int32(c0), "32x32b", size)
                        ptx.wait_ld()
                        for i in cutlass.range_constexpr(size):
                            token = first + Int32(c0 + i)
                            st_g_f32_p(
                                out + Int64(4) * (Int64(token) * Int64(self.n) + vocab),
                                values[i],
                                cutlass.select_(token < end, Int32(1), Int32(0)),
                            )
                ptx.fence_before_thread_sync()
                with cute.arch.elect_one():
                    _arrive_leader(Int32(drained.toint()))

        ptx.fence_before_thread_sync()
        cute.arch.barrier()
        # The pair's MMAs and both CTAs' TMEM reads are done before either CTA frees its TMEM.
        _cluster_sync()
        if warp == Int32(1):
            ptx.fence_after_thread_sync()
            _tmem_dealloc_pair(tbase, TMEM_COLUMNS)


ErgoPairHeadKernel.kernel.set_name_prefix(
    ErgoPairHeadKernel.__name__, remove_cutlass_symbol=True, keep_mangled_name=False
)


def compile_head(kernel: ErgoPairHeadKernel):
    stream = cuda.CUstream(torch.cuda.current_stream().cuda_stream)
    return cute.compile(kernel, Int64(0), Int64(0), Int64(0), stream)
