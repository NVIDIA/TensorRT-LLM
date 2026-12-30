# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""BF16 projections of up to 128 rows on SM103, with one band of output channels per SM.

One CTA sums the whole K of its band in FP32 and rounds once, so no CTA needs the partial sums of another.
CTAs run in pairs: the band of each CTA is one 128-row half of a 2-CTA MMA, and each CTA loads half the rows.
"""

from __future__ import annotations

import cuda.bindings.driver as cuda
import cutlass
import cutlass.cute as cute
import torch
from cutlass import BFloat16, Boolean, Int32, Int64, Uint32, Uint64, const_expr
from cutlass._mlir.dialects import nvvm
from cutlass.cutlass_dsl import dsl_user_op
from cutlass.experimental.cuda import (
    TensorMap,
    TensorMapFloatOOBFill,
    TensorMapSwizzle,
    create_tensor_map_tiled,
)

from . import paged_attention_ptx as ptx
from .paged_attention_ptx import L2_EVICT_FIRST, NVVM_CTA_GROUP_MAP, _asm, _ir, _tmem_ptr
from .qkv_projection import cluster_ctarank, mapa, st_g_bf16_p

TILE_M = 128
# A CTA pair's MMA: each CTA holds 128 of the 256 rows of A and half of the columns of B.
PAIR_TILE_M = 256
TILE_K = 64
MAX_ROWS = 128
THREADS = 192
# Dynamic shared memory one CTA may use on SM103.
SMEM_LIMIT = 232448
RING_BUDGET = 224 * 1024
TMEM_COLUMNS = 128


def fits_bands(n: int, ctas: int) -> bool:
    """Whether `bands(n, ctas)` covers `n` with bands of at most one MMA tile."""
    narrow = n // ctas // 8 * 8
    return n % 8 == 0 and narrow > 0 and narrow + 8 <= TILE_M


def bands(n: int, ctas: int) -> tuple[int, int, int]:
    """(narrow width, wide width, narrow count): `ctas` bands of two widths eight apart covering `n`."""
    narrow = n // ctas // 8 * 8
    wide_count = (n - ctas * narrow) // 8
    assert narrow > 0 and narrow + 8 <= TILE_M and narrow * ctas + 8 * wide_count == n
    return narrow, narrow + 8, ctas - wide_count


def _chunks(columns: int) -> list[tuple[int, int]]:
    """Split `columns` TMEM columns into power-of-two loads of at most 64."""
    out, start = [], 0
    while start < columns:
        size = min(64, 1 << ((columns - start).bit_length() - 1))
        out.append((start, size))
        start += size
    return out


@dsl_user_op
def _tma_load_2d_pair(
    dst: Int32, tensor_map: Int64, c0: Int32, c1: Int32, bar: Int32, *, loc=None, ip=None
) -> None:
    """Box of `tensor_map` at (c0, c1) into this CTA's `dst`, completing on cluster mbarrier `bar` of the pair."""
    _asm(
        None,
        _ir((Int32(dst), Int64(tensor_map), Int32(c0), Int32(c1), Int32(bar)), loc, ip),
        "cp.async.bulk.tensor.2d.cta_group::2.shared::cluster.global.mbarrier::complete_tx::bytes"
        " [$0], [$1, {$2, $3}], [$4];",
        "r,l,r,r,r,~{memory}",
        loc=loc,
        ip=ip,
    )


@dsl_user_op
def _tma_load_2d_pair_hint(
    dst: Int32, tensor_map: Int64, c0: Int32, c1: Int32, bar: Int32, *, loc=None, ip=None
) -> None:
    """`_tma_load_2d_pair` with L2 EVICT_FIRST."""
    _asm(
        None,
        _ir(
            (
                Int32(dst),
                Int64(tensor_map),
                Int32(c0),
                Int32(c1),
                Int32(bar),
                Int64(L2_EVICT_FIRST),
            ),
            loc,
            ip,
        ),
        "cp.async.bulk.tensor.2d.cta_group::2.shared::cluster.global.mbarrier::complete_tx::bytes"
        ".L2::cache_hint [$0], [$1, {$2, $3}], [$4], $5;",
        "r,l,r,r,r,l,~{memory}",
        loc=loc,
        ip=ip,
    )


@dsl_user_op
def _mma_pair(
    d_tmem: Int32,
    a_desc: Uint64,
    b_desc: Uint64,
    idesc: Uint32,
    accumulate: Int32,
    *,
    loc=None,
    ip=None,
) -> None:
    """One BF16 MMA of the CTA pair, both operands in shared memory; issued by the even CTA."""
    with cute.arch.elect_one():
        nvvm.tcgen05_mma(
            nvvm.Tcgen05MMAKind.F16,
            NVVM_CTA_GROUP_MAP[2],
            _tmem_ptr(d_tmem, loc=loc, ip=ip),
            Uint64(a_desc).ir_value(loc=loc, ip=ip),
            Uint64(b_desc).ir_value(loc=loc, ip=ip),
            Int32(idesc).ir_value(loc=loc, ip=ip),
            Boolean(accumulate).ir_value(loc=loc, ip=ip),
            loc=loc,
            ip=ip,
        )


@dsl_user_op
def _commit_pair(bar: Int32, *, loc=None, ip=None) -> None:
    """Arrive once on `bar` in both CTAs of the pair when this thread's pair MMAs have completed."""
    with cute.arch.elect_one():
        _asm(
            None,
            _ir((Int32(bar),), loc, ip),
            "{\n\t.reg .b16 m;\n\tmov.b16 m, 3;\n\ttcgen05.commit.cta_group::2.mbarrier::arrive::one"
            ".shared::cluster.multicast::cluster.b64 [$0], m;\n\t}",
            "r",
            loc=loc,
            ip=ip,
        )


@dsl_user_op
def _tmem_alloc_pair(taddr: cute.Pointer, ncols: int, *, loc=None, ip=None) -> None:
    nvvm.tcgen05_alloc(
        taddr.to_llvm_ptr(loc=loc, ip=ip),
        Uint32(ncols).ir_value(loc=loc, ip=ip),
        group=NVVM_CTA_GROUP_MAP[2],
        loc=loc,
        ip=ip,
    )


@dsl_user_op
def _tmem_relinquish_pair(*, loc=None, ip=None) -> None:
    _asm(None, [], "tcgen05.relinquish_alloc_permit.cta_group::2.sync.aligned;", "", loc=loc, ip=ip)


@dsl_user_op
def _tmem_dealloc_pair(taddr: Int32, ncols: int, *, loc=None, ip=None) -> None:
    _asm(
        None,
        _ir((Int32(taddr), Int32(ncols)), loc, ip),
        "tcgen05.dealloc.cta_group::2.sync.aligned.b32 $0, $1;",
        "r,r",
        loc=loc,
        ip=ip,
    )


@dsl_user_op
def _cluster_sync(*, loc=None, ip=None) -> None:
    """Every thread of the cluster: release this CTA's prior work, acquire the other CTA's."""
    _asm(
        None,
        [],
        "barrier.cluster.arrive.release;\n\tbarrier.cluster.wait.acquire;",
        "",
        loc=loc,
        ip=ip,
    )


class ErgoPairBandProjectionKernel:
    """Clusters of two CTAs, one CTA per SM: per CTA a TMA warp, an MMA warp (issuing in the even CTA) and four
    epilogue warps. Both CTAs' loads of a stage complete on the even CTA's barrier; its commits arrive on both."""

    def __init__(
        self,
        rows: int,
        k: int,
        n: int,
        ctas: int,
        enable_pdl: bool,
    ) -> None:
        assert 0 < rows <= MAX_ROWS and n % 8 == 0 and k % TILE_K == 0 and n >= 8 * ctas
        assert ctas % 2 == 0
        self.rows, self.k, self.n, self.ctas = rows, k, n, ctas
        self.enable_pdl = enable_pdl
        # Rows of x per CTA: N / 2, a multiple of 8 (N a multiple of 16).
        self.half = ((rows + 1) // 2 + 7) // 8 * 8
        self.tile_n = 2 * self.half
        self.ksteps = k // TILE_K
        self.narrow, self.wide, self.narrow_count = bands(n, ctas)
        self.weight_bytes = self.wide * TILE_K * 2
        self.input_bytes = self.half * TILE_K * 2
        self.stages = min(self.ksteps, RING_BUDGET // (self.weight_bytes + self.input_bytes))
        # The MMA reads 128 rows from each weight slot: the last one reads into the row ring after it.
        assert TILE_M * TILE_K * 2 - self.weight_bytes <= self.stages * self.input_bytes
        self.barriers = 2 * self.stages + 1
        self.smem_bytes = (
            self.stages * (self.weight_bytes + self.input_bytes)
            + 1024
            + 128
            + 8 * (self.barriers + 1)
        )
        assert self.smem_bytes <= SMEM_LIMIT

    @cute.jit
    def __call__(self, x: Int64, weight: Int64, out: Int64, stream: cuda.CUstream) -> None:
        x_map = create_tensor_map_tiled(
            x,
            BFloat16,
            [self.k, self.rows],
            [2 * self.k // 16],
            [TILE_K, self.half],
            swizzle=TensorMapSwizzle.s128b,
            oob_fill=TensorMapFloatOOBFill.none,
        )
        narrow_map = create_tensor_map_tiled(
            weight,
            BFloat16,
            [self.k, self.n],
            [2 * self.k // 16],
            [TILE_K, self.narrow],
            swizzle=TensorMapSwizzle.s128b,
            oob_fill=TensorMapFloatOOBFill.none,
        )
        wide_map = create_tensor_map_tiled(
            weight,
            BFloat16,
            [self.k, self.n],
            [2 * self.k // 16],
            [TILE_K, self.wide],
            swizzle=TensorMapSwizzle.s128b,
            oob_fill=TensorMapFloatOOBFill.none,
        )
        self.kernel(x_map, narrow_map, wide_map, out).launch(
            grid=(self.ctas, 1, 1),
            block=(THREADS, 1, 1),
            cluster=(2, 1, 1),
            smem=self.smem_bytes,
            stream=stream,
            use_pdl=self.enable_pdl,
            min_blocks_per_mp=1,
        )

    def _band(self, cta: Int32) -> tuple[Int32, Int32, Int32]:
        """(is wide, first channel, width) of CTA `cta`'s band."""
        is_wide = cutlass.select_(cta >= Int32(self.narrow_count), Int32(1), Int32(0))
        first_channel = cutlass.select_(
            is_wide != Int32(0),
            Int32(self.narrow_count * self.narrow)
            + (cta - Int32(self.narrow_count)) * Int32(self.wide),
            cta * Int32(self.narrow),
        )
        width = cutlass.select_(is_wide != Int32(0), Int32(self.wide), Int32(self.narrow))
        return is_wide, first_channel, width

    @cute.kernel
    def kernel(
        self,
        x_map: cutlass.GridConstant[TensorMap],
        narrow_map: cutlass.GridConstant[TensorMap],
        wide_map: cutlass.GridConstant[TensorMap],
        out: Int64,
    ) -> None:
        warp = cute.arch.make_warp_uniform(cute.arch.warp_idx())
        lane = cute.arch.lane_idx()
        bid, _, _ = cute.arch.block_idx()
        cta = Int32(bid)
        rank = cluster_ctarank()
        stages = self.stages
        is_wide, first_channel, width = self._band(cta)
        _, _, peer_width = self._band(cta + Int32(1) - Int32(2) * rank)
        alloc = cutlass.memory.SmemAllocator()
        weights = alloc.allocate_tensor(
            BFloat16, cute.make_layout((self.weight_bytes // 2, stages)), byte_alignment=1024
        )
        inputs = alloc.allocate_tensor(
            BFloat16, cute.make_layout((self.half * TILE_K, stages)), byte_alignment=1024
        )
        tmem = alloc.allocate_tensor(Int32, cute.make_layout(1), byte_alignment=8)
        # Stage loaded, in the even CTA only: both CTAs' weight and row tiles.
        full = alloc.allocate_array(Int64, self.barriers, byte_alignment=8)
        # Stage consumed by the pair's MMAs, in both CTAs.
        empty = full + stages
        done = empty + stages

        if warp == Int32(0):
            with cute.arch.elect_one():
                for stage in cutlass.range_constexpr(stages):
                    cute.arch.mbarrier_init(full + stage, 1)
                    cute.arch.mbarrier_init(empty + stage, 1)
                cute.arch.mbarrier_init(done, 1)
                cute.arch.mbarrier_init_fence()
        if warp == Int32(1):
            _tmem_alloc_pair(tmem.iterator, TMEM_COLUMNS)
            _tmem_relinquish_pair()
        ptx.fence_before_thread_sync()
        cute.arch.barrier()
        # Both CTAs' barriers exist before the other CTA's loads or commits can reach them.
        _cluster_sync()
        ptx.fence_after_thread_sync()
        tbase = tmem[0]
        wb = Int32(weights.iterator.toint())
        xb = Int32(inputs.iterator.toint())
        leader_full = mapa(Int32(full.toint()), Int32(0))

        if warp == Int32(0):
            tw = cutlass.select_(
                is_wide != Int32(0), wide_map.get_ptr().toint(), narrow_map.get_ptr().toint()
            )
            tx = x_map.get_ptr().toint()
            with cute.arch.elect_one():
                ptx.tma_prefetch_desc(tw)
                ptx.tma_prefetch_desc(tx)
            stage_bytes = (width + peer_width) * Int32(TILE_K * 2) + Int32(2 * self.input_bytes)
            first_row = rank * Int32(self.half)
            # Weights are independent of the previous grid: fill the weight ring before waiting for it.
            for stage in cutlass.range_constexpr(stages):
                with cute.arch.elect_one():
                    if rank == Int32(0):
                        cute.arch.mbarrier_arrive_and_expect_tx(full + stage, stage_bytes)
                    _tma_load_2d_pair_hint(
                        wb + Int32(stage * self.weight_bytes),
                        tw,
                        Int32(stage * TILE_K),
                        first_channel,
                        leader_full + Int32(8 * stage),
                    )
            if const_expr(self.enable_pdl):
                cute.arch.griddepcontrol_wait()
            for stage in cutlass.range_constexpr(stages):
                with cute.arch.elect_one():
                    _tma_load_2d_pair(
                        xb + Int32(stage * self.input_bytes),
                        tx,
                        Int32(stage * TILE_K),
                        first_row,
                        leader_full + Int32(8 * stage),
                    )
            # Every phase is awaited, the last ones too: no commit of the pair arrives after this CTA exits.
            for j in range(self.ksteps):
                slot = j % Int32(stages)
                cute.arch.mbarrier_wait(empty + slot, (j // Int32(stages)) & Int32(1))
                if j + Int32(stages) < Int32(self.ksteps):
                    with cute.arch.elect_one():
                        if rank == Int32(0):
                            cute.arch.mbarrier_arrive_and_expect_tx(full + slot, stage_bytes)
                        _tma_load_2d_pair_hint(
                            wb + slot * Int32(self.weight_bytes),
                            tw,
                            (j + Int32(stages)) * Int32(TILE_K),
                            first_channel,
                            leader_full + Int32(8) * slot,
                        )
                        _tma_load_2d_pair(
                            xb + slot * Int32(self.input_bytes),
                            tx,
                            (j + Int32(stages)) * Int32(TILE_K),
                            first_row,
                            leader_full + Int32(8) * slot,
                        )
                if j == Int32(self.ksteps - stages):
                    # The last weight load is issued.
                    if const_expr(self.enable_pdl):
                        cute.arch.griddepcontrol_launch_dependents()

        if warp == Int32(1):
            if rank == Int32(0):
                instruction = ptx.make_bf16_idesc(PAIR_TILE_M, self.tile_n)
                for j in range(self.ksteps):
                    slot = j % Int32(stages)
                    cute.arch.mbarrier_wait(full + slot, (j // Int32(stages)) & Int32(1))
                    ptx.fence_after_thread_sync()
                    wd = ptx.make_sdesc_128b_swizzle(0) | Uint64(
                        ((wb + slot * Int32(self.weight_bytes)) >> 4) & 0x3FFF
                    )
                    xd = ptx.make_sdesc_128b_swizzle(0) | Uint64(
                        ((xb + slot * Int32(self.input_bytes)) >> 4) & 0x3FFF
                    )
                    first = cutlass.select_(j > Int32(0), Int32(1), Int32(0))
                    for part in cutlass.range_constexpr(4):
                        if const_expr(part == 0):
                            accumulate = first
                        else:
                            accumulate = Int32(1)
                        _mma_pair(
                            tbase,
                            wd + Uint64(2 * part),
                            xd + Uint64(2 * part),
                            instruction,
                            accumulate,
                        )
                    _commit_pair(Int32((empty + slot).toint()))
                _commit_pair(Int32(done.toint()))

        if warp >= Int32(2):
            # Each writer waits before it reuses output storage from the previous grid.
            if const_expr(self.enable_pdl):
                cute.arch.griddepcontrol_wait()
            cute.arch.mbarrier_wait(done, 0)
            ptx.fence_after_thread_sync()
            lane_base = (warp % Int32(4)) * Int32(32)
            channel = lane_base + lane
            valid = cutlass.select_(channel < width, Int32(1), Int32(0))
            column = Int64(first_channel + channel)
            chunks = _chunks(self.tile_n)
            for ci in cutlass.range_constexpr(len(chunks)):
                c0, size = chunks[ci]
                values = ptx.tmem_ld(lane_base, tbase + Int32(c0), "32x32b", size)
                ptx.wait_ld()
                for i in cutlass.range_constexpr(size):
                    if const_expr(c0 + i < self.rows):
                        st_g_bf16_p(
                            out + Int64(2) * (Int64(c0 + i) * Int64(self.n) + column),
                            values[i],
                            valid,
                        )

        ptx.fence_before_thread_sync()
        cute.arch.barrier()
        # The pair's MMAs and both CTAs' TMEM reads are done before either CTA frees its TMEM.
        _cluster_sync()
        if warp == Int32(1):
            ptx.fence_after_thread_sync()
            _tmem_dealloc_pair(tbase, TMEM_COLUMNS)


ErgoPairBandProjectionKernel.kernel.set_name_prefix(
    ErgoPairBandProjectionKernel.__name__, remove_cutlass_symbol=True, keep_mangled_name=False
)


def compile_projection(kernel: ErgoPairBandProjectionKernel):
    stream = cuda.CUstream(torch.cuda.current_stream().cuda_stream)
    return cute.compile(kernel, Int64(0), Int64(0), Int64(0), stream)
