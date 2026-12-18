# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
# ruff: noqa: E402
"""Blackwell BF16 GEMM for 128-256-row decode shapes: wide token tiles, cluster split-K, optional x multicast.

``out[M, N] = x[M, K] @ w[N, K]^T`` (``run_wide(x, w.t(), out, ...)``, the ``mm`` layouts of ``splitk_gemm``). The
problem is swapped like ``splitk_gemm``: kernel-M = weight rows (operand A = w), kernel-N = tokens (operand B = x),
kernel C = out^T.

A cluster is ``cx`` weight tiles x ``split_k`` K ranks (``cx * split_k <= 8``, portable). The ``cx`` CTAs of one K
rank share their x tile: each loads ``1/cx`` of it with one TMA multicast to all ``cx``. Each K rank accumulates its
K slice in TMEM. Token chunk ``c`` of the tile (``mma_n / split_k`` columns) belongs to rank ``c``: every other rank
sends its FP32 partial of that chunk to rank ``c`` through DSMEM, and rank ``c`` sums the ``split_k`` partials in rank
order (rank 0's, rank 1's, ...), rounds once and stores. The sums are the additions of ``splitk_gemm``'s owner and
reduce-scatter epilogues at the same ``split_k``; at ``split_k == 1`` the output is the plain tcgen05 K-order sum.

With ``alias`` the DSMEM mailbox reuses the x stage buffers: the ranks of a cluster meet at a cluster barrier after
their last MMA, before any DSMEM store. ``ablate`` (benchmark only) drops the MMAs (1), the TMA loads (2) or the
epilogue exchange and stores (4), the DSMEM exchange only (8: each rank stores its own partial of its chunk), or all
but one K tile per rank (16), or the x loads only (32).
"""

from __future__ import annotations

import dataclasses
import functools

import cuda.bindings.driver as _cuda
import cutlass
import cutlass.cute as cute
import cutlass.utils as utils
import cutlass.utils.blackwell_helpers as sm100_utils
import torch as _torch
from cutlass import Int32
from cutlass._mlir.dialects import llvm
from cutlass._mlir.dialects import nvvm as _nvvm
from cutlass.cute import experimental as cute_ext
from cutlass.cute.nvgpu import tcgen05
from cutlass.cute.runtime import from_dlpack
from cutlass.cutlass_dsl import T, dsl_user_op

_SMEM_CAPACITY_BYTES = utils.get_smem_capacity_in_bytes("sm_100")
_FP32_BYTES = 4
_AB_ELEMENT_BYTES = 2
_AB_BUFFER_ALIGN_BYTES = 1024
_MAILBOX_ALIGN_BYTES = 128
_MBARRIER_BYTES = 8
_EPI_THREADS = 128
_MAX_CLUSTER = 8

ABLATE_NO_MMA = 1
ABLATE_NO_LOAD = 2
ABLATE_NO_EPILOGUE = 4
ABLATE_NO_EXCHANGE = 8
ABLATE_ONE_KTILE = 16
ABLATE_NO_X_LOAD = 32


@dataclasses.dataclass(frozen=True)
class WideTactic:
    """mma_m = weight rows per CTA, mma_n = token columns per CTA, split_k = cluster K ranks, cx = weight tiles per
    cluster sharing the x tile (TMA multicast), ab_stages = pipeline depth, cta_k = K per stage, alias = mailbox in the
    x stage buffers, xmode = how a rank's partials reach the chunk owner (0: st.async crediting the owner's mbarrier per
    16 bytes; 1: plain DSMEM stores, then one release arrive per thread; 2: the same, one arrive per warp)."""

    mma_m: int
    mma_n: int
    split_k: int
    cx: int
    ab_stages: int
    cta_k: int = 64
    alias: bool = False
    xmode: int = 2


def _align_up(value: int, alignment: int) -> int:
    return ((value + alignment - 1) // alignment) * alignment


def _epi_cols(t: WideTactic) -> int:
    """Token columns per epilogue chunk: one rank's chunk under split-K, else up to 64."""
    return t.mma_n // t.split_k if t.split_k > 1 else min(t.mma_n, 64)


def _mailbox_bytes(t: WideTactic) -> int:
    if t.split_k == 1:
        return 0
    return (t.split_k - 1) * t.mma_m * _epi_cols(t) * _FP32_BYTES


def _b_stage_bytes(t: WideTactic) -> int:
    return t.mma_n * t.cta_k * _AB_ELEMENT_BYTES


def smem_bytes(t: WideTactic, stages: int | None = None) -> int:
    stages = t.ab_stages if stages is None else stages
    cursor = _align_up(t.mma_m * t.cta_k * _AB_ELEMENT_BYTES * stages, _AB_BUFFER_ALIGN_BYTES)
    cursor = _align_up(cursor + _b_stage_bytes(t) * stages, _AB_BUFFER_ALIGN_BYTES)
    if t.split_k > 1 and not t.alias:
        cursor = _align_up(cursor, _MAILBOX_ALIGN_BYTES) + _mailbox_bytes(t)
    return _align_up(cursor, _MBARRIER_BYTES) + (2 * stages + 4) * _MBARRIER_BYTES + 4


def max_stages(t: WideTactic, capacity: int = _SMEM_CAPACITY_BYTES) -> int:
    return next((s for s in range(16, 0, -1) if smem_bytes(t, s) <= capacity), 0)


def validate_tactic(
    t: WideTactic, m: int, n: int, k: int, capacity: int = _SMEM_CAPACITY_BYTES
) -> None:
    """Reject a tactic that cannot serve out[m, n] = x[m, k] @ w[n, k]^T."""
    if t.mma_m not in (64, 128):
        raise ValueError(f"mma_m {t.mma_m} not in (64, 128)")
    if t.mma_n % 16 or not 16 <= t.mma_n <= 256:
        raise ValueError(f"mma_n {t.mma_n} must be a multiple of 16 in [16, 256]")
    if t.split_k not in (1, 2, 4, 8) or t.cx not in (1, 2, 4) or t.split_k * t.cx > _MAX_CLUSTER:
        raise ValueError(f"cluster {t.cx} x {t.split_k} not supported (portable clusters of <= 8)")
    if t.cta_k not in (64, 128):
        raise ValueError(f"cta_k {t.cta_k} not in (64, 128)")
    e = _epi_cols(t)
    if t.split_k > 1 and (t.mma_n % t.split_k or e % 8):
        raise ValueError(f"mma_n {t.mma_n} / split_k {t.split_k} = {e} is not a TMEM chunk width")
    if (t.mma_m * e // _EPI_THREADS) % 4:
        raise ValueError(f"{t.mma_m} x {e} chunk gives values per thread not a multiple of 4")
    if t.mma_n // t.cx % 8:
        raise ValueError(f"x tile of {t.mma_n} rows does not split into {t.cx} multicast slices")
    if not 1 <= m <= 4096 or n <= 0:
        raise ValueError(f"bad shape m={m} n={n}")
    if k % (t.cta_k * t.split_k):
        raise ValueError(f"K={k} does not split into {t.split_k} ranks of cta_k={t.cta_k} tiles")
    if t.alias and t.split_k > 1 and _mailbox_bytes(t) > _b_stage_bytes(t) * t.ab_stages:
        raise ValueError("alias mailbox does not fit in the x stage buffers")
    if t.xmode not in (0, 1, 2):
        raise ValueError(f"xmode {t.xmode}")
    if not 1 <= t.ab_stages <= 16:
        raise ValueError(f"ab_stages {t.ab_stages}")
    need = smem_bytes(t)
    if need > capacity:
        raise ValueError(
            f"{t} needs {need} B of shared memory (capacity {capacity}); max stages {max_stages(t)}"
        )


@dsl_user_op
def _map_shared_rank(addr: Int32, peer: Int32, *, loc=None, ip=None) -> Int32:
    return Int32(
        llvm.inline_asm(
            T.i32(),
            [addr.ir_value(loc=loc, ip=ip), peer.ir_value(loc=loc, ip=ip)],
            "mapa.shared::cluster.u32 $0, $1, $2;",
            "=r,r,r",
            has_side_effects=False,
            is_align_stack=False,
            asm_dialect=llvm.AsmDialect.AD_ATT,
        )
    )


@dsl_user_op
def _st_async_v4(
    v0, v1, v2, v3, addr: Int32, mbar_addr: Int32, peer: Int32, *, loc=None, ip=None
) -> None:
    """Four FP32 into a peer CTA's shared memory at ``addr``, crediting 16 bytes to its mbarrier at ``mbar_addr``."""
    llvm.inline_asm(
        None,
        [
            _map_shared_rank(addr, peer, loc=loc, ip=ip).ir_value(),
            v0.bitcast(Int32).ir_value(loc=loc, ip=ip),
            v1.bitcast(Int32).ir_value(loc=loc, ip=ip),
            v2.bitcast(Int32).ir_value(loc=loc, ip=ip),
            v3.bitcast(Int32).ir_value(loc=loc, ip=ip),
            _map_shared_rank(mbar_addr, peer, loc=loc, ip=ip).ir_value(),
        ],
        "st.async.shared::cluster.mbarrier::complete_tx::bytes.v4.b32 [$0], {$1, $2, $3, $4}, [$5];",
        "r,r,r,r,r,r",
        has_side_effects=True,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
    )


@dsl_user_op
def _st_cluster_v4(v0, v1, v2, v3, addr: Int32, peer: Int32, *, loc=None, ip=None) -> None:
    """Four FP32 into a peer CTA's shared memory at ``addr`` (plain DSMEM store; ordering by a later release)."""
    llvm.inline_asm(
        None,
        [
            _map_shared_rank(addr, peer, loc=loc, ip=ip).ir_value(),
            v0.bitcast(Int32).ir_value(loc=loc, ip=ip),
            v1.bitcast(Int32).ir_value(loc=loc, ip=ip),
            v2.bitcast(Int32).ir_value(loc=loc, ip=ip),
            v3.bitcast(Int32).ir_value(loc=loc, ip=ip),
        ],
        "st.shared::cluster.v4.b32 [$0], {$1, $2, $3, $4};",
        "r,r,r,r,r",
        has_side_effects=True,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
    )


@dsl_user_op
def _ld_shared_v4(addr: Int32, *, loc=None, ip=None):
    """Four FP32 from this CTA's shared memory at ``addr`` (16-byte aligned)."""
    res = llvm.inline_asm(
        llvm.StructType.get_literal([T.f32()] * 4),
        [addr.ir_value(loc=loc, ip=ip)],
        "ld.shared.v4.f32 {$0, $1, $2, $3}, [$4];",
        "=f,=f,=f,=f,r",
        has_side_effects=True,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
    )
    return [cutlass.Float32(llvm.extractvalue(T.f32(), res, [i], loc=loc, ip=ip)) for i in range(4)]


class WideGemmKernel:
    def __init__(self, *, tactic: WideTactic, use_pdl: bool, ablate: int = 0) -> None:
        self.t = tactic
        self.cta_m, self.cta_n, self.cta_k = tactic.mma_m, tactic.mma_n, tactic.cta_k
        self.split_k, self.cx, self.stages = tactic.split_k, tactic.cx, tactic.ab_stages
        self.alias = tactic.alias and tactic.split_k > 1
        self.xmode = tactic.xmode
        self.use_pdl = use_pdl
        self.ablate = ablate
        self.acc_dtype = cutlass.Float32
        self.cta_group = tcgen05.CtaGroup.ONE
        self.mcast = tactic.cx > 1
        self.epi_cols = _epi_cols(tactic)
        self.epi_chunks = tactic.mma_n // self.epi_cols
        self.vpt = tactic.mma_m * self.epi_cols // _EPI_THREADS
        self.mailbox_elems = (tactic.split_k - 1) * _EPI_THREADS * self.vpt
        self.tmem_cols = max(32, 1 << (tactic.mma_n - 1).bit_length())
        self.launch_smem = _SMEM_CAPACITY_BYTES

    @cute.experimental.jit
    def __call__(self, a: cute.Tensor, b: cute.Tensor, c: cute.Tensor, stream: _cuda.CUstream):
        m_tiles = cute.ceil_div(c.layout.shape[0], self.cta_m)
        self.kernel(a, b, c).launch(
            grid=(
                cute.ceil_div(m_tiles, self.cx) * self.cx,
                cute.ceil_div(c.layout.shape[1], self.cta_n) * self.split_k,
                c.layout.shape[2],
            ),
            block=(256, 1, 1),
            cluster=(self.cx, self.split_k, 1),
            smem=cute.Int64(self.launch_smem),
            stream=stream,
            use_pdl=self.use_pdl,
        )

    @cute.experimental.kernel
    def kernel(self, mA: cute.Tensor, mB: cute.Tensor, mC: cute.Tensor):
        stages = self.stages
        ab_dtype = mA.element_type
        tiled_mma = sm100_utils.make_trivial_tiled_mma(
            ab_dtype,
            ab_dtype,
            utils.LayoutEnum.from_tensor(mA).mma_major_mode(),
            utils.LayoutEnum.from_tensor(mB).mma_major_mode(),
            self.acc_dtype,
            self.cta_group,
            (self.cta_m, self.cta_n),
        )
        mnk_tiler = (self.cta_m, self.cta_n, self.cta_k)
        bidx, bidy, bidz = cute.arch.block_idx()
        cid = cute.arch.block_in_cluster_idx()
        cxi = cute.arch.make_warp_uniform(cid[0])
        rank = cute.arch.make_warp_uniform(cid[1])
        n_idx = bidy // self.split_k
        warp_idx = cute.arch.make_warp_uniform(cute.arch.warp_idx())

        sA = cute_ext.allocate(
            ab_dtype,
            cute.AddressSpace.smem,
            sm100_utils.make_smem_layout_a(tiled_mma, mnk_tiler, ab_dtype, stages),
            alignment=_AB_BUFFER_ALIGN_BYTES,
        )
        sB = cute_ext.allocate(
            ab_dtype,
            cute.AddressSpace.smem,
            sm100_utils.make_smem_layout_b(tiled_mma, mnk_tiler, ab_dtype, stages),
            alignment=_AB_BUFFER_ALIGN_BYTES,
        )
        acc_layout = cute_ext.make_tmem_layout_acc(tiled_mma, (self.cta_m, self.cta_n), acc_stage=1)

        def _bars(n):
            return cute_ext.allocate(
                cutlass.Int64,
                cute.AddressSpace.smem,
                cute.make_layout(n),
                alignment=_MBARRIER_BYTES,
            ).iterator

        bar_full = _bars(stages)
        bar_empty = _bars(stages)
        bar_mma_epilog = _bars(1)
        bar_tmem = _bars(1)
        bar_reduce = _bars(1)
        tmem_base_ptr = cute_ext.allocate(
            cutlass.Int32, cute.AddressSpace.smem, cute.make_layout(1), alignment=4
        ).iterator
        if cutlass.const_expr(self.split_k > 1 and not self.alias):
            mailbox_addr = cute_ext.allocate(
                cutlass.Float32,
                cute.AddressSpace.smem,
                cute.make_layout(self.mailbox_elems),
                alignment=_MAILBOX_ALIGN_BYTES,
            ).iterator.toint()
        else:
            mailbox_addr = sB.iterator.toint()

        if warp_idx == 0:
            with cute.arch.elect_one():
                for i in range(stages):
                    cute.arch.mbarrier_init(bar_full + i, 2)
                    cute.arch.mbarrier_init(bar_empty + i, self.cx)
                cute.arch.mbarrier_init(bar_mma_epilog, 1)
                cute.arch.mbarrier_init(bar_tmem, 160)
                cute.arch.mbarrier_init(
                    bar_reduce,
                    1
                    if self.xmode == 0
                    else (self.split_k - 1)
                    * (_EPI_THREADS if self.xmode == 1 else _EPI_THREADS // 32),
                )
        cute.arch.mbarrier_init_fence()
        if cutlass.const_expr(self.split_k * self.cx > 1):
            cute.arch.cluster_arrive_relaxed()
            cute.arch.cluster_wait()
        else:
            cute.arch.barrier()

        k_tiles = cute.size(mA, mode=[1]) // self.cta_k // self.split_k
        k_start = rank * k_tiles
        if cutlass.const_expr(self.ablate & ABLATE_ONE_KTILE):
            k_tiles = cutlass.Int32(1)

        if warp_idx == 0:
            self.dma_warp(
                bar_full,
                bar_empty,
                cute.local_tile(mA, (self.cta_m, self.cta_k), (bidx, None, bidz)),
                sA,
                cute_ext.get_cta_v_map_ab(mA, mnk_tiler, tiled_mma, "A"),
                k_start,
                k_tiles,
                True,
            )
        elif warp_idx == 1:
            self.dma_warp(
                bar_full,
                bar_empty,
                cute.local_tile(mB, (self.cta_n, self.cta_k), (n_idx, None, bidz)),
                sB,
                cute_ext.get_cta_v_map_ab(mB, mnk_tiler, tiled_mma, "B"),
                k_start,
                k_tiles,
                False,
            )
        elif warp_idx == 2:
            self.mma_warp(
                bar_full,
                bar_empty,
                bar_mma_epilog,
                bar_tmem,
                tiled_mma,
                sA,
                sB,
                tmem_base_ptr,
                acc_layout,
                self.cta_k // cute.size(tiled_mma.shape_mnk, mode=[2]),
                k_tiles,
                rank,
            )
        elif warp_idx == 3:
            if cutlass.const_expr(self.alias):
                cute.arch.cluster_arrive_relaxed()
        else:
            self.epilog_warp(
                bar_mma_epilog,
                bar_tmem,
                bar_reduce,
                tmem_base_ptr,
                acc_layout,
                cute.local_tile(mC, (self.cta_m, self.cta_n), (bidx, n_idx, bidz)),
                cute.arch.thread_idx()[0] - 128,
                mC.element_type,
                utils.LayoutEnum.from_tensor(mC),
                mailbox_addr,
                rank,
                cxi,
            )

    @cute.experimental.jit
    def dma_warp(
        self,
        bar_full,
        bar_empty,
        g_tile: cute.Tensor,
        s_tile: cute.Tensor,
        cta_v_map: cute.Layout,
        k_start: cutlass.Int32,
        k_tiles: cutlass.Int32,
        is_a: cutlass.Constexpr,
    ):
        stages = self.stages
        if cutlass.const_expr(not is_a and self.use_pdl):
            cute.arch.griddepcontrol_wait()
        stage_bytes = cute.size_in_bytes(
            s_tile.element_type, cute.slice_(s_tile.layout, (None, None, None, 0))
        )
        empty_phase = cutlass.Int32(1)
        for k_tile in cutlass.range(k_tiles, unroll=1):
            stage = k_tile % stages
            cute.arch.mbarrier_wait(bar_empty + stage, empty_phase)
            if cutlass.const_expr(
                (self.ablate & ABLATE_NO_LOAD) or (not is_a and (self.ablate & ABLATE_NO_X_LOAD))
            ):
                with cute.arch.elect_one():
                    cute.arch.mbarrier_arrive(bar_full + stage)
            else:
                with cute.arch.elect_one():
                    cute.arch.mbarrier_arrive_and_expect_tx(bar_full + stage, stage_bytes)
                if cutlass.const_expr(not is_a and self.mcast):
                    cute_ext.tma_load(
                        g_tile[None, None, k_start + k_tile],
                        s_tile[None, None, None, stage],
                        (bar_full + stage).value,
                        cta_v_map=cta_v_map,
                        tma_operation_type=cute_ext.OperationTypeEnum.SM90_TMA_LOAD_MULTICAST,
                        vmnk_layout=cute.tiled_divide(
                            cute.make_layout((self.cx, self.split_k, 1)), (1,)
                        ),
                        multicast_mode=1,
                        update_expect_tx=False,
                    )
                else:
                    cute_ext.tma_load(
                        g_tile[None, None, k_start + k_tile],
                        s_tile[None, None, None, stage],
                        (bar_full + stage).value,
                        cta_v_map=cta_v_map,
                        tma_operation_type=cute_ext.OperationTypeEnum.SM90_TMA_LOAD,
                        update_expect_tx=False,
                    )
            if stage == stages - 1:
                empty_phase = empty_phase ^ 1
        if cutlass.const_expr(is_a and self.use_pdl):
            cute.arch.griddepcontrol_launch_dependents()
        if cutlass.const_expr(self.alias):
            cute.arch.cluster_arrive_relaxed()
        # Drain: the last stages' loads (and, with multicast, the peers' reads of them) complete before exit.
        for tail in cutlass.range(stages, unroll=1):
            stage = (tail + k_tiles) % stages
            cute.arch.mbarrier_wait(bar_empty + stage, empty_phase)
            if stage == stages - 1:
                empty_phase = empty_phase ^ 1

    @cute.experimental.jit
    def mma_warp(
        self,
        bar_full,
        bar_empty,
        bar_mma_epilog,
        bar_tmem,
        tiled_mma: cute.TiledMma,
        sA: cute.Tensor,
        sB: cute.Tensor,
        tmem_base_ptr,
        acc_layout: cutlass.Constexpr,
        mma_inst_tile_k: cutlass.Constexpr,
        k_tiles: cutlass.Int32,
        rank: cutlass.Int32,
    ):
        cute.arch.alloc_tmem(self.tmem_cols, tmem_base_ptr, is_two_cta=False)
        cute.arch.mbarrier_arrive(bar_tmem)
        cute.arch.relinquish_tmem_alloc_permit(is_two_cta=False)
        tmem_ptr = cute.arch.retrieve_tmem_ptr(self.acc_dtype, 16, tmem_base_ptr)
        accumulator = cute.make_tensor(tmem_ptr, acc_layout)[None, None, None, 0]
        mma_atom = cute.make_mma_atom(tiled_mma.op)
        # The cx CTAs of this K rank: they all wrote (multicast) into the stage this commit frees.
        peer_mask = Int32((1 << self.cx) - 1) << (rank * self.cx)
        full_phase = cutlass.Int32(0)
        for k_tile in cutlass.range(k_tiles, unroll=1):
            stage = k_tile % self.stages
            cute.arch.mbarrier_wait(bar_full + stage, full_phase)
            if cutlass.const_expr(not (self.ablate & ABLATE_NO_MMA)):
                for k_block in range(mma_inst_tile_k):
                    if k_block == 0:
                        mma_atom.set(tcgen05.Field.ACCUMULATE, k_tile != 0)
                    else:
                        mma_atom.set(tcgen05.Field.ACCUMULATE, True)
                    cute_ext.dot(
                        mma_atom,
                        cute.append_ones(sA[None, None, k_block, stage], up_to_rank=3),
                        cute.append_ones(sB[None, None, k_block, stage], up_to_rank=3),
                        accumulator,
                    )
            with cute.arch.elect_one():
                if cutlass.const_expr(self.mcast):
                    tcgen05.commit(bar_empty + stage, peer_mask, self.cta_group)
                else:
                    tcgen05.commit(bar_empty + stage, None, self.cta_group)
            if stage == self.stages - 1:
                full_phase = full_phase ^ 1
        with cute.arch.elect_one():
            tcgen05.commit(bar_mma_epilog, None, self.cta_group)
        if cutlass.const_expr(self.alias):
            cute.arch.cluster_arrive_relaxed()
        cute.arch.mbarrier_arrive(bar_tmem)
        cute.arch.mbarrier_wait(bar_tmem, 1)
        cute.arch.dealloc_tmem(tmem_ptr, self.tmem_cols, is_two_cta=False)

    @cute.experimental.jit
    def epilog_warp(
        self,
        bar_mma_epilog,
        bar_tmem,
        bar_reduce,
        tmem_base_ptr,
        acc_layout: cutlass.Constexpr,
        gD_tile: cute.Tensor,
        epi_tid: cutlass.Int32,
        c_dtype: cutlass.Constexpr,
        d_layout: cutlass.Constexpr,
        mailbox_addr: cutlass.Int32,
        rank: cutlass.Int32,
        cxi: cutlass.Int32,
    ):
        cute.arch.mbarrier_arrive(bar_tmem)
        cute.arch.mbarrier_wait(bar_tmem, 0)
        acc_view = cute.make_tensor(
            cute.arch.retrieve_tmem_ptr(self.acc_dtype, 16, tmem_base_ptr), acc_layout
        )[((None, None), 0, 0, 0)]
        epi_tile = (self.cta_m, self.epi_cols)
        acc_epi = cute.flat_divide(acc_view, epi_tile)
        tiled_copy_t2r = cute.nvgpu.tcgen05.make_tmem_copy(
            sm100_utils.get_tmem_load_op(
                (self.cta_m, self.cta_n, self.cta_k),
                d_layout,
                c_dtype,
                self.acc_dtype,
                epi_tile,
                False,
            ),
            acc_epi[None, None, 0, 0],
        )
        gD_epi = cute.flat_divide(gD_tile, epi_tile)
        rmem_layout = cute_ext.make_t2r_rmem_layout(tiled_copy_t2r, gD_epi, epi_tid)
        rAcc = cute_ext.allocate(self.acc_dtype, cute.AddressSpace.rmem, rmem_layout, alignment=32)
        rD = cute_ext.allocate(c_dtype, cute.AddressSpace.rmem, rmem_layout, alignment=32)
        thr_t2r = tiled_copy_t2r.get_slice(epi_tid)
        vpt = cutlass.const_expr(cute.size(rmem_layout))
        group_elems = cutlass.const_expr(_EPI_THREADS * vpt)

        cute.arch.mbarrier_wait(bar_mma_epilog, 0)
        if cutlass.const_expr(self.ablate & ABLATE_NO_EPILOGUE):
            cute.arch.fence_view_async_tmem_load()
            cute.arch.mbarrier_arrive(bar_tmem)
            if cutlass.const_expr(self.alias):
                cute.arch.cluster_arrive_relaxed()
        elif cutlass.const_expr(self.split_k == 1):
            for c in cutlass.range_constexpr(self.epi_chunks):
                cute_ext.partition_and_copy(thr_t2r, acc_epi[None, None, 0, c], rAcc)
                rD.store(rAcc.load().to(c_dtype))
                cute_ext.partition_and_copy(thr_t2r, rD, gD_epi[None, None, 0, c])
            cute.arch.fence_view_async_tmem_load()
            cute.arch.mbarrier_arrive(bar_tmem)
        elif cutlass.const_expr(self.ablate & ABLATE_NO_EXCHANGE):
            cute_ext.partition_and_copy(thr_t2r, acc_epi[None, None, 0, rank], rAcc)
            cute.arch.fence_view_async_tmem_load()
            cute.arch.mbarrier_arrive(bar_tmem)
            if cutlass.const_expr(self.alias):
                cute.arch.cluster_arrive_relaxed()
            rD.store(rAcc.load().to(c_dtype))
            cute_ext.partition_and_copy(thr_t2r, rD, gD_epi[None, None, 0, rank])
        else:
            if cutlass.const_expr(self.alias):
                # Every rank's last MMA is done: its stage buffers are free for the mailbox.
                cute.arch.cluster_arrive()
                cute.arch.cluster_wait()
            if cutlass.const_expr(self.xmode == 0):
                if epi_tid == 0:
                    cute.arch.mbarrier_arrive_and_expect_tx(
                        bar_reduce, self.mailbox_elems * _FP32_BYTES
                    )
            bar_reduce_addr = bar_reduce.toint()
            # Send chunk c (rank c's) to rank c, starting at the next rank. Mailbox: [sender slot j][value group of 4]
            # [epilogue thread][4]: a warp's 16-byte stores and loads of one group are 512 contiguous bytes.
            for i in cutlass.range_constexpr(1, self.split_k):
                c = (rank + i) % self.split_k
                cute_ext.partition_and_copy(thr_t2r, acc_epi[None, None, 0, c], rAcc)
                j = rank - cutlass.select_(rank > c, Int32(1), Int32(0))
                peer = cxi + c * self.cx
                for v in cutlass.range_constexpr(0, vpt, 4):
                    slot = j * group_elems + (v // 4) * (_EPI_THREADS * 4) + epi_tid * 4
                    if cutlass.const_expr(self.xmode == 0):
                        _st_async_v4(
                            rAcc[v],
                            rAcc[v + 1],
                            rAcc[v + 2],
                            rAcc[v + 3],
                            mailbox_addr + slot * _FP32_BYTES,
                            bar_reduce_addr,
                            peer,
                        )
                    else:
                        _st_cluster_v4(
                            rAcc[v],
                            rAcc[v + 1],
                            rAcc[v + 2],
                            rAcc[v + 3],
                            mailbox_addr + slot * _FP32_BYTES,
                            peer,
                        )
                if cutlass.const_expr(self.xmode == 1):
                    cute.arch.mbarrier_arrive(bar_reduce, peer, scope=_nvvm.MemScopeKind.CLUSTER)
                elif cutlass.const_expr(self.xmode == 2):
                    cute.arch.sync_warp()
                    with cute.arch.elect_one():
                        cute.arch.fence_acq_rel_cluster()
                        cute.arch.mbarrier_arrive(
                            bar_reduce, peer, scope=_nvvm.MemScopeKind.CLUSTER
                        )
            cute_ext.partition_and_copy(thr_t2r, acc_epi[None, None, 0, rank], rAcc)
            cute.arch.fence_view_async_tmem_load()
            cute.arch.mbarrier_arrive(bar_tmem)
            cute.arch.mbarrier_wait(bar_reduce, 0)
            if cutlass.const_expr(self.xmode != 0):
                cute.arch.fence_acq_rel_cluster()
            # Sum in rank order: rank 0's partial, then rank 1's, ... (this rank's own at its index).
            for v in cutlass.range_constexpr(0, vpt, 4):
                base = (v // 4) * (_EPI_THREADS * 4) + epi_tid * 4
                acc = [rAcc[v], rAcc[v + 1], rAcc[v + 2], rAcc[v + 3]]
                own = [rAcc[v], rAcc[v + 1], rAcc[v + 2], rAcc[v + 3]]
                for r in cutlass.range_constexpr(self.split_k):
                    jr = cutlass.min(
                        Int32(r) - cutlass.select_(Int32(r) > rank, Int32(1), Int32(0)),
                        Int32(self.split_k - 2),
                    )
                    peer_vals = _ld_shared_v4(
                        mailbox_addr + (jr * group_elems + base) * _FP32_BYTES
                    )
                    for q in cutlass.range_constexpr(4):
                        term = cutlass.select_(Int32(r) == rank, own[q], peer_vals[q])
                        if cutlass.const_expr(r == 0):
                            acc[q] = term
                        else:
                            acc[q] = acc[q] + term
                for q in cutlass.range_constexpr(4):
                    rAcc[v + q] = acc[q]
            rD.store(rAcc.load().to(c_dtype))
            cute_ext.partition_and_copy(thr_t2r, rD, gD_epi[None, None, 0, rank])


@cute.experimental.jit
def _wide_launch(
    gemm_op: cutlass.Constexpr,
    a: cute.Tensor,
    b: cute.Tensor,
    c: cute.Tensor,
    stream: _cuda.CUstream,
):
    gemm_op(
        cute.make_tensor(a.iterator, cute.select(a.layout, mode=[1, 2, 0])),
        cute.make_tensor(b.iterator, cute.select(b.layout, mode=[2, 1, 0])),
        cute.make_tensor(c.iterator, cute.select(c.layout, mode=[1, 2, 0])),
        stream,
    )


def _dyn(tensor, leading_dim: int):
    return from_dlpack(tensor, assumed_align=32).mark_layout_dynamic(leading_dim=leading_dim)


def _leading_dim(tensor) -> int:
    for dim, stride in enumerate(tensor.stride()[1:], start=1):
        if stride == 1:
            return dim
    raise ValueError("tensor has no stride-1 dimension")


def _swap(a, b, out):
    a_swap = b.unsqueeze(0).transpose(-2, -1)
    b_swap = a.unsqueeze(0).transpose(-2, -1)
    c_swap = out.unsqueeze(0).transpose(-2, -1)
    lds = tuple(_leading_dim(x) for x in (a_swap, b_swap, c_swap))
    return tuple(_dyn(x, ld) for x, ld in zip((a_swap, b_swap, c_swap), lds)), lds


def _repr_tensor(shape, dtype, leading_dim):
    perm = [d for d in range(len(shape)) if d != leading_dim] + [leading_dim]
    return _torch.empty(tuple(shape[d] for d in perm), dtype=dtype, device="cuda").permute(
        [perm.index(d) for d in range(len(shape))]
    )


@functools.cache
def _compiled(dtype, tactic: WideTactic, use_pdl: bool, lds: tuple, ablate: int):
    kernel = WideGemmKernel(tactic=tactic, use_pdl=use_pdl, ablate=ablate)
    m, n, k = 64, 16, tactic.cta_k * tactic.split_k
    reps = tuple(
        _dyn(_repr_tensor(shape, dtype, ld), ld)
        for shape, ld in zip(((1, n, k), (1, k, m), (1, n, m)), lds)
    )
    stream = _cuda.CUstream(_torch.cuda.current_stream().cuda_stream)
    return cute_ext.compile(_wide_launch, kernel, *reps, stream)


def run_wide(a, b, out, pdl: bool, tactic: WideTactic, ablate: int = 0):
    """out[M, N] = a[M, K] @ b[K, N] (b = w.t(), K-major weight), BF16."""
    m, k = a.shape
    n = b.shape[1]
    validate_tactic(tactic, m, n, k)
    tensors, lds = _swap(a, b, out)
    fn = _compiled(a.dtype, tactic, pdl, lds, ablate)
    fn(*tensors, _cuda.CUstream(_torch.cuda.current_stream(a.device).cuda_stream))
    return out


__all__ = ["WideTactic", "run_wide", "validate_tactic", "max_stages", "smem_bytes"]
