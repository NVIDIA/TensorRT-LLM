# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The row-balanced one-wave low-M BF16 GEMM kernel (CuTe DSL, tcgen05) behind ``ops/gemm/rowk_gemm``.

Kept statement for statement as the measured low-M GEMM variant of
``_torch/modules/low_m_gemm.py`` (minus its autotuner runner class), so the compiled kernel
and its launch are the measured ones: the
problem swapped like flashinfer's split-K kernel (kernel-M = weight rows, kernel-N = the
tokens padded to 8/16/32); a grid of one wave of ``G = ctas / split`` clusters of
``split`` CTAs; cluster ``c`` owns weight rows ``[c*N//G, (c+1)*N//G)`` over the whole K
(``split`` 1) or half of it per CTA (``split`` 2, the peer's FP32 partial added in a fixed
order through DSMEM); a raw TMA with a host-encoded tensor map (box ``ceil(N/G)`` rows x 64,
SWIZZLE_128B) per weight; FP32 accumulation in TMEM, one rounding to BF16, no global
reduction, no atomics. Under PDL the weights are TMA-loaded before ``griddepcontrol.wait``
(warp 0 never waits), the activations after it (warp 1) and the stores after it (the
epilogue); ``launch_dependents`` fires after the last weight TMA is issued. The launch asks
for the shared memory the kernel allocates plus 1 KiB of alignment slack, not the whole
227 KiB, so a PDL successor's small CTAs can become resident under its tail.

Imports the CuTe DSL at module import: import this module only where the kernel runs.
"""

import ctypes as _dep8_ctypes
import dataclasses as _dep8_dataclasses
import functools

import cuda.bindings.driver as _dep8_cuda
import cutlass
import cutlass.cute as cute
import cutlass.utils as _dep8_utils
import cutlass.utils.blackwell_helpers as _dep8_sm100
import torch
from cutlass import Int32, Int64
from cutlass._mlir.dialects import llvm as _dep8_llvm
from cutlass.cute import experimental as _dep8_cute_ext
from cutlass.cute.nvgpu import tcgen05 as _dep8_tcgen05
from cutlass.cute.runtime import from_dlpack as _dep8_from_dlpack
from cutlass.cutlass_dsl import T as _dep8_T
from cutlass.cutlass_dsl import dsl_user_op as _dep8_dsl_user_op

#: The built-in low-M dispatcher's row limit (``low_m_gemm._MAX_M``).
_MAX_M = 32

_DEP8_SMEM_CAPACITY = _dep8_utils.get_smem_capacity_in_bytes("sm_100")
_DEP8_SMEM_ALIGN_SLACK = 1024  # the first buffer is 1024-B aligned (SWIZZLE_128B)
_DEP8_CTA_K = 64  # one 128-byte SWIZZLE_128B atom of BF16 per k-block
_DEP8_EPI_THREADS = 128
_DEP8_MAX_STAGES = 24
_DEP8_TMEM_COLS = 64
_DEP8_OWNER_RANK = 0


@_dep8_dataclasses.dataclass(frozen=True)
class _Dep8RowKTactic:
    split: int  # CTAs per cluster = K split (1 or 2)
    ab_stages: int  # SMEM pipeline stages
    ctas: int  # CTAs in the grid (#SMs; a multiple of split)


def _dep8_mma_n_for(m: int) -> int:
    return 8 if m <= 8 else 16 if m <= 16 else 32


def _dep8_align_up(v: int, a: int) -> int:
    return (v + a - 1) // a * a


def _dep8_geometry(n: int, ctas: int, split: int):
    clusters = ctas // split
    rows_box = -(-n // clusters)
    return clusters, rows_box, (64 if rows_box <= 64 else 128)


def _dep8_smem_bytes(mma_m: int, mma_n: int, split: int, stages: int) -> int:
    cur = _dep8_align_up(mma_m * _DEP8_CTA_K * 2 * stages, 1024)
    cur = _dep8_align_up(cur + mma_n * _DEP8_CTA_K * 2 * stages, 1024)
    cur += 2 * stages * 8 + 3 * 8 + 4
    if split > 1:
        cur = _dep8_align_up(cur, 128) + (split - 1) * mma_m * mma_n * 4 + 8
    return cur + 256


def _dep8_launch_smem(mma_m: int, mma_n: int, split: int, stages: int) -> int:
    """Dynamic shared memory requested at launch: what the kernel allocates, not the SM capacity."""
    return _dep8_smem_bytes(mma_m, mma_n, split, stages) + _DEP8_SMEM_ALIGN_SLACK


def _dep8_max_stages(mma_m: int, mma_n: int, split: int) -> int:
    for s in range(_DEP8_MAX_STAGES, 0, -1):
        if _dep8_launch_smem(mma_m, mma_n, split, s) <= _DEP8_SMEM_CAPACITY:
            return s
    return 0


@functools.lru_cache(maxsize=None)
def _dep8_num_sms(device_index: int) -> int:
    return torch.cuda.get_device_properties(device_index).multi_processor_count


def _dep8_validate_tactic(t: "_Dep8RowKTactic", m: int, n: int, k: int, sms: int) -> None:
    if t.split not in (1, 2):
        raise ValueError(f"split {t.split}")
    if not 1 <= m <= _MAX_M:
        raise ValueError(f"M {m}")
    if k <= 0 or k % _DEP8_CTA_K or k // _DEP8_CTA_K < t.split:
        raise ValueError(f"K {k}")
    if t.ctas <= 0 or t.ctas % t.split or t.ctas > sms:
        raise ValueError(f"ctas {t.ctas}")
    _, rows_box, mma_m = _dep8_geometry(n, t.ctas, t.split)
    if not 1 <= rows_box <= 128:
        raise ValueError(f"{rows_box} rows per cluster")
    if not 1 <= t.ab_stages <= _dep8_max_stages(mma_m, _dep8_mma_n_for(m), t.split):
        raise ValueError(f"ab_stages {t.ab_stages}")


def _dep8_candidate_tactics(m: int, n: int, k: int, sms: int) -> list:
    out = []
    for split in (1, 2):
        _, rows_box, mma_m = _dep8_geometry(n, sms, split)
        t = _Dep8RowKTactic(split, _dep8_max_stages(mma_m, _dep8_mma_n_for(m), split), sms)
        try:
            _dep8_validate_tactic(t, m, n, k, sms)
        except ValueError:
            continue
        out.append(t)
    return out


def _dep8_asm(res, operands, text, constraints, *, loc=None, ip=None):
    return _dep8_llvm.inline_asm(
        res,
        operands,
        text,
        constraints,
        has_side_effects=True,
        is_align_stack=False,
        asm_dialect=_dep8_llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )


@_dep8_dsl_user_op
def _dep8_smem_u32(ptr, *, loc=None, ip=None) -> Int32:
    return Int32(ptr.toint(loc=loc, ip=ip))


@_dep8_dsl_user_op
def _dep8_tma_load_2d(
    smem_dst: Int32, desc: Int64, c0: Int32, c1: Int32, mbar: Int32, *, loc=None, ip=None
):
    _dep8_asm(
        None,
        [
            Int32(smem_dst).ir_value(loc=loc, ip=ip),
            Int64(desc).ir_value(loc=loc, ip=ip),
            Int32(c0).ir_value(loc=loc, ip=ip),
            Int32(c1).ir_value(loc=loc, ip=ip),
            Int32(mbar).ir_value(loc=loc, ip=ip),
        ],
        "cp.async.bulk.tensor.2d.shared::cluster.global.tile.mbarrier::complete_tx::bytes"
        " [$0], [$1, {$2, $3}], [$4];",
        "r,l,r,r,r",
        loc=loc,
        ip=ip,
    )


@_dep8_dsl_user_op
def _dep8_prefetch_tensormap(desc: Int64, *, loc=None, ip=None):
    _dep8_asm(
        None,
        [Int64(desc).ir_value(loc=loc, ip=ip)],
        "prefetch.tensormap [$0];",
        "l",
        loc=loc,
        ip=ip,
    )


@_dep8_dsl_user_op
def _dep8_map_shared_rank(smem_ptr, peer: Int32, *, loc=None, ip=None) -> Int32:
    return Int32(
        _dep8_llvm.inline_asm(
            _dep8_T.i32(),
            [smem_ptr.toint(loc=loc, ip=ip).ir_value(), Int32(peer).ir_value()],
            "mapa.shared::cluster.u32 $0, $1, $2;",
            "=r,r,r",
            has_side_effects=False,
            is_align_stack=False,
            asm_dialect=_dep8_llvm.AsmDialect.AD_ATT,
        )
    )


@_dep8_dsl_user_op
def _dep8_store_shared_remote_v4(
    v0, v1, v2, v3, smem_ptr, mbar_ptr, peer: Int32, *, loc=None, ip=None
):
    _dep8_llvm.inline_asm(
        None,
        [
            _dep8_map_shared_rank(smem_ptr, peer, loc=loc, ip=ip).ir_value(),
            v0.bitcast(Int32).ir_value(loc=loc, ip=ip),
            v1.bitcast(Int32).ir_value(loc=loc, ip=ip),
            v2.bitcast(Int32).ir_value(loc=loc, ip=ip),
            v3.bitcast(Int32).ir_value(loc=loc, ip=ip),
            _dep8_map_shared_rank(mbar_ptr, peer, loc=loc, ip=ip).ir_value(),
        ],
        "st.async.shared::cluster.mbarrier::complete_tx::bytes.v4.b32 [$0], {$1, $2, $3, $4}, [$5];",
        "r,r,r,r,r,r",
        has_side_effects=True,
        is_align_stack=False,
        asm_dialect=_dep8_llvm.AsmDialect.AD_ATT,
    )


class _Dep8RowKDenseGemmKernel:
    epilog_threads_ = _DEP8_EPI_THREADS

    def __init__(
        self, *, mma_m: int, mma_n: int, split: int, stages: int, rows_box: int, use_pdl: bool
    ):
        self.acc_dtype = cutlass.Float32
        self.cta_m = mma_m
        self.cta_n = mma_n
        self.cta_k = _DEP8_CTA_K
        self.split = split
        self.num_ab_stage = stages
        self.rows_box = rows_box
        self.use_pdl = use_pdl
        self.threads_per_cta = 256
        self.mma_tiler_mn = (mma_m, mma_n)
        self.cta_group = _dep8_tcgen05.CtaGroup.ONE
        self.tma_op = _dep8_cute_ext.OperationTypeEnum.SM90_TMA_LOAD
        vpt = (mma_m * mma_n) // _DEP8_EPI_THREADS
        if vpt % 4:
            raise ValueError("values per epilogue thread must be a multiple of 4")
        self.mailbox_elements = (split - 1) * _DEP8_EPI_THREADS * vpt
        self.expected_transaction_bytes = self.mailbox_elements * 4
        self.launch_smem = _dep8_launch_smem(mma_m, mma_n, split, stages)

    @cute.experimental.jit
    def __call__(
        self,
        a: cute.Tensor,
        b: cute.Tensor,
        c: cute.Tensor,
        desc: Int64,
        num_ctas: Int32,
        stream: _dep8_cuda.CUstream,
    ):
        self.kernel(a, b, c, desc).launch(
            grid=(num_ctas, 1, 1),
            block=(self.threads_per_cta, 1, 1),
            cluster=(self.split, 1, 1),
            smem=cute.Int64(self.launch_smem),
            stream=stream,
            use_pdl=self.use_pdl,
        )

    @cute.experimental.kernel
    def kernel(self, mA: cute.Tensor, mB: cute.Tensor, mC: cute.Tensor, desc: Int64):
        stages = self.num_ab_stage
        if cute.arch.thread_idx()[0] == 0:
            _dep8_prefetch_tensormap(desc)
        ab_dtype = mA.element_type
        tiled_mma = _dep8_sm100.make_trivial_tiled_mma(
            ab_dtype,
            ab_dtype,
            _dep8_utils.LayoutEnum.from_tensor(mA).mma_major_mode(),
            _dep8_utils.LayoutEnum.from_tensor(mB).mma_major_mode(),
            self.acc_dtype,
            self.cta_group,
            self.mma_tiler_mn,
        )
        mnk_tiler = (self.cta_m, self.cta_n, self.cta_k)
        bid = cute.arch.block_idx()[0]
        num_clusters = cute.arch.grid_dim()[0] // self.split
        cluster = bid // self.split
        rank = cute.arch.make_warp_uniform(cute.arch.block_idx_in_cluster())
        warp_idx = cute.arch.make_warp_uniform(cute.arch.warp_idx())

        sA = _dep8_cute_ext.allocate(
            ab_dtype,
            cute.AddressSpace.smem,
            _dep8_sm100.make_smem_layout_a(tiled_mma, mnk_tiler, ab_dtype, stages),
            alignment=1024,
        )
        sB = _dep8_cute_ext.allocate(
            ab_dtype,
            cute.AddressSpace.smem,
            _dep8_sm100.make_smem_layout_b(tiled_mma, mnk_tiler, ab_dtype, stages),
            alignment=1024,
        )
        acc_layout = _dep8_cute_ext.make_tmem_layout_acc(tiled_mma, self.mma_tiler_mn, acc_stage=1)
        bar_full = _dep8_cute_ext.allocate(
            cutlass.Int64, cute.AddressSpace.smem, cute.make_layout(stages), alignment=8
        ).iterator
        bar_empty = _dep8_cute_ext.allocate(
            cutlass.Int64, cute.AddressSpace.smem, cute.make_layout(stages), alignment=8
        ).iterator
        bar_mma_epilog = _dep8_cute_ext.allocate(
            cutlass.Int64, cute.AddressSpace.smem, cute.make_layout(1), alignment=8
        ).iterator
        bar_tmem = _dep8_cute_ext.allocate(
            cutlass.Int64, cute.AddressSpace.smem, cute.make_layout(1), alignment=8
        ).iterator
        tmem_base_ptr = _dep8_cute_ext.allocate(
            cutlass.Int32, cute.AddressSpace.smem, cute.make_layout(1), alignment=4
        ).iterator
        if cutlass.const_expr(self.split > 1):
            mailbox = _dep8_cute_ext.allocate(
                cutlass.Float32,
                cute.AddressSpace.smem,
                cute.make_layout(self.mailbox_elements),
                alignment=128,
            )
            bar_reduce = _dep8_cute_ext.allocate(
                cutlass.Int64, cute.AddressSpace.smem, cute.make_layout(1), alignment=8
            ).iterator
        else:
            mailbox = sA
            bar_reduce = bar_mma_epilog

        if warp_idx == 0:
            with cute.arch.elect_one():
                for i in range(stages):
                    cute.arch.mbarrier_init(bar_full + i, 2)
                    cute.arch.mbarrier_init(bar_empty + i, 1)
                cute.arch.mbarrier_init(bar_mma_epilog, 1)
                cute.arch.mbarrier_init(bar_tmem, 32 + _DEP8_EPI_THREADS)
                if cutlass.const_expr(self.split > 1):
                    cute.arch.mbarrier_init(bar_reduce, 1)
        cute.arch.mbarrier_init_fence()
        if cutlass.const_expr(self.split > 1):
            cute.arch.cluster_arrive_relaxed()
        else:
            cute.arch.barrier()

        n_rows = cute.size(mA, mode=[0])
        kb_total = cute.size(mA, mode=[1]) // self.cta_k
        r0 = (cluster * n_rows) // num_clusters
        r1 = ((cluster + 1) * n_rows) // num_clusters
        k_begin = (rank * kb_total) // self.split
        k_count = ((rank + 1) * kb_total) // self.split - k_begin

        if cutlass.const_expr(self.split > 1):
            cute.arch.cluster_wait()

        if warp_idx == 0:
            self.dma_a(bar_full, bar_empty, sA, desc, r0, k_begin, k_count)
        elif warp_idx == 1:
            self.dma_b(
                bar_full,
                bar_empty,
                mB,
                sB,
                _dep8_cute_ext.get_cta_v_map_ab(mB, mnk_tiler, tiled_mma, "B"),
                k_begin,
                k_count,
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
                k_count,
            )
        elif warp_idx >= 4:
            self.epilog(
                bar_mma_epilog,
                bar_tmem,
                tmem_base_ptr,
                acc_layout,
                mC,
                r0,
                r1 - r0,
                cute.arch.thread_idx()[0] - 128,
                mC.element_type,
                _dep8_utils.LayoutEnum.from_tensor(mC),
                mailbox,
                bar_reduce,
                rank,
            )

    @cute.experimental.jit
    def dma_a(
        self,
        bar_full,
        bar_empty,
        sA: cute.Tensor,
        desc: Int64,
        r0: Int32,
        k_begin: Int32,
        k_count: Int32,
    ):
        stages = self.num_ab_stage
        stage_bytes = self.cta_m * self.cta_k * 2
        sa_base = _dep8_smem_u32(sA.iterator)
        for kt in cutlass.range(k_count, unroll=1):
            stage = kt % stages
            cute.arch.mbarrier_wait(bar_empty + stage, ((kt // stages) & 1) ^ 1)
            with cute.arch.elect_one():
                cute.arch.mbarrier_arrive_and_expect_tx(
                    bar_full + stage, self.rows_box * self.cta_k * 2
                )
                _dep8_tma_load_2d(
                    sa_base + stage * stage_bytes,
                    desc,
                    (k_begin + kt) * self.cta_k,
                    r0,
                    _dep8_smem_u32(bar_full + stage),
                )
        if cutlass.const_expr(self.use_pdl):
            cute.arch.griddepcontrol_launch_dependents()
        self._drain(bar_empty, k_count)

    @cute.experimental.jit
    def dma_b(
        self,
        bar_full,
        bar_empty,
        mB: cute.Tensor,
        sB: cute.Tensor,
        cta_v_map: cute.Layout,
        k_begin: Int32,
        k_count: Int32,
    ):
        stages = self.num_ab_stage
        if cutlass.const_expr(self.use_pdl):
            cute.arch.griddepcontrol_wait()
        g_tile = cute.local_tile(mB, (self.cta_n, self.cta_k), (0, None, 0))
        for kt in cutlass.range(k_count, unroll=1):
            stage = kt % stages
            cute.arch.mbarrier_wait(bar_empty + stage, ((kt // stages) & 1) ^ 1)
            with cute.arch.elect_one():
                cute.arch.mbarrier_arrive_and_expect_tx(
                    bar_full + stage,
                    cute.size_in_bytes(
                        sB.element_type, cute.slice_(sB.layout, (None, None, None, 0))
                    ),
                )
            _dep8_cute_ext.tma_load(
                g_tile[None, None, k_begin + kt],
                sB[None, None, None, stage],
                (bar_full + stage).value,
                cta_v_map=cta_v_map,
                tma_operation_type=self.tma_op,
                update_expect_tx=False,
            )
        self._drain(bar_empty, k_count)

    @cute.experimental.jit
    def _drain(self, bar_empty, count: Int32):
        stages = self.num_ab_stage
        for tail in cutlass.range(stages, unroll=1):
            idx = count + tail
            cute.arch.mbarrier_wait(bar_empty + idx % stages, ((idx // stages) & 1) ^ 1)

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
        k_count: Int32,
    ):
        stages = self.num_ab_stage
        cute.arch.alloc_tmem(_DEP8_TMEM_COLS, tmem_base_ptr, is_two_cta=False)
        cute.arch.mbarrier_arrive(bar_tmem)
        cute.arch.relinquish_tmem_alloc_permit(is_two_cta=False)
        tmem_ptr = cute.arch.retrieve_tmem_ptr(self.acc_dtype, 16, tmem_base_ptr)
        accumulator = cute.make_tensor(tmem_ptr, acc_layout)[None, None, None, 0]
        mma_atom = cute.make_mma_atom(tiled_mma.op)
        for kt in cutlass.range(k_count, unroll=1):
            stage = kt % stages
            cute.arch.mbarrier_wait(bar_full + stage, (kt // stages) & 1)
            for k_block in range(mma_inst_tile_k):
                if k_block == 0:
                    mma_atom.set(_dep8_tcgen05.Field.ACCUMULATE, kt != 0)
                else:
                    mma_atom.set(_dep8_tcgen05.Field.ACCUMULATE, True)
                _dep8_cute_ext.dot(
                    mma_atom,
                    cute.append_ones(sA[None, None, k_block, stage], up_to_rank=3),
                    cute.append_ones(sB[None, None, k_block, stage], up_to_rank=3),
                    accumulator,
                )
            with cute.arch.elect_one():
                _dep8_tcgen05.commit(bar_empty + stage, None, self.cta_group)
        with cute.arch.elect_one():
            _dep8_tcgen05.commit(bar_mma_epilog, None, self.cta_group)
        cute.arch.mbarrier_arrive(bar_tmem)
        cute.arch.mbarrier_wait(bar_tmem, 1)
        cute.arch.dealloc_tmem(tmem_ptr, _DEP8_TMEM_COLS, is_two_cta=False)

    @cute.experimental.jit
    def epilog(
        self,
        bar_mma_epilog,
        bar_tmem,
        tmem_base_ptr,
        acc_layout: cutlass.Constexpr,
        mC: cute.Tensor,
        r0: Int32,
        rows: Int32,
        epi_tid: Int32,
        c_dtype: cutlass.Constexpr,
        d_layout: cutlass.Constexpr,
        mailbox,
        bar_reduce,
        split_rank: Int32,
    ):
        cute.arch.mbarrier_arrive(bar_tmem)
        cute.arch.mbarrier_wait(bar_tmem, 0)
        acc_view = cute.make_tensor(
            cute.arch.retrieve_tmem_ptr(self.acc_dtype, 16, tmem_base_ptr), acc_layout
        )[((None, None), 0, 0, 0)]
        epi_tile = (self.cta_m, self.cta_n)
        tiled_copy_t2r = cute.nvgpu.tcgen05.make_tmem_copy(
            _dep8_sm100.get_tmem_load_op(
                (self.cta_m, self.cta_n, self.cta_k),
                d_layout,
                c_dtype,
                self.acc_dtype,
                epi_tile,
                False,
            ),
            acc_view,
        )
        # This cluster's rows of C only (stores at rows >= `rows` are predicated off).
        gC_rows = _dep8_cute_ext.predicated_tensor_origin(
            cute.make_tensor(
                mC.iterator + r0,
                cute.make_layout(
                    (rows, cute.size(mC, mode=[1]), 1), stride=(1, cute.size(mC, mode=[0]), 0)
                ),
            )
        )
        gD_epi = cute.flat_divide(cute.local_tile(gC_rows, epi_tile, (0, 0, 0)), epi_tile)
        rmem_layout = _dep8_cute_ext.make_t2r_rmem_layout(tiled_copy_t2r, gD_epi, epi_tid)
        rAcc = _dep8_cute_ext.allocate(
            self.acc_dtype, cute.AddressSpace.rmem, rmem_layout, alignment=32
        )
        rD = _dep8_cute_ext.allocate(c_dtype, cute.AddressSpace.rmem, rmem_layout, alignment=32)
        thr_t2r = tiled_copy_t2r.get_slice(epi_tid)

        cute.arch.mbarrier_wait(bar_mma_epilog, 0)
        _dep8_cute_ext.partition_and_copy(thr_t2r, acc_view, rAcc)
        cute.arch.fence_view_async_tmem_load()
        cute.arch.mbarrier_arrive(bar_tmem)

        if cutlass.const_expr(self.split > 1):
            values_per_thread = cutlass.const_expr(cute.size(rmem_layout))
            values_per_peer = cutlass.const_expr(self.epilog_threads_ * values_per_thread)
            if split_rank != _DEP8_OWNER_RANK:
                for value_idx in cutlass.range_constexpr(0, values_per_thread, 4):
                    _dep8_store_shared_remote_v4(
                        rAcc[value_idx],
                        rAcc[value_idx + 1],
                        rAcc[value_idx + 2],
                        rAcc[value_idx + 3],
                        mailbox.iterator
                        + (split_rank - Int32(1)) * values_per_peer
                        + epi_tid * values_per_thread
                        + value_idx,
                        bar_reduce,
                        Int32(_DEP8_OWNER_RANK),
                    )
            else:
                if epi_tid == 0:
                    cute.arch.mbarrier_arrive_and_expect_tx(
                        bar_reduce, self.expected_transaction_bytes
                    )
                cute.arch.mbarrier_wait(bar_reduce, 0)
                for peer in cutlass.range_constexpr(self.split - 1):
                    for value_idx in cutlass.range_constexpr(values_per_thread):
                        rAcc[value_idx] = (
                            rAcc[value_idx]
                            + mailbox[
                                peer * values_per_peer + epi_tid * values_per_thread + value_idx
                            ]
                        )

        if split_rank == _DEP8_OWNER_RANK:
            if cutlass.const_expr(self.use_pdl):
                cute.arch.griddepcontrol_wait()
            rD.store(rAcc.load().to(c_dtype))
            _dep8_cute_ext.partition_and_copy(thr_t2r, rD, gD_epi[None, None, 0, 0])


@cute.experimental.jit
def _dep8_launch(
    gemm_op: cutlass.Constexpr,
    a: cute.Tensor,
    b: cute.Tensor,
    c: cute.Tensor,
    desc: Int64,
    num_ctas: Int32,
    stream: _dep8_cuda.CUstream,
):
    gemm_op(
        cute.make_tensor(a.iterator, cute.select(a.layout, mode=[1, 2, 0])),
        cute.make_tensor(b.iterator, cute.select(b.layout, mode=[2, 1, 0])),
        cute.make_tensor(c.iterator, cute.select(c.layout, mode=[1, 2, 0])),
        desc,
        num_ctas,
        stream,
    )


def _dep8_dyn(tensor, leading_dim: int, assumed_align: int = 32):
    return _dep8_from_dlpack(tensor, assumed_align=assumed_align).mark_layout_dynamic(
        leading_dim=leading_dim
    )


def _dep8_leading_dim(tensor) -> int:
    for dim, stride in enumerate(tensor.stride()[1:], start=1):
        if stride == 1:
            return dim
    raise ValueError("tensor has no stride-1 dimension")


def _dep8_layout_tensor(shape, dtype, leading_dim):
    perm = [d for d in range(len(shape)) if d != leading_dim] + [leading_dim]
    return torch.empty(tuple(shape[d] for d in perm), dtype=dtype, device="cuda").permute(
        [perm.index(d) for d in range(len(shape))]
    )


def _dep8_swap(a, b, out):
    a_s = b.unsqueeze(0).transpose(-2, -1)  # W   [1, N, K]
    b_s = a.unsqueeze(0).transpose(-2, -1)  # x^T [1, K, M]
    c_s = out.unsqueeze(0).transpose(-2, -1)  # y^T [1, N, M]
    lds = tuple(_dep8_leading_dim(t) for t in (a_s, b_s, c_s))
    return tuple(_dep8_dyn(t, ld) for t, ld in zip((a_s, b_s, c_s), lds)), lds


@functools.lru_cache(maxsize=None)
def _dep8_compiled(
    dtype, mma_m: int, mma_n: int, split: int, stages: int, rows_box: int, use_pdl: bool, lds: tuple
):
    kern = _Dep8RowKDenseGemmKernel(
        mma_m=mma_m, mma_n=mma_n, split=split, stages=stages, rows_box=rows_box, use_pdl=use_pdl
    )
    m, n, k = 64, 8, 128
    reps = tuple(
        _dep8_dyn(_dep8_layout_tensor(shape, dtype, ld), ld)
        for shape, ld in (((1, n, k), lds[0]), ((1, k, m), lds[1]), ((1, n, m), lds[2]))
    )
    stream = _dep8_cuda.CUstream(torch.cuda.current_stream().cuda_stream)
    return _dep8_cute_ext.compile(_dep8_launch, kern, *reps, Int64(0), Int32(split), stream)


# Tensor maps: one 128-byte map per (weight tensor, box height), encoded on the host, copied to the
# device once and never modified or freed (so no stale tensormap-cache entry can exist for its address;
# the kernel only prefetches it). Created outside CUDA-graph capture; a capture-time miss falls back to
# cuBLAS for that call.
_DEP8_DESC_CACHE: dict = {}
_DEP8_DESC_STORE: list = []


def _dep8_desc_key(w: torch.Tensor, rows_box: int) -> tuple:
    return (w.device.index, w.data_ptr(), tuple(w.shape), tuple(w.stride()), w.dtype, rows_box)


def _dep8_encode_weight_tmap(w: torch.Tensor, rows_box: int) -> bytes:
    n, k = w.shape
    err, tmap = _dep8_cuda.cuTensorMapEncodeTiled(
        _dep8_cuda.CUtensorMapDataType.CU_TENSOR_MAP_DATA_TYPE_BFLOAT16,
        _dep8_cuda.cuuint32_t(2),
        w.data_ptr(),
        [_dep8_cuda.cuuint64_t(k), _dep8_cuda.cuuint64_t(n)],
        [_dep8_cuda.cuuint64_t(w.stride(0) * w.element_size())],
        [_dep8_cuda.cuuint32_t(_DEP8_CTA_K), _dep8_cuda.cuuint32_t(rows_box)],
        [_dep8_cuda.cuuint32_t(1), _dep8_cuda.cuuint32_t(1)],
        _dep8_cuda.CUtensorMapInterleave.CU_TENSOR_MAP_INTERLEAVE_NONE,
        _dep8_cuda.CUtensorMapSwizzle.CU_TENSOR_MAP_SWIZZLE_128B,
        _dep8_cuda.CUtensorMapL2promotion.CU_TENSOR_MAP_L2_PROMOTION_L2_256B,
        _dep8_cuda.CUtensorMapFloatOOBfill.CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE,
    )
    if err != _dep8_cuda.CUresult.CUDA_SUCCESS:
        raise RuntimeError(f"cuTensorMapEncodeTiled failed: {err}")
    return _dep8_ctypes.string_at(tmap.getPtr(), 128)


def _dep8_ensure_descs(w: torch.Tensor, sms: int) -> None:
    """Create the tensor maps of every candidate geometry of ``w`` (eager only)."""
    for split in (1, 2):
        _, rows_box, _ = _dep8_geometry(w.shape[0], sms, split)
        key = _dep8_desc_key(w, rows_box)
        if key in _DEP8_DESC_CACHE or rows_box > 128:
            continue
        raw = _dep8_encode_weight_tmap(w, rows_box)
        buf = torch.frombuffer(bytearray(raw), dtype=torch.uint8).to(w.device)
        torch.cuda.synchronize(w.device)
        _DEP8_DESC_STORE.append(buf)
        _DEP8_DESC_CACHE[key] = buf.data_ptr()
