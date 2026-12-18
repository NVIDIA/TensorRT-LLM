# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
# ruff: noqa: E402
"""The DFlash 2 drafter's block-convolution ``prepare`` as one launch: the coefficient projection GEMM with the
prepare-side convolution folded into its epilogue.

``DFlash2BlockConv.prepare(x)`` runs ``delta = x @ W^T`` (``W [2 * taps * groups, hidden]``, viewed ``[T, 2 sides,
taps, groups]``), then ``dflash2_block_conv`` of ``x`` with the side-0 coefficients, and hands the side-1
coefficients to ``finish``. Here the GEMM is ``mk_wide_gemm``'s cluster split-K kernel at the served split_k (each
coefficient is the served GEMM's bits: a value depends only on split_k's K slices and their order), on ``W`` with its
side-0 rows reordered so that each 64-row tile holds both taps of 32 groups: rows ``64 j .. 64 j + 31`` are tap 0 of
groups ``32 j ..``, rows ``64 j + 32 ..`` tap 1 of the same groups (``permute_weight``). A side-0 tile's reduce-scatter
owner rounds its token chunk of coefficients to BF16, stages it in shared memory and computes the convolution of those
32 groups' 512 channels for those tokens with ``dflash2_block_conv``'s statements (coefficient ``base + delta``, each
tap product, the position mask product and the running sum rounded to BF16 where that kernel rounds), so ``y`` is
bitwise ``dflash2_block_conv``'s. Side-1 tiles store their coefficients as the served GEMM does (unpermuted columns
``1024 ..``); side-0 coefficients are not stored.
"""

from __future__ import annotations

import functools

import cuda.bindings.driver as _cuda
import cutlass
import cutlass.cute as cute
import cutlass.utils as utils
import cutlass.utils.blackwell_helpers as sm100_utils
import torch as _torch
from cutlass import Int32
from cutlass._mlir.dialects import llvm
from cutlass.cute import experimental as cute_ext
from cutlass.cutlass_dsl import T, dsl_user_op

from . import mk_wide_gemm as _wg

#: The drafter's geometry: hidden 8192, two taps, 16 channels per coefficient group (512 groups), two sides.
HIDDEN, TAPS, GROUP = 8192, 2, 16
GROUPS = HIDDEN // GROUP
#: Weight rows per tile and the side-0 tiles (both taps of 32 groups each).
TILE_M = 64
SIDE0_TILES = TAPS * GROUPS // TILE_M


def permute_weight(w: _torch.Tensor) -> _torch.Tensor:
    """``kernel_projection.weight [2 * TAPS * GROUPS, HIDDEN]`` with its side-0 rows tile-interleaved by tap."""
    side0 = w[: TAPS * GROUPS].view(
        TAPS, SIDE0_TILES, TILE_M // TAPS, HIDDEN
    )  # [tap, tile, group in tile, K]
    side0 = side0.permute(1, 0, 2, 3).reshape(TAPS * GROUPS, HIDDEN)  # [tile, tap, group in tile]
    return _torch.cat([side0, w[TAPS * GROUPS :]], dim=0).contiguous()


@dsl_user_op
def _rnd(x, *, loc=None, ip=None):
    """``x`` rounded to BF16 (nearest-even) and widened back to FP32, opaque to the compiler."""
    return cutlass.Float32(
        llvm.inline_asm(
            T.f32(),
            [x.ir_value(loc=loc, ip=ip)],
            "{ .reg .b16 r; cvt.rn.bf16.f32 r, $1; cvt.f32.bf16 $0, r; }",
            "=f,f",
            has_side_effects=False,
            is_align_stack=False,
            asm_dialect=llvm.AsmDialect.AD_ATT,
        )
    )


@dsl_user_op
def _ldg_v2(addr, *, loc=None, ip=None):
    """Two 32-bit words (four BF16) from global memory at ``addr`` (8-byte aligned)."""
    res = llvm.inline_asm(
        llvm.StructType.get_literal([T.i32(), T.i32()]),
        [cutlass.Int64(addr).ir_value(loc=loc, ip=ip)],
        "ld.global.v2.b32 {$0, $1}, [$2];",
        "=r,=r,l",
        has_side_effects=True,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
    )
    return [Int32(llvm.extractvalue(T.i32(), res, [i], loc=loc, ip=ip)) for i in range(2)]


@dsl_user_op
def _stg_v2(addr, a, b, *, loc=None, ip=None) -> None:
    llvm.inline_asm(
        None,
        [
            cutlass.Int64(addr).ir_value(loc=loc, ip=ip),
            a.ir_value(loc=loc, ip=ip),
            b.ir_value(loc=loc, ip=ip),
        ],
        "st.global.v2.b32 [$0], {$1, $2};",
        "l,r,r",
        has_side_effects=True,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
    )


@dsl_user_op
def _lds_f32(addr, *, loc=None, ip=None):
    return cutlass.Float32(
        llvm.inline_asm(
            T.f32(),
            [Int32(addr).ir_value(loc=loc, ip=ip)],
            "ld.shared.f32 $0, [$1];",
            "=f,r",
            has_side_effects=True,
            is_align_stack=False,
            asm_dialect=llvm.AsmDialect.AD_ATT,
        )
    )


@dsl_user_op
def _bf16_lo(w, *, loc=None, ip=None):
    """The low BF16 of a 32-bit word as FP32 (exact)."""
    return cutlass.Float32(
        llvm.inline_asm(
            T.f32(),
            [w.ir_value(loc=loc, ip=ip)],
            "shl.b32 $0, $1, 16;",
            "=f,r",
            has_side_effects=False,
            is_align_stack=False,
            asm_dialect=llvm.AsmDialect.AD_ATT,
        )
    )


@dsl_user_op
def _bf16_hi(w, *, loc=None, ip=None):
    """The high BF16 of a 32-bit word as FP32 (exact)."""
    return cutlass.Float32(
        llvm.inline_asm(
            T.f32(),
            [w.ir_value(loc=loc, ip=ip)],
            "and.b32 $0, $1, 0xffff0000;",
            "=f,r",
            has_side_effects=False,
            is_align_stack=False,
            asm_dialect=llvm.AsmDialect.AD_ATT,
        )
    )


@dsl_user_op
def _pack_bf16(lo, hi, *, loc=None, ip=None):
    """Two FP32 values already exact in BF16 packed into one 32-bit word (lo in the low half)."""
    return Int32(
        llvm.inline_asm(
            T.i32(),
            [lo.ir_value(loc=loc, ip=ip), hi.ir_value(loc=loc, ip=ip)],
            "{ .reg .b32 a, b; mov.b32 a, $1; mov.b32 b, $2; shr.b32 a, a, 16; and.b32 b, b, 0xffff0000; "
            "or.b32 $0, a, b; }",
            "=r,f,f",
            has_side_effects=False,
            is_align_stack=False,
            asm_dialect=llvm.AsmDialect.AD_ATT,
        )
    )


class ConvCoefGemmKernel(_wg.WideGemmKernel):
    def __init__(self, *, tactic: _wg.WideTactic, use_pdl: bool, block_size: int) -> None:
        super().__init__(tactic=tactic, use_pdl=use_pdl)
        if not (
            tactic.mma_m == TILE_M
            and tactic.split_k > 1
            and tactic.cx == 1
            and not tactic.alias
            and tactic.xmode == 0
        ):
            raise ValueError(
                f"conv-coef GEMM tactic {tactic}: 64-row tiles, split-K, no multicast / alias, st.async"
            )
        self.block_size = block_size

    @cute.experimental.jit
    def __call__(
        self,
        a: cute.Tensor,
        b: cute.Tensor,
        c: cute.Tensor,
        base: cute.Tensor,
        y: cute.Tensor,
        stream: _cuda.CUstream,
    ):
        m_tiles = cute.ceil_div(c.layout.shape[0], self.cta_m)
        self.kernel(a, b, c, base, y).launch(
            grid=(
                m_tiles,
                cute.ceil_div(c.layout.shape[1], self.cta_n) * self.split_k,
                c.layout.shape[2],
            ),
            block=(256, 1, 1),
            cluster=(1, self.split_k, 1),
            smem=cute.Int64(self.launch_smem),
            stream=stream,
            use_pdl=self.use_pdl,
        )

    @cute.experimental.kernel
    def kernel(
        self, mA: cute.Tensor, mB: cute.Tensor, mC: cute.Tensor, mBase: cute.Tensor, mY: cute.Tensor
    ):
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
        rank = cute.arch.make_warp_uniform(cid[1])
        n_idx = bidy // self.split_k
        warp_idx = cute.arch.make_warp_uniform(cute.arch.warp_idx())
        sA = cute_ext.allocate(
            ab_dtype,
            cute.AddressSpace.smem,
            sm100_utils.make_smem_layout_a(tiled_mma, mnk_tiler, ab_dtype, stages),
            alignment=_wg._AB_BUFFER_ALIGN_BYTES,
        )
        sB = cute_ext.allocate(
            ab_dtype,
            cute.AddressSpace.smem,
            sm100_utils.make_smem_layout_b(tiled_mma, mnk_tiler, ab_dtype, stages),
            alignment=_wg._AB_BUFFER_ALIGN_BYTES,
        )
        acc_layout = cute_ext.make_tmem_layout_acc(tiled_mma, (self.cta_m, self.cta_n), acc_stage=1)

        def _bars(n):
            return cute_ext.allocate(
                cutlass.Int64,
                cute.AddressSpace.smem,
                cute.make_layout(n),
                alignment=_wg._MBARRIER_BYTES,
            ).iterator

        bar_full = _bars(stages)
        bar_empty = _bars(stages)
        bar_mma_epilog = _bars(1)
        bar_tmem = _bars(1)
        bar_reduce = _bars(1)
        tmem_base_ptr = cute_ext.allocate(
            cutlass.Int32, cute.AddressSpace.smem, cute.make_layout(1), alignment=4
        ).iterator
        mailbox_addr = cute_ext.allocate(
            cutlass.Float32,
            cute.AddressSpace.smem,
            cute.make_layout(self.mailbox_elems),
            alignment=_wg._MAILBOX_ALIGN_BYTES,
        ).iterator.toint()
        # this rank's token chunk of the tile's coefficients (BF16 values held in FP32), [64 rows][epi_cols tokens]
        # row-fastest
        sDelta = cute_ext.allocate(
            cutlass.Float32,
            cute.AddressSpace.smem,
            cute.make_layout((self.cta_m, self.epi_cols), stride=(1, self.cta_m)),
            alignment=16,
        )
        if warp_idx == 0:
            with cute.arch.elect_one():
                for i in range(stages):
                    cute.arch.mbarrier_init(bar_full + i, 2)
                    cute.arch.mbarrier_init(bar_empty + i, 1)
                cute.arch.mbarrier_init(bar_mma_epilog, 1)
                cute.arch.mbarrier_init(bar_tmem, 160)
                cute.arch.mbarrier_init(bar_reduce, 1)
        cute.arch.mbarrier_init_fence()
        cute.arch.cluster_arrive_relaxed()
        cute.arch.cluster_wait()
        k_tiles = cute.size(mA, mode=[1]) // self.cta_k // self.split_k
        k_start = rank * k_tiles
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
        elif warp_idx >= 4:
            self.conv_epilog(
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
                bidx,
                n_idx,
                mB,
                mBase,
                mY,
                sDelta,
            )

    @cute.experimental.jit
    def conv_epilog(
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
        bidx: cutlass.Int32,
        n_idx: cutlass.Int32,
        mB: cute.Tensor,
        mBase: cute.Tensor,
        mY: cute.Tensor,
        sDelta: cute.Tensor,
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
        group_elems = cutlass.const_expr(_wg._EPI_THREADS * vpt)
        # the convolution reads x, the previous kernel's output: this warp's own dependency wait
        if cutlass.const_expr(self.use_pdl):
            cute.arch.griddepcontrol_wait()
        # side-0 tiles: the convolution's operands (x rows t and t - 1, the base taps) do not depend on this kernel's
        # result: load them now, under the main loop
        ntok = mB.layout.shape[0]
        x_base = cutlass.Int64(mB.iterator.toint())
        b_base = cutlass.Int64(mBase.iterator.toint())
        ch0 = bidx * (TILE_M // TAPS) * GROUP + epi_tid * 4
        side0 = bidx < SIDE0_TILES
        bw0 = _ldg_v2(b_base + cutlass.Int64(cutlass.select_(side0, ch0, Int32(0)) * 2))
        bw1 = _ldg_v2(b_base + cutlass.Int64((HIDDEN + cutlass.select_(side0, ch0, Int32(0))) * 2))
        xws = []
        sws = []
        for tok in cutlass.range_constexpr(self.epi_cols):
            t = n_idx * self.cta_n + rank * self.epi_cols + tok
            tc = cutlass.min(t, ntok - 1)
            tp = cutlass.max(tc - 1, Int32(0))
            cc = cutlass.select_(side0, ch0, Int32(0))
            xws.append(_ldg_v2(x_base + cutlass.Int64((tc * HIDDEN + cc) * 2)))
            sws.append(_ldg_v2(x_base + cutlass.Int64((tp * HIDDEN + cc) * 2)))

        cute.arch.mbarrier_wait(bar_mma_epilog, 0)
        if epi_tid == 0:
            cute.arch.mbarrier_arrive_and_expect_tx(
                bar_reduce, self.mailbox_elems * _wg._FP32_BYTES
            )
        bar_reduce_addr = bar_reduce.toint()
        for i in cutlass.range_constexpr(1, self.split_k):
            c = (rank + i) % self.split_k
            cute_ext.partition_and_copy(thr_t2r, acc_epi[None, None, 0, c], rAcc)
            j = rank - cutlass.select_(rank > c, Int32(1), Int32(0))
            for v in cutlass.range_constexpr(0, vpt, 4):
                slot = j * group_elems + (v // 4) * (_wg._EPI_THREADS * 4) + epi_tid * 4
                _wg._st_async_v4(
                    rAcc[v],
                    rAcc[v + 1],
                    rAcc[v + 2],
                    rAcc[v + 3],
                    mailbox_addr + slot * _wg._FP32_BYTES,
                    bar_reduce_addr,
                    c,
                )
        cute_ext.partition_and_copy(thr_t2r, acc_epi[None, None, 0, rank], rAcc)
        cute.arch.fence_view_async_tmem_load()
        cute.arch.mbarrier_arrive(bar_tmem)
        cute.arch.mbarrier_wait(bar_reduce, 0)
        for v in cutlass.range_constexpr(0, vpt, 4):
            base = (v // 4) * (_wg._EPI_THREADS * 4) + epi_tid * 4
            acc = [rAcc[v], rAcc[v + 1], rAcc[v + 2], rAcc[v + 3]]
            own = [rAcc[v], rAcc[v + 1], rAcc[v + 2], rAcc[v + 3]]
            for r in cutlass.range_constexpr(self.split_k):
                jr = cutlass.min(
                    Int32(r) - cutlass.select_(Int32(r) > rank, Int32(1), Int32(0)),
                    Int32(self.split_k - 2),
                )
                peer_vals = _wg._ld_shared_v4(
                    mailbox_addr + (jr * group_elems + base) * _wg._FP32_BYTES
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
        if bidx >= SIDE0_TILES:
            cute_ext.partition_and_copy(thr_t2r, rD, gD_epi[None, None, 0, rank])
        else:
            # side 0: stage the chunk's BF16 coefficients, then the convolution of the tile's 32 groups
            rDf = cute_ext.allocate(
                cutlass.Float32, cute.AddressSpace.rmem, rmem_layout, alignment=32
            )
            rDf.store(rD.load().to(cutlass.Float32))
            cute_ext.partition_and_copy(thr_t2r, rDf, sDelta)
            cute.arch.barrier(barrier_id=1, number_of_threads=_wg._EPI_THREADS)
            s_base = sDelta.iterator.toint()
            y_base = cutlass.Int64(mY.iterator.toint())
            g_loc = epi_tid // 4  # 4 threads per group, 4 channels each
            b0 = [_bf16_lo(bw0[0]), _bf16_hi(bw0[0]), _bf16_lo(bw0[1]), _bf16_hi(bw0[1])]
            b1 = [_bf16_lo(bw1[0]), _bf16_hi(bw1[0]), _bf16_lo(bw1[1]), _bf16_hi(bw1[1])]
            for tok in cutlass.range_constexpr(self.epi_cols):
                t = n_idx * self.cta_n + rank * self.epi_cols + tok
                if t < ntok:
                    d0 = _lds_f32(s_base + (tok * self.cta_m + g_loc) * 4)
                    d1 = _lds_f32(s_base + (tok * self.cta_m + TILE_M // TAPS + g_loc) * 4)
                    keep = cutlass.select_(
                        t % self.block_size >= 1, cutlass.Float32(1.0), cutlass.Float32(0.0)
                    )
                    # x rows t and t - 1 (row 0 read itself; its shifted operand is F.pad's zero below)
                    xw = xws[tok]
                    sw = sws[tok]
                    xv = [_bf16_lo(xw[0]), _bf16_hi(xw[0]), _bf16_lo(xw[1]), _bf16_hi(xw[1])]
                    sv = [_bf16_lo(sw[0]), _bf16_hi(sw[0]), _bf16_lo(sw[1]), _bf16_hi(sw[1])]
                    out = []
                    for q in cutlass.range_constexpr(4):
                        # F.pad's zero row before the first: the shifted operand is 0 there
                        xs = cutlass.select_(t >= 1, sv[q], cutlass.Float32(0.0))
                        coef0 = _rnd(b0[q] + d0)
                        acc0 = _rnd(coef0 * xv[q])
                        coef1 = _rnd(b1[q] + d1)
                        term = _rnd(coef1 * xs)
                        term = _rnd(term * keep)
                        out.append(_rnd(acc0 + term))
                    _stg_v2(
                        y_base + cutlass.Int64((t * HIDDEN + ch0) * 2),
                        _pack_bf16(out[0], out[1]),
                        _pack_bf16(out[2], out[3]),
                    )


@cute.experimental.jit
def _launch(
    gemm_op: cutlass.Constexpr,
    a: cute.Tensor,
    b: cute.Tensor,
    c: cute.Tensor,
    base: cute.Tensor,
    y: cute.Tensor,
    stream: _cuda.CUstream,
):
    gemm_op(
        cute.make_tensor(a.iterator, cute.select(a.layout, mode=[1, 2, 0])),
        cute.make_tensor(b.iterator, cute.select(b.layout, mode=[2, 1, 0])),
        cute.make_tensor(c.iterator, cute.select(c.layout, mode=[1, 2, 0])),
        base,
        y,
        stream,
    )


@functools.cache
def _compiled(tactic: _wg.WideTactic, use_pdl: bool, lds: tuple, block_size: int):
    kernel = ConvCoefGemmKernel(tactic=tactic, use_pdl=use_pdl, block_size=block_size)
    m, n, k = 2 * TAPS * GROUPS, 16, tactic.cta_k * tactic.split_k
    reps = tuple(
        _wg._dyn(_wg._repr_tensor(shape, _torch.bfloat16, ld), ld)
        for shape, ld in zip(((1, n, k), (1, k, m), (1, n, m)), lds)
    )
    base = _wg._dyn(_torch.empty(TAPS, HIDDEN, dtype=_torch.bfloat16, device="cuda"), 1)
    y = _wg._dyn(_torch.empty(n, HIDDEN, dtype=_torch.bfloat16, device="cuda"), 1)
    stream = _cuda.CUstream(_torch.cuda.current_stream().cuda_stream)
    return cute_ext.compile(_launch, kernel, *reps, base, y, stream)


def run_conv_coef(
    x, w_perm, base0, block_size: int, pdl: bool, tactic: _wg.WideTactic, delta=None, y=None
):
    """``(y, delta)``: ``y = dflash2_block_conv(x, side-0 coefficients, base0, block_size)`` and ``delta [T, 2048]``
    whose columns ``1024 ..`` are the side-1 coefficients (columns ``.. 1024`` are not written). ``w_perm`` is
    ``permute_weight(kernel_projection.weight)``; ``base0`` is ``base_kernel[0]`` ``[taps, hidden]``."""
    t, k = x.shape
    n = w_perm.shape[0]
    if k != HIDDEN or n != 2 * TAPS * GROUPS or base0.shape != (TAPS, HIDDEN):
        raise ValueError(
            f"conv-coef GEMM: x {tuple(x.shape)}, weight {tuple(w_perm.shape)}, base {tuple(base0.shape)}"
        )
    _wg.validate_tactic(tactic, t, n, k)
    if delta is None:
        delta = _torch.empty(t, n, dtype=x.dtype, device=x.device)
    if y is None:
        y = _torch.empty(t, HIDDEN, dtype=x.dtype, device=x.device)
    tensors, lds = _wg._swap(x, w_perm.t(), delta)
    fn = _compiled(tactic, pdl, lds, int(block_size))
    fn(
        *tensors,
        _wg._dyn(base0, 1),
        _wg._dyn(y, 1),
        _cuda.CUstream(_torch.cuda.current_stream(x.device).cuda_stream),
    )
    return y, delta


__all__ = ["permute_weight", "run_conv_coef", "SIDE0_TILES"]
