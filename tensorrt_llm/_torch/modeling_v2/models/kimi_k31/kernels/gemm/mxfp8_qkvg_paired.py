# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""SM103 paired-CTA MXFP8 projection with the token scales in K-tile-major order."""

from __future__ import annotations

import cuda.bindings.driver as cuda
import cutlass
import cutlass.cute as cute
import cutlass.utils as utils
import cutlass.utils.blackwell_helpers as sm100_utils
import cutlass.utils.blockscaled_layout as blockscaled_utils
from cutlass import Int32, Int64
from cutlass.cute.nvgpu import OperandMajorMode, cpasync, tcgen05
from cutlass.cutlass_dsl import T, dsl_user_op

from .mxfp8_lowm_gemm import (
    _EVICT_FIRST,
    CTA_K,
    MMA_M,
    SF_VEC,
    _asm,
    _griddepcontrol_launch_dependents,
    _griddepcontrol_wait,
    _iv,
    _lds_v4_b32,
    _s2t_partition_sf,
    _sf_blocks,
    _stg_v4_b32,
)


@dsl_user_op
def _pack_bf16(first, second, *, loc=None, ip=None):
    return Int32(
        _asm(
            T.i32(),
            [cutlass.Float32(v).ir_value(loc=loc, ip=ip) for v in (first, second)],
            "cvt.rn.bf16x2.f32 $0, $2, $1;",
            "=r,f,f",
            loc=loc,
            ip=ip,
        )
    )


@dsl_user_op
def _store_b32(address, value, *, loc=None, ip=None):
    _asm(
        None,
        [_iv(v, loc=loc, ip=ip) for v in (address, value)],
        "st.shared.b32 [$0], $1;",
        "r,r",
        loc=loc,
        ip=ip,
    )


@dsl_user_op
def _split_bf16(a, b, selector: cutlass.Constexpr, *, loc=None, ip=None):
    return Int32(
        _asm(
            T.i32(),
            [_iv(v, loc=loc, ip=ip) for v in (a, b)],
            f"prmt.b32 $0, $1, $2, {selector};",
            "=r,r,r",
            loc=loc,
            ip=ip,
        )
    )


class Mxfp8QkvgPairedGemmKernel:
    """Compute two adjacent 128-feature QKVG tiles with one paired block-scaled MMA.

    Each CTA contributes its own weights and half the activation tile. Their TMA loads,
    including the 1x32 scales, complete on the leader's stage barrier. The producer warps
    join the epilogue after their last TMA issue and drain disjoint 32-token TMEM stripes.
    """

    def __init__(self, n: int, k: int, token_tile: int, use_pdl: bool) -> None:
        if n <= 0 or n % (2 * MMA_M) or k <= 0 or k % CTA_K or token_tile not in (224, 256):
            raise ValueError(
                "Expected full 256-feature pairs, 128-value K tiles and a 224/256-token MMA"
            )
        self.n, self.k = n, k
        self.token_tile = token_tile
        self.scale_blocks = _sf_blocks(token_tile)
        self.stages = 7 if token_tile == 224 else 6
        self.use_pdl = use_pdl
        self.k_tiles = k // CTA_K
        # Tensor-map coordinates name scale atoms with a signed 32-bit index.
        if n // MMA_M * self.k_tiles > (1 << 31) - 1:
            raise ValueError("Weight scale atom count exceeds the TMA coordinate range")
        self.tile = (2 * MMA_M, token_tile, CTA_K)
        self.stage_bytes = 2 * (
            MMA_M * CTA_K + token_tile * CTA_K // 2 + (1 + self.scale_blocks) * 512
        )
        self.tmem_columns = 1 << (token_tile + 32 - 1).bit_length()

    @cute.jit
    def __call__(
        self,
        w: cute.Pointer,
        x: cute.Pointer,
        xs: cute.Pointer,
        ws: cute.Pointer,
        y: cute.Pointer,
        rows: Int32,
        stream: cuda.CUstream,
    ):
        n, k = self.n, self.k
        w_tensor = cute.make_tensor(w, cute.make_layout((n, k, 1), stride=(k, 1, n * k)))
        x_tensor = cute.make_tensor(
            x, cute.make_layout((rows, k, 1), stride=(k, 1, Int64(rows) * k))
        )
        mma = sm100_utils.make_blockscaled_trivial_tiled_mma(
            cutlass.Float8E4M3FN,
            cutlass.Float8E4M3FN,
            OperandMajorMode.K,
            OperandMajorMode.K,
            cutlass.Float8E8M0FNU,
            SF_VEC,
            tcgen05.CtaGroup.TWO,
            self.tile[:2],
        )
        weights = sm100_utils.make_smem_layout_a(mma, self.tile, cutlass.Float8E4M3FN, self.stages)
        activations = sm100_utils.make_smem_layout_b(
            mma, self.tile, cutlass.Float8E4M3FN, self.stages
        )
        weight_scales = blockscaled_utils.make_smem_layout_sfa(mma, self.tile, SF_VEC, self.stages)
        activation_scales = blockscaled_utils.make_smem_layout_sfb(
            mma, self.tile, SF_VEC, self.stages
        )
        cluster = cute.tiled_divide(cute.make_layout((2, 1, 1)), (mma.thr_id.shape,))
        op = cpasync.CopyBulkTensorTileG2SOp(tcgen05.CtaGroup.TWO)
        wt, wg = cute.nvgpu.make_tiled_tma_atom_A(
            op, w_tensor, cute.slice_(weights, (None, None, None, 0)), self.tile, mma, cluster.shape
        )
        xt, xg = cute.nvgpu.make_tiled_tma_atom_B(
            op,
            x_tensor,
            cute.slice_(activations, (None, None, None, 0)),
            self.tile,
            mma,
            cluster.shape,
        )
        # The packed four-byte scale words form contiguous 512-byte atoms.
        sw_tile = self.scale_blocks * 128
        w_sc = cute.make_tensor(
            cute.recast_ptr(ws, dtype=cutlass.Int32),
            cute.make_layout((128, n // MMA_M * self.k_tiles), stride=(1, 128)),
        )
        x_sc = cute.make_tensor(
            cute.recast_ptr(xs, dtype=cutlass.Int32),
            cute.make_layout((sw_tile, self.k_tiles), stride=(1, sw_tile)),
        )
        wst, wsg = cpasync.make_tiled_tma_atom(
            op, w_sc, cute.make_layout((128, 1), stride=(1, 128)), (128, 1)
        )
        xst, xsg = cpasync.make_tiled_tma_atom(
            op, x_sc, cute.make_layout((sw_tile, 1), stride=(1, sw_tile)), (sw_tile, 1)
        )

        @cute.struct
        class Shared:
            full: cute.struct.MemRange[cutlass.Int64, self.stages]
            empty: cute.struct.MemRange[cutlass.Int64, self.stages]
            complete: cutlass.Int64
            allocated: cutlass.Int64
            peer_done: cutlass.Int64
            tmem: cutlass.Int32
            w: cute.struct.Align[
                cute.struct.MemRange[cutlass.Float8E4M3FN, cute.cosize(weights.outer)], 1024
            ]
            x: cute.struct.Align[
                cute.struct.MemRange[
                    cutlass.Float8E4M3FN,
                    max(cute.cosize(activations.outer), self.token_tile * MMA_M * 2),
                ],
                1024,
            ]
            ws: cute.struct.Align[
                cute.struct.MemRange[cutlass.Float8E8M0FNU, cute.cosize(weight_scales)], 128
            ]
            xs: cute.struct.Align[
                cute.struct.MemRange[cutlass.Float8E8M0FNU, cute.cosize(activation_scales)], 128
            ]

        self.storage = Shared
        self.kernel(
            mma,
            wt,
            wg,
            xt,
            xg,
            wst,
            wsg,
            xst,
            xsg,
            y,
            rows,
            weights,
            activations,
            weight_scales,
            activation_scales,
        ).launch(
            grid=(n // MMA_M, 1, 1),
            block=(256, 1, 1),
            cluster=(2, 1, 1),
            smem=Shared.size_in_bytes(),
            min_blocks_per_mp=1,
            stream=stream,
            use_pdl=self.use_pdl,
        )

    @cute.kernel
    def kernel(
        self,
        mma: cute.TiledMma,
        wt: cute.CopyAtom,
        wg: cute.Tensor,
        xt: cute.CopyAtom,
        xg: cute.Tensor,
        wst: cute.CopyAtom,
        wsg: cute.Tensor,
        xst: cute.CopyAtom,
        xsg: cute.Tensor,
        y: cute.Pointer,
        rows: Int32,
        wl: cute.ComposedLayout,
        xl: cute.ComposedLayout,
        wsl: cute.Layout,
        xsl: cute.Layout,
    ):
        acc_layout = mma.make_fragment_C(mma.partition_shape_C(self.tile[:2])).layout
        st = utils.SmemAllocator().allocate(self.storage)
        warp = cute.arch.make_warp_uniform(cute.arch.warp_idx())
        rank = cute.arch.make_warp_uniform(cute.arch.block_idx_in_cluster())
        block, _, _ = cute.arch.block_idx()
        full, empty = st.full.data_ptr(), st.empty.data_ptr()
        if warp == 0:
            cpasync.prefetch_descriptor(wt)
            cpasync.prefetch_descriptor(xt)
            with cute.arch.elect_one():
                for stage in cutlass.range_constexpr(self.stages):
                    cute.arch.mbarrier_init(full + stage, 1)
                    cute.arch.mbarrier_init(empty + stage, 1)
                cute.arch.mbarrier_init(st.complete, 1)
                cute.arch.mbarrier_init(st.allocated, 1)
                cute.arch.mbarrier_init(st.peer_done, 32)
        cute.arch.mbarrier_init_fence()
        cute.arch.barrier()
        cute.arch.cluster_arrive_relaxed()
        cute.arch.cluster_wait()
        if warp == 0:
            if cutlass.const_expr(self.use_pdl):
                _griddepcontrol_launch_dependents()
            self.produce(mma, st, True, wt, wg, wst, wsg, wl, rank, block)
        elif warp == 2:
            if cutlass.const_expr(self.use_pdl):
                _griddepcontrol_wait()
            self.produce(mma, st, False, xt, xg, xst, xsg, xl, rank, block)
        elif warp == 1:
            cute.arch.alloc_tmem(self.tmem_columns, st.tmem, is_two_cta=True)
            cute.arch.relinquish_tmem_alloc_permit(is_two_cta=True)
            with cute.arch.elect_one():
                cute.arch.mbarrier_arrive(st.allocated)
            if rank == 0:
                self.multiply(mma, st, wl, xl, wsl, xsl)
        if cutlass.const_expr(self.use_pdl):
            _griddepcontrol_wait()
        cute.arch.mbarrier_wait(st.allocated, 0)
        tmem = cute.arch.retrieve_tmem_ptr(
            cutlass.Float32, alignment=16, ptr_to_buffer_holding_addr=st.tmem
        )
        self.drain(acc_layout, st, tmem, y, rows, block)
        cute.arch.barrier()
        if warp == 1:
            cute.arch.mbarrier_arrive(st.peer_done, rank ^ 1)
            cute.arch.mbarrier_wait(st.peer_done, 0)
            cute.arch.dealloc_tmem(tmem, self.tmem_columns, is_two_cta=True)
        cute.arch.cluster_arrive()
        cute.arch.cluster_wait()

    @cute.jit
    def produce(
        self,
        mma: cute.TiledMma,
        st,
        weight: cutlass.Constexpr,
        tma: cute.CopyAtom,
        tensor: cute.Tensor,
        scale_tma: cute.CopyAtom,
        scale_tensor: cute.Tensor,
        layout: cute.ComposedLayout,
        rank: Int32,
        block: Int32,
    ):
        if cutlass.const_expr(weight):
            source = cute.local_tile(
                tensor, cute.slice_(self.tile, (None, 0, None)), (None, None, None)
            )
            part = mma.get_slice(rank).partition_A(source)
            stage_buffer = st.w
            scale_ptr = st.ws.data_ptr()
            scale_words = 128
            tile_id = block // 2
            scale_tile = Int64(block) * self.k_tiles
        else:
            source = cute.local_tile(
                tensor, cute.slice_(self.tile, (0, None, None)), (None, None, None)
            )
            part = mma.get_slice(rank).partition_B(source)
            stage_buffer = st.x
            scale_ptr = st.xs.data_ptr()
            scale_words = 128 * self.scale_blocks
            tile_id = Int32(0)
            scale_tile = Int64(0)
        smem = stage_buffer.get_tensor(layout.outer, swizzle=layout.inner)
        dst, src = cpasync.tma_partition(
            tma, 0, cute.make_layout(1), cute.group_modes(smem, 0, 3), cute.group_modes(part, 0, 3)
        )
        ss = cute.make_tensor(
            cute.recast_ptr(scale_ptr, dtype=cutlass.Int32),
            cute.make_layout((scale_words, 1, self.stages), stride=(1, scale_words, scale_words)),
        )
        sg = cute.local_tile(scale_tensor, (scale_words, 1), (0, None))
        sdst, ssrc = cpasync.tma_partition(
            scale_tma,
            0,
            cute.make_layout(1),
            cute.group_modes(ss, 0, 2),
            cute.group_modes(sg, 0, 2),
        )
        for kt in cutlass.range(self.k_tiles, unroll=1):
            stage = kt % self.stages
            if kt >= self.stages:
                cute.arch.mbarrier_wait(st.empty.data_ptr() + stage, ((kt // self.stages) & 1) ^ 1)
            full = st.full.data_ptr() + stage
            if cutlass.const_expr(weight):
                if rank == 0:
                    with cute.arch.elect_one():
                        cute.arch.mbarrier_arrive_and_expect_tx(full, self.stage_bytes)
            cute.copy(
                scale_tma,
                ssrc[(None, Int32(scale_tile + kt))],
                sdst[(None, stage)],
                tma_bar_ptr=full,
            )
            if cutlass.const_expr(weight):
                cute.copy(
                    tma,
                    src[(None, tile_id, kt, 0)],
                    dst[(None, stage)],
                    tma_bar_ptr=full,
                    cache_policy=Int64(_EVICT_FIRST),
                )
            else:
                cute.copy(tma, src[(None, tile_id, kt, 0)], dst[(None, stage)], tma_bar_ptr=full)

    @cute.jit
    def multiply(
        self,
        mma: cute.TiledMma,
        st,
        wl: cute.ComposedLayout,
        xl: cute.ComposedLayout,
        wsl: cute.Layout,
        xsl: cute.Layout,
    ):
        ptr = cute.arch.retrieve_tmem_ptr(
            cutlass.Float32, alignment=16, ptr_to_buffer_holding_addr=st.tmem
        )
        acc = cute.make_tensor(
            ptr, mma.make_fragment_C(mma.partition_shape_C(self.tile[:2])).layout
        )
        sw = cute.make_tensor(
            cute.recast_ptr(ptr + self.token_tile, dtype=cutlass.Float8E8M0FNU),
            blockscaled_utils.make_tmem_layout_sfa(
                mma, self.tile, SF_VEC, cute.slice_(wsl, (None, None, None, 0))
            ),
        )
        sx = cute.make_tensor(
            cute.recast_ptr(ptr + self.token_tile + 16, dtype=cutlass.Float8E8M0FNU),
            blockscaled_utils.make_tmem_layout_sfb(
                mma, self.tile, SF_VEC, cute.slice_(xsl, (None, None, None, 0))
            ),
        )
        cw, ws, wd = _s2t_partition_sf(st.ws.get_tensor(wsl), sw, tcgen05.CtaGroup.TWO)
        cx, xs, xd = _s2t_partition_sf(st.xs.get_tensor(xsl), sx, tcgen05.CtaGroup.TWO)
        w = mma.make_fragment_A(st.w.get_tensor(wl.outer, swizzle=wl.inner))
        x = mma.make_fragment_B(st.x.get_tensor(xl.outer, swizzle=xl.inner))
        mma.set(tcgen05.Field.ACCUMULATE, False)
        for kt in cutlass.range(self.k_tiles, unroll=1):
            stage = kt % self.stages
            cute.arch.mbarrier_wait(st.full.data_ptr() + stage, (kt // self.stages) & 1)
            cute.copy(cw, ws[(None, None, None, None, stage)], wd)
            cute.copy(cx, xs[(None, None, None, None, stage)], xd)
            for ki in cutlass.range_constexpr(cute.size(w, mode=[2])):
                mma.set(tcgen05.Field.SFA, sw[(None, None, ki)].iterator)
                mma.set(tcgen05.Field.SFB, sx[(None, None, ki)].iterator)
                cute.gemm(mma, acc, w[(None, None, ki, stage)], x[(None, None, ki, stage)], acc)
                mma.set(tcgen05.Field.ACCUMULATE, True)
            with cute.arch.elect_one():
                tcgen05.commit(st.empty.data_ptr() + stage, 3, tcgen05.CtaGroup.TWO)
        with cute.arch.elect_one():
            tcgen05.commit(st.complete, 3, tcgen05.CtaGroup.TWO)

    @cute.jit
    def drain(
        self,
        acc_layout: cute.Layout,
        st,
        ptr: cute.Pointer,
        y: cute.Pointer,
        rows: Int32,
        block: Int32,
    ):
        tid, _, _ = cute.arch.thread_idx()
        lane = tid % MMA_M
        group = tid // MMA_M
        acc = cute.make_tensor(ptr, acc_layout)
        planes = acc[((None, None), 0, 0)]
        t2r = tcgen05.make_tmem_copy(
            cute.make_copy_atom(tcgen05.Ld32x32bOp(tcgen05.Repetition(32)), cutlass.Float32),
            cute.local_tile(planes, (MMA_M, 32), (0, 0)),
        )
        thr = t2r.get_slice(lane)
        reg = cute.make_rmem_tensor(
            thr.partition_D(cute.make_identity_tensor((MMA_M, 32))).shape, cutlass.Float32
        )
        buf = st.x.data_ptr().toint()
        cute.arch.mbarrier_wait(st.complete, 0)
        chunks = self.token_tile // 32
        for i in cutlass.range_constexpr((chunks + 1) // 2):
            chunk = 2 * i + group
            if chunk < chunks:
                tile = cute.local_tile(planes, (MMA_M, 32), (0, chunk))
                cute.copy(t2r, thr.partition_S(tile), reg)
                cute.arch.fence_view_async_tmem_load()
                for j in cutlass.range_constexpr(16):
                    _store_b32(
                        buf + ((chunk * 16 + j) * MMA_M + lane) * 4,
                        _pack_bf16(reg[2 * j], reg[2 * j + 1]),
                    )
        cute.arch.barrier()
        output = y.toint() + Int64(block) * MMA_M * 2
        for p in cutlass.range(tid, ((rows + 1) // 2) * 16, 256, unroll=1):
            pair = p // 16
            column = (p % 16) * 8
            address = buf + (pair * MMA_M + column) * 4
            a, b, c, d = _lds_v4_b32(address)
            e, f, g, h = _lds_v4_b32(address + 16)
            out = output + Int64(pair) * (self.n * 4) + Int64(column) * 2
            _stg_v4_b32(
                out,
                _split_bf16(a, b, 0x5410),
                _split_bf16(c, d, 0x5410),
                _split_bf16(e, f, 0x5410),
                _split_bf16(g, h, 0x5410),
            )
            if 2 * pair + 1 < rows:
                _stg_v4_b32(
                    out + self.n * 2,
                    _split_bf16(a, b, 0x7632),
                    _split_bf16(c, d, 0x7632),
                    _split_bf16(e, f, 0x7632),
                    _split_bf16(g, h, 0x7632),
                )


Mxfp8QkvgPairedGemmKernel.kernel.set_name_prefix(
    Mxfp8QkvgPairedGemmKernel.__name__,
    remove_cutlass_symbol=True,
    keep_mangled_name=False,
)
