# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Routed MoE FC2 for decode-sized batches, bit-identical to the trtllm-gen tile-8 FC2 cubins (Gemm2 of
``moe/trtllmGen/runner.cu``) ``bmm_Bfloat16_E2m1E2m1_Fp32_Ab16_Bb16_t128x8x*`` (NVFP4) and, with ``mx``,
``bmm_Bfloat16_MxE2m1MxE4m3_Fp32_Ab32_Bb32_t128x8x*`` (MXFP4 weights x MXFP8 activations), with a shared-memory and
register footprint that fits ``CTAS_PER_SM`` CTAs per SM.

``out[p, h] = bf16_satfinite(scale[e] * sum_k act[p, k] * w2[e, h, k])`` for every permuted row ``p`` of a token tile
(8 rows) of local expert ``e`` (``mx``: no ``scale``). Operands and routing tables are the trtllm-gen MoE runner's
buffers (``moe_lowm_fc2``): ``w2`` rows shuffled in 32-row blocks with 128x4 scales, the FC1 output with 8x4 scales.

Bit-exactness: the cubin's MMA (``tcgen05.mma.kind::mxf4nvf4.block_scale.scale_vec::4X``, M 128, N 8, K 64; SM107's
NVFP4 cubins: K 128, ``mma_k``; ``mx``: ``kind::mxf8f6f4``, K 32) in its K order, the +0 of the cubin's zero-filled K
tail where the kernel has none of its own, one FP32 ``mul.rn`` by ``scale[e]`` and ``cvt.rn.satfinite.bf16x2.f32``.

Work: a persistent grid walks the (m tile, token tile) pairs. Warp 0 streams weights by TMA before the PDL wait, warp 1
activations after it, warp 2 issues the MMAs into two TMEM accumulators, warp 3 L2-prefetches later tiles' weights and
warps 4-7 scale, convert and store.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Optional, Tuple

import cuda.bindings.driver as cuda
import cutlass
import cutlass.cute as cute
import cutlass.utils.blackwell_helpers as sm100_utils
import cutlass.utils.blockscaled_layout as blockscaled_utils
from cutlass import Int32, Int64
from cutlass.cute.nvgpu import cpasync, tcgen05
from cutlass.pipeline import (
    Agent,
    CooperativeGroup,
    PipelineAsync,
    PipelineUmmaAsync,
    PipelineUserType,
    make_pipeline_state,
    pipeline_init_arrive,
    pipeline_init_wait,
)

from ...cute_dsl_utils import gmem_ptr
from ...flashinfer_utils import get_env_enable_pdl

if TYPE_CHECKING:
    import torch
from .moe_decode_front import _st_shared
from .ptx_helpers import _ld_nc_f32, _ld_s32, _scale_pack_bf16x2, _st_global_b32, s2t_copy

TILE_M = 128
TILE_N = 8
TILE_K = 256
SF_VEC = 16
MX_TILE_K = 128  # unpacked FP4 weights take a byte per value in shared memory
MX_SF_VEC = 32
EPI_WARP0 = 4
NUM_ACC = 2
NUM_STAGES = 4  # K stages per CTA
MX_NUM_STAGES = 5  # the five K tiles of a 640-column FC2 in flight at once
CTAS_PER_SM = 2


def _ld_b32(addr: Int64):
    return cute.arch.inline_ptx(
        "ld.global.b32 {$w0}, [{$r0}];", write_only_types=[Int32], read_only_args=[addr]
    )


def _fence_proxy_async_smem() -> None:
    cute.arch.inline_ptx("fence.proxy.async.shared::cta;")


def _shfl_down8_f32(v):
    return cute.arch.inline_ptx(
        "shfl.sync.down.b32 {$w0}, {$r0}, 8, 0x1f, 0xffffffff;",
        write_only_types=[cutlass.Float32],
        read_only_args=[v],
    )


def _mbar_expect_tx(addr: Int32, nbytes: Int32) -> None:
    cute.arch.inline_ptx(
        "mbarrier.expect_tx.relaxed.cta.shared::cta.b64 [{$r0}], {$r1};",
        read_only_args=[addr, nbytes],
    )


def _prefetch_bulk_l2(addr: Int64, nbytes: Int32) -> None:
    cute.arch.inline_ptx(
        "cp.async.bulk.prefetch.L2.global [{$r0}], {$r1};", read_only_args=[addr, nbytes]
    )


def _pack_bf16x2(lo, hi) -> Int32:
    return cute.arch.inline_ptx(
        "cvt.rn.satfinite.bf16x2.f32 {$w0}, {$r1}, {$r0};",
        write_only_types=[Int32],
        read_only_args=[lo, hi],
    )


def _pack_bf16x2_tail(lo, hi) -> Int32:
    return cute.arch.inline_ptx(
        "{ .reg .f32 a, b; add.rn.f32 a, {$r0}, 0f00000000; add.rn.f32 b, {$r1}, 0f00000000;"
        " cvt.rn.satfinite.bf16x2.f32 {$w0}, b, a; }",
        write_only_types=[Int32],
        read_only_args=[lo, hi],
    )


def _scale_pack_bf16x2_tail(lo, hi, s) -> Int32:
    """Adds the +0 of the cubins' zero-filled K-tail MMAs first (a -0 accumulator becomes +0)."""
    return cute.arch.inline_ptx(
        "{ .reg .f32 a, b; add.rn.f32 a, {$r0}, 0f00000000; add.rn.f32 b, {$r1}, 0f00000000;"
        " mul.rn.f32 a, a, {$r2}; mul.rn.f32 b, b, {$r2}; cvt.rn.satfinite.bf16x2.f32 {$w0}, b, a; }",
        write_only_types=[Int32],
        read_only_args=[lo, hi, s],
    )


def _append_mn_broadcast_mode(smem_layout: cute.Layout) -> cute.Layout:
    """``(MMA, MMA_MN, MMA_K, STAGE)`` scale layout with a stride-0 MN mode of 4 appended to its atom."""
    mn = cute.append(cute.get(smem_layout, mode=[0, 0]), cute.make_layout((4), stride=(0)))
    layout = cute.append(cute.group_modes(mn, 0), cute.get(smem_layout, mode=[0, 1]))
    layout = cute.append(cute.group_modes(layout, 0), cute.get(smem_layout, mode=[1]))
    layout = cute.append(layout, cute.get(smem_layout, mode=[2]))
    return cute.append(layout, cute.get(smem_layout, mode=[3]))


class MoeLowMFc2:
    """Routed NVFP4 (``mx``: MXFP4 x MXFP8) FC2, tile 128 (hidden) x 8 (rows) x ``tile_k``, with the cubins'
    block-scaled MMAs (M128 N8 K64, ``mma_k`` 128 on SM107; ``mx``: K32) in their K order, ``num_stages`` K stages
    per CTA."""

    def __init__(
        self,
        mx: bool,
        k_tiles: int,
        k_groups: int,
        zero_tail: bool,
        num_stages: int,
        use_pdl: bool = True,
        mma_k: int = 0,
    ):
        self.mx = mx
        self.tile_k = MX_TILE_K if mx else TILE_K
        self.sf_vec = MX_SF_VEC if mx else SF_VEC
        self.use_pdl = use_pdl
        self.mma_k = mma_k  # 0: the SM100 helper's instruction K
        self.k_tiles = k_tiles
        self.k_groups = k_groups  # 4-scale groups per activation row (I / (4 sf_vec))
        self.zero_tail = zero_tail
        self.gps = self.tile_k // (4 * self.sf_vec)  # 4-scale groups per K tile
        self.num_stages = num_stages
        self.cta_group = tcgen05.CtaGroup.ONE
        self.acc_dtype = cutlass.Float32
        self.threads_per_cta = 256
        self.sfb_n = 128  # SFB rows per stage: one whole 128-row scale atom, rows 8.. stay zero

    @cute.jit
    def _unit(self, t, m_tiles):
        """(token tile, m tile) of unit t, token-tile major."""
        y = t // m_tiles
        mt = t % m_tiles
        return y, mt

    def _blockscaled_mma(self, cta_group, tile_mn):
        """Block-scaled tiled MMA: the SM107 instruction of K ``mma_k`` when set, else SM100's."""
        if self.mma_k:
            import cutlass.utils.rubin_helpers as sm107_utils

            return sm107_utils.make_blockscaled_trivial_tiled_mma(
                self.a_dtype,
                self.b_dtype,
                self.a_major_mode,
                self.b_major_mode,
                self.sf_dtype,
                self.sf_vec,
                cta_group,
                (*tile_mn, self.mma_k),
            )
        return sm100_utils.make_blockscaled_trivial_tiled_mma(
            self.a_dtype,
            self.b_dtype,
            self.a_major_mode,
            self.b_major_mode,
            self.sf_dtype,
            self.sf_vec,
            cta_group,
            tile_mn,
        )

    def _sf_tmem_tiler(self, tiled_mma):
        """Tiler of the scales' TMEM layouts: a K128 MMA's take the whole K tile, as its staged scales do."""
        if self.mma_k:
            return (TILE_M, TILE_N, self.tile_k)
        return tiled_mma.shape_mnk

    def _setup_attributes(self):
        self.tiled_mma = self._blockscaled_mma(self.cta_group, (TILE_M, TILE_N))
        mma_inst_k = cute.size(self.tiled_mma.shape_mnk, mode=[2])
        self.mma_inst_tile_k = self.tile_k // mma_inst_k
        self.num_sfa_tmem_cols = (TILE_M // 32) * self.mma_inst_tile_k
        self.num_sfb_tmem_cols = self.mma_inst_tile_k * (self.sfb_n // 32)
        total = NUM_ACC * TILE_N + self.num_sfa_tmem_cols + self.num_sfb_tmem_cols
        cols = 32
        while cols < total:
            cols *= 2
        self.num_tmem_cols = cols
        self.cluster_layout_vmnk = cute.tiled_divide(
            cute.make_layout((1, 1, 1)), (self.tiled_mma.thr_id.shape,)
        )
        tiler = (TILE_M, TILE_N, self.tile_k)
        self.a_smem_layout_staged = sm100_utils.make_smem_layout_a(
            self.tiled_mma, tiler, self.smem_a_dtype, self.num_stages
        )
        self.b_smem_layout_staged = sm100_utils.make_smem_layout_b(
            self.tiled_mma, tiler, self.b_dtype, self.num_stages
        )
        self.sfa_smem_layout_staged = blockscaled_utils.make_smem_layout_sfa(
            self.tiled_mma, tiler, self.sf_vec, self.num_stages
        )
        self.mma_tiler_sfb = (TILE_M, self.sfb_n, self.tile_k)
        self.tiled_mma_sfb = self._blockscaled_mma(tcgen05.CtaGroup.ONE, (TILE_M, self.sfb_n))
        self.sfb_smem_layout_staged = blockscaled_utils.make_smem_layout_sfb(
            self.tiled_mma_sfb, self.mma_tiler_sfb, self.sf_vec, self.num_stages
        )
        if self.mma_k:
            # The scale columns of a K128 MMA: sized from the TMEM layouts (32-bit columns).
            for name, make, smem in (
                (
                    "num_sfa_tmem_cols",
                    blockscaled_utils.make_tmem_layout_sfa,
                    self.sfa_smem_layout_staged,
                ),
                (
                    "num_sfb_tmem_cols",
                    blockscaled_utils.make_tmem_layout_sfb,
                    self.sfb_smem_layout_staged,
                ),
            ):
                layout = make(
                    self.tiled_mma,
                    self._sf_tmem_tiler(self.tiled_mma),
                    self.sf_vec,
                    cute.slice_(smem, (None, None, None, 0)),
                )
                cols = cute.cosize(cute.recast_layout(32, self.sf_dtype.width, layout)) & 0xFFFF
                setattr(self, name, cols)
            total = NUM_ACC * TILE_N + self.num_sfa_tmem_cols + self.num_sfb_tmem_cols
            cols = 32
            while cols < total:
                cols *= 2
            self.num_tmem_cols = cols

    @cute.jit
    def __call__(
        self,
        a_ptr: cute.Pointer,
        sfa_ptr: cute.Pointer,
        b_ptr: cute.Pointer,
        sfb_addr: Int64,
        c_addr: Int64,
        scale_addr: Int64,
        cta_batch_addr: Int64,
        cta_limit_addr: Int64,
        num_ctas_addr: Int64,
        max_ctas: Int32,
        problem: tuple,
        grid_ctas: Int32,
        stream: cuda.CUstream,
    ):
        """problem = (H, I, E, padded rows, valid I); the grid is ``grid_ctas`` persistent CTAs; the tables hold
        ``max_ctas`` entries."""
        h, k, e, rows, k_valid = problem
        a = cute.make_tensor(a_ptr, cute.make_ordered_layout((h, k, e), order=(1, 0, 2)))
        # Activation columns past the valid I load as zeros, as in the cubins.
        b = cute.make_tensor(b_ptr, cute.make_layout((rows, k_valid, 1), stride=(k, 1, rows * k)))
        self.a_dtype = a_ptr.value_type
        self.b_dtype = b_ptr.value_type
        self.sf_dtype = sfa_ptr.value_type
        # kind::mxf8f6f4 reads the FP4 weights as one value per byte (the TMA unpacks them).
        self.smem_a_dtype = cutlass.Int8 if self.mx else self.a_dtype
        self.a_major_mode = cutlass.utils.LayoutEnum.from_tensor(a).mma_major_mode()
        self.b_major_mode = cutlass.utils.LayoutEnum.from_tensor(b).mma_major_mode()
        sfa = cute.make_tensor(
            sfa_ptr, blockscaled_utils.tile_atom_to_shape_SF(a.shape, self.sf_vec)
        )
        self._setup_attributes()
        tiled_mma = self.tiled_mma
        a_op = sm100_utils.cluster_shape_to_tma_atom_A((1, 1), tiled_mma.thr_id)
        a_smem_layout = cute.slice_(self.a_smem_layout_staged, (None, None, None, 0))
        tma_atom_a, tma_tensor_a = cute.nvgpu.make_tiled_tma_atom_A(
            a_op,
            a,
            a_smem_layout,
            (TILE_M, TILE_N, self.tile_k),
            tiled_mma,
            self.cluster_layout_vmnk.shape,
            internal_type=self.smem_a_dtype if self.mx else None,
        )
        b_op = sm100_utils.cluster_shape_to_tma_atom_B((1, 1), tiled_mma.thr_id)
        b_smem_layout = cute.slice_(self.b_smem_layout_staged, (None, None, None, 0))
        tma_atom_b, tma_tensor_b = cute.nvgpu.make_tiled_tma_atom_B(
            b_op,
            b,
            b_smem_layout,
            (TILE_M, TILE_N, self.tile_k),
            tiled_mma,
            self.cluster_layout_vmnk.shape,
        )
        sfa_smem_layout = cute.slice_(self.sfa_smem_layout_staged, (None, None, None, 0))
        tma_atom_sfa, tma_tensor_sfa = cute.nvgpu.make_tiled_tma_atom_A(
            a_op,
            sfa,
            sfa_smem_layout,
            (TILE_M, TILE_N, self.tile_k),
            tiled_mma,
            self.cluster_layout_vmnk.shape,
            internal_type=cutlass.Int16,
        )
        self.tma_bytes_a = cute.size_in_bytes(self.a_dtype, a_smem_layout) + cute.size_in_bytes(
            self.sf_dtype, sfa_smem_layout
        )
        self.tma_bytes_b = cute.size_in_bytes(self.b_dtype, b_smem_layout)
        self.kernel(
            tiled_mma,
            self.tiled_mma_sfb,
            tma_atom_a,
            tma_tensor_a,
            tma_atom_sfa,
            tma_tensor_sfa,
            tma_atom_b,
            tma_tensor_b,
            self.cluster_layout_vmnk,
            self.a_smem_layout_staged,
            self.b_smem_layout_staged,
            self.sfa_smem_layout_staged,
            self.sfb_smem_layout_staged,
            sfb_addr,
            c_addr,
            scale_addr,
            cta_batch_addr,
            cta_limit_addr,
            num_ctas_addr,
            max_ctas,
            h,
            k,
            a_ptr.toint(),
            sfa_ptr.toint(),
        ).launch(
            grid=[grid_ctas, 1, 1],
            block=[self.threads_per_cta, 1, 1],
            cluster=(1, 1, 1),
            stream=stream,
            use_pdl=self.use_pdl,
            min_blocks_per_mp=CTAS_PER_SM,
        )

    @cute.kernel
    def kernel(
        self,
        tiled_mma: cute.TiledMma,
        tiled_mma_sfb: cute.TiledMma,
        tma_atom_a: cute.CopyAtom,
        mA_mkl: cute.Tensor,
        tma_atom_sfa: cute.CopyAtom,
        mSFA_mkl: cute.Tensor,
        tma_atom_b: cute.CopyAtom,
        mB_nkl: cute.Tensor,
        cluster_layout_vmnk: cute.Layout,
        a_smem_layout_staged: cute.ComposedLayout,
        b_smem_layout_staged: cute.ComposedLayout,
        sfa_smem_layout_staged: cute.Layout,
        sfb_smem_layout_staged: cute.Layout,
        sfb_addr: Int64,
        c_addr: Int64,
        scale_addr: Int64,
        cta_batch_addr: Int64,
        cta_limit_addr: Int64,
        num_ctas_addr: Int64,
        max_ctas: Int32,
        h_total: Int32,
        k_total: Int32,
        a_base: Int64,
        sfa_base: Int64,
    ):
        warp_idx = cute.arch.make_warp_uniform(cute.arch.warp_idx())
        tidx, _, _ = cute.arch.thread_idx()
        bidx, _, _ = cute.arch.block_idx()
        gdx, _, _ = cute.arch.grid_dim()
        m_tiles = h_total // TILE_M
        # Routing tables before the dependency wait (tile count; first tile's expert): the trtllm-gen FC1 cubin
        # triggers this launch only after its own wait for the routing kernel (GemmOptions.h: a load task that
        # triggers the secondary also waits for the primary).
        n_ctas = _ld_s32(num_ctas_addr)
        y0f, _mt0 = self._unit(bidx, m_tiles)
        y0 = cutlass.min(y0f, max_ctas - 1)
        e0 = _ld_s32(cta_batch_addr + Int64(y0) * 4)
        if warp_idx == 0:
            cpasync.prefetch_descriptor(tma_atom_a)
            cpasync.prefetch_descriptor(tma_atom_sfa)
            cpasync.prefetch_descriptor(tma_atom_b)

        Stages = self.num_stages

        @cute.struct
        class SharedStorage:
            ab_bars: cute.struct.MemRange[cutlass.Int64, Stages * 2]
            acc_bars: cute.struct.MemRange[cutlass.Int64, NUM_ACC * 2]
            tmem_bar: cutlass.Int64
            tmem_base: cutlass.Int32

        smem = cutlass.utils.SmemAllocator()
        storage = smem.allocate(SharedStorage)
        ab_pipeline = PipelineAsync.create(
            barrier_storage=storage.ab_bars.data_ptr(),
            num_stages=Stages,
            producer_group=CooperativeGroup(Agent.Thread, 2),
            consumer_group=CooperativeGroup(Agent.Thread),
            defer_sync=True,
        )
        ab_full = ab_pipeline.sync_object_full.barrier_storage
        ab_empty = ab_pipeline.sync_object_empty.barrier_storage
        acc_pipeline = PipelineUmmaAsync.create(
            barrier_storage=storage.acc_bars.data_ptr(),
            num_stages=NUM_ACC,
            producer_group=CooperativeGroup(Agent.Thread),
            consumer_group=CooperativeGroup(Agent.Thread, 128),
            defer_sync=True,
        )
        acc_full = acc_pipeline.sync_object_full.barrier_storage
        acc_empty = acc_pipeline.sync_object_empty.barrier_storage
        tmem_bar = storage.tmem_bar.ptr
        tmem_base_smem_ptr = storage.tmem_base.ptr
        if warp_idx == 0:
            with cute.arch.elect_one():
                cute.arch.mbarrier_init(tmem_bar, 32 + 128)

        sA = smem.allocate_tensor(
            element_type=self.smem_a_dtype,
            layout=a_smem_layout_staged.outer,
            byte_alignment=1024,
            swizzle=a_smem_layout_staged.inner,
        )
        sB = smem.allocate_tensor(
            element_type=self.b_dtype,
            layout=b_smem_layout_staged.outer,
            byte_alignment=1024,
            swizzle=b_smem_layout_staged.inner,
        )
        sSFA = smem.allocate_tensor(
            element_type=self.sf_dtype, layout=sfa_smem_layout_staged, byte_alignment=128
        )
        sSFB = smem.allocate_tensor(
            element_type=self.sf_dtype, layout=sfb_smem_layout_staged, byte_alignment=128
        )
        # SFB: only rows 0..7 of each 128-row atom are ever written; zero the rest once.
        sfb_base = sSFB.iterator.toint()
        sfb_words = Stages * (self.sfb_n * (self.tile_k // self.sf_vec)) // 4
        for i in cutlass.range(tidx, sfb_words, self.threads_per_cta, unroll=1):
            _st_shared(sfb_base + i * 4, Int32(0))
        _fence_proxy_async_smem()
        pipeline_init_arrive(cluster_shape_mn=None, is_relaxed=True)
        pipeline_init_wait(cluster_shape_mn=None)
        cute.arch.barrier()

        num_tiles = n_ctas * m_tiles

        if warp_idx == 0:
            self.load_a(
                ab_full,
                ab_empty,
                tma_atom_a,
                mA_mkl,
                sA,
                tma_atom_sfa,
                mSFA_mkl,
                sSFA,
                tiled_mma,
                cluster_layout_vmnk,
                cta_batch_addr,
                e0,
                bidx,
                gdx,
                num_tiles,
                m_tiles,
            )
        elif warp_idx == 1:
            self.load_b(
                ab_full,
                ab_empty,
                tma_atom_b,
                mB_nkl,
                sB,
                sfb_base,
                sfb_addr,
                tiled_mma,
                cluster_layout_vmnk,
                bidx,
                gdx,
                num_tiles,
                m_tiles,
            )
        elif warp_idx == 2:
            self.mma(
                ab_full,
                ab_empty,
                acc_full,
                acc_empty,
                tmem_bar,
                tmem_base_smem_ptr,
                tiled_mma,
                sA,
                sB,
                sSFA,
                sSFB,
                sfa_smem_layout_staged,
                sfb_smem_layout_staged,
                bidx,
                gdx,
                num_tiles,
            )
        elif warp_idx == 3:
            # L2 prefetch of this CTA's second tile's weights and of a late-launching CTA's first tile's
            lane = cute.arch.lane_idx()
            t = bidx + gdx  # this CTA's second tile
            if lane >= 2:
                t = (
                    gdx - 1 - bidx
                )  # the first tile of a CTA that launches late (CTAs launch in index order)
            if lane < 4:
                if t < num_tiles:
                    if lane < 2 or bidx * 2 < gdx:
                        yq, mq = self._unit(t, m_tiles)
                        ey = Int64(_ld_s32(cta_batch_addr + Int64(yq) * 4))
                        mt = Int64(mq)
                        a_tile = Int64(TILE_M) * Int64(k_total // 2)
                        s_tile = Int64(TILE_M) * Int64(k_total // self.sf_vec)
                        if lane % 2 == 0:
                            _prefetch_bulk_l2(
                                a_base + (ey * Int64(m_tiles) + mt) * a_tile, Int32(a_tile)
                            )
                        else:
                            _prefetch_bulk_l2(
                                sfa_base + (ey * Int64(m_tiles) + mt) * s_tile, Int32(s_tile)
                            )
        elif warp_idx >= EPI_WARP0:
            self.epilogue(
                acc_full,
                acc_empty,
                tmem_bar,
                tmem_base_smem_ptr,
                tiled_mma,
                c_addr,
                scale_addr,
                cta_batch_addr,
                cta_limit_addr,
                tidx - EPI_WARP0 * 32,
                bidx,
                gdx,
                num_tiles,
                m_tiles,
                h_total,
                e0,
            )
        cute.arch.barrier()
        if warp_idx == 2:
            tmem_ptr = cute.arch.retrieve_tmem_ptr(self.acc_dtype, 16, tmem_base_smem_ptr)
            cute.arch.dealloc_tmem(tmem_ptr, self.num_tmem_cols)
        return

    @cute.jit
    def load_a(
        self,
        ab_full,
        ab_empty,
        tma_atom_a: cute.CopyAtom,
        mA_mkl: cute.Tensor,
        sA: cute.Tensor,
        tma_atom_sfa: cute.CopyAtom,
        mSFA_mkl: cute.Tensor,
        sSFA: cute.Tensor,
        tiled_mma: cute.TiledMma,
        cluster_layout_vmnk: cute.Layout,
        cta_batch_addr: Int64,
        e0: Int32,
        bidx: Int32,
        gdx: Int32,
        num_tiles: Int32,
        m_tiles: Int32,
    ):
        """Weights + scales (constant): issued before griddepcontrol.wait, like the cubin (gridWaitForPrimaryA off);
        the routing tables were complete before the previous kernel triggered this launch."""
        thr_mma = tiled_mma.get_slice(0)
        a_cta_layout = cute.make_layout(cute.slice_(cluster_layout_vmnk, (0, 0, None, 0)).shape)
        gA = cute.local_tile(mA_mkl, (TILE_M, self.tile_k), (None, None, None))
        tAsA, tAgA = cpasync.tma_partition(
            tma_atom_a,
            0,
            a_cta_layout,
            cute.group_modes(sA, 0, 3),
            cute.group_modes(thr_mma.partition_A(gA), 0, 3),
        )
        gSFA = cute.local_tile(mSFA_mkl, (TILE_M, self.tile_k), (None, None, None))
        tAsSFA, tAgSFA = cpasync.tma_partition(
            tma_atom_sfa,
            0,
            a_cta_layout,
            cute.group_modes(sSFA, 0, 3),
            cute.group_modes(thr_mma.partition_A(gSFA), 0, 3),
        )
        tAsSFA = cute.filter_zeros(tAsSFA)
        tAgSFA = cute.filter_zeros(tAgSFA)
        st = make_pipeline_state(PipelineUserType.Producer, self.num_stages)
        ey = e0
        for t in cutlass.range(bidx, num_tiles, gdx, unroll=1):
            ya, mt = self._unit(t, m_tiles)
            if t != bidx:
                ey = _ld_s32(cta_batch_addr + Int64(ya) * 4)
            for kt in cutlass.range_constexpr(self.k_tiles):
                cute.arch.mbarrier_wait(ab_empty + st.index, st.phase)
                with cute.arch.elect_one():
                    cute.arch.mbarrier_arrive_and_expect_tx(ab_full + st.index, self.tma_bytes_a)
                cute.copy(
                    tma_atom_a,
                    tAgA[(None, mt, kt, ey)],
                    tAsA[(None, st.index)],
                    tma_bar_ptr=ab_full + st.index,
                )
                cute.copy(
                    tma_atom_sfa,
                    tAgSFA[(None, mt, kt, ey)],
                    tAsSFA[(None, st.index)],
                    tma_bar_ptr=ab_full + st.index,
                )
                st.advance()

    @cute.jit
    def load_b(
        self,
        ab_full,
        ab_empty,
        tma_atom_b: cute.CopyAtom,
        mB_nkl: cute.Tensor,
        sB: cute.Tensor,
        sfb_base: Int32,
        sfb_addr: Int64,
        tiled_mma: cute.TiledMma,
        cluster_layout_vmnk: cute.Layout,
        bidx: Int32,
        gdx: Int32,
        num_tiles: Int32,
        m_tiles: Int32,
    ):
        """FC1 output + its 8x4 scales, after griddepcontrol.wait. Per tile: the activation TMA of every K tile first
        (expect_tx only), then lane l loads the 4 scales of row l % 8, group 4 kt + l / 8 for every K tile at once,
        writes them into the stage's 128x4 atom l / 8 (16-byte rows) and the warp arrives (the second producer)."""
        thr_mma = tiled_mma.get_slice(0)
        b_cta_layout = cute.make_layout(cute.slice_(cluster_layout_vmnk, (0, None, 0, 0)).shape)
        gB = cute.local_tile(mB_nkl, (TILE_N, self.tile_k), (None, None, None))
        tBsB, tBgB = cpasync.tma_partition(
            tma_atom_b,
            0,
            b_cta_layout,
            cute.group_modes(sB, 0, 3),
            cute.group_modes(thr_mma.partition_B(gB), 0, 3),
        )
        cute.arch.griddepcontrol_wait()
        cute.arch.griddepcontrol_launch_dependents()
        lane = cute.arch.lane_idx()
        groups = self.k_groups
        stage_bytes = self.sfb_n * (self.tile_k // self.sf_vec)
        gps = self.gps
        own = lane // 8 < gps  # lanes of the stage's 128x4 atoms
        sf = cute.make_rmem_tensor((self.k_tiles,), Int32)
        st = make_pipeline_state(PipelineUserType.Producer, self.num_stages)
        for t in cutlass.range(bidx, num_tiles, gdx, unroll=1):
            y, _mtb = self._unit(t, m_tiles)
            if cutlass.const_expr(self.num_stages >= self.k_tiles):
                # every K tile has its own stage: all activation TMAs, then the scales
                i0 = st.index
                for kt in cutlass.range_constexpr(self.k_tiles):
                    cute.arch.mbarrier_wait(ab_empty + st.index, st.phase)
                    with cute.arch.elect_one():
                        _mbar_expect_tx((ab_full + st.index).toint(), Int32(self.tma_bytes_b))
                    cute.copy(
                        tma_atom_b,
                        tBgB[(None, y, kt, 0)],
                        tBsB[(None, st.index)],
                        tma_bar_ptr=ab_full + st.index,
                    )
                    st.advance()
                for kt in cutlass.range_constexpr(self.k_tiles):
                    g = kt * gps + lane // 8
                    sf[kt] = Int32(0)
                    if own:
                        if g < groups:
                            sf[kt] = _ld_b32(
                                sfb_addr + Int64(y * groups + g) * 32 + Int64(lane % 8) * 4
                            )
                for kt in cutlass.range_constexpr(self.k_tiles):
                    idx = (i0 + kt) % self.num_stages
                    if own:
                        _st_shared(
                            sfb_base + idx * stage_bytes + (lane // 8) * 512 + (lane % 8) * 16,
                            sf[kt],
                        )
                    _fence_proxy_async_smem()
                    cute.arch.sync_warp()
                    with cute.arch.elect_one():
                        cute.arch.mbarrier_arrive(ab_full + idx)
            else:
                # fewer stages than K tiles: scales loaded up front, one stage at a time
                for kt in cutlass.range_constexpr(self.k_tiles):
                    g = kt * gps + lane // 8
                    sf[kt] = Int32(0)
                    if own:
                        if g < groups:
                            sf[kt] = _ld_b32(
                                sfb_addr + Int64(y * groups + g) * 32 + Int64(lane % 8) * 4
                            )
                for kt in cutlass.range_constexpr(self.k_tiles):
                    cute.arch.mbarrier_wait(ab_empty + st.index, st.phase)
                    with cute.arch.elect_one():
                        _mbar_expect_tx((ab_full + st.index).toint(), Int32(self.tma_bytes_b))
                    cute.copy(
                        tma_atom_b,
                        tBgB[(None, y, kt, 0)],
                        tBsB[(None, st.index)],
                        tma_bar_ptr=ab_full + st.index,
                    )
                    if own:
                        _st_shared(
                            sfb_base + st.index * stage_bytes + (lane // 8) * 512 + (lane % 8) * 16,
                            sf[kt],
                        )
                    _fence_proxy_async_smem()
                    cute.arch.sync_warp()
                    with cute.arch.elect_one():
                        cute.arch.mbarrier_arrive(ab_full + st.index)
                    st.advance()

    def _s2t(self, sSF: cute.Tensor, tSF: cute.Tensor):
        """``s2t_copy`` of the block scales, whose K128 source also takes the MN broadcast mode of its TMEM side."""
        if not self.mma_k:
            return s2t_copy(sSF, tSF, self.cta_group, self.sf_dtype)
        tCsSF_compact = cute.filter_zeros(sSF)
        tCtSF_compact = cute.filter_zeros(tSF)
        copy_atom_s2t = cute.make_copy_atom(tcgen05.Cp4x32x128bOp(self.cta_group), self.sf_dtype)
        tiled_copy_s2t = tcgen05.make_s2t_copy(copy_atom_s2t, tCtSF_compact)
        thr_copy_s2t = tiled_copy_s2t.get_slice(0)
        tCsSF_compact = cute.make_tensor(
            tCsSF_compact.iterator, _append_mn_broadcast_mode(tCsSF_compact.layout)
        )
        tCsSF_compact_s2t_ = thr_copy_s2t.partition_S(tCsSF_compact)
        tCsSF_compact_s2t = tcgen05.get_s2t_smem_desc_tensor(tiled_copy_s2t, tCsSF_compact_s2t_)
        tCtSF_compact_s2t = thr_copy_s2t.partition_D(tCtSF_compact)
        return tiled_copy_s2t, tCsSF_compact_s2t, tCtSF_compact_s2t

    @cute.jit
    def mma(
        self,
        ab_full,
        ab_empty,
        acc_full,
        acc_empty,
        tmem_bar,
        tmem_base_smem_ptr,
        tiled_mma: cute.TiledMma,
        sA: cute.Tensor,
        sB: cute.Tensor,
        sSFA: cute.Tensor,
        sSFB: cute.Tensor,
        sfa_smem_layout_staged: cute.Layout,
        sfb_smem_layout_staged: cute.Layout,
        bidx: Int32,
        gdx: Int32,
        num_tiles: Int32,
    ):
        tCrA = tiled_mma.make_fragment_A(sA)
        tCrB = tiled_mma.make_fragment_B(sB)
        acc_shape = tiled_mma.partition_shape_C((TILE_M, TILE_N))
        tCtAcc_fake = tiled_mma.make_fragment_C(acc_shape)
        cute.arch.alloc_tmem(self.num_tmem_cols, tmem_base_smem_ptr)
        cute.arch.mbarrier_arrive(tmem_bar)
        cute.arch.relinquish_tmem_alloc_permit()
        tmem_ptr = cute.arch.retrieve_tmem_ptr(self.acc_dtype, 16, tmem_base_smem_ptr)
        sfa_col = NUM_ACC * TILE_N
        sfb_col = sfa_col + self.num_sfa_tmem_cols
        tCtSFA_layout = blockscaled_utils.make_tmem_layout_sfa(
            tiled_mma,
            self._sf_tmem_tiler(tiled_mma),
            self.sf_vec,
            cute.slice_(sfa_smem_layout_staged, (None, None, None, 0)),
        )
        tCtSFB_layout = blockscaled_utils.make_tmem_layout_sfb(
            tiled_mma,
            self._sf_tmem_tiler(tiled_mma),
            self.sf_vec,
            cute.slice_(sfb_smem_layout_staged, (None, None, None, 0)),
        )
        tCtSFA = cute.make_tensor(
            cute.recast_ptr(tmem_ptr + sfa_col, dtype=self.sf_dtype), tCtSFA_layout
        )
        tCtSFB = cute.make_tensor(
            cute.recast_ptr(tmem_ptr + sfb_col, dtype=self.sf_dtype), tCtSFB_layout
        )
        copy_sfa, tCsSFA_s2t, tCtSFA_s2t = self._s2t(sSFA, tCtSFA)
        copy_sfb, tCsSFB_s2t, tCtSFB_s2t = self._s2t(sSFB, tCtSFB)
        num_kphases = cute.size(tCrA, mode=[2])
        ab_st = make_pipeline_state(PipelineUserType.Consumer, self.num_stages)
        acc_st = make_pipeline_state(PipelineUserType.Producer, NUM_ACC)
        for _t in cutlass.range(bidx, num_tiles, gdx, unroll=1):
            cute.arch.mbarrier_wait(acc_empty + acc_st.index, acc_st.phase)
            tCtAcc = cute.make_tensor(tmem_ptr + acc_st.index * TILE_N, tCtAcc_fake.layout)
            tiled_mma.set(tcgen05.Field.ACCUMULATE, False)
            for kt in cutlass.range_constexpr(self.k_tiles):
                cute.arch.mbarrier_wait(ab_full + ab_st.index, ab_st.phase)
                cute.copy(copy_sfa, tCsSFA_s2t[(None, None, None, None, ab_st.index)], tCtSFA_s2t)
                cute.copy(copy_sfb, tCsSFB_s2t[(None, None, None, None, ab_st.index)], tCtSFB_s2t)
                for kp in cutlass.range(num_kphases, unroll_full=True):
                    tiled_mma.set(tcgen05.Field.SFA, tCtSFA[(None, None, kp)].iterator)
                    tiled_mma.set(tcgen05.Field.SFB, tCtSFB[(None, None, kp)].iterator)
                    cute.gemm(
                        tiled_mma,
                        tCtAcc,
                        tCrA[(None, None, kp, ab_st.index)],
                        tCrB[(None, None, kp, ab_st.index)],
                        tCtAcc,
                    )
                    tiled_mma.set(tcgen05.Field.ACCUMULATE, True)
                with cute.arch.elect_one():
                    tcgen05.commit(ab_empty + ab_st.index, None, self.cta_group)
                ab_st.advance()
            with cute.arch.elect_one():
                tcgen05.commit(acc_full + acc_st.index, None, self.cta_group)
            acc_st.advance()

    @cute.jit
    def epilogue(
        self,
        acc_full,
        acc_empty,
        tmem_bar,
        tmem_base_smem_ptr,
        tiled_mma: cute.TiledMma,
        c_addr: Int64,
        scale_addr: Int64,
        cta_batch_addr: Int64,
        cta_limit_addr: Int64,
        epi_tid: Int32,
        bidx: Int32,
        gdx: Int32,
        num_tiles: Int32,
        m_tiles: Int32,
        h_total: Int32,
        e0: Int32,
    ):
        thr_mma = tiled_mma.get_slice(0)
        acc_shape = tiled_mma.partition_shape_C((TILE_M, TILE_N))
        tCtAcc_fake = tiled_mma.make_fragment_C(acc_shape)
        tCcL = thr_mma.partition_C(cute.make_identity_tensor((TILE_M, TILE_N)))
        cute.arch.mbarrier_arrive(tmem_bar)
        cute.arch.mbarrier_wait(tmem_bar, 0)
        tmem_ptr = cute.arch.retrieve_tmem_ptr(self.acc_dtype, 16, tmem_base_smem_ptr)
        copy_atom_t2r = cute.make_copy_atom(
            tcgen05.Ld32x32bOp(tcgen05.Repetition(TILE_N), tcgen05.Pack.NONE), self.acc_dtype
        )
        epi_tile = (TILE_M, TILE_N)
        tAcc0 = cute.flat_divide(
            cute.make_tensor(tmem_ptr, tCtAcc_fake.layout)[((None, None), 0, 0)], epi_tile
        )
        tiled_copy_t2r = tcgen05.make_tmem_copy(copy_atom_t2r, tAcc0[(None, None, 0, 0)])
        thr_copy_t2r = tiled_copy_t2r.get_slice(epi_tid)
        tTR_cL = thr_copy_t2r.partition_D(cute.flat_divide(tCcL[((None, None), 0, 0)], epi_tile))
        rAcc = cute.make_rmem_tensor(tTR_cL[(None, None, None, 0, 0)].shape, self.acc_dtype)
        crd = tTR_cL[(None, None, None, 0, 0)]
        row0, _c0 = crd[0]
        q = row0 % 32
        hcol = (
            (row0 // 32) * 32 + (q % 8) * 4 + q // 8
        )  # hidden column of this TMEM lane (32-row block shuffle)
        lead = (
            q // 8
        ) % 2 == 0  # owns the even hidden column of a pair (partner lane q + 8 has hcol + 1)
        acc_st = make_pipeline_state(PipelineUserType.Consumer, NUM_ACC)
        for t in cutlass.range(bidx, num_tiles, gdx, unroll=1):
            y, mt = self._unit(t, m_tiles)
            ey = e0
            if t != bidx:
                ey = _ld_s32(cta_batch_addr + Int64(y) * 4)
            limit = _ld_s32(cta_limit_addr + Int64(y) * 4)
            s = cutlass.Float32(1.0)
            if cutlass.const_expr(not self.mx):
                s = _ld_nc_f32(scale_addr + Int64(ey) * 4)
            cute.arch.mbarrier_wait(acc_full + acc_st.index, acc_st.phase)
            tAcc = cute.flat_divide(
                cute.make_tensor(tmem_ptr + acc_st.index * TILE_N, tCtAcc_fake.layout)[
                    ((None, None), 0, 0)
                ],
                epi_tile,
            )
            cute.copy(
                tiled_copy_t2r, thr_copy_t2r.partition_S(tAcc)[(None, None, None, 0, 0)], rAcc
            )
            cute.arch.fence_view_async_tmem_load()
            cute.arch.mbarrier_arrive(acc_empty + acc_st.index)
            acc_st.advance()
            col = Int64(mt * TILE_M + hcol)
            for j in cutlass.range_constexpr(TILE_N):
                partner = _shfl_down8_f32(rAcc[j])
                r = y * TILE_N + j
                if lead:
                    if r < limit:
                        if cutlass.const_expr(self.mx and self.zero_tail):
                            packed = _pack_bf16x2_tail(rAcc[j], partner)
                        elif cutlass.const_expr(self.mx):
                            packed = _pack_bf16x2(rAcc[j], partner)
                        elif cutlass.const_expr(self.zero_tail):
                            packed = _scale_pack_bf16x2_tail(rAcc[j], partner, s)
                        else:
                            packed = _scale_pack_bf16x2(rAcc[j], partner, s)
                        _st_global_b32(c_addr + (Int64(r) * Int64(h_total) + col) * 2, packed)


MoeLowMFc2.kernel.set_name_prefix(
    MoeLowMFc2.__name__, remove_cutlass_symbol=True, keep_mangled_name=False
)

_COMPILED = {}


def num_sms(device: Optional[torch.device] = None) -> int:
    """SMs of ``device`` the persistent grid spans: all but those ``cute_dsl_utils.sm_reserve()`` keeps out."""
    import torch

    from ...cute_dsl_utils import sm_reserve

    return torch.cuda.get_device_properties(device).multi_processor_count - sm_reserve()


def supports(
    w2_shape: Tuple[int, ...], cubin_k_tile: int, mx: bool = False, k_valid: Optional[int] = None
) -> bool:
    """Whether :func:`moe_lowm_fc2` reproduces the FC2 cubin of tile K ``cubin_k_tile`` on uint8 FC2 weights
    [E, H, I / 2] with ``k_valid`` valid columns."""
    _, h, half_k = w2_shape
    k = 2 * half_k
    tile_k, sf_vec = (MX_TILE_K, MX_SF_VEC) if mx else (TILE_K, SF_VEC)
    k_valid = k if k_valid is None else k_valid
    return (
        h % TILE_M == 0
        and k % (4 * sf_vec) == 0
        and 0 < k_valid <= k
        and k_valid % sf_vec == 0
        and cubin_k_tile % tile_k == 0
    )


def moe_lowm_fc2(
    act: torch.Tensor,
    act_sf: torch.Tensor,
    w2: torch.Tensor,
    w2_sf: torch.Tensor,
    scale: Optional[torch.Tensor],
    cta_batch: torch.Tensor,
    cta_limit: torch.Tensor,
    num_non_exiting: torch.Tensor,
    out: torch.Tensor,
    cubin_k_tile: Optional[int] = None,
    mx: bool = False,
    k_valid: Optional[int] = None,
    mma_k: int = 0,
) -> torch.Tensor:
    """FC2 of the trtllm-gen MoE path, bit for bit the FC2 cubin of tile K ``cubin_k_tile`` (None: the kernel's)
    and MMA K ``mma_k`` (0: the SM100 one).
    ``act`` [rows, I/2] uint8 (E2M1 x2; ``mx``: [rows, I] E4M3), ``act_sf`` 8x4 E4M3 (``mx``: UE8M0) scales (uint8),
    ``w2`` [E, H, I/2] uint8, ``w2_sf`` [E, H, I/16] (``mx``: I/32) 128x4 scales, ``scale`` [E] fp32 (``mx``: None),
    tables int32 (``cta_batch`` / ``cta_limit`` per token tile, ``num_non_exiting`` [1]), ``out`` [padded rows, H] bf16
    with at least the total padded rows (rows of a tile past its limit are not written). ``k_valid``: the FC2 reads
    that many of the I columns (``mx``)."""
    import torch

    tile_k, sf_vec = (MX_TILE_K, MX_SF_VEC) if mx else (TILE_K, SF_VEC)
    cubin_k_tile = tile_k if cubin_k_tile is None else cubin_k_tile
    rows, act_cols = act.shape
    e, h, half_k = w2.shape
    k = 2 * half_k
    k_valid = k if k_valid is None else k_valid
    if act_cols != (k if mx else half_k) or not supports(w2.shape, cubin_k_tile, mx, k_valid):
        raise ValueError(
            f"unsupported FC2 shape rows {rows} H {h} I {k} (valid {k_valid}) E {e}, "
            f"cubin K tile {cubin_k_tile}"
        )
    if (
        out.dim() != 2
        or out.shape[1] != h
        or out.dtype != torch.bfloat16
        or not out.is_contiguous()
    ):
        raise ValueError("out must be a contiguous bf16 [padded rows, H] tensor")
    if not mx and scale is None:
        raise ValueError("scale is required for NVFP4 FC2")
    k_tiles = -(-k_valid // tile_k)
    # A cubin's zero-filled K tail adds an exact +0, which the kernel re-applies when it has no tail of its own.
    zero_tail = k_valid % cubin_k_tile != 0 and k_valid % tile_k == 0
    grid_ctas = num_sms(act.device) * CTAS_PER_SM
    ptrs = (
        gmem_ptr(w2, cutlass.Float4E2M1FN, 32),
        gmem_ptr(w2_sf, cutlass.Float8E8M0FNU if mx else cutlass.Float8E4M3FN, 16),
        gmem_ptr(act, cutlass.Float8E4M3FN if mx else cutlass.Float4E2M1FN, 32),
    )
    addrs = (
        Int64(act_sf.data_ptr()),
        Int64(out.data_ptr()),
        Int64(0 if scale is None else scale.data_ptr()),
        Int64(cta_batch.data_ptr()),
        Int64(cta_limit.data_ptr()),
        Int64(num_non_exiting.data_ptr()),
        Int32(cta_batch.numel()),
    )
    problem = (Int32(h), Int32(k), Int32(e), Int32(rows), Int32(k_valid))
    stream = cuda.CUstream(torch.cuda.current_stream().cuda_stream)
    use_pdl = get_env_enable_pdl()
    key = (mx, k, k_tiles, zero_tail, use_pdl, mma_k)
    fn = _COMPILED.get(key)
    if fn is None:
        if torch.cuda.is_current_stream_capturing():
            raise RuntimeError("compile the low-M MoE FC2 before CUDA graph capture")
        kern = MoeLowMFc2(
            mx,
            k_tiles,
            k // (4 * sf_vec),
            zero_tail,
            MX_NUM_STAGES if mx else NUM_STAGES,
            use_pdl,
            mma_k,
        )
        fn = cute.compile(kern, *ptrs, *addrs, problem, Int32(grid_ctas), stream)
        _COMPILED[key] = fn
    fn(*ptrs, *addrs, problem, Int32(grid_ctas), stream)
    return out
