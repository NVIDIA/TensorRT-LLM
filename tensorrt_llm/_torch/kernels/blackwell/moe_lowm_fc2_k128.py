# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Routed MoE FC2 for decode-sized batches, bit-identical to the trtllm-gen tile-8 FC2 cubins: NVFP4, and with
``mx`` MXFP4 weights x MXFP8 activations; it runs behind the CuTe FC1 (``moe_lowm_fc1``). On SM103 the TRTLLM-Gen
NVFP4 runner's six-row decode pair (``moe/fused_moe/trtllm_gen/sm103_decode_pair``) runs it with the K-64 MMA of the
sm100f cubins."""

from __future__ import annotations

from typing import TYPE_CHECKING, Optional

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

from tensorrt_llm._torch.cute_dsl_utils import gmem_ptr
from tensorrt_llm._torch.kernels.blackwell.moe_decode_front import _st_shared
from tensorrt_llm._torch.kernels.blackwell.moe_lowm_fc1 import (
    LowMBlockScaledBase,
    _s2t_copy_bcast,
    _tcgen05_after_sync,
    _tcgen05_before_sync,
)
from tensorrt_llm._torch.kernels.blackwell.moe_lowm_fc2 import (
    _fence_proxy_async_smem,
    _ld_b32,
    _mbar_expect_tx,
    _pack_bf16x2,
    _pack_bf16x2_tail,
    _prefetch_bulk_l2,
    _scale_pack_bf16x2_tail,
    _shfl_down8_f32,
    num_sms,
    supports,
)
from tensorrt_llm._torch.kernels.blackwell.utils import TRTLLM_ENABLE_PDL

if TYPE_CHECKING:
    import torch
from tensorrt_llm._torch.kernels.blackwell.ptx_helpers import (
    _ld_nc_f32,
    _ld_s32,
    _policy_evict_first,
    _policy_evict_last,
    _scale_pack_bf16x2,
    _st_global_b32_hint,
    s2t_copy,
)

from . import moe_route_fold as _fold

TILE_M = 128
TILE_N = 8
TILE_K = 256
SF_VEC = 16
SF_ATOM_K = 4 * SF_VEC  # K of one 128x4 scale atom (4 TMEM columns)
MX_TILE_K = 128
MX_SF_VEC = 32
MX_NUM_STAGES = 5  # the five K tiles of a 640-column FC2 in flight at once
EPI_WARP0 = 4
NUM_ACC = 2
NUM_STAGES = 4  # K stages per CTA
CTAS_PER_SM = 2


def _shfl_down16_b32(v: Int32) -> Int32:
    return cute.arch.inline_ptx(
        "shfl.sync.down.b32 {$w0}, {$r0}, 16, 0x1f, 0xffffffff;",
        write_only_types=[Int32],
        read_only_args=[v],
    )


def _st_global_v2_b32_hint(addr: Int64, w0: Int32, w1: Int32, pol: Int64) -> None:
    cute.arch.inline_ptx(
        "st.global.L2::cache_hint.v2.b32 [{$r0}], {{$r1}, {$r2}}, {$r3};",
        read_only_args=[addr, w0, w1, pol],
    )


class MoeLowMFc2Nvfp4(LowMBlockScaledBase):
    """Routed NVFP4 (``mx``: MXFP4 x MXFP8) FC2, tile 128 (hidden) x 8 (rows) x ``tile_k``, with the cubins'
    block-scaled MMAs in their K order, ``num_stages`` K stages per CTA."""

    def __init__(
        self,
        k_tiles: int,
        k_groups: int,
        zero_tail: bool,
        use_pdl: bool = True,
        mma_k: int = 64,
        mx: bool = False,
        num_stages: int = NUM_STAGES,
        batch_b_scales: bool = True,
        wide_prefetch: int = 1,
        ctas_per_sm: int = CTAS_PER_SM,
        skip_tail: bool = True,
        early_exit: bool = False,
        k_valid_exact: Optional[int] = None,
        bounded_epilogue: bool = False,
        fold_flag: bool = False,
        tmem_fences: bool = False,
        single_unit: bool = False,
    ):
        # behind FC1's routing fold: thread 0 waits for the writer CTA's flag, and the last reader re-arms it
        self.fold_flag = fold_flag
        # tcgen05 fences around every TMEM accumulator hand-off between the MMA and epilogue warps
        self.tmem_fences = tmem_fences
        # a grid of one block per unit: a block takes its own unit or none (the host checks the grid)
        self.single_unit = single_unit
        if mma_k not in ((64,) if mx else (64, 128)):
            raise ValueError(f"unsupported MMA K {mma_k}")
        # MMA K: NVFP4 64 (sm100f) or 128 (sm107a 2x-K, which accumulates unlike two K-64 MMAs); mx 64
        self.mx = mx
        self.mma_k = mma_k
        # the SM 10.7 MMAs, whose scales go to TMEM with the explicit warpx4 replication on the shared-memory side
        self.sm107_mma = mma_k == (64 if mx else 128)
        self.use_pdl = use_pdl
        self.k_tiles = k_tiles
        self.k_groups = k_groups  # 4-scale groups per activation row (I / (4 sf_vec))
        self.zero_tail = zero_tail
        self.tile_k = MX_TILE_K if mx else TILE_K
        self.sf_vec = MX_SF_VEC if mx else SF_VEC
        self.gps = self.tile_k // (4 * self.sf_vec)  # 4-scale groups per K tile
        self.num_stages = num_stages
        self.batch_b_scales = batch_b_scales
        self.wide_prefetch = wide_prefetch
        self.ctas_per_sm = ctas_per_sm if not self.mx else CTAS_PER_SM
        self.skip_tail = bool(skip_tail)
        self.early_exit = bool(early_exit)
        self.k_valid_exact = (
            k_valid_exact if k_valid_exact is not None else (k_groups * 4 * self.sf_vec)
        )
        self.bounded_epilogue = bool(bounded_epilogue) and not self.mx
        self.cta_group = tcgen05.CtaGroup.ONE
        self.acc_dtype = cutlass.Float32
        self.threads_per_cta = 256
        self.sfb_n = 128  # SFB rows per stage: one whole 128-row scale atom; rows 8.. are not written and not read

    def _setup_attributes(self):
        self.tiled_mma = self._make_tiled_mma(TILE_N)
        mma_inst_k = cute.size(self.tiled_mma.shape_mnk, mode=[2])
        if mma_inst_k != self.mma_k:
            raise ValueError(f"tiled MMA K {mma_inst_k} != {self.mma_k}")
        self.mma_inst_tile_k = self.tile_k // mma_inst_k
        # 4 TMEM columns per 128x4 scale atom; a K-128 NVFP4 MMA reads two atoms; room for one atom per MMA in any case
        slots = max(self.tile_k // (4 * self.sf_vec), self.mma_inst_tile_k)
        self.num_sfa_tmem_cols = (TILE_M // 32) * slots
        self.num_sfb_tmem_cols = (self.sfb_n // 32) * slots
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
            self.tiled_mma, tiler, self.a_dtype, self.num_stages
        )
        self.b_smem_layout_staged = sm100_utils.make_smem_layout_b(
            self.tiled_mma, tiler, self.b_dtype, self.num_stages
        )
        self.sfa_smem_layout_staged = blockscaled_utils.make_smem_layout_sfa(
            self.tiled_mma, tiler, self.sf_vec, self.num_stages
        )
        self.mma_tiler_sfb = (TILE_M, self.sfb_n, self.tile_k)
        self.tiled_mma_sfb = self._make_tiled_mma(self.sfb_n)
        self.sfb_smem_layout_staged = blockscaled_utils.make_smem_layout_sfb(
            self.tiled_mma_sfb, self.mma_tiler_sfb, self.sf_vec, self.num_stages
        )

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
        fold_flag_addr: Int64,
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
            fold_flag_addr,
        ).launch(
            grid=[grid_ctas, 1, 1],
            block=[self.threads_per_cta, 1, 1],
            cluster=(1, 1, 1),
            stream=stream,
            use_pdl=self.use_pdl,
            min_blocks_per_mp=self.ctas_per_sm,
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
        fold_flag_addr: Int64,
    ):
        warp_idx = cute.arch.make_warp_uniform(cute.arch.warp_idx())
        tidx, _, _ = cute.arch.thread_idx()
        bidx, _, _ = cute.arch.block_idx()
        gdx, _, _ = cute.arch.grid_dim()
        if cutlass.const_expr(self.fold_flag):
            _fold.fold_flag_wait(fold_flag_addr, tidx)
            cute.arch.barrier()
        m_tiles = h_total // TILE_M
        # routing tables before the dependency wait: the FC1 cubin triggers this launch only after its own routing wait
        n_ctas = _ld_s32(num_ctas_addr)
        num_tiles = n_ctas * m_tiles
        active = (
            (bidx < num_tiles) if cutlass.const_expr(self.early_exit) else cutlass.Boolean(True)
        )
        if not active:
            if bidx == 0:
                if cutlass.const_expr(self.use_pdl):
                    cute.arch.griddepcontrol_wait()
                    cute.arch.griddepcontrol_launch_dependents()
        y0f, _mt0 = self._unit(bidx, m_tiles)
        y0 = cutlass.min(y0f, max_ctas - 1)
        e0 = _ld_s32(cta_batch_addr + Int64(y0) * 4)
        if active:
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
        if active:
            if warp_idx == 0:
                with cute.arch.elect_one():
                    cute.arch.mbarrier_init(tmem_bar, 32 + 128)

        sA = smem.allocate_tensor(
            element_type=self.a_dtype,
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
        if active:
            # SFB: only rows 0..7 of each 128-row atom are written and read.
            sfb_base = sSFB.iterator.toint()
            pipeline_init_arrive(cluster_shape_mn=None, is_relaxed=True)
            pipeline_init_wait(cluster_shape_mn=None)
            cute.arch.barrier()

            if cutlass.const_expr(self.single_unit):
                # The unit loops run once on unit bidx, or not at all; every block keeps the PDL and TMEM protocol.
                # The second-unit prefetch stays off: bidx + 1 >= 1 >= num_tiles.
                num_tiles = Int32(1) if bidx < num_tiles else Int32(0)
                gdx = Int32(1)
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
                # L2 prefetch of this CTA's second tile's weights (wide_prefetch -1) and of up to three
                # late-launching CTAs' first tiles'
                lane = cute.arch.lane_idx()
                if cutlass.const_expr(self.wide_prefetch == -1):
                    t = bidx + gdx
                    if lane < 2:
                        if t < num_tiles:
                            yq, mq = self._unit(t, m_tiles)
                            ey = Int64(_ld_s32(cta_batch_addr + Int64(yq) * 4))
                            mt = Int64(mq)
                            a_tile = Int64(TILE_M) * Int64(k_total // 2)
                            s_tile = Int64(TILE_M) * Int64(k_total // self.sf_vec)
                            if lane == 0:
                                _prefetch_bulk_l2(
                                    a_base + (ey * Int64(m_tiles) + mt) * a_tile, Int32(a_tile)
                                )
                            else:
                                _prefetch_bulk_l2(
                                    sfa_base + (ey * Int64(m_tiles) + mt) * s_tile, Int32(s_tile)
                                )
                else:
                    # Lanes 0..1: second tile (bidx + gdx); lanes 2..7: up to 3 late CTAs' first tiles
                    slot = lane // 2
                    t = bidx + gdx
                    cond = Int32(1)
                    if slot == 1:
                        t = gdx - 1 - bidx
                        cond = Int32(1) if bidx * 2 < gdx else Int32(0)
                    elif slot == 2:
                        t = bidx + gdx // 4
                        cond = Int32(1) if bidx * 4 < gdx else Int32(0)
                    elif slot == 3:
                        t = bidx + gdx // 2
                        cond = Int32(1) if bidx * 4 < gdx else Int32(0)
                    if lane < 8:
                        if cond != 0:
                            if t < num_tiles:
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
                                        sfa_base + (ey * Int64(m_tiles) + mt) * s_tile,
                                        Int32(s_tile),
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
        wp = _policy_evict_first()
        ey = e0
        first = 0 if cutlass.const_expr(self.single_unit) else bidx
        for unit in cutlass.range(first, num_tiles, gdx, unroll=1):
            t = bidx if cutlass.const_expr(self.single_unit) else unit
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
                    cache_policy=wp,
                )
                cute.copy(
                    tma_atom_sfa,
                    tAgSFA[(None, mt, kt, ey)],
                    tAsSFA[(None, st.index)],
                    tma_bar_ptr=ab_full + st.index,
                    cache_policy=wp,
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
        """FC1 output and its 8x4 scales after griddepcontrol.wait: the activation TMA of every K tile, then lane l
        writes row l % 8's scales into the stages' 128x4 atoms and the warp arrives as the second producer."""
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
        first = 0 if cutlass.const_expr(self.single_unit) else bidx
        for unit in cutlass.range(first, num_tiles, gdx, unroll=1):
            t = bidx if cutlass.const_expr(self.single_unit) else unit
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
                if cutlass.const_expr(self.batch_b_scales):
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
                        for kt in cutlass.range_constexpr(self.k_tiles):
                            cute.arch.mbarrier_arrive(ab_full + (i0 + kt) % self.num_stages)
                else:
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
            tiled_mma.shape_mnk,
            self.sf_vec,
            cute.slice_(sfa_smem_layout_staged, (None, None, None, 0)),
        )
        tCtSFB_layout = blockscaled_utils.make_tmem_layout_sfb(
            tiled_mma,
            tiled_mma.shape_mnk,
            self.sf_vec,
            cute.slice_(sfb_smem_layout_staged, (None, None, None, 0)),
        )
        tCtSFA = cute.make_tensor(
            cute.recast_ptr(tmem_ptr + sfa_col, dtype=self.sf_dtype), tCtSFA_layout
        )
        tCtSFB = cute.make_tensor(
            cute.recast_ptr(tmem_ptr + sfb_col, dtype=self.sf_dtype), tCtSFB_layout
        )
        if cutlass.const_expr(self.sm107_mma):
            copy_sfa, tCsSFA_s2t, tCtSFA_s2t = _s2t_copy_bcast(
                sSFA, tCtSFA, self.cta_group, self.sf_dtype
            )
            copy_sfb, tCsSFB_s2t, tCtSFB_s2t = _s2t_copy_bcast(
                sSFB, tCtSFB, self.cta_group, self.sf_dtype
            )
        else:
            copy_sfa, tCsSFA_s2t, tCtSFA_s2t = s2t_copy(sSFA, tCtSFA, self.cta_group, self.sf_dtype)
            copy_sfb, tCsSFB_s2t, tCtSFB_s2t = s2t_copy(sSFB, tCtSFB, self.cta_group, self.sf_dtype)
        num_kphases = cute.size(tCrA, mode=[2])
        k_step: cutlass.Constexpr = self.tile_k // num_kphases
        ab_st = make_pipeline_state(PipelineUserType.Consumer, self.num_stages)
        acc_st = make_pipeline_state(PipelineUserType.Producer, NUM_ACC)
        first = 0 if cutlass.const_expr(self.single_unit) else bidx
        for _t in cutlass.range(first, num_tiles, gdx, unroll=1):
            cute.arch.mbarrier_wait(acc_empty + acc_st.index, acc_st.phase)
            if cutlass.const_expr(self.tmem_fences):
                _tcgen05_after_sync()
            tCtAcc = cute.make_tensor(tmem_ptr + acc_st.index * TILE_N, tCtAcc_fake.layout)
            tiled_mma.set(tcgen05.Field.ACCUMULATE, False)
            for kt in cutlass.range_constexpr(self.k_tiles):
                cute.arch.mbarrier_wait(ab_full + ab_st.index, ab_st.phase)
                cute.copy(copy_sfa, tCsSFA_s2t[(None, None, None, None, ab_st.index)], tCtSFA_s2t)
                cute.copy(copy_sfb, tCsSFB_s2t[(None, None, None, None, ab_st.index)], tCtSFB_s2t)
                rem_k: cutlass.Constexpr = self.k_valid_exact - kt * self.tile_k
                kp_lim: cutlass.Constexpr = (
                    min(num_kphases, (rem_k + k_step - 1) // k_step)
                    if (self.skip_tail and rem_k > 0)
                    else num_kphases
                )
                for kp in cutlass.range(kp_lim, unroll_full=True):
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
        # free TMEM once the epilogue has its pointer and has read the last slots, without a trailing CTA barrier
        cute.arch.mbarrier_wait(tmem_bar, 0)
        if cutlass.const_expr(self.single_unit):
            n_done = num_tiles
        else:
            n_done = (num_tiles - 1 - bidx) // gdx + 1 if bidx < num_tiles else Int32(0)
        for _s in cutlass.range_constexpr(NUM_ACC):
            if n_done > _s:
                _uses = (n_done - 1 - _s) // NUM_ACC + 1
                cute.arch.mbarrier_wait(acc_empty + _s, (_uses - 1) & 1)
        if cutlass.const_expr(self.tmem_fences):
            _tcgen05_after_sync()
        cute.arch.dealloc_tmem(tmem_ptr, self.num_tmem_cols)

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
        lead4 = q < 8
        acc_st = make_pipeline_state(PipelineUserType.Consumer, NUM_ACC)
        op = _policy_evict_last()
        first = 0 if cutlass.const_expr(self.single_unit) else bidx
        for unit in cutlass.range(first, num_tiles, gdx, unroll=1):
            t = bidx if cutlass.const_expr(self.single_unit) else unit
            y, mt = self._unit(t, m_tiles)
            ey = e0
            if t != bidx:
                ey = _ld_s32(cta_batch_addr + Int64(y) * 4)
            limit = _ld_s32(cta_limit_addr + Int64(y) * 4)
            s = cutlass.Float32(1.0)
            if cutlass.const_expr(not self.mx):
                s = _ld_nc_f32(scale_addr + Int64(ey) * 4)
            cute.arch.mbarrier_wait(acc_full + acc_st.index, acc_st.phase)
            if cutlass.const_expr(self.tmem_fences):
                _tcgen05_after_sync()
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
            if cutlass.const_expr(self.tmem_fences):
                _tcgen05_before_sync()
            cute.arch.mbarrier_arrive(acc_empty + acc_st.index)
            acc_st.advance()
            col = Int64(mt * TILE_M + hcol)
            for j in cutlass.range_constexpr(TILE_N):
                r = y * TILE_N + j
                run_j = (
                    (r < limit)
                    if cutlass.const_expr(self.bounded_epilogue)
                    else cutlass.Boolean(True)
                )
                if run_j:
                    partner = _shfl_down8_f32(rAcc[j])
                    if cutlass.const_expr(self.mx):
                        # two lanes' column pairs go out as one 64-bit store
                        if cutlass.const_expr(self.zero_tail):
                            packed = _pack_bf16x2_tail(rAcc[j], partner)
                        else:
                            packed = _pack_bf16x2(rAcc[j], partner)
                        hi_packed = _shfl_down16_b32(packed)
                        if lead4:
                            if r < limit:
                                _st_global_v2_b32_hint(
                                    c_addr + (Int64(r) * Int64(h_total) + col) * 2,
                                    packed,
                                    hi_packed,
                                    op,
                                )
                    else:
                        if lead:
                            if cutlass.const_expr(self.bounded_epilogue) or (r < limit):
                                if cutlass.const_expr(self.zero_tail):
                                    packed = _scale_pack_bf16x2_tail(rAcc[j], partner, s)
                                else:
                                    packed = _scale_pack_bf16x2(rAcc[j], partner, s)
                                _st_global_b32_hint(
                                    c_addr + (Int64(r) * Int64(h_total) + col) * 2, packed, op
                                )


_COMPILED = {}


def moe_lowm_fc2(
    act: torch.Tensor,
    act_sf: torch.Tensor,
    w2: torch.Tensor,
    w2_sf: torch.Tensor,
    scale: torch.Tensor,
    cta_batch: torch.Tensor,
    cta_limit: torch.Tensor,
    num_non_exiting: torch.Tensor,
    out: torch.Tensor,
    cubin_k_tile: Optional[int] = None,
    mma_k: int = 64,
    mx: bool = False,
    k_valid: Optional[int] = None,
    batch_b_scales: bool = True,
    wide_prefetch: int = 1,
    num_stages: Optional[int] = None,
    ctas_per_sm: Optional[int] = None,
    skip_tail: bool = True,
    early_exit: bool = False,
    bounded_epilogue: bool = False,
    fold_flag: Optional[torch.Tensor] = None,
    reserve_sms: int = 0,
    tmem_fences: bool = False,
    single_unit: bool = False,
) -> torch.Tensor:
    """FC2 of the trtllm-gen MoE path, bit for bit the FC2 cubin of tile K ``cubin_k_tile`` (None: the kernel's), on the
    MoE runner's tensors and routing tables; rows of a tile past its limit are not written. ``tmem_fences`` adds
    tcgen05 fences around the TMEM accumulator hand-offs; with ``single_unit`` each block of the 360-block grid of six
    rows over nine EP4 tiles takes at most its own unit."""
    import torch

    rows, act_cols = act.shape
    skip_tail = bool(skip_tail)
    tile_k, sf_vec = (MX_TILE_K, MX_SF_VEC) if mx else (TILE_K, SF_VEC)
    cubin_k_tile = tile_k if cubin_k_tile is None else cubin_k_tile
    e, h, half_k = w2.shape
    k = 2 * half_k
    k_valid = k if k_valid is None else k_valid
    if act_cols != (k if mx else half_k) or not supports(w2.shape, cubin_k_tile, mx, k_valid):
        raise ValueError(
            f"unsupported FC2 shape rows {rows} H {h} I {k} (valid {k_valid}) E {e}, cubin K tile {cubin_k_tile}"
        )
    if (
        out.dim() != 2
        or out.shape[1] != h
        or out.dtype != torch.bfloat16
        or not out.is_contiguous()
    ):
        raise ValueError("out must be a contiguous bf16 [padded rows, H] tensor")
    k_tiles = -(-k_valid // tile_k)
    stages = (MX_NUM_STAGES if mx else NUM_STAGES) if num_stages is None else int(num_stages)
    cps = CTAS_PER_SM if ctas_per_sm is None else int(ctas_per_sm)
    if mx:
        cps = CTAS_PER_SM
    # A cubin's zero-filled K tail adds an exact +0, which the kernel re-applies when it has no tail of its own.
    rem_last = k_valid - (k_tiles - 1) * tile_k
    num_kphases = tile_k // mma_k
    skipped_tail = (
        skip_tail and (rem_last < tile_k) and ((rem_last + mma_k - 1) // mma_k < num_kphases)
    )
    zero_tail = (k_valid % cubin_k_tile != 0) and (k_valid % tile_k == 0 or skipped_tail)
    grid_ctas = max(1, (num_sms(act.device) - max(0, int(reserve_sms))) * cps)
    if single_unit and not (
        (h, k, k_valid, cubin_k_tile, e, rows, mma_k) == (5120, 576, 576, 256, 384, 72, 64)
        and (grid_ctas, stages, cps, wide_prefetch) == (360, 3, 3, -1)
        and TRTLLM_ENABLE_PDL
        and not mx
        and not early_exit
        and fold_flag is None
        and skip_tail
        and zero_tail
        and bounded_epilogue
        and batch_b_scales
        and scale is not None
        and scale.shape == (384,)
        and w2_sf.shape == (384, 5120, 36)
        and act_sf.numel() == rows * 36
        and num_non_exiting.numel() == 1
        and cta_batch.numel() == cta_limit.numel() == 9
        and (h // TILE_M) * cta_batch.numel() == grid_ctas
        and act.device == w2.device == w2_sf.device == cta_batch.device
        and torch.cuda.get_device_capability(act.device) == (10, 3)
    ):
        raise ValueError("the single-unit FC2 takes the 360-block SM103 EP4 launch only")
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
        Int64(fold_flag.data_ptr() if fold_flag is not None else 0),
    )
    problem = (Int32(h), Int32(k), Int32(e), Int32(rows), Int32(k_valid))
    stream = cuda.CUstream(torch.cuda.current_stream().cuda_stream)
    use_pdl = TRTLLM_ENABLE_PDL
    key = (
        mx,
        k,
        k_tiles,
        k_valid if skip_tail else k,
        zero_tail,
        use_pdl,
        mma_k,
        batch_b_scales,
        wide_prefetch,
        stages,
        cps,
        skip_tail,
        early_exit,
        bool(bounded_epilogue),
        fold_flag is not None,
        tmem_fences,
        single_unit,
    )
    fn = _COMPILED.get(key)
    if fn is None:
        if torch.cuda.is_current_stream_capturing():
            raise RuntimeError("compile the low-M MoE FC2 before CUDA graph capture")
        kern = MoeLowMFc2Nvfp4(
            k_tiles,
            k // (4 * sf_vec),
            zero_tail,
            use_pdl,
            mma_k,
            mx,
            stages,
            batch_b_scales,
            wide_prefetch,
            cps,
            skip_tail,
            early_exit,
            k_valid_exact=k_valid,
            bounded_epilogue=bool(bounded_epilogue),
            fold_flag=fold_flag is not None,
            tmem_fences=tmem_fences,
            single_unit=single_unit,
        )
        fn = cute.compile(kern, *ptrs, *addrs, problem, Int32(grid_ctas), stream)
        _COMPILED[key] = fn
    fn(*ptrs, *addrs, problem, Int32(grid_ctas), stream)
    return out
