# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
# http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
"""Grouped O-A on SM107. The MMA applies K32 weight scales before FP32 promotion.
The two accumulator stages and the scale factors require the SM107 tensor memory layout."""

from functools import cache

import cuda.bindings.driver as cuda
import cutlass
import cutlass.cute as cute
import cutlass.pipeline as pipeline
import cutlass.utils as utils
import cutlass.utils.blackwell_helpers as sm100_utils
import cutlass.utils.blockscaled_layout as blockscaled_utils
import cutlass.utils.rubin_helpers as sm107_utils
import torch
from cutlass._mlir.dialects import llvm
from cutlass.cute.nvgpu import cpasync, tcgen05
from cutlass.cutlass_dsl import Float32, Int32, Int64, T, dsl_user_op
from cutlass.pipeline import pipeline_init_arrive, pipeline_init_wait

from tensorrt_llm._torch.kernels.blackwell.blockwise_gemm.blockwise_gemm_n256 import (
    Sm100BlockwiseGemmMxfp8N256Kernel,
    _fma_f32x2,
    _mxfp8_store_shared_b128,
    _pack_f32x2,
)
from tensorrt_llm._torch.kernels.blackwell.utils import make_ptr

_SF_VEC = 32  # one UE8M0 weight code per row and 32 channels
_UNIT_CODE_WORD = 0x7F7F7F7F  # four UE8M0 codes 127 (2^0)
# Leave L1 space for the promotion warps to prefetch the activation scales.
_SMEM_BUDGET = 227 * 1024


@dsl_user_op
def _ld_global_nc_f32x4(gaddr: Int64, *, loc=None, ip=None):
    """Prefetch four adjacent FP32 scales without moving the load past the MMA wait."""
    out = llvm.inline_asm(
        llvm.StructType.get_literal([T.f32()] * 4),
        [Int64(gaddr).ir_value(loc=loc, ip=ip)],
        "ld.global.nc.v4.f32 {$0, $1, $2, $3}, [$4];",
        "=f,=f,=f,=f,l",
        has_side_effects=True,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )
    return tuple(Float32(llvm.extractvalue(T.f32(), out, [i], loc=loc, ip=ip)) for i in range(4))


class Sm107NativeScaleOaN256Kernel(Sm100BlockwiseGemmMxfp8N256Kernel):
    """Use K64 block-scaled MMA with a unit A scale and the grouped GEMM's MXFP8 epilogue."""

    def __init__(self, sfa_token_major: bool):
        super().__init__()
        self.arch = "sm_107"
        self.num_tmem_alloc_cols = cute.arch.get_max_tmem_alloc_cols(self.arch)
        self.sfa_token_major = sfa_token_major
        self.mx_sf_dtype = cutlass.Float8E8M0FNU
        self.num_smem_capacity = _SMEM_BUDGET
        # With token-major scales each promotion thread reads its own row.
        self.use_scale_pipe = not sfa_token_major

    def _make_tiled_mma(self, cta_group=None, mn=None):
        """The block-scaled MXF8 K64 MMA: 2-CTA 256x256 (or the given group and M, N)."""
        return sm107_utils.make_blockscaled_trivial_tiled_mma(
            self.a_dtype,
            self.b_dtype,
            self.a_major_mode,
            self.b_major_mode,
            self.mx_sf_dtype,
            _SF_VEC,
            self.cta_group if cta_group is None else cta_group,
            (256, 256, 64) if mn is None else (*mn, 64),
        )

    def _make_tiled_mma_sfb(self):
        """The 1-CTA MMA whose B partition tiles the scale-factor loads: 128 x 256 (each CTA holds all 256 N)."""
        return self._make_tiled_mma(tcgen05.CtaGroup.ONE, (128, 256))

    def _setup_attributes(self):
        """Tiled MMA, tile shapes, stage counts, shared- and tensor-memory layouts."""
        tiled_mma = self._make_tiled_mma()
        mma_inst_shape_k = cute.size(tiled_mma.shape_mnk, mode=[2])
        mma_inst_tile_k = (
            128 // mma_inst_shape_k
        )  # every k-block stays 128 deep, the A scale granularity
        self.mma_tiler = (256, 256, mma_inst_shape_k * mma_inst_tile_k)
        self.mma_tiler_sfb = (128, 256, self.mma_tiler[2])
        self.cta_tile_shape_mnk = (
            self.mma_tiler[0] // cute.size(tiled_mma.thr_id.shape),
            self.mma_tiler[1],
            self.mma_tiler[2],
        )
        if self.cta_tile_shape_mnk != (128, 256, 128):
            raise ValueError(
                f"Unexpected CTA tile {self.cta_tile_shape_mnk}, expected (128, 256, 128)"
            )
        self.cluster_layout_vmnk = cute.tiled_divide(
            cute.make_layout((*self.cluster_shape_mn, 1)), (tiled_mma.thr_id.shape,)
        )
        tiled_mma_sfb = self._make_tiled_mma_sfb()
        self.cluster_layout_sfb_vmnk = cute.tiled_divide(
            cute.make_layout((*self.cluster_shape_mn, 1)), (tiled_mma_sfb.thr_id.shape,)
        )

        # A's FP32 scales: one per row and 128-deep k-block.
        self.scale_granularity_m = 1
        self.scale_granularity_k = 128
        self.scale_m_per_tile = self.cta_tile_shape_mnk[0] // self.scale_granularity_m
        self.scale_k_per_tile = self.cta_tile_shape_mnk[2] // self.scale_granularity_k

        self.num_mcast_ctas_a = cute.size(self.cluster_layout_vmnk.shape[2])
        self.num_mcast_ctas_b = cute.size(self.cluster_layout_vmnk.shape[1])
        self.is_a_mcast = self.num_mcast_ctas_a > 1
        self.is_b_mcast = self.num_mcast_ctas_b > 1

        self.epi_tile = (self.cta_tile_shape_mnk[0], self.tmem_load_columns)
        self.out_tile = (self.cta_tile_shape_mnk[0], 128)

        self.num_acc_stage = 2
        self.num_scale_stage = 8
        self.num_tile_stage = 2

        self.out_smem_layout_staged = sm100_utils.make_smem_layout_epi(
            cutlass.Float8E4M3FN, utils.LayoutEnum.ROW_MAJOR, self.out_tile, 2
        )
        a_one = sm100_utils.make_smem_layout_a(tiled_mma, self.mma_tiler, self.a_dtype, 1)
        b_one = sm100_utils.make_smem_layout_b(tiled_mma, self.mma_tiler, self.b_dtype, 1)
        sfb_one = blockscaled_utils.make_smem_layout_sfb(tiled_mma, self.mma_tiler, _SF_VEC, 1)
        ab_bytes_per_stage = (
            cute.size_in_bytes(self.a_dtype, a_one)
            + cute.size_in_bytes(self.b_dtype, b_one)
            + cute.size_in_bytes(self.mx_sf_dtype, sfb_one)
        )
        out_bytes = cute.size_in_bytes(cutlass.Float8E4M3FN, self.out_smem_layout_staged)
        # The unit A codes: one stage, copied to tensor memory once.
        self.sfa1_smem_layout = blockscaled_utils.make_smem_layout_sfa(
            tiled_mma, self.mma_tiler, _SF_VEC, 1
        )
        sfa1_bytes = (
            (cute.size_in_bytes(self.mx_sf_dtype, self.sfa1_smem_layout) + 1023) // 1024 * 1024
        )
        if self.sfa_token_major:
            scale_bytes = 1024  # sSFA keeps one element (its 1 KiB-aligned slot)
        else:
            scale_bytes = (
                (self.scale_m_per_tile * (self.sfa_dtype.width // 8) * self.num_scale_stage + 1023)
                // 1024
                * 1024
            )
        reserved_bytes = 1024
        self.num_ab_stage = (
            self.num_smem_capacity - reserved_bytes - out_bytes - scale_bytes - sfa1_bytes
        ) // ab_bytes_per_stage

        self.a_smem_layout_staged = sm100_utils.make_smem_layout_a(
            tiled_mma, self.mma_tiler, self.a_dtype, self.num_ab_stage
        )
        self.b_smem_layout_staged = sm100_utils.make_smem_layout_b(
            tiled_mma, self.mma_tiler, self.b_dtype, self.num_ab_stage
        )
        self.sfb_smem_layout_staged = blockscaled_utils.make_smem_layout_sfb(
            tiled_mma, self.mma_tiler, _SF_VEC, self.num_ab_stage
        )
        sfa_stride = 0 if self.sfa_token_major else 1
        self.sfa_smem_layout_staged = cute.make_layout(
            (
                (self.scale_granularity_m, self.scale_m_per_tile),
                (self.scale_granularity_k, self.scale_k_per_tile),
                self.num_scale_stage,
            ),
            stride=(
                (0, self.scale_k_per_tile * sfa_stride),
                (0, sfa_stride),
                self.scale_k_per_tile * self.scale_m_per_tile * sfa_stride,
            ),
        )

        # Tensor memory: [0, 512) the two accumulator stages, then the A and B scale factors.
        self.tCtSFA_layout = blockscaled_utils.make_tmem_layout_sfa(
            tiled_mma,
            self.mma_tiler,
            _SF_VEC,
            cute.slice_(self.sfa1_smem_layout, (None, None, None, 0)),
        )
        self.tCtSFB_layout = blockscaled_utils.make_tmem_layout_sfb(
            tiled_mma,
            self.mma_tiler,
            _SF_VEC,
            cute.slice_(self.sfb_smem_layout_staged, (None, None, None, 0)),
        )
        self.num_sfa_tmem_cols = (
            cute.cosize(cute.recast_layout(32, self.mx_sf_dtype.width, self.tCtSFA_layout))
            & 0x0000FFFF
        )
        self.num_sfb_tmem_cols = (
            cute.cosize(cute.recast_layout(32, self.mx_sf_dtype.width, self.tCtSFB_layout))
            & 0x0000FFFF
        )
        self.num_accumulator_tmem_cols = self.cta_tile_shape_mnk[1] * self.num_acc_stage
        if (
            self.num_accumulator_tmem_cols + self.num_sfa_tmem_cols + self.num_sfb_tmem_cols
            > self.num_tmem_alloc_cols
        ):
            raise ValueError(
                "The accumulators and scale factors do not fit SM107's 576 TMEM columns"
            )

    @cute.jit
    def __call__(
        self,
        a: cute.Tensor,
        b: cute.Tensor,
        c: cute.Tensor,
        sfa: cute.Tensor,
        sfb_mx: cute.Pointer,
        max_active_clusters: cutlass.Constexpr,
        stream: cuda.CUstream,
        out_sf: cute.Tensor,
    ):
        """Set up the TMA atoms, the grid and the shared storage, then launch the kernel."""
        self.a_dtype = a.element_type
        self.b_dtype = b.element_type
        self.sfa_dtype = sfa.element_type
        self.a_major_mode = utils.LayoutEnum.from_tensor(a).mma_major_mode()
        self.b_major_mode = utils.LayoutEnum.from_tensor(b).mma_major_mode()
        self.c_layout = utils.LayoutEnum.from_tensor(c)
        if cutlass.const_expr(c.element_type is not cutlass.Float8E4M3FN):
            raise TypeError("Sm107NativeScaleOaN256Kernel needs a Float8E4M3FN C")
        if cutlass.const_expr(out_sf.element_type.width != 8):
            raise TypeError("Sm107NativeScaleOaN256Kernel needs byte output scales")
        if cutlass.const_expr(self.c_layout != utils.LayoutEnum.ROW_MAJOR):
            raise TypeError("Sm107NativeScaleOaN256Kernel needs a row-major (N-contiguous) C")
        if cutlass.const_expr(
            self.a_dtype != self.b_dtype or self.a_dtype is not cutlass.Float8E4M3FN
        ):
            raise TypeError("Sm107NativeScaleOaN256Kernel needs E4M3 A and B")
        if cutlass.const_expr(
            self.sfa_token_major
            and (
                not cute.is_static(sfa.layout.stride[1])
                or sfa.layout.stride[1] != 1
                or not cute.is_static(sfa.shape[1])
                or sfa.shape[1] % 4 != 0
                or not cute.is_static(sfa.layout.stride[0])
                or sfa.layout.stride[0] % 4 != 0
            )
        ):
            raise ValueError(
                "Token-major SFA needs a unit K-block stride, a static K / 128 that is a multiple of 4 and 16-B rows"
            )
        if cutlass.const_expr(not cute.is_static(b.shape[0]) or b.shape[0] % 256 != 0):
            raise ValueError(
                "Sm107NativeScaleOaN256Kernel needs a static N that is a multiple of 256"
            )
        if cutlass.const_expr(not cute.is_static(b.shape[1]) or b.shape[1] % 128 != 0):
            raise ValueError(
                "Sm107NativeScaleOaN256Kernel needs a static K that is a multiple of 128"
            )

        self._setup_attributes()

        tiled_mma = self._make_tiled_mma()
        tiled_mma_sfb = self._make_tiled_mma_sfb()
        atom_thr_size = cute.size(tiled_mma.thr_id.shape)

        a_op = self._get_tma_atom_kind(atom_thr_size, self.is_a_mcast)
        a_smem_layout = cute.slice_(self.a_smem_layout_staged, (None, None, None, 0))
        tma_atom_a, tma_tensor_a = cute.nvgpu.make_tiled_tma_atom_A(
            a_op, a, a_smem_layout, self.mma_tiler, tiled_mma, self.cluster_layout_vmnk.shape
        )
        b_op = self._get_tma_atom_kind(atom_thr_size, self.is_b_mcast)
        b_smem_layout = cute.slice_(self.b_smem_layout_staged, (None, None, None, 0))
        tma_atom_b, tma_tensor_b = cute.nvgpu.make_tiled_tma_atom_B(
            b_op, b, b_smem_layout, self.mma_tiler, tiled_mma, self.cluster_layout_vmnk.shape
        )
        # B's codes: ((Atom_N, Rest_N), (Atom_K, Rest_K), L) over the swizzled bytes.
        sfb_tensor = cute.make_tensor(
            sfb_mx, blockscaled_utils.tile_atom_to_shape_SF(b.shape, _SF_VEC)
        )
        sfb_op = sm100_utils.cluster_shape_to_tma_atom_SFB(self.cluster_shape_mn, tiled_mma.thr_id)
        sfb_smem_layout = cute.slice_(self.sfb_smem_layout_staged, (None, None, None, 0))
        tma_atom_sfb, tma_tensor_sfb = cute.nvgpu.make_tiled_tma_atom_B(
            sfb_op,
            sfb_tensor,
            sfb_smem_layout,
            self.mma_tiler_sfb,
            tiled_mma_sfb,
            self.cluster_layout_sfb_vmnk.shape,
            internal_type=cutlass.Int16,
        )
        a_copy_size = cute.size_in_bytes(self.a_dtype, a_smem_layout)
        b_copy_size = cute.size_in_bytes(self.b_dtype, b_smem_layout)
        sfb_copy_size = cute.size_in_bytes(self.mx_sf_dtype, sfb_smem_layout)
        self.num_tma_load_bytes = (a_copy_size + b_copy_size + sfb_copy_size) * atom_thr_size

        out_smem_layout = cute.slice_(self.out_smem_layout_staged, (None, None, 0))
        c_cta_v_layout = cute.composition(cute.make_identity_layout(c.shape), self.out_tile)
        tma_atom_c, tma_tensor_c = cpasync.make_tiled_tma_atom(
            cpasync.CopyBulkTensorTileS2GOp(), c, out_smem_layout, c_cta_v_layout
        )

        tensor_sfa = cute.make_tensor(
            sfa.iterator,
            cute.make_layout(
                (
                    (self.scale_granularity_m, sfa.shape[0]),
                    (self.scale_granularity_k, sfa.shape[1]),
                    sfa.shape[2],
                ),
                stride=(
                    (0, sfa.layout.stride[0]),
                    (0, sfa.layout.stride[1]),
                    sfa.layout.stride[2],
                ),
            ),
        )

        self.tile_sched_params, grid = self._compute_grid(
            c,
            self.cta_tile_shape_mnk,
            self.cluster_shape_mn,
            max_active_clusters,
            self.swizzle_size,
            self.raster_along_m,
        )

        self.buffer_align_bytes = 1024

        @cute.struct
        class SharedStorage:
            sInfo: cute.struct.Align[
                cute.struct.MemRange[cutlass.Int32, 4 * self.num_tile_stage], 1
            ]
            ab_mbar_ptr: cute.struct.MemRange[cutlass.Int64, self.num_ab_stage * 2]
            scale_mbar_ptr: cute.struct.MemRange[cutlass.Int64, self.num_scale_stage * 2]
            acc_mbar_ptr: cute.struct.MemRange[cutlass.Int64, self.num_acc_stage * 2]
            tile_info_mbar_ptr: cute.struct.MemRange[cutlass.Int64, self.num_tile_stage * 2]
            tmem_dealloc_mbar_ptr: cutlass.Int64
            tmem_holding_buf: cutlass.Int32
            sOut: cute.struct.Align[
                cute.struct.MemRange[
                    cutlass.Float8E4M3FN, cute.cosize(self.out_smem_layout_staged.outer)
                ],
                self.buffer_align_bytes,
            ]
            sA: cute.struct.Align[
                cute.struct.MemRange[self.a_dtype, cute.cosize(self.a_smem_layout_staged.outer)],
                self.buffer_align_bytes,
            ]
            sB: cute.struct.Align[
                cute.struct.MemRange[self.b_dtype, cute.cosize(self.b_smem_layout_staged.outer)],
                self.buffer_align_bytes,
            ]
            sSFBmx: cute.struct.Align[
                cute.struct.MemRange[self.mx_sf_dtype, cute.cosize(self.sfb_smem_layout_staged)],
                self.buffer_align_bytes,
            ]
            sSFA1: cute.struct.Align[
                cute.struct.MemRange[self.mx_sf_dtype, cute.cosize(self.sfa1_smem_layout)],
                self.buffer_align_bytes,
            ]
            sSFA: cute.struct.Align[
                cute.struct.MemRange[self.sfa_dtype, cute.cosize(self.sfa_smem_layout_staged)],
                self.buffer_align_bytes,
            ]

        self.shared_storage = SharedStorage

        self.kernel(
            tiled_mma,
            tiled_mma_sfb,
            tma_atom_a,
            tma_tensor_a,
            tma_atom_b,
            tma_tensor_b,
            tma_atom_sfb,
            tma_tensor_sfb,
            tma_atom_c,
            tma_tensor_c,
            tensor_sfa,
            self.cluster_layout_vmnk,
            self.cluster_layout_sfb_vmnk,
            self.a_smem_layout_staged,
            self.b_smem_layout_staged,
            self.sfb_smem_layout_staged,
            self.sfa1_smem_layout,
            self.out_smem_layout_staged,
            self.sfa_smem_layout_staged,
            self.tCtSFA_layout,
            self.tCtSFB_layout,
            self.tile_sched_params,
            out_sf,
        ).launch(
            grid=grid,
            block=[self.threads_per_cta, 1, 1],
            cluster=(*self.cluster_shape_mn, 1),
            smem=self.shared_storage.size_in_bytes(),
            stream=stream,
            min_blocks_per_mp=1,
        )
        return

    def _s2t_copy_and_partition(self, sSF: cute.Tensor, tSF: cute.Tensor):
        """The tcgen05.cp copy of scale factors from shared to tensor memory and its partitions."""
        tCsSF_compact = cute.filter_zeros(sSF)
        tCtSF_compact = cute.filter_zeros(tSF)
        copy_atom_s2t = cute.make_copy_atom(tcgen05.Cp4x32x128bOp(self.cta_group), self.mx_sf_dtype)
        tiled_copy_s2t = tcgen05.make_s2t_copy(copy_atom_s2t, tCtSF_compact)
        thr_copy_s2t = tiled_copy_s2t.get_slice(0)
        tCsSF_compact_s2t_ = thr_copy_s2t.partition_S(tCsSF_compact)
        tCsSF_compact_s2t = tcgen05.get_s2t_smem_desc_tensor(tiled_copy_s2t, tCsSF_compact_s2t_)
        tCtSF_compact_s2t = thr_copy_s2t.partition_D(tCtSF_compact)
        return tiled_copy_s2t, tCsSF_compact_s2t, tCtSF_compact_s2t

    @cute.kernel
    def kernel(
        self,
        tiled_mma: cute.TiledMma,
        tiled_mma_sfb: cute.TiledMma,
        tma_atom_a: cute.CopyAtom,
        mA_mkl: cute.Tensor,
        tma_atom_b: cute.CopyAtom,
        mB_nkl: cute.Tensor,
        tma_atom_sfb: cute.CopyAtom,
        mSFB_nkl: cute.Tensor,
        tma_atom_c: cute.CopyAtom,
        mC_mnl: cute.Tensor,
        mSFA_mkl: cute.Tensor,
        cluster_layout_vmnk: cute.Layout,
        cluster_layout_sfb_vmnk: cute.Layout,
        a_smem_layout_staged: cute.ComposedLayout,
        b_smem_layout_staged: cute.ComposedLayout,
        sfb_smem_layout_staged: cute.Layout,
        sfa1_smem_layout: cute.Layout,
        out_smem_layout_staged: cute.ComposedLayout,
        sfa_smem_layout_staged: cute.Layout,
        tCtSFA_layout: cute.Layout,
        tCtSFB_layout: cute.Layout,
        tile_sched_params: utils.PersistentTileSchedulerParams,
        out_sf: cute.Tensor,
    ):
        """Stage B scales with the operands. Apply the FP32 A scale after each K128 sum."""
        warp_idx = cute.arch.warp_idx()
        warp_idx = cute.arch.make_warp_uniform(warp_idx)
        lane_idx = cute.arch.lane_idx()

        if warp_idx == self.tma_warp_id:
            cpasync.prefetch_descriptor(tma_atom_a)
            cpasync.prefetch_descriptor(tma_atom_b)
            cpasync.prefetch_descriptor(tma_atom_sfb)
            cpasync.prefetch_descriptor(tma_atom_c)

        use_2cta_instrs = cute.size(tiled_mma.thr_id.shape) == 2

        bidx, bidy, bidz = cute.arch.block_idx()
        mma_tile_coord_v = bidx % cute.size(tiled_mma.thr_id.shape)
        is_leader_cta = mma_tile_coord_v == 0
        cta_rank_in_cluster = cute.arch.make_warp_uniform(cute.arch.block_idx_in_cluster())
        block_in_cluster_coord_vmnk = cluster_layout_vmnk.get_flat_coord(cta_rank_in_cluster)
        block_in_cluster_coord_sfb_vmnk = cluster_layout_sfb_vmnk.get_flat_coord(
            cta_rank_in_cluster
        )
        tidx, _, _ = cute.arch.thread_idx()

        smem = utils.SmemAllocator()
        storage = smem.allocate(self.shared_storage)

        tmem_dealloc_mbar_ptr = storage.tmem_dealloc_mbar_ptr
        tmem_holding_buf = storage.tmem_holding_buf

        ab_pipeline_producer_group = pipeline.CooperativeGroup(pipeline.Agent.Thread)
        num_tma_producer = self.num_mcast_ctas_a + self.num_mcast_ctas_b - 1
        ab_pipeline_consumer_group = pipeline.CooperativeGroup(
            pipeline.Agent.Thread, num_tma_producer
        )
        ab_pipeline = pipeline.PipelineTmaUmma.create(
            barrier_storage=storage.ab_mbar_ptr.data_ptr(),
            num_stages=self.num_ab_stage,
            producer_group=ab_pipeline_producer_group,
            consumer_group=ab_pipeline_consumer_group,
            tx_count=self.num_tma_load_bytes,
            cta_layout_vmnk=cluster_layout_vmnk,
            defer_sync=True,
        )

        scale_pipeline_producer_group = pipeline.CooperativeGroup(
            pipeline.Agent.Thread, self.threads_per_warp * 1
        )
        scale_pipeline_consumer_group = pipeline.CooperativeGroup(
            pipeline.Agent.Thread, self.num_acc_update_threads
        )
        scale_pipeline = pipeline.PipelineCpAsync.create(
            barrier_storage=storage.scale_mbar_ptr.data_ptr(),
            num_stages=self.num_scale_stage,
            producer_group=scale_pipeline_producer_group,
            consumer_group=scale_pipeline_consumer_group,
            defer_sync=True,
        )

        acc_pipeline_producer_group = pipeline.CooperativeGroup(pipeline.Agent.Thread)
        num_acc_consumer_threads = len(self.acc_update_warp_id) * (2 if use_2cta_instrs else 1)
        acc_pipeline_consumer_group = pipeline.CooperativeGroup(
            pipeline.Agent.Thread, num_acc_consumer_threads
        )
        acc_pipeline = pipeline.PipelineUmmaAsync.create(
            barrier_storage=storage.acc_mbar_ptr.data_ptr(),
            num_stages=self.num_acc_stage,
            producer_group=acc_pipeline_producer_group,
            consumer_group=acc_pipeline_consumer_group,
            cta_layout_vmnk=cluster_layout_vmnk,
            defer_sync=True,
        )

        tile_info_pipeline_producer_group = pipeline.CooperativeGroup(
            pipeline.Agent.Thread, self.threads_per_warp * 1
        )
        tile_info_pipeline_consumer_group = pipeline.CooperativeGroup(
            pipeline.Agent.Thread, self.threads_wo_sched
        )
        tile_info_pipeline = pipeline.PipelineAsync.create(
            barrier_storage=storage.tile_info_mbar_ptr.data_ptr(),
            num_stages=self.num_tile_stage,
            producer_group=tile_info_pipeline_producer_group,
            consumer_group=tile_info_pipeline_consumer_group,
            defer_sync=True,
        )

        tmem = utils.TmemAllocator(
            tmem_holding_buf,
            barrier_for_retrieve=self.tmem_alloc_barrier,
            allocator_warp_id=self.acc_update_warp_id[0],
            is_two_cta=use_2cta_instrs,
            two_cta_tmem_dealloc_mbar_ptr=tmem_dealloc_mbar_ptr,
            arch=self.arch,
        )

        # Both CTAs must publish their unit codes before the leader issues tcgen05.cp.
        sSFA1 = storage.sSFA1.get_tensor(sfa1_smem_layout)
        if warp_idx == self.mma_warp_id:
            sfa1_words = cute.cosize(sfa1_smem_layout) // 4
            sfa1_ptr = cute.recast_ptr(storage.sSFA1.data_ptr(), dtype=cutlass.Int32)
            for word in cutlass.range(lane_idx * 4, sfa1_words, 32 * 4, unroll=1):
                _mxfp8_store_shared_b128(
                    sfa1_ptr + word,
                    Int32(_UNIT_CODE_WORD),
                    Int32(_UNIT_CODE_WORD),
                    Int32(_UNIT_CODE_WORD),
                    Int32(_UNIT_CODE_WORD),
                )
            cute.arch.fence_proxy("async.shared", space="cta")

        pipeline_init_arrive(cluster_shape_mn=self.cluster_shape_mn, is_relaxed=False)

        sOut = storage.sOut.get_tensor(
            out_smem_layout_staged.outer, swizzle=out_smem_layout_staged.inner
        )
        sA = storage.sA.get_tensor(a_smem_layout_staged.outer, swizzle=a_smem_layout_staged.inner)
        sB = storage.sB.get_tensor(b_smem_layout_staged.outer, swizzle=b_smem_layout_staged.inner)
        sSFBmx = storage.sSFBmx.get_tensor(sfb_smem_layout_staged)
        sSFA = storage.sSFA.get_tensor(sfa_smem_layout_staged)
        info_layout = cute.make_layout((4, self.num_tile_stage), stride=(1, 4))
        sInfo = storage.sInfo.get_tensor(info_layout)

        a_full_mcast_mask = None
        b_full_mcast_mask = None
        sfb_full_mcast_mask = None
        if cutlass.const_expr(self.is_a_mcast or self.is_b_mcast or use_2cta_instrs):
            a_full_mcast_mask = cpasync.create_tma_multicast_mask(
                cluster_layout_vmnk, block_in_cluster_coord_vmnk, mcast_mode=2
            )
            b_full_mcast_mask = cpasync.create_tma_multicast_mask(
                cluster_layout_vmnk, block_in_cluster_coord_vmnk, mcast_mode=1
            )
            sfb_full_mcast_mask = cpasync.create_tma_multicast_mask(
                cluster_layout_sfb_vmnk, block_in_cluster_coord_sfb_vmnk, mcast_mode=1
            )

        # (bM, bK, loopM, loopK, loopL)
        gA_mkl = cute.local_tile(
            mA_mkl, cute.slice_(self.mma_tiler, (None, 0, None)), (None, None, None)
        )
        # (bN, bK, loopN, loopK, loopL)
        gB_nkl = cute.local_tile(
            mB_nkl, cute.slice_(self.mma_tiler, (0, None, None)), (None, None, None)
        )
        gSFB_nkl = cute.local_tile(
            mSFB_nkl, cute.slice_(self.mma_tiler_sfb, (0, None, None)), (None, None, None)
        )
        # (bM, bN, loopM, loopN, loopL)
        gC_mnl = cute.local_tile(
            mC_mnl, cute.slice_(self.mma_tiler, (None, None, 0)), (None, None, None)
        )
        gSFA_mkl = cute.local_tile(
            mSFA_mkl, cute.slice_(self.cta_tile_shape_mnk, (None, 0, None)), (None, None, None)
        )
        cSFA_mkl = cute.make_identity_tensor(cute.shape(mSFA_mkl))
        cSFA = cute.local_tile(
            cSFA_mkl, cute.slice_(self.cta_tile_shape_mnk, (None, 0, None)), (None, None, None)
        )
        k_tile_cnt = cute.size(gA_mkl, mode=[3])

        thr_mma = tiled_mma.get_slice(mma_tile_coord_v)
        thr_mma_sfb = tiled_mma_sfb.get_slice(mma_tile_coord_v)
        tCgA = thr_mma.partition_A(gA_mkl)
        tCgB = thr_mma.partition_B(gB_nkl)
        tCgSFB = thr_mma_sfb.partition_B(gSFB_nkl)
        tCgC = thr_mma.partition_C(gC_mnl)

        a_cta_layout = cute.make_layout(cute.slice_(cluster_layout_vmnk, (0, 0, None, 0)).shape)
        tAsA, tAgA = cpasync.tma_partition(
            tma_atom_a,
            block_in_cluster_coord_vmnk[2],
            a_cta_layout,
            cute.group_modes(sA, 0, 3),
            cute.group_modes(tCgA, 0, 3),
        )
        b_cta_layout = cute.make_layout(cute.slice_(cluster_layout_vmnk, (0, None, 0, 0)).shape)
        tBsB, tBgB = cpasync.tma_partition(
            tma_atom_b,
            block_in_cluster_coord_vmnk[1],
            b_cta_layout,
            cute.group_modes(sB, 0, 3),
            cute.group_modes(tCgB, 0, 3),
        )
        sfb_cta_layout = cute.make_layout(
            cute.slice_(cluster_layout_sfb_vmnk, (0, None, 0, 0)).shape
        )
        tBsSFB, tBgSFB = cpasync.tma_partition(
            tma_atom_sfb,
            block_in_cluster_coord_sfb_vmnk[1],
            sfb_cta_layout,
            cute.group_modes(sSFBmx, 0, 3),
            cute.group_modes(tCgSFB, 0, 3),
        )
        tBsSFB = cute.filter_zeros(tBsSFB)
        tBgSFB = cute.filter_zeros(tBgSFB)

        atom_copy = cute.make_copy_atom(
            cute.nvgpu.cpasync.CopyG2SOp(),
            mSFA_mkl.element_type,
            num_bits_per_copy=mSFA_mkl.element_type.width,
        )
        tiled_copy_sfa = cute.make_tiled_copy_tv(
            atom_copy, cute.make_layout((32,)), cute.make_layout((1,))
        )
        thr_copy_sfa = tiled_copy_sfa.get_slice(lane_idx)
        tAgSFA_mkl = thr_copy_sfa.partition_S(gSFA_mkl)
        tAsSFA = thr_copy_sfa.partition_D(sSFA)
        tAcSFA = thr_copy_sfa.partition_S(cSFA)

        tCrA = tiled_mma.make_fragment_A(sA)
        tCrB = tiled_mma.make_fragment_B(sB)
        acc_shape = tiled_mma.partition_shape_C(self.mma_tiler[:2])
        tCtAcc_fake = tiled_mma.make_fragment_C(cute.append(acc_shape, self.num_acc_stage))

        pipeline_init_wait(cluster_shape_mn=self.cluster_shape_mn)

        # Scheduler warp
        if warp_idx == self.sched_warp_id:
            cute.arch.warpgroup_reg_dealloc(self.num_regs_sched_warps)
            tile_sched = utils.StaticPersistentTileScheduler.create(
                tile_sched_params, cute.arch.block_idx(), cute.arch.grid_dim()
            )
            work_tile = tile_sched.initial_work_tile_info()
            tile_info_producer_state = pipeline.make_pipeline_state(
                pipeline.PipelineUserType.Producer, self.num_tile_stage
            )
            while work_tile.is_valid_tile:
                tile_sched.advance_to_next_work()
                work_tile = tile_sched.get_current_work()
                tile_info_pipeline.producer_acquire(tile_info_producer_state)
                cur_tile_coord = work_tile.tile_idx
                with cute.arch.elect_one():
                    sInfo[(0, tile_info_producer_state.index)] = cur_tile_coord[0]
                    sInfo[(1, tile_info_producer_state.index)] = cur_tile_coord[1]
                    sInfo[(2, tile_info_producer_state.index)] = cur_tile_coord[2]
                    sInfo[(3, tile_info_producer_state.index)] = cutlass.Int32(
                        work_tile.is_valid_tile
                    )
                cute.arch.fence_proxy("async.shared", space="cta")
                self.sched_sync_barrier.arrive_and_wait()
                tile_info_pipeline.producer_commit(tile_info_producer_state)
                tile_info_producer_state.advance()
            tile_info_pipeline.producer_tail(tile_info_producer_state)

        # TMA stages the weights and their scales together.
        if warp_idx == self.tma_warp_id:
            cute.arch.warpgroup_reg_dealloc(self.num_regs_uniform_warps)
            tile_sched = utils.StaticPersistentTileScheduler.create(
                tile_sched_params, cute.arch.block_idx(), cute.arch.grid_dim()
            )
            work_tile = tile_sched.initial_work_tile_info()
            ab_producer_state = pipeline.make_pipeline_state(
                pipeline.PipelineUserType.Producer, self.num_ab_stage
            )
            tile_info_consumer_state = pipeline.make_pipeline_state(
                pipeline.PipelineUserType.Consumer, self.num_tile_stage
            )
            tile_info = cute.make_rmem_tensor((4,), cutlass.Int32)
            cur_tile_coord = work_tile.tile_idx
            tile_info[0] = cur_tile_coord[0]
            tile_info[1] = cur_tile_coord[1]
            tile_info[2] = cur_tile_coord[2]
            tile_info[3] = work_tile.is_valid_tile
            is_valid_tile = cutlass.Boolean(1)
            is_valid_tile = tile_info[3] == 1

            while is_valid_tile:
                mma_tile_coord_mnl = (
                    tile_info[0] // cute.size(tiled_mma.thr_id.shape),
                    tile_info[1],
                    tile_info[2],
                )
                tAgA_slice = tAgA[(None, mma_tile_coord_mnl[0], None, mma_tile_coord_mnl[2])]
                tBgB_slice = tBgB[(None, mma_tile_coord_mnl[1], None, mma_tile_coord_mnl[2])]
                tBgSFB_slice = tBgSFB[(None, mma_tile_coord_mnl[1], None, mma_tile_coord_mnl[2])]

                ab_producer_state.reset_count()
                peek_ab_empty_status = cutlass.Boolean(1)
                if ab_producer_state.count < k_tile_cnt:
                    peek_ab_empty_status = ab_pipeline.producer_try_acquire(ab_producer_state)
                for k_tile in cutlass.range(0, k_tile_cnt, 1, unroll=1):
                    tAgA_k = tAgA_slice[(None, ab_producer_state.count)]
                    tBgB_k = tBgB_slice[(None, ab_producer_state.count)]
                    tBgSFB_k = tBgSFB_slice[(None, ab_producer_state.count)]
                    tAsA_pipe = tAsA[(None, ab_producer_state.index)]
                    tBsB_pipe = tBsB[(None, ab_producer_state.index)]
                    tBsSFB_pipe = tBsSFB[(None, ab_producer_state.index)]
                    tma_bar = ab_pipeline.producer_get_barrier(ab_producer_state)
                    ab_pipeline.producer_acquire(ab_producer_state, peek_ab_empty_status)
                    ab_producer_state.advance()
                    peek_ab_empty_status = cutlass.Boolean(1)
                    if ab_producer_state.count < k_tile_cnt:
                        peek_ab_empty_status = ab_pipeline.producer_try_acquire(ab_producer_state)
                    cute.copy(
                        tma_atom_a,
                        tAgA_k,
                        tAsA_pipe,
                        tma_bar_ptr=tma_bar,
                        mcast_mask=a_full_mcast_mask,
                    )
                    cute.copy(
                        tma_atom_b,
                        tBgB_k,
                        tBsB_pipe,
                        tma_bar_ptr=tma_bar,
                        mcast_mask=b_full_mcast_mask,
                    )
                    cute.copy(
                        tma_atom_sfb,
                        tBgSFB_k,
                        tBsSFB_pipe,
                        tma_bar_ptr=tma_bar,
                        mcast_mask=sfb_full_mcast_mask,
                    )

                tile_info_pipeline.consumer_wait(tile_info_consumer_state)
                for idx in cutlass.range(4, unroll_full=True):
                    tile_info[idx] = sInfo[(idx, tile_info_consumer_state.index)]
                is_valid_tile = tile_info[3] == 1
                cute.arch.fence_proxy("async.shared", space="cta")
                tile_info_pipeline.consumer_release(tile_info_consumer_state)
                tile_info_consumer_state.advance()

            ab_pipeline.producer_tail(ab_producer_state)

        # The scale warp handles group-major A scales only.
        if warp_idx == self.scale_warp_id:
            cute.arch.warpgroup_reg_dealloc(self.num_regs_uniform_warps)
            tile_sched = utils.StaticPersistentTileScheduler.create(
                tile_sched_params, cute.arch.block_idx(), cute.arch.grid_dim()
            )
            work_tile = tile_sched.initial_work_tile_info()
            scale_producer_state = pipeline.make_pipeline_state(
                pipeline.PipelineUserType.Producer, self.num_scale_stage
            )
            tile_info_consumer_state = pipeline.make_pipeline_state(
                pipeline.PipelineUserType.Consumer, self.num_tile_stage
            )
            tile_info = cute.make_rmem_tensor((4,), cutlass.Int32)
            cur_tile_coord = work_tile.tile_idx
            tile_info[0] = cur_tile_coord[0]
            tile_info[1] = cur_tile_coord[1]
            tile_info[2] = cur_tile_coord[2]
            tile_info[3] = work_tile.is_valid_tile
            is_valid_tile = cutlass.Boolean(1)
            is_valid_tile = tile_info[3] == 1

            while is_valid_tile:
                if cutlass.const_expr(self.use_scale_pipe):
                    tApSFA = cute.make_rmem_tensor(
                        cute.make_layout(
                            cute.filter_zeros(cute.slice_(tAsSFA, (None, None, None, 0))).shape
                        ),
                        cutlass.Boolean,
                    )
                    scale_producer_state.reset_count()
                    peek_scale_empty_status = cutlass.Boolean(1)
                    if scale_producer_state.count < k_tile_cnt:
                        peek_scale_empty_status = scale_pipeline.producer_try_acquire(
                            scale_producer_state
                        )
                    for k_tile in cutlass.range(0, k_tile_cnt, 1, unroll=1):
                        tAsSFA_pipe = cute.filter_zeros(
                            tAsSFA[(None, None, None, scale_producer_state.index)]
                        )
                        tAgSFA_k = cute.filter_zeros(
                            tAgSFA_mkl[
                                (
                                    None,
                                    None,
                                    None,
                                    tile_info[0],
                                    scale_producer_state.count,
                                    tile_info[2],
                                )
                            ]
                        )
                        tAcSFA_compact = cute.filter_zeros(
                            cute.slice_(
                                tAcSFA,
                                (
                                    None,
                                    None,
                                    None,
                                    tile_info[0],
                                    scale_producer_state.count,
                                    tile_info[2],
                                ),
                            )
                        )
                        for i in cutlass.range_constexpr(cute.size(tApSFA, mode=[1])):
                            tApSFA[((0, 0), i, (0, 0))] = cute.elem_less(
                                tAcSFA_compact[(i)][0], mSFA_mkl.shape[0]
                            )
                        scale_pipeline.producer_acquire(
                            scale_producer_state, peek_scale_empty_status
                        )
                        cute.copy(tiled_copy_sfa, tAgSFA_k, tAsSFA_pipe, pred=tApSFA)
                        scale_pipeline.producer_commit(scale_producer_state)
                        scale_producer_state.advance()
                        peek_scale_empty_status = cutlass.Boolean(1)
                        if scale_producer_state.count < k_tile_cnt:
                            peek_scale_empty_status = scale_pipeline.producer_try_acquire(
                                scale_producer_state
                            )

                tile_info_pipeline.consumer_wait(tile_info_consumer_state)
                for idx in cutlass.range(4, unroll_full=True):
                    tile_info[idx] = sInfo[(idx, tile_info_consumer_state.index)]
                is_valid_tile = tile_info[3] == 1
                cute.arch.fence_proxy("async.shared", space="cta")
                tile_info_pipeline.consumer_release(tile_info_consumer_state)
                tile_info_consumer_state.advance()

            if cutlass.const_expr(self.use_scale_pipe):
                scale_pipeline.producer_tail(scale_producer_state)

        # MMA warp
        if warp_idx == self.mma_warp_id:
            cute.arch.warpgroup_reg_dealloc(self.num_regs_uniform_warps)
            tmem.wait_for_alloc()
            tmem_ptr = tmem.retrieve_ptr(self.acc_dtype)
            tCtAcc_base = cute.make_tensor(tmem_ptr, tCtAcc_fake.layout)
            sfa_tmem_ptr = cute.recast_ptr(
                tmem_ptr + self.num_accumulator_tmem_cols, dtype=self.mx_sf_dtype
            )
            tCtSFA = cute.make_tensor(sfa_tmem_ptr, tCtSFA_layout)
            sfb_tmem_ptr = cute.recast_ptr(
                tmem_ptr + self.num_accumulator_tmem_cols + self.num_sfa_tmem_cols,
                dtype=self.mx_sf_dtype,
            )
            tCtSFB = cute.make_tensor(sfb_tmem_ptr, tCtSFB_layout)
            tiled_copy_s2t_sfa, tCsSFA_s2t, tCtSFA_s2t = self._s2t_copy_and_partition(sSFA1, tCtSFA)
            tiled_copy_s2t_sfb, tCsSFB_s2t, tCtSFB_s2t = self._s2t_copy_and_partition(
                sSFBmx, tCtSFB
            )
            # The unit A codes go to tensor memory once; every MMA reads them there.
            if is_leader_cta:
                cute.copy(tiled_copy_s2t_sfa, tCsSFA_s2t[(None, None, None, None, 0)], tCtSFA_s2t)

            tile_sched = utils.StaticPersistentTileScheduler.create(
                tile_sched_params, cute.arch.block_idx(), cute.arch.grid_dim()
            )
            work_tile = tile_sched.initial_work_tile_info()
            ab_consumer_state = pipeline.make_pipeline_state(
                pipeline.PipelineUserType.Consumer, self.num_ab_stage
            )
            acc_producer_state = pipeline.make_pipeline_state(
                pipeline.PipelineUserType.Producer, self.num_acc_stage
            )
            tile_info_consumer_state = pipeline.make_pipeline_state(
                pipeline.PipelineUserType.Consumer, self.num_tile_stage
            )
            tile_info = cute.make_rmem_tensor((4,), cutlass.Int32)
            cur_tile_coord = work_tile.tile_idx
            tile_info[0] = cur_tile_coord[0]
            tile_info[1] = cur_tile_coord[1]
            tile_info[2] = cur_tile_coord[2]
            tile_info[3] = work_tile.is_valid_tile
            is_valid_tile = cutlass.Boolean(1)
            is_valid_tile = tile_info[3] == 1

            while is_valid_tile:
                ab_consumer_state.reset_count()
                peek_ab_full_status = cutlass.Boolean(1)
                if ab_consumer_state.count < k_tile_cnt and is_leader_cta:
                    peek_ab_full_status = ab_pipeline.consumer_try_wait(ab_consumer_state)
                acc_producer_state.reset_count()
                peek_acc_empty_status = cutlass.Boolean(1)
                if ab_consumer_state.count < k_tile_cnt and is_leader_cta:
                    peek_acc_empty_status = acc_pipeline.producer_try_acquire(acc_producer_state)

                for k_tile in cutlass.range(0, k_tile_cnt, 1, unroll=1):
                    tCtAcc = tCtAcc_base[(None, None, None, acc_producer_state.index)]
                    if is_leader_cta:
                        acc_pipeline.producer_acquire(acc_producer_state, peek_acc_empty_status)
                    # Every k-block starts a fresh accumulation: the promotion warps apply A's scales.
                    tiled_mma.set(tcgen05.Field.ACCUMULATE, False)
                    if is_leader_cta:
                        ab_pipeline.consumer_wait(ab_consumer_state, peek_ab_full_status)
                        # This k-block's B codes to tensor memory (ordered before the MMAs that read them).
                        cute.copy(
                            tiled_copy_s2t_sfb,
                            tCsSFB_s2t[(None, None, None, None, ab_consumer_state.index)],
                            tCtSFB_s2t,
                        )
                        num_kphases = cute.size(tCrA, mode=[2])
                        for kphase_idx in cutlass.range(num_kphases, unroll_full=True):
                            kphase_coord = (None, None, kphase_idx, ab_consumer_state.index)
                            sf_kphase_coord = (None, None, kphase_idx)
                            tiled_mma.set(tcgen05.Field.SFA, tCtSFA[sf_kphase_coord].iterator)
                            tiled_mma.set(tcgen05.Field.SFB, tCtSFB[sf_kphase_coord].iterator)
                            cute.gemm(
                                tiled_mma, tCtAcc, tCrA[kphase_coord], tCrB[kphase_coord], tCtAcc
                            )
                            tiled_mma.set(tcgen05.Field.ACCUMULATE, True)
                        ab_pipeline.consumer_release(ab_consumer_state)

                    ab_consumer_state.advance()
                    peek_ab_full_status = cutlass.Boolean(1)
                    if ab_consumer_state.count < k_tile_cnt:
                        if is_leader_cta:
                            peek_ab_full_status = ab_pipeline.consumer_try_wait(ab_consumer_state)
                    if is_leader_cta:
                        acc_pipeline.producer_commit(acc_producer_state)
                    acc_producer_state.advance()
                    if acc_producer_state.count < k_tile_cnt:
                        if is_leader_cta:
                            peek_acc_empty_status = acc_pipeline.producer_try_acquire(
                                acc_producer_state
                            )

                tile_info_pipeline.consumer_wait(tile_info_consumer_state)
                for idx in cutlass.range(4, unroll_full=True):
                    tile_info[idx] = sInfo[(idx, tile_info_consumer_state.index)]
                is_valid_tile = tile_info[3] == 1
                cute.arch.fence_proxy("async.shared", space="cta")
                tile_info_pipeline.consumer_release(tile_info_consumer_state)
                tile_info_consumer_state.advance()

            acc_pipeline.producer_tail(acc_producer_state)

        # Promotion + MXFP8 epilogue warps
        if warp_idx <= self.acc_update_warp_id[-1]:
            cute.arch.warpgroup_reg_alloc(self.num_regs_acc_update_warps)
            tmem.allocate(self.num_tmem_alloc_cols)
            tmem.wait_for_alloc()
            tmem_ptr = tmem.retrieve_ptr(self.acc_dtype)

            warpgroup_idx = warp_idx // 4
            warp_in_group = warp_idx % 4
            epi_tidx = tidx % 128

            tCtAcc_base = cute.make_tensor(
                tmem_ptr + warpgroup_idx * self.out_tile[1], tCtAcc_fake.layout
            )
            tmem_load_atom = cute.make_copy_atom(
                tcgen05.copy.Ld32x32bOp(tcgen05.copy.Repetition(self.tmem_load_columns)),
                self.acc_dtype,
            )
            tAcc_epi = cute.flat_divide(tCtAcc_base[((None, None), 0, 0, None)], self.epi_tile)
            tiled_copy_t2r = tcgen05.make_tmem_copy(tmem_load_atom, tAcc_epi[(None, None, 0, 0, 0)])
            thr_copy_t2r = tiled_copy_t2r.get_slice(epi_tidx)
            tTR_tAcc_base = thr_copy_t2r.partition_S(tAcc_epi)
            gC_half = cute.flat_divide(tCgC[((None, None), 0, 0, None, None, None)], self.out_tile)[
                (None, None, 0, 0, None, None, None)
            ]
            gC_half_epi = cute.flat_divide(gC_half, self.epi_tile)
            tTR_gC = thr_copy_t2r.partition_D(gC_half_epi)
            tTR_rAcc = cute.make_rmem_tensor(
                tTR_gC[(None, None, None, 0, 0, 0, 0, 0)].shape, self.acc_dtype
            )
            acc_values = cute.make_tensor(
                tTR_rAcc.iterator, cute.make_layout((self.tmem_load_columns,))
            )
            num_subtiles = self.out_tile[1] // self.tmem_load_columns
            pairs_per_subtile = self.tmem_load_columns // 2
            final_pairs = cute.make_rmem_tensor((64,), cutlass.Int64)

            sSFA_rows = cute.make_tensor(
                sSFA.iterator,
                cute.make_layout(
                    (self.scale_m_per_tile, self.num_scale_stage), stride=(1, self.scale_m_per_tile)
                ),
            )

            gC_mnl_out = cute.flat_divide(
                tCgC[((None, None), 0, 0, None, None, None)], self.out_tile
            )
            bSG_sOut, bSG_gOut = cpasync.tma_partition(
                tma_atom_c,
                0,
                cute.make_layout(1),
                cute.group_modes(sOut, 0, 2),
                cute.group_modes(gC_mnl_out, 0, 2),
            )
            out_base_ptr = storage.sOut.data_ptr()

            tile_sched = utils.StaticPersistentTileScheduler.create(
                tile_sched_params, cute.arch.block_idx(), cute.arch.grid_dim()
            )
            work_tile = tile_sched.initial_work_tile_info()
            acc_consumer_state = pipeline.make_pipeline_state(
                pipeline.PipelineUserType.Consumer, self.num_acc_stage
            )
            scale_consumer_state = pipeline.make_pipeline_state(
                pipeline.PipelineUserType.Consumer, self.num_scale_stage
            )
            tile_info_consumer_state = pipeline.make_pipeline_state(
                pipeline.PipelineUserType.Consumer, self.num_tile_stage
            )
            tile_info = cute.make_rmem_tensor((4,), cutlass.Int32)
            cur_tile_coord = work_tile.tile_idx
            tile_info[0] = cur_tile_coord[0]
            tile_info[1] = cur_tile_coord[1]
            tile_info[2] = cur_tile_coord[2]
            tile_info[3] = work_tile.is_valid_tile
            is_valid_tile = cutlass.Boolean(1)
            is_valid_tile = tile_info[3] == 1
            if cutlass.const_expr(self.sfa_token_major):
                sfa_row_addr = self._sfa_row_address(
                    mSFA_mkl, tile_info, tiled_mma, mma_tile_coord_v, epi_tidx
                )
                sfa0, sfa1, sfa2, sfa3 = _ld_global_nc_f32x4(sfa_row_addr)
                nxt0, nxt1, nxt2, nxt3 = sfa0, sfa1, sfa2, sfa3

            while is_valid_tile:
                mma_tile_coord_mnl = (
                    tile_info[0] // cute.size(tiled_mma.thr_id.shape),
                    tile_info[1],
                    tile_info[2],
                )
                final_pairs.fill(0)

                peek_scale_full_status = cutlass.Boolean(1)
                if cutlass.const_expr(self.use_scale_pipe):
                    scale_consumer_state.reset_count()
                    if scale_consumer_state.count < k_tile_cnt:
                        peek_scale_full_status = scale_pipeline.consumer_try_wait(
                            scale_consumer_state
                        )
                acc_consumer_state.reset_count()
                peek_acc_full_status = cutlass.Boolean(1)
                if acc_consumer_state.count < k_tile_cnt:
                    peek_acc_full_status = acc_pipeline.consumer_try_wait(acc_consumer_state)

                k_per_chunk = 4 if self.sfa_token_major else 1
                for k_chunk in cutlass.range(0, k_tile_cnt // k_per_chunk, 1, unroll=1):
                    if cutlass.const_expr(self.sfa_token_major):
                        nxt0, nxt1, nxt2, nxt3 = _ld_global_nc_f32x4(
                            sfa_row_addr
                            + Int64(cutlass.min(k_chunk + 1, Int32(k_tile_cnt // 4 - 1)))
                            * Int64(16)
                        )
                    for k_in_chunk in cutlass.range_constexpr(k_per_chunk):
                        tTR_tAcc = tTR_tAcc_base[
                            (None, None, None, None, None, acc_consumer_state.index)
                        ]
                        tTR_tAcc = cute.group_modes(tTR_tAcc, 3, cute.rank(tTR_tAcc))

                        if cutlass.const_expr(self.sfa_token_major):
                            scale_a = (sfa0, sfa1, sfa2, sfa3)[k_in_chunk]
                        else:
                            scale_pipeline.consumer_wait(
                                scale_consumer_state, peek_scale_full_status
                            )
                            scale_a = sSFA_rows[(epi_tidx, scale_consumer_state.index)]
                        scale_pair = _pack_f32x2(scale_a, scale_a)

                        acc_pipeline.consumer_wait(acc_consumer_state, peek_acc_full_status)

                        for subtile_idx in cutlass.range_constexpr(num_subtiles):
                            cute.copy(
                                tiled_copy_t2r, tTR_tAcc[(None, None, None, subtile_idx)], tTR_rAcc
                            )
                            # final = acc * scale_a + final, one FMA per element in k order.
                            for pair_idx in cutlass.range_constexpr(pairs_per_subtile):
                                final_idx = subtile_idx * pairs_per_subtile + pair_idx
                                final_pairs[final_idx] = _fma_f32x2(
                                    scale_pair,
                                    _pack_f32x2(
                                        acc_values[2 * pair_idx], acc_values[2 * pair_idx + 1]
                                    ),
                                    final_pairs[final_idx],
                                )

                        if cutlass.const_expr(self.use_scale_pipe):
                            scale_pipeline.consumer_release(scale_consumer_state)
                            scale_consumer_state.advance()
                            peek_scale_full_status = cutlass.Boolean(1)
                            if scale_consumer_state.count < k_tile_cnt:
                                peek_scale_full_status = scale_pipeline.consumer_try_wait(
                                    scale_consumer_state
                                )

                        cute.arch.fence_view_async_tmem_load()
                        with cute.arch.elect_one():
                            acc_pipeline.consumer_release(acc_consumer_state)
                        acc_consumer_state.advance()
                        peek_acc_full_status = cutlass.Boolean(1)
                        if acc_consumer_state.count < k_tile_cnt:
                            peek_acc_full_status = acc_pipeline.consumer_try_wait(
                                acc_consumer_state
                            )
                    if cutlass.const_expr(self.sfa_token_major):
                        sfa0, sfa1, sfa2, sfa3 = nxt0, nxt1, nxt2, nxt3

                if cutlass.const_expr(self.sfa_token_major):
                    tile_info_pipeline.consumer_wait(tile_info_consumer_state)
                    for idx in cutlass.range(4, unroll_full=True):
                        tile_info[idx] = sInfo[(idx, tile_info_consumer_state.index)]
                    cute.arch.fence_proxy("async.shared", space="cta")
                    tile_info_pipeline.consumer_release(tile_info_consumer_state)
                    tile_info_consumer_state.advance()
                    sfa_row_addr = self._sfa_row_address(
                        mSFA_mkl, tile_info, tiled_mma, mma_tile_coord_v, epi_tidx
                    )
                    sfa0, sfa1, sfa2, sfa3 = _ld_global_nc_f32x4(sfa_row_addr)

                self._epilog_mxfp8_from_registers(
                    final_pairs,
                    out_base_ptr,
                    tma_atom_c,
                    bSG_sOut,
                    bSG_gOut,
                    warpgroup_idx,
                    warp_in_group,
                    lane_idx,
                    mma_tile_coord_mnl,
                    mma_tile_coord_v,
                    mC_mnl,
                    out_sf,
                )

                if cutlass.const_expr(not self.sfa_token_major):
                    tile_info_pipeline.consumer_wait(tile_info_consumer_state)
                    for idx in cutlass.range(4, unroll_full=True):
                        tile_info[idx] = sInfo[(idx, tile_info_consumer_state.index)]
                    cute.arch.fence_proxy("async.shared", space="cta")
                    tile_info_pipeline.consumer_release(tile_info_consumer_state)
                    tile_info_consumer_state.advance()
                is_valid_tile = tile_info[3] == 1

            if warp_in_group == 0:
                cute.arch.cp_async_bulk_wait_group(0, read=True)
            tmem.relinquish_alloc_permit()
            self.acc_update_sync_barrier.arrive_and_wait()
            tmem.free(tmem_ptr)

    @cute.jit
    def _sfa_row_address(self, mSFA_mkl, tile_info, tiled_mma, mma_tile_coord_v, epi_tidx):
        """Clamp speculative reads at the tile edge and use group zero for the end marker."""
        valid = tile_info[3] == 1
        row = cutlass.max(
            cutlass.min(
                tile_info[0] // cute.size(tiled_mma.thr_id.shape) * self.mma_tiler[0]
                + mma_tile_coord_v * self.cta_tile_shape_mnk[0]
                + epi_tidx,
                mSFA_mkl.shape[0][1] - 1,
            ),
            Int32(0),
        )
        row = Int32(cutlass.select_(valid, row, Int32(0)))
        group = Int32(cutlass.select_(valid, tile_info[2], Int32(0)))
        return mSFA_mkl.iterator.toint() + (
            Int64(group) * Int64(mSFA_mkl.layout.stride[2])
            + Int64(row) * Int64(mSFA_mkl.layout.stride[0][1])
        ) * Int64(4)

    @cute.jit
    def wrapper(
        self,
        m: cutlass.Int32,
        sf_m: cutlass.Int32,
        n: cutlass.Constexpr,
        k: cutlass.Constexpr,
        groups: cutlass.Constexpr,
        a: cute.Pointer,
        b: cute.Pointer,
        sa: cute.Pointer,
        sb: cute.Pointer,
        c: cute.Pointer,
        c_scale: cute.Pointer,
        stream_anchor: cute.Tensor,
        max_active_clusters: cutlass.Constexpr,
        stream: cuda.CUstream,
    ):
        """Write the groups in token order. TVM FFI uses the tensor argument to select the stream."""
        self(
            cute.make_tensor(a, cute.make_ordered_layout((m, k, groups), order=(1, 0, 2))),
            cute.make_tensor(b, cute.make_ordered_layout((n, k, groups), order=(1, 0, 2))),
            cute.make_tensor(c, cute.make_layout((m, n, groups), stride=(groups * n, 1, n))),
            cute.make_tensor(
                sa,
                cute.make_ordered_layout(
                    (sf_m, k // 128, groups), order=(1, 0, 2) if self.sfa_token_major else (0, 1, 2)
                ),
            ),
            sb,
            max_active_clusters,
            stream,
            out_sf=cute.make_tensor(
                c_scale, cute.make_layout(((m + 127) // 128 * 128 * groups * n // 32,))
            ),
        )


Sm107NativeScaleOaN256Kernel.kernel.set_name_prefix(
    Sm107NativeScaleOaN256Kernel.__name__,
    remove_cutlass_symbol=True,
    keep_mangled_name=False,
)


@cache
def _compile(device: torch.device, groups: int, rank: int, depth: int, token_major: bool):
    """Specialize on the weight geometry and scale layout, not the number of tokens."""
    if torch.cuda.get_device_capability(device) != (10, 7):
        raise ValueError("Native grouped O-A requires SM107")
    if torch.cuda.is_current_stream_capturing():
        raise RuntimeError("Warm up native grouped O-A before graph capture")
    kernel = Sm107NativeScaleOaN256Kernel(sfa_token_major=token_major)
    dtypes = (
        cutlass.Float8E4M3FN,
        cutlass.Float8E4M3FN,
        cutlass.Float32,
        cutlass.Float8E8M0FNU,
        cutlass.Float8E4M3FN,
        cutlass.Uint8,
    )
    pointers = [make_ptr(t, 0, cute.AddressSpace.gmem, assumed_align=16) for t in dtypes]
    anchor = cute.runtime.make_fake_compact_tensor(
        cutlass.Uint8, (groups, rank * depth // 32), stride_order=(1, 0), assumed_align=16
    )
    return cute.compile(
        kernel.wrapper,
        1,
        4,
        rank,
        depth,
        groups,
        *pointers,
        anchor,
        utils.HardwareInfo().get_max_active_clusters(2),
        cute.runtime.make_fake_stream(use_tvm_ffi_env_stream=True),
        options="--opt-level 2 --enable-tvm-ffi",
    )


def grouped_output_native_mxfp8(
    data: torch.Tensor,
    scale: torch.Tensor,
    weight: torch.Tensor,
    weight_sf: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Project E4M3 activations with FP32 1x128 scales and swizzled UE8M0 1x32 weight scales.
    Return the MXFP8 latent and its swizzled scales for O-B."""
    groups, rows, depth = data.shape
    rank = weight.shape[1]
    scale_rows = (rows + 3) // 4 * 4
    token_major = scale.stride() == (scale_rows * (depth // 128), 1, depth // 128)
    if (
        not data.is_cuda
        or min(groups, rows, rank, depth) <= 0
        or rank % 256
        or depth % (512 if token_major else 128)
        or data.dtype != torch.float8_e4m3fn
        or not data.is_contiguous()
        or weight.dtype != data.dtype
        or weight.shape != (groups, rank, depth)
        or not weight.is_contiguous()
        or scale.dtype != torch.float32
        or scale.shape != (groups, depth // 128, scale_rows)
        or not (scale.is_contiguous() or token_major)
        or weight_sf.dtype != torch.uint8
        or weight_sf.shape != (groups, rank * depth // 32)
        or not weight_sf.is_contiguous()
        or any(
            t.device != data.device or t.data_ptr() % 16 for t in (data, weight, scale, weight_sf)
        )
    ):
        raise ValueError("Unsupported operand layout for SM107 grouped O-A")
    launch = _compile(data.device, groups, rank, depth, token_major)
    sf_rows = (rows + 127) // 128 * 128
    projected = data.new_empty((rows, groups * rank))
    projected_scale = weight_sf.new_empty(sf_rows * groups * rank // 32)
    tensors = (data, weight, scale, weight_sf, projected, projected_scale)
    launch(rows, scale_rows, *(tensor.data_ptr() for tensor in tensors), weight_sf)
    return projected, projected_scale
