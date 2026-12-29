# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

# Target-local kernel: specialized for single-GPU (Ulysses=1) SM100 BF16 CTA layout and fusions.

"""Blackwell SM100 CuTe-DSL FP16 Video VAE FFN SwiGLU.

Uses the certified 4x1 preferred cluster, 2-subtile, 3-stage CLC, overlapped TMA C-store,
and ``rcp_approx`` epilogue schedule (``w6_c4_n2_gn16_e2_p4_clc3_ovlp_rcp``).

NOTE: Do NOT add `from __future__ import annotations` -- CuTe-DSL requires evaluated annotations.
"""

from types import MappingProxyType
from typing import Any

import torch
import torch.nn.functional as F

try:
    from tensorrt_llm._torch.cute_dsl_utils import IS_CUTLASS_DSL_AVAILABLE
    from tensorrt_llm._utils import get_sm_version
    from tensorrt_llm.logger import logger
except ImportError:
    IS_CUTLASS_DSL_AVAILABLE = False

    def get_sm_version() -> int:
        if not torch.cuda.is_available():
            return 0
        major, minor = torch.cuda.get_device_capability()
        return major * 10 + minor

    import logging

    logger = logging.getLogger(__name__)

VAE_FFN_K_DIM = 2048
VAE_FFN_I_DIM = 8192
VAE_FFN_N_DIM = 2 * VAE_FFN_I_DIM
VAE_FFN_CUTE_MIN_M = 25000

_LOG2E = 1.4426950408889634

L2_HINTS = {
    "normal": 0x1000000000000000,
    "first": 0x12F0000000000000,
    "last": 0x14F0000000000000,
}

# Certified SM100 schedule (w6_c4_n2_gn16_e2_p4_clc3_ovlp_rcp).
_ACTIVE_CONFIG = MappingProxyType(
    {
        "cluster_shape_mn": (2, 1),
        "preferred_cluster_mn": (4, 1),
        "nsub": 2,
        "epi_groups": 2,
        "hold": 4,
        "a_collector": True,
        "group_n": 16,
        "group_m": 0,
        "a_hint": "first",
        "b_hint": "last",
        "c_hint": "first",
        "clc_stages": 3,
        "overlap_c": True,
        "epi_mode": "rcp_approx",
    }
)

_CUTE_DSL_AVAILABLE = False
cute = None
dsl_user_op = None
if IS_CUTLASS_DSL_AVAILABLE:
    try:
        import cutlass
        import cutlass.cute as cute
        import cutlass.pipeline as pipeline
        import cutlass.utils as utils
        import tvm_ffi  # noqa: F401
        from cutlass._mlir.dialects import llvm
        from cutlass.cute.nvgpu import cpasync, tcgen05
        from cutlass.cutlass_dsl import T, dsl_user_op
        from cutlass.experimental import primitives as prims
        from cutlass.pipeline import pipeline_init_arrive, pipeline_init_wait
        from cutlass.utils.blackwell_helpers import get_smem_store_op, get_tmem_load_op

        _CUTE_DSL_AVAILABLE = True
    except ImportError:
        _CUTE_DSL_AVAILABLE = False


if _CUTE_DSL_AVAILABLE and cute is not None and dsl_user_op is not None:

    @dsl_user_op
    def _swiglu_rcp_f32(
        g: cutlass.Float32,
        u: cutlass.Float32,
        neg_log2e: cutlass.Float32,
        clamp_hi: cutlass.Float32,
        one_f32: cutlass.Float32,
        *,
        loc=None,
        ip=None,
    ) -> cutlass.Float32:
        """Compute u * g / (1 + 2^(-g * log2e)) using hardware MUFU ex2 + rcp.approx.ftz.f32."""
        return cutlass.Float32(
            llvm.inline_asm(
                T.f32(),
                [
                    cutlass.Float32(g).ir_value(loc=loc, ip=ip),
                    cutlass.Float32(u).ir_value(loc=loc, ip=ip),
                    cutlass.Float32(neg_log2e).ir_value(loc=loc, ip=ip),
                    cutlass.Float32(clamp_hi).ir_value(loc=loc, ip=ip),
                    cutlass.Float32(one_f32).ir_value(loc=loc, ip=ip),
                ],
                "{\n\t"
                ".reg .f32 e, ex, d, r, gu;\n\t"
                "mul.f32 e, $1, $3;\n\t"
                "min.f32 e, e, $4;\n\t"
                "ex2.approx.ftz.f32 ex, e;\n\t"
                "add.f32 d, ex, $5;\n\t"
                "rcp.approx.ftz.f32 r, d;\n\t"
                "mul.f32 gu, $1, $2;\n\t"
                "mul.f32 $0, gu, r;\n\t"
                "}\n",
                "=f,f,f,f,f,f",
                has_side_effects=False,
                is_align_stack=False,
                asm_dialect=llvm.AsmDialect.AD_ATT,
                loc=loc,
                ip=ip,
            )
        )

    def _regroup_mma_modes(tensor):
        layout = tensor.layout
        shape = layout.shape
        stride = layout.stride
        new_shape = ((shape[0][0], shape[1]), (shape[0][1], shape[2]), *shape[3:])
        new_stride = ((stride[0][0], stride[1]), (stride[0][1], stride[2]), *stride[3:])
        return cute.make_tensor(tensor.iterator, cute.make_layout(new_shape, stride=new_stride))

    class VaeGateUpSwiGLUW6:
        """Persistent warp-specialized 2-CTA FP16 tcgen05 GEMM + fused SwiGLU."""

        def __init__(
            self,
            *,
            k_dim: int = VAE_FFN_K_DIM,
            i_dim: int = VAE_FFN_I_DIM,
            has_bias: bool = True,
            gate_first: bool = False,
            cluster_shape_mn: tuple[int, int] = (2, 1),
            preferred_cluster_mn: tuple[int, int] | None = (4, 1),
            nsub: int = 2,
            epi_groups: int = 2,
            hold: int = 4,
            a_collector: bool = True,
            group_n: int = 0,
            group_m: int = 8,
            a_hint: str | None = None,
            b_hint: str | None = "last",
            c_hint: str | None = "first",
            epi_n: int = 32,
            mma_inst_tile_k: int = 4,
            clc_stages: int = 3,
            overlap_c: bool = True,
            epi_mode: str = "newton2",
        ):
            self.k_dim = int(k_dim)
            self.i_dim = int(i_dim)
            self.n_dim = 2 * self.i_dim
            self.has_bias = bool(has_bias)
            self.gate_first = bool(gate_first)

            self.acc_dtype = cutlass.Float32
            self.use_2cta_instrs = True
            self.cta_group = tcgen05.CtaGroup.TWO
            self.mma_tiler_mn = (256, 256)
            self.half_n = self.mma_tiler_mn[1] // 2
            self.cluster_shape_mn = tuple(cluster_shape_mn)
            self.preferred_cluster_mn = (
                tuple(preferred_cluster_mn) if preferred_cluster_mn is not None else None
            )
            self.slot_m = (self.preferred_cluster_mn or self.cluster_shape_mn)[0]
            self.nsub = int(nsub)
            self.hold = int(hold)
            self.a_collector = bool(a_collector)
            assert self.slot_m % self.cluster_shape_mn[0] == 0 and self.cluster_shape_mn[1] == 1
            assert self.nsub in (1, 2)
            assert self.i_dim % (self.half_n * self.nsub) == 0

            self.group_n = int(group_n)
            self.group_m = int(group_m)
            self.a_hint = a_hint
            self.b_hint = b_hint
            self.c_hint = c_hint
            self.epi_n = int(epi_n)
            self.mma_inst_tile_k = int(mma_inst_tile_k)
            self.clc_stages = int(clc_stages)
            assert self.clc_stages >= 1
            self.overlap_c = bool(overlap_c)
            assert epi_mode in ("newton2", "newton3", "rcp_approx")
            self.epi_mode = epi_mode
            self.arch = "sm_100"

            self.epi_groups = int(epi_groups)
            assert self.epi_groups in (1, 2, 4)
            assert (self.half_n // self.epi_n) * self.nsub % self.epi_groups == 0
            self.epilogue_warp_id = (0, 1, 2, 3) + tuple(range(6, 6 + 4 * (self.epi_groups - 1)))
            self.mma_warp_id = 4
            self.tma_warp_id = 5
            self.sched_warp_id = 6 + 4 * (self.epi_groups - 1)
            self.threads_per_cta = 32 * (3 + len(self.epilogue_warp_id))
            self.epilog_sync_bar_id = (1, 3, 4, 5)
            self.tmem_alloc_sync_bar_id = 2
            self.smem_capacity = 232448

        def _setup_attributes(self):
            self.tiled_mma = utils.sm100.make_trivial_tiled_mma(
                self.a_dtype,
                self.b_dtype,
                self.a_major_mode,
                self.b_major_mode,
                self.acc_dtype,
                self.cta_group,
                self.mma_tiler_mn,
            )
            tiled_mma = self.tiled_mma
            mma_inst_shape_k = cute.size(tiled_mma.shape_mnk, mode=[2])
            self.mma_tiler = (
                self.mma_tiler_mn[0],
                self.mma_tiler_mn[1],
                mma_inst_shape_k * self.mma_inst_tile_k,
            )
            self.cta_tile_shape_mnk = (
                self.mma_tiler[0] // cute.size(tiled_mma.thr_id.shape),
                self.mma_tiler[1],
                self.mma_tiler[2],
            )
            self.out_cta_tile = (self.cta_tile_shape_mnk[0], self.half_n)

            self.cluster_layout_vmnk = cute.tiled_divide(
                cute.make_layout((*self.cluster_shape_mn, 1)),
                (tiled_mma.thr_id.shape,),
            )
            self.pref_cluster_layout_vmnk = None
            if cutlass.const_expr(self.preferred_cluster_mn is not None):
                self.pref_cluster_layout_vmnk = cute.tiled_divide(
                    cute.make_layout((*self.preferred_cluster_mn, 1)),
                    (tiled_mma.thr_id.shape,),
                )

            self.epi_tile = (
                cute.make_layout(self.cta_tile_shape_mnk[0]),
                cute.make_layout(self.epi_n),
            )

            self.num_acc_stage = 2 if self.nsub == 1 else 1
            assert self.num_acc_stage * self.nsub * self.mma_tiler_mn[1] <= 512
            a_smem_one = utils.sm100.make_smem_layout_a(tiled_mma, self.mma_tiler, self.a_dtype, 1)
            b_smem_one = utils.sm100.make_smem_layout_b(tiled_mma, self.mma_tiler, self.b_dtype, 1)
            ab_bytes = cute.size_in_bytes(
                self.a_dtype, a_smem_one
            ) + self.nsub * cute.size_in_bytes(self.b_dtype, b_smem_one)
            c_smem_one = utils.sm100.make_smem_layout_epi(
                self.c_dtype, self.c_layout, self.epi_tile, 1
            )
            c_bytes = cute.size_in_bytes(self.c_dtype, c_smem_one)
            reserved = 1024 + self.clc_stages * 64
            min_c_stage = self.epi_groups * (2 if self.overlap_c else 1)
            self.num_ab_stage = (self.smem_capacity - reserved - min_c_stage * c_bytes) // ab_bytes
            rem_c = (
                self.smem_capacity - reserved - min_c_stage * c_bytes - self.num_ab_stage * ab_bytes
            ) // c_bytes
            num_c_stage = min_c_stage + rem_c
            self.num_c_stage = num_c_stage - num_c_stage % self.epi_groups
            assert self.num_ab_stage >= 2 and self.num_c_stage >= self.epi_groups
            assert self.nsub == 1 or self.hold <= self.num_ab_stage

            self.a_smem_layout_staged = utils.sm100.make_smem_layout_a(
                tiled_mma, self.mma_tiler, self.a_dtype, self.num_ab_stage
            )
            self.b_smem_layout_staged = utils.sm100.make_smem_layout_b(
                tiled_mma, self.mma_tiler, self.b_dtype, self.num_ab_stage
            )
            self.c_smem_layout_staged = utils.sm100.make_smem_layout_epi(
                self.c_dtype, self.c_layout, self.epi_tile, self.num_c_stage
            )

            acc_shape = tiled_mma.partition_shape_C(self.mma_tiler[:2])
            tCtAcc_fake = tiled_mma.make_fragment_C(
                cute.append(acc_shape, self.num_acc_stage * self.nsub)
            )
            self.num_tmem_alloc_cols = utils.get_num_tmem_alloc_cols(tCtAcc_fake, arch=self.arch)

        @cute.jit
        def __call__(
            self,
            mX: cute.Tensor,
            mW: cute.Tensor,
            mBias: cute.Tensor,
            mOut: cute.Tensor,
            max_active_clusters: cutlass.Constexpr,
            stream,
        ):
            S = mX.shape[0]
            K = self.k_dim
            inter_dim = self.i_dim
            H = self.half_n

            a = cute.make_tensor(mX.iterator, cute.make_layout((S, K, 1), stride=(K, 1, 0)))
            b = cute.make_tensor(
                mW.iterator,
                cute.make_layout(
                    ((H, 2, inter_dim // H), K, 1),
                    stride=((K, inter_dim * K, H * K), 1, 0),
                ),
            )
            c = cute.make_tensor(
                mOut.iterator, cute.make_layout((S, inter_dim, 1), stride=(inter_dim, 1, 0))
            )

            self.a_dtype = a.element_type
            self.b_dtype = b.element_type
            self.c_dtype = c.element_type
            self.a_major_mode = tcgen05.OperandMajorMode.K
            self.b_major_mode = tcgen05.OperandMajorMode.K
            self.c_layout = utils.LayoutEnum.ROW_MAJOR

            self._setup_attributes()
            tiled_mma = self.tiled_mma
            atom_thr_size = cute.size(tiled_mma.thr_id.shape)

            a_smem_layout = cute.slice_(self.a_smem_layout_staged, (None, None, None, 0))
            b_smem_layout = cute.slice_(self.b_smem_layout_staged, (None, None, None, 0))

            def make_ab_atoms(cluster_mn, cluster_layout_vmnk):
                a_op = utils.sm100.cluster_shape_to_tma_atom_A(cluster_mn, tiled_mma.thr_id)
                atom_a, tensor_a = cute.nvgpu.make_tiled_tma_atom_A(
                    a_op,
                    a,
                    a_smem_layout,
                    self.mma_tiler,
                    tiled_mma,
                    cluster_layout_vmnk.shape,
                )
                b_op = utils.sm100.cluster_shape_to_tma_atom_B(cluster_mn, tiled_mma.thr_id)
                atom_b, tensor_b = cute.nvgpu.make_tiled_tma_atom_B(
                    b_op,
                    b,
                    b_smem_layout,
                    self.mma_tiler,
                    tiled_mma,
                    cluster_layout_vmnk.shape,
                )
                return atom_a, tensor_a, atom_b, tensor_b

            tma_atom_a, tma_tensor_a, tma_atom_b, tma_tensor_b = make_ab_atoms(
                self.cluster_shape_mn, self.cluster_layout_vmnk
            )
            tma_atom_a_p, tma_tensor_a_p, tma_atom_b_p, tma_tensor_b_p = (
                tma_atom_a,
                tma_tensor_a,
                tma_atom_b,
                tma_tensor_b,
            )
            if cutlass.const_expr(self.preferred_cluster_mn is not None):
                tma_atom_a_p, tma_tensor_a_p, tma_atom_b_p, tma_tensor_b_p = make_ab_atoms(
                    self.preferred_cluster_mn, self.pref_cluster_layout_vmnk
                )

            a_copy_size = cute.size_in_bytes(self.a_dtype, a_smem_layout)
            b_copy_size = cute.size_in_bytes(self.b_dtype, b_smem_layout)
            self.num_tma_load_bytes = (a_copy_size + self.nsub * b_copy_size) * atom_thr_size

            epi_smem_layout = cute.select(self.c_smem_layout_staged, mode=[0, 1])
            tma_atom_c, tma_tensor_c = cpasync.make_tiled_tma_atom(
                cpasync.CopyBulkTensorTileS2GOp(), c, epi_smem_layout, self.epi_tile
            )

            slot_tile_m = self.out_cta_tile[0] * self.slot_m
            num_m_clusters = (S + (slot_tile_m - 1)) // slot_tile_m
            num_n_tiles = inter_dim // H // self.nsub
            assert num_n_tiles * H * self.nsub == inter_dim
            if cutlass.const_expr(self.group_m == 0):
                assert num_n_tiles % self.group_n == 0
            num_slot_tiles = num_m_clusters * num_n_tiles
            grid = (self.slot_m, 1, num_slot_tiles)

            kernel_obj = self.vae_ffn_w6_kernel(
                tiled_mma,
                tma_atom_a_p,
                tma_tensor_a_p,
                tma_atom_b_p,
                tma_tensor_b_p,
                tma_atom_a,
                tma_tensor_a,
                tma_atom_b,
                tma_tensor_b,
                tma_atom_c,
                tma_tensor_c,
                mBias,
                self.pref_cluster_layout_vmnk
                if self.preferred_cluster_mn is not None
                else self.cluster_layout_vmnk,
                self.cluster_layout_vmnk,
                self.a_smem_layout_staged,
                self.b_smem_layout_staged,
                self.c_smem_layout_staged,
                self.epi_tile,
                S,
                num_m_clusters,
            )
            if cutlass.const_expr(self.preferred_cluster_mn is not None):
                kernel_obj.launch(
                    grid=grid,
                    block=[self.threads_per_cta, 1, 1],
                    cluster=(*self.preferred_cluster_mn, 1),
                    fallback_cluster=(*self.cluster_shape_mn, 1),
                    stream=stream,
                    smem_merge_branch_allocs=True,
                )
            else:
                kernel_obj.launch(
                    grid=grid,
                    block=[self.threads_per_cta, 1, 1],
                    cluster=(*self.cluster_shape_mn, 1),
                    stream=stream,
                )

        @cute.jit
        def _clc_next(self, clc_pipeline, clc_state, clc_response_ptr, rank):
            clc_pipeline.consumer_wait(clc_state)
            resp_ptr = clc_response_ptr
            if cutlass.const_expr(self.clc_stages > 1):
                resp_ptr = (clc_response_ptr + clc_state.index * 4).align(16)
            rx, _, rz, vld = cute.arch.clc_response(resp_ptr)
            cute.arch.fence_proxy("async.shared", space="cta")
            clc_pipeline.consumer_release(clc_state)
            clc_state.advance()
            return rx + rank, rz, vld != 0, clc_state

        def _tile_mn(self, tile_idx, num_m_clusters):
            num_n_tiles = self.i_dim // self.half_n // self.nsub
            if cutlass.const_expr(self.group_m > 0):
                gsz = self.group_m * num_n_tiles
                grp = tile_idx // gsz
                r = tile_idx - grp * gsz
                gm = cutlass.min(self.group_m, num_m_clusters - grp * self.group_m)
                n_t = r // gm
                m_cl = grp * self.group_m + (r - n_t * gm)
            else:
                gsz = num_m_clusters * self.group_n
                grp = tile_idx // gsz
                r = tile_idx - grp * gsz
                m_cl = r // self.group_n
                n_t = grp * self.group_n + (r - m_cl * self.group_n)
            return m_cl, n_t

        @cute.kernel
        def vae_ffn_w6_kernel(
            self,
            tiled_mma: cute.TiledMma,
            tma_atom_a_p: cute.CopyAtom,
            mA_mkl_p: cute.Tensor,
            tma_atom_b_p: cute.CopyAtom,
            mB_nkl_p: cute.Tensor,
            tma_atom_a: cute.CopyAtom,
            mA_mkl: cute.Tensor,
            tma_atom_b: cute.CopyAtom,
            mB_nkl: cute.Tensor,
            tma_atom_c: cute.CopyAtom,
            mC_mnl: cute.Tensor,
            mBias: cute.Tensor,
            pref_cluster_layout_vmnk: cute.Layout,
            cluster_layout_vmnk: cute.Layout,
            a_smem_layout_staged: cute.ComposedLayout,
            b_smem_layout_staged: cute.ComposedLayout,
            c_smem_layout_staged: cute.ComposedLayout,
            epi_tile: cute.Tile,
            seq_len: cutlass.Int32,
            num_m_clusters: cutlass.Int32,
        ):
            if cutlass.const_expr(self.preferred_cluster_mn is None):
                self._body(
                    tiled_mma,
                    tma_atom_a,
                    mA_mkl,
                    tma_atom_b,
                    mB_nkl,
                    tma_atom_c,
                    mC_mnl,
                    mBias,
                    cluster_layout_vmnk,
                    a_smem_layout_staged,
                    b_smem_layout_staged,
                    c_smem_layout_staged,
                    epi_tile,
                    seq_len,
                    num_m_clusters,
                    self.cluster_shape_mn,
                )
            else:
                cbdim_x, _, _ = cute.arch.block_in_cluster_dim()
                if cbdim_x == self.preferred_cluster_mn[0]:
                    self._body(
                        tiled_mma,
                        tma_atom_a_p,
                        mA_mkl_p,
                        tma_atom_b_p,
                        mB_nkl_p,
                        tma_atom_c,
                        mC_mnl,
                        mBias,
                        pref_cluster_layout_vmnk,
                        a_smem_layout_staged,
                        b_smem_layout_staged,
                        c_smem_layout_staged,
                        epi_tile,
                        seq_len,
                        num_m_clusters,
                        self.preferred_cluster_mn,
                    )
                else:
                    self._body(
                        tiled_mma,
                        tma_atom_a,
                        mA_mkl,
                        tma_atom_b,
                        mB_nkl,
                        tma_atom_c,
                        mC_mnl,
                        mBias,
                        cluster_layout_vmnk,
                        a_smem_layout_staged,
                        b_smem_layout_staged,
                        c_smem_layout_staged,
                        epi_tile,
                        seq_len,
                        num_m_clusters,
                        self.cluster_shape_mn,
                    )

        @cute.jit
        def _body(
            self,
            tiled_mma: cute.TiledMma,
            tma_atom_a: cute.CopyAtom,
            mA_mkl: cute.Tensor,
            tma_atom_b: cute.CopyAtom,
            mB_nkl: cute.Tensor,
            tma_atom_c: cute.CopyAtom,
            mC_mnl: cute.Tensor,
            mBias: cute.Tensor,
            cluster_layout_vmnk: cute.Layout,
            a_smem_layout_staged: cute.ComposedLayout,
            b_smem_layout_staged: cute.ComposedLayout,
            c_smem_layout_staged: cute.ComposedLayout,
            epi_tile: cute.Tile,
            seq_len: cutlass.Int32,
            num_m_clusters: cutlass.Int32,
            cluster_shape_mn: cutlass.Constexpr,
        ):
            warp_idx = cute.arch.make_warp_uniform(cute.arch.warp_idx())
            if warp_idx == self.tma_warp_id:
                cpasync.prefetch_descriptor(tma_atom_a)
                cpasync.prefetch_descriptor(tma_atom_b)
                cpasync.prefetch_descriptor(tma_atom_c)

            use_2cta_instrs = cute.size(tiled_mma.thr_id.shape) == 2
            bidx, _, bidz = cute.arch.block_idx()
            mma_tile_coord_v = bidx % cute.size(tiled_mma.thr_id.shape)
            is_leader_cta = mma_tile_coord_v == 0
            pairs_per_slot = self.slot_m // cute.size(tiled_mma.thr_id.shape)
            cta_rank_in_cluster = cute.arch.make_warp_uniform(cute.arch.block_idx_in_cluster())
            block_in_cluster_coord_vmnk = cluster_layout_vmnk.get_flat_coord(cta_rank_in_cluster)

            @cute.struct
            class SharedStorage:
                ab_full_mbar_ptr: cute.struct.MemRange[cutlass.Int64, self.num_ab_stage * 2]
                acc_full_mbar_ptr: cute.struct.MemRange[
                    cutlass.Int64, max(self.num_acc_stage, self.nsub) * 2
                ]
                tmem_dealloc_mbar: cutlass.Int64
                tmem_holding_buf: cutlass.Int32
                clc_mbar_ptr: cute.struct.MemRange[cutlass.Int64, self.clc_stages * 2]
                clc_response: cute.struct.Align[
                    cute.struct.MemRange[cutlass.Int32, self.clc_stages * 4], 16
                ]

            smem = utils.SmemAllocator()
            storage = smem.allocate(SharedStorage)

            ab_producer, ab_consumer = pipeline.PipelineTmaUmma.create(
                barrier_storage=storage.ab_full_mbar_ptr.data_ptr(),
                num_stages=self.num_ab_stage,
                producer_group=pipeline.CooperativeGroup(pipeline.Agent.Thread),
                consumer_group=pipeline.CooperativeGroup(pipeline.Agent.Warp),
                tx_count=self.num_tma_load_bytes,
                cta_layout_vmnk=cluster_layout_vmnk,
                enable_multicast_signaling=True,
                defer_sync=True,
            ).make_participants()

            num_acc_consumer_threads = len(self.epilogue_warp_id) * (2 if use_2cta_instrs else 1)
            acc_pipes = []
            for j in cutlass.range_constexpr(1 if self.nsub == 1 else self.nsub):
                acc_pipes.append(
                    pipeline.PipelineUmmaAsync.create(
                        barrier_storage=storage.acc_full_mbar_ptr.data_ptr() + 2 * j,
                        num_stages=self.num_acc_stage,
                        producer_group=pipeline.CooperativeGroup(pipeline.Agent.Thread),
                        consumer_group=pipeline.CooperativeGroup(
                            pipeline.Agent.Thread, num_acc_consumer_threads
                        ),
                        cta_layout_vmnk=cluster_layout_vmnk,
                        defer_sync=True,
                    )
                )

            cluster_size = cluster_shape_mn[0] * cluster_shape_mn[1]
            num_role_warps = 2 + len(self.epilogue_warp_id)
            clc_pipeline = pipeline.PipelineClcFetchAsync.create(
                barrier_storage=storage.clc_mbar_ptr.data_ptr(),
                num_stages=self.clc_stages,
                producer_group=pipeline.CooperativeGroup(pipeline.Agent.Thread),
                consumer_group=pipeline.CooperativeGroup(
                    pipeline.Agent.Thread, 32 * (1 + cluster_size * num_role_warps)
                ),
                tx_count=16,
                cta_layout_vmnk=cluster_layout_vmnk,
                defer_sync=True,
            )
            clc_response_ptr = storage.clc_response.data_ptr()
            clc_state = pipeline.make_pipeline_state(
                pipeline.PipelineUserType.Consumer, self.clc_stages
            )

            tmem_alloc_barrier = pipeline.NamedBarrier(
                barrier_id=self.tmem_alloc_sync_bar_id,
                num_threads=32 * len((self.mma_warp_id, *self.epilogue_warp_id)),
            )
            tmem = utils.TmemAllocator(
                storage.tmem_holding_buf.ptr,
                barrier_for_retrieve=tmem_alloc_barrier,
                allocator_warp_id=self.epilogue_warp_id[0],
                is_two_cta=use_2cta_instrs,
                two_cta_tmem_dealloc_mbar_ptr=storage.tmem_dealloc_mbar.ptr,
            )

            pipeline_init_arrive(cluster_shape_mn=cluster_shape_mn, is_relaxed=True)

            sA = smem.allocate_tensor(
                element_type=self.a_dtype,
                layout=a_smem_layout_staged.outer,
                byte_alignment=128,
                swizzle=a_smem_layout_staged.inner,
            )
            sBs = [
                smem.allocate_tensor(
                    element_type=self.b_dtype,
                    layout=b_smem_layout_staged.outer,
                    byte_alignment=128,
                    swizzle=b_smem_layout_staged.inner,
                )
                for _ in range(self.nsub)
            ]
            sC = smem.allocate_tensor(
                element_type=self.c_dtype,
                layout=c_smem_layout_staged.outer,
                byte_alignment=128,
                swizzle=c_smem_layout_staged.inner,
            )

            a_full_mcast_mask = cpasync.create_tma_multicast_mask(
                cluster_layout_vmnk, block_in_cluster_coord_vmnk, mcast_mode=2
            )
            b_full_mcast_mask = cpasync.create_tma_multicast_mask(
                cluster_layout_vmnk, block_in_cluster_coord_vmnk, mcast_mode=1
            )

            gA_mkl = cute.local_tile(
                mA_mkl, cute.slice_(self.mma_tiler, (None, 0, None)), (None, None, None)
            )
            gB_nkl = cute.local_tile(
                mB_nkl, cute.slice_(self.mma_tiler, (0, None, None)), (None, None, None)
            )
            k_tile_cnt = cute.size(gA_mkl, mode=[3])

            thr_mma = tiled_mma.get_slice(mma_tile_coord_v)
            tCgA = thr_mma.partition_A(gA_mkl)
            tCgB = thr_mma.partition_B(gB_nkl)

            a_cta_layout = cute.make_layout(cute.slice_(cluster_layout_vmnk, (0, 0, None, 0)).shape)
            tAsA, tAgA = cpasync.tma_partition(
                tma_atom_a,
                block_in_cluster_coord_vmnk[2],
                a_cta_layout,
                cute.group_modes(sA, 0, 3),
                cute.group_modes(tCgA, 0, 3),
            )
            b_cta_layout = cute.make_layout(cute.slice_(cluster_layout_vmnk, (0, None, 0, 0)).shape)
            tBsBs = []
            tBgB = None
            for j in cutlass.range_constexpr(self.nsub):
                tBsB_j, tBgB = cpasync.tma_partition(
                    tma_atom_b,
                    block_in_cluster_coord_vmnk[1],
                    b_cta_layout,
                    cute.group_modes(sBs[j], 0, 3),
                    cute.group_modes(tCgB, 0, 3),
                )
                tBsBs.append(tBsB_j)

            tCrA = tiled_mma.make_fragment_A(sA)
            tCrBs = [tiled_mma.make_fragment_B(sBs[j]) for j in range(self.nsub)]
            acc_shape = tiled_mma.partition_shape_C(self.mma_tiler[:2])
            tCtAcc_fake = tiled_mma.make_fragment_C(
                cute.append(acc_shape, self.num_acc_stage * self.nsub)
            )

            pipeline_init_wait(cluster_shape_mn=cluster_shape_mn)
            tmem.allocate(self.num_tmem_alloc_cols)
            if warp_idx != self.tma_warp_id and warp_idx != self.sched_warp_id:
                tmem.wait_for_alloc()

            #
            # 3-stage CLC scheduler warp (CTA 0 only)
            #
            if warp_idx == self.sched_warp_id:
                if cta_rank_in_cluster == 0:
                    clc_prod_state = pipeline.make_pipeline_state(
                        pipeline.PipelineUserType.ProducerConsumer, self.clc_stages
                    )
                    valid = cutlass.Boolean(True)
                    while valid:
                        clc_pipeline.producer_acquire(clc_prod_state)
                        mbar_addr = clc_pipeline.producer_get_barrier(clc_prod_state)
                        resp_ptr = clc_response_ptr
                        if cutlass.const_expr(self.clc_stages > 1):
                            resp_ptr = (clc_response_ptr + clc_prod_state.index * 4).align(16)
                        with cute.arch.elect_one():
                            cute.arch.issue_clc_query(mbar_addr, resp_ptr)
                        clc_prod_state.advance()
                        _, _, valid, clc_state = self._clc_next(
                            clc_pipeline, clc_state, clc_response_ptr, 0
                        )
                    clc_pipeline.producer_tail(clc_prod_state)

            #
            # TMA load warp
            #
            if warp_idx == self.tma_warp_id:
                tile_idx = bidz
                x_cta = bidx
                valid = cutlass.Boolean(True)
                while valid:
                    m_cl, n_t = self._tile_mn(tile_idx, num_m_clusters)
                    pair_in_slot = x_cta // cute.size(tiled_mma.thr_id.shape)
                    mma_tile_coord_mnl = (m_cl * pairs_per_slot + pair_in_slot, n_t, 0)
                    tAgA_slice = tAgA[(None, mma_tile_coord_mnl[0], None, mma_tile_coord_mnl[2])]
                    tBgB_slices = [
                        tBgB[(None, n_t * self.nsub + j, None, mma_tile_coord_mnl[2])]
                        for j in range(self.nsub)
                    ]

                    ab_producer.reset()
                    peek_ab_empty_status = ab_producer.try_acquire()
                    for _ in cutlass.range(0, k_tile_cnt, 1, unroll=1):
                        handle = ab_producer.acquire_and_advance(peek_ab_empty_status)
                        if cutlass.const_expr(self.a_hint is None):
                            cute.copy(
                                tma_atom_a,
                                tAgA_slice[(None, handle.count)],
                                tAsA[(None, handle.index)],
                                tma_bar_ptr=handle.barrier,
                                mcast_mask=a_full_mcast_mask,
                            )
                        else:
                            cute.copy(
                                tma_atom_a,
                                tAgA_slice[(None, handle.count)],
                                tAsA[(None, handle.index)],
                                tma_bar_ptr=handle.barrier,
                                mcast_mask=a_full_mcast_mask,
                                cache_policy=cutlass.Int64(L2_HINTS[self.a_hint]),
                            )
                        for j in cutlass.range_constexpr(self.nsub):
                            if cutlass.const_expr(self.b_hint is None):
                                cute.copy(
                                    tma_atom_b,
                                    tBgB_slices[j][(None, handle.count)],
                                    tBsBs[j][(None, handle.index)],
                                    tma_bar_ptr=handle.barrier,
                                    mcast_mask=b_full_mcast_mask,
                                )
                            else:
                                cute.copy(
                                    tma_atom_b,
                                    tBgB_slices[j][(None, handle.count)],
                                    tBsBs[j][(None, handle.index)],
                                    tma_bar_ptr=handle.barrier,
                                    mcast_mask=b_full_mcast_mask,
                                    cache_policy=cutlass.Int64(L2_HINTS[self.b_hint]),
                                )
                        peek_ab_empty_status = cutlass.Boolean(1)
                        if handle.count + 1 < k_tile_cnt:
                            peek_ab_empty_status = ab_producer.try_acquire()

                    x_cta, tile_idx, valid, clc_state = self._clc_next(
                        clc_pipeline, clc_state, clc_response_ptr, cta_rank_in_cluster
                    )
                ab_producer.tail()

            #
            # MMA warp
            #
            if warp_idx == self.mma_warp_id:
                tmem_ptr = tmem.retrieve_ptr(self.acc_dtype)
                tCtAcc_base = cute.make_tensor(tmem_ptr, tCtAcc_fake.layout)

                if cutlass.const_expr(self.nsub == 1):
                    acc_producer_state = pipeline.make_pipeline_state(
                        pipeline.PipelineUserType.Producer, self.num_acc_stage
                    )
                    valid = cutlass.Boolean(True)
                    while valid:
                        tCtAcc0 = tCtAcc_base[(None, None, None, acc_producer_state.index)]
                        ab_consumer.reset()
                        peek_ab_full_status = cutlass.Boolean(1)
                        if is_leader_cta:
                            peek_ab_full_status = ab_consumer.try_wait()
                            acc_pipes[0].producer_acquire(acc_producer_state)

                        for k_tile in range(k_tile_cnt):
                            if is_leader_cta:
                                handle = ab_consumer.wait_and_advance(peek_ab_full_status)
                                tile_crd = (None, None, None, handle.index)
                                tiled_mma.set(tcgen05.Field.ACCUMULATE, k_tile != 0)
                                cute.gemm(
                                    tiled_mma,
                                    tCtAcc0,
                                    tCrA[tile_crd],
                                    tCrBs[0][tile_crd],
                                    tCtAcc0,
                                )
                                handle.release()
                                peek_ab_full_status = cutlass.Boolean(1)
                                if handle.count + 1 < k_tile_cnt:
                                    peek_ab_full_status = ab_consumer.try_wait()

                        if is_leader_cta:
                            acc_pipes[0].producer_commit(acc_producer_state)
                        acc_producer_state.advance()
                        _, _, valid, clc_state = self._clc_next(
                            clc_pipeline, clc_state, clc_response_ptr, 0
                        )
                    acc_pipes[0].producer_tail(acc_producer_state)

                if cutlass.const_expr(self.nsub == 2):
                    P = self.hold if self.hold > 0 else self.num_ab_stage
                    assert P <= self.num_ab_stage and k_tile_cnt >= 2 * P
                    accs = [tCtAcc_base[(None, None, None, j)] for j in range(2)]
                    if cutlass.const_expr(self.a_collector):
                        stage_bytes_a = cute.size_in_bytes(
                            self.a_dtype, cute.slice_(a_smem_layout_staged, (None, None, None, 0))
                        )
                        stage_bytes_b = cute.size_in_bytes(
                            self.b_dtype, cute.slice_(b_smem_layout_staged, (None, None, None, 0))
                        )
                        kphase_bytes = cute.size(tiled_mma.shape_mnk, mode=[2]) * (
                            self.a_dtype.width // 8
                        )
                        num_kphase = cute.size(tCrA, mode=[2])
                        idesc = prims.Tcgen05InstrDesc.build(
                            c_dtype=self.acc_dtype,
                            a_dtype=self.a_dtype,
                            b_dtype=self.b_dtype,
                            a_major=0,
                            b_major=0,
                            m_dim=self.mma_tiler[0],
                            n_dim=self.mma_tiler[1],
                        )
                        acc_tmem = [
                            prims.make_tmem_ptr(accs[j].iterator.toint(), self.acc_dtype)
                            for j in range(2)
                        ]
                        desc_a_root = prims.Tcgen05SmemDesc.build(
                            start_address=sA.iterator.toint(),
                            leading_byte_offset=16,
                            stride_byte_offset=1024,
                            layout=prims.Tcgen05SmemSwizzle.SWIZZLE_128B,
                        )
                        desc_b_roots = [
                            prims.Tcgen05SmemDesc.build(
                                start_address=sBs[j].iterator.toint(),
                                leading_byte_offset=16,
                                stride_byte_offset=1024,
                                layout=prims.Tcgen05SmemSwizzle.SWIZZLE_128B,
                            )
                            for j in range(2)
                        ]

                    acc_s0 = pipeline.make_pipeline_state(pipeline.PipelineUserType.Producer, 1)
                    acc_s1 = pipeline.make_pipeline_state(pipeline.PipelineUserType.Producer, 1)
                    valid = cutlass.Boolean(True)
                    while valid:
                        if is_leader_cta:
                            ab_consumer.reset()
                            acc_pipes[0].producer_acquire(acc_s0)
                            held = []
                            for kk in cutlass.range_constexpr(P):
                                h = ab_consumer.wait_and_advance()
                                crd = (None, None, None, h.index)
                                tiled_mma.set(tcgen05.Field.ACCUMULATE, kk != 0)
                                cute.gemm(tiled_mma, accs[0], tCrA[crd], tCrBs[0][crd], accs[0])
                                held.append(h)
                            acc_pipes[1].producer_acquire(acc_s1)
                            for kk in cutlass.range_constexpr(P):
                                crd = (None, None, None, held[kk].index)
                                tiled_mma.set(tcgen05.Field.ACCUMULATE, kk != 0)
                                cute.gemm(tiled_mma, accs[1], tCrA[crd], tCrBs[1][crd], accs[1])
                                held[kk].release()

                            for _ in cutlass.range(P, k_tile_cnt - P, 1, unroll=1):
                                h = ab_consumer.wait_and_advance()
                                if cutlass.const_expr(self.a_collector):
                                    soff_a = cutlass.Int32(h.index) * stage_bytes_a
                                    soff_b = cutlass.Int32(h.index) * stage_bytes_b
                                    da = desc_a_root.advance_start_address(soff_a)
                                    db0 = desc_b_roots[0].advance_start_address(soff_b)
                                    db1 = desc_b_roots[1].advance_start_address(soff_b)
                                    if prims.elect_sync():
                                        for kp in cutlass.range_constexpr(num_kphase):
                                            koff = kp * kphase_bytes
                                            dak = da.advance_start_address(koff)
                                            prims.tcgen05_mma(
                                                prims.Tcgen05MMAKind.F16,
                                                prims.CTAGroup.CTA_2,
                                                acc_tmem[0],
                                                dak,
                                                db0.advance_start_address(koff),
                                                idesc,
                                                True,
                                                collector_op=prims.Tcgen05MMACollectorOp.FILL,
                                            )
                                            prims.tcgen05_mma(
                                                prims.Tcgen05MMAKind.F16,
                                                prims.CTAGroup.CTA_2,
                                                acc_tmem[1],
                                                dak,
                                                db1.advance_start_address(koff),
                                                idesc,
                                                True,
                                                collector_op=prims.Tcgen05MMACollectorOp.LASTUSE,
                                            )
                                else:
                                    crd = (None, None, None, h.index)
                                    for j in cutlass.range_constexpr(2):
                                        tiled_mma.set(tcgen05.Field.ACCUMULATE, True)
                                        cute.gemm(
                                            tiled_mma, accs[j], tCrA[crd], tCrBs[j][crd], accs[j]
                                        )
                                h.release()

                            held2 = []
                            for kk in cutlass.range_constexpr(P):
                                h = ab_consumer.wait_and_advance()
                                crd = (None, None, None, h.index)
                                tiled_mma.set(tcgen05.Field.ACCUMULATE, True)
                                cute.gemm(tiled_mma, accs[0], tCrA[crd], tCrBs[0][crd], accs[0])
                                held2.append(h)
                            acc_pipes[0].producer_commit(acc_s0)
                            for kk in cutlass.range_constexpr(P):
                                crd = (None, None, None, held2[kk].index)
                                tiled_mma.set(tcgen05.Field.ACCUMULATE, True)
                                cute.gemm(tiled_mma, accs[1], tCrA[crd], tCrBs[1][crd], accs[1])
                                held2[kk].release()
                            acc_pipes[1].producer_commit(acc_s1)

                        acc_s0.advance()
                        acc_s1.advance()
                        _, _, valid, clc_state = self._clc_next(
                            clc_pipeline, clc_state, clc_response_ptr, 0
                        )
                    acc_pipes[0].producer_tail(acc_s0)
                    acc_pipes[1].producer_tail(acc_s1)

            #
            # Epilogue warps: TMEM -> RMEM -> bias -> SwiGLU -> overlapped TMA C-store
            #
            if warp_idx < self.mma_warp_id or (
                warp_idx > self.tma_warp_id and warp_idx < self.sched_warp_id
            ):
                epi_group = cutlass.Int32(0)
                if warp_idx > self.tma_warp_id:
                    epi_group = (warp_idx - 2) // 4
                epi_tidx = (warp_idx % 4) * 32 + cute.arch.lane_idx()
                tmem_ptr = tmem.retrieve_ptr(self.acc_dtype)
                tCtAcc_base = cute.make_tensor(tmem_ptr, tCtAcc_fake.layout)

                tAcc = _regroup_mma_modes(tCtAcc_base)
                tAcc_epi = cute.flat_divide(tAcc, epi_tile)

                copy_atom_t2r = get_tmem_load_op(
                    self.cta_tile_shape_mnk,
                    self.c_layout,
                    self.c_dtype,
                    self.acc_dtype,
                    epi_tile,
                    use_2cta_instrs,
                )
                tiled_copy_t2r = tcgen05.make_tmem_copy(
                    copy_atom_t2r, tAcc_epi[(None, None, 0, 0, 0)]
                )
                thr_copy_t2r = tiled_copy_t2r.get_slice(epi_tidx)
                tTR_tAcc_base = thr_copy_t2r.partition_S(tAcc_epi)

                gC_mnl = cute.local_tile(mC_mnl, self.out_cta_tile, (None, None, None))
                gC_epi = cute.flat_divide(gC_mnl, epi_tile)
                tTR_gC = thr_copy_t2r.partition_D(gC_epi)
                frag_shape = tTR_gC[(None, None, None, 0, 0, 0, 0, 0)].shape
                tTR_rG = cute.make_rmem_tensor(frag_shape, self.acc_dtype)
                tTR_rU = cute.make_rmem_tensor(frag_shape, self.acc_dtype)
                tTR_rC = cute.make_rmem_tensor(frag_shape, self.c_dtype)
                if cutlass.const_expr(self.epi_mode in ("newton2", "newton3")):
                    tTR_rD = cute.make_rmem_tensor(frag_shape, self.acc_dtype)
                    tTR_rR = cute.make_rmem_tensor(frag_shape, self.acc_dtype)
                    tTR_rDi = cute.recast_tensor(tTR_rD, cutlass.Int32)
                    tTR_rRi = cute.recast_tensor(tTR_rR, cutlass.Int32)
                else:
                    neg_log2e = cutlass.Float32(-_LOG2E)
                    clamp_hi = cutlass.Float32(100.0)
                    one_f32 = cutlass.Float32(1.0)

                if cutlass.const_expr(self.has_bias):
                    num_blocks_n = self.i_dim // self.epi_n
                    bias_first_blocks = cute.make_tensor(
                        mBias.iterator,
                        cute.make_layout((num_blocks_n, self.epi_n), stride=(self.epi_n, 1)),
                    )
                    bias_second_blocks = cute.make_tensor(
                        mBias.iterator + self.i_dim,
                        cute.make_layout((num_blocks_n, self.epi_n), stride=(self.epi_n, 1)),
                    )
                    rBias = cute.make_rmem_tensor((self.epi_n,), cutlass.Float16)

                copy_atom_r2s = get_smem_store_op(
                    self.c_layout, self.c_dtype, self.acc_dtype, tiled_copy_t2r
                )
                tiled_copy_r2s = cute.make_tiled_copy_D(copy_atom_r2s, tiled_copy_t2r)
                thr_copy_r2s = tiled_copy_r2s.get_slice(epi_tidx)
                tRS_sC = thr_copy_r2s.partition_D(sC)
                tRS_rC = tiled_copy_r2s.retile(tTR_rC)

                bSG_sC, bSG_gC_partitioned = cpasync.tma_partition(
                    tma_atom_c,
                    0,
                    cute.make_layout(1),
                    cute.group_modes(sC, 0, 2),
                    cute.group_modes(gC_epi, 0, 2),
                )

                epilog_bar_id = cutlass.Int32(self.epilog_sync_bar_id[0])
                if epi_group > 0:
                    epilog_bar_id = epi_group + 2
                epilog_sync_barrier = pipeline.NamedBarrier(
                    barrier_id=epilog_bar_id, num_threads=128
                )
                is_store_warp = warp_idx == self.epilogue_warp_id[0]
                if epi_group > 0:
                    is_store_warp = warp_idx == epi_group * 4 + 2
                c_stage_per_group = self.num_c_stage // self.epi_groups
                c_buf_base = epi_group * c_stage_per_group

                acc_cs0 = pipeline.make_pipeline_state(
                    pipeline.PipelineUserType.Consumer, self.num_acc_stage
                )
                acc_cs1 = pipeline.make_pipeline_state(
                    pipeline.PipelineUserType.Consumer, self.num_acc_stage
                )
                c_pipeline = None
                if cutlass.const_expr(not self.overlap_c):
                    c_producer_group = pipeline.CooperativeGroup(pipeline.Agent.Thread, 128)
                    c_pipeline = pipeline.PipelineTmaStore.create(
                        num_stages=c_stage_per_group, producer_group=c_producer_group
                    )

                num_sub = self.half_n // self.epi_n
                n_local = (num_sub * self.nsub) // self.epi_groups
                tile_idx = bidz
                x_cta = bidx
                c_store_count = cutlass.Int32(0)
                valid = cutlass.Boolean(True)
                while valid:
                    m_cl, n_t = self._tile_mn(tile_idx, num_m_clusters)
                    cta_m = m_cl * self.slot_m + x_cta
                    cta_active = (cta_m * 128) < seq_len

                    for local in cutlass.range_constexpr(n_local):
                        j = (local * self.epi_groups) // num_sub
                        sub = (local * self.epi_groups) % num_sub + epi_group
                        first_of_j = (local * self.epi_groups) % num_sub == 0
                        last_of_j = ((local + 1) * self.epi_groups) % num_sub == 0
                        pj = 0 if self.nsub == 1 else j
                        if cutlass.const_expr(first_of_j):
                            if cutlass.const_expr(pj == 0):
                                acc_pipes[0].consumer_wait(acc_cs0)
                            else:
                                acc_pipes[1].consumer_wait(acc_cs1)
                        acc_buf = j
                        if cutlass.const_expr(self.nsub == 1):
                            acc_buf = acc_cs0.index

                        tTR_tAcc = tTR_tAcc_base[(None, None, None, None, None, acc_buf)]
                        tTR_tAcc = cute.group_modes(tTR_tAcc, 3, cute.rank(tTR_tAcc))

                        if cta_active:
                            if cutlass.const_expr(self.gate_first):
                                cute.copy(tiled_copy_t2r, tTR_tAcc[(None, None, None, sub)], tTR_rG)
                                cute.copy(
                                    tiled_copy_t2r,
                                    tTR_tAcc[(None, None, None, sub + num_sub)],
                                    tTR_rU,
                                )
                            else:
                                cute.copy(tiled_copy_t2r, tTR_tAcc[(None, None, None, sub)], tTR_rU)
                                cute.copy(
                                    tiled_copy_t2r,
                                    tTR_tAcc[(None, None, None, sub + num_sub)],
                                    tTR_rG,
                                )
                            if cutlass.const_expr(last_of_j):
                                cute.arch.fence_view_async_tmem_load()

                        if cutlass.const_expr(last_of_j):
                            if cutlass.const_expr(pj == 0):
                                with cute.arch.elect_one():
                                    acc_pipes[0].consumer_release(acc_cs0)
                                acc_cs0.advance()
                            else:
                                with cute.arch.elect_one():
                                    acc_pipes[1].consumer_release(acc_cs1)
                                acc_cs1.advance()

                        if cta_active:
                            if cutlass.const_expr(self.has_bias):
                                col_block = (n_t * self.nsub + j) * num_sub + sub
                                cute.autovec_copy(bias_first_blocks[col_block, None], rBias)
                                b1_v = (
                                    cute.make_tensor(rBias.iterator, tTR_rG.layout)
                                    .load()
                                    .to(cutlass.Float32)
                                )
                                if cutlass.const_expr(self.gate_first):
                                    tTR_rG.store(tTR_rG.load() + b1_v)
                                else:
                                    tTR_rU.store(tTR_rU.load() + b1_v)
                                cute.autovec_copy(bias_second_blocks[col_block, None], rBias)
                                b2_v = (
                                    cute.make_tensor(rBias.iterator, tTR_rG.layout)
                                    .load()
                                    .to(cutlass.Float32)
                                )
                                if cutlass.const_expr(self.gate_first):
                                    tTR_rU.store(tTR_rU.load() + b2_v)
                                else:
                                    tTR_rG.store(tTR_rG.load() + b2_v)

                            if cutlass.const_expr(self.epi_mode in ("newton2", "newton3")):
                                g = tTR_rG.load()
                                u = tTR_rU.load()
                                e_arg = g * (-_LOG2E)
                                e_arg = cute.where(
                                    e_arg > 100.0, cute.full_like(e_arg, 100.0), e_arg
                                )
                                d = cute.exp2(e_arg, fastmath=True) + 1.0
                                tTR_rD.store(d)
                                d_bits = tTR_rDi.load()
                                tTR_rRi.store(cute.full_like(d_bits, 0x7EF311C7) - d_bits)
                                r = tTR_rR.load()
                                n_iters = 2 if self.epi_mode == "newton2" else 3
                                for _ in cutlass.range_constexpr(n_iters):
                                    r = r + r * (1.0 - d * r)
                                y = (g * r) * u
                                tTR_rC.store(y.to(self.c_dtype))
                            else:
                                for idx in cutlass.range_constexpr(cute.size(tTR_rG)):
                                    tTR_rG[idx] = _swiglu_rcp_f32(
                                        tTR_rG[idx],
                                        tTR_rU[idx],
                                        neg_log2e,
                                        clamp_hi,
                                        one_f32,
                                    )
                                tTR_rC.store(tTR_rG.load().to(self.c_dtype))

                            bSG_gC = bSG_gC_partitioned[
                                (None, None, None, cta_m, n_t * self.nsub + j, 0)
                            ]
                            bSG_gC = cute.group_modes(bSG_gC, 1, cute.rank(bSG_gC))

                            c_buffer = c_buf_base
                            if cutlass.const_expr(c_stage_per_group > 1):
                                c_buffer = c_buf_base + (c_store_count % c_stage_per_group)

                            if cutlass.const_expr(self.overlap_c):
                                if is_store_warp:
                                    cute.arch.cp_async_bulk_wait_group(
                                        c_stage_per_group - 1, read=True
                                    )
                                epilog_sync_barrier.arrive_and_wait()
                                cute.copy(
                                    tiled_copy_r2s, tRS_rC, tRS_sC[(None, None, None, c_buffer)]
                                )
                                cute.arch.fence_proxy("async.shared", space="cta")
                                epilog_sync_barrier.arrive_and_wait()
                                if is_store_warp:
                                    if cutlass.const_expr(self.c_hint is None):
                                        cute.copy(
                                            tma_atom_c,
                                            bSG_sC[(None, c_buffer)],
                                            bSG_gC[(None, sub)],
                                        )
                                    else:
                                        cute.copy(
                                            tma_atom_c,
                                            bSG_sC[(None, c_buffer)],
                                            bSG_gC[(None, sub)],
                                            cache_policy=cutlass.Int64(L2_HINTS[self.c_hint]),
                                        )
                                    cute.arch.cp_async_bulk_commit_group()
                            else:
                                cute.copy(
                                    tiled_copy_r2s, tRS_rC, tRS_sC[(None, None, None, c_buffer)]
                                )
                                cute.arch.fence_proxy("async.shared", space="cta")
                                epilog_sync_barrier.arrive_and_wait()
                                if is_store_warp:
                                    if cutlass.const_expr(self.c_hint is None):
                                        cute.copy(
                                            tma_atom_c,
                                            bSG_sC[(None, c_buffer)],
                                            bSG_gC[(None, sub)],
                                        )
                                    else:
                                        cute.copy(
                                            tma_atom_c,
                                            bSG_sC[(None, c_buffer)],
                                            bSG_gC[(None, sub)],
                                            cache_policy=cutlass.Int64(L2_HINTS[self.c_hint]),
                                        )
                                    c_pipeline.producer_commit()
                                    c_pipeline.producer_acquire()
                                epilog_sync_barrier.arrive_and_wait()

                            if cutlass.const_expr(c_stage_per_group > 1):
                                c_store_count = c_store_count + cutlass.Int32(1)

                    x_cta, tile_idx, valid, clc_state = self._clc_next(
                        clc_pipeline, clc_state, clc_response_ptr, cta_rank_in_cluster
                    )

                if cutlass.const_expr(self.overlap_c):
                    if is_store_warp:
                        cute.arch.cp_async_bulk_wait_group(0, read=True)
                else:
                    c_pipeline.producer_tail()
                tmem.relinquish_alloc_permit()
                tmem.free(tmem_ptr)

    VaeGateUpSwiGLUW6.vae_ffn_w6_kernel.set_name_prefix(
        VaeGateUpSwiGLUW6.__name__,
        remove_cutlass_symbol=True,
        keep_mangled_name=False,
    )


_compiled: dict[tuple[Any, ...], object] = {}


def vae_ffn_w6_available() -> bool:
    return _CUTE_DSL_AVAILABLE and torch.cuda.is_available() and get_sm_version() >= 100


def vae_ffn_w6_shape_ok(
    weight_shape: tuple[int, ...],
    in_features: int,
    m_rows: int | None = None,
) -> bool:
    """Return True when projection dimensions (and optional M >= threshold) match CuTe FFN SwiGLU."""
    if not (
        len(weight_shape) == 2
        and int(weight_shape[0]) == VAE_FFN_N_DIM
        and int(weight_shape[1]) == VAE_FFN_K_DIM
        and int(in_features) == VAE_FFN_K_DIM
    ):
        return False
    if m_rows is not None and int(m_rows) < VAE_FFN_CUTE_MIN_M:
        return False
    return True


def _ensure_aligned_contiguous(tensor: torch.Tensor, align: int = 16) -> torch.Tensor:
    if not tensor.is_contiguous():
        tensor = tensor.contiguous()
    if (tensor.data_ptr() & (align - 1)) != 0:
        tensor = tensor.clone()
    return tensor


def _get_compiled(
    device: torch.device,
    *,
    has_bias: bool,
    gate_first: bool,
):
    dev_idx = device.index if device.index is not None else torch.cuda.current_device()
    key = (dev_idx, bool(has_bias), bool(gate_first))
    fn = _compiled.get(key)
    if fn is None:
        vcfg = _ACTIVE_CONFIG
        with torch.cuda.device(device):
            kernel = VaeGateUpSwiGLUW6(
                k_dim=VAE_FFN_K_DIM,
                i_dim=VAE_FFN_I_DIM,
                has_bias=has_bias,
                gate_first=gate_first,
                **vcfg,
            )
            num_sms = torch.cuda.get_device_properties(device).multi_processor_count
            slot_m = (vcfg.get("preferred_cluster_mn") or vcfg["cluster_shape_mn"])[0]
            max_active = max(1, num_sms // slot_m)

            sym_s = cute.sym_int()
            f_x = cute.runtime.make_fake_tensor(
                cutlass.Float16, (sym_s, VAE_FFN_K_DIM), stride=(VAE_FFN_K_DIM, 1), assumed_align=16
            )
            f_w = cute.runtime.make_fake_tensor(
                cutlass.Float16,
                (VAE_FFN_N_DIM, VAE_FFN_K_DIM),
                stride=(VAE_FFN_K_DIM, 1),
                assumed_align=16,
            )
            f_b = cute.runtime.make_fake_tensor(
                cutlass.Float16, (VAE_FFN_N_DIM,), stride=(1,), assumed_align=16
            )
            f_o = cute.runtime.make_fake_tensor(
                cutlass.Float16, (sym_s, VAE_FFN_I_DIM), stride=(VAE_FFN_I_DIM, 1), assumed_align=16
            )
            f_stream = cute.runtime.make_fake_stream(use_tvm_ffi_env_stream=True)
            fn = cute.compile(
                kernel,
                f_x,
                f_w,
                f_b,
                f_o,
                max_active,
                f_stream,
                options="--enable-tvm-ffi",
            )
            _compiled[key] = fn
    return fn


def run_vae_ffn_w6(
    x: torch.Tensor,
    weight: torch.Tensor,
    bias: torch.Tensor | None = None,
    *,
    gate_first: bool = False,
) -> torch.Tensor:
    """Execute SM100 CuTe-DSL FP16 Video VAE FFN SwiGLU."""
    out_shape = (*x.shape[:-1], VAE_FFN_I_DIM)
    x_2d = _ensure_aligned_contiguous(x.reshape(-1, VAE_FFN_K_DIM))
    if x_2d.shape[0] == 0:
        return torch.empty(out_shape, dtype=torch.float16, device=x.device)
    w_c = _ensure_aligned_contiguous(weight)
    has_bias = bias is not None
    b_c = (
        _ensure_aligned_contiguous(bias.to(torch.float16) if bias.dtype != torch.float16 else bias)
        if has_bias
        else w_c.view(-1)[:VAE_FFN_N_DIM]
    )
    with torch.cuda.device(x.device):
        out_2d = torch.empty((x_2d.shape[0], VAE_FFN_I_DIM), dtype=torch.float16, device=x.device)
        fn = _get_compiled(x.device, has_bias=has_bias, gate_first=gate_first)
        fn(x_2d, w_c, b_c, out_2d)
    return out_2d.reshape(out_shape)


def _fallback_swiglu(
    x: torch.Tensor,
    weight: torch.Tensor,
    bias: torch.Tensor | None,
    *,
    gate_first: bool = False,
) -> torch.Tensor:
    y = F.linear(x, weight, bias)
    first, second = y.float().chunk(2, dim=-1)
    gate, up = (first, second) if gate_first else (second, first)
    return (up * F.silu(gate)).to(torch.float16)


def _custom_op_registered() -> bool:
    try:
        return hasattr(torch.ops.trtllm, "minimax_h3_v2_vae_ffn_swiglu_w6_u1")
    except (AttributeError, RuntimeError):
        return False


if not _custom_op_registered():

    @torch.library.custom_op(
        "trtllm::minimax_h3_v2_vae_ffn_swiglu_w6_u1",
        mutates_args=(),
        device_types=("cuda", "cpu"),
        tags=(torch.Tag.needs_fixed_stride_order,),
    )
    def _vae_ffn_swiglu_w6_op(
        x: torch.Tensor,
        weight: torch.Tensor,
        bias: torch.Tensor | None = None,
        gate_first: bool = False,
    ) -> torch.Tensor:
        if (
            x.is_cuda
            and weight.is_cuda
            and weight.device == x.device
            and (bias is None or bias.device == x.device)
            and vae_ffn_w6_available()
            and x.dtype == torch.float16
            and weight.dtype == torch.float16
            and x.shape[-1] == VAE_FFN_K_DIM
            and weight.shape == (VAE_FFN_N_DIM, VAE_FFN_K_DIM)
        ):
            return run_vae_ffn_w6(x, weight, bias, gate_first=bool(gate_first))
        return _fallback_swiglu(x, weight, bias, gate_first=bool(gate_first))

    @_vae_ffn_swiglu_w6_op.register_fake
    def _vae_ffn_swiglu_w6_fake(
        x: torch.Tensor,
        weight: torch.Tensor,
        bias: torch.Tensor | None = None,
        gate_first: bool = False,
    ) -> torch.Tensor:
        del bias, gate_first
        return x.new_empty((*x.shape[:-1], weight.shape[0] // 2), dtype=torch.float16)


def apply_vae_ffn_w6(
    x: torch.Tensor,
    weight: torch.Tensor,
    bias: torch.Tensor | None = None,
    *,
    gate_first: bool = False,
) -> torch.Tensor:
    """Fullgraph-safe SM100 CuTe-DSL FP16 Video VAE FFN SwiGLU."""
    return torch.ops.trtllm.minimax_h3_v2_vae_ffn_swiglu_w6_u1(x, weight, bias, bool(gate_first))


__all__ = [
    "VAE_FFN_I_DIM",
    "VAE_FFN_K_DIM",
    "VAE_FFN_N_DIM",
    "apply_vae_ffn_w6",
    "vae_ffn_w6_available",
    "vae_ffn_w6_shape_ok",
]
