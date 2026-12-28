# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

# Target-local kernel: specialized for single-GPU (Ulysses=1) SM100 BF16 CTA layout and fusions.

"""MiniMax-H3 Blackwell SM100 CuTe-DSL BF16 GEMM + Fused Gated-Residual kernel (G04).

Targets the two N=5376 DiT output projections:
  - ``to_out`` (K=7168): delegates to ``gemm_gated_res_w5.h3_gemm_gated_res_w5``.
  - ``down_proj`` (K=14336): executes the certified G04 SM100 3-subtile A-collector
    schedules (14 x 384 = 5376 zero-padding-waste tiling, preferred 4x1 / fallback 2x1
    cluster, ``group_n=5``, ``hold=4``, early TMEM drain, and TMA S2G store):
      * ``v11_packed_pf_h4``: main schedule with eager residual prefetch and packed
        uint32 BF16x2 epilogue store (used for 75-cluster shapes such as M=37893,
        37898, 37912 and all non-sparse-tail shapes).
      * ``v11_1l_m2_h``: single-launch mixed ``nsub=3 -> tail_nsub=2`` schedule
        dispatched automatically when the final wave is sparse and bijective under
        ``group_n=5`` (e.g. M=37886, 74 clusters on 152-SM Blackwell GPUs).

Computes the exact BF16 gated-residual update in the epilogue:

    residual_new = fma_bf16x2(gate[idx], bf16(x @ W.T), residual)
"""

import logging
from typing import Any

import torch
import torch.nn.functional as F

try:
    from tensorrt_llm._torch.cute_dsl_utils import IS_CUTLASS_DSL_AVAILABLE
    from tensorrt_llm._utils import get_sm_version
    from tensorrt_llm.logger import logger
except ImportError:
    IS_CUTLASS_DSL_AVAILABLE = True
    logger = logging.getLogger(__name__)

    def get_sm_version() -> int:
        if not torch.cuda.is_available():
            return 0
        major, minor = torch.cuda.get_device_capability()
        return major * 10 + minor


try:
    from tensorrt_llm._torch.visual_gen.modeling_v2.catalog.gemm.bf16_gemm_quack import (
        bf16_gemm_quack_available,
        bf16_gemm_quack_shape_ok,
    )
except ImportError:

    def bf16_gemm_quack_available() -> bool:
        return False

    def bf16_gemm_quack_shape_ok(in_features: int, out_features: int) -> bool:
        return False


N_DIM = 5376
TO_OUT_K_DIM = 7168
DOWN_PROJ_K_DIM = 14336
H3_HIDDEN_DIM = N_DIM
H3_TO_OUT_K = TO_OUT_K_DIM
H3_DOWN_PROJ_K = DOWN_PROJ_K_DIM
SUPPORTED_K_DIMS = (TO_OUT_K_DIM, DOWN_PROJ_K_DIM)
ROW_BYTES = N_DIM * 2

L2_HINTS = {
    "normal": 0x1000000000000000,
    "first": 0x12F0000000000000,
    "last": 0x14F0000000000000,
}

DEFAULT_DOWN_PROJ_VARIANT = "v11_packed_pf_h4"
DEFAULT_DOWN_PROJ_SPARSE_TAIL_VARIANT = "v11_1l_m2_h"


_CUTE_DSL_AVAILABLE = False
_HAS_TCGEN05_PRIMS = False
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
        from cutlass.pipeline import pipeline_init_arrive, pipeline_init_wait
        from cutlass.utils.blackwell_helpers import get_smem_store_op, get_tmem_load_op

        try:
            from cutlass.experimental import primitives as prims

            _HAS_TCGEN05_PRIMS = True
        except ImportError:
            prims = None
            _HAS_TCGEN05_PRIMS = False

        _CUTE_DSL_AVAILABLE = True
    except ImportError:
        _CUTE_DSL_AVAILABLE = False


if _CUTE_DSL_AVAILABLE and cute is not None and dsl_user_op is not None:

    def _asm(ret, args, text, cons, side=False, loc=None, ip=None):
        return llvm.inline_asm(
            ret,
            args,
            text,
            cons,
            has_side_effects=side,
            is_align_stack=False,
            asm_dialect=llvm.AsmDialect.AD_ATT,
            loc=loc,
            ip=ip,
        )

    def _ext(res, ty, n, cls, loc=None, ip=None):
        return [cls(llvm.extractvalue(ty, res, [i], loc=loc, ip=ip)) for i in range(n)]

    @dsl_user_op
    def _ld_stream_v8(addr: cutlass.Int64, *, loc=None, ip=None):
        """256-bit streaming global load bypassing L1 with L2 evict-first policy."""
        res = _asm(
            llvm.StructType.get_literal([T.i32()] * 8),
            [cutlass.Int64(addr).ir_value(loc=loc, ip=ip)],
            "ld.global.nc.L1::no_allocate.L2::evict_first.v8.u32 "
            "{$0, $1, $2, $3, $4, $5, $6, $7}, [$8];",
            "=r,=r,=r,=r,=r,=r,=r,=r,l",
            loc=loc,
            ip=ip,
        )
        return _ext(res, T.i32(), 8, cutlass.Uint32, loc=loc, ip=ip)

    @dsl_user_op
    def _ld_stream_v8_eager(addr: cutlass.Int64, *, loc=None, ip=None):
        """Side-effecting 256-bit streaming load so LLVM keeps preloads ahead of barriers."""
        res = _asm(
            llvm.StructType.get_literal([T.i32()] * 8),
            [cutlass.Int64(addr).ir_value(loc=loc, ip=ip)],
            "ld.global.nc.L1::no_allocate.L2::evict_first.v8.u32 "
            "{$0, $1, $2, $3, $4, $5, $6, $7}, [$8];",
            "=r,=r,=r,=r,=r,=r,=r,=r,l",
            side=True,
            loc=loc,
            ip=ip,
        )
        return _ext(res, T.i32(), 8, cutlass.Uint32, loc=loc, ip=ip)

    @dsl_user_op
    def _ld_keep_v8(addr: cutlass.Int64, *, loc=None, ip=None):
        """256-bit L1-resident global load for small gate tables."""
        res = _asm(
            llvm.StructType.get_literal([T.i32()] * 8),
            [cutlass.Int64(addr).ir_value(loc=loc, ip=ip)],
            "ld.global.nc.L1::evict_last.v8.u32 {$0, $1, $2, $3, $4, $5, $6, $7}, [$8];",
            "=r,=r,=r,=r,=r,=r,=r,=r,l",
            loc=loc,
            ip=ip,
        )
        return _ext(res, T.i32(), 8, cutlass.Uint32, loc=loc, ip=ip)

    @dsl_user_op
    def _pack_bf16x2(
        lo: cutlass.Float32, hi: cutlass.Float32, *, loc=None, ip=None
    ) -> cutlass.Uint32:
        """Round two FP32 values to packed BF16x2 (RNE)."""
        return cutlass.Uint32(
            _asm(
                T.i32(),
                [
                    cutlass.Float32(lo).ir_value(loc=loc, ip=ip),
                    cutlass.Float32(hi).ir_value(loc=loc, ip=ip),
                ],
                "cvt.rn.bf16x2.f32 $0, $2, $1;",
                "=r,f,f",
                loc=loc,
                ip=ip,
            )
        )

    @dsl_user_op
    def _unpack_bf16x2(v: cutlass.Uint32, *, loc=None, ip=None):
        """Exact lossless widen of packed BF16x2 to two FP32 values."""
        res = _asm(
            llvm.StructType.get_literal([T.f32(), T.f32()]),
            [cutlass.Uint32(v).ir_value(loc=loc, ip=ip)],
            "{\n.reg .b32 t0, t1;\nshl.b32 t0, $2, 16;\nand.b32 t1, $2, 0xFFFF0000;\n"
            "mov.b32 $0, t0;\nmov.b32 $1, t1;\n}",
            "=f,=f,r",
            loc=loc,
            ip=ip,
        )
        return tuple(_ext(res, T.f32(), 2, cutlass.Float32, loc=loc, ip=ip))

    @dsl_user_op
    def _fma_bf16x2(
        a: cutlass.Uint32, b: cutlass.Uint32, c: cutlass.Uint32, *, loc=None, ip=None
    ) -> cutlass.Uint32:
        """Packed BF16x2 FMA ``a * b + c`` matching ``adaln_cute.fma_bf16x2`` bit-for-bit."""
        return cutlass.Uint32(
            _asm(
                T.i32(),
                [
                    cutlass.Uint32(a).ir_value(loc=loc, ip=ip),
                    cutlass.Uint32(b).ir_value(loc=loc, ip=ip),
                    cutlass.Uint32(c).ir_value(loc=loc, ip=ip),
                ],
                "fma.rn.bf16x2 $0, $1, $2, $3;",
                "=r,r,r,r",
                loc=loc,
                ip=ip,
            )
        )

    def _regroup_mma_modes(tensor):
        """((ATOM_M, ATOM_N), MMA_M, MMA_N, ...) -> ((ATOM_M, MMA_M), (ATOM_N, MMA_N), ...)."""
        layout = tensor.layout
        shape = layout.shape
        stride = layout.stride
        new_shape = ((shape[0][0], shape[1]), (shape[0][1], shape[2]), *shape[3:])
        new_stride = ((stride[0][0], stride[1]), (stride[0][1], stride[2]), *stride[3:])
        return cute.make_tensor(tensor.iterator, cute.make_layout(new_shape, stride=new_stride))

    class GemmGatedRes:
        """Persistent warp-specialized 2-CTA SM100 tcgen05 BF16 GEMM with fused gated-residual
        epilogue supporting G04 ``v11_packed_pf_h4`` and sparse-tail ``v11_1l_m2_h`` schedules.
        """

        def __init__(
            self,
            *,
            k_dim: int,
            n_dim: int = N_DIM,
            prefetch_res: bool = False,
            packed_epi_store: bool = False,
            mixed_tail_nsub: int = 0,
        ):
            self.k_dim = int(k_dim)
            self.n_dim = int(n_dim)
            self.tile_n = 128
            self.nsub = 3
            assert self.n_dim % (self.tile_n * self.nsub) == 0, (
                f"n_dim={self.n_dim} must be divisible by {self.tile_n * self.nsub}"
            )
            self.mixed_tail_nsub = int(mixed_tail_nsub)
            assert self.mixed_tail_nsub in (0, 2), (
                f"Invalid mixed_tail_nsub={self.mixed_tail_nsub}; expected 0 or 2"
            )
            self.acc_dtype = cutlass.Float32
            self.use_2cta_instrs = True
            self.cta_group = tcgen05.CtaGroup.TWO
            self.mma_tiler_mn = (256, self.tile_n)
            self.cluster_shape_mn = (2, 1)
            self.preferred_cluster_mn = (4, 1)
            self.slot_m = self.preferred_cluster_mn[0]

            self.num_n_tiles_total = self.n_dim // self.tile_n
            self.num_n_slots = self.num_n_tiles_total // self.nsub
            self.hold = 4
            self.a_collector = bool(_HAS_TCGEN05_PRIMS)
            self.group_n = 5
            self.a_hint = "first"
            self.b_hint = "last"
            self.epi_n = 32
            self.mma_inst_tile_k = 4
            self.prefetch_res = bool(prefetch_res)
            self.packed_epi_store = bool(packed_epi_store)
            self.arch = "sm_100"

            self.occupancy = 1
            self.split_k = 1
            self.epi_groups = 4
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
            self.out_cta_tile = (self.cta_tile_shape_mnk[0], self.tile_n)

            self.cluster_layout_vmnk = cute.tiled_divide(
                cute.make_layout((*self.cluster_shape_mn, 1)),
                (tiled_mma.thr_id.shape,),
            )
            self.pref_cluster_layout_vmnk = cute.tiled_divide(
                cute.make_layout((*self.preferred_cluster_mn, 1)),
                (tiled_mma.thr_id.shape,),
            )
            self.epi_tile = (
                cute.make_layout(self.cta_tile_shape_mnk[0]),
                cute.make_layout(self.epi_n),
            )

            self.num_acc_stage = 1
            a_smem_one = utils.sm100.make_smem_layout_a(tiled_mma, self.mma_tiler, self.a_dtype, 1)
            b_smem_one = utils.sm100.make_smem_layout_b(tiled_mma, self.mma_tiler, self.b_dtype, 1)
            ab_bytes = cute.size_in_bytes(
                self.a_dtype, a_smem_one
            ) + self.nsub * cute.size_in_bytes(self.b_dtype, b_smem_one)
            c_smem_one = utils.sm100.make_smem_layout_epi(
                self.c_dtype, self.c_layout, self.epi_tile, 1
            )
            c_bytes = cute.size_in_bytes(self.c_dtype, c_smem_one)
            reserved = 1024
            min_c_stage = max(2, self.epi_groups)
            self.num_ab_stage = (self.smem_capacity - reserved - min_c_stage * c_bytes) // ab_bytes
            assert self.num_ab_stage >= 2, f"Insufficient SMEM for AB stages: {self.num_ab_stage}"
            num_c_stage = (
                min_c_stage
                + (
                    self.smem_capacity
                    - reserved
                    - min_c_stage * c_bytes
                    - self.num_ab_stage * ab_bytes
                )
                // c_bytes
            )
            self.num_c_stage = num_c_stage - (num_c_stage % self.epi_groups)
            assert self.num_c_stage >= self.epi_groups, (
                f"Insufficient SMEM for C stages: {self.num_c_stage} < {self.epi_groups}"
            )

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

        def _make_tma_and_grid(self, mX: cute.Tensor, mW: cute.Tensor, mOut: cute.Tensor):
            S = mX.shape[0]
            K = self.k_dim
            N = self.n_dim
            a = cute.make_tensor(mX.iterator, cute.make_layout((S, K, 1), stride=(K, 1, 0)))
            b = cute.make_tensor(mW.iterator, cute.make_layout((N, K, 1), stride=(K, 1, 0)))
            c = cute.make_tensor(mOut.iterator, cute.make_layout((S, N, 1), stride=(N, 1, 0)))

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
            num_slot_tiles = num_m_clusters * self.num_n_slots
            grid = (self.slot_m, 1, num_slot_tiles)

            return (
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
                S,
                num_m_clusters,
                grid,
            )

        @cute.jit
        def launch_gated_res(
            self,
            mX: cute.Tensor,
            mW: cute.Tensor,
            mRes: cute.Tensor,
            mGate: cute.Tensor,
            mIdx: cute.Tensor,
            mOut: cute.Tensor,
            max_active_clusters: cutlass.Constexpr,
            stream,
        ):
            (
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
                S,
                num_m_clusters,
                grid,
            ) = self._make_tma_and_grid(mX, mW, mOut)
            kernel_obj = self.kernel_gated_res(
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
                mOut,
                mRes,
                mGate,
                mIdx,
                self.pref_cluster_layout_vmnk,
                self.cluster_layout_vmnk,
                self.a_smem_layout_staged,
                self.b_smem_layout_staged,
                self.c_smem_layout_staged,
                self.epi_tile,
                S,
                num_m_clusters,
                cutlass.Int32(0),
            )
            kernel_obj.launch(
                grid=grid,
                block=[self.threads_per_cta, 1, 1],
                cluster=(*self.preferred_cluster_mn, 1),
                fallback_cluster=(*self.cluster_shape_mn, 1),
                stream=stream,
                smem_merge_branch_allocs=True,
            )

        @cute.jit
        def launch_gated_res_slice(
            self,
            mX: cute.Tensor,
            mW: cute.Tensor,
            mRes: cute.Tensor,
            mGate: cute.Tensor,
            mIdx: cute.Tensor,
            mOut: cute.Tensor,
            tile_offset: cutlass.Int32,
            grid_z: cutlass.Int32,
            max_active_clusters: cutlass.Constexpr,
            stream,
        ):
            (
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
                S,
                num_m_clusters,
                _full_grid,
            ) = self._make_tma_and_grid(mX, mW, mOut)
            slice_grid = (self.slot_m, 1, grid_z)
            kernel_obj = self.kernel_gated_res(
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
                mOut,
                mRes,
                mGate,
                mIdx,
                self.pref_cluster_layout_vmnk,
                self.cluster_layout_vmnk,
                self.a_smem_layout_staged,
                self.b_smem_layout_staged,
                self.c_smem_layout_staged,
                self.epi_tile,
                S,
                num_m_clusters,
                tile_offset,
            )
            kernel_obj.launch(
                grid=slice_grid,
                block=[self.threads_per_cta, 1, 1],
                cluster=(*self.preferred_cluster_mn, 1),
                fallback_cluster=(*self.cluster_shape_mn, 1),
                stream=stream,
                smem_merge_branch_allocs=True,
            )

        @cute.jit
        def _clc_next(self, clc_pipeline, clc_state, clc_response_ptr, rank):
            clc_pipeline.consumer_wait(clc_state)
            rx, _, rz, vld = cute.arch.clc_response(clc_response_ptr)
            cute.arch.fence_proxy("async.shared", space="cta")
            clc_pipeline.consumer_release(clc_state)
            clc_state.advance()
            return rx + rank, rz, vld != 0, clc_state

        def _tile_mn(self, tile_idx, num_m_clusters):
            num_n_slots = self.num_n_slots
            gsz = num_m_clusters * self.group_n
            grp = tile_idx // gsz
            rem = tile_idx - grp * gsz
            if cutlass.const_expr(num_n_slots % self.group_n == 0):
                m_cl = rem // self.group_n
                n_t = grp * self.group_n + (rem - m_cl * self.group_n)
            else:
                gn = cutlass.min(self.group_n, num_n_slots - grp * self.group_n)
                m_cl = rem // gn
                n_t = grp * self.group_n + (rem - m_cl * gn)
            return m_cl, n_t

        @cute.jit
        def _tile_m_b3(
            self,
            tile_idx: cutlass.Int32,
            tile_offset: cutlass.Int32,
            num_m_clusters: cutlass.Int32,
        ):
            not_tail = tile_idx < tile_offset
            is_tail = tile_idx >= tile_offset
            bulk_idx = cutlass.min(
                tile_idx,
                cutlass.max(tile_offset - cutlass.Int32(1), cutlass.Int32(0)),
            )
            m_bulk, nt_bulk = self._tile_mn(bulk_idx, num_m_clusters)
            b0_bulk = nt_bulk * cutlass.Int32(3)
            b1_bulk = b0_bulk + cutlass.Int32(1)
            b2_bulk = b0_bulk + cutlass.Int32(2)

            t_rel = cutlass.max(tile_idx - tile_offset, cutlass.Int32(0))
            pair_id = t_rel // cutlass.Int32(3)
            sub_pair = t_rel - pair_id * cutlass.Int32(3)
            orig_even = tile_offset + pair_id * cutlass.Int32(2)
            m_tail, nt3_tail = self._tile_mn(orig_even, num_m_clusters)
            b0_tail = nt3_tail * cutlass.Int32(3) + sub_pair * cutlass.Int32(2)
            b1_tail = b0_tail + cutlass.Int32(1)
            b2_tail = b1_tail

            m_cl = cutlass.Int32(m_bulk)
            b0 = cutlass.Int32(b0_bulk)
            b1 = cutlass.Int32(b1_bulk)
            b2 = cutlass.Int32(b2_bulk)
            if is_tail:
                m_cl = cutlass.Int32(m_tail)
                b0 = cutlass.Int32(b0_tail)
                b1 = cutlass.Int32(b1_tail)
                b2 = cutlass.Int32(b2_tail)
            return m_cl, b0, b1, b2, not_tail

        @cute.kernel
        def kernel_gated_res(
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
            mOut: cute.Tensor,
            mRes: cute.Tensor,
            mGate: cute.Tensor,
            mIdx: cute.Tensor,
            pref_cluster_layout_vmnk: cute.Layout,
            cluster_layout_vmnk: cute.Layout,
            a_smem_layout_staged: cute.ComposedLayout,
            b_smem_layout_staged: cute.ComposedLayout,
            c_smem_layout_staged: cute.ComposedLayout,
            epi_tile: cute.Tile,
            seq_len: cutlass.Int32,
            num_m_clusters: cutlass.Int32,
            tile_offset: cutlass.Int32,
        ):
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
                    mRes,
                    mGate,
                    mIdx,
                    pref_cluster_layout_vmnk,
                    a_smem_layout_staged,
                    b_smem_layout_staged,
                    c_smem_layout_staged,
                    epi_tile,
                    seq_len,
                    num_m_clusters,
                    tile_offset,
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
                    mRes,
                    mGate,
                    mIdx,
                    cluster_layout_vmnk,
                    a_smem_layout_staged,
                    b_smem_layout_staged,
                    c_smem_layout_staged,
                    epi_tile,
                    seq_len,
                    num_m_clusters,
                    tile_offset,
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
            mRes: cute.Tensor,
            mGate: cute.Tensor,
            mIdx: cute.Tensor,
            cluster_layout_vmnk: cute.Layout,
            a_smem_layout_staged: cute.ComposedLayout,
            b_smem_layout_staged: cute.ComposedLayout,
            c_smem_layout_staged: cute.ComposedLayout,
            epi_tile: cute.Tile,
            seq_len: cutlass.Int32,
            num_m_clusters: cutlass.Int32,
            tile_offset: cutlass.Int32,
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
                clc_mbar_ptr: cute.struct.MemRange[cutlass.Int64, 2]
                clc_response: cute.struct.Align[cute.struct.MemRange[cutlass.Int32, 4], 16]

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
            for j in cutlass.range_constexpr(self.nsub):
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
                num_stages=1,
                producer_group=pipeline.CooperativeGroup(pipeline.Agent.Thread),
                consumer_group=pipeline.CooperativeGroup(
                    pipeline.Agent.Thread, 32 * (1 + cluster_size * num_role_warps)
                ),
                tx_count=16,
                cta_layout_vmnk=cluster_layout_vmnk,
                defer_sync=True,
            )
            clc_response_ptr = storage.clc_response.data_ptr()
            clc_state = pipeline.make_pipeline_state(pipeline.PipelineUserType.Consumer, 1)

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

            if warp_idx == self.sched_warp_id:
                if cta_rank_in_cluster == 0:
                    clc_prod_state = pipeline.make_pipeline_state(
                        pipeline.PipelineUserType.ProducerConsumer, 1
                    )
                    valid = cutlass.Boolean(True)
                    while valid:
                        clc_pipeline.producer_acquire(clc_prod_state)
                        mbar_addr = clc_pipeline.producer_get_barrier(clc_prod_state)
                        with cute.arch.elect_one():
                            cute.arch.issue_clc_query(mbar_addr, clc_response_ptr)
                        clc_prod_state.advance()
                        _, _, valid, clc_state = self._clc_next(
                            clc_pipeline, clc_state, clc_response_ptr, 0
                        )
                    clc_pipeline.producer_tail(clc_prod_state)

            if warp_idx == self.tma_warp_id:
                tile_idx = bidz
                x_cta = bidx
                valid = cutlass.Boolean(True)
                while valid:
                    if cutlass.const_expr(self.mixed_tail_nsub > 0):
                        m_cl, b0_m, b1_m, b2_m, _not_tail_tma = self._tile_m_b3(
                            tile_idx, tile_offset, num_m_clusters
                        )
                        b_tiles_tma = (b0_m, b1_m, b2_m)
                        pair_in_slot = x_cta // cute.size(tiled_mma.thr_id.shape)
                        mma_tile_m = m_cl * pairs_per_slot + pair_in_slot
                        tAgA_slice = tAgA[(None, mma_tile_m, None, 0)]
                        tBgB_slices = []
                        for j in cutlass.range_constexpr(self.nsub):
                            tBgB_slices.append(tBgB[(None, b_tiles_tma[j], None, 0)])
                    else:
                        m_cl, n_t = self._tile_mn(tile_idx + tile_offset, num_m_clusters)
                        pair_in_slot = x_cta // cute.size(tiled_mma.thr_id.shape)
                        mma_tile_m = m_cl * pairs_per_slot + pair_in_slot
                        tAgA_slice = tAgA[(None, mma_tile_m, None, 0)]
                        tBgB_slices = []
                        for j in cutlass.range_constexpr(self.nsub):
                            tBgB_slices.append(tBgB[(None, n_t * self.nsub + j, None, 0)])

                    ab_producer.reset()
                    peek_ab_empty_status = ab_producer.try_acquire()

                    for _k_tile in cutlass.range(0, k_tile_cnt, 1, unroll=1):
                        handle = ab_producer.acquire_and_advance(peek_ab_empty_status)
                        cute.copy(
                            tma_atom_a,
                            tAgA_slice[(None, handle.count)],
                            tAsA[(None, handle.index)],
                            tma_bar_ptr=handle.barrier,
                            mcast_mask=a_full_mcast_mask,
                            cache_policy=cutlass.Int64(L2_HINTS[self.a_hint]),
                        )
                        for j in cutlass.range_constexpr(self.nsub):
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

            if warp_idx == self.mma_warp_id:
                tmem_ptr = tmem.retrieve_ptr(self.acc_dtype)
                tCtAcc_base = cute.make_tensor(tmem_ptr, tCtAcc_fake.layout)

                hold_stages = self.hold
                assert 1 <= hold_stages <= self.num_ab_stage and k_tile_cnt >= 2 * hold_stages
                accs = [tCtAcc_base[(None, None, None, j)] for j in range(3)]
                use_op = None
                if cutlass.const_expr(self.a_collector):
                    use_op = getattr(prims.Tcgen05MMACollectorOp, "USE", None)
                    a_stage_bytes = cute.size_in_bytes(
                        self.a_dtype, cute.slice_(a_smem_layout_staged, (None, None, None, 0))
                    )
                    b_stage_bytes = cute.size_in_bytes(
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
                        for j in range(3)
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
                        for j in range(3)
                    ]

                acc_s0 = pipeline.make_pipeline_state(pipeline.PipelineUserType.Producer, 1)
                acc_s1 = pipeline.make_pipeline_state(pipeline.PipelineUserType.Producer, 1)
                acc_s2 = pipeline.make_pipeline_state(pipeline.PipelineUserType.Producer, 1)
                tile_idx = bidz
                x_cta = bidx
                valid = cutlass.Boolean(True)
                while valid:
                    not_tail_mma = cutlass.Boolean(True)
                    if cutlass.const_expr(self.mixed_tail_nsub > 0):
                        m_cl, _b0_m, _b1_m, _b2_m, not_tail_mma = self._tile_m_b3(
                            tile_idx, tile_offset, num_m_clusters
                        )
                    else:
                        m_cl, _ = self._tile_mn(tile_idx + tile_offset, num_m_clusters)
                    pair_in_slot = x_cta // cute.size(tiled_mma.thr_id.shape)
                    mma_tile_m = m_cl * pairs_per_slot + pair_in_slot
                    pair_valid = (mma_tile_m * 256) < seq_len

                    do_j0 = pair_valid
                    do_j1 = pair_valid
                    do_j2 = pair_valid
                    if cutlass.const_expr(self.mixed_tail_nsub > 0):
                        do_j2 = pair_valid & not_tail_mma

                    if is_leader_cta:
                        ab_consumer.reset()
                        acc_pipes[0].producer_acquire(acc_s0)
                        held = []
                        for kk in cutlass.range_constexpr(hold_stages):
                            handle = ab_consumer.wait_and_advance()
                            if do_j0:
                                crd = (None, None, None, handle.index)
                                tiled_mma.set(tcgen05.Field.ACCUMULATE, kk != 0)
                                cute.gemm(tiled_mma, accs[0], tCrA[crd], tCrBs[0][crd], accs[0])
                            held.append(handle)
                        acc_pipes[1].producer_acquire(acc_s1)
                        for kk in cutlass.range_constexpr(hold_stages):
                            if do_j1:
                                crd = (None, None, None, held[kk].index)
                                tiled_mma.set(tcgen05.Field.ACCUMULATE, kk != 0)
                                cute.gemm(tiled_mma, accs[1], tCrA[crd], tCrBs[1][crd], accs[1])
                        acc_pipes[2].producer_acquire(acc_s2)
                        for kk in cutlass.range_constexpr(hold_stages):
                            if do_j2:
                                crd = (None, None, None, held[kk].index)
                                tiled_mma.set(tcgen05.Field.ACCUMULATE, kk != 0)
                                cute.gemm(tiled_mma, accs[2], tCrA[crd], tCrBs[2][crd], accs[2])
                            held[kk].release()

                        if cutlass.const_expr(self.mixed_tail_nsub == 0):
                            for _k_tile in cutlass.range(
                                hold_stages, k_tile_cnt - hold_stages, 1, unroll=1
                            ):
                                handle = ab_consumer.wait_and_advance()
                                if pair_valid:
                                    if cutlass.const_expr(self.a_collector):
                                        soff_a = cutlass.Int32(handle.index) * a_stage_bytes
                                        soff_b = cutlass.Int32(handle.index) * b_stage_bytes
                                        da = desc_a_root.advance_start_address(soff_a)
                                        db0 = desc_b_roots[0].advance_start_address(soff_b)
                                        db1 = desc_b_roots[1].advance_start_address(soff_b)
                                        db2 = desc_b_roots[2].advance_start_address(soff_b)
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
                                                if cutlass.const_expr(use_op is not None):
                                                    prims.tcgen05_mma(
                                                        prims.Tcgen05MMAKind.F16,
                                                        prims.CTAGroup.CTA_2,
                                                        acc_tmem[1],
                                                        dak,
                                                        db1.advance_start_address(koff),
                                                        idesc,
                                                        True,
                                                        collector_op=use_op,
                                                    )
                                                    prims.tcgen05_mma(
                                                        prims.Tcgen05MMAKind.F16,
                                                        prims.CTAGroup.CTA_2,
                                                        acc_tmem[2],
                                                        dak,
                                                        db2.advance_start_address(koff),
                                                        idesc,
                                                        True,
                                                        collector_op=prims.Tcgen05MMACollectorOp.LASTUSE,
                                                    )
                                                else:
                                                    prims.tcgen05_mma(
                                                        prims.Tcgen05MMAKind.F16,
                                                        prims.CTAGroup.CTA_2,
                                                        acc_tmem[1],
                                                        dak,
                                                        db1.advance_start_address(koff),
                                                        idesc,
                                                        True,
                                                    )
                                                    prims.tcgen05_mma(
                                                        prims.Tcgen05MMAKind.F16,
                                                        prims.CTAGroup.CTA_2,
                                                        acc_tmem[2],
                                                        dak,
                                                        db2.advance_start_address(koff),
                                                        idesc,
                                                        True,
                                                    )
                                    else:
                                        crd = (None, None, None, handle.index)
                                        for j in cutlass.range_constexpr(3):
                                            tiled_mma.set(tcgen05.Field.ACCUMULATE, True)
                                            cute.gemm(
                                                tiled_mma,
                                                accs[j],
                                                tCrA[crd],
                                                tCrBs[j][crd],
                                                accs[j],
                                            )
                                handle.release()
                        else:
                            if do_j2:
                                for _k_tile in cutlass.range(
                                    hold_stages, k_tile_cnt - hold_stages, 1, unroll=1
                                ):
                                    handle = ab_consumer.wait_and_advance()
                                    if cutlass.const_expr(self.a_collector):
                                        soff_a = cutlass.Int32(handle.index) * a_stage_bytes
                                        soff_b = cutlass.Int32(handle.index) * b_stage_bytes
                                        da = desc_a_root.advance_start_address(soff_a)
                                        db0 = desc_b_roots[0].advance_start_address(soff_b)
                                        db1 = desc_b_roots[1].advance_start_address(soff_b)
                                        db2 = desc_b_roots[2].advance_start_address(soff_b)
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
                                                if cutlass.const_expr(use_op is not None):
                                                    prims.tcgen05_mma(
                                                        prims.Tcgen05MMAKind.F16,
                                                        prims.CTAGroup.CTA_2,
                                                        acc_tmem[1],
                                                        dak,
                                                        db1.advance_start_address(koff),
                                                        idesc,
                                                        True,
                                                        collector_op=use_op,
                                                    )
                                                    prims.tcgen05_mma(
                                                        prims.Tcgen05MMAKind.F16,
                                                        prims.CTAGroup.CTA_2,
                                                        acc_tmem[2],
                                                        dak,
                                                        db2.advance_start_address(koff),
                                                        idesc,
                                                        True,
                                                        collector_op=prims.Tcgen05MMACollectorOp.LASTUSE,
                                                    )
                                                else:
                                                    prims.tcgen05_mma(
                                                        prims.Tcgen05MMAKind.F16,
                                                        prims.CTAGroup.CTA_2,
                                                        acc_tmem[1],
                                                        dak,
                                                        db1.advance_start_address(koff),
                                                        idesc,
                                                        True,
                                                    )
                                                    prims.tcgen05_mma(
                                                        prims.Tcgen05MMAKind.F16,
                                                        prims.CTAGroup.CTA_2,
                                                        acc_tmem[2],
                                                        dak,
                                                        db2.advance_start_address(koff),
                                                        idesc,
                                                        True,
                                                    )
                                    else:
                                        crd = (None, None, None, handle.index)
                                        for j in cutlass.range_constexpr(3):
                                            tiled_mma.set(tcgen05.Field.ACCUMULATE, True)
                                            cute.gemm(
                                                tiled_mma,
                                                accs[j],
                                                tCrA[crd],
                                                tCrBs[j][crd],
                                                accs[j],
                                            )
                                    handle.release()
                            else:
                                if do_j1:
                                    for _k_tile in cutlass.range(
                                        hold_stages, k_tile_cnt - hold_stages, 1, unroll=1
                                    ):
                                        handle = ab_consumer.wait_and_advance()
                                        if cutlass.const_expr(self.a_collector):
                                            soff_a = cutlass.Int32(handle.index) * a_stage_bytes
                                            soff_b = cutlass.Int32(handle.index) * b_stage_bytes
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
                                            crd = (None, None, None, handle.index)
                                            for j in cutlass.range_constexpr(2):
                                                tiled_mma.set(tcgen05.Field.ACCUMULATE, True)
                                                cute.gemm(
                                                    tiled_mma,
                                                    accs[j],
                                                    tCrA[crd],
                                                    tCrBs[j][crd],
                                                    accs[j],
                                                )
                                        handle.release()
                                else:
                                    for _k_tile in cutlass.range(
                                        hold_stages, k_tile_cnt - hold_stages, 1, unroll=1
                                    ):
                                        handle = ab_consumer.wait_and_advance()
                                        handle.release()

                        held2 = []
                        for kk in cutlass.range_constexpr(hold_stages):
                            handle = ab_consumer.wait_and_advance()
                            if do_j0:
                                crd = (None, None, None, handle.index)
                                tiled_mma.set(tcgen05.Field.ACCUMULATE, True)
                                cute.gemm(tiled_mma, accs[0], tCrA[crd], tCrBs[0][crd], accs[0])
                            held2.append(handle)
                        acc_pipes[0].producer_commit(acc_s0)
                        for kk in cutlass.range_constexpr(hold_stages):
                            if do_j1:
                                crd = (None, None, None, held2[kk].index)
                                tiled_mma.set(tcgen05.Field.ACCUMULATE, True)
                                cute.gemm(tiled_mma, accs[1], tCrA[crd], tCrBs[1][crd], accs[1])
                        acc_pipes[1].producer_commit(acc_s1)
                        for kk in cutlass.range_constexpr(hold_stages):
                            if do_j2:
                                crd = (None, None, None, held2[kk].index)
                                tiled_mma.set(tcgen05.Field.ACCUMULATE, True)
                                cute.gemm(tiled_mma, accs[2], tCrA[crd], tCrBs[2][crd], accs[2])
                            held2[kk].release()
                        acc_pipes[2].producer_commit(acc_s2)

                    acc_s0.advance()
                    acc_s1.advance()
                    acc_s2.advance()
                    x_cta, tile_idx, valid, clc_state = self._clc_next(
                        clc_pipeline, clc_state, clc_response_ptr, cta_rank_in_cluster
                    )
                acc_pipes[0].producer_tail(acc_s0)
                acc_pipes[1].producer_tail(acc_s1)
                acc_pipes[2].producer_tail(acc_s2)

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

                tTR_rAcc = cute.make_rmem_tensor(frag_shape, self.acc_dtype)
                tTR_rC = cute.make_rmem_tensor(frag_shape, self.c_dtype)
                if cutlass.const_expr(self.packed_epi_store):
                    tTR_rCu = cute.recast_tensor(tTR_rC, cutlass.Uint32)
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
                c_producer_group = pipeline.CooperativeGroup(pipeline.Agent.Thread, 128)
                c_pipeline = pipeline.PipelineTmaStore.create(
                    num_stages=c_stage_per_group, producer_group=c_producer_group
                )
                c_store_count = cutlass.Int32(0)

                acc_cs0 = pipeline.make_pipeline_state(
                    pipeline.PipelineUserType.Consumer, self.num_acc_stage
                )
                acc_cs1 = pipeline.make_pipeline_state(
                    pipeline.PipelineUserType.Consumer, self.num_acc_stage
                )
                acc_cs2 = pipeline.make_pipeline_state(
                    pipeline.PipelineUserType.Consumer, self.num_acc_stage
                )

                gate_row_stride_bytes = cutlass.Int64(mGate.stride[0]) * cutlass.Int64(2)

                tile_idx = bidz
                x_cta = bidx
                valid = cutlass.Boolean(True)
                while valid:
                    not_tail_epi = cutlass.Boolean(True)
                    if cutlass.const_expr(self.mixed_tail_nsub > 0):
                        m_cl, b0_e, b1_e, b2_e, not_tail_epi = self._tile_m_b3(
                            tile_idx, tile_offset, num_m_clusters
                        )
                        b_tiles_epi = (b0_e, b1_e, b2_e)
                    else:
                        m_cl, n_t = self._tile_mn(tile_idx + tile_offset, num_m_clusters)
                    cta_m = m_cl * self.slot_m + x_cta
                    cta_active = (cta_m * 128) < seq_len

                    row = cta_m * 128 + epi_tidx
                    row_ld = cutlass.min(row, seq_len - 1)
                    # pyrefly: ignore[missing-attribute]
                    res_row_p = cutlass.Int64(mRes.iterator.toint()) + cutlass.Int64(
                        row_ld
                    ) * cutlass.Int64(ROW_BYTES)
                    gate_row_p = cutlass.Int64(0)
                    if cta_active:
                        k64 = cutlass.Int64(mIdx[row_ld])
                        gate_row_p = (
                            # pyrefly: ignore[missing-attribute]
                            cutlass.Int64(mGate.iterator.toint()) + k64 * gate_row_stride_bytes
                        )

                    for j in cutlass.range_constexpr(self.nsub):
                        j_active = cta_active
                        if cutlass.const_expr(self.mixed_tail_nsub > 0):
                            n_tile_idx = b_tiles_epi[j]
                            if cutlass.const_expr(j >= self.mixed_tail_nsub):
                                j_active = cta_active & not_tail_epi
                        else:
                            n_tile_idx = n_t * self.nsub + j

                        if cutlass.const_expr(self.prefetch_res):
                            col0_bytes = cutlass.Int64(
                                (n_tile_idx * self.tile_n + epi_group * self.epi_n) * 2
                            )
                            res_p0 = res_row_p + col0_bytes
                            r0_pre = _ld_stream_v8_eager(res_p0)
                            r1_pre = _ld_stream_v8_eager(res_p0 + cutlass.Int64(32))

                        if cutlass.const_expr(j == 0):
                            acc_pipes[0].consumer_wait(acc_cs0)
                        elif cutlass.const_expr(j == 1):
                            acc_pipes[1].consumer_wait(acc_cs1)
                        else:
                            acc_pipes[2].consumer_wait(acc_cs2)

                        tTR_tAcc = tTR_tAcc_base[(None, None, None, None, None, j)]
                        tTR_tAcc = cute.group_modes(tTR_tAcc, 3, cute.rank(tTR_tAcc))
                        bSG_gC = bSG_gC_partitioned[(None, None, None, cta_m, n_tile_idx, 0)]
                        bSG_gC = cute.group_modes(bSG_gC, 1, cute.rank(bSG_gC))

                        if j_active:
                            cute.copy(
                                tiled_copy_t2r,
                                tTR_tAcc[(None, None, None, epi_group)],
                                tTR_rAcc,
                            )
                            cute.arch.fence_view_async_tmem_load()

                        if cutlass.const_expr(j == 0):
                            with cute.arch.elect_one():
                                acc_pipes[0].consumer_release(acc_cs0)
                            acc_cs0.advance()
                        elif cutlass.const_expr(j == 1):
                            with cute.arch.elect_one():
                                acc_pipes[1].consumer_release(acc_cs1)
                            acc_cs1.advance()
                        else:
                            with cute.arch.elect_one():
                                acc_pipes[2].consumer_release(acc_cs2)
                            acc_cs2.advance()

                        if j_active:
                            col_bytes = cutlass.Int64(
                                (n_tile_idx * self.tile_n + epi_group * self.epi_n) * 2
                            )
                            if cutlass.const_expr(self.prefetch_res):
                                r0 = r0_pre
                                r1 = r1_pre
                            else:
                                res_p = res_row_p + col_bytes
                                r0 = _ld_stream_v8(res_p)
                                r1 = _ld_stream_v8(res_p + cutlass.Int64(32))
                            gate_p = gate_row_p + col_bytes
                            g0 = _ld_keep_v8(gate_p)
                            g1 = _ld_keep_v8(gate_p + cutlass.Int64(32))
                            if cutlass.const_expr(self.packed_epi_store):
                                for word in cutlass.range_constexpr(8):
                                    a_b2 = _pack_bf16x2(tTR_rAcc[2 * word], tTR_rAcc[2 * word + 1])
                                    x1_b2 = _fma_bf16x2(g0[word], a_b2, r0[word])
                                    tTR_rCu[word] = x1_b2
                                for word in cutlass.range_constexpr(8):
                                    idx0 = 16 + 2 * word
                                    a_b2 = _pack_bf16x2(tTR_rAcc[idx0], tTR_rAcc[idx0 + 1])
                                    x1_b2 = _fma_bf16x2(g1[word], a_b2, r1[word])
                                    tTR_rCu[8 + word] = x1_b2
                            else:
                                for word in cutlass.range_constexpr(8):
                                    a_b2 = _pack_bf16x2(tTR_rAcc[2 * word], tTR_rAcc[2 * word + 1])
                                    x1_b2 = _fma_bf16x2(g0[word], a_b2, r0[word])
                                    lo_f, hi_f = _unpack_bf16x2(x1_b2)
                                    tTR_rAcc[2 * word] = lo_f
                                    tTR_rAcc[2 * word + 1] = hi_f
                                for word in cutlass.range_constexpr(8):
                                    idx0 = 16 + 2 * word
                                    a_b2 = _pack_bf16x2(tTR_rAcc[idx0], tTR_rAcc[idx0 + 1])
                                    x1_b2 = _fma_bf16x2(g1[word], a_b2, r1[word])
                                    lo_f, hi_f = _unpack_bf16x2(x1_b2)
                                    tTR_rAcc[idx0] = lo_f
                                    tTR_rAcc[idx0 + 1] = hi_f
                                tTR_rC.store(tTR_rAcc.load().to(self.c_dtype))

                            c_buffer = c_buf_base
                            if cutlass.const_expr(c_stage_per_group > 1):
                                c_buffer = c_buf_base + (c_store_count % c_stage_per_group)
                            cute.copy(
                                tiled_copy_r2s,
                                tRS_rC,
                                tRS_sC[(None, None, None, c_buffer)],
                            )
                            cute.arch.fence_proxy("async.shared", space="cta")
                            epilog_sync_barrier.arrive_and_wait()

                            if is_store_warp:
                                cute.copy(
                                    tma_atom_c,
                                    bSG_sC[(None, c_buffer)],
                                    bSG_gC[(None, epi_group)],
                                    cache_policy=cutlass.Int64(L2_HINTS["first"]),
                                )
                                c_pipeline.producer_commit()
                                c_pipeline.producer_acquire()
                            epilog_sync_barrier.arrive_and_wait()

                            if cutlass.const_expr(c_stage_per_group > 1):
                                c_store_count = c_store_count + cutlass.Int32(1)

                    x_cta, tile_idx, valid, clc_state = self._clc_next(
                        clc_pipeline, clc_state, clc_response_ptr, cta_rank_in_cluster
                    )

                c_pipeline.producer_tail()
                epilog_all_barrier = pipeline.NamedBarrier(
                    barrier_id=6, num_threads=32 * len(self.epilogue_warp_id)
                )
                epilog_all_barrier.arrive_and_wait()
                tmem.relinquish_alloc_permit()
                tmem.free(tmem_ptr)

    GemmGatedRes.kernel_gated_res.set_name_prefix(
        GemmGatedRes.__name__,
        remove_cutlass_symbol=True,
        keep_mangled_name=False,
    )


_compiled: dict[tuple[int, int], Any] = {}
_compiled_slice: dict[tuple[int, int], Any] = {}
_sm_count_cache: dict[int, int] = {}
_down_proj_precompiled_devices: set[int] = set()


def gemm_gated_res_cute_available(device: torch.device | None = None) -> bool:
    """Return True when the SM100+ CuTe-DSL GEMM + Gated-Residual kernel is runnable."""
    if not _CUTE_DSL_AVAILABLE or not torch.cuda.is_available():
        return False
    if device is not None:
        if device.type != "cuda":
            return False
        major, _ = torch.cuda.get_device_capability(device)
        return major >= 10
    return get_sm_version() >= 100


def gemm_gated_res_cute_shape_ok(weight_shape: tuple[int, ...], in_features: int) -> bool:
    """Return True when weight/input match supported H3 DiT N=5376 projection shapes."""
    return (
        len(weight_shape) == 2
        and int(weight_shape[0]) == N_DIM
        and int(weight_shape[1]) == int(in_features)
        and int(in_features) in SUPPORTED_K_DIMS
    )


def _ensure_aligned_16(tensor: torch.Tensor) -> torch.Tensor:
    if not tensor.is_contiguous():
        tensor = tensor.contiguous()
    if (tensor.data_ptr() & 15) != 0:
        tensor = tensor.clone()
    return tensor


def _ensure_aligned_32(tensor: torch.Tensor) -> torch.Tensor:
    if not tensor.is_contiguous():
        tensor = tensor.contiguous()
    if (tensor.data_ptr() & 31) != 0:
        tensor = tensor.clone()
    return tensor


def _ensure_gate_aligned_32(tensor: torch.Tensor) -> torch.Tensor:
    """Keep 32-byte row-aligned strided 2D gate views zero-copy; materialize otherwise."""
    if (
        tensor.ndim == 2
        and tensor.stride(-1) == 1
        and (tensor.data_ptr() & 31) == 0
        and (tensor.shape[0] <= 1 or (tensor.stride(0) * tensor.element_size()) % 32 == 0)
    ):
        return tensor
    tensor = tensor.contiguous()
    if (tensor.data_ptr() & 31) != 0:
        tensor = tensor.clone()
    return tensor


def _ensure_idx_i32(idx: torch.Tensor) -> torch.Tensor:
    if idx.dtype != torch.int32:
        idx = idx.to(torch.int32)
    if not idx.is_contiguous():
        idx = idx.contiguous()
    return idx


def _get_sm_count(device: torch.device) -> int:
    device_idx = device.index if device.index is not None else torch.cuda.current_device()
    sm_count = _sm_count_cache.get(device_idx)
    if sm_count is None:
        sm_count = int(torch.cuda.get_device_properties(device_idx).multi_processor_count)
        _sm_count_cache[device_idx] = sm_count
    return sm_count


def _select_down_proj_sparse_tail_plan(seq_len: int, sm_count: int) -> tuple[int, int] | None:
    """Return ``(prefix_slots, single_grid_z)`` for ``v11_1l_m2_h`` when the final wave is sparse
    and provably bijective under ``group_n=5, nsub=3 -> tail_nsub=2``, else ``None``.
    """
    num_m_clusters = (int(seq_len) + 511) // 512
    num_n_slots = N_DIM // (128 * 3)
    group_n = 5
    gn_last = num_n_slots % group_n or group_n
    slots_per_wave = int(sm_count) // 4
    total_orig_slots = num_m_clusters * num_n_slots
    if slots_per_wave < 3:
        return None
    rem = total_orig_slots % slots_per_wave
    prefix_slots = total_orig_slots - rem
    grp_last_start = num_m_clusters * (num_n_slots - gn_last)
    if (
        gn_last % 2 == 0
        and rem > 0
        and rem % 2 == 0
        and rem <= slots_per_wave // 3
        and (rem * 3) // 2 <= slots_per_wave
        and prefix_slots >= grp_last_start
        and (prefix_slots - grp_last_start) % 2 == 0
    ):
        tail_new_slots = (rem * 3) // 2
        return int(prefix_slots), int(prefix_slots + tail_new_slots)
    return None


def resolve_down_proj_dispatch(seq_len: int, sm_count: int) -> dict[str, Any]:
    """Describe the active G04 dispatch plan for ``down_proj`` at ``(seq_len, sm_count)``."""
    plan = _select_down_proj_sparse_tail_plan(seq_len, sm_count)
    if plan is not None:
        prefix_slots, single_grid_z = plan
        return {
            "variant": DEFAULT_DOWN_PROJ_SPARSE_TAIL_VARIANT,
            "path": "slice_mixed_tail",
            "prefix_slots": prefix_slots,
            "single_grid_z": single_grid_z,
        }
    return {
        "variant": DEFAULT_DOWN_PROJ_VARIANT,
        "path": "standard",
        "prefix_slots": None,
        "single_grid_z": None,
    }


def _get_compiled(device: torch.device, k_dim: int):
    device_idx = device.index if device.index is not None else torch.cuda.current_device()
    key = (device_idx, int(k_dim))
    fn = _compiled.get(key)
    if fn is not None:
        return fn

    with torch.cuda.device(device):
        gemm = GemmGatedRes(
            k_dim=k_dim,
            n_dim=N_DIM,
            prefetch_res=True,
            packed_epi_store=True,
            mixed_tail_nsub=0,
        )
        hw = utils.HardwareInfo()
        max_active_clusters = hw.get_max_active_clusters(
            gemm.cluster_shape_mn[0] * gemm.cluster_shape_mn[1]
        )
        s_sym = cute.sym_int()
        mg_sym = cute.sym_int()
        g_stride_sym = cute.sym_int()
        bf = cutlass.BFloat16
        x_fake = cute.runtime.make_fake_tensor(
            bf, (s_sym, k_dim), stride=(k_dim, 1), assumed_align=16
        )
        w_fake = cute.runtime.make_fake_tensor(
            bf, (N_DIM, k_dim), stride=(k_dim, 1), assumed_align=16
        )
        res_fake = cute.runtime.make_fake_tensor(
            bf, (s_sym, N_DIM), stride=(N_DIM, 1), assumed_align=16
        )
        gate_fake = cute.runtime.make_fake_tensor(
            bf, (mg_sym, N_DIM), stride=(g_stride_sym, 1), assumed_align=16
        )
        idx_fake = cute.runtime.make_fake_tensor(
            cutlass.Int32, (s_sym,), stride=(1,), assumed_align=4
        )
        o_fake = cute.runtime.make_fake_tensor(
            bf, (s_sym, N_DIM), stride=(N_DIM, 1), assumed_align=16
        )
        fake_stream = cute.runtime.make_fake_stream(use_tvm_ffi_env_stream=True)

        fn = cute.compile(
            gemm.launch_gated_res,
            x_fake,
            w_fake,
            res_fake,
            gate_fake,
            idx_fake,
            o_fake,
            max_active_clusters,
            fake_stream,
            options="--enable-tvm-ffi",
        )
        _compiled[key] = fn
    return fn


def _get_compiled_slice(device: torch.device, k_dim: int):
    device_idx = device.index if device.index is not None else torch.cuda.current_device()
    key = (device_idx, int(k_dim))
    fn = _compiled_slice.get(key)
    if fn is not None:
        return fn

    with torch.cuda.device(device):
        gemm = GemmGatedRes(
            k_dim=k_dim,
            n_dim=N_DIM,
            prefetch_res=False,
            packed_epi_store=False,
            mixed_tail_nsub=2,
        )
        hw = utils.HardwareInfo()
        max_active_clusters = hw.get_max_active_clusters(
            gemm.cluster_shape_mn[0] * gemm.cluster_shape_mn[1]
        )
        s_sym = cute.sym_int()
        mg_sym = cute.sym_int()
        g_stride_sym = cute.sym_int()
        bf = cutlass.BFloat16
        x_fake = cute.runtime.make_fake_tensor(
            bf, (s_sym, k_dim), stride=(k_dim, 1), assumed_align=16
        )
        w_fake = cute.runtime.make_fake_tensor(
            bf, (N_DIM, k_dim), stride=(k_dim, 1), assumed_align=16
        )
        res_fake = cute.runtime.make_fake_tensor(
            bf, (s_sym, N_DIM), stride=(N_DIM, 1), assumed_align=16
        )
        gate_fake = cute.runtime.make_fake_tensor(
            bf, (mg_sym, N_DIM), stride=(g_stride_sym, 1), assumed_align=16
        )
        idx_fake = cute.runtime.make_fake_tensor(
            cutlass.Int32, (s_sym,), stride=(1,), assumed_align=4
        )
        o_fake = cute.runtime.make_fake_tensor(
            bf, (s_sym, N_DIM), stride=(N_DIM, 1), assumed_align=16
        )
        fake_stream = cute.runtime.make_fake_stream(use_tvm_ffi_env_stream=True)

        fn = cute.compile(
            gemm.launch_gated_res_slice,
            x_fake,
            w_fake,
            res_fake,
            gate_fake,
            idx_fake,
            o_fake,
            cutlass.Int32(0),
            cutlass.Int32(1),
            max_active_clusters,
            fake_stream,
            options="--enable-tvm-ffi",
        )
        _compiled_slice[key] = fn
    return fn


def ensure_down_proj_precompiled(device: torch.device | None = None) -> None:
    """Precompile both active G04 SM100 ``down_proj`` CuTe-DSL kernels on ``device``."""
    if not gemm_gated_res_cute_available(device):
        return
    target_device = (
        device if device is not None else torch.device("cuda", torch.cuda.current_device())
    )
    device_idx = (
        target_device.index if target_device.index is not None else torch.cuda.current_device()
    )
    if device_idx in _down_proj_precompiled_devices:
        return
    _get_compiled(target_device, DOWN_PROJ_K_DIM)
    _get_compiled_slice(target_device, DOWN_PROJ_K_DIM)
    _down_proj_precompiled_devices.add(device_idx)


_ensure_down_proj_precompiled = ensure_down_proj_precompiled


@torch.no_grad()
def run_gated_res(
    x: torch.Tensor,
    weight: torch.Tensor,
    residual: torch.Tensor,
    gate: torch.Tensor,
    idx: torch.Tensor,
    out: torch.Tensor,
) -> None:
    """Execute fused SM100 CuTe-DSL BF16 GEMM + gated-residual into preallocated ``out``."""
    k_dim = int(x.shape[1])
    if k_dim == TO_OUT_K_DIM and (out.data_ptr() & 31) == 0:
        try:
            from .gemm_gated_res_w5 import gemm_gated_res_w5_available, h3_gemm_gated_res_w5

            if gemm_gated_res_w5_available(x.device):
                h3_gemm_gated_res_w5(x, weight, residual, gate, idx, out=out)
                return
        except Exception as exc:
            logger.warning(
                f"gemm_gated_res_w5 failed for to_out; falling back to GemmGatedRes: {exc}"
            )
    with torch.cuda.device(x.device):
        if k_dim == DOWN_PROJ_K_DIM:
            ensure_down_proj_precompiled(x.device)
            plan = _select_down_proj_sparse_tail_plan(int(x.shape[0]), _get_sm_count(x.device))
            if plan is not None:
                prefix_slots, single_grid_z = plan
                fn = _get_compiled_slice(x.device, DOWN_PROJ_K_DIM)
                fn(x, weight, residual, gate, idx, out, prefix_slots, single_grid_z)
                return
            fn = _get_compiled(x.device, DOWN_PROJ_K_DIM)
            fn(x, weight, residual, gate, idx, out)
            return
        fn = _get_compiled(x.device, k_dim)
        fn(x, weight, residual, gate, idx, out)


def _fallback_bf16_gemm(x: torch.Tensor, weight: torch.Tensor) -> torch.Tensor:
    if (
        bf16_gemm_quack_available()
        and x.is_cuda
        and weight.device == x.device
        and x.dtype == torch.bfloat16
        and weight.dtype == torch.bfloat16
        and bf16_gemm_quack_shape_ok(x.shape[1], weight.shape[0])
    ):
        try:
            return torch.ops.trtllm.visual_gen_v2_bf16_gemm_quack(x, weight)
        except Exception as exc:
            logger.warning(f"QuACK BF16 GEMM fallback failed. Using F.linear: {exc}")
    return F.linear(x, weight)


def _fallback_gated_res(
    x: torch.Tensor,
    weight: torch.Tensor,
    residual: torch.Tensor,
    gate: torch.Tensor,
    idx: torch.Tensor,
) -> torch.Tensor:
    proj = _fallback_bf16_gemm(x, weight)
    g_sel = gate.index_select(0, idx.to(torch.long))
    return (residual + g_sel * proj).to(residual.dtype)


def _exec_gated_res_2d(
    x: torch.Tensor,
    weight: torch.Tensor,
    residual: torch.Tensor,
    gate: torch.Tensor,
    idx: torch.Tensor,
) -> torch.Tensor:
    if (
        x.ndim != 2
        or weight.ndim != 2
        or residual.ndim != 2
        or gate.ndim != 2
        or idx.ndim != 1
        or weight.shape[1] != x.shape[1]
        or residual.shape != (x.shape[0], weight.shape[0])
        or gate.shape[1] != weight.shape[0]
        or idx.shape[0] != x.shape[0]
    ):
        raise ValueError(
            "Invalid shapes for gemm_gated_res_cute: "
            f"x={tuple(x.shape)} w={tuple(weight.shape)} res={tuple(residual.shape)} "
            f"gate={tuple(gate.shape)} idx={tuple(idx.shape)}."
        )
    if x.shape[0] == 0:
        return torch.empty((0, weight.shape[0]), dtype=x.dtype, device=x.device)
    if (
        _CUTE_DSL_AVAILABLE
        and x.is_cuda
        and weight.is_cuda
        and residual.is_cuda
        and gate.is_cuda
        and idx.is_cuda
        and weight.device == x.device
        and residual.device == x.device
        and gate.device == x.device
        and idx.device == x.device
        and x.dtype == torch.bfloat16
        and weight.dtype == torch.bfloat16
        and residual.dtype == torch.bfloat16
        and gate.dtype == torch.bfloat16
        and idx.dtype in (torch.int32, torch.int64)
        and gemm_gated_res_cute_shape_ok(weight.shape, x.shape[1])
        and torch.cuda.get_device_capability(x.device)[0] >= 10
    ):
        if x.shape[1] == TO_OUT_K_DIM:
            try:
                from .gemm_gated_res_w5 import gemm_gated_res_w5_available, h3_gemm_gated_res_w5

                if gemm_gated_res_w5_available(x.device):
                    return h3_gemm_gated_res_w5(x, weight, residual, gate, idx)
            except Exception as exc:
                logger.warning(
                    f"gemm_gated_res_w5 failed for to_out; falling back to GemmGatedRes: {exc}"
                )
        x_c = _ensure_aligned_16(x)
        w_c = _ensure_aligned_16(weight)
        res_c = _ensure_aligned_32(residual)
        gate_c = _ensure_gate_aligned_32(gate)
        idx_c = _ensure_idx_i32(idx)
        out = torch.empty((x_c.shape[0], N_DIM), dtype=x_c.dtype, device=x_c.device)
        run_gated_res(x_c, w_c, res_c, gate_c, idx_c, out)
        return out
    return _fallback_gated_res(x, weight, residual, gate, idx)


@torch.library.custom_op(
    "trtllm::minimax_h3_v2_gemm_gated_res_cute_u1",
    mutates_args=(),
    device_types="cuda",
    tags=(torch.Tag.needs_fixed_stride_order,),
)
def _gemm_gated_res_cute_op(
    x: torch.Tensor,
    weight: torch.Tensor,
    residual: torch.Tensor,
    gate: torch.Tensor,
    idx: torch.Tensor,
) -> torch.Tensor:
    """Opaque custom op for SM100 CuTe-DSL BF16 GEMM + fused gated-residual epilogue."""
    return _exec_gated_res_2d(x, weight, residual, gate, idx)


@_gemm_gated_res_cute_op.register_fake
def _(
    x: torch.Tensor,
    weight: torch.Tensor,
    residual: torch.Tensor,
    gate: torch.Tensor,
    idx: torch.Tensor,
) -> torch.Tensor:
    return x.new_empty((x.shape[0], weight.shape[0]))


def gemm_gated_res_cute(
    x: torch.Tensor,
    weight: torch.Tensor,
    residual: torch.Tensor,
    gate: torch.Tensor,
    idx: torch.Tensor,
) -> torch.Tensor:
    """SM100 CuTe-DSL BF16 GEMM + gated-residual accepting 2D or 3D ``x``/``residual``."""
    res_shape = residual.shape
    x2 = x if x.ndim == 2 else x.reshape(-1, x.shape[-1])
    res2 = residual if residual.ndim == 2 else residual.reshape(-1, res_shape[-1])
    out2 = torch.ops.trtllm.minimax_h3_v2_gemm_gated_res_cute_u1(x2, weight, res2, gate, idx)
    return out2 if residual.ndim == 2 else out2.view(res_shape)


__all__ = [
    "DEFAULT_DOWN_PROJ_SPARSE_TAIL_VARIANT",
    "DEFAULT_DOWN_PROJ_VARIANT",
    "DOWN_PROJ_K_DIM",
    "H3_DOWN_PROJ_K",
    "H3_HIDDEN_DIM",
    "H3_TO_OUT_K",
    "N_DIM",
    "SUPPORTED_K_DIMS",
    "TO_OUT_K_DIM",
    "_ensure_down_proj_precompiled",
    "ensure_down_proj_precompiled",
    "gemm_gated_res_cute",
    "gemm_gated_res_cute_available",
    "gemm_gated_res_cute_shape_ok",
    "resolve_down_proj_dispatch",
    "run_gated_res",
]
