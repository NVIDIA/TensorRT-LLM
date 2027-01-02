# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

# Target-local kernel: specialized for single-GPU (Ulysses=1) SM100 BF16 CTA layout and fusions.

"""Blackwell SM100 CuTe-DSL Fused Video VAE Projection + Scaled Residual + Row-SumSq
& Zero-Reduction 1-Pass CuTe-DSL rstd RMSNorm.

Uses the certified 2x2 cluster, tile_n=256, 3-stage CLC, PTX streaming residual, and L2 weight
pinning schedule (``w6_c2x2_n256_clc3_st_bl``).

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

VAE_PROJ_N_DIM = 2048
VAE_OUT_DIM = VAE_PROJ_N_DIM
VAE_TO_OUT_K_DIM = 2048
VAE_DOWN_PROJ_K_DIM = 8192
VAE_PROJ_SUPPORTED_K_DIMS = (VAE_TO_OUT_K_DIM, VAE_DOWN_PROJ_K_DIM)
VAE_SUPPORTED_K_DIMS = VAE_PROJ_SUPPORTED_K_DIMS
VAE_TO_OUT_CUTE_MIN_M = 25000
VAE_DOWN_PROJ_CUTE_MIN_M = 25000

# L2 eviction-priority cache hints for SM100 TMA loads/stores (createpolicy encodings).
L2_HINTS = {
    "normal": 0x1000000000000000,
    "first": 0x12F0000000000000,
    "last": 0x14F0000000000000,
}

# Bank-conflict-free stride for SMEM staging of 64 FP16 columns (72 * 2B = 144B, 16B aligned).
_SPROJ_ROW_STRIDE = 72

# rstd RMSNorm geometry for D = 2048 FP32 -> FP16.
RSTD_THREADS = 256  # 8 warps * 32 lanes; 256 * 8 = 2048 exact
RSTD_ROWS = 16  # 16 consecutive rows per CTA (2x MLP paired streaming)
RSTD_ROW_BYTES_F32 = VAE_OUT_DIM * 4  # 8,192 B
RSTD_ROW_BYTES_F16 = VAE_OUT_DIM * 2  # 4,096 B

# Certified SM100 schedule (w6_c2x2_n256_clc3_st_bl).
_ACTIVE_CONFIG = MappingProxyType(
    {
        "cluster_shape_mn": (2, 2),
        "tile_n": 256,
        "group_n": 0,
        "group_m": 1,
        "epi_batch": 8,
        "early_tmem_drain": False,
        "clc_stages": 3,
        "stream_x": True,
        "stream_out": "first",
        "a_hint": "first",
        "b_hint": "last",
        "max_ab_stage": 5,
    }
)
_ACTIVE_N_PARTS = VAE_OUT_DIM // int(_ACTIVE_CONFIG["tile_n"])

_CUTE_DSL_AVAILABLE = False
cute = None
cutlass = None
dsl_user_op = None
if IS_CUTLASS_DSL_AVAILABLE:
    try:
        import cuda.bindings.driver as cuda
        import cutlass
        import cutlass.cute as cute
        import cutlass.pipeline as pipeline
        import cutlass.utils as utils
        import tvm_ffi  # noqa: F401
        from cutlass._mlir.dialects import llvm
        from cutlass.cute.nvgpu import cpasync, tcgen05
        from cutlass.cutlass_dsl import T, dsl_user_op
        from cutlass.pipeline import pipeline_init_arrive, pipeline_init_wait

        _CUTE_DSL_AVAILABLE = True
    except ImportError:
        _CUTE_DSL_AVAILABLE = False


if _CUTE_DSL_AVAILABLE and cute is not None and cutlass is not None and dsl_user_op is not None:
    F16 = cutlass.Float16
    F32 = cutlass.Float32
    I32 = cutlass.Int32
    I64 = cutlass.Int64
    U32 = cutlass.Uint32

    def _asm(ret, args, s, cons, side=False, loc=None, ip=None):
        return llvm.inline_asm(
            ret,
            args,
            s,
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
    def shfl_bfly_f32(v: F32, delta: int, *, loc=None, ip=None) -> F32:
        """Full-warp butterfly shuffle; masks 8,4,2,1 simultaneously reduce lanes 0..15 and 16..31."""
        return F32(
            _asm(
                T.f32(),
                [F32(v).ir_value(loc=loc, ip=ip)],
                f"shfl.sync.bfly.b32 $0, $1, {int(delta)}, 31, 0xffffffff;",
                "=f,f",
                side=True,
                loc=loc,
                ip=ip,
            )
        )

    @dsl_user_op
    def ld_v4_f32_stream(addr: I64, *, loc=None, ip=None):
        """Eager 128-bit streaming FP32 load (L1::no_allocate + L2::evict_first)."""
        res = _asm(
            llvm.StructType.get_literal([T.f32()] * 4),
            [I64(addr).ir_value(loc=loc, ip=ip)],
            "{\n.reg .b64 pol;\ncreatepolicy.fractional.L2::evict_first.b64 pol, 1.0;\n"
            "ld.global.nc.L1::no_allocate.L2::cache_hint.v4.f32 {$0, $1, $2, $3}, [$4], pol;\n}",
            "=f,=f,=f,=f,l",
            side=True,
            loc=loc,
            ip=ip,
        )
        return _ext(res, T.f32(), 4, F32, loc=loc, ip=ip)

    @dsl_user_op
    def ld_v4_f32_keep(addr: I64, *, loc=None, ip=None):
        """128-bit cached FP32 load with L1::evict_last (for constant weights/scales)."""
        res = _asm(
            llvm.StructType.get_literal([T.f32()] * 4),
            [I64(addr).ir_value(loc=loc, ip=ip)],
            "ld.global.nc.L1::evict_last.v4.f32 {$0, $1, $2, $3}, [$4];",
            "=f,=f,=f,=f,l",
            loc=loc,
            ip=ip,
        )
        return _ext(res, T.f32(), 4, F32, loc=loc, ip=ip)

    @dsl_user_op
    def st_v4_f32_ef(addr: I64, v0: F32, v1: F32, v2: F32, v3: F32, *, loc=None, ip=None):
        """128-bit streaming FP32 store (L1::no_allocate + L2::evict_first)."""
        _asm(
            None,
            [
                I64(addr).ir_value(loc=loc, ip=ip),
                F32(v0).ir_value(loc=loc, ip=ip),
                F32(v1).ir_value(loc=loc, ip=ip),
                F32(v2).ir_value(loc=loc, ip=ip),
                F32(v3).ir_value(loc=loc, ip=ip),
            ],
            "{\n.reg .b64 pol;\ncreatepolicy.fractional.L2::evict_first.b64 pol, 1.0;\n"
            "st.global.L1::no_allocate.L2::cache_hint.v4.f32 [$0], {$1, $2, $3, $4}, pol;\n}",
            "l,f,f,f,f",
            side=True,
            loc=loc,
            ip=ip,
        )

    @dsl_user_op
    def st_v4_f32_l1na(addr: I64, v0: F32, v1: F32, v2: F32, v3: F32, *, loc=None, ip=None):
        """128-bit FP32 store bypassing L1 while keeping normal L2 residency."""
        _asm(
            None,
            [
                I64(addr).ir_value(loc=loc, ip=ip),
                F32(v0).ir_value(loc=loc, ip=ip),
                F32(v1).ir_value(loc=loc, ip=ip),
                F32(v2).ir_value(loc=loc, ip=ip),
                F32(v3).ir_value(loc=loc, ip=ip),
            ],
            "st.global.L1::no_allocate.v4.f32 [$0], {$1, $2, $3, $4};",
            "l,f,f,f,f",
            side=True,
            loc=loc,
            ip=ip,
        )

    @dsl_user_op
    def pack_f16x2(lo: F32, hi: F32, *, loc=None, ip=None) -> U32:
        """Convert (lo, hi) FP32 -> packed FP16x2 (lo in bits [15:0], hi in bits [31:16])."""
        return U32(
            _asm(
                T.i32(),
                [F32(lo).ir_value(loc=loc, ip=ip), F32(hi).ir_value(loc=loc, ip=ip)],
                "cvt.rn.f16x2.f32 $0, $2, $1;",
                "=r,f,f",
                loc=loc,
                ip=ip,
            )
        )

    @dsl_user_op
    def st_v4_u32_ef(addr: I64, u0: U32, u1: U32, u2: U32, u3: U32, *, loc=None, ip=None):
        """128-bit streaming store of 8 packed FP16 elements (L1::no_allocate + L2::evict_first)."""
        _asm(
            None,
            [
                I64(addr).ir_value(loc=loc, ip=ip),
                U32(u0).ir_value(loc=loc, ip=ip),
                U32(u1).ir_value(loc=loc, ip=ip),
                U32(u2).ir_value(loc=loc, ip=ip),
                U32(u3).ir_value(loc=loc, ip=ip),
            ],
            "{\n.reg .b64 pol;\ncreatepolicy.fractional.L2::evict_first.b64 pol, 1.0;\n"
            "st.global.L1::no_allocate.L2::cache_hint.v4.u32 [$0], {$1, $2, $3, $4}, pol;\n}",
            "l,r,r,r,r",
            side=True,
            loc=loc,
            ip=ip,
        )

    @dsl_user_op
    def ld_global_f32_nc(addr: I64, *, loc=None, ip=None) -> F32:
        return F32(
            _asm(
                T.f32(),
                [I64(addr).ir_value(loc=loc, ip=ip)],
                "ld.global.nc.f32 $0, [$1];",
                "=f,l",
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

    class VaeGemmResCuteKernel:
        """SM100 2-CTA persistent FP16 GEMM + bias + scaled residual + deterministic row_sum_sq."""

        def __init__(
            self,
            k_dim: int,
            n_dim: int = VAE_OUT_DIM,
            *,
            has_bias: bool = True,
            x_is_fp32: bool = True,
            emit_sum_sq: bool = True,
            cluster_shape_mn: tuple[int, int] = (2, 2),
            tile_n: int = 128,
            group_n: int = 0,
            group_m: int = 8,
            epi_batch: int = 4,
            early_tmem_drain: bool = True,
            clc_stages: int = 3,
            stream_x: bool = True,
            stream_out: str | None = "first",
            a_hint: str | None = "first",
            b_hint: str | None = "last",
            max_ab_stage: int | None = None,
            arch: str = "sm_100",
        ):
            assert k_dim in VAE_SUPPORTED_K_DIMS
            assert n_dim == VAE_OUT_DIM
            assert tile_n in (128, 256)
            assert epi_batch in (1, 2, 4, 8, 16)
            assert clc_stages >= 1
            self.k_dim = int(k_dim)
            self.n_dim = int(n_dim)
            self.has_bias = bool(has_bias)
            self.x_is_fp32 = bool(x_is_fp32)
            self.emit_sum_sq = bool(emit_sum_sq)
            self.x_dtype = F32 if self.x_is_fp32 else F16
            self.x_align = 16 if self.x_is_fp32 else 8
            self.arch = arch

            self.acc_dtype = F32
            self.use_2cta_instrs = True
            self.cta_group = tcgen05.CtaGroup.TWO
            self.tile_n = int(tile_n)
            self.mma_tiler_mn = (256, self.tile_n)
            self.epi_n = 64
            self.num_epi_halves = self.tile_n // self.epi_n  # 2 or 4
            self.num_n_tiles = self.n_dim // self.tile_n  # 16 or 8
            self.epi_batch = int(epi_batch)
            self.early_tmem_drain = bool(early_tmem_drain)
            self.clc_stages = int(clc_stages)
            self.stream_x = bool(stream_x) and self.x_is_fp32
            self.stream_out = stream_out if self.x_is_fp32 else None

            self.cluster_shape_mn = tuple(cluster_shape_mn)
            assert self.cluster_shape_mn[0] % 2 == 0 and self.cluster_shape_mn[1] >= 1
            assert self.num_n_tiles % self.cluster_shape_mn[1] == 0
            self.slot_m = self.cluster_shape_mn[0]
            self.slot_n = self.cluster_shape_mn[1]
            self.pairs_per_slot_m = self.slot_m // 2
            self.num_n_slots = self.num_n_tiles // self.slot_n

            self.group_n = int(group_n)
            self.group_m = int(group_m)
            if self.group_m == 0:
                if self.group_n <= 0 or self.num_n_slots % self.group_n != 0:
                    self.group_n = self.num_n_slots
            self.a_hint = a_hint
            self.b_hint = b_hint
            self.max_ab_stage = max_ab_stage

            self.epilogue_warp_id = (0, 1, 2, 3)
            self.mma_warp_id = 4
            self.tma_warp_id = 5
            self.sched_warp_id = 6
            self.threads_per_cta = 32 * 7  # 224 threads
            self.tmem_alloc_sync_bar_id = 1
            self.smem_capacity = utils.get_smem_capacity_in_bytes(arch)

        def _setup_attributes(self):
            tiled_mma = utils.sm100.make_trivial_tiled_mma(
                self.a_dtype,
                self.a_major_mode,
                self.b_major_mode,
                self.acc_dtype,
                self.cta_group,
                self.mma_tiler_mn,
            )
            mma_inst_shape_k = cute.size(tiled_mma.shape_mnk, mode=[2])
            mma_inst_tile_k = 4
            self.mma_tiler = (
                self.mma_tiler_mn[0],
                self.mma_tiler_mn[1],
                mma_inst_shape_k * mma_inst_tile_k,
            )
            self.cta_tile_shape_mnk = (
                self.mma_tiler[0] // cute.size(tiled_mma.thr_id.shape),
                self.mma_tiler[1],
                self.mma_tiler[2],
            )
            self.cluster_layout_vmnk = cute.tiled_divide(
                cute.make_layout((*self.cluster_shape_mn, 1)),
                (tiled_mma.thr_id.shape,),
            )
            self.num_acc_stage = 4 if self.tile_n == 128 else 2

            sproj_bytes = 4 * 32 * _SPROJ_ROW_STRIDE * 2
            sumsq_bytes = 4 * 32 * 4 if self.emit_sum_sq else 0
            reserved_bytes = sproj_bytes + sumsq_bytes + 4096
            a_stage_bytes = self.cta_tile_shape_mnk[0] * self.mma_tiler[2] * 2
            b_stage_bytes = (
                (self.cta_tile_shape_mnk[1] // cute.size(tiled_mma.thr_id.shape))
                * self.mma_tiler[2]
                * 2
            )
            ab_stage_bytes = a_stage_bytes + b_stage_bytes
            auto_ab = max(2, (self.smem_capacity - reserved_bytes) // ab_stage_bytes)
            if self.max_ab_stage is not None:
                auto_ab = min(auto_ab, int(self.max_ab_stage))
            self.num_ab_stage = auto_ab

            self.a_smem_layout_staged = utils.sm100.make_smem_layout_a(
                tiled_mma, self.mma_tiler, self.a_dtype, self.num_ab_stage
            )
            self.b_smem_layout_staged = utils.sm100.make_smem_layout_b(
                tiled_mma, self.mma_tiler, self.b_dtype, self.num_ab_stage
            )
            self.tiled_mma = tiled_mma

            acc_shape = tiled_mma.partition_shape_C(self.mma_tiler[:2])
            tCtAcc_fake = tiled_mma.make_fragment_C(cute.append(acc_shape, self.num_acc_stage))
            self.num_tmem_alloc_cols = utils.get_num_tmem_alloc_cols(tCtAcc_fake, arch=self.arch)

        @cute.jit
        def _clc_next(self, clc_pipeline, clc_state, clc_response_ptr, rank_x, rank_y):
            clc_pipeline.consumer_wait(clc_state)
            resp_ptr = clc_response_ptr
            if cutlass.const_expr(self.clc_stages > 1):
                resp_ptr = (clc_response_ptr + clc_state.index * 4).align(16)
            rx, ry, rz, vld = cute.arch.clc_response(resp_ptr)
            cute.arch.fence_proxy("async.shared", space="cta")
            clc_pipeline.consumer_release(clc_state)
            clc_state.advance()
            return rx + rank_x, ry + rank_y, rz, vld != 0, clc_state

        def _tile_mn(self, tile_idx, num_m_slots):
            num_n_slots = self.num_n_slots
            if cutlass.const_expr(self.group_m > 0):
                grp = tile_idx // (self.group_m * num_n_slots)
                rem = tile_idx - grp * (self.group_m * num_n_slots)
                m0 = grp * self.group_m
                gsz = cutlass.min(self.group_m, num_m_slots - m0)
                n_s = rem // gsz
                m_s = m0 + (rem - n_s * gsz)
                return m_s, n_s
            else:
                grp = tile_idx // (num_m_slots * self.group_n)
                rem = tile_idx - grp * (num_m_slots * self.group_n)
                m_s = rem // self.group_n
                n_s = grp * self.group_n + (rem - m_s * self.group_n)
                return m_s, n_s

        @cute.jit
        def __call__(
            self,
            mInp: cute.Tensor,  # (S, K) FP16
            mW: cute.Tensor,  # (N=2048, K) FP16
            mBias: cute.Tensor,  # (N=2048,) FP16
            mScale: cute.Tensor,  # (N=2048,) FP32
            mX: cute.Tensor,  # (S, N=2048) FP32/FP16
            mX1Out: cute.Tensor,  # (S, N=2048) FP32/FP16
            mPartialSS: cute.Tensor,  # (P, S) FP32 contiguous along S (unused if emit_sum_sq=False)
            stream: cuda.CUstream,
        ):
            S = mInp.shape[0]
            K = self.k_dim
            N = self.n_dim

            a = cute.make_tensor(mInp.iterator, cute.make_layout((S, K, 1), stride=(K, 1, 0)))
            b = cute.make_tensor(mW.iterator, cute.make_layout((N, K, 1), stride=(K, 1, 0)))

            self.a_dtype = a.element_type
            self.b_dtype = b.element_type
            self.a_major_mode = tcgen05.OperandMajorMode.K
            self.b_major_mode = tcgen05.OperandMajorMode.K

            self._setup_attributes()
            tiled_mma = self.tiled_mma
            atom_thr_size = cute.size(tiled_mma.thr_id.shape)

            a_smem_layout = cute.slice_(self.a_smem_layout_staged, (None, None, None, 0))
            b_smem_layout = cute.slice_(self.b_smem_layout_staged, (None, None, None, 0))

            a_op = utils.sm100.cluster_shape_to_tma_atom_A(self.cluster_shape_mn, tiled_mma.thr_id)
            tma_atom_a, tma_tensor_a = cute.nvgpu.make_tiled_tma_atom_A(
                a_op,
                a,
                a_smem_layout,
                self.mma_tiler,
                tiled_mma,
                self.cluster_layout_vmnk.shape,
            )
            b_op = utils.sm100.cluster_shape_to_tma_atom_B(self.cluster_shape_mn, tiled_mma.thr_id)
            tma_atom_b, tma_tensor_b = cute.nvgpu.make_tiled_tma_atom_B(
                b_op,
                b,
                b_smem_layout,
                self.mma_tiler,
                tiled_mma,
                self.cluster_layout_vmnk.shape,
            )

            a_copy_size = cute.size_in_bytes(self.a_dtype, a_smem_layout)
            b_copy_size = cute.size_in_bytes(self.b_dtype, b_smem_layout)
            self.num_tma_load_bytes = (a_copy_size + b_copy_size) * atom_thr_size

            slot_tile_m = self.cta_tile_shape_mnk[0] * self.slot_m
            num_m_slots = (S + (slot_tile_m - 1)) // slot_tile_m
            num_slot_tiles = num_m_slots * self.num_n_slots
            grid = (self.slot_m, self.slot_n, num_slot_tiles)

            self.vae_gemm_res_cute_kernel(
                tiled_mma,
                tma_atom_a,
                tma_tensor_a,
                tma_atom_b,
                tma_tensor_b,
                mBias,
                mScale,
                mX,
                mX1Out,
                mPartialSS,
                self.cluster_layout_vmnk,
                self.a_smem_layout_staged,
                self.b_smem_layout_staged,
                S,
                num_m_slots,
            ).launch(
                grid=grid,
                block=[self.threads_per_cta, 1, 1],
                cluster=(*self.cluster_shape_mn, 1),
                stream=stream,
            )

        @cute.kernel
        def vae_gemm_res_cute_kernel(
            self,
            tiled_mma: cute.TiledMma,
            tma_atom_a: cute.CopyAtom,
            mA_mkl: cute.Tensor,
            tma_atom_b: cute.CopyAtom,
            mB_nkl: cute.Tensor,
            mBias: cute.Tensor,
            mScale: cute.Tensor,
            mX: cute.Tensor,
            mX1Out: cute.Tensor,
            mPartialSS: cute.Tensor,
            cluster_layout_vmnk: cute.Layout,
            a_smem_layout_staged: cute.ComposedLayout,
            b_smem_layout_staged: cute.ComposedLayout,
            seq_len: cutlass.Int32,
            num_m_slots: cutlass.Int32,
        ):
            warp_idx = cute.arch.make_warp_uniform(cute.arch.warp_idx())
            if warp_idx == self.tma_warp_id:
                cpasync.prefetch_descriptor(tma_atom_a)
                cpasync.prefetch_descriptor(tma_atom_b)

            bidx, bidy, bidz = cute.arch.block_idx()
            cta_rank_in_cluster = cute.arch.make_warp_uniform(cute.arch.block_idx_in_cluster())
            block_in_cluster_coord_vmnk = cluster_layout_vmnk.get_flat_coord(cta_rank_in_cluster)
            mma_tile_coord_v = block_in_cluster_coord_vmnk[0]
            is_leader_cta = mma_tile_coord_v == 0
            cta_offset_x = block_in_cluster_coord_vmnk[0] + block_in_cluster_coord_vmnk[1] * 2
            cta_offset_y = block_in_cluster_coord_vmnk[2]

            cluster_shape_mn = self.cluster_shape_mn
            epi_tile = (
                cute.make_layout(self.cta_tile_shape_mnk[0]),
                cute.make_layout(self.epi_n),
            )

            @cute.struct
            class SharedStorage:
                ab_full_mbar_ptr: cute.struct.MemRange[cutlass.Int64, self.num_ab_stage * 2]
                acc_full_mbar_ptr: cute.struct.MemRange[cutlass.Int64, self.num_acc_stage * 2]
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

            num_acc_consumer_threads = len(self.epilogue_warp_id) * 2
            acc_pipe = pipeline.PipelineUmmaAsync.create(
                barrier_storage=storage.acc_full_mbar_ptr.data_ptr(),
                num_stages=self.num_acc_stage,
                producer_group=pipeline.CooperativeGroup(pipeline.Agent.Thread),
                consumer_group=pipeline.CooperativeGroup(
                    pipeline.Agent.Thread, num_acc_consumer_threads
                ),
                cta_layout_vmnk=cluster_layout_vmnk,
                defer_sync=True,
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
                is_two_cta=True,
                two_cta_tmem_dealloc_mbar_ptr=storage.tmem_dealloc_mbar.ptr,
            )

            pipeline_init_arrive(cluster_shape_mn=cluster_shape_mn, is_relaxed=True)

            sA = smem.allocate_tensor(
                element_type=self.a_dtype,
                layout=a_smem_layout_staged.outer,
                byte_alignment=128,
                swizzle=a_smem_layout_staged.inner,
            )
            sB = smem.allocate_tensor(
                element_type=self.b_dtype,
                layout=b_smem_layout_staged.outer,
                byte_alignment=128,
                swizzle=b_smem_layout_staged.inner,
            )
            sProj = smem.allocate_tensor(
                element_type=F16,
                layout=cute.make_layout(
                    (4, 32, _SPROJ_ROW_STRIDE),
                    stride=(32 * _SPROJ_ROW_STRIDE, _SPROJ_ROW_STRIDE, 1),
                ),
                byte_alignment=128,
            )
            if cutlass.const_expr(self.emit_sum_sq):
                sSumSq = smem.allocate_tensor(
                    element_type=F32,
                    layout=cute.make_layout((4, 32), stride=(32, 1)),
                    byte_alignment=16,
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
            tBsB, tBgB = cpasync.tma_partition(
                tma_atom_b,
                block_in_cluster_coord_vmnk[1],
                b_cta_layout,
                cute.group_modes(sB, 0, 3),
                cute.group_modes(tCgB, 0, 3),
            )

            tCrA = tiled_mma.make_fragment_A(sA)
            tCrB = tiled_mma.make_fragment_B(sB)
            acc_shape = tiled_mma.partition_shape_C(self.mma_tiler[:2])
            tCtAcc_fake = tiled_mma.make_fragment_C(cute.append(acc_shape, self.num_acc_stage))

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
                        _, _, _, valid, clc_state = self._clc_next(
                            clc_pipeline, clc_state, clc_response_ptr, 0, 0
                        )
                    clc_pipeline.producer_tail(clc_prod_state)

            #
            # TMA load warp (with L2 weight pinning `b_hint="last"` + `a_hint="first"`)
            #
            if warp_idx == self.tma_warp_id:
                x_cta = bidx
                y_cta = bidy
                tile_idx = bidz
                valid = cutlass.Boolean(True)
                while valid:
                    m_slot, n_slot = self._tile_mn(tile_idx, num_m_slots)
                    m_pair = m_slot * self.pairs_per_slot_m + (x_cta // 2)
                    n_tile = n_slot * self.slot_n + y_cta
                    tAgA_slice = tAgA[(None, m_pair, None, 0)]
                    tBgB_slice = tBgB[(None, n_tile, None, 0)]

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
                        if cutlass.const_expr(self.b_hint is None):
                            cute.copy(
                                tma_atom_b,
                                tBgB_slice[(None, handle.count)],
                                tBsB[(None, handle.index)],
                                tma_bar_ptr=handle.barrier,
                                mcast_mask=b_full_mcast_mask,
                            )
                        else:
                            cute.copy(
                                tma_atom_b,
                                tBgB_slice[(None, handle.count)],
                                tBsB[(None, handle.index)],
                                tma_bar_ptr=handle.barrier,
                                mcast_mask=b_full_mcast_mask,
                                cache_policy=cutlass.Int64(L2_HINTS[self.b_hint]),
                            )
                        peek_ab_empty_status = cutlass.Boolean(1)
                        if handle.count + 1 < k_tile_cnt:
                            peek_ab_empty_status = ab_producer.try_acquire()

                    x_cta, y_cta, tile_idx, valid, clc_state = self._clc_next(
                        clc_pipeline, clc_state, clc_response_ptr, cta_offset_x, cta_offset_y
                    )

                ab_producer.tail()

            #
            # MMA warp
            #
            if warp_idx == self.mma_warp_id:
                tmem_ptr = tmem.retrieve_ptr(self.acc_dtype)
                tCtAcc_base = cute.make_tensor(tmem_ptr, tCtAcc_fake.layout)
                acc_ps = pipeline.make_pipeline_state(
                    pipeline.PipelineUserType.Producer, self.num_acc_stage
                )
                valid = cutlass.Boolean(True)
                while valid:
                    tCtAcc = tCtAcc_base[(None, None, None, acc_ps.index)]
                    ab_consumer.reset()
                    peek_ab_full_status = cutlass.Boolean(1)
                    if is_leader_cta:
                        peek_ab_full_status = ab_consumer.try_wait()
                        acc_pipe.producer_acquire(acc_ps)

                    for k_tile in cutlass.range(0, k_tile_cnt, 1, unroll=1):
                        if is_leader_cta:
                            handle = ab_consumer.wait_and_advance(peek_ab_full_status)
                            tile_crd = (None, None, None, handle.index)
                            tiled_mma.set(tcgen05.Field.ACCUMULATE, k_tile != 0)
                            cute.gemm(tiled_mma, tCtAcc, tCrA[tile_crd], tCrB[tile_crd], tCtAcc)
                            handle.release()
                            peek_ab_full_status = cutlass.Boolean(1)
                            if k_tile + 1 < k_tile_cnt:
                                peek_ab_full_status = ab_consumer.try_wait()

                    if is_leader_cta:
                        acc_pipe.producer_commit(acc_ps)
                    acc_ps.advance()

                    _, _, _, valid, clc_state = self._clc_next(
                        clc_pipeline, clc_state, clc_response_ptr, 0, 0
                    )

                if is_leader_cta:
                    acc_pipe.producer_tail(acc_ps)

            #
            # Epilogue warps (warps 0-3): Early TMEM drain -> sProj -> streaming mX/mX1Out -> partial_ss
            #
            if warp_idx < self.mma_warp_id:
                lane_idx = cute.arch.lane_idx()
                epi_tidx = warp_idx * 32 + lane_idx
                lane_in_row = lane_idx % 16
                row_in_pair = lane_idx // 16
                local_col = lane_in_row * 4
                warp_sproj_base = warp_idx * (32 * _SPROJ_ROW_STRIDE)

                tmem_ptr = tmem.retrieve_ptr(self.acc_dtype)
                tCtAcc_base = cute.make_tensor(tmem_ptr, tCtAcc_fake.layout)
                tAcc = _regroup_mma_modes(tCtAcc_base)
                tAcc_epi = cute.flat_divide(tAcc, epi_tile)

                copy_atom_t2r = cute.make_copy_atom(tcgen05.Ld32x32bOp(tcgen05.Repetition.x64), F32)
                tiled_copy_t2r = tcgen05.make_tmem_copy(
                    copy_atom_t2r, tAcc_epi[(None, None, 0, 0, 0)]
                )
                thr_copy_t2r = tiled_copy_t2r.get_slice(epi_tidx)
                tTR_tAcc_base = thr_copy_t2r.partition_S(tAcc_epi)

                tTR_cEpi = thr_copy_t2r.partition_D(
                    cute.make_identity_tensor((self.cta_tile_shape_mnk[0], self.epi_n))
                )
                frag_shape = tTR_cEpi.shape
                tTR_rAcc = cute.make_rmem_tensor(frag_shape, F32)

                vec4_layout = cute.make_layout((4,), stride=(1,))
                vec64_layout = cute.make_layout((self.epi_n,), stride=(1,))

                if cutlass.const_expr(self.early_tmem_drain):
                    tTR_rProj_all = [
                        cute.make_rmem_tensor(frag_shape, F16) for _ in range(self.num_epi_halves)
                    ]
                    rProj_1d_all = [
                        cute.make_tensor(tTR_rProj_all[h].iterator, vec64_layout)
                        for h in range(self.num_epi_halves)
                    ]
                else:
                    tTR_rProj = cute.make_rmem_tensor(frag_shape, F16)
                    rProj_1d = cute.make_tensor(tTR_rProj.iterator, vec64_layout)

                if cutlass.const_expr(self.has_bias):
                    bias_blocks = cute.make_tensor(
                        mBias.iterator,
                        cute.make_layout(
                            (self.n_dim // self.epi_n, self.epi_n), stride=(self.epi_n, 1)
                        ),
                    )
                    rBias = cute.make_rmem_tensor((self.epi_n,), F16)

                rScale4 = cute.make_rmem_tensor((4,), F32)
                rX_buf = [cute.make_rmem_tensor((4,), self.x_dtype) for _ in range(self.epi_batch)]
                rP_buf = [cute.make_rmem_tensor((4,), F16) for _ in range(self.epi_batch)]
                rOut4 = cute.make_rmem_tensor((4,), self.x_dtype)

                sproj_store_off = warp_sproj_base + lane_idx * _SPROJ_ROW_STRIDE
                sproj_lane_dst = cute.make_tensor(
                    (sProj.iterator + sproj_store_off).align(16), vec64_layout
                )

                mX_base = I64(mX.iterator.toint())  # pyrefly: ignore[missing-attribute]
                mX1_base = I64(mX1Out.iterator.toint())  # pyrefly: ignore[missing-attribute]

                acc_cs = pipeline.make_pipeline_state(
                    pipeline.PipelineUserType.Consumer, self.num_acc_stage
                )

                x_cta = bidx
                y_cta = bidy
                tile_idx = bidz
                valid = cutlass.Boolean(True)
                while valid:
                    m_slot, n_slot = self._tile_mn(tile_idx, num_m_slots)
                    cta_m = m_slot * self.slot_m + x_cta
                    n_tile = n_slot * self.slot_n + y_cta
                    cta_row0 = cta_m * 128
                    warp_row0 = cta_row0 + warp_idx * 32
                    cta_active = cta_row0 < seq_len
                    warp_full = (warp_row0 + 32) <= seq_len

                    acc_pipe.consumer_wait(acc_cs)
                    tTR_tAcc = tTR_tAcc_base[(None, None, None, None, None, acc_cs.index)]
                    tTR_tAcc = cute.group_modes(tTR_tAcc, 3, cute.rank(tTR_tAcc))

                    # Phase A (early_tmem_drain=True): drain ALL halves from TMEM -> FP16 regs
                    # and release TMEM IMMEDIATELY before touching HBM mX/mX1Out.
                    if cutlass.const_expr(self.early_tmem_drain):
                        if cta_active:
                            for half in cutlass.range_constexpr(self.num_epi_halves):
                                cute.copy(
                                    tiled_copy_t2r,
                                    tTR_tAcc[(None, None, None, half)],
                                    tTR_rAcc,
                                )
                                block64 = n_tile * self.num_epi_halves + half
                                if cutlass.const_expr(self.has_bias):
                                    cute.autovec_copy(bias_blocks[block64, None], rBias)
                                    b_v = (
                                        cute.make_tensor(rBias.iterator, tTR_rAcc.layout)
                                        .load()
                                        .to(F32)
                                    )
                                    proj_f16 = (tTR_rAcc.load() + b_v).to(F16)
                                else:
                                    proj_f16 = tTR_rAcc.load().to(F16)
                                tTR_rProj_all[half].store(proj_f16)
                            cute.arch.fence_view_async_tmem_load()
                        # Unconditional cluster-lockstep TMEM release!
                        with cute.arch.elect_one():
                            acc_pipe.consumer_release(acc_cs)
                        acc_cs.advance()

                    # Phase B: stream each 64-col half through sProj -> mX + p * scale -> mX1Out (+ sum_sq)
                    for half in cutlass.range_constexpr(self.num_epi_halves):
                        is_last_half = half == self.num_epi_halves - 1
                        if cutlass.const_expr(not self.early_tmem_drain):
                            if cta_active:
                                cute.copy(
                                    tiled_copy_t2r,
                                    tTR_tAcc[(None, None, None, half)],
                                    tTR_rAcc,
                                )
                                if cutlass.const_expr(is_last_half):
                                    cute.arch.fence_view_async_tmem_load()
                            if cutlass.const_expr(is_last_half):
                                with cute.arch.elect_one():
                                    acc_pipe.consumer_release(acc_cs)
                                acc_cs.advance()

                        if cta_active:
                            block64 = n_tile * self.num_epi_halves + half
                            col0 = block64 * self.epi_n
                            if cutlass.const_expr(self.early_tmem_drain):
                                cute.autovec_copy(rProj_1d_all[half], sproj_lane_dst)
                            else:
                                if cutlass.const_expr(self.has_bias):
                                    cute.autovec_copy(bias_blocks[block64, None], rBias)
                                    b_v = (
                                        cute.make_tensor(rBias.iterator, tTR_rAcc.layout)
                                        .load()
                                        .to(F32)
                                    )
                                    proj_f16 = (tTR_rAcc.load() + b_v).to(F16)
                                else:
                                    proj_f16 = tTR_rAcc.load().to(F16)
                                tTR_rProj.store(proj_f16)
                                cute.autovec_copy(rProj_1d, sproj_lane_dst)
                            cute.arch.sync_warp()

                            global_col = col0 + local_col
                            if cutlass.const_expr(self.stream_x):
                                sc0, sc1, sc2, sc3 = ld_v4_f32_keep(
                                    # pyrefly: ignore[missing-attribute]
                                    I64(mScale.iterator.toint()) + I64(global_col) * 4
                                )
                            else:
                                g_sc4 = cute.make_tensor(
                                    (mScale.iterator + global_col).align(16), vec4_layout
                                )
                                cute.autovec_copy(g_sc4, rScale4)
                                sc_v = rScale4.load()

                            if warp_full:
                                for blk in cutlass.range_constexpr(16 // self.epi_batch):
                                    if cutlass.const_expr(self.stream_x):
                                        # 1) Issue epi_batch independent streaming 128-bit mX loads.
                                        x_loads = []
                                        for k in cutlass.range_constexpr(self.epi_batch):
                                            rp = blk * self.epi_batch + k
                                            local_row = rp * 2 + row_in_pair
                                            g_off = (
                                                I64(warp_row0 + local_row) * self.n_dim + global_col
                                            )
                                            x_loads.append(ld_v4_f32_stream(mX_base + g_off * 4))
                                        # 2) Overlap LDS.64 sProj loads while HBM LDGs are in flight.
                                        for k in cutlass.range_constexpr(self.epi_batch):
                                            rp = blk * self.epi_batch + k
                                            local_row = rp * 2 + row_in_pair
                                            s_p4 = cute.make_tensor(
                                                (
                                                    sProj.iterator
                                                    + (
                                                        warp_sproj_base
                                                        + local_row * _SPROJ_ROW_STRIDE
                                                        + local_col
                                                    )
                                                ).align(8),
                                                vec4_layout,
                                            )
                                            cute.autovec_copy(s_p4, rP_buf[k])
                                        # 3) FMAs + streaming STG.128 + half-warp sum_sq butterfly.
                                        for k in cutlass.range_constexpr(self.epi_batch):
                                            rp = blk * self.epi_batch + k
                                            local_row = rp * 2 + row_in_pair
                                            g_off = (
                                                I64(warp_row0 + local_row) * self.n_dim + global_col
                                            )
                                            x0, x1, x2, x3 = x_loads[k]
                                            p_v = rP_buf[k].load().to(F32)
                                            y0 = x0 + p_v[0] * sc0
                                            y1 = x1 + p_v[1] * sc1
                                            y2 = x2 + p_v[2] * sc2
                                            y3 = x3 + p_v[3] * sc3
                                            if cutlass.const_expr(self.stream_out == "first"):
                                                st_v4_f32_ef(mX1_base + g_off * 4, y0, y1, y2, y3)
                                            else:
                                                st_v4_f32_l1na(mX1_base + g_off * 4, y0, y1, y2, y3)
                                            if cutlass.const_expr(self.emit_sum_sq):
                                                ss = y0 * y0 + y1 * y1 + y2 * y2 + y3 * y3
                                                ss = ss + shfl_bfly_f32(ss, 8)
                                                ss = ss + shfl_bfly_f32(ss, 4)
                                                ss = ss + shfl_bfly_f32(ss, 2)
                                                ss = ss + shfl_bfly_f32(ss, 1)
                                                if lane_in_row == 0:
                                                    if cutlass.const_expr(half == 0):
                                                        sSumSq[warp_idx, local_row] = ss
                                                    else:
                                                        sSumSq[warp_idx, local_row] = (
                                                            sSumSq[warp_idx, local_row] + ss
                                                        )
                                    else:
                                        for k in cutlass.range_constexpr(self.epi_batch):
                                            rp = blk * self.epi_batch + k
                                            local_row = rp * 2 + row_in_pair
                                            g_off = (
                                                I64(warp_row0 + local_row) * self.n_dim + global_col
                                            )
                                            g_x4 = cute.make_tensor(
                                                (mX.iterator + g_off).align(self.x_align),
                                                vec4_layout,
                                            )
                                            cute.autovec_copy(g_x4, rX_buf[k])
                                        for k in cutlass.range_constexpr(self.epi_batch):
                                            rp = blk * self.epi_batch + k
                                            local_row = rp * 2 + row_in_pair
                                            s_p4 = cute.make_tensor(
                                                (
                                                    sProj.iterator
                                                    + (
                                                        warp_sproj_base
                                                        + local_row * _SPROJ_ROW_STRIDE
                                                        + local_col
                                                    )
                                                ).align(8),
                                                vec4_layout,
                                            )
                                            cute.autovec_copy(s_p4, rP_buf[k])
                                        for k in cutlass.range_constexpr(self.epi_batch):
                                            rp = blk * self.epi_batch + k
                                            local_row = rp * 2 + row_in_pair
                                            g_off = (
                                                I64(warp_row0 + local_row) * self.n_dim + global_col
                                            )
                                            x1_v = (
                                                rX_buf[k].load().to(F32)
                                                + rP_buf[k].load().to(F32) * sc_v
                                            )
                                            rOut4.store(x1_v.to(self.x_dtype))
                                            g_x1_4 = cute.make_tensor(
                                                (mX1Out.iterator + g_off).align(self.x_align),
                                                vec4_layout,
                                            )
                                            cute.autovec_copy(rOut4, g_x1_4)
                                            if cutlass.const_expr(self.emit_sum_sq):
                                                ss = (
                                                    x1_v[0] * x1_v[0]
                                                    + x1_v[1] * x1_v[1]
                                                    + x1_v[2] * x1_v[2]
                                                    + x1_v[3] * x1_v[3]
                                                )
                                                ss = ss + shfl_bfly_f32(ss, 8)
                                                ss = ss + shfl_bfly_f32(ss, 4)
                                                ss = ss + shfl_bfly_f32(ss, 2)
                                                ss = ss + shfl_bfly_f32(ss, 1)
                                                if lane_in_row == 0:
                                                    if cutlass.const_expr(half == 0):
                                                        sSumSq[warp_idx, local_row] = ss
                                                    else:
                                                        sSumSq[warp_idx, local_row] = (
                                                            sSumSq[warp_idx, local_row] + ss
                                                        )
                            else:
                                # Tail path: unconditional shfl_bfly_f32 across all 32 lanes!
                                for rp in cutlass.range_constexpr(16):
                                    local_row = rp * 2 + row_in_pair
                                    global_row = warp_row0 + local_row
                                    ss = F32(0.0)
                                    if global_row < seq_len:
                                        s_p4 = cute.make_tensor(
                                            (
                                                sProj.iterator
                                                + (
                                                    warp_sproj_base
                                                    + local_row * _SPROJ_ROW_STRIDE
                                                    + local_col
                                                )
                                            ).align(8),
                                            vec4_layout,
                                        )
                                        cute.autovec_copy(s_p4, rP_buf[0])
                                        g_off = I64(global_row) * self.n_dim + global_col
                                        if cutlass.const_expr(self.stream_x):
                                            x0, x1, x2, x3 = ld_v4_f32_stream(mX_base + g_off * 4)
                                            p_v = rP_buf[0].load().to(F32)
                                            y0 = x0 + p_v[0] * sc0
                                            y1 = x1 + p_v[1] * sc1
                                            y2 = x2 + p_v[2] * sc2
                                            y3 = x3 + p_v[3] * sc3
                                            if cutlass.const_expr(self.stream_out == "first"):
                                                st_v4_f32_ef(mX1_base + g_off * 4, y0, y1, y2, y3)
                                            else:
                                                st_v4_f32_l1na(mX1_base + g_off * 4, y0, y1, y2, y3)
                                            ss = y0 * y0 + y1 * y1 + y2 * y2 + y3 * y3
                                        else:
                                            g_x4 = cute.make_tensor(
                                                (mX.iterator + g_off).align(self.x_align),
                                                vec4_layout,
                                            )
                                            cute.autovec_copy(g_x4, rX_buf[0])
                                            x1_v = (
                                                rX_buf[0].load().to(F32)
                                                + rP_buf[0].load().to(F32) * sc_v
                                            )
                                            rOut4.store(x1_v.to(self.x_dtype))
                                            g_x1_4 = cute.make_tensor(
                                                (mX1Out.iterator + g_off).align(self.x_align),
                                                vec4_layout,
                                            )
                                            cute.autovec_copy(rOut4, g_x1_4)
                                            ss = (
                                                x1_v[0] * x1_v[0]
                                                + x1_v[1] * x1_v[1]
                                                + x1_v[2] * x1_v[2]
                                                + x1_v[3] * x1_v[3]
                                            )
                                    if cutlass.const_expr(self.emit_sum_sq):
                                        ss = ss + shfl_bfly_f32(ss, 8)
                                        ss = ss + shfl_bfly_f32(ss, 4)
                                        ss = ss + shfl_bfly_f32(ss, 2)
                                        ss = ss + shfl_bfly_f32(ss, 1)
                                        if lane_in_row == 0:
                                            if cutlass.const_expr(half == 0):
                                                sSumSq[warp_idx, local_row] = ss
                                            else:
                                                sSumSq[warp_idx, local_row] = (
                                                    sSumSq[warp_idx, local_row] + ss
                                                )

                            if cutlass.const_expr(not is_last_half):
                                cute.arch.sync_warp()

                    # Coalesced 128-byte write of warp's 32 row partial sums into mPartialSS[n_tile, row]
                    if cutlass.const_expr(self.emit_sum_sq):
                        if cta_active:
                            cute.arch.sync_warp()
                            g_row = warp_row0 + lane_idx
                            if g_row < seq_len:
                                mPartialSS[n_tile, g_row] = sSumSq[warp_idx, lane_idx]

                    x_cta, y_cta, tile_idx, valid, clc_state = self._clc_next(
                        clc_pipeline, clc_state, clc_response_ptr, cta_offset_x, cta_offset_y
                    )

                pipeline.NamedBarrier(
                    barrier_id=2, num_threads=32 * len(self.epilogue_warp_id)
                ).arrive_and_wait()
                tmem.relinquish_alloc_permit()
                tmem.free(tmem_ptr)

    VaeGemmResCuteKernel.vae_gemm_res_cute_kernel.set_name_prefix(
        VaeGemmResCuteKernel.__name__,
        remove_cutlass_symbol=True,
        keep_mangled_name=False,
    )

    # =========================================================================
    # Zero-Reduction 1-Pass CuTe-DSL rstd RMSNorm (D = 2048 FP32 -> FP16)
    # =========================================================================

    @cute.kernel
    def _vae_rmsnorm_rstd_fp16_kernel(
        mX: cute.Tensor,  # (S, 2048) FP32
        mPartialSS: cute.Tensor,  # (P, S) FP32 contiguous along S
        mW: cute.Tensor,  # (2048,) FP32
        mOut: cute.Tensor,  # (S, 2048) FP16
        eps: F32,
        n_parts: cutlass.Constexpr,
    ):
        tidx, _, _ = cute.arch.thread_idx()
        bidx, _, _ = cute.arch.block_idx()

        smem = utils.SmemAllocator()
        sRstd = smem.allocate_tensor(F32, cute.make_layout((RSTD_ROWS,)), byte_alignment=16)

        S = mX.shape[0]
        row_base = bidx * RSTD_ROWS
        n_rows = cutlass.min(I32(RSTD_ROWS), S - row_base)

        # Phase 0a (all 256 threads): load 8 constant norm weights once into registers (L1::evict_last).
        col_off_f32 = I64(tidx) * 32  # 8 FP32 = 32 bytes
        col_off_f16 = I64(tidx) * 16  # 8 FP16 = 16 bytes
        w_base = I64(mW.iterator.toint()) + col_off_f32  # pyrefly: ignore[missing-attribute]
        w0, w1, w2, w3 = ld_v4_f32_keep(w_base)
        w4, w5, w6, w7 = ld_v4_f32_keep(w_base + 16)

        # Phase 0b (warp 0, lanes 0..15): reduce P L2-resident partial sums -> rstd[0..15].
        if tidx < RSTD_ROWS:
            r_glob = row_base + tidx
            if r_glob < S:
                ss_base = I64(mPartialSS.iterator.toint())  # pyrefly: ignore[missing-attribute]
                ss_stride_bytes = I64(S) * 4
                acc = F32(0.0)
                for p in cutlass.range_constexpr(n_parts):
                    acc = acc + ld_global_f32_nc(
                        ss_base + I64(p) * ss_stride_bytes + I64(r_glob) * 4
                    )
                inv_d = F32(1.0 / float(VAE_OUT_DIM))
                sRstd[tidx] = cute.math.rsqrt(acc * inv_d + eps, fastmath=False)
            else:
                sRstd[tidx] = F32(0.0)

        cute.arch.barrier()

        # pyrefly: ignore[missing-attribute]
        x_base = I64(mX.iterator.toint()) + I64(row_base) * RSTD_ROW_BYTES_F32 + col_off_f32
        # pyrefly: ignore[missing-attribute]
        o_base = I64(mOut.iterator.toint()) + I64(row_base) * RSTD_ROW_BYTES_F16 + col_off_f16

        if n_rows == RSTD_ROWS:
            # Full 16-row fast path (99.9%+ CTAs): 2x MLP paired eager streaming loads.
            for pair in cutlass.range(0, RSTD_ROWS // 2, 1, unroll=1):
                r0 = pair * 2
                r1 = r0 + 1
                xa_p = x_base + I64(r0) * RSTD_ROW_BYTES_F32
                xb_p = x_base + I64(r1) * RSTD_ROW_BYTES_F32

                # Issue all 4 streaming 128-bit FP32 loads back-to-back across 2 rows.
                a0, a1, a2, a3 = ld_v4_f32_stream(xa_p)
                a4, a5, a6, a7 = ld_v4_f32_stream(xa_p + 16)
                b0, b1, b2, b3 = ld_v4_f32_stream(xb_p)
                b4, b5, b6, b7 = ld_v4_f32_stream(xb_p + 16)

                rs0 = sRstd[r0]
                rs1 = sRstd[r1]

                ua0 = pack_f16x2(a0 * rs0 * w0, a1 * rs0 * w1)
                ua1 = pack_f16x2(a2 * rs0 * w2, a3 * rs0 * w3)
                ua2 = pack_f16x2(a4 * rs0 * w4, a5 * rs0 * w5)
                ua3 = pack_f16x2(a6 * rs0 * w6, a7 * rs0 * w7)
                st_v4_u32_ef(o_base + I64(r0) * RSTD_ROW_BYTES_F16, ua0, ua1, ua2, ua3)

                ub0 = pack_f16x2(b0 * rs1 * w0, b1 * rs1 * w1)
                ub1 = pack_f16x2(b2 * rs1 * w2, b3 * rs1 * w3)
                ub2 = pack_f16x2(b4 * rs1 * w4, b5 * rs1 * w5)
                ub3 = pack_f16x2(b6 * rs1 * w6, b7 * rs1 * w7)
                st_v4_u32_ef(o_base + I64(r1) * RSTD_ROW_BYTES_F16, ub0, ub1, ub2, ub3)
        else:
            for r in cutlass.range(0, n_rows, 1, unroll=1):
                xr_p = x_base + I64(r) * RSTD_ROW_BYTES_F32
                a0, a1, a2, a3 = ld_v4_f32_stream(xr_p)
                a4, a5, a6, a7 = ld_v4_f32_stream(xr_p + 16)
                rs = sRstd[r]
                u0 = pack_f16x2(a0 * rs * w0, a1 * rs * w1)
                u1 = pack_f16x2(a2 * rs * w2, a3 * rs * w3)
                u2 = pack_f16x2(a4 * rs * w4, a5 * rs * w5)
                u3 = pack_f16x2(a6 * rs * w6, a7 * rs * w7)
                st_v4_u32_ef(o_base + I64(r) * RSTD_ROW_BYTES_F16, u0, u1, u2, u3)


_compiled_gemm: dict[tuple[Any, ...], object] = {}
_compiled_rstd: dict[tuple[Any, ...], object] = {}


def vae_gemm_res_cute_available() -> bool:
    return _CUTE_DSL_AVAILABLE and torch.cuda.is_available() and get_sm_version() in (100, 103)


def vae_gemm_res_cute_shape_ok(in_features: int, out_features: int) -> bool:
    return int(out_features) == VAE_PROJ_N_DIM and int(in_features) in VAE_PROJ_SUPPORTED_K_DIMS


def vae_gemm_res_cute_down_proj_shape_ok(
    in_features: int,
    out_features: int,
    m_rows: int | None = None,
) -> bool:
    """Return True for FFN down_proj (K=8192 -> N=2048) and M >= 25,000 when m_rows is given."""
    if int(out_features) != VAE_PROJ_N_DIM or int(in_features) != VAE_DOWN_PROJ_K_DIM:
        return False
    if m_rows is not None and int(m_rows) < VAE_DOWN_PROJ_CUTE_MIN_M:
        return False
    return True


def vae_gemm_res_cute_to_out_shape_ok(
    in_features: int,
    out_features: int,
    m_rows: int | None = None,
) -> bool:
    """Return True for attn.to_out (K=2048 -> N=2048) and M >= 25,000 when m_rows is given."""
    if int(out_features) != VAE_PROJ_N_DIM or int(in_features) != VAE_TO_OUT_K_DIM:
        return False
    if m_rows is not None and int(m_rows) < VAE_TO_OUT_CUTE_MIN_M:
        return False
    return True


def _ensure_aligned_contiguous(tensor: torch.Tensor, align: int = 16) -> torch.Tensor:
    if not tensor.is_contiguous():
        tensor = tensor.contiguous()
    if (tensor.data_ptr() & (align - 1)) != 0:
        tensor = tensor.clone()
    return tensor


def _get_compiled_gemm(
    device: torch.device,
    *,
    k_dim: int,
    has_bias: bool,
    x_is_fp32: bool,
    emit_sum_sq: bool,
):
    dev_idx = device.index if device.index is not None else torch.cuda.current_device()
    key = (dev_idx, int(k_dim), bool(has_bias), bool(x_is_fp32), bool(emit_sum_sq))
    fn = _compiled_gemm.get(key)
    if fn is None:
        with torch.cuda.device(device):
            kernel = VaeGemmResCuteKernel(
                k_dim=k_dim,
                n_dim=VAE_OUT_DIM,
                has_bias=has_bias,
                x_is_fp32=x_is_fp32,
                emit_sum_sq=emit_sum_sq,
                **_ACTIVE_CONFIG,
            )
            sym_s = cute.sym_int()
            x_dt = F32 if x_is_fp32 else F16
            x_al = 16 if x_is_fp32 else 8
            n_parts = _ACTIVE_N_PARTS

            f_inp = cute.runtime.make_fake_tensor(
                F16, (sym_s, k_dim), stride=(k_dim, 1), assumed_align=16
            )
            f_w = cute.runtime.make_fake_tensor(
                F16, (VAE_OUT_DIM, k_dim), stride=(k_dim, 1), assumed_align=16
            )
            f_b = cute.runtime.make_fake_tensor(F16, (VAE_OUT_DIM,), stride=(1,), assumed_align=16)
            f_sc = cute.runtime.make_fake_tensor(F32, (VAE_OUT_DIM,), stride=(1,), assumed_align=16)
            f_x = cute.runtime.make_fake_tensor(
                x_dt, (sym_s, VAE_OUT_DIM), stride=(VAE_OUT_DIM, 1), assumed_align=x_al
            )
            f_x1 = cute.runtime.make_fake_tensor(
                x_dt, (sym_s, VAE_OUT_DIM), stride=(VAE_OUT_DIM, 1), assumed_align=x_al
            )
            sym_ss_s = sym_s if emit_sum_sq else cute.sym_int()
            f_ss = cute.runtime.make_fake_tensor(
                F32, (n_parts, sym_ss_s), stride=(sym_ss_s, 1), assumed_align=4
            )
            f_stream = cute.runtime.make_fake_stream(use_tvm_ffi_env_stream=True)
            fn = cute.compile(
                kernel,
                f_inp,
                f_w,
                f_b,
                f_sc,
                f_x,
                f_x1,
                f_ss,
                f_stream,
                options="--enable-tvm-ffi",
            )
            _compiled_gemm[key] = fn
    return fn


def _get_compiled_rstd(device: torch.device, n_parts: int):
    dev_idx = device.index if device.index is not None else torch.cuda.current_device()
    key = (dev_idx, int(n_parts))
    fn = _compiled_rstd.get(key)
    if fn is None:
        with torch.cuda.device(device):

            @cute.jit
            def _launch_rstd(
                mX: cute.Tensor,
                mPartialSS: cute.Tensor,
                mW: cute.Tensor,
                mOut: cute.Tensor,
                eps: F32,
                stream: cuda.CUstream,
            ):
                S = mX.shape[0]
                n_blocks = (S + RSTD_ROWS - 1) // RSTD_ROWS
                _vae_rmsnorm_rstd_fp16_kernel(mX, mPartialSS, mW, mOut, eps, int(n_parts)).launch(
                    grid=[n_blocks, 1, 1],
                    block=[RSTD_THREADS, 1, 1],
                    stream=stream,
                )

            sym_s = cute.sym_int()
            f_x = cute.runtime.make_fake_tensor(
                F32, (sym_s, VAE_OUT_DIM), stride=(VAE_OUT_DIM, 1), assumed_align=16
            )
            f_ss = cute.runtime.make_fake_tensor(
                F32, (int(n_parts), sym_s), stride=(sym_s, 1), assumed_align=4
            )
            f_w = cute.runtime.make_fake_tensor(F32, (VAE_OUT_DIM,), stride=(1,), assumed_align=16)
            f_o = cute.runtime.make_fake_tensor(
                F16, (sym_s, VAE_OUT_DIM), stride=(VAE_OUT_DIM, 1), assumed_align=16
            )
            f_stream = cute.runtime.make_fake_stream(use_tvm_ffi_env_stream=True)
            fn = cute.compile(
                _launch_rstd,
                f_x,
                f_ss,
                f_w,
                f_o,
                F32(1e-6),
                f_stream,
                options="--enable-tvm-ffi",
            )
            _compiled_rstd[key] = fn
    return fn


def run_vae_gemm_res_ss_cute(
    inp: torch.Tensor,
    weight: torch.Tensor,
    bias: torch.Tensor | None,
    scale: torch.Tensor,
    residual: torch.Tensor,
    *,
    emit_sum_sq: bool = True,
) -> tuple[torch.Tensor, torch.Tensor | None]:
    """Run SM100 GEMM + bias + scaled residual, optionally emitting deterministic `partial_ss [P, M]`."""
    k_dim = inp.shape[-1]
    out_shape = (*inp.shape[:-1], VAE_OUT_DIM)
    inp_2d = _ensure_aligned_contiguous(inp.reshape(-1, k_dim))
    res_2d = _ensure_aligned_contiguous(residual.reshape(-1, VAE_OUT_DIM))
    w_c = _ensure_aligned_contiguous(weight)
    sc_c = _ensure_aligned_contiguous(scale.float() if scale.dtype != torch.float32 else scale)
    has_bias = bias is not None
    b_c = (
        _ensure_aligned_contiguous(bias.to(torch.float16) if bias.dtype != torch.float16 else bias)
        if has_bias
        else w_c.view(-1)[:VAE_OUT_DIM]
    )
    m_rows = inp_2d.shape[0]
    n_parts = _ACTIVE_N_PARTS
    if m_rows == 0:
        empty_x1 = torch.empty(out_shape, dtype=residual.dtype, device=inp.device)
        empty_ss = (
            torch.empty((n_parts, 0), dtype=torch.float32, device=inp.device)
            if emit_sum_sq
            else None
        )
        return empty_x1, empty_ss

    x1_2d = torch.empty_like(res_2d)
    if emit_sum_sq:
        partial_ss = torch.empty((n_parts, m_rows), dtype=torch.float32, device=inp.device)
    else:
        partial_ss = torch.empty((n_parts, 1), dtype=torch.float32, device=inp.device)

    with torch.cuda.device(inp.device):
        fn = _get_compiled_gemm(
            inp.device,
            k_dim=k_dim,
            has_bias=has_bias,
            x_is_fp32=(res_2d.dtype == torch.float32),
            emit_sum_sq=emit_sum_sq,
        )
        fn(inp_2d, w_c, b_c, sc_c, res_2d, x1_2d, partial_ss)
    return x1_2d.reshape(out_shape), (partial_ss if emit_sum_sq else None)


def run_vae_rmsnorm_rstd_fp16_cute(
    x: torch.Tensor,
    partial_ss: torch.Tensor,
    weight: torch.Tensor,
    eps: float = 1e-6,
) -> torch.Tensor:
    """Zero-reduction 1-pass CuTe-DSL RMSNorm consuming `partial_ss [P, M]` -> FP16."""
    orig_shape = x.shape
    x_2d = _ensure_aligned_contiguous(x.reshape(-1, VAE_OUT_DIM))
    if x_2d.shape[0] == 0:
        return torch.empty(orig_shape, dtype=torch.float16, device=x.device)
    ss_c = partial_ss if partial_ss.is_contiguous() else partial_ss.contiguous()
    w_c = _ensure_aligned_contiguous(weight.float() if weight.dtype != torch.float32 else weight)
    out_2d = torch.empty(x_2d.shape, dtype=torch.float16, device=x.device)
    n_parts = int(ss_c.shape[0])
    with torch.cuda.device(x.device):
        fn = _get_compiled_rstd(x.device, n_parts=n_parts)
        fn(x_2d, ss_c, w_c, out_2d, float(eps))
    return out_2d.reshape(orig_shape)


def _fallback_gemm_res(
    inp: torch.Tensor,
    weight: torch.Tensor,
    bias: torch.Tensor | None,
    scale: torch.Tensor,
    residual: torch.Tensor,
) -> torch.Tensor:
    proj = F.linear(inp, weight, bias)
    return (residual.float() + proj.float() * scale.float()).to(residual.dtype)


def _fallback_rmsnorm_fp16(x: torch.Tensor, weight: torch.Tensor, eps: float) -> torch.Tensor:
    xf = x.float()
    rstd = torch.rsqrt(xf.pow(2).mean(dim=-1, keepdim=True) + float(eps))
    return (xf * rstd * weight.float()).to(torch.float16)


def _custom_ops_registered() -> bool:
    try:
        return hasattr(torch.ops.trtllm, "minimax_h3_v2_vae_gemm_res_ss_cute_u1")
    except (AttributeError, RuntimeError):
        return False


def _static_supports_vae_gemm_res_ss_cute(
    inp: torch.Tensor,
    weight: torch.Tensor,
    bias: torch.Tensor | None,
    scale: torch.Tensor,
    residual: torch.Tensor,
) -> bool:
    """Static dispatch predicate shared by real and fake ``minimax_h3_v2_vae_gemm_res_ss_cute``."""
    return (
        inp.is_cuda
        and weight.is_cuda
        and scale.is_cuda
        and residual.is_cuda
        and inp.device == weight.device
        and inp.device == scale.device
        and inp.device == residual.device
        and (bias is None or (bias.is_cuda and bias.device == inp.device))
        and _CUTE_DSL_AVAILABLE
        and torch.cuda.is_available()
        and get_sm_version() in (100, 103)
        and inp.dtype == torch.float16
        and weight.dtype == torch.float16
        and residual.dtype == torch.float32
        and int(inp.shape[-1]) in VAE_SUPPORTED_K_DIMS
        and tuple(weight.shape) == (VAE_OUT_DIM, int(inp.shape[-1]))
        and int(residual.shape[-1]) == VAE_OUT_DIM
    )


if not _custom_ops_registered():

    @torch.library.custom_op(
        "trtllm::minimax_h3_v2_vae_gemm_res_ss_cute_u1",
        mutates_args=(),
        device_types=("cuda", "cpu"),
        tags=(torch.Tag.needs_fixed_stride_order,),
    )
    def _vae_gemm_res_ss_cute_op(
        inp: torch.Tensor,
        weight: torch.Tensor,
        bias: torch.Tensor | None,
        scale: torch.Tensor,
        residual: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        static_ok = _static_supports_vae_gemm_res_ss_cute(inp, weight, bias, scale, residual)
        if static_ok:
            x1, ss = run_vae_gemm_res_ss_cute(inp, weight, bias, scale, residual, emit_sum_sq=True)
            assert ss is not None
            return x1, ss
        x1 = _fallback_gemm_res(inp, weight, bias, scale, residual)
        d_out = x1.shape[-1]
        ss_1 = x1.reshape(-1, d_out).float().pow(2).sum(dim=-1).unsqueeze(0).contiguous()
        if static_ok and _ACTIVE_N_PARTS > 1:
            pad = ss_1.new_zeros((_ACTIVE_N_PARTS - 1, ss_1.shape[1]))
            ss = torch.cat((ss_1, pad), dim=0).contiguous()
            return x1, ss
        return x1, ss_1

    @_vae_gemm_res_ss_cute_op.register_fake
    def _vae_gemm_res_ss_cute_fake(
        inp: torch.Tensor,
        weight: torch.Tensor,
        bias: torch.Tensor | None,
        scale: torch.Tensor,
        residual: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        d_out = residual.shape[-1]
        n_parts = (
            _ACTIVE_N_PARTS
            if _static_supports_vae_gemm_res_ss_cute(inp, weight, bias, scale, residual)
            else 1
        )
        m_rows = residual.numel() // d_out
        return (
            residual.new_empty(residual.shape),
            residual.new_empty((n_parts, m_rows), dtype=torch.float32),
        )

    @torch.library.custom_op(
        "trtllm::minimax_h3_v2_vae_rmsnorm_rstd_fp16_cute_u1",
        mutates_args=(),
        device_types=("cuda", "cpu"),
        tags=(torch.Tag.needs_fixed_stride_order,),
    )
    def _vae_rmsnorm_rstd_fp16_cute_op(
        x: torch.Tensor,
        partial_ss: torch.Tensor,
        weight: torch.Tensor,
        eps: float = 1e-6,
    ) -> torch.Tensor:
        if (
            x.is_cuda
            and partial_ss.is_cuda
            and weight.is_cuda
            and partial_ss.device == x.device
            and weight.device == x.device
            and vae_gemm_res_cute_available()
            and x.dtype == torch.float32
            and x.shape[-1] == VAE_OUT_DIM
        ):
            return run_vae_rmsnorm_rstd_fp16_cute(x, partial_ss, weight, eps=float(eps))
        return _fallback_rmsnorm_fp16(x, weight, float(eps))

    @_vae_rmsnorm_rstd_fp16_cute_op.register_fake
    def _vae_rmsnorm_rstd_fp16_cute_fake(
        x: torch.Tensor,
        partial_ss: torch.Tensor,
        weight: torch.Tensor,
        eps: float = 1e-6,
    ) -> torch.Tensor:
        del partial_ss, weight, eps
        return x.new_empty(x.shape, dtype=torch.float16)


def apply_vae_gemm_res_ss_cute(
    inp: torch.Tensor,
    weight: torch.Tensor,
    bias: torch.Tensor | None,
    scale: torch.Tensor,
    residual: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Fullgraph-safe SM100 GEMM + scaled residual + deterministic `partial_ss [P, M]`."""
    return torch.ops.trtllm.minimax_h3_v2_vae_gemm_res_ss_cute_u1(
        inp, weight, bias, scale, residual
    )


def apply_vae_rmsnorm_rstd_fp16_cute(
    x: torch.Tensor,
    partial_ss: torch.Tensor,
    weight: torch.Tensor,
    eps: float = 1e-6,
) -> torch.Tensor:
    """Fullgraph-safe zero-reduction 1-pass RMSNorm consuming `partial_ss` -> FP16."""
    return torch.ops.trtllm.minimax_h3_v2_vae_rmsnorm_rstd_fp16_cute_u1(
        x, partial_ss, weight, float(eps)
    )


__all__ = [
    "VAE_DOWN_PROJ_CUTE_MIN_M",
    "VAE_DOWN_PROJ_K_DIM",
    "VAE_OUT_DIM",
    "VAE_PROJ_N_DIM",
    "VAE_PROJ_SUPPORTED_K_DIMS",
    "VAE_SUPPORTED_K_DIMS",
    "VAE_TO_OUT_CUTE_MIN_M",
    "VAE_TO_OUT_K_DIM",
    "apply_vae_gemm_res_ss_cute",
    "apply_vae_rmsnorm_rstd_fp16_cute",
    "run_vae_gemm_res_ss_cute",
    "run_vae_rmsnorm_rstd_fp16_cute",
    "vae_gemm_res_cute_available",
    "vae_gemm_res_cute_down_proj_shape_ok",
    "vae_gemm_res_cute_shape_ok",
    "vae_gemm_res_cute_to_out_shape_ok",
]
