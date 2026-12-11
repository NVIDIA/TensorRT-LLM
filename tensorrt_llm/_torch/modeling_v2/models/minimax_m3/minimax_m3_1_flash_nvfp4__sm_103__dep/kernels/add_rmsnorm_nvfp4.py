# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-FileCopyrightText: Copyright (c) 2023-2026 by FlashInfer team.
# SPDX-License-Identifier: Apache-2.0
#
# The fused add + RMSNorm code below is derived from FlashInfer
# (https://github.com/flashinfer-ai/flashinfer, flashinfer/norm/kernels/fused_add_rmsnorm.py), licensed under the
# Apache License, Version 2.0 (http://www.apache.org/licenses/LICENSE-2.0).
"""Residual add + RMSNorm that also writes the MegaMoE routed experts' NVFP4 input and the router's replicated
operand, in one kernel.

FlashInfer's CuTe DSL FusedAddRMSNormKernel (its norm code unchanged, so the in-place BF16 norm and residual are bit
for bit FlashInfer's) with an epilogue that quantizes each thread's stored BF16 registers exactly as
``cvt_warp_fp16_to_fp4<bf16, 16, false>`` (cpp/tensorrt_llm/kernels/quantization.cuh) does, so the values and scales
equal ``fp4_quantize(norm, global_scale, 16, False, False)``:

* a block is 16 contiguous columns, this thread's 8 values and its lane-xor-1 partner's 8;
* SFValue = SFScaleVal * (vecMax * rcp.approx.ftz(6)), the scale byte is cvt.rn.satfinite.e4m3x2 of it;
* outputScale = vecMax != 0 ? rcp.approx.ftz(SF * rcp.approx.ftz(SFScaleVal)) : 0;
* each value is f32(bf16) * outputScale (RN), then cvt.rn.satfinite.e2m1x2;
* the scales are linear (not swizzled), one byte per 16-column block at [row, col / 16].

With ``rep3`` the epilogue also writes cat([norm] * 3), the MiniMax-M3 router's BF16x3 operand. The NVFP4 outputs may
be any row-major [MQ, H/2] / [MQ, H/16] uint8 views with MQ <= M (rows >= MQ are normed but not quantized), such as the
rows of a MegaMoE launch bucket's staging.

Up to ``ROW_LAUNCH_MAX_ROWS`` rows the kernel runs one row per CTA and reads the RMSNorm weight before the PDL
grid-dependency wait; above it, FlashInfer's row-block launch (the same bytes either way). Requires cluster_n 1, BF16,
vec_size 8, whole warps per row and a hidden size that is a multiple of 64 (so the MegaMoE scale row needs no padding).
"""

import functools
import math
from typing import Optional, Tuple

import torch

from ..limits import NVFP4_NORM_ROW_LAUNCH_MAX_ROWS
from .add_rmsnorm_mxfp8 import reshape_one_row_per_cta

TERMS = 3
SF_VEC = 16
ROW_LAUNCH_MAX_ROWS = NVFP4_NORM_ROW_LAUNCH_MAX_ROWS

_IMPORT_ERROR = None
try:
    import cutlass
    import cutlass.cute as cute
    from cutlass import Float32, Int32, Int64, Uint8, Uint32
    from cutlass._mlir.dialects import llvm
    from cutlass.cutlass_dsl import T, dsl_user_op
    from flashinfer.cute_dsl.fp4_common import fmax_f32, rcp_approx_ftz, st_global_u32
    from flashinfer.norm.kernels.fused_add_rmsnorm import FusedAddRMSNormKernel
    from flashinfer.norm.utils import (
        _torch_dtype_to_str,
        get_cutlass_dtype,
        get_ptr_as_int64,
        get_sm_version,
        predicate_k,
        row_reduce_sum_multirow,
    )
    from flashinfer.quantization.quantization_cute_dsl_utils import (
        bfloat2_hmax_reduce_to_f32,
        bfloat2_max_abs_4,
    )
except ImportError as e:
    _IMPORT_ERROR = e
    FusedAddRMSNormKernel = object  # type: ignore


def available() -> bool:
    return _IMPORT_ERROR is None


def supports(hidden_size: int) -> bool:
    """Static shape gate: the H/16-byte scale row is MegaMoE's row width only when H % 64 == 0."""
    return hidden_size > 0 and hidden_size % 64 == 0


if _IMPORT_ERROR is None:

    @dsl_user_op
    def _nvfp4_sf_and_output_scale(
        vec_max: Float32, sf_scale: Float32, rcp6: Float32, *, loc=None, ip=None
    ) -> Tuple[Uint32, Float32]:
        """cvt_warp_fp16_to_fp4 (NVFP4, E4M3 SF): (SF byte in the low 8 bits, outputScale)."""
        result = llvm.inline_asm(
            llvm.StructType.get_literal([T.i32(), T.f32()]),
            [
                Float32(vec_max).ir_value(loc=loc, ip=ip),
                Float32(sf_scale).ir_value(loc=loc, ip=ip),
                Float32(rcp6).ir_value(loc=loc, ip=ip),
            ],
            """
            {
                .reg .pred p_zero;
                .reg .f32 vm6, sfv, zero, sff, rgs, prod, osc;
                .reg .b16 pair, h_lo, h_hi;
                .reg .b32 h2;
                mul.rn.f32 vm6, $2, $4;
                mul.rn.f32 sfv, $3, vm6;
                mov.f32 zero, 0f00000000;
                cvt.rn.satfinite.e4m3x2.f32 pair, zero, sfv;
                cvt.u32.u16 $0, pair;
                cvt.rn.f16x2.e4m3x2 h2, pair;
                mov.b32 {h_lo, h_hi}, h2;
                cvt.f32.f16 sff, h_lo;
                rcp.approx.ftz.f32 rgs, $3;
                mul.rn.f32 prod, sff, rgs;
                rcp.approx.ftz.f32 osc, prod;
                setp.eq.f32 p_zero, $2, 0f00000000;
                selp.f32 $1, 0f00000000, osc, p_zero;
            }
            """,
            "=r,=f,f,f,f",
            has_side_effects=False,
            is_align_stack=False,
            asm_dialect=llvm.AsmDialect.AD_ATT,
            loc=loc,
            ip=ip,
        )
        sf = llvm.extractvalue(T.i32(), result, [0], loc=loc, ip=ip)
        scale = llvm.extractvalue(T.f32(), result, [1], loc=loc, ip=ip)
        return Uint32(sf), Float32(scale)

    @dsl_user_op
    def _bf16x8_scaled_to_e2m1x8(
        v0: Uint32, v1: Uint32, v2: Uint32, v3: Uint32, scale: Float32, *, loc=None, ip=None
    ) -> Uint32:
        """Four bfloat2 (elements 2i low, 2i+1 high) -> f32 (exact) * scale (RN) -> 8 E2M1, element 0 in bits 0-3."""
        return Uint32(
            llvm.inline_asm(
                T.i32(),
                [
                    Uint32(v0).ir_value(loc=loc, ip=ip),
                    Uint32(v1).ir_value(loc=loc, ip=ip),
                    Uint32(v2).ir_value(loc=loc, ip=ip),
                    Uint32(v3).ir_value(loc=loc, ip=ip),
                    Float32(scale).ir_value(loc=loc, ip=ip),
                ],
                """
                {
                    .reg .b32 a0, a1, a2, a3, a4, a5, a6, a7;
                    .reg .f32 f0, f1, f2, f3, f4, f5, f6, f7;
                    .reg .b8 b0, b1, b2, b3;
                    shl.b32 a0, $1, 16;
                    and.b32 a1, $1, 0xFFFF0000;
                    shl.b32 a2, $2, 16;
                    and.b32 a3, $2, 0xFFFF0000;
                    shl.b32 a4, $3, 16;
                    and.b32 a5, $3, 0xFFFF0000;
                    shl.b32 a6, $4, 16;
                    and.b32 a7, $4, 0xFFFF0000;
                    mov.b32 f0, a0;
                    mov.b32 f1, a1;
                    mov.b32 f2, a2;
                    mov.b32 f3, a3;
                    mov.b32 f4, a4;
                    mov.b32 f5, a5;
                    mov.b32 f6, a6;
                    mov.b32 f7, a7;
                    mul.rn.f32 f0, f0, $5;
                    mul.rn.f32 f1, f1, $5;
                    mul.rn.f32 f2, f2, $5;
                    mul.rn.f32 f3, f3, $5;
                    mul.rn.f32 f4, f4, $5;
                    mul.rn.f32 f5, f5, $5;
                    mul.rn.f32 f6, f6, $5;
                    mul.rn.f32 f7, f7, $5;
                    cvt.rn.satfinite.e2m1x2.f32 b0, f1, f0;
                    cvt.rn.satfinite.e2m1x2.f32 b1, f3, f2;
                    cvt.rn.satfinite.e2m1x2.f32 b2, f5, f4;
                    cvt.rn.satfinite.e2m1x2.f32 b3, f7, f6;
                    mov.b32 $0, {b0, b1, b2, b3};
                }
                """,
                "=r,r,r,r,r,f",
                has_side_effects=False,
                is_align_stack=False,
                asm_dialect=llvm.AsmDialect.AD_ATT,
                loc=loc,
                ip=ip,
            )
        )


class AddRMSNormNVFP4Kernel(FusedAddRMSNormKernel):
    """FlashInfer's FusedAddRMSNormKernel plus a bitwise ``fp4_quantize`` (linear SF) copy of the BF16 output, at
    FlashInfer's row-block launch."""

    def __init__(
        self, dtype, H: int, weight_bias: float = 0.0, sm_version=None, rep3: bool = False
    ):
        super().__init__(dtype, H, weight_bias, sm_version)
        assert self.cluster_n == 1, f"cluster_n {self.cluster_n} unsupported"
        assert self.cols_per_tile == H, (self.cols_per_tile, H)
        # A 16-column block is 2 adjacent lanes x 8 BF16; whole warps per row keep the shuffle warp-uniform.
        assert self.vec_size == 8 and self.threads_per_row % 32 == 0 and H % 64 == 0, (
            self.vec_size,
            self.threads_per_row,
            H,
        )
        self.rep3 = rep3

    @cute.jit
    def __call__(
        self,
        mX: cute.Tensor,
        mR: cute.Tensor,
        mW: cute.Tensor,
        mC: cute.Tensor,
        mQ: cute.Tensor,
        mS: cute.Tensor,
        mG: cute.Tensor,
        M: Int64,
        eps: Float32,
        enable_pdl: cutlass.Constexpr[bool],
        stream,
    ):
        from flashinfer.norm.kernels.rmsnorm import RMSNormKernel

        tv_shape, tv_stride = RMSNormKernel._make_tv_layout(
            self.threads_per_row, self.rows_per_block, self.vec_size, self.num_vec_blocks
        )
        tv_layout = cute.make_layout(tv_shape, stride=tv_stride)
        tiler_mn = (self.rows_per_block, self.cols_per_tile)
        self.kernel(mX, mR, mW, mC, mQ, mS, mG, M, eps, enable_pdl, tv_layout, tiler_mn).launch(
            grid=[cute.ceil_div(mX.shape[0], self.rows_per_block), 1, 1],
            block=[self.num_threads, 1, 1],
            smem=self._smem_size_in_bytes(),
            stream=stream,
            use_pdl=enable_pdl,
        )

    @cute.kernel
    def kernel(
        self,
        mX: cute.Tensor,
        mR: cute.Tensor,
        mW: cute.Tensor,
        mC: cute.Tensor,
        mQ: cute.Tensor,
        mS: cute.Tensor,
        mG: cute.Tensor,
        M: Int64,
        eps: Float32,
        enable_pdl: cutlass.Constexpr[bool],
        tv_layout: cute.Layout,
        tiler_mn: cute.Shape,
    ):
        tidx, _, _ = cute.arch.thread_idx()
        bidx, _, _ = cute.arch.block_idx()

        if enable_pdl:
            cute.arch.griddepcontrol_wait()

        H = self.H
        copy_bits = self.copy_bits
        threads_per_row = tv_layout.shape[0][0]
        rows_per_block = tiler_mn[0]
        warps_per_row = max(threads_per_row // 32, 1)
        cluster_y = cutlass.const_expr(0)

        # FlashInfer FusedAddRMSNormKernel (cluster_n == 1), unchanged.
        smem = cutlass.utils.SmemAllocator()
        if cutlass.const_expr(self.use_async_copy):
            sX = smem.allocate_tensor(
                mX.element_type, cute.make_ordered_layout(tiler_mn, order=(1, 0)), byte_alignment=16
            )
            sR = smem.allocate_tensor(
                mR.element_type, cute.make_ordered_layout(tiler_mn, order=(1, 0)), byte_alignment=16
            )
        reduction_buffer = smem.allocate_tensor(
            Float32, cute.make_layout((rows_per_block, warps_per_row)), byte_alignment=4
        )
        mbar_ptr = None

        idX = cute.make_identity_tensor(mX.shape)
        gX = cute.local_tile(mX, tiler_mn, (bidx, cluster_y))
        gR = cute.local_tile(mR, tiler_mn, (bidx, cluster_y))
        cX = cute.local_tile(idX, tiler_mn, (bidx, cluster_y))
        mW_expanded_layout = cute.prepend(mW.layout, cute.make_layout((tiler_mn[0],), stride=(0,)))
        mW_2d = cute.make_tensor(mW.iterator, mW_expanded_layout)
        gW = cute.local_tile(mW_2d, tiler_mn, (0, cluster_y))

        copy_atom_sync = cute.make_copy_atom(
            cute.nvgpu.CopyUniversalOp(), mX.element_type, num_bits_per_copy=copy_bits
        )
        copy_atom_store = cute.make_copy_atom(
            cute.nvgpu.CopyUniversalOp(), mX.element_type, num_bits_per_copy=copy_bits
        )
        if cutlass.const_expr(self.use_async_copy):
            copy_atom_async = cute.make_copy_atom(
                cute.nvgpu.cpasync.CopyG2SOp(), mX.element_type, num_bits_per_copy=copy_bits
            )
            tiled_copy_load = cute.make_tiled_copy(copy_atom_async, tv_layout, tiler_mn)
        else:
            tiled_copy_load = cute.make_tiled_copy(copy_atom_sync, tv_layout, tiler_mn)
        tiled_copy_W = cute.make_tiled_copy(copy_atom_sync, tv_layout, tiler_mn)
        tiled_copy_store = cute.make_tiled_copy(copy_atom_store, tv_layout, tiler_mn)

        thr_copy_X = tiled_copy_load.get_slice(tidx)
        thr_copy_W = tiled_copy_W.get_slice(tidx)
        thr_copy_O = tiled_copy_store.get_slice(tidx)

        tXgX = thr_copy_X.partition_S(gX)
        tXcX = thr_copy_X.partition_S(cX)
        tXrX = cute.make_fragment_like(tXgX)
        tRgR = thr_copy_X.partition_S(gR)
        tRrR = cute.make_fragment_like(tRgR)
        if cutlass.const_expr(self.use_async_copy):
            tXsX = thr_copy_X.partition_D(sX)
            tRsR = thr_copy_X.partition_D(sR)
        tWgW = thr_copy_W.partition_S(gW)
        tWrW = cute.make_fragment_like(tWgW)
        tXrW = thr_copy_X.retile(tWrW)
        tXgO = thr_copy_O.partition_D(gX)
        tRgO = thr_copy_O.partition_D(gR)
        tXrO = cute.make_fragment_like(tXgO)

        tXpX = predicate_k(tXcX, limit=H)
        tWpW = predicate_k(thr_copy_W.partition_S(cX), limit=H)
        row_coord = tXcX[(0, 0), 0, 0]
        row_in_bounds = row_coord[0] < M

        if cutlass.const_expr(self.use_async_copy):
            if row_in_bounds:
                cute.copy(copy_atom_async, tXgX, tXsX, pred=tXpX)
                cute.copy(copy_atom_async, tRgR, tRsR, pred=tXpX)
            cute.arch.cp_async_commit_group()
            cute.copy(copy_atom_sync, tWgW, tWrW, pred=tWpW)
            cute.arch.cp_async_wait_group(0)
            cute.autovec_copy(tXsX, tXrX)
            cute.autovec_copy(tRsR, tRrR)
        else:
            tXrX.store(cute.zeros_like(tXrX, dtype=mX.element_type))
            tRrR.store(cute.zeros_like(tRrR, dtype=mR.element_type))
            if row_in_bounds:
                cute.copy(copy_atom_sync, tXgX, tXrX, pred=tXpX)
                cute.copy(copy_atom_sync, tRgR, tRrR, pred=tXpX)
            cute.copy(copy_atom_sync, tWgW, tWrW, pred=tWpW)

        x_in = tXrX.load().to(Float32)
        r_in = tRrR.load().to(Float32)
        h = x_in + r_in
        tXrO.store(h.to(mR.element_type))
        if row_in_bounds:
            cute.copy(copy_atom_store, tXrO, tRgO, pred=tXpX)
        h_sq = h * h
        sum_sq = row_reduce_sum_multirow(h_sq, threads_per_row, reduction_buffer, mbar_ptr, 1)
        mean_sq = sum_sq / Float32(H)
        rstd = cute.math.rsqrt(mean_sq + eps, fastmath=True)
        cute.arch.barrier()

        w = tXrW.load().to(Float32)
        y = h * rstd * (w + Float32(self.weight_bias))
        tXrO.store(y.to(mX.element_type))
        if row_in_bounds:
            cute.copy(copy_atom_store, tXrO, tXgO, pred=tXpX)
            if cutlass.const_expr(self.rep3):
                # Router input: the same BF16 registers into column blocks 0, 1, 2 of the [M, 3H] buffer.
                for t in cutlass.range_constexpr(TERMS):
                    gC = cute.local_tile(mC, tiler_mn, (bidx, t))
                    cute.copy(copy_atom_store, tXrO, thr_copy_O.partition_D(gC), pred=tXpX)

            # NVFP4 epilogue: cvt_warp_fp16_to_fp4 on this thread's stored BF16 registers.
            # Per vector block b this thread holds columns b * cols_per_vb + t_col * 8 + [0, 8) as 4 bfloat2 (element
            # 4 * b + i of the uint32 view; element 2i in the low half). Lanes 2k and 2k + 1 form one 16-column block.
            # Rows are warp-uniform (threads_per_row % 32 == 0), so the full-mask shuffle below is safe in this branch.
            t_col = tidx % threads_per_row
            row = Int32(bidx) * Int32(rows_per_block) + tidx // threads_per_row
            if row < mQ.shape[0]:
                rU32 = cute.make_tensor(
                    cute.recast_ptr(tXrO.iterator, dtype=cutlass.Uint32),
                    cute.make_layout(cute.size(tXrO) // 2),
                )
                sf_scale = mG[0]
                rcp6 = rcp_approx_ftz(Float32(6.0))
                lane_leads_sf = (t_col % 2) == 0
                cols_per_vb = self.vec_size * self.threads_per_row
                row_q = mQ[row, None]
                row_s = mS[row, None]
                for b in cutlass.range_constexpr(self.num_vec_blocks):
                    v0 = rU32[4 * b + 0]
                    v1 = rU32[4 * b + 1]
                    v2 = rU32[4 * b + 2]
                    v3 = rU32[4 * b + 3]
                    local_max = bfloat2_hmax_reduce_to_f32(bfloat2_max_abs_4(v0, v1, v2, v3))
                    vec_max = fmax_f32(local_max, cute.arch.shuffle_sync_bfly(local_max, offset=1))
                    sf_u32, out_scale = _nvfp4_sf_and_output_scale(vec_max, sf_scale, rcp6)
                    packed = _bf16x8_scaled_to_e2m1x8(v0, v1, v2, v3, out_scale)
                    col = Int32(b * cols_per_vb) + t_col * Int32(self.vec_size)
                    st_global_u32(get_ptr_as_int64(row_q, col // Int32(2)), packed)
                    if lane_leads_sf:
                        row_s[col // Int32(SF_VEC)] = sf_u32.to(Uint8)

        if enable_pdl:
            cute.arch.griddepcontrol_launch_dependents()


class AddRMSNormNVFP4RowKernel(AddRMSNormNVFP4Kernel):
    """``AddRMSNormNVFP4Kernel`` launched one row per CTA, with the weight read before the PDL grid-dependency wait."""

    def __init__(
        self, dtype, H: int, weight_bias: float = 0.0, sm_version=None, rep3: bool = False
    ):
        super().__init__(dtype, H, weight_bias, sm_version, rep3=rep3)
        reshape_one_row_per_cta(self, None)

    @cute.kernel
    def kernel(
        self,
        mX: cute.Tensor,
        mR: cute.Tensor,
        mW: cute.Tensor,
        mC: cute.Tensor,
        mQ: cute.Tensor,
        mS: cute.Tensor,
        mG: cute.Tensor,
        M: Int64,
        eps: Float32,
        enable_pdl: cutlass.Constexpr[bool],
        tv_layout: cute.Layout,
        tiler_mn: cute.Shape,
    ):
        tidx, _, _ = cute.arch.thread_idx()
        bidx, _, _ = cute.arch.block_idx()

        H = self.H
        copy_bits = self.copy_bits
        threads_per_row = tv_layout.shape[0][0]
        rows_per_block = tiler_mn[0]
        warps_per_row = max(threads_per_row // 32, 1)
        cluster_y = cutlass.const_expr(0)

        smem = cutlass.utils.SmemAllocator()
        if cutlass.const_expr(self.use_async_copy):
            sX = smem.allocate_tensor(
                mX.element_type, cute.make_ordered_layout(tiler_mn, order=(1, 0)), byte_alignment=16
            )
            sR = smem.allocate_tensor(
                mR.element_type, cute.make_ordered_layout(tiler_mn, order=(1, 0)), byte_alignment=16
            )
        reduction_buffer = smem.allocate_tensor(
            Float32, cute.make_layout((rows_per_block, warps_per_row)), byte_alignment=4
        )
        mbar_ptr = None

        idX = cute.make_identity_tensor(mX.shape)
        gX = cute.local_tile(mX, tiler_mn, (bidx, cluster_y))
        gR = cute.local_tile(mR, tiler_mn, (bidx, cluster_y))
        cX = cute.local_tile(idX, tiler_mn, (bidx, cluster_y))
        mW_expanded_layout = cute.prepend(mW.layout, cute.make_layout((tiler_mn[0],), stride=(0,)))
        mW_2d = cute.make_tensor(mW.iterator, mW_expanded_layout)
        gW = cute.local_tile(mW_2d, tiler_mn, (0, cluster_y))

        copy_atom_sync = cute.make_copy_atom(
            cute.nvgpu.CopyUniversalOp(), mX.element_type, num_bits_per_copy=copy_bits
        )
        copy_atom_store = cute.make_copy_atom(
            cute.nvgpu.CopyUniversalOp(), mX.element_type, num_bits_per_copy=copy_bits
        )
        if cutlass.const_expr(self.use_async_copy):
            copy_atom_async = cute.make_copy_atom(
                cute.nvgpu.cpasync.CopyG2SOp(), mX.element_type, num_bits_per_copy=copy_bits
            )
            tiled_copy_load = cute.make_tiled_copy(copy_atom_async, tv_layout, tiler_mn)
        else:
            tiled_copy_load = cute.make_tiled_copy(copy_atom_sync, tv_layout, tiler_mn)
        tiled_copy_W = cute.make_tiled_copy(copy_atom_sync, tv_layout, tiler_mn)
        tiled_copy_store = cute.make_tiled_copy(copy_atom_store, tv_layout, tiler_mn)

        thr_copy_X = tiled_copy_load.get_slice(tidx)
        thr_copy_W = tiled_copy_W.get_slice(tidx)
        thr_copy_O = tiled_copy_store.get_slice(tidx)

        tXgX = thr_copy_X.partition_S(gX)
        tXcX = thr_copy_X.partition_S(cX)
        tXrX = cute.make_fragment_like(tXgX)
        tRgR = thr_copy_X.partition_S(gR)
        tRrR = cute.make_fragment_like(tRgR)
        if cutlass.const_expr(self.use_async_copy):
            tXsX = thr_copy_X.partition_D(sX)
            tRsR = thr_copy_X.partition_D(sR)
        tWgW = thr_copy_W.partition_S(gW)
        tWrW = cute.make_fragment_like(tWgW)
        tXrW = thr_copy_X.retile(tWrW)
        tXgO = thr_copy_O.partition_D(gX)
        tRgO = thr_copy_O.partition_D(gR)
        tXrO = cute.make_fragment_like(tXgO)

        tXpX = predicate_k(tXcX, limit=H)
        tWpW = predicate_k(thr_copy_W.partition_S(cX), limit=H)
        row_coord = tXcX[(0, 0), 0, 0]
        row_in_bounds = row_coord[0] < M

        # The weight is a model parameter (no predecessor writes it): read it before the grid-dependency wait.
        cute.copy(copy_atom_sync, tWgW, tWrW, pred=tWpW)
        if enable_pdl:
            cute.arch.griddepcontrol_wait()

        if cutlass.const_expr(self.use_async_copy):
            if row_in_bounds:
                cute.copy(copy_atom_async, tXgX, tXsX, pred=tXpX)
                cute.copy(copy_atom_async, tRgR, tRsR, pred=tXpX)
            cute.arch.cp_async_commit_group()
            cute.arch.cp_async_wait_group(0)
            cute.autovec_copy(tXsX, tXrX)
            cute.autovec_copy(tRsR, tRrR)
        else:
            tXrX.store(cute.zeros_like(tXrX, dtype=mX.element_type))
            tRrR.store(cute.zeros_like(tRrR, dtype=mR.element_type))
            if row_in_bounds:
                cute.copy(copy_atom_sync, tXgX, tXrX, pred=tXpX)
                cute.copy(copy_atom_sync, tRgR, tRrR, pred=tXpX)

        x_in = tXrX.load().to(Float32)
        r_in = tRrR.load().to(Float32)
        h = x_in + r_in
        tXrO.store(h.to(mR.element_type))
        if row_in_bounds:
            cute.copy(copy_atom_store, tXrO, tRgO, pred=tXpX)
        h_sq = h * h
        sum_sq = row_reduce_sum_multirow(h_sq, threads_per_row, reduction_buffer, mbar_ptr, 1)
        mean_sq = sum_sq / Float32(H)
        rstd = cute.math.rsqrt(mean_sq + eps, fastmath=True)
        cute.arch.barrier()

        w = tXrW.load().to(Float32)
        y = h * rstd * (w + Float32(self.weight_bias))
        tXrO.store(y.to(mX.element_type))
        if row_in_bounds:
            cute.copy(copy_atom_store, tXrO, tXgO, pred=tXpX)
            if cutlass.const_expr(self.rep3):
                for t in cutlass.range_constexpr(TERMS):
                    gC = cute.local_tile(mC, tiler_mn, (bidx, t))
                    cute.copy(copy_atom_store, tXrO, thr_copy_O.partition_D(gC), pred=tXpX)

            t_col = tidx % threads_per_row
            row = Int32(bidx) * Int32(rows_per_block) + tidx // threads_per_row
            if row < mQ.shape[0]:
                rU32 = cute.make_tensor(
                    cute.recast_ptr(tXrO.iterator, dtype=cutlass.Uint32),
                    cute.make_layout(cute.size(tXrO) // 2),
                )
                sf_scale = mG[0]
                rcp6 = rcp_approx_ftz(Float32(6.0))
                lane_leads_sf = (t_col % 2) == 0
                cols_per_vb = self.vec_size * self.threads_per_row
                row_q = mQ[row, None]
                row_s = mS[row, None]
                for b in cutlass.range_constexpr(self.num_vec_blocks):
                    v0 = rU32[4 * b + 0]
                    v1 = rU32[4 * b + 1]
                    v2 = rU32[4 * b + 2]
                    v3 = rU32[4 * b + 3]
                    local_max = bfloat2_hmax_reduce_to_f32(bfloat2_max_abs_4(v0, v1, v2, v3))
                    vec_max = fmax_f32(local_max, cute.arch.shuffle_sync_bfly(local_max, offset=1))
                    sf_u32, out_scale = _nvfp4_sf_and_output_scale(vec_max, sf_scale, rcp6)
                    packed = _bf16x8_scaled_to_e2m1x8(v0, v1, v2, v3, out_scale)
                    col = Int32(b * cols_per_vb) + t_col * Int32(self.vec_size)
                    st_global_u32(get_ptr_as_int64(row_q, col // Int32(2)), packed)
                    if lane_leads_sf:
                        row_s[col // Int32(SF_VEC)] = sf_u32.to(Uint8)

        if enable_pdl:
            cute.arch.griddepcontrol_launch_dependents()


@functools.cache
def _compiled(
    dtype_str: str,
    H: int,
    weight_bias: float,
    enable_pdl: bool,
    sm_version: int,
    rep3: bool,
    row_launch: bool,
):
    dtype = get_cutlass_dtype(dtype_str)
    cls = AddRMSNormNVFP4RowKernel if row_launch else AddRMSNormNVFP4Kernel
    k = cls(dtype, H, weight_bias, sm_version=sm_version, rep3=rep3)
    sym_m = cute.sym_int(64)
    sym_q = cute.sym_int(64)
    align = math.gcd(128, H * (dtype.width // 8))
    x_fake = cute.runtime.make_fake_compact_tensor(
        dtype, (sym_m, H), stride_order=(1, 0), assumed_align=align
    )
    r_fake = cute.runtime.make_fake_compact_tensor(
        dtype, (sym_m, H), stride_order=(1, 0), assumed_align=align
    )
    w_fake = cute.runtime.make_fake_compact_tensor(dtype, (H,), assumed_align=16)
    # Without rep3 the router buffer is unused; the caller passes the input itself (same rows) in its place.
    c_fake = cute.runtime.make_fake_compact_tensor(
        dtype, (sym_m, (TERMS if rep3 else 1) * H), stride_order=(1, 0), assumed_align=align
    )
    q_fake = cute.runtime.make_fake_compact_tensor(
        cutlass.Uint8, (sym_q, H // 2), stride_order=(1, 0), assumed_align=16
    )
    s_fake = cute.runtime.make_fake_compact_tensor(
        cutlass.Uint8, (sym_q, H // SF_VEC), stride_order=(1, 0), assumed_align=16
    )
    g_fake = cute.runtime.make_fake_compact_tensor(Float32, (1,), assumed_align=4)
    stream_fake = cute.runtime.make_fake_stream(use_tvm_ffi_env_stream=True)
    return cute.compile(
        k,
        x_fake,
        r_fake,
        w_fake,
        c_fake,
        q_fake,
        s_fake,
        g_fake,
        Int64(1),
        Float32(1e-6),
        enable_pdl,
        stream_fake,
        options="--enable-tvm-ffi",
    )


def compile_for(
    device: torch.device, dtype: torch.dtype, hidden_size: int, enable_pdl: bool
) -> None:
    """Compile both launch shapes, with and without the router operand, for ``device`` now (outside any capture)."""
    for rep3 in (False, True):
        for row_launch in (False, True):
            _compiled(
                _torch_dtype_to_str(dtype),
                hidden_size,
                0.0,
                bool(enable_pdl),
                get_sm_version(device),
                rep3,
                row_launch,
            )


def output_views_ok(q: torch.Tensor, s: torch.Tensor, rows: int, hidden: int) -> bool:
    """Whether (q, s) can take the NVFP4 output of ``rows`` rows: row-major uint8, 16-byte aligned."""
    return (
        q.dtype == torch.uint8
        and s.dtype == torch.uint8
        and q.dim() == 2
        and s.dim() == 2
        and q.shape == (rows, hidden // 2)
        and s.shape == (rows, hidden // SF_VEC)
        and q.stride() == (hidden // 2, 1)
        and s.stride() == (hidden // SF_VEC, 1)
        and q.data_ptr() % 16 == 0
        and s.data_ptr() % 16 == 0
    )


def add_rmsnorm_nvfp4(
    input: torch.Tensor,
    residual: torch.Tensor,
    weight: torch.Tensor,
    eps: float,
    global_scale: torch.Tensor,
    *,
    rep3: bool = False,
    out_q: Optional[torch.Tensor] = None,
    out_s: Optional[torch.Tensor] = None,
    enable_pdl: bool = False,
) -> Tuple[torch.Tensor, torch.Tensor, Optional[torch.Tensor]]:
    """In place: residual += input; input = RMSNorm(residual) * weight (FlashInfer bitwise). Also writes the NVFP4
    quantization of the first ``out_q.shape[0]`` rows of the new input, bitwise
    ``fp4_quantize(input, global_scale, 16, False, False)`` (values [rows, H/2], linear E4M3 scales [rows, H/16]),
    into ``out_q`` / ``out_s`` (fresh [M, ...] tensors when None).

    Returns (values, scales, cat([input] * 3) or None)."""
    M, H = input.shape
    if out_q is None:
        out_q = torch.empty((M, H // 2), dtype=torch.uint8, device=input.device)
        out_s = torch.empty((M, H // SF_VEC), dtype=torch.uint8, device=input.device)
    cat = torch.empty((M, TERMS * H), dtype=input.dtype, device=input.device) if rep3 else None
    kern = _compiled(
        _torch_dtype_to_str(input.dtype),
        H,
        0.0,
        bool(enable_pdl),
        get_sm_version(input.device),
        bool(rep3),
        M <= ROW_LAUNCH_MAX_ROWS,
    )
    kern(
        input,
        residual,
        weight,
        cat if rep3 else input,
        out_q,
        out_s,
        global_scale.reshape(1),
        M,
        eps,
    )
    return out_q, out_s, cat
