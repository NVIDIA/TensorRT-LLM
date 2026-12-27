# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-FileCopyrightText: Copyright (c) 2023-2026 by FlashInfer team.
# SPDX-License-Identifier: Apache-2.0
#
# The fused add + RMSNorm kernel bodies below are derived from FlashInfer
# (https://github.com/flashinfer-ai/flashinfer, flashinfer/norm/kernels/fused_add_rmsnorm.py), licensed under the
# Apache License, Version 2.0 (http://www.apache.org/licenses/LICENSE-2.0).
"""The launch shapes at which the decode step runs the three fused add + RMSNorm + quantize kernels, bitwise identical
to the parent kernels.

Parent kernels (one CTA of 128 threads = 2 rows x 64 threads, each thread 12 vectors of 8 BF16 at H 6144):
  * `solopt_norm_mxfp8.FusedAddRMSNormMXFP8Kernel`  (layer-boundary norm -> the next qkv_proj's MXFP8 input);
  * `m31_gen_fuse.FusedAdd3RMSNormMXFP8Kernel`     (the same with the MoE shared + routed add);
  * `solopt_norm_nvfp4.FusedAddRMSNormNVFP4Kernel` (pre-MoE norm -> the MegaMoE NVFP4 input and the router's
    replicated operand).
The variants change only how the same per-thread work is launched and when the weight is read:
  1. one row per CTA (64-thread CTAs: twice the CTAs, half the bytes per SM), the row's 64 threads and their columns
     unchanged (FlashInfer's tv layout maps thread t of a row to the same columns for any rows-per-CTA);
  2. the RMSNorm weight (a model parameter no predecessor writes) is read before the PDL grid-dependency wait;
  3. cp.async staging of X / R: the parent's choice for the MXFP8 and NVFP4 kernels, off for the add3 kernel; the NVFP4
     kernel keeps the parent launch above `NV_MAX_ROWS` rows;
  4. MXFP8 kernels only: the pad CTAs (zero scales of SF rows [M, padded_M)) cover num_threads / 8 rows each.
Every arithmetic operation, its order, the row reduction tree (per-thread reduce, 32-lane butterfly, per-row warp order
through shared memory), the rsqrt and the quantization epilogues are the parent kernels' code, so every output byte
(normed BF16, residual, router cat, E4M3 / E2M1 codes, scale bytes incl. pad rows) is identical.

Early release: the two MXFP8 kernels release their dependent launch right after their grid-dependency wait, instead of
at their end, when the `consumer` runs its offered input on the pinned weight-first GEMM at a row count that GEMM lists
(`solopt_mxfp8_pins.offered_input_early_producer`). That GEMM streams its weight into L2 while this kernel still runs.
The NVFP4 kernel releases early when its caller asks, for the staged router chain. A dependent's griddepcontrol.wait
still waits for this grid to complete, so every byte it reads is unchanged.

Without the router's replicated input, the NVFP4 kernel runs `NV_THREADS` threads per row (one row per CTA) at up to
`NV_MAX_ROWS` rows, each thread owning the 8-column vectors t, t + N, .... The sum of squares stays FlashInfer's: the h
values go through shared memory and the first 64 threads reduce FlashInfer's per-thread column sets with the same
`row_reduce_sum_multirow`. A 16-column NVFP4 block is two adjacent vectors, held by lanes t and t ^ 1. Calls with the
router's replicated input keep the 64-thread launch.
"""

import functools
import math

import cutlass
import cutlass.cute as cute
import torch
from cutlass import Float32, Int32, Int64, Uint8
from flashinfer.cute_dsl.fp4_common import fmax_f32, rcp_approx_ftz, st_global_u32, st_global_u64
from flashinfer.norm.utils import (
    _torch_dtype_to_str,
    get_cutlass_dtype,
    get_ptr_as_int64,
    get_sm_version,
    predicate_k,
    row_reduce_sum_multirow,
)
from flashinfer.quantization.quantization_cute_dsl_utils import (
    INV_FLOAT8_E4M3_MAX,
    bfloat2_hmax_reduce_to_f32,
    bfloat2_max_abs_4,
    bfloat2x4_to_fp8x8_packed,
    compute_sf_index_swizzled_128x4_gpu,
    float_to_ue8m0_fast,
    reduce_max_4threads,
    ue8m0_to_inv_scale_fast,
)

from . import m31_gen_fuse as _gf
from . import solopt_mxfp8_pins as _pins
from . import solopt_norm_mxfp8 as _snm
from . import solopt_norm_nvfp4 as _snn

ROWS_PER_CTA = 1
# cp.async staging of X / R per kernel: None keeps the parent kernel's choice.
ASYNC_MX = None
ASYNC_ADD3 = False
ASYNC_NV = None
# The NVFP4 + router-cat kernel writes about 63 KB per row; above this many rows one row per CTA no longer helps, so
# larger calls keep the parent launch (the same bytes either way).
NV_MAX_ROWS = 144
# Threads per row of the NVFP4 kernel's wide launch (module docstring).
NV_THREADS = 256

_MXBase = _snm.FusedAddRMSNormMXFP8Kernel
_Add3Base = _gf.FusedAdd3RMSNormMXFP8Kernel
_NVBase = _snn.FusedAddRMSNormNVFP4Kernel


def _reshape(k, rpb: int, use_async):
    """Rows per CTA and cp.async staging only; FlashInfer's column map per thread does not depend on either."""
    if rpb not in (1, 2) or k.threads_per_row != 64 or k.cluster_n != 1:
        raise ValueError(
            f"D16P norm: unsupported shape rpb {rpb} threads_per_row {k.threads_per_row}"
        )
    k.rows_per_block = rpb
    k.num_threads = k.threads_per_row * rpb
    if use_async is not None:
        k.use_async_copy = bool(use_async)
    k.pad_rows = k.num_threads // 8


class D16PFusedAddRMSNormMXFP8Kernel(_MXBase):
    """solopt_norm_mxfp8.FusedAddRMSNormMXFP8Kernel with the launch shape of this module (see its docstring)."""

    def __init__(
        self,
        dtype,
        H: int,
        weight_bias: float = 0.0,
        sm_version=None,
        rpb: int = 1,
        use_async=None,
        early_launch: bool = False,
    ):
        super().__init__(dtype, H, weight_bias, sm_version)
        _reshape(self, rpb, use_async)
        self.early_launch = bool(early_launch)

    @cute.kernel
    def kernel(
        self,
        mX: cute.Tensor,
        mR: cute.Tensor,
        mW: cute.Tensor,
        mQ: cute.Tensor,
        mS: cute.Tensor,
        M: Int64,
        M32: Int32,
        padded_M: Int32,
        n_data: Int32,
        eps: Float32,
        enable_pdl: cutlass.Constexpr[bool],
        tv_layout: cute.Layout,
        tiler_mn: cute.Shape,
    ):
        tidx, _, _ = cute.arch.thread_idx()
        bidx, _, _ = cute.arch.block_idx()

        H = self.H
        weight_bias = self.weight_bias
        copy_bits = self.copy_bits
        threads_per_row = tv_layout.shape[0][0]
        rows_per_block = tiler_mn[0]
        warps_per_row = max(threads_per_row // 32, 1)
        cluster_y = cutlass.const_expr(0)

        if Int32(bidx) < n_data:
            smem = cutlass.utils.SmemAllocator()
            if cutlass.const_expr(self.use_async_copy):
                sX = smem.allocate_tensor(
                    mX.element_type,
                    cute.make_ordered_layout(tiler_mn, order=(1, 0)),
                    byte_alignment=16,
                )
                sR = smem.allocate_tensor(
                    mR.element_type,
                    cute.make_ordered_layout(tiler_mn, order=(1, 0)),
                    byte_alignment=16,
                )
            reduction_buffer = smem.allocate_tensor(
                Float32, cute.make_layout((rows_per_block, warps_per_row)), byte_alignment=4
            )
            mbar_ptr = None

            idX = cute.make_identity_tensor(mX.shape)
            gX = cute.local_tile(mX, tiler_mn, (bidx, cluster_y))
            gR = cute.local_tile(mR, tiler_mn, (bidx, cluster_y))
            cX = cute.local_tile(idX, tiler_mn, (bidx, cluster_y))
            mW_expanded_layout = cute.prepend(
                mW.layout, cute.make_layout((tiler_mn[0],), stride=(0,))
            )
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

            # No predecessor writes the weight: read it before the grid-dependency wait.
            cute.copy(copy_atom_sync, tWgW, tWrW, pred=tWpW)
            if enable_pdl:
                cute.arch.griddepcontrol_wait()
                if cutlass.const_expr(self.early_launch):
                    # A dependent's griddepcontrol.wait still waits for this grid to complete.
                    cute.arch.griddepcontrol_launch_dependents()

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

            # ===== from here on: the parent kernel's arithmetic, unchanged =====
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
            y = h * rstd * (w + Float32(weight_bias))
            tXrO.store(y.to(mX.element_type))
            if row_in_bounds:
                cute.copy(copy_atom_store, tXrO, tXgO, pred=tXpX)

            t_col = tidx % threads_per_row
            t_row = tidx // threads_per_row
            row = Int32(bidx) * Int32(rows_per_block) + t_row
            lane_leads_sf = (t_col % 4) == 0
            cols_per_vb = self.vec_size * self.threads_per_row
            rU32 = cute.make_tensor(
                cute.recast_ptr(tXrO.iterator, dtype=cutlass.Uint32),
                cute.make_layout(cute.size(tXrO) // 2),
            )
            if row_in_bounds:
                row_q = mQ[row, None]
                nvb = self.num_vec_blocks
                vals = []
                lmax = []
                for b in cutlass.range_constexpr(nvb):
                    v = (rU32[4 * b + 0], rU32[4 * b + 1], rU32[4 * b + 2], rU32[4 * b + 3])
                    vals.append(v)
                    lmax.append(
                        bfloat2_hmax_reduce_to_f32(bfloat2_max_abs_4(v[0], v[1], v[2], v[3]))
                    )
                gmax = []
                for b in cutlass.range_constexpr(nvb):
                    gmax.append(reduce_max_4threads(lmax[b]))
                for b in cutlass.range_constexpr(nvb):
                    col = Int32(b * cols_per_vb) + t_col * Int32(self.vec_size)
                    scale_u32 = float_to_ue8m0_fast(gmax[b] * Float32(INV_FLOAT8_E4M3_MAX))
                    inv_scale = ue8m0_to_inv_scale_fast(scale_u32)
                    v = vals[b]
                    packed = bfloat2x4_to_fp8x8_packed(v[0], v[1], v[2], v[3], inv_scale)
                    st_global_u64(get_ptr_as_int64(row_q, col), packed)
                    if lane_leads_sf:
                        sf_off = compute_sf_index_swizzled_128x4_gpu(
                            row, col // Int32(_snm.SF_VEC), Int32(self.padded_sf_cols)
                        )
                        mS[sf_off] = scale_u32.to(Uint8)
        else:
            if enable_pdl:
                cute.arch.griddepcontrol_wait()
                if cutlass.const_expr(self.early_launch):
                    cute.arch.griddepcontrol_launch_dependents()
            # Pad rows [M, padded_M) of the 128-row SF block: zero scales, num_threads / 8 rows per CTA.
            pad_cta = Int32(bidx) - n_data
            prow = M32 + pad_cta * Int32(self.pad_rows) + tidx // 8
            if prow < padded_M:
                for j in cutlass.range_constexpr(self.padded_sf_cols // 8):
                    sf_col = (tidx % 8) * Int32(self.padded_sf_cols // 8) + j
                    mS[
                        compute_sf_index_swizzled_128x4_gpu(
                            prow, sf_col, Int32(self.padded_sf_cols)
                        )
                    ] = Uint8(0)

        if enable_pdl:
            cute.arch.griddepcontrol_launch_dependents()


D16PFusedAddRMSNormMXFP8Kernel.kernel.set_name_prefix(
    D16PFusedAddRMSNormMXFP8Kernel.__name__,
    remove_cutlass_symbol=True,
    keep_mangled_name=False,
)


class D16PFusedAdd3RMSNormMXFP8Kernel(_Add3Base):
    """m31_gen_fuse.FusedAdd3RMSNormMXFP8Kernel with the launch shape of this module (see its docstring)."""

    def __init__(
        self,
        dtype,
        H: int,
        weight_bias: float = 0.0,
        sm_version=None,
        rpb: int = 1,
        use_async=None,
        early_launch: bool = False,
    ):
        super().__init__(dtype, H, weight_bias, sm_version)
        _reshape(self, rpb, use_async)
        self.early_launch = bool(early_launch)

    @cute.kernel
    def kernel3(
        self,
        mX: cute.Tensor,
        mA: cute.Tensor,
        mR: cute.Tensor,
        mW: cute.Tensor,
        mQ: cute.Tensor,
        mS: cute.Tensor,
        M: Int64,
        M32: Int32,
        padded_M: Int32,
        n_data: Int32,
        eps: Float32,
        enable_pdl: cutlass.Constexpr[bool],
        tv_layout: cute.Layout,
        tiler_mn: cute.Shape,
    ):
        tidx, _, _ = cute.arch.thread_idx()
        bidx, _, _ = cute.arch.block_idx()

        H = self.H
        weight_bias = self.weight_bias
        copy_bits = self.copy_bits
        threads_per_row = tv_layout.shape[0][0]
        rows_per_block = tiler_mn[0]
        warps_per_row = max(threads_per_row // 32, 1)
        cluster_y = cutlass.const_expr(0)

        if Int32(bidx) < n_data:
            smem = cutlass.utils.SmemAllocator()
            if cutlass.const_expr(self.use_async_copy):
                sX = smem.allocate_tensor(
                    mX.element_type,
                    cute.make_ordered_layout(tiler_mn, order=(1, 0)),
                    byte_alignment=16,
                )
                sR = smem.allocate_tensor(
                    mR.element_type,
                    cute.make_ordered_layout(tiler_mn, order=(1, 0)),
                    byte_alignment=16,
                )
            reduction_buffer = smem.allocate_tensor(
                Float32, cute.make_layout((rows_per_block, warps_per_row)), byte_alignment=4
            )
            mbar_ptr = None

            idX = cute.make_identity_tensor(mX.shape)
            gX = cute.local_tile(mX, tiler_mn, (bidx, cluster_y))
            gA = cute.local_tile(mA, tiler_mn, (bidx, cluster_y))
            gR = cute.local_tile(mR, tiler_mn, (bidx, cluster_y))
            cX = cute.local_tile(idX, tiler_mn, (bidx, cluster_y))
            mW_expanded_layout = cute.prepend(
                mW.layout, cute.make_layout((tiler_mn[0],), stride=(0,))
            )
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
            tiled_copy_A = cute.make_tiled_copy(copy_atom_sync, tv_layout, tiler_mn)
            tiled_copy_W = cute.make_tiled_copy(copy_atom_sync, tv_layout, tiler_mn)
            tiled_copy_store = cute.make_tiled_copy(copy_atom_store, tv_layout, tiler_mn)

            thr_copy_X = tiled_copy_load.get_slice(tidx)
            thr_copy_A = tiled_copy_A.get_slice(tidx)
            thr_copy_W = tiled_copy_W.get_slice(tidx)
            thr_copy_O = tiled_copy_store.get_slice(tidx)

            tXgX = thr_copy_X.partition_S(gX)
            tXcX = thr_copy_X.partition_S(cX)
            tXrX = cute.make_fragment_like(tXgX)
            tAgA = thr_copy_A.partition_S(gA)
            tArA = cute.make_fragment_like(tAgA)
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
            tApA = predicate_k(thr_copy_A.partition_S(cX), limit=H)
            tWpW = predicate_k(thr_copy_W.partition_S(cX), limit=H)
            row_coord = tXcX[(0, 0), 0, 0]
            row_in_bounds = row_coord[0] < M

            # No predecessor writes the weight: read it before the grid-dependency wait.
            cute.copy(copy_atom_sync, tWgW, tWrW, pred=tWpW)
            if enable_pdl:
                cute.arch.griddepcontrol_wait()
                if cutlass.const_expr(self.early_launch):
                    # A dependent's griddepcontrol.wait still waits for this grid to complete.
                    cute.arch.griddepcontrol_launch_dependents()

            tArA.store(cute.zeros_like(tArA, dtype=mA.element_type))
            if cutlass.const_expr(self.use_async_copy):
                if row_in_bounds:
                    cute.copy(copy_atom_async, tXgX, tXsX, pred=tXpX)
                    cute.copy(copy_atom_async, tRgR, tRsR, pred=tXpX)
                cute.arch.cp_async_commit_group()
                if row_in_bounds:
                    cute.copy(copy_atom_sync, tAgA, tArA, pred=tApA)
                cute.arch.cp_async_wait_group(0)
                cute.autovec_copy(tXsX, tXrX)
                cute.autovec_copy(tRsR, tRrR)
            else:
                tXrX.store(cute.zeros_like(tXrX, dtype=mX.element_type))
                tRrR.store(cute.zeros_like(tRrR, dtype=mR.element_type))
                if row_in_bounds:
                    cute.copy(copy_atom_sync, tXgX, tXrX, pred=tXpX)
                    cute.copy(copy_atom_sync, tAgA, tArA, pred=tApA)
                    cute.copy(copy_atom_sync, tRgR, tRrR, pred=tXpX)

            # ===== from here on: the parent kernel's arithmetic, unchanged =====
            xa = tXrX.load().to(Float32) + tArA.load().to(Float32)
            tXrX.store(xa.to(mX.element_type))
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
            y = h * rstd * (w + Float32(weight_bias))
            tXrO.store(y.to(mX.element_type))
            if row_in_bounds:
                cute.copy(copy_atom_store, tXrO, tXgO, pred=tXpX)

            t_col = tidx % threads_per_row
            t_row = tidx // threads_per_row
            row = Int32(bidx) * Int32(rows_per_block) + t_row
            lane_leads_sf = (t_col % 4) == 0
            cols_per_vb = self.vec_size * self.threads_per_row
            rU32 = cute.make_tensor(
                cute.recast_ptr(tXrO.iterator, dtype=cutlass.Uint32),
                cute.make_layout(cute.size(tXrO) // 2),
            )
            if row_in_bounds:
                row_q = mQ[row, None]
                nvb = self.num_vec_blocks
                vals = []
                lmax = []
                for b in cutlass.range_constexpr(nvb):
                    v = (rU32[4 * b + 0], rU32[4 * b + 1], rU32[4 * b + 2], rU32[4 * b + 3])
                    vals.append(v)
                    lmax.append(
                        bfloat2_hmax_reduce_to_f32(bfloat2_max_abs_4(v[0], v[1], v[2], v[3]))
                    )
                gmax = []
                for b in cutlass.range_constexpr(nvb):
                    gmax.append(reduce_max_4threads(lmax[b]))
                for b in cutlass.range_constexpr(nvb):
                    col = Int32(b * cols_per_vb) + t_col * Int32(self.vec_size)
                    scale_u32 = float_to_ue8m0_fast(gmax[b] * Float32(INV_FLOAT8_E4M3_MAX))
                    inv_scale = ue8m0_to_inv_scale_fast(scale_u32)
                    v = vals[b]
                    packed = bfloat2x4_to_fp8x8_packed(v[0], v[1], v[2], v[3], inv_scale)
                    st_global_u64(get_ptr_as_int64(row_q, col), packed)
                    if lane_leads_sf:
                        sf_off = compute_sf_index_swizzled_128x4_gpu(
                            row, col // Int32(_snm.SF_VEC), Int32(self.padded_sf_cols)
                        )
                        mS[sf_off] = scale_u32.to(Uint8)
        else:
            if enable_pdl:
                cute.arch.griddepcontrol_wait()
                if cutlass.const_expr(self.early_launch):
                    cute.arch.griddepcontrol_launch_dependents()
            pad_cta = Int32(bidx) - n_data
            prow = M32 + pad_cta * Int32(self.pad_rows) + tidx // 8
            if prow < padded_M:
                for j in cutlass.range_constexpr(self.padded_sf_cols // 8):
                    sf_col = (tidx % 8) * Int32(self.padded_sf_cols // 8) + j
                    mS[
                        compute_sf_index_swizzled_128x4_gpu(
                            prow, sf_col, Int32(self.padded_sf_cols)
                        )
                    ] = Uint8(0)

        if enable_pdl:
            cute.arch.griddepcontrol_launch_dependents()


D16PFusedAdd3RMSNormMXFP8Kernel.kernel3.set_name_prefix(
    D16PFusedAdd3RMSNormMXFP8Kernel.__name__,
    remove_cutlass_symbol=True,
    keep_mangled_name=False,
)


class D16PFusedAddRMSNormNVFP4Kernel(_NVBase):
    """solopt_norm_nvfp4.FusedAddRMSNormNVFP4Kernel with the launch shape of this module (see its docstring)."""

    def __init__(
        self,
        dtype,
        H: int,
        weight_bias: float = 0.0,
        sm_version=None,
        rep3: bool = False,
        rpb: int = 1,
        use_async=None,
        early_launch: bool = False,
    ):
        super().__init__(dtype, H, weight_bias, sm_version, rep3=rep3)
        _reshape(self, rpb, use_async)
        self.early_launch = bool(early_launch)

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

        # No predecessor writes the weight: read it before the grid-dependency wait.
        cute.copy(copy_atom_sync, tWgW, tWrW, pred=tWpW)
        if enable_pdl:
            cute.arch.griddepcontrol_wait()
            if cutlass.const_expr(self.early_launch):
                # A dependent's griddepcontrol.wait still waits for this grid to complete.
                cute.arch.griddepcontrol_launch_dependents()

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

        # ===== from here on: the parent kernel's arithmetic, unchanged =====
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
                for t in cutlass.range_constexpr(_snn.TERMS):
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
                    sf_u32, out_scale = _snn._nvfp4_sf_and_output_scale(vec_max, sf_scale, rcp6)
                    packed = _snn._bf16x8_scaled_to_e2m1x8(v0, v1, v2, v3, out_scale)
                    col = Int32(b * cols_per_vb) + t_col * Int32(self.vec_size)
                    st_global_u32(get_ptr_as_int64(row_q, col // Int32(2)), packed)
                    if lane_leads_sf:
                        row_s[col // Int32(_snn.SF_VEC)] = sf_u32.to(Uint8)

        if enable_pdl:
            cute.arch.griddepcontrol_launch_dependents()


D16PFusedAddRMSNormNVFP4Kernel.kernel.set_name_prefix(
    D16PFusedAddRMSNormNVFP4Kernel.__name__,
    remove_cutlass_symbol=True,
    keep_mangled_name=False,
)


def _aligned(tensor, byte_alignment: int):
    """`tensor` with its pointer's alignment asserted (16 B for whole 8-element BF16 vectors)."""
    pointer = tensor.iterator
    return cute.make_tensor(
        cute.make_ptr(
            pointer.dtype, pointer.toint(), pointer.memspace, assumed_align=byte_alignment
        ),
        tensor.layout,
    )


class D16PWideAddRMSNormNVFP4Kernel(_NVBase):
    """The NVFP4 norm without the router's replicated input, with `threads` threads per row and one row per CTA
    (module docstring). The parent's geometry is FlashInfer's for this H and only reproduces its row reduction."""

    def __init__(
        self,
        dtype,
        H: int,
        weight_bias: float = 0.0,
        sm_version=None,
        threads: int = 256,
        early_launch: bool = False,
    ):
        super().__init__(dtype, H, weight_bias, sm_version, rep3=False)
        num_vectors = H // self.vec_size
        if (
            self.cluster_n != 1
            or self.threads_per_row * self.num_vec_blocks * self.vec_size != H
            or threads % 32 != 0
            or threads < self.threads_per_row
            or num_vectors % threads != 0
        ):
            raise ValueError(
                f"D16P wide NVFP4 norm: {threads} threads do not tile H {H} (FlashInfer threads_per_row "
                f"{self.threads_per_row}, vec_size {self.vec_size}, num_vec_blocks {self.num_vec_blocks})"
            )
        self.wide_threads = threads
        self.wide_vectors = num_vectors // threads
        self.early_launch = bool(early_launch)

    def _wide_smem_bytes(self) -> int:
        return self.H * 4 + self.warps_per_row * 4 + 16

    @cute.jit
    def __call__(
        self,
        mX: cute.Tensor,
        mR: cute.Tensor,
        mW: cute.Tensor,
        mQ: cute.Tensor,
        mS: cute.Tensor,
        mG: cute.Tensor,
        M: Int64,
        eps: Float32,
        enable_pdl: cutlass.Constexpr[bool],
        stream,
    ):
        self.kernel_wide(mX, mR, mW, mQ, mS, mG, eps, enable_pdl).launch(
            grid=[M, 1, 1],
            block=[self.wide_threads, 1, 1],
            smem=self._wide_smem_bytes(),
            stream=stream,
            use_pdl=enable_pdl,
        )

    @cute.kernel
    def kernel_wide(
        self,
        mX: cute.Tensor,
        mR: cute.Tensor,
        mW: cute.Tensor,
        mQ: cute.Tensor,
        mS: cute.Tensor,
        mG: cute.Tensor,
        eps: Float32,
        enable_pdl: cutlass.Constexpr[bool],
    ):
        tidx, _, _ = cute.arch.thread_idx()
        row, _, _ = cute.arch.block_idx()
        warp_idx = cute.arch.warp_idx()

        H = self.H
        vec: cutlass.Constexpr[int] = self.vec_size
        num_threads: cutlass.Constexpr[int] = self.wide_threads
        vectors_per_thread: cutlass.Constexpr[int] = self.wide_vectors
        ref_threads_per_row: cutlass.Constexpr[int] = self.threads_per_row
        ref_warps_per_row: cutlass.Constexpr[int] = self.warps_per_row
        ref_vec_blocks: cutlass.Constexpr[int] = self.num_vec_blocks

        smem = cutlass.utils.SmemAllocator()
        sH = smem.allocate_tensor(Float32, cute.make_layout((H,)), byte_alignment=16)
        reduction_buffer = smem.allocate_tensor(
            Float32, cute.make_layout((1, ref_warps_per_row)), byte_alignment=4
        )
        sRstd = smem.allocate_tensor(Float32, cute.make_layout((1,)), byte_alignment=4)
        vH = cute.zipped_divide(sH, (vec,))

        bf16_atom = cute.make_copy_atom(
            cute.nvgpu.CopyUniversalOp(), mX.element_type, num_bits_per_copy=self.copy_bits
        )
        vec_bytes = self.copy_bits // 8
        gW = cute.zipped_divide(mW, (vec,))
        gX = cute.zipped_divide(mX[row, None], (vec,))
        gR = cute.zipped_divide(mR[row, None], (vec,))

        # No predecessor writes the weight: read it before the grid-dependency wait.
        w_vec = cute.make_rmem_tensor((vec, vectors_per_thread), mW.element_type)
        for i in cutlass.range_constexpr(vectors_per_thread):
            v = tidx + i * num_threads
            cute.copy(bf16_atom, _aligned(gW[(None,), v], vec_bytes), w_vec[None, i])
        if enable_pdl:
            cute.arch.griddepcontrol_wait()
            if cutlass.const_expr(self.early_launch):
                # A dependent's griddepcontrol.wait still waits for this grid to complete.
                cute.arch.griddepcontrol_launch_dependents()

        x_vec = cute.make_rmem_tensor((vec, vectors_per_thread), mX.element_type)
        r_vec = cute.make_rmem_tensor((vec, vectors_per_thread), mR.element_type)
        for i in cutlass.range_constexpr(vectors_per_thread):
            v = tidx + i * num_threads
            cute.copy(bf16_atom, _aligned(gX[(None,), v], vec_bytes), x_vec[None, i])
            cute.copy(bf16_atom, _aligned(gR[(None,), v], vec_bytes), r_vec[None, i])

        # FusedAddRMSNormKernel: h = input + residual in FP32; the residual keeps bf16(h).
        h_vec = cute.make_rmem_tensor((vec, vectors_per_thread), Float32)
        for i in cutlass.range_constexpr(vectors_per_thread):
            v = tidx + i * num_threads
            h = x_vec[None, i].load().to(Float32) + r_vec[None, i].load().to(Float32)
            h_vec[None, i].store(h)
            residual_out = cute.make_rmem_tensor((vec,), mR.element_type)
            residual_out.store(h.to(mR.element_type))
            cute.copy(bf16_atom, residual_out, _aligned(gR[(None,), v], vec_bytes))
            cute.autovec_copy(h_vec[None, i], vH[(None,), v])

        cute.arch.barrier()

        # The sum of squares as FusedAddRMSNormKernel computes it: thread t of the first ref_threads_per_row threads
        # holds FlashInfer thread t's columns (vectors t, t + ref_threads_per_row, ...), vector blocks in order.
        if warp_idx < ref_warps_per_row:
            fragment = cute.make_rmem_tensor((vec, ref_vec_blocks), Float32)
            for b in cutlass.range_constexpr(ref_vec_blocks):
                cute.autovec_copy(vH[(None,), tidx + b * ref_threads_per_row], fragment[None, b])
            h_rows = fragment.load()
            h_sq = h_rows * h_rows
            sum_sq = row_reduce_sum_multirow(h_sq, ref_threads_per_row, reduction_buffer, None, 1)
            mean_sq = sum_sq / Float32(H)
            rstd = cute.math.rsqrt(mean_sq + eps, fastmath=True)
            if tidx == 0:
                sRstd[0] = rstd
        else:
            if cutlass.const_expr(ref_warps_per_row > 1):
                # The reduction's block barrier (a one-warp reduction has none).
                cute.arch.barrier()

        cute.arch.barrier()
        rstd = sRstd[0]

        row_q = mQ[row, None]
        row_s = mS[row, None]
        sf_scale = mG[0]
        rcp6 = rcp_approx_ftz(Float32(6.0))
        lane_leads_sf = (tidx % 2) == 0
        for i in cutlass.range_constexpr(vectors_per_thread):
            v = tidx + i * num_threads
            w = w_vec[None, i].load().to(Float32)
            y = h_vec[None, i].load() * rstd * (w + Float32(self.weight_bias))
            out = cute.make_rmem_tensor((vec,), mX.element_type)
            out.store(y.to(mX.element_type))
            cute.copy(bf16_atom, out, _aligned(gX[(None,), v], vec_bytes))
            if row < mQ.shape[0]:
                # The NVFP4 epilogue: a 16-column block is vectors 2j and 2j + 1, i.e. lanes t and t ^ 1.
                rU32 = cute.make_tensor(
                    cute.recast_ptr(out.iterator, dtype=cutlass.Uint32), cute.make_layout(vec // 2)
                )
                v0 = rU32[0]
                v1 = rU32[1]
                v2 = rU32[2]
                v3 = rU32[3]
                local_max = bfloat2_hmax_reduce_to_f32(bfloat2_max_abs_4(v0, v1, v2, v3))
                vec_max = fmax_f32(local_max, cute.arch.shuffle_sync_bfly(local_max, offset=1))
                sf_u32, out_scale = _snn._nvfp4_sf_and_output_scale(vec_max, sf_scale, rcp6)
                packed = _snn._bf16x8_scaled_to_e2m1x8(v0, v1, v2, v3, out_scale)
                col = v * Int32(vec)
                st_global_u32(get_ptr_as_int64(row_q, col // Int32(2)), packed)
                if lane_leads_sf:
                    row_s[col // Int32(_snn.SF_VEC)] = sf_u32.to(Uint8)

        if enable_pdl:
            cute.arch.griddepcontrol_launch_dependents()


D16PWideAddRMSNormNVFP4Kernel.kernel_wide.set_name_prefix(
    D16PWideAddRMSNormNVFP4Kernel.__name__,
    remove_cutlass_symbol=True,
    keep_mangled_name=False,
)


# ---------------------------------------------------------------------------------------------------------------------
# Host wrappers: the parents' signatures and outputs.
# ---------------------------------------------------------------------------------------------------------------------
def _fake_mx(dtype, H, add3):
    sym_m = cute.sym_int(64)
    sym_s = cute.sym_int()
    align = math.gcd(128, H * (dtype.width // 8))

    def mk():
        return cute.runtime.make_fake_compact_tensor(
            dtype, (sym_m, H), stride_order=(1, 0), assumed_align=align
        )

    w = cute.runtime.make_fake_compact_tensor(dtype, (H,), assumed_align=16)
    q = cute.runtime.make_fake_compact_tensor(
        cutlass.Float8E4M3FN, (sym_m, H), stride_order=(1, 0), assumed_align=16
    )
    s = cute.runtime.make_fake_compact_tensor(cutlass.Uint8, (sym_s,), assumed_align=16)
    return [mk()] + ([mk()] if add3 else []) + [mk(), w, q, s]


@functools.cache
def _compiled_mx(
    dtype_str: str,
    H: int,
    weight_bias: float,
    enable_pdl: bool,
    sm_version: int,
    add3: bool,
    rpb: int,
    use_async,
    early_launch: bool = False,
):
    dtype = get_cutlass_dtype(dtype_str)
    cls = D16PFusedAdd3RMSNormMXFP8Kernel if add3 else D16PFusedAddRMSNormMXFP8Kernel
    k = cls(
        dtype,
        H,
        weight_bias,
        sm_version=sm_version,
        rpb=rpb,
        use_async=use_async,
        early_launch=early_launch,
    )
    stream_fake = cute.runtime.make_fake_stream(use_tvm_ffi_env_stream=True)
    kern = cute.compile(
        k,
        *_fake_mx(dtype, H, add3),
        Int64(1),
        Int32(1),
        Int32(128),
        Int32(1),
        Int32(8),
        Float32(1e-6),
        enable_pdl,
        stream_fake,
        options="--enable-tvm-ffi",
    )
    return kern, k.rows_per_block, k.pad_rows


@functools.cache
def _compiled_nv(
    dtype_str: str,
    H: int,
    weight_bias: float,
    enable_pdl: bool,
    sm_version: int,
    rep3: bool,
    rpb: int,
    use_async,
    early_launch: bool = False,
):
    dtype = get_cutlass_dtype(dtype_str)
    k = D16PFusedAddRMSNormNVFP4Kernel(
        dtype,
        H,
        weight_bias,
        sm_version=sm_version,
        rep3=rep3,
        rpb=rpb,
        use_async=use_async,
        early_launch=early_launch,
    )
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
    c_fake = cute.runtime.make_fake_compact_tensor(
        dtype, (sym_m, (_snn.TERMS if rep3 else 1) * H), stride_order=(1, 0), assumed_align=align
    )
    q_fake = cute.runtime.make_fake_compact_tensor(
        cutlass.Uint8, (sym_q, H // 2), stride_order=(1, 0), assumed_align=16
    )
    s_fake = cute.runtime.make_fake_compact_tensor(
        cutlass.Uint8, (sym_q, H // _snn.SF_VEC), stride_order=(1, 0), assumed_align=16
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


@functools.cache
def _compiled_nv_wide(
    dtype_str: str,
    H: int,
    weight_bias: float,
    enable_pdl: bool,
    sm_version: int,
    threads: int,
    early_launch: bool = False,
):
    dtype = get_cutlass_dtype(dtype_str)
    k = D16PWideAddRMSNormNVFP4Kernel(
        dtype,
        H,
        weight_bias,
        sm_version=sm_version,
        threads=threads,
        early_launch=early_launch,
    )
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
    q_fake = cute.runtime.make_fake_compact_tensor(
        cutlass.Uint8, (sym_q, H // 2), stride_order=(1, 0), assumed_align=16
    )
    s_fake = cute.runtime.make_fake_compact_tensor(
        cutlass.Uint8, (sym_q, H // _snn.SF_VEC), stride_order=(1, 0), assumed_align=16
    )
    g_fake = cute.runtime.make_fake_compact_tensor(Float32, (1,), assumed_align=4)
    stream_fake = cute.runtime.make_fake_stream(use_tvm_ffi_env_stream=True)
    return cute.compile(
        k,
        x_fake,
        r_fake,
        w_fake,
        q_fake,
        s_fake,
        g_fake,
        Int64(1),
        Float32(1e-6),
        enable_pdl,
        stream_fake,
        options="--enable-tvm-ffi",
    )


def _launch_mx(add3, input, addend, residual, weight, eps, enable_pdl, early_launch=False):
    M, H = input.shape
    padded_m = ((M + _snm.SF_ROW_PAD - 1) // _snm.SF_ROW_PAD) * _snm.SF_ROW_PAD
    q = torch.empty((M, H), dtype=torch.float8_e4m3fn, device=input.device)
    s = torch.empty((_snm.sf_numel(M, H),), dtype=torch.uint8, device=input.device)
    kern, k_rpb, pad_rows = _compiled_mx(
        _torch_dtype_to_str(input.dtype),
        H,
        0.0,
        bool(enable_pdl),
        get_sm_version(input.device),
        bool(add3),
        int(ROWS_PER_CTA),
        ASYNC_ADD3 if add3 else ASYNC_MX,
        bool(early_launch),
    )
    n_data = (M + k_rpb - 1) // k_rpb
    n_pad = (padded_m - M + pad_rows - 1) // pad_rows
    if add3:
        kern(input, addend, residual, weight, q, s, M, M, padded_m, n_data, n_pad, eps)
    else:
        kern(input, residual, weight, q, s, M, M, padded_m, n_data, n_pad, eps)
    return q, s


# (data_ptr, rows) of the input of the last NVFP4 call when that call released its dependent launch early, else None.
# The staged router chain asks early_released() before it prefetches its weight.
_NV_EARLY_RELEASED = {"key": None}


def early_released(x: torch.Tensor) -> bool:
    """Whether the last fused_add_rmsnorm_nvfp4 call wrote `x` (same storage and rows) and released its dependent
    launch right after its grid-dependency wait."""
    key = _NV_EARLY_RELEASED["key"]
    return key is not None and key == (x.data_ptr(), int(x.shape[0]))


def early_launch_for(consumer, input: torch.Tensor) -> bool:
    """Whether an MXFP8 norm writing `input`'s rows for `consumer` releases its dependent launch early (module
    docstring)."""
    return consumer is not None and _pins.offered_input_early_producer(
        consumer, int(input.shape[0])
    )


def _launch_mx_for(kind, add3, input, addend, residual, weight, eps, enable_pdl, consumer):
    early = bool(enable_pdl) and early_launch_for(consumer, input)
    q, s = _launch_mx(add3, input, addend, residual, weight, eps, enable_pdl, early)
    if early:
        _pins.note_early_producer(q)
    return q, s


def fused_add_rmsnorm_mxfp8(input, residual, weight, eps, enable_pdl=False, consumer=None):
    """In place: residual += input, input = RMSNorm(residual) * weight (BF16). Returns the MXFP8 form of the normed
    rows (E4M3 [M, H], swizzled 128x4 UE8M0 scales, flat, pad rows zero): the bytes of
    `solopt_norm_mxfp8.FusedAddRMSNormMXFP8Kernel`. `consumer`: the MXFP8 Linear that reads the result, if known."""
    return _launch_mx_for("mx", False, input, None, residual, weight, eps, enable_pdl, consumer)


def fused_add3_rmsnorm_mxfp8(input, addend, residual, weight, eps, enable_pdl=False, consumer=None):
    """`fused_add_rmsnorm_mxfp8` of input = bf16(float(input) + float(addend)) (the stock BF16 add): the bytes of
    `m31_gen_fuse.FusedAdd3RMSNormMXFP8Kernel`. `consumer`: the MXFP8 Linear that reads the result, if known."""
    return _launch_mx_for("add3", True, input, addend, residual, weight, eps, enable_pdl, consumer)


def fused_add_rmsnorm_nvfp4(
    input,
    residual,
    weight,
    eps,
    global_scale,
    *,
    rep3=False,
    out_q=None,
    out_s=None,
    enable_pdl=False,
    early_launch=False,
):
    """In place: residual += input, input = RMSNorm(residual) * weight (BF16); writes the NVFP4 form of the normed
    rows into `out_q` / `out_s` (E2M1 [M, H / 2], linear E4M3 scales [M, H / 16]; allocated when None) and, with
    `rep3`, cat([norm] * 3); returns (out_q, out_s, cat or None): the bytes of
    `solopt_norm_nvfp4.FusedAddRMSNormNVFP4Kernel`. `early_launch` (with PDL, at most NV_MAX_ROWS rows): release the
    dependent launch right after the grid-dependency wait."""
    M, H = input.shape
    early_launch = bool(early_launch and enable_pdl and M <= NV_MAX_ROWS)
    _NV_EARLY_RELEASED["key"] = (input.data_ptr(), M) if early_launch else None
    if out_q is None:
        out_q = torch.empty((M, H // 2), dtype=torch.uint8, device=input.device)
    if out_s is None:
        out_s = torch.empty((M, H // _snn.SF_VEC), dtype=torch.uint8, device=input.device)
    cat = torch.empty((M, _snn.TERMS * H), dtype=input.dtype, device=input.device) if rep3 else None
    if M <= NV_MAX_ROWS and not rep3:
        kern = _compiled_nv_wide(
            _torch_dtype_to_str(input.dtype),
            H,
            0.0,
            bool(enable_pdl),
            get_sm_version(input.device),
            int(NV_THREADS),
            early_launch,
        )
        kern(input, residual, weight, out_q, out_s, global_scale.reshape(1), M, eps)
        return out_q, out_s, cat
    if M > NV_MAX_ROWS:
        kern = _snn.compiled(
            _torch_dtype_to_str(input.dtype),
            H,
            0.0,
            bool(enable_pdl),
            get_sm_version(input.device),
            bool(rep3),
        )
    else:
        kern = _compiled_nv(
            _torch_dtype_to_str(input.dtype),
            H,
            0.0,
            bool(enable_pdl),
            get_sm_version(input.device),
            bool(rep3),
            int(ROWS_PER_CTA),
            ASYNC_NV,
            early_launch,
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
