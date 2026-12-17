# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-FileCopyrightText: Copyright (c) 2023-2026 by FlashInfer team.
# SPDX-License-Identifier: Apache-2.0
#
# FusedAdd3RMSNormMXFP8Kernel below extends the fused add + RMSNorm kernel derived from FlashInfer
# (https://github.com/flashinfer-ai/flashinfer, flashinfer/norm/kernels/fused_add_rmsnorm.py), licensed under the
# Apache License, Version 2.0 (http://www.apache.org/licenses/LICENSE-2.0).
"""The MoE shared + routed add, the residual add, RMSNorm and the next QKV projection's MXFP8 input in one kernel.

The kernel is `norm_mxfp8.FusedAddRMSNormMXFP8Kernel` with x replaced by `bf16(float(X) + float(A))`, which equals
`X.add_(A)`, so the outputs match `shared.add_(routed)` followed by `norm_mxfp8.fused_add_rmsnorm_mxfp8` bit for bit.
"""

import functools
import math
from typing import Optional, Tuple

import cutlass
import cutlass.cute as cute
import torch
from cutlass import Float32, Int32, Int64, Uint8
from flashinfer.cute_dsl.fp4_common import st_global_u64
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

from .norm_mxfp8 import SF_VEC, FusedAddRMSNormMXFP8Kernel, padded_rows, rows_per_block, sf_numel


class FusedAdd3RMSNormMXFP8Kernel(FusedAddRMSNormMXFP8Kernel):
    """`FusedAddRMSNormMXFP8Kernel` whose x is `bf16(float(X) + float(A))`."""

    @cute.jit
    def __call__(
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
        n_pad: Int32,
        eps: Float32,
        enable_pdl: cutlass.Constexpr[bool],
        stream,
    ):
        tv_shape, tv_stride = self._tv(
            self.threads_per_row, self.rows_per_block, self.vec_size, self.num_vec_blocks
        )
        tv_layout = cute.make_layout(tv_shape, stride=tv_stride)
        tiler_mn = (self.rows_per_block, self.cols_per_tile)
        self.kernel3(
            mX, mA, mR, mW, mQ, mS, M, M32, padded_M, n_data, eps, enable_pdl, tv_layout, tiler_mn
        ).launch(
            grid=[n_data + n_pad, 1, 1],
            block=[self.num_threads, 1, 1],
            smem=self._smem_size_in_bytes(),
            stream=stream,
            use_pdl=enable_pdl,
        )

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

        if enable_pdl:
            cute.arch.griddepcontrol_wait()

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

            tArA.store(cute.zeros_like(tArA, dtype=mA.element_type))
            if cutlass.const_expr(self.use_async_copy):
                if row_in_bounds:
                    cute.copy(copy_atom_async, tXgX, tXsX, pred=tXpX)
                    cute.copy(copy_atom_async, tRgR, tRsR, pred=tXpX)
                cute.arch.cp_async_commit_group()
                cute.copy(copy_atom_sync, tWgW, tWrW, pred=tWpW)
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
                cute.copy(copy_atom_sync, tWgW, tWrW, pred=tWpW)

            # Equals shared_output.add_(routed_output).
            xa = tXrX.load().to(Float32) + tArA.load().to(Float32)
            tXrX.store(xa.to(mX.element_type))
            # The rest matches FusedAddRMSNormMXFP8Kernel.kernel.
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
                            row, col // Int32(SF_VEC), Int32(self.padded_sf_cols)
                        )
                        mS[sf_off] = scale_u32.to(Uint8)
        else:
            pad_cta = Int32(bidx) - n_data
            prow = M32 + pad_cta * Int32(16) + tidx // 8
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


FusedAdd3RMSNormMXFP8Kernel.kernel3.set_name_prefix(
    FusedAdd3RMSNormMXFP8Kernel.__name__, remove_cutlass_symbol=True, keep_mangled_name=False
)


@functools.cache
def _compiled3(dtype_str: str, H: int, weight_bias: float, enable_pdl: bool, sm_version: int):
    dtype = get_cutlass_dtype(dtype_str)
    k = FusedAdd3RMSNormMXFP8Kernel(dtype, H, weight_bias, sm_version=sm_version)
    sym_m = cute.sym_int(64)
    sym_s = cute.sym_int()
    elem_bytes = dtype.width // 8
    align = math.gcd(128, H * elem_bytes)
    x_fake = cute.runtime.make_fake_compact_tensor(
        dtype, (sym_m, H), stride_order=(1, 0), assumed_align=align
    )
    a_fake = cute.runtime.make_fake_compact_tensor(
        dtype, (sym_m, H), stride_order=(1, 0), assumed_align=align
    )
    r_fake = cute.runtime.make_fake_compact_tensor(
        dtype, (sym_m, H), stride_order=(1, 0), assumed_align=align
    )
    w_fake = cute.runtime.make_fake_compact_tensor(dtype, (H,), assumed_align=16)
    q_fake = cute.runtime.make_fake_compact_tensor(
        cutlass.Float8E4M3FN, (sym_m, H), stride_order=(1, 0), assumed_align=16
    )
    s_fake = cute.runtime.make_fake_compact_tensor(cutlass.Uint8, (sym_s,), assumed_align=16)
    stream_fake = cute.runtime.make_fake_stream(use_tvm_ffi_env_stream=True)
    return cute.compile(
        k,
        x_fake,
        a_fake,
        r_fake,
        w_fake,
        q_fake,
        s_fake,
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


def fused_add3_rmsnorm_mxfp8(
    input: torch.Tensor,
    addend: torch.Tensor,
    residual: torch.Tensor,
    weight: torch.Tensor,
    eps: float,
    *,
    enable_pdl: bool,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """In place: `input.add_(addend)`; `residual += input`; `input = RMSNorm(residual) * weight`.

    Returns the MXFP8 form of the new `input` as `norm_mxfp8.fused_add_rmsnorm_mxfp8` does. The caller checks
    `addnorm_applicable`.

    Args:
        input: [M, H] BF16 shared expert output. Receives the normalized rows.
        addend: [M, H] BF16 routed experts' output.
        residual: [M, H] BF16. Receives the new residual.
        weight: [H] BF16, contiguous, 16-byte aligned.
        eps: The RMSNorm epsilon.
        enable_pdl: Launch with programmatic dependent launch.
    """
    M, H = input.shape
    padded_m = padded_rows(M)
    q = torch.empty((M, H), dtype=torch.float8_e4m3fn, device=input.device)
    s = torch.empty((sf_numel(M, H),), dtype=torch.uint8, device=input.device)
    kern = _compiled3(
        _torch_dtype_to_str(input.dtype), H, 0.0, bool(enable_pdl), get_sm_version(input.device)
    )
    rpb = rows_per_block(H)
    n_data = (M + rpb - 1) // rpb
    n_pad = (padded_m - M + 15) // 16
    kern(input, addend, residual, weight, q, s, M, M, padded_m, n_data, n_pad, eps)
    return q, s


def addnorm_applicable(
    input: torch.Tensor, addend: Optional[torch.Tensor], residual: torch.Tensor
) -> bool:
    """Whether `fused_add3_rmsnorm_mxfp8` takes these tensors: BF16, one shape and device, contiguous and 128-byte
    aligned."""
    return (
        addend is not None
        and addend.dtype == input.dtype == residual.dtype == torch.bfloat16
        and addend.shape == input.shape == residual.shape
        and addend.device == input.device == residual.device
        and addend.is_contiguous()
        and input.is_contiguous()
        and residual.is_contiguous()
        and addend.data_ptr() % 128 == 0
        and input.data_ptr() % 128 == 0
        and residual.data_ptr() % 128 == 0
    )


__all__ = ["FusedAdd3RMSNormMXFP8Kernel", "addnorm_applicable", "fused_add3_rmsnorm_mxfp8"]
