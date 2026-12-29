# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-FileCopyrightText: Copyright (c) 2023-2026 by FlashInfer team.
# SPDX-License-Identifier: Apache-2.0
#
# The fused add + RMSNorm code of FusedAddRMSNormNVFP4MXFP8Kernel below is derived from FlashInfer
# (https://github.com/flashinfer-ai/flashinfer, flashinfer/norm/kernels/fused_add_rmsnorm.py), licensed under the
# Apache License, Version 2.0 (http://www.apache.org/licenses/LICENSE-2.0).
"""Prefill pre-MoE residual add + RMSNorm that writes the router's BF16 norm, the MegaMoE NVFP4 input and the
shared expert's MXFP8 gate_up input in one pass.

`FusedAddRMSNormNVFP4MXFP8Kernel` is `norm_nvfp4.FusedAddRMSNormNVFP4Kernel` launched one row per CTA, with a second
epilogue that writes the MXFP8 form of the same BF16 values as `norm_mxfp8` does. The arithmetic and its order are
the parent kernels', so every output equals `fp4_quantize(norm, fc31_input_scale, 16, False, False)` and
`trtllm::mxfp8_quantize(norm, True)` bit for bit.
"""

import functools
import math
from typing import Optional, Tuple

import cutlass
import cutlass.cute as cute
import torch
from cutlass import Float32, Int32, Int64, Uint8
from flashinfer.cute_dsl.fp4_common import fmax_f32, rcp_approx_ftz, st_global_u32, st_global_u64
from flashinfer.norm.kernels.rmsnorm import RMSNormKernel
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

from . import norm_mxfp8 as _mx
from . import norm_nvfp4 as _nv


class FusedAddRMSNormNVFP4MXFP8Kernel(_nv.FusedAddRMSNormNVFP4Kernel):
    """`FusedAddRMSNormNVFP4Kernel`, one row per CTA, that also writes the MXFP8 form of its rows."""

    def __init__(self, dtype, H: int, weight_bias: float = 0.0, sm_version=None):
        super().__init__(dtype, H, weight_bias, sm_version)
        if self.threads_per_row != 64 or self.cluster_n != 1:
            raise ValueError(
                f"one row per CTA needs 64 threads per row and no cluster, got threads_per_row "
                f"{self.threads_per_row} cluster_n {self.cluster_n}"
            )
        # One row per CTA; FlashInfer's column map per thread does not depend on the rows per CTA.
        self.rows_per_block = 1
        self.num_threads = self.threads_per_row
        # Each pad CTA zeroes the scales of num_threads / 8 rows.
        self.pad_rows = self.num_threads // 8
        assert H % (_mx.SF_VEC * 4) == 0 and self.threads_per_row % 4 == 0, (
            H,
            self.threads_per_row,
        )
        self.mx_padded_sf_cols = ((H // _mx.SF_VEC + 3) // 4) * 4
        assert self.mx_padded_sf_cols % 8 == 0, self.mx_padded_sf_cols

    @cute.jit
    def __call__(
        self,
        mX: cute.Tensor,
        mR: cute.Tensor,
        mW: cute.Tensor,
        mQ: cute.Tensor,
        mS: cute.Tensor,
        mG: cute.Tensor,
        mMQ: cute.Tensor,
        mMS: cute.Tensor,
        M: Int64,
        M32: Int32,
        padded_M: Int32,
        n_data: Int32,
        n_pad: Int32,
        eps: Float32,
        enable_pdl: cutlass.Constexpr[bool],
        stream,
    ):
        tv_shape, tv_stride = RMSNormKernel._make_tv_layout(
            self.threads_per_row, self.rows_per_block, self.vec_size, self.num_vec_blocks
        )
        tv_layout = cute.make_layout(tv_shape, stride=tv_stride)
        tiler_mn = (self.rows_per_block, self.cols_per_tile)
        self.kernel_mx(
            mX,
            mR,
            mW,
            mQ,
            mS,
            mG,
            mMQ,
            mMS,
            M,
            M32,
            padded_M,
            n_data,
            eps,
            enable_pdl,
            tv_layout,
            tiler_mn,
        ).launch(
            grid=[n_data + n_pad, 1, 1],
            block=[self.num_threads, 1, 1],
            smem=self._smem_size_in_bytes(),
            stream=stream,
            use_pdl=enable_pdl,
        )

    @cute.kernel
    def kernel_mx(
        self,
        mX: cute.Tensor,
        mR: cute.Tensor,
        mW: cute.Tensor,
        mQ: cute.Tensor,
        mS: cute.Tensor,
        mG: cute.Tensor,
        mMQ: cute.Tensor,
        mMS: cute.Tensor,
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

            # The parent kernel's arithmetic, unchanged.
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

                t_col = tidx % threads_per_row
                row = Int32(bidx) * Int32(rows_per_block) + tidx // threads_per_row
                rU32 = cute.make_tensor(
                    cute.recast_ptr(tXrO.iterator, dtype=cutlass.Uint32),
                    cute.make_layout(cute.size(tXrO) // 2),
                )
                cols_per_vb = self.vec_size * self.threads_per_row
                # NVFP4 epilogue of norm_nvfp4.
                if row < mQ.shape[0]:
                    sf_scale = mG[0]
                    rcp6 = rcp_approx_ftz(Float32(6.0))
                    lane_leads_sf = (t_col % 2) == 0
                    row_q = mQ[row, None]
                    row_s = mS[row, None]
                    for b in cutlass.range_constexpr(self.num_vec_blocks):
                        v0 = rU32[4 * b + 0]
                        v1 = rU32[4 * b + 1]
                        v2 = rU32[4 * b + 2]
                        v3 = rU32[4 * b + 3]
                        local_max = bfloat2_hmax_reduce_to_f32(bfloat2_max_abs_4(v0, v1, v2, v3))
                        vec_max = fmax_f32(
                            local_max, cute.arch.shuffle_sync_bfly(local_max, offset=1)
                        )
                        sf_u32, out_scale = _nv.nvfp4_sf_and_output_scale(vec_max, sf_scale, rcp6)
                        packed = _nv.bf16x8_scaled_to_e2m1x8(v0, v1, v2, v3, out_scale)
                        col = Int32(b * cols_per_vb) + t_col * Int32(self.vec_size)
                        st_global_u32(get_ptr_as_int64(row_q, col // Int32(2)), packed)
                        if lane_leads_sf:
                            row_s[col // Int32(_nv.SF_VEC)] = sf_u32.to(Uint8)

                # MXFP8 epilogue of norm_mxfp8 on the same values.
                mx_leads_sf = (t_col % 4) == 0
                row_mq = mMQ[row, None]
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
                    st_global_u64(get_ptr_as_int64(row_mq, col), packed)
                    if mx_leads_sf:
                        sf_off = compute_sf_index_swizzled_128x4_gpu(
                            row, col // Int32(_mx.SF_VEC), Int32(self.mx_padded_sf_cols)
                        )
                        mMS[sf_off] = scale_u32.to(Uint8)
        else:
            if enable_pdl:
                cute.arch.griddepcontrol_wait()
            pad_cta = Int32(bidx) - n_data
            prow = M32 + pad_cta * Int32(self.pad_rows) + tidx // 8
            if prow < padded_M:
                for j in cutlass.range_constexpr(self.mx_padded_sf_cols // 8):
                    sf_col = (tidx % 8) * Int32(self.mx_padded_sf_cols // 8) + j
                    mMS[
                        compute_sf_index_swizzled_128x4_gpu(
                            prow, sf_col, Int32(self.mx_padded_sf_cols)
                        )
                    ] = Uint8(0)

        if enable_pdl:
            cute.arch.griddepcontrol_launch_dependents()


FusedAddRMSNormNVFP4MXFP8Kernel.kernel_mx.set_name_prefix(
    FusedAddRMSNormNVFP4MXFP8Kernel.__name__, remove_cutlass_symbol=True, keep_mangled_name=False
)


@functools.cache
def _compiled(dtype_str: str, H: int, weight_bias: float, enable_pdl: bool, sm_version: int):
    dtype = get_cutlass_dtype(dtype_str)
    k = FusedAddRMSNormNVFP4MXFP8Kernel(dtype, H, weight_bias, sm_version=sm_version)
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
        cutlass.Uint8, (sym_q, H // _nv.SF_VEC), stride_order=(1, 0), assumed_align=16
    )
    g_fake = cute.runtime.make_fake_compact_tensor(Float32, (1,), assumed_align=4)
    mq_fake = cute.runtime.make_fake_compact_tensor(
        cutlass.Float8E4M3FN, (sym_m, H), stride_order=(1, 0), assumed_align=16
    )
    ms_fake = cute.runtime.make_fake_compact_tensor(
        cutlass.Uint8, (cute.sym_int(),), assumed_align=16
    )
    stream_fake = cute.runtime.make_fake_stream(use_tvm_ffi_env_stream=True)
    kern = cute.compile(
        k,
        x_fake,
        r_fake,
        w_fake,
        q_fake,
        s_fake,
        g_fake,
        mq_fake,
        ms_fake,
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


def fused_add_rmsnorm_nvfp4_mxfp8(
    input: torch.Tensor,
    residual: torch.Tensor,
    weight: torch.Tensor,
    eps: float,
    global_scale: torch.Tensor,
    *,
    out_q: Optional[torch.Tensor] = None,
    out_s: Optional[torch.Tensor] = None,
    enable_pdl: bool,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """`norm_nvfp4.fused_add_rmsnorm_nvfp4` without the router copy, plus `trtllm::mxfp8_quantize(input, True)`.

    Args:
        input: [M, H] BF16, contiguous, aligned to gcd(128, 2 * H) bytes. Receives the normalized rows.
        residual: [M, H] BF16, contiguous, aligned as `input`. Receives `input + residual`.
        weight: [H] BF16, contiguous, 16-byte aligned.
        eps: The RMSNorm epsilon.
        global_scale: FP32 one-element tensor, MegaMoE's `fc31_input_scale`.
        out_q: Optional uint8 [MQ, H/2] E2M1 destination; given together with `out_s`.
        out_s: Optional uint8 [MQ, H/16] scale destination. Fresh [M, ...] tensors when None.
        enable_pdl: Launch with programmatic dependent launch.

    Returns:
        (NVFP4 values, NVFP4 scales, MXFP8 E4M3 [M, H], MXFP8 scales of `norm_mxfp8.sf_numel(M, H)` bytes).
    """
    M, H = input.shape
    if out_q is None:
        out_q = torch.empty((M, H // 2), dtype=torch.uint8, device=input.device)
        out_s = torch.empty((M, H // _nv.SF_VEC), dtype=torch.uint8, device=input.device)
    padded_m = _mx.padded_rows(M)
    mq = torch.empty((M, H), dtype=torch.float8_e4m3fn, device=input.device)
    ms = torch.empty((_mx.sf_numel(M, H),), dtype=torch.uint8, device=input.device)
    kern, rpb, pad_rows = _compiled(
        _torch_dtype_to_str(input.dtype), H, 0.0, bool(enable_pdl), get_sm_version(input.device)
    )
    n_data = (M + rpb - 1) // rpb
    n_pad = (padded_m - M + pad_rows - 1) // pad_rows
    kern(
        input,
        residual,
        weight,
        out_q,
        out_s,
        global_scale.reshape(1),
        mq,
        ms,
        M,
        M,
        padded_m,
        n_data,
        n_pad,
        eps,
    )
    return out_q, out_s, mq, ms


__all__ = ["FusedAddRMSNormNVFP4MXFP8Kernel", "fused_add_rmsnorm_nvfp4_mxfp8"]
