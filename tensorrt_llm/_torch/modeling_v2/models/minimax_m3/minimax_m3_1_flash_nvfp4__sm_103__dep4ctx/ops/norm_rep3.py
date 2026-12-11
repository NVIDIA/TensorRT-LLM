# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-FileCopyrightText: Copyright (c) 2023-2026 by FlashInfer team.
# SPDX-License-Identifier: Apache-2.0
#
# The fused add + RMSNorm code of FusedAddRMSNormKernel below is derived from FlashInfer
# (https://github.com/flashinfer-ai/flashinfer, flashinfer/norm/kernels/fused_add_rmsnorm.py), licensed under the
# Apache License, Version 2.0 (http://www.apache.org/licenses/LICENSE-2.0).
"""Residual add + RMSNorm that also writes the MiniMax-M3 router's replicated input.

The router (`MiniMaxM3Gate`) runs one cuBLAS GEMM on `cat([x] * 3, -1)` (x = the pre-MoE BF16 norm, one copy per
BF16 term of the FP32 router weight). At small row counts that `cat` is a separate kernel on the routed critical
path. This kernel is FlashInfer's FusedAddRMSNormKernel (norm code copied unchanged, so the in-place BF16 norm
and residual are bit for bit FlashInfer's) whose epilogue also stores the BF16 norm into the three column blocks of a
[M, 3H] buffer; the router then runs the identical cuBLAS call on that buffer, so its logits are unchanged.

The caller takes it on eager steps of at most 256 rows. Requires cluster_n == 1.
"""

import functools
import math

import torch

TERMS = 3

_IMPORT_ERROR = None
try:
    import cutlass
    import cutlass.cute as cute
    from cutlass import Float32, Int64
    from flashinfer.norm.kernels.fused_add_rmsnorm import FusedAddRMSNormKernel
    from flashinfer.norm.utils import (
        _torch_dtype_to_str,
        get_cutlass_dtype,
        get_sm_version,
        predicate_k,
        row_reduce_sum_multirow,
    )
except Exception as e:  # noqa: BLE001
    _IMPORT_ERROR = e
    FusedAddRMSNormKernel = object  # type: ignore


def available() -> bool:
    return _IMPORT_ERROR is None


class FusedAddRMSNormRep3Kernel(FusedAddRMSNormKernel):
    """FlashInfer's FusedAddRMSNormKernel plus three stores of the BF16 output into a [M, 3H] buffer."""

    def __init__(self, dtype, H: int, weight_bias: float = 0.0, sm_version=None):
        super().__init__(dtype, H, weight_bias, sm_version)
        assert self.cluster_n == 1, f"cluster_n {self.cluster_n} unsupported"
        assert self.cols_per_tile == H, (self.cols_per_tile, H)

    @cute.jit
    def __call__(
        self,
        mX: cute.Tensor,
        mR: cute.Tensor,
        mW: cute.Tensor,
        mC: cute.Tensor,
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
        self.kernel(mX, mR, mW, mC, M, eps, enable_pdl, tv_layout, tiler_mn).launch(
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

        # ===== FlashInfer FusedAddRMSNormKernel (cluster_n == 1), unchanged =====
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
            # ===== router input: the same BF16 registers into column blocks 0, 1, 2 of the [M, 3H] buffer =====
            for t in cutlass.range_constexpr(TERMS):
                gC = cute.local_tile(mC, tiler_mn, (bidx, t))
                cute.copy(copy_atom_store, tXrO, thr_copy_O.partition_D(gC), pred=tXpX)

        if enable_pdl:
            cute.arch.griddepcontrol_launch_dependents()


@functools.cache
def _compiled(dtype_str: str, H: int, weight_bias: float, enable_pdl: bool, sm_version: int):
    dtype = get_cutlass_dtype(dtype_str)
    k = FusedAddRMSNormRep3Kernel(dtype, H, weight_bias, sm_version=sm_version)
    sym_m = cute.sym_int(64)
    elem_bytes = dtype.width // 8
    align = math.gcd(128, H * elem_bytes)
    x_fake = cute.runtime.make_fake_compact_tensor(
        dtype, (sym_m, H), stride_order=(1, 0), assumed_align=align
    )
    r_fake = cute.runtime.make_fake_compact_tensor(
        dtype, (sym_m, H), stride_order=(1, 0), assumed_align=align
    )
    w_fake = cute.runtime.make_fake_compact_tensor(dtype, (H,), assumed_align=16)
    c_fake = cute.runtime.make_fake_compact_tensor(
        dtype, (sym_m, TERMS * H), stride_order=(1, 0), assumed_align=align
    )
    stream_fake = cute.runtime.make_fake_stream(use_tvm_ffi_env_stream=True)
    return cute.compile(
        k,
        x_fake,
        r_fake,
        w_fake,
        c_fake,
        Int64(1),
        Float32(1e-6),
        enable_pdl,
        stream_fake,
        options="--enable-tvm-ffi",
    )


def fused_add_rmsnorm_rep3(
    input: torch.Tensor,
    residual: torch.Tensor,
    weight: torch.Tensor,
    eps: float,
    enable_pdl: bool = False,
) -> torch.Tensor:
    """In place: residual += input; input = RMSNorm(residual) * weight (FlashInfer bitwise). Returns
    `cat([input] * 3, -1)` written by the same kernel."""
    M, H = input.shape
    cat = torch.empty((M, TERMS * H), dtype=input.dtype, device=input.device)
    kern = _compiled(
        _torch_dtype_to_str(input.dtype), H, 0.0, bool(enable_pdl), get_sm_version(input.device)
    )
    kern(input, residual, weight, cat, M, eps)
    return cat
