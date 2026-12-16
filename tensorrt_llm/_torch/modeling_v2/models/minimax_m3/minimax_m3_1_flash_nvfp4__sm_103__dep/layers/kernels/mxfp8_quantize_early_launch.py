# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-FileCopyrightText: Copyright (c) 2025 by FlashInfer team.
# SPDX-License-Identifier: Apache-2.0
#
# The kernel body and its compile helper below are FlashInfer's
# (https://github.com/flashinfer-ai/flashinfer, flashinfer/quantization/kernels/mxfp8_quantize.py:
# MXFP8QuantizeSwizzledKernel.kernel and _get_compiled_kernel_mxfp8_swizzled), licensed under the Apache License,
# Version 2.0 (http://www.apache.org/licenses/LICENSE-2.0), with the dependent launch released right after the
# grid-dependency wait.
"""FlashInfer's CuTe DSL MXFP8 quantizer (swizzled 128x4 scale factors) releasing its dependent launch right after its
grid-dependency wait instead of at its end.

The pinned weight-first MXFP8 GEMM (`solopt_mxfp8_pins.weight_first_gemm`) L2-prefetches its weight before its own
grid-dependency wait, so it gains when its CTAs become resident while its producer still runs. Everything else is
FlashInfer's kernel: the class is subclassed and the body and grid are the same. A dependent's griddepcontrol.wait
still waits for this grid to complete, so every byte it reads is unchanged. Called by `solopt_mxfp8_pins`'s quantize
stage.
"""

import functools
from typing import Callable, Optional, Tuple

import cutlass
import cutlass.cute as cute
import torch
from cutlass import Float32, Int32, Uint8
from flashinfer.cute_dsl.fp4_common import get_ptr_as_int64, ld_global_v4_u32, st_global_u64
from flashinfer.cute_dsl.utils import get_num_sm
from flashinfer.quantization.kernels.mxfp8_quantize import (
    _BLOCKS_PER_SM,
    MXFP8QuantizeSwizzledKernel,
    SF_LAYOUT_128x4,
)
from flashinfer.quantization.quantization_cute_dsl_utils import (
    INV_FLOAT8_E4M3_MAX,
    MXFP8_2T_SF_THRESHOLD,
    ROW_TILE_SIZE,
    # Constants
    SF_VEC_SIZE,
    WARP_SIZE,
    bfloat2_hmax_reduce_to_f32,
    bfloat2_max_abs_4,
    bfloat2_max_abs_8,
    bfloat2x4_to_fp8x8_packed,
    float_to_ue8m0_fast,
    # High-level helpers
    half2_max_abs_4,
    half2_max_abs_8,
    half2x4_to_fp8x8_packed,
    # Low-level intrinsics
    hmax_reduce_to_f32,
    reduce_max_2threads,
    reduce_max_4threads,
    ue8m0_to_inv_scale_fast,
)


class MXFP8QuantizeSwizzledEarlyLaunchKernel(MXFP8QuantizeSwizzledKernel):
    """MXFP8QuantizeSwizzledKernel whose CTAs release the dependent launch right after their grid-dependency wait."""

    @cute.kernel
    def kernel(
        self,
        mInput: cute.Tensor,
        mOutput: cute.Tensor,
        mScales: cute.Tensor,
        M: Int32,
        padded_M: Int32,
    ):
        """
        Multi-row kernel for swizzled layout.

        When K is small: each block processes multiple rows simultaneously.
        When K is large: each block processes one row with column loop.
        """
        tidx, _, _ = cute.arch.thread_idx()
        bidx, _, _ = cute.arch.block_idx()
        grid_dim_x, _, _ = cute.arch.grid_dim()

        if cutlass.const_expr(self.enable_pdl):
            cute.arch.griddepcontrol_wait()
            # Launch consumers early; they still wait before dependent reads.
            cute.arch.griddepcontrol_launch_dependents()

        # Compile-time constants
        num_sf_blocks_per_row = self.num_sf_blocks_per_row
        padded_sf_cols = self.padded_sf_cols
        threads_per_row = self.threads_per_row
        rows_per_block = self.rows_per_block

        _threads_per_sf = self._threads_per_sf
        _elts_per_thread = self._elts_per_thread

        if cutlass.const_expr(self.needs_col_loop):
            # Large K path: single row per block iteration with column loop
            col_unit_idx = tidx // _threads_per_sf
            thread_in_unit = tidx % _threads_per_sf
            threads_per_block = self.warps_per_block * WARP_SIZE
            col_units_per_block = threads_per_block // _threads_per_sf

            row_idx = bidx
            while row_idx < padded_M:
                is_padding_row = row_idx >= M

                if is_padding_row:
                    # Fast path: padding row - only zero out scale factors
                    sf_col_idx = col_unit_idx
                    while sf_col_idx < padded_sf_cols:
                        if thread_in_unit == Int32(0):
                            sf_offset = self._compute_sf_offset(row_idx, sf_col_idx, padded_sf_cols)
                            mScales[sf_offset] = Uint8(0)
                        sf_col_idx = sf_col_idx + col_units_per_block
                else:
                    # Normal path: process actual data row with column loop
                    sf_col_idx = col_unit_idx
                    while sf_col_idx < num_sf_blocks_per_row:
                        elem_idx = sf_col_idx * SF_VEC_SIZE + thread_in_unit * _elts_per_thread

                        row_input = mInput[row_idx, None]

                        if cutlass.const_expr(self.use_2t_per_sf):
                            input_ptr_lo = get_ptr_as_int64(row_input, elem_idx)
                            input_ptr_hi = get_ptr_as_int64(row_input, elem_idx + Int32(8))
                            v0, v1, v2, v3 = ld_global_v4_u32(input_ptr_lo)
                            v4, v5, v6, v7 = ld_global_v4_u32(input_ptr_hi)
                            if cutlass.const_expr(self.is_bfloat16):
                                local_max = bfloat2_hmax_reduce_to_f32(
                                    bfloat2_max_abs_8(v0, v1, v2, v3, v4, v5, v6, v7)
                                )
                            else:
                                local_max = hmax_reduce_to_f32(
                                    half2_max_abs_8(v0, v1, v2, v3, v4, v5, v6, v7)
                                )
                            global_max = reduce_max_2threads(local_max)
                        else:
                            input_ptr_i64 = get_ptr_as_int64(row_input, elem_idx)
                            v0, v1, v2, v3 = ld_global_v4_u32(input_ptr_i64)
                            if cutlass.const_expr(self.is_bfloat16):
                                local_max = bfloat2_hmax_reduce_to_f32(
                                    bfloat2_max_abs_4(v0, v1, v2, v3)
                                )
                            else:
                                local_max = hmax_reduce_to_f32(half2_max_abs_4(v0, v1, v2, v3))
                            global_max = reduce_max_4threads(local_max)

                        inv_e4m3_max = Float32(INV_FLOAT8_E4M3_MAX)
                        normalized_max = global_max * inv_e4m3_max
                        scale_ue8m0_u32 = float_to_ue8m0_fast(normalized_max)
                        scale_ue8m0 = scale_ue8m0_u32.to(Uint8)
                        inv_scale = ue8m0_to_inv_scale_fast(scale_ue8m0_u32)

                        row_output = mOutput[row_idx, None]
                        if cutlass.const_expr(self.use_2t_per_sf):
                            if cutlass.const_expr(self.is_bfloat16):
                                fp8_lo = bfloat2x4_to_fp8x8_packed(v0, v1, v2, v3, inv_scale)
                                fp8_hi = bfloat2x4_to_fp8x8_packed(v4, v5, v6, v7, inv_scale)
                            else:
                                fp8_lo = half2x4_to_fp8x8_packed(v0, v1, v2, v3, inv_scale)
                                fp8_hi = half2x4_to_fp8x8_packed(v4, v5, v6, v7, inv_scale)
                            st_global_u64(get_ptr_as_int64(row_output, elem_idx), fp8_lo)
                            st_global_u64(
                                get_ptr_as_int64(row_output, elem_idx + Int32(8)),
                                fp8_hi,
                            )
                        else:
                            if cutlass.const_expr(self.is_bfloat16):
                                fp8_packed = bfloat2x4_to_fp8x8_packed(v0, v1, v2, v3, inv_scale)
                            else:
                                fp8_packed = half2x4_to_fp8x8_packed(v0, v1, v2, v3, inv_scale)
                            st_global_u64(get_ptr_as_int64(row_output, elem_idx), fp8_packed)

                        if thread_in_unit == Int32(0):
                            sf_offset = self._compute_sf_offset(row_idx, sf_col_idx, padded_sf_cols)
                            mScales[sf_offset] = scale_ue8m0

                        sf_col_idx = sf_col_idx + col_units_per_block

                    # Handle padding columns
                    sf_col_idx = num_sf_blocks_per_row + col_unit_idx
                    while sf_col_idx < padded_sf_cols:
                        if thread_in_unit == Int32(0):
                            sf_offset = self._compute_sf_offset(row_idx, sf_col_idx, padded_sf_cols)
                            mScales[sf_offset] = Uint8(0)
                        sf_col_idx = sf_col_idx + col_units_per_block

                row_idx = row_idx + grid_dim_x
        else:
            # Small K path: multi-row processing (K <= 4096)
            # Each block processes rows_per_block rows simultaneously
            # Thread mapping: tidx -> (row_in_block, sf_col_idx, thread_in_unit)
            row_in_block = tidx // threads_per_row
            local_tidx = tidx % threads_per_row
            sf_col_idx = local_tidx // _threads_per_sf
            thread_in_unit = local_tidx % _threads_per_sf

            # Grid-stride loop over row batches
            row_batch_idx = bidx
            # Initialize row_idx before while loop (CuTe DSL requires variables
            # modified in while loops to be defined before the loop)
            row_idx = row_batch_idx * rows_per_block + row_in_block
            while row_batch_idx * rows_per_block < padded_M:
                # Check if this thread's row is valid
                if row_idx < padded_M:
                    is_padding_row = row_idx >= M

                    if is_padding_row:
                        # Fast path: padding row - zero out ALL scale factors
                        # Thread-stride loop since padded_sf_cols may exceed
                        # num_sf_blocks_per_row (when K/32 is not a multiple of 4)
                        if thread_in_unit == Int32(0):
                            pad_col = sf_col_idx
                            while pad_col < padded_sf_cols:
                                sf_offset = self._compute_sf_offset(
                                    row_idx, pad_col, padded_sf_cols
                                )
                                mScales[sf_offset] = Uint8(0)
                                pad_col = pad_col + num_sf_blocks_per_row
                    else:
                        # Normal path: process actual data
                        if sf_col_idx < num_sf_blocks_per_row:
                            elem_idx = sf_col_idx * SF_VEC_SIZE + thread_in_unit * _elts_per_thread

                            row_input = mInput[row_idx, None]

                            if cutlass.const_expr(self.use_2t_per_sf):
                                input_ptr_lo = get_ptr_as_int64(row_input, elem_idx)
                                input_ptr_hi = get_ptr_as_int64(row_input, elem_idx + Int32(8))
                                v0, v1, v2, v3 = ld_global_v4_u32(input_ptr_lo)
                                v4, v5, v6, v7 = ld_global_v4_u32(input_ptr_hi)
                                if cutlass.const_expr(self.is_bfloat16):
                                    local_max = bfloat2_hmax_reduce_to_f32(
                                        bfloat2_max_abs_8(v0, v1, v2, v3, v4, v5, v6, v7)
                                    )
                                else:
                                    local_max = hmax_reduce_to_f32(
                                        half2_max_abs_8(v0, v1, v2, v3, v4, v5, v6, v7)
                                    )
                                global_max = reduce_max_2threads(local_max)
                            else:
                                input_ptr_i64 = get_ptr_as_int64(row_input, elem_idx)
                                v0, v1, v2, v3 = ld_global_v4_u32(input_ptr_i64)
                                if cutlass.const_expr(self.is_bfloat16):
                                    local_max = bfloat2_hmax_reduce_to_f32(
                                        bfloat2_max_abs_4(v0, v1, v2, v3)
                                    )
                                else:
                                    local_max = hmax_reduce_to_f32(half2_max_abs_4(v0, v1, v2, v3))
                                global_max = reduce_max_4threads(local_max)

                            inv_e4m3_max = Float32(INV_FLOAT8_E4M3_MAX)
                            scale_ue8m0_u32 = float_to_ue8m0_fast(global_max * inv_e4m3_max)
                            scale_ue8m0 = scale_ue8m0_u32.to(Uint8)
                            inv_scale = ue8m0_to_inv_scale_fast(scale_ue8m0_u32)

                            row_output = mOutput[row_idx, None]
                            if cutlass.const_expr(self.use_2t_per_sf):
                                if cutlass.const_expr(self.is_bfloat16):
                                    fp8_lo = bfloat2x4_to_fp8x8_packed(v0, v1, v2, v3, inv_scale)
                                    fp8_hi = bfloat2x4_to_fp8x8_packed(v4, v5, v6, v7, inv_scale)
                                else:
                                    fp8_lo = half2x4_to_fp8x8_packed(v0, v1, v2, v3, inv_scale)
                                    fp8_hi = half2x4_to_fp8x8_packed(v4, v5, v6, v7, inv_scale)
                                st_global_u64(get_ptr_as_int64(row_output, elem_idx), fp8_lo)
                                st_global_u64(
                                    get_ptr_as_int64(row_output, elem_idx + Int32(8)),
                                    fp8_hi,
                                )
                            else:
                                if cutlass.const_expr(self.is_bfloat16):
                                    fp8_packed = bfloat2x4_to_fp8x8_packed(
                                        v0, v1, v2, v3, inv_scale
                                    )
                                else:
                                    fp8_packed = half2x4_to_fp8x8_packed(v0, v1, v2, v3, inv_scale)
                                st_global_u64(get_ptr_as_int64(row_output, elem_idx), fp8_packed)

                            if thread_in_unit == Int32(0):
                                sf_offset = self._compute_sf_offset(
                                    row_idx, sf_col_idx, padded_sf_cols
                                )
                                mScales[sf_offset] = scale_ue8m0

                        # Handle padding SF columns for this row
                        # Thread-stride loop starting from first padding column
                        if cutlass.const_expr(self.num_sf_blocks_per_row != self.padded_sf_cols):
                            if thread_in_unit == Int32(0):
                                pad_col = num_sf_blocks_per_row + sf_col_idx
                                while pad_col < padded_sf_cols:
                                    sf_offset = self._compute_sf_offset(
                                        row_idx, pad_col, padded_sf_cols
                                    )
                                    mScales[sf_offset] = Uint8(0)
                                    pad_col = pad_col + num_sf_blocks_per_row

                row_batch_idx = row_batch_idx + grid_dim_x
                # Update row_idx for next iteration
                row_idx = row_batch_idx * rows_per_block + row_in_block

        # PDL: Signal that dependent kernels can start early
        if cutlass.const_expr(self.enable_pdl):
            cute.arch.griddepcontrol_launch_dependents()


MXFP8QuantizeSwizzledEarlyLaunchKernel.kernel.set_name_prefix(
    MXFP8QuantizeSwizzledEarlyLaunchKernel.__name__,
    remove_cutlass_symbol=True,
    keep_mangled_name=False,
)


@functools.cache
def _compiled_swizzled_early_launch(
    is_bfloat16: bool,
    K: int,
    enable_pdl: bool = False,
    use_2t_per_sf: bool = True,
    sf_layout: int = SF_LAYOUT_128x4,
) -> Tuple[Callable, int]:
    """
    Get or compile SWIZZLED layout kernel with TVM-FFI.

    Cached by (K, dtype, pdl, use_2t, sf_layout) - M-agnostic,
    device-independent compilation.

    Returns:
        Tuple of (compiled_kernel, rows_per_block) where rows_per_block
        is used by the caller to compute num_blocks at runtime.
    """
    cutlass_dtype = cutlass.BFloat16 if is_bfloat16 else cutlass.Float16
    kernel_obj = MXFP8QuantizeSwizzledEarlyLaunchKernel(
        cutlass_dtype, K, enable_pdl, use_2t_per_sf, sf_layout=sf_layout
    )

    # Use symbolic M for dynamic batch sizes
    sym_m = cute.sym_int()

    # Create fake tensors for compilation
    input_fake = cute.runtime.make_fake_compact_tensor(
        cutlass_dtype, (sym_m, K), stride_order=(1, 0), assumed_align=16
    )
    output_fake = cute.runtime.make_fake_compact_tensor(
        cutlass.Uint8, (sym_m, K), stride_order=(1, 0), assumed_align=16
    )
    sym_scale_size = cute.sym_int()
    scales_fake = cute.runtime.make_fake_compact_tensor(
        cutlass.Uint8, (sym_scale_size,), assumed_align=16
    )
    stream_fake = cute.runtime.make_fake_stream(use_tvm_ffi_env_stream=True)

    compiled_kernel = cute.compile(
        kernel_obj,
        input_fake,
        output_fake,
        scales_fake,
        Int32(1),  # Dummy M
        Int32(128),  # Dummy padded_M
        Int32(1),  # Dummy num_blocks
        stream_fake,
        options="--enable-tvm-ffi",
    )

    return compiled_kernel, kernel_obj.rows_per_block


def mxfp8_quantize_early_launch(input: torch.Tensor) -> Optional[Tuple[torch.Tensor, torch.Tensor]]:
    """`flashinfer.mxfp8_quantize(input, True, 32, None, backend="cute-dsl")` with this kernel, or None when that call
    would not launch it (PDL unsupported, no rows, K not a multiple of 32, not 2-D bf16/fp16) or the contiguous input
    does not start on the 16-byte boundary the kernel's vector loads assume: the same outputs, shapes and dtypes as
    FlashInfer 0.6.18's mxfp8_quantize_cute_dsl swizzled 128x4 branch."""
    from flashinfer.utils import device_support_pdl

    if (
        input.dim() != 2
        or input.dtype not in (torch.float16, torch.bfloat16)
        or not input.is_cuda
        or input.shape[0] == 0
        or input.shape[1] % SF_VEC_SIZE != 0
        or not device_support_pdl(input.device)
    ):
        return None
    m, k = input.shape
    padded_k = k  # alignment 32 = SF_VEC_SIZE: no column padding
    input = input.contiguous()
    if input.data_ptr() % 16 != 0:
        return None
    target_grid = get_num_sm(input.device) * _BLOCKS_PER_SM
    num_sf_blocks_per_row = padded_k // SF_VEC_SIZE
    use_2t = m * num_sf_blocks_per_row >= MXFP8_2T_SF_THRESHOLD
    padded_m = ((m + ROW_TILE_SIZE - 1) // ROW_TILE_SIZE) * ROW_TILE_SIZE
    padded_sf_cols = ((num_sf_blocks_per_row + 3) // 4) * 4
    kernel_fn, rows_per_block = _compiled_swizzled_early_launch(
        input.dtype == torch.bfloat16, padded_k, True, use_2t, SF_LAYOUT_128x4
    )
    num_blocks = min((padded_m + rows_per_block - 1) // rows_per_block, target_grid)
    fp8_output = torch.empty(m, padded_k, dtype=torch.uint8, device=input.device)
    scale_output = torch.empty(padded_m * padded_sf_cols, dtype=torch.uint8, device=input.device)
    kernel_fn(input, fp8_output, scale_output, m, padded_m, num_blocks)
    return fp8_output.view(torch.float8_e4m3fn), scale_output
