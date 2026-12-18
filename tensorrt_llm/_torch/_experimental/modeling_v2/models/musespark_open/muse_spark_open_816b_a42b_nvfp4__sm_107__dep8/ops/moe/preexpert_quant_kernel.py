# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The CuTe-DSL kernel of ``preexpert_quant``: flashinfer's ``RMSNormFP4QuantKernel`` with the gain
loaded before ``griddepcontrol.wait``, the global scale under the tile copy, and ``x`` for the
quantization read from the shared tile. Imported only by ``preexpert_quant`` at its first call
(the CuTe DSL needs the GPU's toolchain); the DSL resolves the kernel's names in this module."""

import cutlass
import cutlass.cute as cute
from cutlass import Float32, Int32, Uint8, Uint32
from cutlass._mlir.dialects import llvm
from cutlass.cutlass_dsl import T, dsl_user_op
from flashinfer.cute_dsl import fp4_common as fp4
from flashinfer.cute_dsl.rmsnorm_fp4quant import RMSNormFP4QuantKernel


@dsl_user_op
def ld_shared_v4_u32(smem_addr, *, loc=None, ip=None):
    """ld.shared.v4.u32, kept in program order (side effects) after the CTA barrier."""
    result = llvm.inline_asm(
        llvm.StructType.get_literal([T.i32()] * 4),
        [Int32(smem_addr).ir_value(loc=loc, ip=ip)],
        "ld.shared.v4.u32 {$0, $1, $2, $3}, [$4];",
        "=r,=r,=r,=r,r",
        has_side_effects=True,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )
    return tuple(Uint32(llvm.extractvalue(T.i32(), result, [i], loc=loc, ip=ip)) for i in range(4))


class PreexpertQuantKernel(RMSNormFP4QuantKernel):
    """BF16, H % (threads_per_row * 16) == 0, cluster_n == 1, block 16, E4M3, linear SF."""

    @cute.kernel
    def kernel(
        self,
        mX: cute.Tensor,
        mW: cute.Tensor,
        mY: cute.Tensor,
        mS: cute.Tensor,
        mGlobalScale: cute.Tensor,
        M: Int32,
        eps: Float32,
        enable_pdl: cutlass.Constexpr[bool],
        tv_layout: cute.Layout,
        tiler_mn: cute.Shape,
    ):
        tidx, _, _ = cute.arch.thread_idx()
        bidx, _, _ = cute.arch.block_idx()
        H = self.H
        block_size = self.block_size
        num_sf_blocks_per_row = self.num_sf_blocks_per_row
        threads_per_row = tv_layout.shape[0][0]
        warps_per_row = max(threads_per_row // 32, 1)
        rows_per_block = tiler_mn[0]
        lane_in_row = tidx % threads_per_row
        row_in_block = tidx // threads_per_row
        num_sf_per_thread = (num_sf_blocks_per_row + threads_per_row - 1) // threads_per_row
        fp4_max_rcp = fp4.rcp_approx_ftz(Float32(fp4.FLOAT4_E2M1_MAX))

        # The gain (a constant parameter) for this thread's SF blocks, before the wait.
        w_regs = cute.make_rmem_tensor((num_sf_per_thread * 8,), Uint32)
        for sf_iter in cutlass.range_constexpr(num_sf_per_thread):
            b = sf_iter * 8
            col = (lane_in_row + sf_iter * threads_per_row) * block_size
            w_ptr0 = fp4.get_ptr_as_int64(mW, col)
            w_ptr1 = fp4.get_ptr_as_int64(mW, col + Int32(8))
            w_regs[b], w_regs[b + 1], w_regs[b + 2], w_regs[b + 3] = fp4.ld_global_v4_u32(w_ptr0)
            w_regs[b + 4], w_regs[b + 5], w_regs[b + 6], w_regs[b + 7] = fp4.ld_global_v4_u32(
                w_ptr1
            )

        if enable_pdl:
            cute.arch.griddepcontrol_wait()

        smem = cutlass.utils.SmemAllocator()
        sX = smem.allocate_tensor(
            mX.element_type,
            cute.make_ordered_layout(tiler_mn, order=(1, 0)),
            byte_alignment=16,
        )
        reduction_buffer = smem.allocate_tensor(
            Float32,
            cute.make_layout((rows_per_block, warps_per_row)),
            byte_alignment=4,
        )
        idX = cute.make_identity_tensor(mX.shape)
        gX = cute.local_tile(mX, tiler_mn, (bidx, 0))
        cX = cute.local_tile(idX, tiler_mn, (bidx, 0))
        copy_atom_load_async = cute.make_copy_atom(
            cute.nvgpu.cpasync.CopyG2SOp(),
            mX.element_type,
            num_bits_per_copy=fp4.COPY_BITS,
        )
        tiled_copy_load = cute.make_tiled_copy(copy_atom_load_async, tv_layout, tiler_mn)
        thr_copy_X = tiled_copy_load.get_slice(tidx)
        tXgX = thr_copy_X.partition_S(gX)
        tXsX = thr_copy_X.partition_D(sX)
        tXcX = thr_copy_X.partition_S(cX)
        tXrX = cute.make_fragment_like(tXgX)
        tXpX = fp4.predicate_k(tXcX, limit=H)
        row_coord = tXcX[(0, 0), 0, 0]
        row_in_bounds = row_coord[0] < M

        # Phase 1 (flashinfer's): async copy of the row tile.
        if row_in_bounds:
            cute.copy(copy_atom_load_async, tXgX, tXsX, pred=tXpX)
        cute.arch.cp_async_commit_group()
        # The global scale's load is issued here, under the tile copy's latency.
        global_scale_val = mGlobalScale[0]
        cute.arch.cp_async_wait_group(0)

        # Phase 2 (flashinfer's): sum of squares, same layout and reduction.
        cute.autovec_copy(tXsX, tXrX)
        x = tXrX.load().to(Float32)
        x_sq = x * x
        sum_sq = fp4.row_reduce(
            x_sq,
            cute.ReductionOp.ADD,
            threads_per_row,
            reduction_buffer,
            None,
            1,
            Float32(0.0),
        )
        mean_sq = sum_sq / H
        rstd = cute.math.rsqrt(mean_sq + eps, fastmath=True)
        cute.arch.barrier()

        # Phase 3 (flashinfer's block_size == 16, bf16, E4M3, linear-SF branch), with x from
        # the shared tile and the gain from registers.
        actual_row_idx = bidx * rows_per_block + row_in_block
        if actual_row_idx < M:
            for sf_iter in cutlass.range_constexpr(num_sf_per_thread):
                sf_idx = lane_in_row + sf_iter * threads_per_row
                block_start = sf_idx * block_size
                x_h2 = cute.make_rmem_tensor((8,), Uint32)
                w_h2 = cute.make_rmem_tensor((8,), Uint32)
                s_addr = fp4.get_smem_ptr_as_int32(
                    sX, row_in_block * self.cols_per_tile + block_start
                )
                x_h2[0], x_h2[1], x_h2[2], x_h2[3] = ld_shared_v4_u32(s_addr)
                x_h2[4], x_h2[5], x_h2[6], x_h2[7] = ld_shared_v4_u32(s_addr + Int32(16))
                for i in cutlass.range_constexpr(8):
                    w_h2[i] = w_regs[sf_iter * 8 + i]
                xw_h2 = fp4.bfloat2_mul_8(x_h2, w_h2)
                max_xw_h2 = fp4.bfloat2_max_abs_8(xw_h2)
                max_xw = fp4.bfloat2_hmax_to_f32(max_xw_h2)
                y_f32 = fp4.bfloat2_to_float16(xw_h2, rstd)
                max_abs = max_xw * rstd
                scale_float = global_scale_val * max_abs * fp4_max_rcp
                scale_float = fp4.fmin_f32(scale_float, Float32(fp4.FLOAT8_E4M3_MAX))
                scale_fp8_u32 = fp4.cvt_f32_to_e4m3(scale_float)
                scale_fp8 = Uint8(scale_fp8_u32 & cutlass.Uint32(0xFF))
                inv_scale = fp4.fp8_e4m3_to_f32_and_rcp(scale_fp8_u32) * global_scale_val
                mS[actual_row_idx, sf_idx] = scale_fp8
                packed64 = fp4.quantize_and_pack_16(y_f32, inv_scale)
                out_ptr = fp4.get_ptr_as_int64(mY, actual_row_idx * (H // 2) + block_start // 2)
                fp4.st_global_u64(out_ptr, packed64)

        if enable_pdl:
            cute.arch.griddepcontrol_launch_dependents()
