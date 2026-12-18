# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The pool publish RMSNorm + NVFP4 quantization (``pool_publish_fp4quant``) with four threads per flashinfer thread.

``MUSESPARK_OPEN_TEP8_POOL_QUANT_FAST=1`` (default off; read at import, rank-uniform): the TP8 pre-expert consumer
of a published pool slot runs this kernel instead of ``PoolPublishRmsnormFp4Quant``. Same inputs, same outputs, the
same bits; one CTA of 256 threads per row instead of one CTA of 128 threads per two rows:

* phase 1 (the gather): the row's 512 16-byte vectors over the 256 threads (two each), each polled until no 16-bit
  half holds the sentinel, reset, and stored where the served kernel's thread stores it (column 8 c of the row:
  word 4 (c % 64) of rank c // 64's slot);
* phase 2 (flashinfer's sum of squares): every thread runs the served geometry's code on the flashinfer partition of
  thread ``tidx % 64`` (four copies of the row's 64 threads; copy m's two warps use reduction-buffer row m, so the
  copies never meet). The row's value is the served kernel's: the same 64 fragments, the same in-thread reduce,
  butterfly and two-warp combine;
* phase 3 (flashinfer's RMSNorm + quantization, statement for statement): SF block ``tidx % 64 + 64 (tidx // 64)``
  of the row, one per thread instead of four, with the rstd its thread computed in phase 2.

The served kernel spends its time in the serial per-thread chains (eight polled vectors, four SF blocks per thread
at 128 threads per CTA); this one runs each row's chain four threads wide (pool GEMM -> consumer end 4.6 -> 3.5 us at
248 rows, 4.7 -> 3.1 us at 64 rows on one GB300). Checked on the device against the served kernel
(payload and scales byte-identical to the served kernel's, the transport slots reset, CUDA-graph replays).
"""

from __future__ import annotations

import functools
import os
from typing import Tuple

import torch

from . import pool_publish_fp4quant as _served
from .projection_publish import GUARD_NS, GUARD_WORD, PublishTransport, local_columns

ENV = "MUSESPARK_OPEN_TEP8_POOL_QUANT_FAST"
ENABLED = os.environ.get(ENV, "0").strip() == "1"

HIDDEN = _served.HIDDEN
BLOCK = _served.BLOCK
#: Threads per flashinfer row thread (64 per row): 4 -> one 256-thread CTA per row.
_COPIES = 4

_AVAILABLE = _served._AVAILABLE

if _AVAILABLE:
    import cutlass
    import cutlass.cute as cute
    from cutlass import Float32, Int32, Int64, Uint8, Uint32

    _fp4 = _served._fp4

    class _FastPoolPublishRmsnormFp4QuantKernel(_served._PoolPublishRmsnormFp4QuantKernel):
        """The served kernel's arithmetic, one row per CTA, 64 x ``_COPIES`` threads."""

        def __init__(self, world: int, capacity: int, guard_ns: int, guard_break: bool):
            super().__init__(world, capacity, guard_ns, guard_break)
            if self.world != 8 or self.row_words != 256 or self.threads_per_row != 64:
                raise ValueError(
                    "the fast pool consumer serves the TP8 slot layout (8 slots of 512 columns)"
                )
            self.num_threads_fast = 64 * _COPIES

        @cute.jit
        def __call__(
            self,
            mX: cute.Tensor,
            mW: cute.Tensor,
            mY: cute.Tensor,
            mS: cute.Tensor,
            mGlobalScale: cute.Tensor,
            M: Int32,
            eps: Float32,
            receive: Int64,
            control: Int64,
            buffer: Int32,
            enable_pdl: cutlass.Constexpr[bool],
            stream,
        ):
            tv_shape, tv_stride = self._make_tv_layout(
                self.threads_per_row, 1, self.vec_size, self.num_vec_blocks
            )
            tv_layout = cute.make_layout(tv_shape, stride=tv_stride)
            tiler_mn = (1, self.cols_per_tile)
            self.kernel(
                mX,
                mW,
                mY,
                mS,
                mGlobalScale,
                M,
                eps,
                receive,
                control,
                buffer,
                enable_pdl,
                tv_layout,
                tiler_mn,
            ).launch(
                grid=[M, 1, 1],
                block=[self.num_threads_fast, 1, 1],
                smem=HIDDEN * 2 + _COPIES * 2 * 4 + 64,
                stream=stream,
                use_pdl=enable_pdl,
            )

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
            receive: Int64,
            control: Int64,
            buffer: Int32,
            enable_pdl: cutlass.Constexpr[bool],
            tv_layout: cute.Layout,
            tiler_mn: cute.Shape,
        ):
            tidx, _, _ = cute.arch.thread_idx()
            bidx, _, _ = cute.arch.block_idx()

            if enable_pdl:
                cute.arch.griddepcontrol_wait()

            H = self.H
            threads = self.num_threads_fast
            lane_in_row = tidx % 64
            copy_m = tidx // 64
            fp4_max_rcp = _fp4.rcp_approx_ftz(Float32(_fp4.FLOAT4_E2M1_MAX))

            smem = cutlass.utils.SmemAllocator()
            sX = smem.allocate_tensor(
                mX.element_type,
                cute.make_ordered_layout(tiler_mn, order=(1, 0)),
                byte_alignment=16,
            )
            reduction_buffer = smem.allocate_tensor(
                Float32, cute.make_layout((_COPIES, 2)), byte_alignment=4
            )

            gX = cute.local_tile(mX, tiler_mn, (bidx, 0))
            copy_atom_load_async = cute.make_copy_atom(
                cute.nvgpu.cpasync.CopyG2SOp(),
                mX.element_type,
                num_bits_per_copy=_fp4.COPY_BITS,
            )
            tiled_copy_load = cute.make_tiled_copy(copy_atom_load_async, tv_layout, tiler_mn)
            thr_copy_X = tiled_copy_load.get_slice(lane_in_row)
            tXgX = thr_copy_X.partition_S(gX)
            tXsX = thr_copy_X.partition_D(sX)
            tXrX = cute.make_fragment_like(tXgX)

            # Phase 1: the row's 512 vectors, two per thread; vector c is column 8 c, word 4 (c % 64) of rank
            # c // 64's slot (the served kernel's thread c % 64, vector c // 64).
            row64 = Int64(bidx)
            for p in cutlass.range_constexpr(512 // threads):
                c = tidx + p * threads
                owner = c // 64
                word = (c % 64) * 4
                box = receive + (
                    (
                        ((Int64(buffer) * self.world + Int64(owner)) * self.capacity + row64)
                        * self.row_words
                    )
                    + Int64(word)
                ) * Int64(4)
                start = Int64(0)
                if cutlass.const_expr(self.guard_ns > 0):
                    start = _served._globaltimer()
                w0, w1, w2, w3 = _served._poll_x4(box)
                pending = _served._pending(w0, w1, w2, w3)
                while pending != Uint32(0):
                    w0, w1, w2, w3 = _served._poll_x4(box)
                    pending = _served._pending(w0, w1, w2, w3)
                    if cutlass.const_expr(self.guard_ns > 0):
                        if pending != Uint32(0):
                            if _served._globaltimer() - start > Int64(self.guard_ns):
                                _served._set_guard_word(control + Int64(GUARD_WORD * 4))
                                if cutlass.const_expr(self.guard_break):
                                    pending = Uint32(0)
                # Retire the consumed bytes before this grid can complete.
                _served._reset_x4(box)
                _served._store_shared_words(sX.iterator + c * 8, w0, w1, w2, w3)

            # Phase 2: flashinfer's sum of squares, every copy on the served partition of thread tidx % 64.
            cute.arch.barrier()
            cute.autovec_copy(tXsX, tXrX)
            x = tXrX.load().to(Float32)
            x_sq = x * x
            sum_sq = _fp4.row_reduce(
                x_sq,
                cute.ReductionOp.ADD,
                64,
                reduction_buffer,
                None,
                1,
                Float32(0.0),
            )
            mean_sq = sum_sq / H
            rstd = cute.math.rsqrt(mean_sq + eps, fastmath=True)
            global_scale_val = mGlobalScale[0]
            cute.arch.barrier()

            # Phase 3: flashinfer's RMSNorm + quantization of SF block lane + 64 copy.
            sf_idx = lane_in_row + 64 * copy_m
            block_start = sf_idx * self.block_size
            x_h2 = cute.make_rmem_tensor((8,), Uint32)
            w_h2 = cute.make_rmem_tensor((8,), Uint32)
            x_tile = sX.iterator + block_start
            x_h2[0], x_h2[1], x_h2[2], x_h2[3] = _served._load_shared_words(x_tile)
            x_h2[4], x_h2[5], x_h2[6], x_h2[7] = _served._load_shared_words(x_tile + 8)
            w_ptr0 = _fp4.get_ptr_as_int64(mW, block_start)
            w_ptr1 = _fp4.get_ptr_as_int64(mW, block_start + Int32(8))
            w_h2[0], w_h2[1], w_h2[2], w_h2[3] = _fp4.ld_global_v4_u32(w_ptr0)
            w_h2[4], w_h2[5], w_h2[6], w_h2[7] = _fp4.ld_global_v4_u32(w_ptr1)

            xw_h2 = _fp4.bfloat2_mul_8(x_h2, w_h2)
            max_xw_h2 = _fp4.bfloat2_max_abs_8(xw_h2)
            max_xw = _fp4.bfloat2_hmax_to_f32(max_xw_h2)
            y_f32 = _fp4.bfloat2_to_float16(xw_h2, rstd)

            max_abs = max_xw * rstd

            scale_float = global_scale_val * max_abs * fp4_max_rcp
            scale_float = _fp4.fmin_f32(scale_float, Float32(_fp4.FLOAT8_E4M3_MAX))

            scale_fp8_u32 = _fp4.cvt_f32_to_e4m3(scale_float)
            scale_fp8 = Uint8(scale_fp8_u32 & cutlass.Uint32(0xFF))

            inv_scale = _fp4.fp8_e4m3_to_f32_and_rcp(scale_fp8_u32) * global_scale_val

            mS[bidx, sf_idx] = scale_fp8

            packed64 = _fp4.quantize_and_pack_16(y_f32, inv_scale)

            out_offset = block_start // 2
            out_ptr = _fp4.get_ptr_as_int64(mY, bidx * (H // 2) + out_offset)
            _fp4.st_global_u64(out_ptr, packed64)

            if enable_pdl:
                cute.arch.griddepcontrol_launch_dependents()

    @functools.lru_cache(maxsize=16)
    def _compile(
        device_index: int,
        world: int,
        capacity: int,
        enable_pdl: bool,
        guard_ns: int,
        guard_break: bool,
    ):
        kernel = _FastPoolPublishRmsnormFp4QuantKernel(world, capacity, guard_ns, guard_break)
        rows = cute.sym_int()
        fake = cute.runtime.make_fake_compact_tensor
        with torch.cuda.device(device_index):
            return cute.compile(
                kernel,
                fake(cutlass.BFloat16, (rows, HIDDEN), stride_order=(1, 0), assumed_align=128),
                fake(cutlass.BFloat16, (HIDDEN,), assumed_align=128),
                fake(cutlass.Uint8, (rows, HIDDEN // 2), stride_order=(1, 0), assumed_align=128),
                fake(
                    cutlass.Uint8, (rows, HIDDEN // BLOCK), stride_order=(1, 0), assumed_align=128
                ),
                fake(cutlass.Float32, (1,), assumed_align=4),
                Int32(1),
                Float32(1e-6),
                Int64(0),
                Int64(0),
                Int32(0),
                enable_pdl,
                cute.runtime.make_fake_stream(use_tvm_ffi_env_stream=True),
                options="--enable-tvm-ffi",
            )


def pool_publish_rmsnorm_fp4quant_fast(
    transport: PublishTransport,
    buffer: int,
    rows: int,
    gain: torch.Tensor,
    global_scale: torch.Tensor,
    eps: float,
    enable_pdl: bool = False,
    guard_ns: int = GUARD_NS,
    guard_break: bool = False,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """``pool_publish_fp4quant.pool_publish_rmsnorm_fp4quant`` (same arguments, outputs and collective contract) on
    the fast kernel; TP8 transports only."""
    if transport.world != 8 or transport.columns != local_columns(HIDDEN, 8):
        raise ValueError("the fast pool consumer serves TP8 pool transports")
    _served.pool_publish_rmsnorm_fp4quant.is_valid(transport, buffer, rows, gain, global_scale, eps)
    device = gain.device
    layout = torch.empty((rows, HIDDEN), dtype=torch.bfloat16, device=device)
    fp4 = torch.empty((rows, HIDDEN // 2), dtype=torch.uint8, device=device)
    scale = torch.empty((rows, HIDDEN // BLOCK), dtype=torch.uint8, device=device)
    _compile(
        device.index,
        transport.world,
        transport.max_rows,
        bool(enable_pdl),
        int(guard_ns),
        bool(guard_break),
    )(
        layout,
        gain,
        fp4,
        scale,
        global_scale,
        rows,
        eps,
        transport.receive().data_ptr(),
        transport.control_ptr(),
        int(buffer),
    )
    return fp4, scale


def available() -> bool:
    return _AVAILABLE


__all__ = ["ENABLED", "ENV", "available", "pool_publish_rmsnorm_fp4quant_fast"]
