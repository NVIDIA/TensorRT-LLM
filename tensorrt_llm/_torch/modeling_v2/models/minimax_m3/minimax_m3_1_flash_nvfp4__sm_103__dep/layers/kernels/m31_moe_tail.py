# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-FileCopyrightText: Copyright (c) 2023-2026 by FlashInfer team.
# SPDX-License-Identifier: Apache-2.0
#
# The kernels below extend the MegaMoE top-k reduce tail of the family
# (`models/minimax_m3/kernels/megamoe/megamoe_topk_reduce_tail.py`), whose row reduction copies FlashInfer's CuTe DSL
# FusedAddRMSNormKernel (https://github.com/flashinfer-ai/flashinfer, flashinfer/norm/kernels/fused_add_rmsnorm.py),
# licensed under the Apache License, Version 2.0 (http://www.apache.org/licenses/LICENSE-2.0). The MXFP8 epilogue is
# the one of `solopt_norm_mxfp8` / `m31_d16p_norm` (FlashInfer's MXFP8 quantize helpers), so its bytes are those of
# the boundary norm.
"""The MegaMoE launch leaves its top-k reduce to the next boundary norm.

On the attention-DP decode path a MoE layer would end with three launches: MegaMoE, its standalone top-k reduce
(combine format BF16, top-k weights applied in the reduce) and the next layer's fused shared + routed + residual add,
RMSNorm and MXFP8 quantize (`m31_d16p_norm`). Here the MegaMoE launch skips its top-k reduce and the boundary kernel
reads the pre-reduced plane instead of the routed rows. Per token row `t` with top-k scores `s`:

    acc         = plane[t, 0] * s[t, 0]                    (FP32 mul)
    acc         = fma(plane[t, k], s[t, k], acc)           (FP32, k = 1 .. K - 1 in slot order)
    routed      = bf16(acc)                                (the top-k reduce's packed FP32 mul / fma and rounding)
    moe         = bf16(shared[t] + routed)                 (FP32 add: the add3 prologue)
    h           = moe + residual[t]                        (FP32)
    residual[t] = bf16(h)
    shared[t]   = bf16(h * rsqrt(mean(h * h) + eps) * weight)
    q, sf       = MXFP8 of shared[t] (32-element blocks, UE8M0 round-up scale, RN satfinite E4M3, swizzled 128x4)

so every output byte (normed rows, residual, E4M3 codes, scale bytes, zero scales of the pad rows up to 128) equals the
stock chain's: the sum of squares runs FlashInfer's `row_reduce_sum_multirow` over FlashInfer's per-thread column sets
for H (thread t of 64 holds the vectors t, t + 64, ...), the rest is the add3 kernel's code. The norm form takes its
rstd with one CTA barrier after h instead of two plus a broadcast, without touching an output byte: each reduction warp
stores its butterfly sum, and after one barrier every thread adds the warp sums in the butterfly's order and takes the
same divide and rsqrt (the second butterfly only adds +0.0 to that sum, and the sum of squares is never -0.0).

`topk_reduce_shared_add` is the first two steps only (`shared += TopkReduce(plane, scores)`, bitwise), for a call
the norm form does not serve.

The norm form can also take a capture destination: a [M, H] column slice of the speculative decoder's hidden-state
capture buffer, which receives each new residual row from the same registers as `residual` (one more 16-byte store
per vector), in place of the copy the capture hook would enqueue after the kernel. The capture form keeps the
two-barrier rstd.

One CTA owns one token row; each thread loads whole 8-element vectors of every input, so the K plane rows of a vector
are in flight together. With PDL the kernels read the norm weight before their grid-dependency wait and everything else
after it. The norm form releases its dependents right after the wait only with `early_launch`, else at its end.

When the MegaMoE launch ended with the epoch tail, its peers may still be writing rows into the plane: the plane then
comes with the launch's two arrival words, and each CTA waits for every rank's arrival before it reads the plane.
"""

import functools
import operator
from typing import Optional, Tuple

import cutlass
import cutlass.cute as cute
import torch
from cutlass import Float32, Int32, Int64, Uint8
from flashinfer.cute_dsl.fp4_common import st_global_u64
from flashinfer.norm.kernels.fused_add_rmsnorm import FusedAddRMSNormKernel
from flashinfer.norm.utils import get_ptr_as_int64, row_reduce_sum_multirow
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

_VEC = 8  # BF16 elements per 16-byte vector
SF_VEC = 32
SF_ROW_PAD = 128


def sf_numel(rows: int, hidden_size: int) -> int:
    """The swizzled UE8M0 scale bytes of `rows` rows (whole 128-row tiles, hidden / 32 columns padded to 4)."""
    return (
        (rows + SF_ROW_PAD - 1) // SF_ROW_PAD * SF_ROW_PAD * ((hidden_size // SF_VEC + 3) // 4 * 4)
    )


def _num_threads(hidden_size: int, min_threads: int, max_threads: int = 1024) -> int:
    """The largest CTA (at most `max_threads` threads, whole warps) giving each thread whole vectors."""
    num_vectors = hidden_size // _VEC
    for warps in range(max_threads // 32, 0, -1):
        threads = warps * 32
        if num_vectors % threads == 0 and threads >= min_threads:
            return threads
    return 0


def _aligned(tensor: cute.Tensor, byte_alignment: int) -> cute.Tensor:
    pointer = tensor.iterator
    return cute.make_tensor(
        cute.make_ptr(
            pointer.dtype, pointer.toint(), pointer.memspace, assumed_align=byte_alignment
        ),
        tensor.layout,
    )


class _TopkReduceSharedAdd:
    """Weighted top-k reduce of the plane plus the shared-expert output, per 8-element vector."""

    def __init__(self, hidden_size: int, num_topk: int, num_threads: int):
        num_vectors = hidden_size // _VEC
        if hidden_size % _VEC != 0 or num_threads % 32 != 0 or num_vectors % num_threads != 0:
            raise ValueError(
                f"{num_threads} threads do not tile the {num_vectors} vectors of a {hidden_size}-wide row"
            )
        if num_topk <= 0:
            raise ValueError(f"num_topk must be positive, got {num_topk}")
        self.H = hidden_size
        self.num_topk = num_topk
        self.num_threads = num_threads
        self.vectors_per_thread = num_vectors // num_threads
        # The epoch-tail variants set the MegaMoE arrival wait here (a CuTe DSL function of (pointer, thread)).
        self.arrival_wait = None

    @cute.jit
    def _load_row(self, mPlane, mScores, mShared, row, tidx, terms, score_reg, shared_vec):
        num_topk: cutlass.Constexpr[int] = self.num_topk
        num_threads: cutlass.Constexpr[int] = self.num_threads
        vectors_per_thread: cutlass.Constexpr[int] = self.vectors_per_thread
        bf16_atom = cute.make_copy_atom(
            cute.nvgpu.CopyUniversalOp(), cutlass.BFloat16, num_bits_per_copy=128
        )
        vec_bytes = _VEC * cutlass.BFloat16.width // 8
        gShared = cute.zipped_divide(mShared[row, None], (_VEC,))
        gPlane = cute.zipped_divide(mPlane[row, None, None], (num_topk, _VEC))
        cute.autovec_copy(mScores[row, None], score_reg)
        for i in cutlass.range_constexpr(vectors_per_thread):
            v = tidx + i * num_threads
            plane_vec = gPlane[(None, None), (0, v)]
            for k in cutlass.range_constexpr(num_topk):
                cute.copy(bf16_atom, _aligned(plane_vec[k, None], vec_bytes), terms[None, k, i])
            cute.copy(bf16_atom, _aligned(gShared[(None,), v], vec_bytes), shared_vec[None, i])

    @cute.jit
    def _reduce_add(self, terms, score_reg, shared_vec, i: cutlass.Constexpr[int], moe):
        num_topk: cutlass.Constexpr[int] = self.num_topk
        # TopkReduce: FP32 slot-order mul / fma with the top-k score, rounded to BF16.
        acc = cute.make_rmem_tensor((_VEC,), Float32)
        for k in cutlass.range_constexpr(num_topk):
            score_pair = (Float32(score_reg[k]), Float32(score_reg[k]))
            for j in cutlass.range_constexpr(0, _VEC, 2):
                value_pair = (Float32(terms[j, k, i]), Float32(terms[j + 1, k, i]))
                if cutlass.const_expr(k == 0):
                    acc[j], acc[j + 1] = cute.arch.mul_packed_f32x2(value_pair, score_pair)
                else:
                    acc[j], acc[j + 1] = cute.arch.fma_packed_f32x2(
                        value_pair, score_pair, (acc[j], acc[j + 1])
                    )
        routed = cute.make_rmem_tensor((_VEC,), cutlass.BFloat16)
        routed.store(acc.load().to(cutlass.BFloat16))
        # shared + routed in FP32, rounded to BF16 (the add3 prologue; PyTorch's BF16 add).
        moe_f32 = cute.make_rmem_tensor((_VEC,), Float32)
        for j in cutlass.range_constexpr(_VEC):
            moe_f32[j] = Float32(shared_vec[j, i]) + Float32(routed[j])
        moe.store(moe_f32.load().to(cutlass.BFloat16))


class TopkReduceSharedAddKernel(_TopkReduceSharedAdd):
    """Weighted top-k reduce plus the shared-expert output, written into the shared rows."""

    @cute.jit
    def __call__(
        self,
        mPlane: cute.Tensor,
        mScores: cute.Tensor,
        mShared: cute.Tensor,
        M: Int64,
        enable_pdl: cutlass.Constexpr[bool],
        stream,
    ):
        self.kernel(mPlane, mScores, mShared, None, enable_pdl).launch(
            grid=[M, 1, 1],
            block=[self.num_threads, 1, 1],
            stream=stream,
            use_pdl=enable_pdl,
        )

    @cute.kernel
    def kernel(
        self,
        mPlane: cute.Tensor,
        mScores: cute.Tensor,
        mShared: cute.Tensor,
        mArrival: Optional[cute.Tensor],
        enable_pdl: cutlass.Constexpr[bool],
    ):
        tidx, _, _ = cute.arch.thread_idx()
        row, _, _ = cute.arch.block_idx()
        num_topk: cutlass.Constexpr[int] = self.num_topk
        num_threads: cutlass.Constexpr[int] = self.num_threads
        vectors_per_thread: cutlass.Constexpr[int] = self.vectors_per_thread
        bf16_atom = cute.make_copy_atom(
            cute.nvgpu.CopyUniversalOp(), cutlass.BFloat16, num_bits_per_copy=128
        )
        vec_bytes = _VEC * cutlass.BFloat16.width // 8
        gShared = cute.zipped_divide(mShared[row, None], (_VEC,))

        if cutlass.const_expr(enable_pdl):
            cute.arch.griddepcontrol_wait()
        if cutlass.const_expr(mArrival is not None):
            self.arrival_wait(mArrival.iterator, tidx)

        terms = cute.make_rmem_tensor((_VEC, num_topk, vectors_per_thread), cutlass.BFloat16)
        score_reg = cute.make_rmem_tensor((num_topk,), Float32)
        shared_vec = cute.make_rmem_tensor((_VEC, vectors_per_thread), cutlass.BFloat16)
        self._load_row(mPlane, mScores, mShared, row, tidx, terms, score_reg, shared_vec)

        for i in cutlass.range_constexpr(vectors_per_thread):
            v = tidx + i * num_threads
            moe = cute.make_rmem_tensor((_VEC,), cutlass.BFloat16)
            self._reduce_add(terms, score_reg, shared_vec, i, moe)
            cute.copy(bf16_atom, moe, _aligned(gShared[(None,), v], vec_bytes))

        if cutlass.const_expr(enable_pdl):
            cute.arch.griddepcontrol_launch_dependents()


TopkReduceSharedAddKernel.kernel.set_name_prefix(
    TopkReduceSharedAddKernel.__name__,
    remove_cutlass_symbol=True,
    keep_mangled_name=False,
)


class TopkReduceSharedAddArrivalKernel(TopkReduceSharedAddKernel):
    """TopkReduceSharedAddKernel that first waits for the MegaMoE launch's arrivals."""

    def __init__(self, hidden_size: int, num_topk: int, num_threads: int, arrival_wait):
        super().__init__(hidden_size, num_topk, num_threads)
        self.arrival_wait = arrival_wait

    @cute.jit
    def __call__(
        self,
        mPlane: cute.Tensor,
        mScores: cute.Tensor,
        mShared: cute.Tensor,
        mArrival: cute.Tensor,
        M: Int64,
        enable_pdl: cutlass.Constexpr[bool],
        stream,
    ):
        self.kernel(mPlane, mScores, mShared, mArrival, enable_pdl).launch(
            grid=[M, 1, 1],
            block=[self.num_threads, 1, 1],
            stream=stream,
            use_pdl=enable_pdl,
        )


class TopkReduceAddRMSNormMXFP8Kernel(_TopkReduceSharedAdd):
    """Weighted top-k reduce, shared add, residual add + RMSNorm and the MXFP8 form of the normed rows.

    Args:
        hidden_size: Row length H (a multiple of 128).
        num_topk: Top-k slots K per token in the plane.
        num_threads: Threads per CTA; H / 8 must be a multiple of it.
        early_launch: Release the dependent launch right after the grid-dependency wait (PDL only).
        short_path: Take the rstd with one CTA barrier after h. Same output bytes.
    """

    def __init__(
        self,
        hidden_size: int,
        num_topk: int,
        num_threads: int,
        early_launch: bool = False,
        short_path: bool = False,
    ):
        super().__init__(hidden_size, num_topk, num_threads)
        if hidden_size % (SF_VEC * 4) != 0:
            raise ValueError(f"MXFP8 rows need a multiple of 128 columns, got {hidden_size}")
        reference = FusedAddRMSNormKernel(cutlass.BFloat16, hidden_size, weight_bias=0.0)
        if reference.cluster_n != 1 or reference.vec_size != _VEC:
            raise ValueError(
                f"hidden size {hidden_size} does not map to one CTA per row with 8-element vectors in "
                "FusedAddRMSNormKernel"
            )
        if reference.threads_per_row > num_threads:
            raise ValueError("the row reduction needs more threads than the CTA has")
        if reference.threads_per_row * reference.num_vec_blocks * _VEC != hidden_size:
            raise ValueError("FusedAddRMSNormKernel does not cover the row exactly")
        self.weight_bias = reference.weight_bias
        # FlashInfer's per-thread geometry for this H: thread t of the row holds the vectors t, t + threads_per_row,
        # ... (num_vec_blocks of them).
        self.ref_threads_per_row = reference.threads_per_row
        self.ref_warps_per_row = reference.warps_per_row
        self.ref_vec_blocks = reference.num_vec_blocks
        self.padded_sf_cols = (hidden_size // SF_VEC + 3) // 4 * 4
        self.early_launch = bool(early_launch)
        # The one-barrier rstd adds the warp sums in the butterfly's order, written here for one or two whole warps
        # per row (H 6144: two); any other geometry keeps the stock path.
        self.short_path = bool(short_path) and self.ref_threads_per_row in (32, 64)

    def _smem_size_in_bytes(self) -> int:
        return self.H * 4 + self.ref_warps_per_row * 4 + 16

    @cute.jit
    def __call__(
        self,
        mPlane: cute.Tensor,
        mScores: cute.Tensor,
        mShared: cute.Tensor,
        mResidual: cute.Tensor,
        mW: cute.Tensor,
        mQ: cute.Tensor,
        mSF: cute.Tensor,
        M: Int64,
        padded_M: Int32,
        eps: Float32,
        enable_pdl: cutlass.Constexpr[bool],
        stream,
    ):
        self.kernel(
            mPlane,
            mScores,
            mShared,
            mResidual,
            mW,
            mQ,
            mSF,
            None,
            None,
            Int32(M),
            padded_M,
            eps,
            enable_pdl,
        ).launch(
            grid=[M, 1, 1],
            block=[self.num_threads, 1, 1],
            smem=self._smem_size_in_bytes(),
            stream=stream,
            use_pdl=enable_pdl,
        )

    @cute.kernel
    def kernel(
        self,
        mPlane: cute.Tensor,
        mScores: cute.Tensor,
        mShared: cute.Tensor,
        mResidual: cute.Tensor,
        mW: cute.Tensor,
        mQ: cute.Tensor,
        mSF: cute.Tensor,
        mArrival: Optional[cute.Tensor],
        mCapture: Optional[cute.Tensor],
        num_rows: Int32,
        padded_M: Int32,
        eps: Float32,
        enable_pdl: cutlass.Constexpr[bool],
    ):
        tidx, _, _ = cute.arch.thread_idx()
        row, _, _ = cute.arch.block_idx()
        warp_idx = cute.arch.warp_idx()

        H = self.H
        num_topk: cutlass.Constexpr[int] = self.num_topk
        num_threads: cutlass.Constexpr[int] = self.num_threads
        vectors_per_thread: cutlass.Constexpr[int] = self.vectors_per_thread
        ref_threads_per_row: cutlass.Constexpr[int] = self.ref_threads_per_row
        ref_warps_per_row: cutlass.Constexpr[int] = self.ref_warps_per_row
        ref_vec_blocks: cutlass.Constexpr[int] = self.ref_vec_blocks
        padded_sf_cols: cutlass.Constexpr[int] = self.padded_sf_cols
        weight_bias = self.weight_bias

        smem = cutlass.utils.SmemAllocator()
        sH = smem.allocate_tensor(Float32, cute.make_layout((H,)), byte_alignment=16)
        reduction_buffer = smem.allocate_tensor(
            Float32, cute.make_layout((1, ref_warps_per_row)), byte_alignment=4
        )
        sRstd = smem.allocate_tensor(Float32, cute.make_layout((1,)), byte_alignment=4)
        vH = cute.zipped_divide(sH, (_VEC,))

        bf16_atom = cute.make_copy_atom(
            cute.nvgpu.CopyUniversalOp(), cutlass.BFloat16, num_bits_per_copy=128
        )
        vec_bytes = _VEC * cutlass.BFloat16.width // 8

        gW = cute.zipped_divide(mW, (_VEC,))
        gShared = cute.zipped_divide(mShared[row, None], (_VEC,))
        gResidual = cute.zipped_divide(mResidual[row, None], (_VEC,))
        if cutlass.const_expr(mCapture is not None):
            gCapture = cute.zipped_divide(mCapture[row, None], (_VEC,))

        # The norm weight is a parameter, written before any forward: load it before the wait.
        w_vec = cute.make_rmem_tensor((_VEC, vectors_per_thread), cutlass.BFloat16)
        for i in cutlass.range_constexpr(vectors_per_thread):
            v = tidx + i * num_threads
            cute.copy(bf16_atom, _aligned(gW[(None,), v], vec_bytes), w_vec[None, i])

        if cutlass.const_expr(enable_pdl):
            cute.arch.griddepcontrol_wait()
            if cutlass.const_expr(self.early_launch):
                # A dependent's griddepcontrol.wait still waits for this grid to complete.
                cute.arch.griddepcontrol_launch_dependents()
        if cutlass.const_expr(mArrival is not None):
            self.arrival_wait(mArrival.iterator, tidx)

        terms = cute.make_rmem_tensor((_VEC, num_topk, vectors_per_thread), cutlass.BFloat16)
        score_reg = cute.make_rmem_tensor((num_topk,), Float32)
        shared_vec = cute.make_rmem_tensor((_VEC, vectors_per_thread), cutlass.BFloat16)
        self._load_row(mPlane, mScores, mShared, row, tidx, terms, score_reg, shared_vec)
        residual_vec = cute.make_rmem_tensor((_VEC, vectors_per_thread), cutlass.BFloat16)
        for i in cutlass.range_constexpr(vectors_per_thread):
            v = tidx + i * num_threads
            cute.copy(bf16_atom, _aligned(gResidual[(None,), v], vec_bytes), residual_vec[None, i])

        h_vec = cute.make_rmem_tensor((_VEC, vectors_per_thread), Float32)
        for i in cutlass.range_constexpr(vectors_per_thread):
            v = tidx + i * num_threads
            moe = cute.make_rmem_tensor((_VEC,), cutlass.BFloat16)
            self._reduce_add(terms, score_reg, shared_vec, i, moe)
            # FusedAddRMSNormKernel: h = input + residual in FP32; the residual keeps bf16(h).
            h = moe.load().to(Float32) + residual_vec[None, i].load().to(Float32)
            h_vec[None, i].store(h)
            residual_out = cute.make_rmem_tensor((_VEC,), cutlass.BFloat16)
            residual_out.store(h.to(cutlass.BFloat16))
            cute.copy(bf16_atom, residual_out, _aligned(gResidual[(None,), v], vec_bytes))
            if cutlass.const_expr(mCapture is not None):
                # The same bytes into the capture destination's row (a strided view of a wider buffer).
                cute.copy(bf16_atom, residual_out, _aligned(gCapture[(None,), v], vec_bytes))
            cute.autovec_copy(h_vec[None, i], vH[(None,), v])

        cute.arch.barrier()

        # Sum of squares as FusedAddRMSNormKernel computes it: thread t of the first ref_threads_per_row threads holds
        # FlashInfer thread t's columns, vector blocks in order.
        if cutlass.const_expr(self.short_path):
            from flashinfer.norm.utils import warp_reduce

            if warp_idx < ref_warps_per_row:
                fragment = cute.make_rmem_tensor((_VEC, ref_vec_blocks), Float32)
                for b in cutlass.range_constexpr(ref_vec_blocks):
                    cute.autovec_copy(
                        vH[(None,), tidx + b * ref_threads_per_row], fragment[None, b]
                    )
                h_rows = fragment.load()
                h_sq = h_rows * h_rows
                # row_reduce_sum_multirow up to its block step: the per-thread reduce and the 32-lane butterfly,
                # whose result every lane holds; lane 0 posts its warp's.
                local_val = h_sq.reduce(
                    cute.ReductionOp.ADD, init_val=Float32(0.0), reduction_profile=0
                )
                warp_val = warp_reduce(local_val, operator.add, width=32)
                if cute.arch.lane_idx() == 0:
                    reduction_buffer[0, warp_idx] = warp_val
            cute.arch.barrier()
            # block_reduce_multirow's butterfly over the posted sums: its first step adds warp 1's sum to warp 0's,
            # every later step adds +0.0 (exact: the sums are never -0.0). Every thread takes the same rstd.
            sum_sq = reduction_buffer[0, 0]
            if cutlass.const_expr(ref_warps_per_row == 2):
                sum_sq = sum_sq + reduction_buffer[0, 1]
            mean_sq = sum_sq / Float32(H)
            rstd = cute.math.rsqrt(mean_sq + eps, fastmath=True)
        else:
            if warp_idx < ref_warps_per_row:
                fragment = cute.make_rmem_tensor((_VEC, ref_vec_blocks), Float32)
                for b in cutlass.range_constexpr(ref_vec_blocks):
                    cute.autovec_copy(
                        vH[(None,), tidx + b * ref_threads_per_row], fragment[None, b]
                    )
                h_rows = fragment.load()
                h_sq = h_rows * h_rows
                sum_sq = row_reduce_sum_multirow(
                    h_sq, ref_threads_per_row, reduction_buffer, None, 1
                )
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

        lane_leads_sf = (tidx % 4) == 0
        row_q = mQ[row, None]
        for i in cutlass.range_constexpr(vectors_per_thread):
            v = tidx + i * num_threads
            w = w_vec[None, i].load().to(Float32)
            y = h_vec[None, i].load() * rstd * (w + Float32(weight_bias))
            out = cute.make_rmem_tensor((_VEC,), cutlass.BFloat16)
            out.store(y.to(cutlass.BFloat16))
            cute.copy(bf16_atom, out, _aligned(gShared[(None,), v], vec_bytes))
            # The boundary norm's MXFP8 epilogue (solopt_norm_mxfp8): 32-element blocks over 4 consecutive lanes.
            rU32 = cute.make_tensor(
                cute.recast_ptr(out.iterator, dtype=cutlass.Uint32), cute.make_layout(_VEC // 2)
            )
            v0, v1, v2, v3 = rU32[0], rU32[1], rU32[2], rU32[3]
            lmax = bfloat2_hmax_reduce_to_f32(bfloat2_max_abs_4(v0, v1, v2, v3))
            gmax = reduce_max_4threads(lmax)
            scale_u32 = float_to_ue8m0_fast(gmax * Float32(INV_FLOAT8_E4M3_MAX))
            inv_scale = ue8m0_to_inv_scale_fast(scale_u32)
            packed = bfloat2x4_to_fp8x8_packed(v0, v1, v2, v3, inv_scale)
            col = v * Int32(_VEC)
            st_global_u64(get_ptr_as_int64(row_q, col), packed)
            if lane_leads_sf:
                sf_off = compute_sf_index_swizzled_128x4_gpu(
                    Int32(row), col // Int32(SF_VEC), Int32(padded_sf_cols)
                )
                mSF[sf_off] = scale_u32.to(Uint8)

        # Zero scales of the rows that pad num_rows to a multiple of 128 (as the quantize kernels leave them): the
        # threads of the num_rows CTAs take consecutive pad scale bytes.
        pad_bytes = (padded_M - num_rows) * Int32(padded_sf_cols)
        for idx in range(
            Int32(row) * Int32(num_threads) + tidx, pad_bytes, num_rows * Int32(num_threads)
        ):
            prow = num_rows + idx // Int32(padded_sf_cols)
            pcol = idx % Int32(padded_sf_cols)
            mSF[compute_sf_index_swizzled_128x4_gpu(prow, pcol, Int32(padded_sf_cols))] = Uint8(0)

        if cutlass.const_expr(enable_pdl):
            if cutlass.const_expr(not self.early_launch):
                cute.arch.griddepcontrol_launch_dependents()


TopkReduceAddRMSNormMXFP8Kernel.kernel.set_name_prefix(
    TopkReduceAddRMSNormMXFP8Kernel.__name__,
    remove_cutlass_symbol=True,
    keep_mangled_name=False,
)


class TopkReduceAddRMSNormMXFP8ArrivalKernel(TopkReduceAddRMSNormMXFP8Kernel):
    """TopkReduceAddRMSNormMXFP8Kernel that first waits for the MegaMoE launch's arrivals."""

    def __init__(
        self,
        hidden_size: int,
        num_topk: int,
        num_threads: int,
        early_launch: bool,
        arrival_wait,
        short_path: bool = False,
    ):
        super().__init__(
            hidden_size, num_topk, num_threads, early_launch=early_launch, short_path=short_path
        )
        self.arrival_wait = arrival_wait

    @cute.jit
    def __call__(
        self,
        mPlane: cute.Tensor,
        mScores: cute.Tensor,
        mShared: cute.Tensor,
        mResidual: cute.Tensor,
        mW: cute.Tensor,
        mQ: cute.Tensor,
        mSF: cute.Tensor,
        mArrival: cute.Tensor,
        M: Int64,
        padded_M: Int32,
        eps: Float32,
        enable_pdl: cutlass.Constexpr[bool],
        stream,
    ):
        self.kernel(
            mPlane,
            mScores,
            mShared,
            mResidual,
            mW,
            mQ,
            mSF,
            mArrival,
            None,
            Int32(M),
            padded_M,
            eps,
            enable_pdl,
        ).launch(
            grid=[M, 1, 1],
            block=[self.num_threads, 1, 1],
            smem=self._smem_size_in_bytes(),
            stream=stream,
            use_pdl=enable_pdl,
        )


class TopkReduceAddRMSNormMXFP8CaptureKernel(TopkReduceAddRMSNormMXFP8Kernel):
    """TopkReduceAddRMSNormMXFP8Kernel that also stores each new residual row into `mCapture` [M, H] (BF16, unit
    column stride, any 16-byte-aligned row stride: a column slice of a wider buffer)."""

    @cute.jit
    def __call__(
        self,
        mPlane: cute.Tensor,
        mScores: cute.Tensor,
        mShared: cute.Tensor,
        mResidual: cute.Tensor,
        mW: cute.Tensor,
        mQ: cute.Tensor,
        mSF: cute.Tensor,
        mCapture: cute.Tensor,
        M: Int64,
        padded_M: Int32,
        eps: Float32,
        enable_pdl: cutlass.Constexpr[bool],
        stream,
    ):
        self.kernel(
            mPlane,
            mScores,
            mShared,
            mResidual,
            mW,
            mQ,
            mSF,
            None,
            mCapture,
            Int32(M),
            padded_M,
            eps,
            enable_pdl,
        ).launch(
            grid=[M, 1, 1],
            block=[self.num_threads, 1, 1],
            smem=self._smem_size_in_bytes(),
            stream=stream,
            use_pdl=enable_pdl,
        )


class TopkReduceAddRMSNormMXFP8ArrivalCaptureKernel(TopkReduceAddRMSNormMXFP8ArrivalKernel):
    """TopkReduceAddRMSNormMXFP8ArrivalKernel with TopkReduceAddRMSNormMXFP8CaptureKernel's capture store."""

    @cute.jit
    def __call__(
        self,
        mPlane: cute.Tensor,
        mScores: cute.Tensor,
        mShared: cute.Tensor,
        mResidual: cute.Tensor,
        mW: cute.Tensor,
        mQ: cute.Tensor,
        mSF: cute.Tensor,
        mArrival: cute.Tensor,
        mCapture: cute.Tensor,
        M: Int64,
        padded_M: Int32,
        eps: Float32,
        enable_pdl: cutlass.Constexpr[bool],
        stream,
    ):
        self.kernel(
            mPlane,
            mScores,
            mShared,
            mResidual,
            mW,
            mQ,
            mSF,
            mArrival,
            mCapture,
            Int32(M),
            padded_M,
            eps,
            enable_pdl,
        ).launch(
            grid=[M, 1, 1],
            block=[self.num_threads, 1, 1],
            smem=self._smem_size_in_bytes(),
            stream=stream,
            use_pdl=enable_pdl,
        )


def _arrival_wait():
    from ...megamoe.comm import wait_epoch_arrivals

    return wait_epoch_arrivals


def _fake_arrival():
    return cute.runtime.make_fake_compact_tensor(Int32, (2,), assumed_align=4)


def _fake_rows(hidden_size: int, num_topk: int):
    sym_m = cute.sym_int(64)
    plane = cute.runtime.make_fake_compact_tensor(
        cutlass.BFloat16,
        (sym_m, num_topk, hidden_size),
        stride_order=(2, 1, 0),
        assumed_align=16,
    )
    scores = cute.runtime.make_fake_compact_tensor(
        Float32, (sym_m, num_topk), stride_order=(1, 0), assumed_align=4
    )
    rows = cute.runtime.make_fake_compact_tensor(
        cutlass.BFloat16, (sym_m, hidden_size), stride_order=(1, 0), assumed_align=16
    )
    return sym_m, plane, scores, rows


@functools.cache
def _compiled_shared_add(hidden_size: int, num_topk: int, enable_pdl: bool):
    num_threads = _num_threads(hidden_size, 32)
    if num_threads == 0:
        raise ValueError(f"hidden size {hidden_size} does not tile into 8-element vectors")
    kernel_obj = TopkReduceSharedAddKernel(hidden_size, num_topk, num_threads)
    _, plane_fake, scores_fake, shared_fake = _fake_rows(hidden_size, num_topk)
    stream_fake = cute.runtime.make_fake_stream(use_tvm_ffi_env_stream=True)
    return cute.compile(
        kernel_obj,
        plane_fake,
        scores_fake,
        shared_fake,
        Int64(1),
        enable_pdl,
        stream_fake,
        options="--enable-tvm-ffi",
    )


@functools.cache
def _compiled_shared_add_arrival(hidden_size: int, num_topk: int, enable_pdl: bool):
    num_threads = _num_threads(hidden_size, 32)
    if num_threads == 0:
        raise ValueError(f"hidden size {hidden_size} does not tile into 8-element vectors")
    kernel_obj = TopkReduceSharedAddArrivalKernel(
        hidden_size, num_topk, num_threads, _arrival_wait()
    )
    _, plane_fake, scores_fake, shared_fake = _fake_rows(hidden_size, num_topk)
    stream_fake = cute.runtime.make_fake_stream(use_tvm_ffi_env_stream=True)
    return cute.compile(
        kernel_obj,
        plane_fake,
        scores_fake,
        shared_fake,
        _fake_arrival(),
        Int64(1),
        enable_pdl,
        stream_fake,
        options="--enable-tvm-ffi",
    )


@functools.cache
def _compiled_norm(
    hidden_size: int,
    num_topk: int,
    enable_pdl: bool,
    early_launch: bool,
):
    reference = FusedAddRMSNormKernel(cutlass.BFloat16, hidden_size, weight_bias=0.0)
    num_threads = _num_threads(hidden_size, reference.threads_per_row)
    kernel_obj = TopkReduceAddRMSNormMXFP8Kernel(
        hidden_size, num_topk, num_threads, early_launch=early_launch, short_path=True
    )
    sym_m, plane_fake, scores_fake, shared_fake = _fake_rows(hidden_size, num_topk)
    residual_fake = cute.runtime.make_fake_compact_tensor(
        cutlass.BFloat16, (sym_m, hidden_size), stride_order=(1, 0), assumed_align=16
    )
    w_fake = cute.runtime.make_fake_compact_tensor(
        cutlass.BFloat16, (hidden_size,), assumed_align=16
    )
    q_fake = cute.runtime.make_fake_compact_tensor(
        cutlass.Float8E4M3FN, (sym_m, hidden_size), stride_order=(1, 0), assumed_align=16
    )
    sf_fake = cute.runtime.make_fake_compact_tensor(
        cutlass.Uint8, (cute.sym_int(),), assumed_align=16
    )
    stream_fake = cute.runtime.make_fake_stream(use_tvm_ffi_env_stream=True)
    return cute.compile(
        kernel_obj,
        plane_fake,
        scores_fake,
        shared_fake,
        residual_fake,
        w_fake,
        q_fake,
        sf_fake,
        Int64(1),
        Int32(128),
        Float32(1e-6),
        enable_pdl,
        stream_fake,
        options="--enable-tvm-ffi",
    )


@functools.cache
def _compiled_norm_arrival(
    hidden_size: int,
    num_topk: int,
    enable_pdl: bool,
    early_launch: bool,
):
    reference = FusedAddRMSNormKernel(cutlass.BFloat16, hidden_size, weight_bias=0.0)
    num_threads = _num_threads(hidden_size, reference.threads_per_row)
    kernel_obj = TopkReduceAddRMSNormMXFP8ArrivalKernel(
        hidden_size, num_topk, num_threads, early_launch, _arrival_wait(), short_path=True
    )
    sym_m, plane_fake, scores_fake, shared_fake = _fake_rows(hidden_size, num_topk)
    residual_fake = cute.runtime.make_fake_compact_tensor(
        cutlass.BFloat16, (sym_m, hidden_size), stride_order=(1, 0), assumed_align=16
    )
    w_fake = cute.runtime.make_fake_compact_tensor(
        cutlass.BFloat16, (hidden_size,), assumed_align=16
    )
    q_fake = cute.runtime.make_fake_compact_tensor(
        cutlass.Float8E4M3FN, (sym_m, hidden_size), stride_order=(1, 0), assumed_align=16
    )
    sf_fake = cute.runtime.make_fake_compact_tensor(
        cutlass.Uint8, (cute.sym_int(),), assumed_align=16
    )
    stream_fake = cute.runtime.make_fake_stream(use_tvm_ffi_env_stream=True)
    return cute.compile(
        kernel_obj,
        plane_fake,
        scores_fake,
        shared_fake,
        residual_fake,
        w_fake,
        q_fake,
        sf_fake,
        _fake_arrival(),
        Int64(1),
        Int32(128),
        Float32(1e-6),
        enable_pdl,
        stream_fake,
        options="--enable-tvm-ffi",
    )


@functools.cache
def _compiled_norm_capture(
    hidden_size: int, num_topk: int, enable_pdl: bool, early_launch: bool, arrival: bool
):
    """The norm form (with the arrival wait when `arrival`) that also stores the new residual rows into a
    strided [M, H] capture destination."""
    reference = FusedAddRMSNormKernel(cutlass.BFloat16, hidden_size, weight_bias=0.0)
    num_threads = _num_threads(hidden_size, reference.threads_per_row)
    if arrival:
        kernel_obj = TopkReduceAddRMSNormMXFP8ArrivalCaptureKernel(
            hidden_size, num_topk, num_threads, early_launch, _arrival_wait()
        )
    else:
        kernel_obj = TopkReduceAddRMSNormMXFP8CaptureKernel(
            hidden_size, num_topk, num_threads, early_launch=early_launch
        )
    sym_m, plane_fake, scores_fake, shared_fake = _fake_rows(hidden_size, num_topk)
    residual_fake = cute.runtime.make_fake_compact_tensor(
        cutlass.BFloat16, (sym_m, hidden_size), stride_order=(1, 0), assumed_align=16
    )
    w_fake = cute.runtime.make_fake_compact_tensor(
        cutlass.BFloat16, (hidden_size,), assumed_align=16
    )
    q_fake = cute.runtime.make_fake_compact_tensor(
        cutlass.Float8E4M3FN, (sym_m, hidden_size), stride_order=(1, 0), assumed_align=16
    )
    sf_fake = cute.runtime.make_fake_compact_tensor(
        cutlass.Uint8, (cute.sym_int(),), assumed_align=16
    )
    capture_fake = cute.runtime.make_fake_tensor(
        cutlass.BFloat16,
        (sym_m, hidden_size),
        stride=(cute.sym_int64(divisibility=_VEC), 1),
        assumed_align=16,
    )
    stream_fake = cute.runtime.make_fake_stream(use_tvm_ffi_env_stream=True)
    tensors = [plane_fake, scores_fake, shared_fake, residual_fake, w_fake, q_fake, sf_fake]
    if arrival:
        tensors.append(_fake_arrival())
    return cute.compile(
        kernel_obj,
        *tensors,
        capture_fake,
        Int64(1),
        Int32(128),
        Float32(1e-6),
        enable_pdl,
        stream_fake,
        options="--enable-tvm-ffi",
    )


@functools.cache
def norm_form_matches(device: torch.device, hidden_size: int) -> bool:
    """Whether FlashInfer's FusedAddRMSNormKernel (whose row reduction the norm form copies, as the boundary norm
    kernels do) runs one CTA per row with 8-element vectors covering `hidden_size` exactly."""
    if hidden_size % (SF_VEC * 4) != 0:
        return False
    with torch.cuda.device(device):
        reference = FusedAddRMSNormKernel(cutlass.BFloat16, hidden_size, weight_bias=0.0)
    return (
        reference.cluster_n == 1
        and reference.vec_size == _VEC
        and reference.threads_per_row * reference.num_vec_blocks * _VEC == hidden_size
        and _num_threads(hidden_size, reference.threads_per_row) > 0
    )


def plane_ok(plane: torch.Tensor, scores: torch.Tensor, rows: int, hidden_size: int) -> bool:
    """Whether a pre-reduced plane and its scores fit these kernels for `rows` rows of `hidden_size`."""
    return (
        plane.dim() == 3
        and scores.dim() == 2
        and plane.shape[0] == rows
        and plane.shape[2] == hidden_size
        and tuple(scores.shape) == (rows, plane.shape[1])
        and plane.dtype == torch.bfloat16
        and scores.dtype == torch.float32
        and plane.is_contiguous()
        and scores.is_contiguous()
        and plane.data_ptr() % 16 == 0
        and scores.data_ptr() % 4 == 0
    )


def rows_ok(*tensors: torch.Tensor) -> bool:
    """Contiguous, 16-byte-aligned BF16 rows of one shape."""
    shape = tuple(tensors[0].shape)
    return all(
        tuple(t.shape) == shape
        and t.dtype == torch.bfloat16
        and t.is_contiguous()
        and t.data_ptr() % 16 == 0
        for t in tensors
    )


def capture_ok(capture: torch.Tensor, rows: int, hidden_size: int) -> bool:
    """Whether `capture` can take the norm form's second residual store: BF16 [rows, hidden_size] with unit column
    stride, a row stride of whole 16-byte vectors at least `hidden_size`, 16-byte aligned (a column slice of a
    contiguous capture buffer)."""
    return (
        capture.dim() == 2
        and tuple(capture.shape) == (rows, hidden_size)
        and capture.dtype == torch.bfloat16
        and capture.stride(1) == 1
        and capture.stride(0) >= hidden_size
        and capture.stride(0) % _VEC == 0
        and capture.data_ptr() % 16 == 0
    )


def _refuse_empty_arrival(arrival: Optional[torch.Tensor]) -> None:
    """A deferred reduce of zero rows has no CTA to wait on the arrivals (the grid is one CTA per row), and that wait
    is the launch's only cross-rank barrier: refuse it rather than skip the wait. Deferral requires rows > 0."""
    if arrival is not None:
        raise ValueError(
            "a deferred top-k reduce with arrival words needs at least one row to wait on them"
        )


def topk_reduce_shared_add(
    plane: torch.Tensor,
    scores: torch.Tensor,
    shared: torch.Tensor,
    *,
    enable_pdl: bool,
    arrival: Optional[torch.Tensor] = None,
) -> None:
    """`shared.add_(TopkReduce(plane, scores))` bit for bit (bf16 combine format, scores applied in the reduce).

    Args:
        plane: Pre-reduced plane [M, K, H], BF16, contiguous: one unweighted FC2 row per (token, top-k slot).
        scores: Top-k scores [M, K], FP32, contiguous, in the plane's slot order.
        shared: Shared-expert output [M, H], BF16, contiguous. Receives the sum.
        enable_pdl: Launch with programmatic dependent launch.
        arrival: The MegaMoE launch's (arrivals, target) words, Int32 [2], when it ended with the epoch tail.
            Each CTA waits for every rank's arrival before it reads the plane.
    """
    num_rows, num_topk, hidden_size = plane.shape
    if num_rows == 0:
        _refuse_empty_arrival(arrival)
        return
    if arrival is not None:
        kernel = _compiled_shared_add_arrival(int(hidden_size), int(num_topk), bool(enable_pdl))
        kernel(plane, scores, shared, arrival, num_rows)
        return
    kernel = _compiled_shared_add(int(hidden_size), int(num_topk), bool(enable_pdl))
    kernel(plane, scores, shared, num_rows)


def topk_reduce_add_rmsnorm_mxfp8(
    plane: torch.Tensor,
    scores: torch.Tensor,
    shared: torch.Tensor,
    residual: torch.Tensor,
    weight: torch.Tensor,
    eps: float,
    *,
    enable_pdl: bool,
    early_launch: bool = False,
    arrival: Optional[torch.Tensor] = None,
    capture: Optional[torch.Tensor] = None,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """In place, bit for bit `m31_d16p_norm.fused_add3_rmsnorm_mxfp8(shared, TopkReduce(plane, scores), residual,
    weight, eps)`: residual = shared + routed + residual, shared = RMSNorm(residual) * weight. Returns the MXFP8 form
    of the new shared rows (E4M3 [M, H], swizzled 128x4 UE8M0 scales, uint8, flat, pad rows zero).

    Args:
        plane: Pre-reduced plane [M, K, H], BF16, contiguous.
        scores: Top-k scores [M, K], FP32, contiguous, in the plane's slot order.
        shared: Shared-expert output [M, H], BF16, contiguous, 16-byte aligned. Receives the normalized rows.
        residual: Residual [M, H], BF16, contiguous, 16-byte aligned. Receives the new residual.
        weight: RMSNorm weight [H], BF16, contiguous, 16-byte aligned.
        eps: RMSNorm epsilon.
        enable_pdl: Launch with programmatic dependent launch.
        early_launch: Release the dependent launch right after the grid-dependency wait (with `enable_pdl`): only for
            a consumer that waits for this grid before reading.
        arrival: The MegaMoE launch's (arrivals, target) words, Int32 [2], when it ended with the epoch tail.
            Each CTA waits for every rank's arrival before it reads the plane.
        capture: Optional [M, H] destination (`capture_ok`) that also receives the new residual rows, the same
            bytes as `residual`.
    """
    num_rows, num_topk, hidden_size = plane.shape
    q = torch.empty((num_rows, hidden_size), dtype=torch.float8_e4m3fn, device=shared.device)
    sf = torch.empty((sf_numel(num_rows, hidden_size),), dtype=torch.uint8, device=shared.device)
    if num_rows == 0:
        _refuse_empty_arrival(arrival)
        return q, sf
    padded_m = (num_rows + SF_ROW_PAD - 1) // SF_ROW_PAD * SF_ROW_PAD
    if capture is not None:
        if not capture_ok(capture, int(num_rows), int(hidden_size)):
            raise ValueError(
                f"capture destination {tuple(capture.shape)} {capture.dtype} stride {tuple(capture.stride())} "
                f"@{capture.data_ptr() % 16} does not fit [{num_rows}, {hidden_size}] BF16 rows"
            )
        kernel = _compiled_norm_capture(
            int(hidden_size),
            int(num_topk),
            bool(enable_pdl),
            bool(enable_pdl and early_launch),
            arrival is not None,
        )
        extra = (arrival, capture) if arrival is not None else (capture,)
        kernel(plane, scores, shared, residual, weight, q, sf, *extra, num_rows, padded_m, eps)
        return q, sf
    if arrival is not None:
        kernel = _compiled_norm_arrival(
            int(hidden_size),
            int(num_topk),
            bool(enable_pdl),
            bool(enable_pdl and early_launch),
        )
        kernel(plane, scores, shared, residual, weight, q, sf, arrival, num_rows, padded_m, eps)
        return q, sf
    kernel = _compiled_norm(
        int(hidden_size),
        int(num_topk),
        bool(enable_pdl),
        bool(enable_pdl and early_launch),
    )
    kernel(plane, scores, shared, residual, weight, q, sf, num_rows, padded_m, eps)
    return q, sf


class DeferredTopkReduce:
    """The routed output of a MegaMoE launch that left its top-k reduce to its caller: the pre-reduced plane [n, K, H]
    (in the launch's symmetric workspace, valid until the next MegaMoE launch) and the top-k scores [n, K]. `arrival`
    (Int32 [2], or None): the words the reduce must wait on when the launch ended with the epoch tail."""

    __slots__ = ("plane", "scores", "arrival")

    def __init__(
        self, plane: torch.Tensor, scores: torch.Tensor, arrival: Optional[torch.Tensor] = None
    ):
        self.plane = plane
        self.scores = scores
        self.arrival = arrival

    @property
    def shape(self) -> torch.Size:
        return torch.Size((self.plane.shape[0], self.plane.shape[2]))

    @property
    def dtype(self) -> torch.dtype:
        return self.plane.dtype

    def add_into(self, shared: torch.Tensor, enable_pdl: bool) -> torch.Tensor:
        """`shared.add_(routed)` bit for bit; returns `shared`."""
        rows, hidden = self.shape
        if tuple(shared.shape) != (rows, hidden) or shared.dtype != torch.bfloat16:
            raise ValueError(
                f"DeferredTopkReduce.add_into: shared {tuple(shared.shape)} {shared.dtype}, routed {(rows, hidden)} "
                "torch.bfloat16"
            )
        if rows_ok(shared):
            topk_reduce_shared_add(
                self.plane, self.scores, shared, enable_pdl=enable_pdl, arrival=self.arrival
            )
            return shared
        staged = shared.contiguous().clone()  # Fresh, contiguous and aligned.
        topk_reduce_shared_add(
            self.plane, self.scores, staged, enable_pdl=enable_pdl, arrival=self.arrival
        )
        return shared.copy_(staged)
