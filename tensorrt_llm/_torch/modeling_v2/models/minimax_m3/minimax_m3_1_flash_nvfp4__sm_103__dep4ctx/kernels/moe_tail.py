# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-FileCopyrightText: Copyright (c) 2023-2026 by FlashInfer team.
# SPDX-License-Identifier: Apache-2.0
#
# The rows kernel below extends the fused add + RMSNorm kernel derived from FlashInfer
# (https://github.com/flashinfer-ai/flashinfer, flashinfer/norm/kernels/fused_add_rmsnorm.py), licensed under the
# Apache License, Version 2.0 (http://www.apache.org/licenses/LICENSE-2.0).
#
# MV2-EXCEPTION(kernel): TopkReduceSharedAddKernel copies the reduce arithmetic of the family's
# kernels/megamoe/megamoe_topk_reduce_tail.py, but releases its dependents at its end and runs one CTA per row.
"""The end of a MegaMoE layer whose launch left its top-k reduce to its caller (`DeferredTopkReduce`).

The launch leaves a pre-reduced plane in its shared workspace:

* `plane`: [n, K, H] BF16, contiguous, 16-byte aligned: one unweighted FC2 row per (token, top-k slot), valid
  until the rank's next MegaMoE launch, which must not start before the reduce has run;
* `scores`: [n, K] FP32, contiguous: the top-k weights in the plane's slot order.

Per token row `t`, matching the stock TopkReduce and `shared.add_(routed)` bit for bit:

    acc    = plane[t, 0] * s[t, 0]
    acc    = fma(plane[t, k], s[t, k], acc)     (FP32, k = 1 .. K - 1 in slot order)
    routed = bf16(acc)
    moe    = bf16(shared[t] + routed)

`topk_reduce_shared_add` writes `moe` into `shared`. `topk_reduce_add_rmsnorm_mxfp8_rows` is
`add3_norm_mxfp8.FusedAdd3RMSNormMXFP8Kernel` with the addend formed this way, so it also matches the boundary norm
and MXFP8 quantize bit for bit.
"""

import functools
import math
from typing import Tuple

import cutlass
import cutlass.cute as cute
import torch
from cutlass import Float32, Int32, Int64, Uint8
from flashinfer.cute_dsl.fp4_common import st_global_u64
from flashinfer.norm.utils import (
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

from .add3_norm_mxfp8 import FusedAdd3RMSNormMXFP8Kernel
from .norm_mxfp8 import SF_VEC, padded_rows, rows_per_block, sf_numel

_VEC = 8  # BF16 elements per 16-byte vector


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


class TopkReduceSharedAddKernel:
    """Weighted top-k reduce of the plane plus the shared-expert output, written into the shared rows.

    Args:
        hidden_size: Row length H.
        num_topk: Top-k slots K per token in the plane.
        num_threads: Threads per CTA; H / 8 must be a multiple of it.
    """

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
        moe_f32 = cute.make_rmem_tensor((_VEC,), Float32)
        for j in cutlass.range_constexpr(_VEC):
            moe_f32[j] = Float32(shared_vec[j, i]) + Float32(routed[j])
        moe.store(moe_f32.load().to(cutlass.BFloat16))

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
        self.kernel(mPlane, mScores, mShared, enable_pdl).launch(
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
    TopkReduceSharedAddKernel.__name__, remove_cutlass_symbol=True, keep_mangled_name=False
)


class TopkReduceAdd3RMSNormMXFP8RowsKernel(FusedAdd3RMSNormMXFP8Kernel):
    """`FusedAdd3RMSNormMXFP8Kernel` whose addend is TopkReduce(plane, scores), formed in registers."""

    def __init__(self, dtype, H: int, num_topk: int, weight_bias: float = 0.0, sm_version=None):
        super().__init__(dtype, H, weight_bias, sm_version=sm_version)
        if num_topk <= 0:
            raise ValueError(f"num_topk must be positive, got {num_topk}")
        self.num_topk = num_topk

    @cute.jit
    def __call__(
        self,
        mX: cute.Tensor,
        mPlane: cute.Tensor,
        mScores: cute.Tensor,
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
        self.kernel_rows(
            mX,
            mPlane,
            mScores,
            mR,
            mW,
            mQ,
            mS,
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
    def kernel_rows(
        self,
        mX: cute.Tensor,
        mPlane: cute.Tensor,
        mScores: cute.Tensor,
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
            # The addend's place: slot 0 of the plane tile, partitioned as add3 partitions its addend.
            tPgP0 = thr_copy_A.partition_S(
                cute.local_tile(mPlane[None, 0, None], tiler_mn, (bidx, cluster_y))
            )
            tArA = cute.make_fragment_like(tPgP0)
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

            tArA.store(cute.zeros_like(tArA, dtype=mX.element_type))
            if cutlass.const_expr(self.use_async_copy):
                if row_in_bounds:
                    cute.copy(copy_atom_async, tXgX, tXsX, pred=tXpX)
                    cute.copy(copy_atom_async, tRgR, tRsR, pred=tXpX)
                cute.arch.cp_async_commit_group()
                cute.copy(copy_atom_sync, tWgW, tWrW, pred=tWpW)
                if row_in_bounds:
                    self._routed(
                        mPlane,
                        mScores,
                        thr_copy_A,
                        copy_atom_sync,
                        tiler_mn,
                        bidx,
                        row_coord[0],
                        tArA,
                        tApA,
                    )
                cute.arch.cp_async_wait_group(0)
                cute.autovec_copy(tXsX, tXrX)
                cute.autovec_copy(tRsR, tRrR)
            else:
                tXrX.store(cute.zeros_like(tXrX, dtype=mX.element_type))
                tRrR.store(cute.zeros_like(tRrR, dtype=mR.element_type))
                if row_in_bounds:
                    cute.copy(copy_atom_sync, tXgX, tXrX, pred=tXpX)
                    self._routed(
                        mPlane,
                        mScores,
                        thr_copy_A,
                        copy_atom_sync,
                        tiler_mn,
                        bidx,
                        row_coord[0],
                        tArA,
                        tApA,
                    )
                    cute.copy(copy_atom_sync, tRgR, tRrR, pred=tXpX)
                cute.copy(copy_atom_sync, tWgW, tWrW, pred=tWpW)

            # The rest matches FusedAdd3RMSNormMXFP8Kernel.kernel3.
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

    def _routed(self, mPlane, mScores, thr_copy, copy_atom, tiler_mn, bidx, row, tArA, tApA):
        """tArA = TopkReduce(plane, scores) for this thread's elements of its row. Traced inline from kernel_rows."""
        num_topk = self.num_topk
        n = int(cute.size(tArA))
        score_reg = cute.make_rmem_tensor((num_topk,), Float32)
        cute.autovec_copy(mScores[row, None], score_reg)
        acc = cute.make_rmem_tensor((n,), Float32)
        for k in range(num_topk):
            tPgP = thr_copy.partition_S(cute.local_tile(mPlane[None, k, None], tiler_mn, (bidx, 0)))
            tPrP = cute.make_fragment_like(tPgP)
            tPrP.store(cute.zeros_like(tPrP, dtype=mPlane.element_type))
            cute.copy(copy_atom, tPgP, tPrP, pred=tApA)
            # Every slot's fragment has tArA's layout, so a register index names the same element in each.
            terms = cute.make_tensor(tPrP.iterator, cute.make_layout(n))
            score_pair = (Float32(score_reg[k]), Float32(score_reg[k]))
            for j in range(0, n, 2):
                value_pair = (Float32(terms[j]), Float32(terms[j + 1]))
                if k == 0:
                    acc[j], acc[j + 1] = cute.arch.mul_packed_f32x2(value_pair, score_pair)
                else:
                    acc[j], acc[j + 1] = cute.arch.fma_packed_f32x2(
                        value_pair, score_pair, (acc[j], acc[j + 1])
                    )
        routed = cute.make_tensor(tArA.iterator, cute.make_layout(n))
        routed.store(acc.load().to(cutlass.BFloat16))


TopkReduceAdd3RMSNormMXFP8RowsKernel.kernel_rows.set_name_prefix(
    TopkReduceAdd3RMSNormMXFP8RowsKernel.__name__,
    remove_cutlass_symbol=True,
    keep_mangled_name=False,
)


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
def _compiled_rows(hidden_size: int, num_topk: int, enable_pdl: bool, sm_version: int):
    kernel_obj = TopkReduceAdd3RMSNormMXFP8RowsKernel(
        cutlass.BFloat16, hidden_size, num_topk, 0.0, sm_version=sm_version
    )
    sym_m = cute.sym_int(64)
    align = math.gcd(128, hidden_size * 2)
    x_fake = cute.runtime.make_fake_compact_tensor(
        cutlass.BFloat16, (sym_m, hidden_size), stride_order=(1, 0), assumed_align=align
    )
    plane_fake = cute.runtime.make_fake_compact_tensor(
        cutlass.BFloat16,
        (sym_m, num_topk, hidden_size),
        stride_order=(2, 1, 0),
        assumed_align=16,
    )
    scores_fake = cute.runtime.make_fake_compact_tensor(
        Float32, (sym_m, num_topk), stride_order=(1, 0), assumed_align=4
    )
    r_fake = cute.runtime.make_fake_compact_tensor(
        cutlass.BFloat16, (sym_m, hidden_size), stride_order=(1, 0), assumed_align=align
    )
    w_fake = cute.runtime.make_fake_compact_tensor(
        cutlass.BFloat16, (hidden_size,), assumed_align=16
    )
    q_fake = cute.runtime.make_fake_compact_tensor(
        cutlass.Float8E4M3FN, (sym_m, hidden_size), stride_order=(1, 0), assumed_align=16
    )
    s_fake = cute.runtime.make_fake_compact_tensor(
        cutlass.Uint8, (cute.sym_int(),), assumed_align=16
    )
    stream_fake = cute.runtime.make_fake_stream(use_tvm_ffi_env_stream=True)
    return cute.compile(
        kernel_obj,
        x_fake,
        plane_fake,
        scores_fake,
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


def rows_form_ok(
    plane: torch.Tensor, scores: torch.Tensor, shared: torch.Tensor, residual: torch.Tensor
) -> bool:
    """Whether `topk_reduce_add_rmsnorm_mxfp8_rows` takes these tensors (the rows 128-byte aligned)."""
    rows, hidden = (int(shared.shape[0]), int(shared.shape[1])) if shared.dim() == 2 else (-1, -1)
    return (
        rows > 0
        and plane_ok(plane, scores, rows, hidden)
        and rows_ok(shared, residual)
        and shared.data_ptr() % 128 == 0
        and residual.data_ptr() % 128 == 0
    )


def topk_reduce_add_rmsnorm_mxfp8_rows(
    plane: torch.Tensor,
    scores: torch.Tensor,
    shared: torch.Tensor,
    residual: torch.Tensor,
    weight: torch.Tensor,
    eps: float,
    *,
    enable_pdl: bool,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """`add3_norm_mxfp8.fused_add3_rmsnorm_mxfp8(shared, TopkReduce(plane, scores), residual, weight, eps)`.

    The caller checks `rows_form_ok`.

    Args:
        plane: [M, K, H] BF16 pre-reduced plane.
        scores: [M, K] FP32 top-k scores.
        shared: [M, H] BF16 shared expert output. Receives the normalized rows.
        residual: [M, H] BF16. Receives the new residual.
        weight: [H] BF16, contiguous, 16-byte aligned.
        eps: The RMSNorm epsilon.
        enable_pdl: Launch with programmatic dependent launch.

    Returns:
        The MXFP8 form of the new `shared` rows: (E4M3 [M, H], swizzled 128x4 UE8M0 scales).
    """
    num_rows, num_topk, hidden_size = plane.shape
    padded_m = padded_rows(num_rows)
    q = torch.empty((num_rows, hidden_size), dtype=torch.float8_e4m3fn, device=shared.device)
    sf = torch.empty((sf_numel(num_rows, hidden_size),), dtype=torch.uint8, device=shared.device)
    kernel = _compiled_rows(
        int(hidden_size), int(num_topk), bool(enable_pdl), get_sm_version(shared.device)
    )
    rpb = rows_per_block(hidden_size)
    n_data = (num_rows + rpb - 1) // rpb
    n_pad = (padded_m - num_rows + 15) // 16
    kernel(
        shared,
        plane,
        scores,
        residual,
        weight,
        q,
        sf,
        num_rows,
        num_rows,
        padded_m,
        n_data,
        n_pad,
        eps,
    )
    return q, sf


def topk_reduce_shared_add(
    plane: torch.Tensor,
    scores: torch.Tensor,
    shared: torch.Tensor,
    *,
    enable_pdl: bool,
) -> None:
    """`shared.add_(TopkReduce(plane, scores))` bit for bit.

    Args:
        plane: [M, K, H] BF16 pre-reduced plane.
        scores: [M, K] FP32 top-k scores.
        shared: [M, H] BF16, contiguous, 16-byte aligned shared expert output. Receives the sum.
        enable_pdl: Launch with programmatic dependent launch.
    """
    num_rows, num_topk, hidden_size = plane.shape
    if num_rows == 0:
        return
    kernel = _compiled_shared_add(int(hidden_size), int(num_topk), bool(enable_pdl))
    kernel(plane, scores, shared, num_rows)


class DeferredTopkReduce:
    """The routed output of a MegaMoE launch that left its top-k reduce to its caller (see the module docstring)."""

    __slots__ = ("plane", "scores")

    def __init__(self, plane: torch.Tensor, scores: torch.Tensor):
        self.plane = plane
        self.scores = scores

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
            topk_reduce_shared_add(self.plane, self.scores, shared, enable_pdl=enable_pdl)
            return shared
        staged = shared.contiguous().clone()  # fresh, contiguous and aligned
        topk_reduce_shared_add(self.plane, self.scores, staged, enable_pdl=enable_pdl)
        return shared.copy_(staged)


__all__ = [
    "DeferredTopkReduce",
    "TopkReduceAdd3RMSNormMXFP8RowsKernel",
    "TopkReduceSharedAddKernel",
    "plane_ok",
    "rows_form_ok",
    "rows_ok",
    "topk_reduce_add_rmsnorm_mxfp8_rows",
    "topk_reduce_shared_add",
]
